import json
from datetime import datetime

import pandas as pd
import pytest
import requests

import bot
from allocation import accumulate, irr
from kis import KisError, KisPaper

OPEN = datetime(2026, 12, 23, 10, 0)
PRICES = {"SPYM": 80.0, "IEF": 95.0, "GLDM": 85.0}


class Reply:
    def __init__(self, data, headers=None):
        self.data, self.headers = data, headers or {}

    def json(self):
        if self.data is None:
            raise ValueError
        return self.data


class FakeKis:
    """KIS 서버 흉내. order_reply를 바꿔 주문 결과를 조절한다."""
    def __init__(self):
        self.orders, self.tokens, self.held, self.order_reply = [], 0, {}, None
        self.seen = []

    def request(self, method, url, timeout, **kw):
        assert url.startswith("https://openapivts.")
        self.seen.append((url, kw))
        if url.endswith("tokenP"):
            self.tokens += 1
            return Reply({"access_token": "T", "expires_in": 86400})
        if url.endswith("quotations/price"):
            return Reply({"rt_cd": "0", "output": {"last": str(PRICES[kw["params"]["SYMB"]])}})
        if url.endswith("inquire-balance"):
            ex = kw["params"]["OVRS_EXCG_CD"]
            return Reply({"rt_cd": "0", "output1": [
                {"ovrs_pdno": s, "ovrs_cblc_qty": str(q)} for s, q in self.held.items() if bot.TARGETS[s][0] == ex]})
        assert url.endswith("trading/order") and kw["headers"]["tr_id"] == "VTTT1002U"
        self.orders.append(kw["json"])
        if self.order_reply:
            return self.order_reply(kw["json"])
        return Reply({"rt_cd": "0", "output": {"ODNO": str(len(self.orders))}})


@pytest.fixture
def env(tmp_path):
    server = FakeKis()

    def go(execute=True, now=OPEN, monthly=1000):
        api = KisPaper("k", "s", "12345678-01", tmp_path / "t.json", session=server, sleep=lambda s: None)
        return bot.run(api, monthly, now, execute, tmp_path / "j.json")
    go.server, go.journal = server, tmp_path / "j.json"
    return go


def test_plan_stays_in_budget_and_buys_underweight():
    w = {s: x for s, (_, x) in bot.TARGETS.items()}
    plan = bot.make_plan(1000, PRICES, {}, w)
    assert sum(q * bot.limit_price(PRICES[s]) * (1 + bot.FEE) for s, q in plan.items()) <= 1000
    assert plan["SPYM"] > plan["IEF"] == plan["GLDM"] == 1
    assert set(bot.make_plan(500, PRICES, {"SPYM": 100}, w)) == {"IEF", "GLDM"}
    assert bot.make_plan(50, PRICES, {}, w) == {}


def test_preview_sends_nothing(env):
    assert env(execute=False)
    assert not env.server.orders and not env.journal.exists()


def test_closed_market_sends_nothing(env):
    env(now=datetime(2026, 12, 23, 9, 29))
    env(now=datetime(2026, 12, 26, 10, 0))
    assert not env.server.orders and not env.journal.exists()


def test_buys_once_per_month(env):
    assert env()
    n = len(env.server.orders)
    assert n == 3
    assert env()
    assert len(env.server.orders) == n
    assert env(now=datetime(2027, 1, 4, 10, 0))
    assert len(env.server.orders) > n
    assert env.server.tokens == 1


def test_order_body(env):
    env()
    o = next(o for o in env.server.orders if o["PDNO"] == "IEF")
    assert o == {"CANO": "12345678", "ACNT_PRDT_CD": "01", "OVRS_EXCG_CD": "NASD", "PDNO": "IEF", "ORD_QTY": "1",
                 "OVRS_ORD_UNPR": "95.48", "ORD_SVR_DVSN_CD": "0", "ORD_DVSN": "00"}


@pytest.mark.parametrize("bad", ["timeout", "garbage"])
def test_unknown_order_is_never_resent(env, bad):
    def reply(_):
        if bad == "timeout":
            raise requests.Timeout
        return Reply(None)
    env.server.order_reply = reply
    assert not env()
    env.server.order_reply = None
    assert not env()
    assert len(env.server.orders) == 3


def test_crash_while_sending_is_not_resent(env):
    def crash(_):
        raise KeyboardInterrupt
    env.server.order_reply = crash
    with pytest.raises(KeyboardInterrupt):
        env()
    env.server.order_reply = None
    first = env.server.orders[0]["PDNO"]
    assert not env()
    assert [o["PDNO"] for o in env.server.orders].count(first) == 1
    assert len(env.server.orders) == 3


def test_rejected_order_is_retried(env):
    env.server.order_reply = lambda _: Reply({"rt_cd": "1", "msg_cd": "X", "msg1": "휴장일"})
    assert not env()
    env.server.order_reply = None
    assert env()
    assert {o["status"] for o in json.loads(env.journal.read_text())["2026-12"]["orders"]} == {"accepted"}


def test_unused_budget_carries_over():
    j = {"2026-11": {"budget": 100, "orders": []}, "2026-12": {"budget": 1, "orders": []}}
    assert bot.carry_over(j, "2026-12") == 100
    assert bot.carry_over({}, "2026-12") == 0


def test_bad_account_and_paged_balance(tmp_path):
    with pytest.raises(KisError):
        KisPaper("k", "s", "1234", tmp_path / "t")

    class Paged(FakeKis):
        def request(self, method, url, timeout, **kw):
            r = super().request(method, url, timeout, **kw)
            r.headers = {"tr_cont": "M"}
            return r
    with pytest.raises(KisError):
        KisPaper("k", "s", "12345678-01", tmp_path / "t", Paged(), lambda s: None).holdings(["NASD"])


def test_accumulate_and_irr():
    c = pd.DataFrame({"A": 10.0, "B": 5.0}, index=pd.bdate_range("2024-01-01", "2024-12-31"))
    n, final, mdd = accumulate(c, (0.5, 0.5))
    assert n == 11 and mdd == 0
    assert final == pytest.approx(n * 0.997)
    assert irr(12, 12) == pytest.approx(0, abs=1e-6)
