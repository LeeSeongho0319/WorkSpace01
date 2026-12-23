"""지수 ETF 월 적립 봇 (KIS 모의투자).

매달 한 번, 목표 비중보다 가장 부족한 ETF부터 산다. 팔지 않고 매수만으로 비중을 맞춘다.
"""
import argparse
import json
import math
import os
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

from kis import KisError, KisPaper, OrderUnknown

ROOT = Path(__file__).parent
JOURNAL = ROOT / "data" / "orders.json"

# 종목: (거래소, 목표 비중). S&P 500 / 미국 중기국채 / 금
TARGETS = {"SPYM": ("AMEX", 0.60), "IEF": ("NASD", 0.30), "GLDM": ("AMEX", 0.10)}
FEE = 0.0025
LIMIT_MARGIN = 0.005  # 현재가보다 이만큼 높은 지정가로 주문해 체결 가능성을 높인다


def limit_price(last: float) -> float:
    return math.ceil(round(last * (1 + LIMIT_MARGIN) * 100, 6)) / 100


def make_plan(budget: float, prices: dict, held: dict, weights: dict) -> dict[str, int]:
    """예산 안에서 1주씩, 목표 금액에 가장 모자란 종목부터 산다."""
    if abs(sum(weights.values()) - 1) > 1e-9:
        raise ValueError("목표 비중의 합은 1이어야 합니다")
    value = {s: held.get(s, 0) * prices[s] for s in weights}
    total = sum(value.values()) + budget
    cost = {s: limit_price(prices[s]) * (1 + FEE) for s in weights}
    qty, left = dict.fromkeys(weights, 0), budget
    while True:
        gap = {s: weights[s] * total - value[s] for s in weights if cost[s] <= left}
        gap = {s: g for s, g in gap.items() if g > 0}
        if not gap:
            return {s: q for s, q in qty.items() if q}
        s = max(gap, key=gap.get)
        qty[s] += 1
        value[s] += prices[s]
        left -= cost[s]


def load_journal(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def save_journal(path: Path, journal: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(journal, indent=2, ensure_ascii=False))
    os.replace(tmp, path)


def carry_over(journal: dict, month: str) -> float:
    """직전 기록에서 1주 단위 때문에 못 쓰고 남은 예산."""
    past = [m for m in journal if m < month]
    if not past:
        return 0.0
    entry = journal[max(past)]
    used = sum(o["qty"] * o["limit"] * (1 + FEE) for o in entry["orders"] if o["status"] != "rejected")
    return max(0.0, entry["budget"] - used)


def market_open(now: datetime) -> bool:
    """미국 정규장 시간인지. 휴장일은 구분하지 못하며, 그날 주문은 서버가 거부한다."""
    return now.weekday() < 5 and time(9, 30) <= now.time() < time(16, 0)


def run(api: KisPaper, monthly: float, now: datetime, execute: bool, path: Path = JOURNAL) -> bool:
    """이번 달 적립을 진행한다. 사람이 확인할 일이 남으면 False."""
    month = f"{now:%Y-%m}"
    journal = load_journal(path)
    entry = journal.get(month)
    if entry is None:
        prices = {s: api.price(s, ex) for s, (ex, _) in TARGETS.items()}
        held = api.holdings(ex for ex, _ in TARGETS.values())
        budget = monthly + carry_over(journal, month)
        plan = make_plan(budget, prices, held, {s: w for s, (_, w) in TARGETS.items()})
        entry = {"budget": round(budget, 2), "orders": [
            {"symbol": s, "qty": q, "limit": limit_price(prices[s]), "status": "planned"} for s, q in plan.items()]}
        print(f"[{month}] 예산 ${budget:,.2f} (이월 ${budget - monthly:,.2f})")
        if not plan:
            print("  살 수 있는 종목이 없습니다. 예산이 1주 가격보다 작으면 다음 달로 이월됩니다.")
    else:
        print(f"[{month}] 저장된 계획을 이어서 진행합니다")
    for o in entry["orders"]:
        print(f"  {o['symbol']} {o['qty']}주, 지정가 ${o['limit']:.2f} ({o['status']})")

    if not execute:
        print("미리보기입니다. 모의투자 주문을 내려면 --execute를 붙이세요.")
        return True
    if not market_open(now):
        print("미국 정규장 시간이 아니어서 주문하지 않았습니다.")
        return True

    journal[month] = entry
    save_journal(path, journal)
    ok = True
    for o in entry["orders"]:
        if o["status"] == "accepted":
            continue
        # sending으로 남아 있으면 전송 도중 끊긴 주문이다
        if o["status"] in ("sending", "unknown"):
            print(f"  ⚠️ {o['symbol']}: 접수 여부를 모릅니다. 증권사 앱에서 확인하세요. 다시 주문하지 않습니다.")
            ok = False
            continue
        exchange = TARGETS[o["symbol"]][0]
        o["limit"] = limit_price(api.price(o["symbol"], exchange))
        o["status"] = "sending"
        save_journal(path, journal)  # 전송 전에 기록해야 중간에 꺼져도 중복 주문이 없다
        try:
            o["order_no"] = api.buy(o["symbol"], exchange, o["qty"], o["limit"])
            o["status"] = "accepted"
            print(f"  ✅ {o['symbol']} {o['qty']}주 접수 (주문번호 {o['order_no']})")
        except KisError as e:
            o["status"] = "rejected"
            ok = False
            print(f"  ❌ {o['symbol']} 거부됨, 다음 실행 때 다시 시도합니다: {e}")
        except OrderUnknown as e:
            o["status"] = "unknown"
            ok = False
            print(f"  ⚠️ {o['symbol']} 접수 여부를 모릅니다({e}). 증권사 앱에서 확인하세요.")
        save_journal(path, journal)
    return ok


def status(api: KisPaper) -> None:
    held = api.holdings(ex for ex, _ in TARGETS.values())
    value = {s: held.get(s, 0) * api.price(s, ex) for s, (ex, _) in TARGETS.items()}
    total = sum(value.values())
    print(f"평가금액 ${total:,.2f}")
    for s, (_, w) in TARGETS.items():
        print(f"  {s}: {held.get(s, 0)}주, ${value[s]:,.2f}, 비중 {value[s] / total if total else 0:.0%} (목표 {w:.0%})")


def read_env(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(".env가 없습니다. .env.example을 .env로 복사해서 채우세요.")
    lines = (x.strip() for x in path.read_text(encoding="utf-8").splitlines())
    pairs = (x.split("=", 1) for x in lines if "=" in x and not x.startswith("#"))
    return {k.strip(): v.strip().strip("\"'") for k, v in pairs}


def main() -> None:
    p = argparse.ArgumentParser(description="지수 ETF 월 적립 봇 (KIS 모의투자)")
    p.add_argument("--execute", action="store_true", help="모의투자 주문 전송 (없으면 미리보기)")
    p.add_argument("--status", action="store_true", help="보유 현황만 보기")
    a = p.parse_args()
    env = read_env(ROOT / ".env")
    try:
        monthly = float(env.get("MONTHLY_USD", ""))
    except ValueError:
        monthly = 0.0
    if not (math.isfinite(monthly) and monthly > 0):
        raise SystemExit(".env의 MONTHLY_USD는 0보다 큰 숫자여야 합니다.")
    try:
        api = KisPaper(env.get("KIS_PAPER_APP_KEY", ""), env.get("KIS_PAPER_APP_SECRET", ""),
                       env.get("KIS_PAPER_ACCOUNT", ""), ROOT / "data" / "token.json")
        if a.status:
            status(api)
        elif not run(api, monthly, datetime.now(ZoneInfo("America/New_York")), a.execute):
            raise SystemExit(1)
    except KisError as e:
        raise SystemExit(f"오류: {e}")


if __name__ == "__main__":
    main()
