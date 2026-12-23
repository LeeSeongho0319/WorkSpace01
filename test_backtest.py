import pandas as pd
import pytest

from backtest import KR, US, Costs, backtest, costs_for, signal, simulate, stats

FREE = Costs(0, 0)


def frame(opens, closes=None):
    idx = pd.bdate_range("2024-01-01", periods=len(opens))
    return pd.DataFrame({"Open": opens, "Close": closes or opens}, index=idx, dtype=float)


def test_buys_and_sells_at_open():
    p = frame([10, 10, 20, 30], [10, 15, 25, 99])
    eq, trades = simulate(p, pd.Series([False, True, True, False]), FREE)
    assert list(eq) == pytest.approx([1, 1.5, 2.5, 3])
    assert trades == pytest.approx([2.0])


def test_costs_charged_on_both_sides():
    eq, trades = simulate(frame([10, 10]), pd.Series([True, False]), Costs(0.01, 0.02))
    assert eq.iloc[-1] == pytest.approx(0.99 * 0.98)
    assert trades == pytest.approx([0.99 * 0.98 - 1])


def test_open_position_is_closed_on_last_day():
    eq, trades = simulate(frame([10, 10], [10, 20]), pd.Series([True, True]), Costs(0, 0.1))
    assert eq.iloc[-1] == pytest.approx(1.8)
    assert len(trades) == 1


def test_no_lookahead():
    # 마지막 날 급등으로 신호가 켜져도 그날은 살 수 없다.
    p = frame([10, 9, 8, 7, 6, 5], [10, 9, 8, 7, 6, 100])
    assert signal(p["Close"], 2, 3).iloc[-1]
    assert backtest(p, FREE, 2, 3).loc["이동평균 전략", "거래수"] == 0


def test_mdd_counts_loss_from_starting_capital():
    eq = pd.Series([0.8, 1.0, 0.9], index=pd.bdate_range("2024-01-01", periods=3))
    assert stats(eq, [])["MDD"] == pytest.approx(-0.2)


def test_uptrend_matches_buy_and_hold():
    r = backtest(frame(list(range(10, 110))), KR, 5, 20)
    assert r.loc["이동평균 전략", "총수익률"] == pytest.approx(r.loc["그냥 보유", "총수익률"])


def test_bad_input():
    with pytest.raises(ValueError):
        signal(pd.Series([1.0]), 60, 20)
    with pytest.raises(ValueError):
        backtest(frame([1, 2, 3]), FREE)


def test_costs_by_market():
    assert costs_for("005930.KS") is KR
    assert costs_for("SPY") is US
