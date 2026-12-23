import pandas as pd
import pytest

from backtest import Costs
from momentum import compare, momentum_weights, period_stats, rebalance, simulate

FREE = Costs(0, 0)


def frame(data, start="2024-01-29"):
    n = len(next(iter(data.values())))
    return pd.DataFrame(data, index=pd.bdate_range(start, periods=n), dtype=float)


def test_picks_top_and_leaves_losers_in_cash():
    # 1/31이 월말. A 상승, B 소폭 상승, C 하락
    c = frame({"A": [10, 11, 20], "B": [10, 10, 11], "C": [10, 9, 8]})
    assert momentum_weights(c, 2, 1).loc["2024-01-31"].tolist() == [1, 0, 0]
    assert momentum_weights(c, 2, 3).loc["2024-01-31"].tolist() == pytest.approx([1 / 3, 1 / 3, 0])


def test_trades_at_next_open_not_signal_day():
    c = frame({"A": [10, 10, 10, 30]})
    o = frame({"A": [10, 10, 10, 20]})
    w = pd.DataFrame({"A": [1.0]}, index=[c.index[2]])
    eq, _ = simulate(o, c, w, FREE)
    assert list(eq.index) == [c.index[3]]
    assert eq.iloc[0] == pytest.approx(1.5)


def test_rebalance_costs_balance():
    held = pd.Series({"A": 1.0, "B": 0.0})
    new, cash, traded = rebalance(held, pd.Series({"A": 0.5, "B": 0.5}), 0.0, Costs(0.01, 0.02))
    sold, bought = 1 - new["A"], new["B"]
    assert new["A"] == pytest.approx(new["B"])
    assert cash == pytest.approx(0)
    assert new.sum() == pytest.approx(1 - bought * 0.01 - sold * 0.02)
    assert traded == pytest.approx(sold + bought)


def test_future_prices_do_not_change_past_equity():
    a = [10 + i * 0.1 for i in range(80)]
    b = [20 - i * 0.05 for i in range(80)]
    full = frame({"A": a, "B": b})
    changed = full.copy()
    changed.iloc[60:, 0] = 1.0
    x, _ = compare(full, full, 10, 1, "A", FREE)
    y, _ = compare(changed, changed, 10, 1, "A", FREE)
    cut = full.index[59]
    pd.testing.assert_frame_equal(x.loc[:cut], y.loc[:cut])


def test_periods_compound_to_total():
    idx = pd.bdate_range("2023-12-01", periods=60)
    eq = pd.Series([1.01 ** i for i in range(60)], index=idx)
    first, second = period_stats(eq, None, "2023"), period_stats(eq, "2024", None)
    total = (1 + first["총수익률"]) * (1 + second["총수익률"]) - 1
    assert total == pytest.approx(period_stats(eq)["총수익률"])


def test_bad_input():
    with pytest.raises(ValueError):
        momentum_weights(frame({"A": [1, 2]}), 1, 2)
    with pytest.raises(ValueError):
        compare(frame({"A": [1, 2]}), frame({"A": [1, 2]}), 5, 1, "A", FREE)
