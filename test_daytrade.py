import pandas as pd
import pytest

from backtest import Costs
from daytrade import net, opening_range, summary, volatility_breakout


def bars(rows, index):
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=pd.DatetimeIndex(index), dtype=float)


def hours(day, n):
    return pd.date_range(f"{day} 09:00", periods=n, freq="h")


def test_opening_range_fill_price():
    # 1일: 장중 돌파는 고점 가격, 2일: 갭으로 넘은 봉은 시가, 3일: 돌파 없음
    rows = [[10, 10, 9, 10], [10, 11, 9, 10.5], [10.5, 12, 10, 11],
            [10, 10, 9, 10], [12, 13, 11, 12], [12, 12, 9, 9],
            [10, 10, 9, 10], [9, 10, 9, 9], [9, 9, 9, 9]]
    r = opening_range(bars(rows, hours("2024-01-01", 3).append([hours("2024-01-02", 3), hours("2024-01-03", 3)])))
    assert r.iloc[0] == pytest.approx(0.1)
    assert r.iloc[1] == pytest.approx(-0.25)
    assert pd.isna(r.iloc[2])


def test_volatility_breakout_uses_previous_range():
    d = bars([[10, 12, 8, 10], [10, 13, 9, 12.6], [10, 11, 9, 10], [10, 10.5, 9, 10]],
             pd.bdate_range("2024-01-01", periods=4))
    r = volatility_breakout(d, 0.5)  # 돌파 가격 12, 12, 11
    assert r.iloc[0] == pytest.approx(0.05)
    assert r.iloc[1:].isna().all()


def test_costs_only_on_trading_days():
    g = pd.Series([0.0, float("nan"), 0.0], index=pd.bdate_range("2024-01-01", periods=3))
    assert net(g, Costs(0.01, 0.01)).iloc[0] == pytest.approx(0.99 ** 2 - 1)
    s = summary(g, Costs(0.01, 0.01))
    assert s["MDD"] == pytest.approx(0.99 ** 4 - 1)
    assert s["수익 난 날"] == 0
