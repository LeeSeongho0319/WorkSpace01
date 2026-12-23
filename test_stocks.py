import numpy as np
import pandas as pd
import pytest

from stocks import random_picks, stock_momentum


def frame(n=300):
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"UP": 1.002 ** np.arange(n), "FLAT": 1.0 + np.arange(n) * 1e-5,
                         "DOWN": .999 ** np.arange(n)}, index=idx)


def test_picks_winners_and_holds_cash_for_losers():
    c = frame()
    assert stock_momentum(c, 1).iloc[-1].tolist() == [1, 0, 0]
    assert stock_momentum(c, 3).iloc[-1].tolist() == pytest.approx([1 / 3, 1 / 3, 0])


def test_ignores_last_month_and_unlisted():
    c = frame()
    c.iloc[-15:, 2] = 100.0
    assert stock_momentum(c, 1).iloc[-1]["DOWN"] == 0
    c["NEW"] = np.nan
    assert stock_momentum(c, 3)["NEW"].eq(0).all()


def test_random_picks():
    c = pd.DataFrame({"A": [1., 3.], "B": [1., 1.]})
    assert random_picks(c, 2, 10) == pytest.approx(1.0)
    assert set(random_picks(c, 1, 200)) == {0.0, 2.0}
