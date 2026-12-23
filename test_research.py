import numpy as np
import pandas as pd
import pytest

from backtest import Costs
from research import COLS, candidates, choose, simulate, synthetic_2x, win_probability

FREE = Costs(0, 0)


def prices(n=700, **over):
    idx = pd.bdate_range("2020-01-01", periods=n)
    rng = np.random.default_rng(1)
    p = pd.DataFrame(np.exp(rng.normal(0, .01, (n, 4)).cumsum(axis=0)), index=idx, columns=COLS)
    return p.assign(**over)


def fixed(p, *w):
    return pd.DataFrame([w] * len(p), index=p.index, columns=COLS, dtype=float)


def test_weights_are_valid():
    for name, w in candidates(prices()).items():
        w = w.dropna()
        assert np.allclose(w.sum(axis=1), 1), name
        assert (w >= -1e-12).all().all(), name


def test_hold_matches_price_and_final_tax():
    p = prices()
    eq, _ = simulate(p, fixed(p, 1, 0, 0, 0), FREE, 0)
    gain = p["SPY"].iloc[-1] / p["SPY"].loc[eq.index[0]]
    assert eq.iloc[-1] == pytest.approx(gain)
    p["SPY"] = np.linspace(1, 3, len(p))
    gain = p["SPY"].iloc[-1] / p["SPY"].loc[eq.index[0]]
    assert simulate(p, fixed(p, 1, 0, 0, 0), FREE, .2)[0].iloc[-1] == pytest.approx(1 + (gain - 1) * .8)


def test_switch_pays_tax_next_year():
    p = prices(SPY=1.0, SPY2X=1.0, BOND=1.0, GOLD=1.0)
    p.loc["2020-06-01":, "SPY"] = 2.0
    w = fixed(p, 1, 0, 0, 0)
    w.loc["2020-08-01":] = [0, 0, 1, 0]
    eq, _ = simulate(p, w, FREE, .2)
    assert eq.loc["2020-12-31"] == pytest.approx(2)
    assert eq.iloc[-1] == pytest.approx(1.8)


def test_no_lookahead():
    p = prices()
    q = p.copy()
    q.iloc[500:] *= 3
    for name in candidates(p):
        a, b = (simulate(x, candidates(x)[name], FREE, 0)[0].iloc[:200] for x in (p, q))
        pd.testing.assert_series_equal(a, b)


def test_synthetic_2x_daily():
    s = synthetic_2x(pd.Series([100., 101.]), pd.Series([0., 0.]))
    assert s.iloc[1] == pytest.approx(1.02 - .0095 / 252)


def test_choose_respects_drawdown_limit():
    t = {"SPY 보유": {"MDD": -.5, "세후": .05}, "위험": {"MDD": -.7, "세후": .2}, "적당": {"MDD": -.4, "세후": .08}}
    assert choose(t) == "적당"


def test_win_probability_extremes():
    i = pd.bdate_range("2020-01-01", periods=600)
    a, b = pd.Series(1.001 ** np.arange(600), i), pd.Series(1.0, i)
    assert win_probability(a, b) == 1 and win_probability(b, a) == 0
