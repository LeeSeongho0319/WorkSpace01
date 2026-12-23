from datetime import date

import numpy as np
import pandas as pd
import pytest

from backtest import KR
from picks import INDEX, rank, shares, top_companies, track


def test_universe_drops_preferred_and_sorts():
    q = [dict(symbol=s, marketCap=c, quoteType="EQUITY", shortName="x") for s, c in
         (("000660.KS", 5), ("005930.KS", 9), ("005935.KS", 8), ("02826K.KS", 7), ("111110.KQ", None))]
    assert list(top_companies(q, 2).items()) == [("005930.KS", "삼성전자"), ("000660.KS", "SK하이닉스")]


def test_rank_ignores_current_month():
    idx = pd.bdate_range("2025-01-01", "2026-12-23")
    n = np.arange(len(idx))
    c = pd.DataFrame({f"S{i}": (1 + i * 1e-4) ** n for i in range(-2, 7)}, index=idx)
    when, ret, chosen = rank(c, date(2026, 12, 23))
    assert when == pd.Timestamp("2026-11-30")
    assert chosen == ["S6", "S5", "S4", "S3", "S2"]
    c.loc["2026-12-01":, "S-2"] = 1e6
    assert rank(c, date(2026, 12, 23))[2] == chosen


def test_shares_round_down():
    assert shares(500, {"A": 30.0, "B": 101.0}) == {"A": 3, "B": 0}


def test_track_starts_after_recording_and_switches():
    idx = pd.bdate_range("2026-01-01", periods=6)  # 1,2,5,6,7,8일
    c = pd.DataFrame({"A": [1, 1, 2, 4, 8, 8], "B": [1, 1, 1, 1, 1, 2], INDEX: [1, 9, 10, 10, 10, 11]},
                     index=idx, dtype=float)
    j = {"2026-01": {"recorded": "2026-01-02", "picks": {"A": "a"}},
         "2026-02": {"recorded": "2026-01-06", "picks": {"B": "b"}}}
    start, mine, index = track(j, c)
    assert start == pd.Timestamp("2026-01-05")
    first = (1 - KR.buy / 5) * (1 + 3 / 5)  # A: 2 -> 8
    assert mine == pytest.approx(first * (1 - (KR.buy + KR.sell) / 5) * (1 + 1 / 5) - 1)
    assert index == pytest.approx(.1)
    assert track({"2026-01": {"recorded": "2026-01-08", "picks": {"A": "a"}}}, c) is None
