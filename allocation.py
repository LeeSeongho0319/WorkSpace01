"""비중별 월 적립 백테스트. 봇과 같이 매수만으로 비중을 맞춘다(소수점 매수 가정)."""
import pandas as pd

from backtest import US, load
from momentum import month_ends

ASSETS = ["SPY", "IEF", "GLD"]  # 봇이 사는 SPYM, IEF, GLDM과 같은 지수·자산의 역사가 긴 ETF
MIXES = [(1, 0, 0), (0.9, 0.05, 0.05), (0.8, 0.1, 0.1), (0.7, 0.2, 0.1), (0.6, 0.3, 0.1)]


def accumulate(close: pd.DataFrame, weights) -> tuple[int, float, float]:
    """매달 1씩 적립. (개월 수, 최종 평가액, 적립금 효과를 뺀 MDD)"""
    w = pd.Series(weights, index=close.columns, dtype=float)
    ends, shares = set(month_ends(close.index)), w * 0
    months, growth, prev, buy, curve = 0, 1.0, 0.0, False, [1.0]
    for day, price in close.iterrows():
        value = shares * price
        if prev:
            growth *= value.sum() / prev
            curve.append(growth)
        if buy:
            months += 1
            gap = (w * (value.sum() + 1) - value).clip(lower=0)
            shares = shares + gap / gap.sum() * (1 - US.buy) / price
        buy, prev = day in ends, (shares * price).sum()
    curve = pd.Series(curve)
    return months, prev, (curve / curve.cummax() - 1).min()


def irr(months: int, final: float) -> float:
    """월초 1씩 적립해 final이 되는 연수익률."""
    lo, hi = -0.5, 0.5
    for _ in range(100):
        r = (lo + hi) / 2
        lo, hi = (r, hi) if sum((1 + r) ** k for k in range(1, months + 1)) < final else (lo, r)
    return (1 + lo) ** 12 - 1


if __name__ == "__main__":
    prices = pd.DataFrame({t: load(t, "2004-12-01", None)["Close"] for t in ASSETS}).dropna()
    for start in (None, "2015-01-01"):
        part = prices.loc[start:]
        print(f"\n{part.index[0]:%Y-%m-%d} ~ {part.index[-1]:%Y-%m-%d}")
        for mix in MIXES:
            n, final, mdd = accumulate(part, mix)
            print("  " + " / ".join(f"{a} {m:.0%}" for a, m in zip(ASSETS, mix)) +
                  f": 원금의 {final / n:.2f}배, 연 {irr(n, final):+.1%}, MDD {mdd:.1%}")
