"""개별주 전략 백테스트.

지금의 우량주로 과거를 돌리면 결과가 부풀려지므로(생존 편향) 2014년 말 당시의 대형주를 쓴다.
목록은 당시 시가총액 상위권을 근사한 것이다. 규칙은 결과를 보기 전에 고정했다.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from backtest import KR, US, load
from daytrade import KR_ETF
from momentum import month_ends, period_stats, simulate
from research import win_probability

START = "2015-01-01"
TOP = 5
US_2014 = ("AAPL XOM MSFT BRK-B GOOGL JNJ WFC WMT GE PG JPM CVX PFE VZ ORCL BAC KO T META MRK "
           "C INTC DIS AMZN IBM V PEP CSCO HD GILD").split()
KR_2014 = [c + ".KS" for c in (
    "005930 005380 000660 015760 005490 035420 012330 032830 055550 105560 000270 017670 051910 096770 028260 "
    "018260 033780 034220 086790 003550 030200 090430 051900 000810 010130 035250 139480 009540 066570 006400").split()]
FACTORS = {"SPY": "S&P 500", "MTUM": "모멘텀", "QUAL": "우량(고ROE·저부채)", "VLUE": "저평가", "USMV": "저변동성"}


def stock_momentum(close: pd.DataFrame, top: int) -> pd.DataFrame:
    """최근 12개월에서 직전 1개월을 뺀 수익률 상위 종목을 1/top씩. 0 이하면 그 몫은 현금."""
    ret = (close.shift(21) / close.shift(252) - 1).loc[month_ends(close.index)]
    ret = ret[ret.notna().sum(axis=1) >= top]
    return ((ret.rank(axis=1, ascending=False, method="first") <= top) & (ret > 0)) / top


def random_picks(close: pd.DataFrame, size: int, n: int = 5000) -> np.ndarray:
    """size개를 무작위로 골라 첫날 같은 금액씩 사서 계속 보유했을 때의 총수익률(비용 제외)."""
    growth = (close.iloc[-1] / close.iloc[0]).dropna().to_numpy()
    rng = np.random.default_rng(0)
    picks = rng.random((n, len(growth))).argsort(axis=1)[:, :size]
    return growth[picks].mean(axis=1) - 1


def prices(tickers: list[str], start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    with ThreadPoolExecutor(8) as ex:
        data = dict(zip(tickers, ex.map(lambda t: load(t, start, None), tickers)))
    o, c = (pd.DataFrame({t: d[k] for t, d in data.items()}) for k in ("Open", "Close"))
    # 거래가 없던 날은 직전 종가로 채운다. 상장 전은 비워 둔다
    c = c.ffill()
    return o.where(o > 0).fillna(c), c


def line(name: str, eq: pd.Series) -> str:
    parts = [period_stats(eq), period_stats(eq, None, "2020"), period_stats(eq, "2021", None)]
    r = parts[0]
    return (f"  {name}: 연 {r['연수익률']:+.1%} (~2020 {parts[1]['연수익률']:+.1%}, 2021~ {parts[2]['연수익률']:+.1%}), "
            f"MDD {r['MDD']:.0%}, 수익/변동성 {r['수익/변동성']:.2f}")


def market(title: str, universe: list[str], index: str, costs, index_costs) -> None:
    o, c = prices([index] + universe, "2013-11-01")
    ok = c[index].notna()
    o, c = o[ok], c[ok]
    so, sc = o[universe], c[universe]
    mom = stock_momentum(sc, TOP)
    mom = mom[mom.index >= pd.Timestamp("2014-12-20", tz=mom.index.tz)]
    mom = mom[mom.index < c.index[-1]]
    listed = sc.loc[mom.index].notna()
    equal = listed.div(listed.sum(axis=1), axis=0)
    # simulate는 빈 값을 계산하지 못한다. 상장 전 종목은 비중이 0이라 가격을 1로 둬도 영향이 없다
    fo, fc = so.fillna(1.0), sc.fillna(1.0)
    m, turnover = simulate(fo, fc, mom, costs)
    e, _ = simulate(fo, fc, equal, costs)
    hold, _ = simulate(o[[index]], c[[index]], pd.DataFrame({index: 1.0}, index=mom.index[:1]), index_costs)
    print(f"\n[{title}] {m.index[0]:%Y-%m-%d} ~ {m.index[-1]:%Y-%m-%d}")
    print(line(f"모멘텀 상위 {TOP}개", m) + f", 연 회전율 {turnover:.0%}")
    print(line(f"{len(universe)}종목 균등", e))
    print(line(f"지수({index})", hold))
    print(f"  모멘텀이 이길 확률(재표본): 지수 상대 {win_probability(m, hold):.0%}, 균등 상대 {win_probability(m, e):.0%}")
    part = sc.loc[m.index[0]:]
    best = (part.iloc[-1] / part.iloc[0]).sort_values(ascending=False).index[:2]
    print("  규칙을 바꾸면:")
    for label, top, drop in (("상위 3개", 3, []), ("상위 10개", 10, []), (f"{best[0]} 제외", TOP, best[:1]),
                             (f"{best[0]}, {best[1]} 제외", TOP, best)):
        keep = [t for t in universe if t not in drop]
        w = stock_momentum(sc[keep], top).reindex(mom.index).fillna(0.0)
        print("  " + line(label, simulate(fo[keep], fc[keep], w, costs)[0]))
    idx = c[index].loc[m.index[0]:]
    base = idx.iloc[-1] / idx.iloc[0] - 1
    r = random_picks(part, 4)
    print(f"  무작위 4종목 보유: 지수({base:+.0%})를 이긴 비율 {(r > base).mean():.0%}, 중간값 {np.median(r):+.0%}, "
          f"하위 10% {np.quantile(r, .1):+.0%}, 상위 10% {np.quantile(r, .9):+.0%}")
    g = (part.iloc[-1] / part.iloc[0] - 1).dropna().sort_values(ascending=False)
    print(f"  개별 종목: 지수를 이긴 종목 {(g > base).sum()}/{len(g)}, 손실 종목 {(g < 0).sum()}/{len(g)}, "
          f"상위 {', '.join(f'{t} {v:+.0%}' for t, v in g.head(3).items())}")


def main() -> None:
    market("미국 2014년 말 대형주 30", US_2014, "SPY", US, US)
    market("한국 2014년 말 대형주 30", KR_2014, "069500.KS", KR, KR_ETF)
    _, c = prices(list(FACTORS), "2013-11-01")
    c = c.dropna().loc[START:]
    print(f"\n[개별주 전략을 실제로 운용한 ETF] {c.index[0]:%Y-%m-%d} ~")
    for t, name in FACTORS.items():
        print(line(f"{t} {name}", c[t] / c[t].iloc[0]))


if __name__ == "__main__":
    main()
