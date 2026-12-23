"""ETF 모멘텀 분산 전략 백테스트.

규칙: 매월 마지막 거래일 종가로 최근 수익률을 계산해 상위 N개를 1/N씩 보유한다.
상위에 들어도 수익률이 0 이하면 그 몫은 현금으로 둔다. 체결은 다음 거래일 시가.
"""
import argparse

import pandas as pd

from backtest import US, Costs, load, stats

# 미국·선진국·신흥국 주식, 나스닥, 부동산, 장기·중기 국채, 금, 원자재
UNIVERSE = ["SPY", "QQQ", "EFA", "EEM", "VNQ", "TLT", "IEF", "GLD", "DBC"]


def month_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    days = index.to_series()
    return pd.DatetimeIndex(days.groupby([index.year, index.month]).max())


def momentum_weights(close: pd.DataFrame, lookback: int, top: int) -> pd.DataFrame:
    """월말 날짜별 목표 비중. 합이 1보다 작으면 나머지는 현금."""
    if lookback < 1 or not 1 <= top <= close.shape[1]:
        raise ValueError("lookback >= 1, 1 <= top <= 종목 수 이어야 합니다")
    ret = close / close.shift(lookback) - 1
    ret = ret.loc[month_ends(close.index)].dropna()
    picked = (ret.rank(axis=1, ascending=False, method="first") <= top) & (ret > 0)
    return picked / top


def rebalance(held: pd.Series, weights: pd.Series, cash: float, costs: Costs) -> tuple[pd.Series, float, float]:
    """평가금액 held를 목표 비중으로 맞춘다. (새 평가금액, 현금, 거래금액)을 돌려준다."""
    total = held.sum() + cash
    after = total
    for _ in range(20):  # 비용을 뺀 자산 기준으로 비중을 맞춘다
        diff = weights * after - held
        after = total - diff.clip(lower=0).sum() * costs.buy + diff.clip(upper=0).sum() * costs.sell
    new = weights * after
    return new, after - new.sum(), (new - held).abs().sum()


def simulate(open_: pd.DataFrame, close: pd.DataFrame, signals: pd.DataFrame,
             costs: Costs) -> tuple[pd.Series, float]:
    """signals의 날짜 다음 거래일 시가에 리밸런싱한다. (일별 자산, 연간 회전율)을 돌려준다."""
    orders = signals.reindex(close.index).shift(1)
    first = close.index.get_loc(signals.index[0]) + 1
    shares, cash, traded = pd.Series(0.0, index=close.columns), 1.0, 0.0
    equity = {}
    for day in close.index[first:]:
        want = orders.loc[day]
        if want.notna().all():
            value = shares * open_.loc[day]
            before = value.sum() + cash
            value, cash, amount = rebalance(value, want, cash, costs)
            shares = value / open_.loc[day]
            traded += amount / before
        equity[day] = (shares * close.loc[day]).sum() + cash
    equity = pd.Series(equity)
    return equity, traded / 2 / (len(equity) / 252)


def compare(open_: pd.DataFrame, close: pd.DataFrame, lookback: int, top: int, benchmark: str,
            costs: Costs) -> tuple[pd.DataFrame, dict[str, float]]:
    """같은 기간의 세 방식을 비교한다. (방식별 일별 자산, 방식별 회전율)을 돌려준다."""
    momentum = momentum_weights(close, lookback, top)
    # 마지막 날의 신호는 체결할 다음 날이 없다
    momentum = momentum[momentum.index < close.index[-1]]
    if momentum.empty:
        raise ValueError(f"데이터가 부족합니다: {len(close)}일 (모멘텀 기간 {lookback}일)")
    equal = momentum * 0 + 1 / close.shape[1]
    hold = momentum.iloc[:1] * 0
    hold[benchmark] = 1.0
    curves, turnover = {}, {}
    for name, w in {"모멘텀": momentum, "전체 균등분산": equal, f"{benchmark} 보유": hold}.items():
        curves[name], turnover[name] = simulate(open_, close, w, costs)
    return pd.DataFrame(curves), turnover


def period_stats(equity: pd.Series, start: str | None = None, end: str | None = None) -> dict:
    """전체 자산 곡선에서 구간을 잘라 그 직전 자산을 1로 놓고 계산한다."""
    part = equity.loc[start:end]
    before = equity.loc[equity.index < part.index[0]]
    part = part / (before.iloc[-1] if len(before) else 1.0)
    daily = part.pct_change().dropna()
    s = stats(part, [])
    return {k: s[k] for k in ("총수익률", "연수익률", "MDD")} | {
        "수익/변동성": daily.mean() / daily.std() * 252 ** 0.5}


def main() -> None:
    p = argparse.ArgumentParser(description="ETF 모멘텀 분산 전략 백테스트")
    p.add_argument("tickers", nargs="*", default=UNIVERSE)
    p.add_argument("--start", default="2006-03-01")
    p.add_argument("--end")
    p.add_argument("--lookback", type=int, default=252, help="모멘텀 계산 기간(거래일)")
    p.add_argument("--top", type=int, default=3)
    p.add_argument("--benchmark", default="SPY")
    p.add_argument("--sweep", action="store_true", help="기간과 종목 수를 바꿔가며 민감도 확인")
    a = p.parse_args()
    if a.benchmark not in a.tickers:
        p.error("--benchmark는 종목 목록에 있어야 합니다")

    data = {t: load(t, a.start, a.end) for t in a.tickers}
    open_, close = (pd.DataFrame({t: d[c] for t, d in data.items()}) for c in ("Open", "Close"))
    ok = (open_.notna() & close.notna()).all(axis=1)
    open_, close = open_[ok], close[ok]

    curves, turnover = compare(open_, close, a.lookback, a.top, a.benchmark, US)
    first, last = curves.index[0], curves.index[-1]
    periods = [(None, None)] + [(s, e) for s, e in (("2007", "2014"), ("2015", "2020"), ("2021", None))
                                if len(curves.loc[s:e]) > 20]
    print(f"모멘텀 {a.lookback}일, 상위 {a.top}개 / {', '.join(a.tickers)}")
    for s, e in periods:
        print(f"\n[{s or f'{first:%Y-%m-%d}'} ~ {e or f'{last:%Y-%m-%d}'}]")
        for name in curves:
            r = period_stats(curves[name], s, e)
            print(f"  {name}: 총 {r['총수익률']:+.0%}, 연 {r['연수익률']:+.1%}, MDD {r['MDD']:.1%}, "
                  f"수익/변동성 {r['수익/변동성']:.2f}")
    print("\n연간 회전율: " + ", ".join(f"{k} {v:.0%}" for k, v in turnover.items()))

    if a.sweep:
        print("\n민감도 (같은 시작일)")
        for lookback in (63, 126, 189, 252):
            for top in (1, 2, 3, 4):
                if top > len(a.tickers):
                    continue
                w = momentum_weights(close, lookback, top)
                w = w[(w.index >= momentum_start(close, 252)) & (w.index < close.index[-1])]
                r = period_stats(simulate(open_, close, w, US)[0])
                print(f"  {lookback:>3}일 상위 {top}개: 연 {r['연수익률']:+.1%}, MDD {r['MDD']:.1%}, "
                      f"수익/변동성 {r['수익/변동성']:.2f}")


def momentum_start(close: pd.DataFrame, lookback: int) -> pd.Timestamp:
    return momentum_weights(close, lookback, 1).index[0]


if __name__ == "__main__":
    main()
