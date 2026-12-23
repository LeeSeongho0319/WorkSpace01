"""저회전 전략 탐색. 앞 기간에서 하나만 고르고, 뒤 기간은 채점에만 쓴다.

선정 기준(결과를 보기 전에 고정): 학습 기간 MDD가 SPY 보유보다 나쁘지 않은 후보 중 세후 연수익률 1위.
신호는 월말 종가, 체결은 다음 거래일 종가. 목표와 5%p 넘게 벌어졌을 때만 매매한다.
"""
import numpy as np
import pandas as pd

from backtest import US, Costs, load
from momentum import month_ends

SPLIT = "2014-01-01"
TAX = 0.22  # 해외주식 양도소득세. 연 250만원 공제는 반영하지 않아 실제보다 불리하다
BAND = 0.05
FUND_FEE = 0.0095  # 2배 ETF 운용보수 수준
COLS = ["SPY", "SPY2X", "BOND", "GOLD"]


def synthetic_2x(price: pd.Series, rate: pd.Series) -> pd.Series:
    """매일 2배를 추종하는 ETF. 빌린 돈의 이자(단기금리)와 보수를 뺀다."""
    r = 2 * price.pct_change() - rate.shift(1) / 252 - FUND_FEE / 252
    return (1 + r.fillna(0)).cumprod()


def exposure(e) -> pd.DataFrame:
    """주식 노출 e(0~2)를 SPY와 2배 ETF로 만들고 남는 돈은 채권에 둔다."""
    two = (e - 1).clip(lower=0)
    spy = e.where(e <= 1, 2 - e)
    return pd.DataFrame({"SPY": spy, "SPY2X": two, "BOND": 1 - spy - two, "GOLD": 0.0})


def candidates(p: pd.DataFrame, trend_days: int = 200) -> dict[str, pd.DataFrame]:
    up = (p["SPY"] > p["SPY"].rolling(trend_days).mean()).astype(float)
    vol = p["SPY"].pct_change().rolling(60).std() * 252 ** 0.5

    def fixed(*w):
        return pd.DataFrame([w] * len(p), index=p.index, columns=COLS, dtype=float)

    def mix_trend(two, bond, gold):
        # 하락 추세면 2배 ETF 몫을 채권으로 옮긴다
        return pd.DataFrame({"SPY": 0.0, "SPY2X": two * up, "BOND": bond + two * (1 - up), "GOLD": gold})

    return {
        "SPY 보유": fixed(1, 0, 0, 0),
        "분산 60/30/10": fixed(.6, 0, .3, .1),
        "분산 80/10/10": fixed(.8, 0, .1, .1),
        "레버리지 분산 90/40/15": fixed(0, .45, .40, .15),
        "레버리지 분산 100/35/15": fixed(0, .50, .35, .15),
        "레버리지 분산 120/25/15": fixed(0, .60, .25, .15),
        "추세 1배": exposure(up),
        "추세 1.5배": exposure(up * 1.5),
        "추세 2배": exposure(up * 2),
        "변동성 목표 15%": exposure((.15 / vol).clip(upper=2)),
        "변동성 목표 20%": exposure((.20 / vol).clip(upper=2)),
        "추세+레버리지 분산 100/35/15": mix_trend(.50, .35, .15),
        "추세+레버리지 분산 120/25/15": mix_trend(.60, .25, .15),
    }


def simulate(p: pd.DataFrame, target: pd.DataFrame, costs: Costs, tax: float) -> tuple[pd.Series, float]:
    """(일별 자산, 연간 회전율). 연간 순실현이익에 과세하고 마지막 날 전부 판다."""
    signal = target[COLS].loc[month_ends(p.index)].reindex(p.index).shift(1).to_numpy()
    price, years = p[COLS].to_numpy(), p.index.year
    shares, basis = np.zeros(4), np.zeros(4)
    first = np.flatnonzero(~np.isnan(signal).any(axis=1))[0]
    cash, realized, traded, equity = 1.0, 0.0, 0.0, []
    for i in range(first, len(p)):
        value = shares * price[i]
        if i > first and years[i] != years[i - 1]:
            # 세금만큼 모든 자산을 같은 비율로 줄인다
            keep = 1 - max(0.0, realized) * tax / value.sum()
            shares, basis, value, realized = shares * keep, basis * keep, value * keep, 0.0
        want = signal[i]
        total = value.sum() + cash
        if not np.isnan(want).any() and np.abs(want - value / total).max() > BAND:
            after = total
            for _ in range(20):
                diff = want * after - value
                after = total - diff.clip(0).sum() * costs.buy + diff.clip(max=0).sum() * costs.sell
            sold = np.divide(-diff.clip(max=0), value, out=np.zeros(4), where=value > 0)
            realized += (sold * (value * (1 - costs.sell) - basis)).sum()
            basis = basis * (1 - sold) + diff.clip(0) * (1 + costs.buy)
            value, cash = want * after, 0.0
            shares = value / price[i]
            traded += np.abs(diff).sum() / total
        equity.append(value.sum() + cash)
    end = value.sum() * (1 - costs.sell)
    equity[-1] = end - max(0.0, realized + end - basis.sum()) * tax
    return pd.Series(equity, index=p.index[first:]), traded / 2 / (len(equity) / 252)


def score(p: pd.DataFrame, target: pd.DataFrame, start: str, end: str | None) -> dict:
    """구간마다 새로 1을 투자한 것으로 계산한다. 지표는 그 이전 데이터도 쓴다."""
    part = p.loc[start:end]
    eq, turnover = simulate(part, target.loc[part.index], US, TAX)
    gross, _ = simulate(part, target.loc[part.index], US, 0.0)
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    r = gross.pct_change().dropna()
    return {"세후": eq.iloc[-1] ** (1 / years) - 1, "세전": gross.iloc[-1] ** (1 / years) - 1,
            "MDD": (gross / gross.cummax().clip(lower=1) - 1).min(),
            "효율": r.mean() / r.std() * 252 ** .5, "회전율": turnover, "curve": gross}


def choose(train: dict[str, dict], benchmark: str = "SPY 보유") -> str:
    ok = {n: s for n, s in train.items() if s["MDD"] >= train[benchmark]["MDD"]}
    return max(ok, key=lambda n: ok[n]["세후"])


def win_probability(a: pd.Series, b: pd.Series, n: int = 5000, block: int = 12) -> float:
    """월수익률을 1년 단위 블록으로 다시 뽑았을 때 a가 b를 이기는 비율."""
    m = np.log(pd.DataFrame({"a": a, "b": b}).resample("ME").last()).diff().dropna()
    d = (m["a"] - m["b"]).to_numpy()
    rng = np.random.default_rng(0)
    starts = rng.integers(0, len(d), (n, -(-len(d) // block)))
    idx = (starts[..., None] + np.arange(block)) % len(d)
    return float((d[idx].reshape(n, -1)[:, :len(d)].sum(axis=1) > 0).mean())


def get_prices() -> tuple[pd.DataFrame, pd.Series]:
    # 긴 기간을 보려고 채권은 VFITX(중기국채 펀드), 금은 선물 가격을 쓴다
    raw = {n: load(t, "2000-08-30", None)["Close"] for n, t in
           {"SPY": "SPY", "BOND": "VFITX", "GOLD": "GC=F", "RATE": "^IRX", "SSO": "SSO"}.items()}
    raw = pd.DataFrame({k: v.set_axis(v.index.tz_localize(None).normalize()) for k, v in raw.items()})
    raw = raw[raw["SPY"].notna()]
    raw[["BOND", "GOLD", "RATE"]] = raw[["BOND", "GOLD", "RATE"]].ffill(limit=5)
    raw = raw.dropna(subset=["SPY", "BOND", "GOLD", "RATE"])
    raw["SPY2X"] = synthetic_2x(raw["SPY"], raw["RATE"] / 100)
    return raw[COLS], raw["SSO"].dropna()


def row(name: str, s: dict) -> str:
    return (f"  {name}: 세후 연 {s['세후']:+.1%} (세전 {s['세전']:+.1%}), MDD {s['MDD']:.1%}, "
            f"수익/변동성 {s['효율']:.2f}, 회전율 {s['회전율']:.0%}")


def main() -> None:
    p, sso = get_prices()
    both = p["SPY2X"].loc[sso.index[0]:].reindex(sso.index).dropna()
    years = (both.index[-1] - both.index[0]).days / 365.25
    print(f"2배 ETF 모형 점검 ({both.index[0]:%Y-%m} ~): 모형 연 {(both.iloc[-1] / both.iloc[0]) ** (1 / years) - 1:+.1%}, "
          f"실제 SSO 연 {(sso.iloc[-1] / sso.iloc[0]) ** (1 / years) - 1:+.1%}")

    c = candidates(p)
    begin, before = "2001-09-01", str(pd.Timestamp(SPLIT) - pd.Timedelta(days=1))[:10]
    train = {n: score(p, w, begin, before) for n, w in c.items()}
    print(f"\n[학습 {begin} ~ {before}]")
    for n, s in train.items():
        print(row(n, s))
    best = choose(train)
    print(f"\n선정: {best}")

    print(f"\n[검증 {SPLIT} ~ {p.index[-1]:%Y-%m-%d}]")
    test = {n: score(p, w, SPLIT, None) for n, w in c.items()}
    for n, s in test.items():
        print(row(("★ " if n == best else "") + n, s))
    print(f"\n검증 기간에서 '{best}'가 SPY 보유를 이길 확률(재표본): "
          f"{win_probability(test[best]['curve'], test['SPY 보유']['curve']):.0%}")

    print("\n[추세 기간을 바꿨을 때, 검증 기간]")
    for d in (100, 150, 200, 250):
        print(row(f"{d}일 {best}", score(p, candidates(p, d)[best], SPLIT, None)))


if __name__ == "__main__":
    main()
