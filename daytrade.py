"""단타 전략 백테스트. 두 전략 모두 장중에 사서 그날 마감에 판다.

- 장 초반 돌파: 첫 1시간 고점을 넘으면 매수 (1시간봉, 최근 약 2년)
- 변동성 돌파: 시가 + K x 전일 고저폭을 넘으면 매수 (일봉, 장기간)
체결가는 돌파 가격, 이미 넘어선 채 시작한 봉이면 그 봉의 시가로 본다.
"""
import argparse

import pandas as pd

from backtest import KR, SLIPPAGE, US, Costs, load

KR_ETF = Costs(buy=KR.buy, sell=0.00015 + SLIPPAGE)  # 국내 상장 ETF는 거래세가 없다
TICKERS = {"005930.KS": ("삼성전자", KR), "000660.KS": ("SK하이닉스", KR), "069500.KS": ("KODEX 200", KR_ETF),
           "SPY": ("SPY", US), "QQQ": ("QQQ", US)}


def opening_range(bars: pd.DataFrame) -> pd.Series:
    """날짜별 비용 전 수익률. 거래가 없는 날은 0이 아니라 NaN."""
    out = {}
    for day, d in bars.groupby(bars.index.date):
        out[pd.Timestamp(day)] = float("nan")
        if len(d) < 3:
            continue
        trigger, rest = d["High"].iloc[0], d.iloc[1:]
        hit = rest[rest["High"] > trigger]
        if len(hit):
            out[pd.Timestamp(day)] = d["Close"].iloc[-1] / max(trigger, hit["Open"].iloc[0]) - 1
    return pd.Series(out, dtype=float)


def volatility_breakout(daily: pd.DataFrame, k: float) -> pd.Series:
    trigger = daily["Open"] + k * (daily["High"] - daily["Low"]).shift(1)
    # 전일 고저폭이 0이면(거래정지 등) 돌파의 의미가 없다
    hit = (daily["High"] > trigger) & (trigger > daily["Open"])
    return (daily["Close"] / trigger - 1).where(hit).iloc[1:]


def net(gross: pd.Series, costs: Costs) -> pd.Series:
    return (1 + gross) * (1 - costs.buy) * (1 - costs.sell) - 1


def summary(gross: pd.Series, costs: Costs) -> dict:
    trades = gross.dropna()
    years = (gross.index[-1] - gross.index[0]).days / 365.25
    after = net(trades, costs)
    curve = (1 + net(gross, costs).fillna(0)).cumprod()
    return {
        "연 거래수": len(trades) / years,
        "거래당 비용 전": trades.mean(),
        "t": trades.mean() / trades.std() * len(trades) ** 0.5,
        "왕복 비용": 1 - (1 - costs.buy) * (1 - costs.sell),
        "연수익 비용 전": (1 + trades).prod() ** (1 / years) - 1,
        "연수익 비용 후": curve.iloc[-1] ** (1 / years) - 1,
        "MDD": (curve / curve.cummax().clip(lower=1) - 1).min(),
        "수익 난 날": (after > 0).sum() / len(gross),
    }


def load_hourly(ticker: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.Ticker(ticker).history(period="2y", interval="1h", auto_adjust=True).dropna(subset=["Open", "Close"])
    if df.empty:
        raise SystemExit(f"{ticker}: 1시간봉을 받지 못했습니다")
    return df


def show(name: str, gross: pd.Series, close: pd.Series, costs: Costs) -> None:
    r = summary(gross, costs)
    years = (close.index[-1] - close.index[0]).days / 365.25
    hold = (close.iloc[-1] / close.iloc[0]) ** (1 / years) - 1
    print(f"  {name}: 연 {r['연 거래수']:.0f}회, 거래당 {r['거래당 비용 전']:+.2%} (t {r['t']:.1f}) / 왕복비용 {r['왕복 비용']:.2%}, "
          f"연수익 비용 전 {r['연수익 비용 전']:+.1%} → 후 {r['연수익 비용 후']:+.1%}, MDD {r['MDD']:.0%}, "
          f"수익 난 날 {r['수익 난 날']:.0%}, 보유 {hold:+.1%}")


def main() -> None:
    p = argparse.ArgumentParser(description="단타 전략 백테스트")
    p.add_argument("--start", default="2015-01-01", help="변동성 돌파 시작일")
    p.add_argument("--k", type=float, nargs="+", default=[0.5])
    a = p.parse_args()
    hourly = {t: load_hourly(t) for t in TICKERS}
    daily = {t: load(t, a.start, None).dropna(subset=["Open", "Close"]) for t in TICKERS}

    first = next(iter(hourly.values())).index
    print(f"[장 초반 돌파] {first[0]:%Y-%m-%d} ~ {first[-1]:%Y-%m-%d}")
    for t, (name, costs) in TICKERS.items():
        show(name, opening_range(hourly[t]), hourly[t]["Close"], costs)
    for k in a.k:
        print(f"\n[변동성 돌파 K={k}] {a.start} ~")
        for t, (name, costs) in TICKERS.items():
            show(name, volatility_breakout(daily[t], k), daily[t]["Close"], costs)


if __name__ == "__main__":
    main()
