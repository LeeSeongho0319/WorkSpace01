"""이동평균 교차 전략 백테스트.

규칙: 종가 기준 단기 이동평균 > 장기 이동평균이면 보유, 아니면 현금.
신호는 당일 종가로 계산하고 체결은 다음 거래일 시가로 한다(미래 데이터 사용 방지).
"""
import argparse
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Costs:
    """체결금액 대비 비율. 증권사와 시기에 따라 다르므로 본인 조건에 맞게 고칠 것."""
    buy: float
    sell: float


SLIPPAGE = 0.0005
KR = Costs(buy=0.00015 + SLIPPAGE, sell=0.00015 + 0.0020 + SLIPPAGE)  # 수수료, 매도 시 거래세
US = Costs(buy=0.0025 + SLIPPAGE, sell=0.0025 + SLIPPAGE)  # 해외주식 수수료


def costs_for(ticker: str) -> Costs:
    return KR if ticker.upper().endswith((".KS", ".KQ")) else US


def signal(close: pd.Series, fast: int, slow: int) -> pd.Series:
    if not 0 < fast < slow:
        raise ValueError("0 < fast < slow 이어야 합니다")
    return close.rolling(fast).mean() > close.rolling(slow).mean()


def simulate(prices: pd.DataFrame, target: pd.Series, costs: Costs) -> tuple[pd.Series, list[float]]:
    """target[t]는 t일 시가에 갖고 있어야 할 상태. (일별 자산, 거래별 수익률)을 돌려준다.

    시작 자산은 1.0, 매수는 전액. 마지막 날 보유 중이면 종가에 청산한다.
    """
    cash, shares, entry = 1.0, 0.0, 0.0
    equity, trades = [], []
    last = len(prices) - 1
    for i, (open_, close, want) in enumerate(zip(prices["Open"], prices["Close"], target)):
        if want and not shares:
            entry, shares, cash = cash, cash * (1 - costs.buy) / open_, 0.0
        elif not want and shares:
            cash, shares = shares * open_ * (1 - costs.sell), 0.0
            trades.append(cash / entry - 1)
        if i == last and shares:
            cash, shares = shares * close * (1 - costs.sell), 0.0
            trades.append(cash / entry - 1)
        equity.append(cash + shares * close)
    return pd.Series(equity, index=prices.index), trades


def stats(equity: pd.Series, trades: list[float]) -> dict:
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    peak = equity.cummax().clip(lower=1.0)
    return {
        "총수익률": equity.iloc[-1] - 1,
        "연수익률": equity.iloc[-1] ** (1 / years) - 1 if years > 0 else float("nan"),
        "MDD": (equity / peak - 1).min(),
        "거래수": len(trades),
        "승률": sum(t > 0 for t in trades) / len(trades) if trades else float("nan"),
    }


def backtest(prices: pd.DataFrame, costs: Costs, fast: int = 20, slow: int = 60) -> pd.DataFrame:
    prices = prices[["Open", "Close"]].dropna()
    if len(prices) <= slow + 1:
        raise ValueError(f"데이터가 부족합니다: {len(prices)}일 (장기 이동평균 {slow}일)")
    target = signal(prices["Close"], fast, slow).shift(1, fill_value=False)
    # 이동평균이 준비된 뒤부터 두 방식을 같은 기간으로 비교한다.
    prices, target = prices.iloc[slow:], target.iloc[slow:]
    hold = pd.Series(True, index=prices.index)
    return pd.DataFrame({
        "이동평균 전략": stats(*simulate(prices, target, costs)),
        "그냥 보유": stats(*simulate(prices, hold, costs)),
    }).T


def load(ticker: str, start: str, end: str | None) -> pd.DataFrame:
    import yfinance as yf

    # auto_adjust: 배당과 액면분할을 반영한 수정주가
    df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
    if df.empty:
        raise SystemExit(f"{ticker}: 가격 데이터를 받지 못했습니다 (종목코드와 네트워크를 확인하세요)")
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="이동평균 교차 전략 백테스트")
    p.add_argument("tickers", nargs="*", default=["005930.KS", "SPY"], help="예: 005930.KS SPY")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end")
    p.add_argument("--fast", type=int, default=20)
    p.add_argument("--slow", type=int, default=60)
    a = p.parse_args()
    for ticker in a.tickers:
        df = load(ticker, a.start, a.end)
        r = backtest(df, costs_for(ticker), a.fast, a.slow)
        print(f"\n{ticker}  {df.index[0]:%Y-%m-%d} ~ {df.index[-1]:%Y-%m-%d}  MA {a.fast}/{a.slow}")
        for name, s in r.iterrows():
            win = "-" if pd.isna(s["승률"]) else f"{s['승률']:.0%}"
            print(f"  {name}: 총수익률 {s['총수익률']:+.1%}, 연 {s['연수익률']:+.1%}, "
                  f"MDD {s['MDD']:.1%}, 거래 {s['거래수']:.0f}회, 승률 {win}")


if __name__ == "__main__":
    main()
