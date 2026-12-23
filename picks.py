"""이달의 모멘텀 5종목. 주문은 하지 않고, 목록을 보여주고 가상 성과만 기록한다.

규칙은 stocks.py와 같다: 국내 시가총액 상위 30개 중, 지난달 마지막 거래일 기준 12개월 수익률
(직전 1개월 제외) 상위 5개. 0% 이하면 그 몫은 현금.
"""
import argparse
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from backtest import KR
from bot import load_journal, save_journal
from stocks import TOP, prices, stock_momentum

JOURNAL = Path(__file__).parent / "picks_log.json"  # 개인정보가 없어 git에 남긴다
INDEX = "069500.KS"  # KODEX 200
SIZE = 30
# Yahoo는 영문 이름만 준다. 여기 없는 종목은 영문으로 표시한다
NAMES = dict(x.split(":") for x in (
    "005930:삼성전자 000660:SK하이닉스 402340:SK스퀘어 005380:현대차 373220:LG에너지솔루션 009150:삼성전기 "
    "207940:삼성바이오로직스 028260:삼성물산 032830:삼성생명 105560:KB금융 068270:셀트리온 000270:기아 "
    "012330:현대모비스 055550:신한지주 012450:한화에어로스페이스 034020:두산에너빌리티 006400:삼성SDI "
    "086790:하나금융지주 066570:LG전자 329180:HD현대중공업 034730:SK 000810:삼성화재 035420:NAVER "
    "010120:LS일렉트릭 011200:HMM 018260:삼성SDS 316140:우리금융지주 010130:고려아연 138040:메리츠금융지주 "
    "005490:POSCO홀딩스 051910:LG화학 298040:효성중공업 267260:HD현대일렉트릭 009540:HD한국조선해양 "
    "086280:현대글로비스 003550:LG 033780:KT&G 042660:한화오션 042700:한미반도체 096770:SK이노베이션 "
    "017670:SK텔레콤 035720:카카오 196170:알테오젠").split())


def top_companies(quotes: list[dict], size: int) -> dict[str, str]:
    """시가총액순 목록에서 보통주만 size개. 국내 우선주는 종목코드가 0으로 끝나지 않는다."""
    out = {}
    for q in sorted(quotes, key=lambda q: q.get("marketCap") or 0, reverse=True):
        code = q["symbol"].split(".")[0]
        if q.get("quoteType") == "EQUITY" and code.isdigit() and code.endswith("0"):
            out[q["symbol"]] = NAMES.get(code, q.get("shortName") or code)
    return dict(list(out.items())[:size])


def universe() -> dict[str, str]:
    import yfinance as yf

    q = yf.EquityQuery("and", [yf.EquityQuery("eq", ["region", "kr"]),
                               yf.EquityQuery("is-in", ["exchange", "KSC", "KOE"])])
    found = top_companies(yf.screen(q, sortField="intradaymarketcap", sortAsc=False, size=100)["quotes"], SIZE)
    if len(found) < SIZE:
        raise SystemExit(f"시가총액 상위 목록을 다 받지 못했습니다 ({len(found)}/{SIZE})")
    return found


def rank(close: pd.DataFrame, today: date) -> tuple[pd.Timestamp, pd.Series, list[str]]:
    """(기준일, 전체 수익률 순위, 고른 종목). 이번 달 가격은 쓰지 않는다."""
    past = close[close.index.date < today.replace(day=1)]
    weights = stock_momentum(past, TOP).iloc[-1]
    ret = (past.shift(21) / past.shift(252) - 1).iloc[-1].sort_values(ascending=False)
    return past.index[-1], ret, [t for t in ret.index if weights[t] > 0]


def shares(budget: float, price: dict[str, float]) -> dict[str, int]:
    """예산을 1/5씩 나눴을 때 종목별로 살 수 있는 주식 수(내림)."""
    return {t: int(budget / TOP // p) for t, p in price.items()}


def track(journal: dict, close: pd.DataFrame) -> tuple[pd.Timestamp, float, float] | None:
    """기록한 다음 거래일 종가부터의 (시작일, 가상 수익률, 지수 수익률). 바뀐 몫만큼 매매 비용을 뺀다."""
    months = sorted(journal)
    begins = []
    for m in months:
        after = close.index[close.index.date > date.fromisoformat(journal[m]["recorded"])]
        begins.append(after[0] if len(after) else None)
    if not begins or begins[0] is None:
        return None
    value, held = 1.0, set()
    for i, m in enumerate(months):
        if begins[i] is None:
            break
        end = begins[i + 1] if i + 1 < len(months) and begins[i + 1] is not None else close.index[-1]
        now = set(journal[m]["picks"])
        value *= 1 - (len(now - held) * KR.buy + len(held - now) * KR.sell) / TOP
        value *= 1 + sum(close[t].loc[end] / close[t].loc[begins[i]] - 1 for t in now) / TOP
        held = now
    index = close[INDEX]
    return begins[0], value - 1, index.iloc[-1] / index.loc[begins[0]] - 1


def main() -> None:
    p = argparse.ArgumentParser(description="이달의 모멘텀 5종목 (주문 안 함)")
    p.add_argument("--budget", type=float, default=3_600_000, help="개별주에 쓸 금액(원)")
    a = p.parse_args()
    today = datetime.now(ZoneInfo("Asia/Seoul")).date()
    month = f"{today:%Y-%m}"
    journal = load_journal(JOURNAL)
    names = {t: n for m in journal.values() for t, n in m["picks"].items()}

    if month not in journal:
        listed = universe()
        _, close = prices(list(listed), f"{today.year - 2}-{today.month:02d}-01")
        when, ret, chosen = rank(close, today)
        journal[month] = {"recorded": str(today), "signal": f"{when:%Y-%m-%d}",
                          "picks": {t: listed[t] for t in chosen},
                          "momentum": {t: round(float(ret[t]), 4) for t in chosen}}
        save_journal(JOURNAL, journal)
        names |= listed
        print("시가총액 상위 30개 순위 (6~10위): " +
              ", ".join(f"{listed[t]} {ret[t]:+.0%}" for t in ret.index[TOP:TOP * 2]))
    entry = journal[month]
    names |= entry["picks"]

    held = sorted({t for m in journal.values() for t in m["picks"]})
    _, close = prices([INDEX] + held, f"{date.fromisoformat(journal[min(journal)]['recorded']) - pd.Timedelta(days=14)}")
    last = {t: float(close[t].iloc[-1]) for t in entry["picks"]}
    count = shares(a.budget, last)
    print(f"\n[{month}] 이달의 모멘텀 종목 (기준일 {entry['signal']}, 한 종목당 {a.budget / TOP:,.0f}원)")
    for i, t in enumerate(entry["picks"], 1):
        n = count[t]
        buy = f"{n}주 = {n * last[t]:,.0f}원" if n else "1주 가격이 한 종목 몫보다 비쌈 → 소수점 매수가 안 되면 현금"
        print(f"  {i}. {names[t]} ({t[:6]}): 1년 {entry['momentum'][t]:+.0%}, 현재가 {last[t]:,.0f}원, {buy}")
    if len(entry["picks"]) < TOP:
        print(f"  나머지 {TOP - len(entry['picks'])}종목 몫은 현금 (1년 수익률이 플러스인 종목 부족)")
    spent = sum(count[t] * last[t] for t in last)
    print(f"  1주 단위로 사면 {spent:,.0f}원, 남는 현금 {a.budget - spent:,.0f}원")

    earlier = sorted(m for m in journal if m < month)
    if earlier:
        old = journal[earlier[-1]]["picks"]
        out, new = [names[t] for t in old if t not in last], [names[t] for t in last if t not in old]
        print(f"  지난 기록({earlier[-1]})과 비교: 빠짐 {', '.join(out) or '없음'} / 새로 들어옴 {', '.join(new) or '없음'}")
    result = track(journal, close)
    if result:
        print(f"\n가상 성과 ({result[0]:%Y-%m-%d} ~ {close.index[-1]:%Y-%m-%d}): "
              f"모멘텀 {result[1]:+.1%}, KODEX 200 {result[2]:+.1%}")
    else:
        print("\n가상 성과는 다음 거래일 종가부터 계산합니다.")
    print("실제 주문은 하지 않았습니다. 검증이 충분하지 않은 전략이니 관찰용으로만 쓰세요.")


if __name__ == "__main__":
    main()
