# 주식 매매봇

지수 ETF를 매달 적립하는 봇(KIS **모의투자** 전용)과, 그 방식을 고르기 위한 백테스트입니다.

## 적립 봇

```bash
pip install -r requirements.txt
cp .env.example .env      # 모의투자 앱키, 계좌번호, 월 적립금 입력
python bot.py             # 미리보기 (주문 안 함)
python bot.py --execute   # 모의투자 주문
python bot.py --status    # 보유 현황
```

- 목표 비중: S&P 500(SPYM) 80%, 미국 중기국채(IEF) 10%, 금(GLDM) 10%. `bot.py`의 `TARGETS`에서 변경
- 팔지 않고, 가장 부족한 종목부터 사서 비중을 맞춥니다. 1주 단위이고 남은 예산은 다음 달로 넘깁니다.
- 한 달에 한 번만 주문합니다. 기록은 `data/orders.json`에 남고, 접수 여부가 불확실한 주문은 다시 보내지 않습니다.
- 접수와 체결은 다릅니다. 체결은 증권사 앱이나 `--status`로 확인하세요. 미체결 주문은 자동으로 다시 내지 않습니다.
- 자동 실행(PC 시간이 한국 시간일 때): `40 23 * * 1-5 cd /경로/WorkSpace01 && python bot.py --execute >> bot.log 2>&1`

## 백테스트

```bash
python allocation.py                            # 비중별 월 적립
python backtest.py                              # 삼성전자, SPY
python backtest.py 000660.KS QQQ --start 2018-01-01 --fast 10 --slow 50
python momentum.py --sweep                      # ETF 모멘텀 분산 전략과 민감도
python daytrade.py --k 0.3 0.5 0.7              # 단타 전략 2종
pytest
```

- `backtest.py`: 20일 이동평균이 60일선 위면 보유, 아래면 현금
- `momentum.py`: ETF 9종 중 최근 12개월 수익률 상위 3개를 매월 교체, 수익률이 0 이하면 현금
- `daytrade.py`: 장 초반 고점 돌파, 변동성 돌파. 당일 매수 후 마감에 매도. 5종목 모두 비용 후 손실이고, 비용이 0이어도 보유보다 낮았음
- (이동평균, 모멘텀) 신호는 종가로 계산, 체결은 다음 거래일 시가
- 수수료, 국내 매도 거래세, 슬리피지는 `backtest.py`의 `KR`, `US`에 있는 가정값
- 미반영: 환율 변동, 해외주식 양도소득세, 현금 이자, 1주 단위 주문

## 결과 (2007-04 ~ 2026-12, 비용 반영)

| 방식 | 연수익률 | MDD |
|---|---|---|
| 모멘텀 (12개월, 상위 3개) | +7.2% | -25.9% |
| ETF 9종 균등분산 | +7.1% | -38.8% |
| SPY 보유 | +10.6% | -55.2% |

과거 수익률은 미래 수익을 보장하지 않습니다.
