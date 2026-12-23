# 주식 매매봇

현재 단계: 백테스트. 주문 기능은 아직 없습니다.

```bash
pip install -r requirements.txt
python backtest.py                              # 삼성전자, SPY
python backtest.py 000660.KS QQQ --start 2018-01-01 --fast 10 --slow 50
pytest
```

- 전략: 20일 이동평균이 60일선 위면 보유, 아래면 현금
- 신호는 종가로 계산, 체결은 다음 거래일 시가
- 수수료, 국내 매도 거래세, 슬리피지는 `backtest.py`의 `KR`, `US`에 있는 가정값
- 미반영: 환율 변동, 해외주식 양도소득세, 현금 이자, 1주 단위 주문

과거 수익률은 미래 수익을 보장하지 않습니다.
