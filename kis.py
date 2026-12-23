"""한국투자증권 Open API 모의투자 클라이언트 (미국주식 매수 전용).

실전투자 주소와 매도 기능은 일부러 넣지 않았다.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import requests

BASE = "https://openapivts.koreainvestment.com:29443"  # 모의투자
MIN_INTERVAL = 1.1  # 모의투자는 초당 호출 제한이 낮다
QUOTE_CODE = {"NASD": "NAS", "NYSE": "NYS", "AMEX": "AMS"}


class KisError(Exception):
    """조회 실패, 또는 서버가 명확히 거부한 요청."""


class OrderUnknown(Exception):
    """주문이 접수됐는지 알 수 없는 상태. 다시 보내면 중복 주문이 될 수 있다."""


class KisPaper:
    def __init__(self, key: str, secret: str, account: str, token_file: Path, session=None, sleep=time.sleep):
        cano, _, product = account.partition("-")
        if not (key and secret):
            raise KisError("앱키와 시크릿이 비어 있습니다")
        if not (len(cano) == 8 and len(product) == 2 and (cano + product).isdigit()):
            raise KisError("계좌번호는 12345678-01 형식이어야 합니다")
        self.key, self.secret = key, secret
        self.account = {"CANO": cano, "ACNT_PRDT_CD": product}
        self.token_file = token_file
        self.http = session or requests.Session()
        self.sleep = sleep
        self.last_call = 0.0

    def _send(self, method: str, path: str, **kw):
        self.sleep(max(0.0, self.last_call + MIN_INTERVAL - time.monotonic()))
        try:
            return self.http.request(method, BASE + path, timeout=15, **kw)
        finally:
            self.last_call = time.monotonic()

    def _token(self) -> str:
        owner = hashlib.sha256(self.key.encode()).hexdigest()
        if self.token_file.exists():
            saved = json.loads(self.token_file.read_text())
            if saved["owner"] == owner and saved["expires"] > time.time() + 600:
                return saved["token"]
        try:
            data = self._send("POST", "/oauth2/tokenP", json={
                "grant_type": "client_credentials", "appkey": self.key, "appsecret": self.secret}).json()
        except (requests.RequestException, ValueError) as e:
            raise KisError(f"토큰 발급 실패: {type(e).__name__}") from None
        if "access_token" not in data:
            raise KisError(f"토큰 발급 실패: {data.get('error_description', '앱키를 확인하세요')}")
        self.token_file.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.token_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"owner": owner, "token": data["access_token"],
                       "expires": time.time() + int(data["expires_in"])}, f)
        return data["access_token"]

    def _headers(self, tr_id: str) -> dict:
        return {"authorization": f"Bearer {self._token()}", "appkey": self.key, "appsecret": self.secret,
                "tr_id": tr_id, "custtype": "P", "content-type": "application/json; charset=utf-8"}

    def _get(self, path: str, tr_id: str, params: dict) -> dict:
        headers = self._headers(tr_id)
        try:
            r = self._send("GET", path, headers=headers, params=params)
            data = r.json()
        except (requests.RequestException, ValueError) as e:
            raise KisError(f"조회 실패({tr_id}): {type(e).__name__}") from None
        if data.get("rt_cd") != "0":
            raise KisError(f"조회 실패({tr_id}): {data.get('msg_cd')} {str(data.get('msg1', '')).strip()}")
        if r.headers.get("tr_cont") in ("F", "M"):
            raise KisError(f"조회 결과가 여러 쪽입니다({tr_id}). 일부만 보고 주문하지 않도록 중단합니다")
        return data

    def price(self, symbol: str, exchange: str) -> float:
        data = self._get("/uapi/overseas-price/v1/quotations/price", "HHDFS00000300",
                         {"AUTH": "", "EXCD": QUOTE_CODE[exchange], "SYMB": symbol})
        try:
            last = float(data["output"]["last"])
        except (KeyError, TypeError, ValueError):
            last = 0.0
        if not last > 0:
            raise KisError(f"{symbol} 현재가를 받지 못했습니다")
        return last

    def holdings(self, exchanges) -> dict[str, int]:
        """종목별 보유 수량. 모의투자는 거래소별로 따로 조회해야 한다."""
        held = {}
        for exchange in sorted(set(exchanges)):
            data = self._get("/uapi/overseas-stock/v1/trading/inquire-balance", "VTTS3012R", {
                **self.account, "OVRS_EXCG_CD": exchange, "TR_CRCY_CD": "USD",
                "CTX_AREA_FK200": "", "CTX_AREA_NK200": ""})
            for row in data.get("output1") or []:
                held[row["ovrs_pdno"]] = int(float(row["ovrs_cblc_qty"]))
        return held

    def buy(self, symbol: str, exchange: str, qty: int, limit: float) -> str:
        """지정가 매수. 주문번호를 돌려준다. 절대 자동으로 재시도하지 않는다."""
        headers = self._headers("VTTT1002U")
        body = {**self.account, "OVRS_EXCG_CD": exchange, "PDNO": symbol, "ORD_QTY": str(qty),
                "OVRS_ORD_UNPR": f"{limit:.2f}", "ORD_SVR_DVSN_CD": "0", "ORD_DVSN": "00"}
        try:
            data = self._send("POST", "/uapi/overseas-stock/v1/trading/order", headers=headers, json=body).json()
        except (requests.RequestException, ValueError) as e:
            raise OrderUnknown(type(e).__name__) from None
        if not isinstance(data, dict) or not data.get("rt_cd"):
            raise OrderUnknown("알 수 없는 응답")
        if data["rt_cd"] != "0":
            raise KisError(f"{data.get('msg_cd')} {str(data.get('msg1', '')).strip()}")
        return str((data.get("output") or {}).get("ODNO", ""))
