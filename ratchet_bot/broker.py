"""BrokerClient interface, stateful PaperBroker simulator, and Toss Open API stub."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from .models import (
    AccountSnapshot,
    AuthExpiredError,
    BrokerError,
    IpNotAllowedError,
    OrderRequest,
    OrderStatus,
    OrderTimeoutError,
    Position,
    Quote,
    TransientApiError,
)

EPS = 1e-8


class BrokerClient(ABC):
    """Abstract brokerage interface used deterministically by RatchetBotEngine."""

    @abstractmethod
    def is_us_market_open_now(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def get_public_ip(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def refresh_token(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_account_snapshot(self) -> AccountSnapshot:
        raise NotImplementedError

    @abstractmethod
    def get_quote(self, ticker: str) -> Quote:
        raise NotImplementedError

    @abstractmethod
    def place_limit_order(self, order: OrderRequest) -> OrderStatus:
        raise NotImplementedError

    @abstractmethod
    def get_order_status(self, order_id: str) -> OrderStatus:
        raise NotImplementedError

    @abstractmethod
    def cancel_order(self, order_id: str) -> OrderStatus:
        raise NotImplementedError


class PaperBroker(BrokerClient):
    """Full-fidelity local paper broker with fault injection for scenario testing."""

    def __init__(
        self,
        initial_cash_usd: float = 0.0,
        fee_rate: float = 0.001,
        quotes: dict[str, Quote] | None = None,
        state_file: Path | None = None,
    ) -> None:
        self.usd_cash: float = float(initial_cash_usd)
        self.fee_rate: float = float(fee_rate)
        self.positions: dict[str, Position] = {}
        self.open_orders: dict[str, OrderStatus] = {}
        self.orders_by_id: dict[str, OrderStatus] = {}
        self.fills: list[dict[str, Any]] = []
        self.quotes: dict[str, Quote] = dict(quotes or {})
        self.state_file = state_file
        self._next_oid = 1
        self.token_refresh_count = 0
        self.submitted_orders: list[OrderRequest] = []
        self.cancelled_order_ids: list[str] = []

        # Fault injection toggles (reset manually or auto-consumed where noted)
        self.inject_ip_error: bool = False
        self.inject_auth_expired_once: bool = False
        self.inject_transient_5xx_count: int = 0
        self.inject_sell_partial_fill_ratio: float | None = None
        self.inject_sell_stuck: bool = False
        self.inject_order_timeout: bool = False
        self.inject_market_closed: bool = False
        self.inject_quote_override: dict[str, Quote] = {}
        self.public_ip: str = "203.0.113.10"

    # ---- Fault checks ----
    def _check_read_faults(self) -> None:
        if self.inject_ip_error:
            raise IpNotAllowedError("403 Forbidden: Public IP not in Toss whitelist.")
        if self.inject_auth_expired_once:
            self.inject_auth_expired_once = False
            raise AuthExpiredError("401 Unauthorized: Access token expired.")
        if self.inject_transient_5xx_count > 0:
            self.inject_transient_5xx_count -= 1
            raise TransientApiError("503 Service Unavailable: Temporary broker outage.")

    # ---- User simulation helpers ----
    def user_deposit_usd(self, amount: float) -> None:
        if amount <= 0.0:
            raise ValueError("Deposit must be positive.")
        self.usd_cash += amount

    def user_withdraw_usd(self, amount: float) -> None:
        if amount <= 0.0:
            raise ValueError("Withdrawal must be positive.")
        if amount > self.usd_cash + 1e-6:
            raise ValueError(f"Insufficient USD cash for withdrawal: {self.usd_cash:.2f} < {amount:.2f}")
        self.usd_cash = max(0.0, self.usd_cash - amount)

    def pay_dividend_usd(self, amount: float) -> None:
        if amount > 0.0:
            self.usd_cash += amount

    def user_manual_buy(self, ticker: str, shares: float, price: float, fee_usd: float | None = None) -> None:
        fee = shares * price * self.fee_rate if fee_usd is None else fee_usd
        total = shares * price + fee
        if total > self.usd_cash + 1e-6:
            raise ValueError(f"Insufficient cash for manual buy: {self.usd_cash:.2f} < {total:.2f}")
        self.usd_cash = max(0.0, self.usd_cash - total)
        prev = self.positions.get(ticker)
        if prev is None:
            self.positions[ticker] = Position(ticker=ticker, shares=shares, avg_cost=total / shares)
        else:
            new_sh = prev.shares + shares
            new_avg = (prev.shares * prev.avg_cost + total) / new_sh
            self.positions[ticker] = Position(ticker=ticker, shares=new_sh, avg_cost=new_avg)

    def user_manual_sell(self, ticker: str, shares: float, price: float, fee_usd: float | None = None) -> None:
        prev = self.positions.get(ticker)
        if prev is None or shares > prev.shares + EPS:
            raise ValueError(f"Insufficient shares for manual sell of {ticker}.")
        fee = shares * price * self.fee_rate if fee_usd is None else fee_usd
        self.usd_cash += shares * price - fee
        rem = prev.shares - shares
        if rem < EPS:
            self.positions.pop(ticker, None)
        else:
            self.positions[ticker] = Position(ticker=ticker, shares=rem, avg_cost=prev.avg_cost)

    def user_add_open_order(self, ticker: str, side: str, qty: int, limit_price: float) -> str:
        oid = f"MANUAL-{self._next_oid}"
        self._next_oid += 1
        os_obj = OrderStatus(
            order_id=oid,
            ticker=ticker,
            side=side,
            qty=qty,
            filled_qty=0,
            limit_price=limit_price,
            avg_fill_price=0.0,
            status="OPEN",
        )
        self.open_orders[oid] = os_obj
        self.orders_by_id[oid] = os_obj
        return oid

    def set_quote(self, ticker: str, last_price: float, prev_close: float, timestamp: str = "") -> None:
        self.quotes[ticker] = Quote(ticker=ticker, last_price=last_price, prev_close=prev_close, timestamp=timestamp)

    # ---- Persistence helpers ----
    def save_state(self, path: Path | None = None) -> None:
        target = path or self.state_file
        if target is None:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "usd_cash": self.usd_cash,
            "fee_rate": self.fee_rate,
            "positions": {k: asdict(v) for k, v in self.positions.items()},
            "fills": self.fills,
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_state(self, path: Path | None = None) -> None:
        target = path or self.state_file
        if target is None or not target.exists():
            return
        payload = json.loads(target.read_text(encoding="utf-8"))
        self.usd_cash = float(payload["usd_cash"])
        self.fee_rate = float(payload.get("fee_rate", self.fee_rate))
        self.positions = {k: Position(**v) for k, v in payload.get("positions", {}).items()}
        self.fills = list(payload.get("fills", []))

    # ---- BrokerClient implementation ----
    def is_us_market_open_now(self) -> bool:
        self._check_read_faults()
        return not self.inject_market_closed

    def get_public_ip(self) -> str:
        return self.public_ip

    def refresh_token(self) -> None:
        self.token_refresh_count += 1

    def get_account_snapshot(self) -> AccountSnapshot:
        self._check_read_faults()
        return AccountSnapshot(
            usd_cash=self.usd_cash,
            positions=dict(self.positions),
            open_orders=list(self.open_orders.values()),
        )

    def get_quote(self, ticker: str) -> Quote:
        self._check_read_faults()
        if ticker in self.inject_quote_override:
            return self.inject_quote_override[ticker]
        if ticker not in self.quotes:
            raise BrokerError(f"Quote not available for {ticker}")
        return self.quotes[ticker]

    def _apply_fill(self, ticker: str, side: str, qty: int, price: float) -> float:
        fee = qty * price * self.fee_rate
        if side == "BUY":
            total_cost = qty * price + fee
            if total_cost > self.usd_cash + 1e-4:
                raise BrokerError(f"PaperBroker overdraft prevented: need {total_cost:.2f}, have {self.usd_cash:.2f}")
            self.usd_cash = max(0.0, self.usd_cash - total_cost)
            prev = self.positions.get(ticker)
            if prev is None:
                self.positions[ticker] = Position(ticker=ticker, shares=float(qty), avg_cost=total_cost / qty)
            else:
                new_sh = prev.shares + qty
                new_avg = (prev.shares * prev.avg_cost + total_cost) / new_sh
                self.positions[ticker] = Position(ticker=ticker, shares=new_sh, avg_cost=new_avg)
        else:
            prev = self.positions.get(ticker)
            if prev is None or qty > prev.shares + EPS:
                raise BrokerError(f"PaperBroker insufficient shares for {ticker}: sell {qty}")
            self.usd_cash += qty * price - fee
            rem = prev.shares - qty
            if rem < EPS:
                self.positions.pop(ticker, None)
            else:
                self.positions[ticker] = Position(ticker=ticker, shares=rem, avg_cost=prev.avg_cost)
        self.fills.append({"ticker": ticker, "side": side, "qty": qty, "price": price, "fee_usd": fee})
        return fee

    def place_limit_order(self, order: OrderRequest) -> OrderStatus:
        if self.inject_ip_error:
            raise IpNotAllowedError("403 Forbidden: Public IP not in Toss whitelist.")
        if self.inject_auth_expired_once:
            self.inject_auth_expired_once = False
            raise AuthExpiredError("401 Unauthorized: Access token expired.")
        self.submitted_orders.append(order)

        if self.inject_order_timeout:
            self.inject_order_timeout = False
            # Simulate ambiguous state: order reached server as OPEN
            oid = f"PAPER-{self._next_oid}"
            self._next_oid += 1
            st = OrderStatus(
                order_id=oid,
                ticker=order.ticker,
                side=order.side,
                qty=order.qty,
                filled_qty=0,
                limit_price=order.limit_price,
                avg_fill_price=0.0,
                status="OPEN",
                client_order_id=order.client_order_id,
            )
            self.open_orders[oid] = st
            self.orders_by_id[oid] = st
            raise OrderTimeoutError(f"Timeout waiting for order ack ({oid}).")

        oid = f"PAPER-{self._next_oid}"
        self._next_oid += 1
        mkt_px = self.get_quote(order.ticker).last_price

        if order.side == "SELL" and self.inject_sell_stuck:
            st = OrderStatus(
                order_id=oid,
                ticker=order.ticker,
                side=order.side,
                qty=order.qty,
                filled_qty=0,
                limit_price=order.limit_price,
                avg_fill_price=0.0,
                status="OPEN",
                client_order_id=order.client_order_id,
            )
            self.open_orders[oid] = st
            self.orders_by_id[oid] = st
            return st

        if order.side == "SELL" and self.inject_sell_partial_fill_ratio is not None:
            ratio = max(0.0, min(1.0, self.inject_sell_partial_fill_ratio))
            self.inject_sell_partial_fill_ratio = None
            filled = max(1, int(order.qty * ratio)) if ratio > 0 else 0
            filled = min(filled, order.qty)
            fee = self._apply_fill(order.ticker, "SELL", filled, mkt_px) if filled > 0 else 0.0
            status_str = "FILLED" if filled == order.qty else "PARTIAL" if filled > 0 else "OPEN"
            st = OrderStatus(
                order_id=oid,
                ticker=order.ticker,
                side=order.side,
                qty=order.qty,
                filled_qty=filled,
                limit_price=order.limit_price,
                avg_fill_price=mkt_px if filled > 0 else 0.0,
                status=status_str,
                fee_usd=fee,
                client_order_id=order.client_order_id,
            )
            self.orders_by_id[oid] = st
            if status_str != "FILLED":
                self.open_orders[oid] = st
            return st

        # Normal fill at current market price (limit price protects slippage)
        fill_px = mkt_px
        fee = self._apply_fill(order.ticker, order.side, order.qty, fill_px)
        st = OrderStatus(
            order_id=oid,
            ticker=order.ticker,
            side=order.side,
            qty=order.qty,
            filled_qty=order.qty,
            limit_price=order.limit_price,
            avg_fill_price=fill_px,
            status="FILLED",
            fee_usd=fee,
            client_order_id=order.client_order_id,
        )
        self.orders_by_id[oid] = st
        return st

    def get_order_status(self, order_id: str) -> OrderStatus:
        self._check_read_faults()
        if order_id not in self.orders_by_id:
            raise BrokerError(f"Unknown order_id: {order_id}")
        return self.orders_by_id[order_id]

    def cancel_order(self, order_id: str) -> OrderStatus:
        self._check_read_faults()
        if order_id not in self.orders_by_id:
            raise BrokerError(f"Unknown order_id: {order_id}")
        old = self.orders_by_id[order_id]
        cancelled = OrderStatus(
            order_id=old.order_id,
            ticker=old.ticker,
            side=old.side,
            qty=old.qty,
            filled_qty=old.filled_qty,
            limit_price=old.limit_price,
            avg_fill_price=old.avg_fill_price,
            status="CANCELLED",
            fee_usd=old.fee_usd,
            client_order_id=old.client_order_id,
        )
        self.orders_by_id[order_id] = cancelled
        self.open_orders.pop(order_id, None)
        self.cancelled_order_ids.append(order_id)
        return cancelled


HttpTransport = Callable[
    [str, str, dict[str, str], bytes | None, float],
    tuple[int, dict[str, str], bytes],
]


def _default_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        raw = exc.read() if exc.fp is not None else b""
        hdrs = dict(exc.headers.items()) if exc.headers is not None else {}
        return int(exc.code), hdrs, raw


def _parse_iso_datetime(value: str) -> dt.datetime | None:
    if not value:
        return None
    norm = value.strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(norm)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=dt.timezone.utc)
    return parsed


def _header_ci(headers: dict[str, str], key: str) -> str:
    lk = key.lower()
    for k, v in headers.items():
        if k.lower() == lk:
            return v
    return ""


def _sanitize_client_order_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9\-_]", "-", raw.strip())
    return (cleaned or "ratchet-order")[:36]


def _format_us_price(price: float) -> str:
    if price < 1.0:
        return f"{price:.4f}"
    return f"{price:.2f}"


def _parse_toss_error(raw_body: str) -> tuple[str, str, str]:
    """Return (code, message, request_id) from Toss error envelope or OAuth2 error."""
    if not raw_body:
        return "", "", ""
    try:
        payload = json.loads(raw_body)
    except Exception:  # noqa: BLE001
        return "", raw_body[:300], ""
    if not isinstance(payload, dict):
        return "", raw_body[:300], ""
    err = payload.get("error")
    if isinstance(err, dict):
        return (
            str(err.get("code") or ""),
            str(err.get("message") or ""),
            str(err.get("requestId") or ""),
        )
    if isinstance(err, str):
        return err, str(payload.get("error_description") or ""), ""
    return "", raw_body[:300], ""


def _map_toss_order_status(raw_status: str) -> str:
    st = raw_status.upper()
    if st == "FILLED":
        return "FILLED"
    if st == "PARTIAL_FILLED":
        return "PARTIAL"
    if st in ("CANCELED", "REJECTED", "REPLACED"):
        return "CANCELLED"
    return "OPEN"


def _parse_toss_order(raw: dict[str, Any]) -> OrderStatus:
    execution = raw.get("execution") if isinstance(raw.get("execution"), dict) else {}
    qty_val = float(raw.get("quantity") or 0.0)
    filled_val = float(execution.get("filledQuantity") or 0.0)
    price_raw = raw.get("price")
    avg_raw = execution.get("averageFilledPrice")
    comm_raw = execution.get("commission")
    return OrderStatus(
        order_id=str(raw.get("orderId") or ""),
        ticker=str(raw.get("symbol") or ""),
        side=str(raw.get("side") or "").upper(),
        qty=int(round(qty_val)),
        filled_qty=int(round(filled_val)),
        limit_price=float(price_raw) if price_raw is not None else 0.0,
        avg_fill_price=float(avg_raw) if avg_raw is not None else 0.0,
        status=_map_toss_order_status(str(raw.get("status") or "")),
        fee_usd=float(comm_raw) if comm_raw is not None else 0.0,
        client_order_id=str(raw.get("clientOrderId") or ""),
    )


class TossOpenApiBroker(BrokerClient):
    """Toss Securities Open API v1.2.32 adapter (live account, IP whitelist required).

    Reads credentials strictly from environment variables (or constructor overrides for tests):
      TOSS_CLIENT_ID, TOSS_CLIENT_SECRET, TOSS_ACCOUNT_SEQ (or TOSS_ACCOUNT_NO)
    Never logs or embeds credentials/tokens in error messages.
    """

    BASE_URL = "https://openapi.tossinvest.com"

    def __init__(
        self,
        *,
        client_id: str | None = None,
        client_secret: str | None = None,
        account_seq: str | int | None = None,
        account_no: str | None = None,
        base_url: str = BASE_URL,
        timeout_sec: float = 15.0,
        confirm_high_value_order: bool = False,
        transport: HttpTransport | None = None,
        now_fn: Callable[[], dt.datetime] | None = None,
    ) -> None:
        self.client_id = (os.environ.get("TOSS_CLIENT_ID", "") if client_id is None else client_id).strip()
        self.client_secret = (
            os.environ.get("TOSS_CLIENT_SECRET", "") if client_secret is None else client_secret
        ).strip()
        env_seq = os.environ.get("TOSS_ACCOUNT_SEQ", "") if account_seq is None else str(account_seq)
        self._account_seq = env_seq.strip()
        self.account_no = (os.environ.get("TOSS_ACCOUNT_NO", "") if account_no is None else account_no).strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self.confirm_high_value_order = bool(confirm_high_value_order)
        self._transport: HttpTransport = transport or _default_transport
        self._now_fn: Callable[[], dt.datetime] = now_fn or (lambda: dt.datetime.now(dt.timezone.utc))
        self._access_token: str = ""
        self._last_us_trade_date: str = ""

    def _headers(self, *, need_auth: bool = True, need_account: bool = False, content_type: str | None = None) -> dict[str, str]:
        hdrs: dict[str, str] = {}
        if need_auth:
            hdrs["Authorization"] = f"Bearer {self._access_token}"
        if need_account:
            hdrs["X-Tossinvest-Account"] = self._account_seq
        if content_type:
            hdrs["Content-Type"] = content_type
        return hdrs

    def _map_http_error(self, code: int, headers: dict[str, str], body: str) -> BrokerError:
        err_code, err_msg, req_id = _parse_toss_error(body)
        if not req_id:
            req_id = _header_ci(headers, "X-Request-Id") or _header_ci(headers, "referenceId")
        detail = f"HTTP {code}"
        if err_code:
            detail += f" [{err_code}]"
        if err_msg:
            detail += f" {err_msg}"
        if req_id:
            detail += f" (requestId={req_id})"

        if code == 403:
            return IpNotAllowedError(f"Toss API {detail}")
        if code == 401:
            return AuthExpiredError(f"Toss API {detail}")
        if code == 429:
            retry_after = _header_ci(headers, "Retry-After")
            if retry_after:
                detail += f" [Retry-After={retry_after}s]"
            return TransientApiError(f"Toss API {detail}")
        if 500 <= code < 600:
            return TransientApiError(f"Toss API {detail}")
        return BrokerError(f"Toss API {detail}")

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        form_body: dict[str, str] | None = None,
        need_auth: bool = True,
        need_account: bool = False,
        is_order_submit: bool = False,
    ) -> dict[str, Any]:
        if need_auth and not self._access_token:
            self.refresh_token()
        if need_account and not self._account_seq:
            self._resolve_account_seq()

        url = f"{self.base_url}{path}"
        if query:
            url = f"{url}?{urllib.parse.urlencode(query)}"

        body_bytes: bytes | None = None
        content_type: str | None = None
        if form_body is not None:
            body_bytes = urllib.parse.urlencode(form_body).encode("utf-8")
            content_type = "application/x-www-form-urlencoded"
        elif json_body is not None:
            body_bytes = json.dumps(json_body).encode("utf-8")
            content_type = "application/json"

        headers = self._headers(need_auth=need_auth, need_account=need_account, content_type=content_type)
        try:
            status, resp_headers, raw = self._transport(method, url, headers, body_bytes, self.timeout_sec)
        except (TimeoutError, socket.timeout) as exc:
            if is_order_submit:
                raise OrderTimeoutError(f"Timeout submitting order to Toss API: {exc}") from exc
            raise TransientApiError(f"Timeout calling Toss API {path}: {exc}") from exc
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in str(reason).lower():
                if is_order_submit:
                    raise OrderTimeoutError(f"Timeout submitting order to Toss API: {reason}") from exc
                raise TransientApiError(f"Timeout calling Toss API {path}: {reason}") from exc
            if is_order_submit:
                raise OrderTimeoutError(f"Network error during order submit (state uncertain): {reason}") from exc
            raise TransientApiError(f"Network error calling Toss API {path}: {reason}") from exc

        text = raw.decode("utf-8", errors="replace") if raw else ""
        if status >= 400:
            raise self._map_http_error(status, resp_headers, text)
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except Exception as exc:  # noqa: BLE001
            raise BrokerError(f"Invalid JSON response from Toss API {path}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise BrokerError(f"Unexpected JSON shape from Toss API {path}: expected object")
        return parsed

    def _resolve_account_seq(self) -> str:
        if self._account_seq:
            if not self._account_seq.isdigit():
                raise BrokerError("TOSS_ACCOUNT_SEQ must be an integer accountSeq.")
            return self._account_seq

        payload = self._request_json("GET", "/api/v1/accounts", need_auth=True, need_account=False)
        accounts = payload.get("result")
        if not isinstance(accounts, list) or not accounts:
            raise BrokerError("No accounts returned by Toss GET /api/v1/accounts.")

        if self.account_no:
            target = re.sub(r"[^0-9]", "", self.account_no)
            for acc in accounts:
                acc_no = re.sub(r"[^0-9]", "", str(acc.get("accountNo") or ""))
                if acc_no == target and acc.get("accountSeq") is not None:
                    self._account_seq = str(int(acc["accountSeq"]))
                    return self._account_seq
            raise BrokerError("TOSS_ACCOUNT_NO did not match any account from GET /api/v1/accounts.")

        brokerage = [a for a in accounts if str(a.get("accountType") or "").upper() == "BROKERAGE"]
        candidates = brokerage if brokerage else accounts
        if len(candidates) == 1 and candidates[0].get("accountSeq") is not None:
            self._account_seq = str(int(candidates[0]["accountSeq"]))
            return self._account_seq
        raise BrokerError("Multiple Toss accounts found; set TOSS_ACCOUNT_SEQ or TOSS_ACCOUNT_NO.")

    def get_public_ip(self) -> str:
        with urllib.request.urlopen("https://api.ipify.org", timeout=10) as resp:
            return resp.read().decode("utf-8").strip()

    def refresh_token(self) -> None:
        if not self.client_id or not self.client_secret:
            raise BrokerError("TOSS_CLIENT_ID / TOSS_CLIENT_SECRET env vars not set.")
        payload = self._request_json(
            "POST",
            "/oauth2/token",
            form_body={
                "grant_type": "client_credentials",
                "client_id": self.client_id,
                "client_secret": self.client_secret,
            },
            need_auth=False,
            need_account=False,
        )
        token = str(payload.get("access_token") or "").strip()
        if not token:
            raise BrokerError("Toss OAuth2 response missing access_token.")
        self._access_token = token

    def is_us_market_open_now(self) -> bool:
        payload = self._request_json("GET", "/api/v1/market-calendar/US", need_auth=True, need_account=False)
        result = payload.get("result")
        if not isinstance(result, dict):
            return False

        today_info = result.get("today")
        if isinstance(today_info, dict) and today_info.get("date"):
            self._last_us_trade_date = str(today_info["date"])

        now = self._now_fn()
        if now.tzinfo is None:
            now = now.replace(tzinfo=dt.timezone.utc)

        for key in ("today", "previousBusinessDay"):
            day_info = result.get(key)
            if not isinstance(day_info, dict):
                continue
            regular = day_info.get("regularMarket")
            if not isinstance(regular, dict):
                continue
            start_dt = _parse_iso_datetime(str(regular.get("startTime") or ""))
            end_dt = _parse_iso_datetime(str(regular.get("endTime") or ""))
            if start_dt is not None and end_dt is not None and start_dt <= now <= end_dt:
                return True
        return False

    def get_account_snapshot(self) -> AccountSnapshot:
        bp_payload = self._request_json(
            "GET",
            "/api/v1/buying-power",
            query={"currency": "USD"},
            need_auth=True,
            need_account=True,
        )
        bp_res = bp_payload.get("result") or {}
        usd_cash = float(bp_res.get("cashBuyingPower") or 0.0)

        h_payload = self._request_json("GET", "/api/v1/holdings", need_auth=True, need_account=True)
        h_res = h_payload.get("result") or {}
        positions: dict[str, Position] = {}
        for item in h_res.get("items") or []:
            if not isinstance(item, dict):
                continue
            sym = str(item.get("symbol") or "").strip()
            qty = float(item.get("quantity") or 0.0)
            if not sym or qty <= 0.0:
                continue
            avg_cost = float(item.get("averagePurchasePrice") or 0.0)
            positions[sym] = Position(ticker=sym, shares=qty, avg_cost=avg_cost)

        o_payload = self._request_json(
            "GET",
            "/api/v1/orders",
            query={"status": "OPEN"},
            need_auth=True,
            need_account=True,
        )
        o_res = o_payload.get("result") or {}
        open_orders = [
            _parse_toss_order(item)
            for item in (o_res.get("orders") or [])
            if isinstance(item, dict)
        ]
        return AccountSnapshot(usd_cash=usd_cash, positions=positions, open_orders=open_orders)

    def get_quote(self, ticker: str) -> Quote:
        p_payload = self._request_json(
            "GET",
            "/api/v1/prices",
            query={"symbols": ticker},
            need_auth=True,
            need_account=False,
        )
        items = p_payload.get("result")
        if not isinstance(items, list) or not items:
            raise BrokerError(f"Toss /api/v1/prices returned no quote for {ticker}.")
        match = next(
            (x for x in items if isinstance(x, dict) and str(x.get("symbol") or "").upper() == ticker.upper()),
            items[0],
        )
        last_price = float(match.get("lastPrice") or 0.0)
        ts = str(match.get("timestamp") or "")
        if last_price <= 0.0:
            raise BrokerError(f"Invalid lastPrice from Toss for {ticker}: {last_price}")

        prev_close = 0.0
        try:
            c_payload = self._request_json(
                "GET",
                "/api/v1/candles",
                query={
                    "symbol": ticker,
                    "interval": "1d",
                    "count": "2",
                    "adjusted": "false",
                },
                need_auth=True,
                need_account=False,
            )
            candles = (c_payload.get("result") or {}).get("candles") or []
            if candles:
                newest_date = str(candles[0].get("timestamp") or "")[:10]
                if len(candles) >= 2 and self._last_us_trade_date and newest_date == self._last_us_trade_date:
                    prev_close = float(candles[1].get("closePrice") or 0.0)
                else:
                    prev_close = float(candles[0].get("closePrice") or 0.0)
        except (IpNotAllowedError, AuthExpiredError):
            raise
        except BrokerError:
            prev_close = 0.0

        return Quote(ticker=ticker, last_price=last_price, prev_close=prev_close, timestamp=ts)

    def place_limit_order(self, order: OrderRequest) -> OrderStatus:
        cid = _sanitize_client_order_id(order.client_order_id)
        body: dict[str, Any] = {
            "clientOrderId": cid,
            "symbol": order.ticker,
            "side": order.side.upper(),
            "orderType": "LIMIT",
            "timeInForce": "DAY",
            "quantity": str(int(order.qty)),
            "price": _format_us_price(order.limit_price),
        }
        if self.confirm_high_value_order:
            body["confirmHighValueOrder"] = True

        payload = self._request_json(
            "POST",
            "/api/v1/orders",
            json_body=body,
            need_auth=True,
            need_account=True,
            is_order_submit=True,
        )
        res = payload.get("result") or {}
        order_id = str(res.get("orderId") or "")
        if not order_id:
            raise BrokerError("Toss POST /api/v1/orders response missing orderId.")
        return OrderStatus(
            order_id=order_id,
            ticker=order.ticker,
            side=order.side.upper(),
            qty=int(order.qty),
            filled_qty=0,
            limit_price=float(order.limit_price),
            avg_fill_price=0.0,
            status="OPEN",
            fee_usd=0.0,
            client_order_id=str(res.get("clientOrderId") or cid),
        )

    def get_order_status(self, order_id: str) -> OrderStatus:
        payload = self._request_json(
            "GET",
            f"/api/v1/orders/{urllib.parse.quote(order_id, safe='')}",
            need_auth=True,
            need_account=True,
        )
        res = payload.get("result")
        if not isinstance(res, dict):
            raise BrokerError(f"Toss GET /api/v1/orders/{order_id} returned empty result.")
        return _parse_toss_order(res)

    def cancel_order(self, order_id: str) -> OrderStatus:
        try:
            self._request_json(
                "POST",
                f"/api/v1/orders/{urllib.parse.quote(order_id, safe='')}/cancel",
                json_body={},
                need_auth=True,
                need_account=True,
            )
        except BrokerError as exc:
            msg = str(exc)
            if "HTTP 409" in msg and ("[already-filled]" in msg or "[already-canceled]" in msg):
                return self.get_order_status(order_id)
            raise

        status = self.get_order_status(order_id)
        if status.status == "OPEN":
            return OrderStatus(
                order_id=status.order_id,
                ticker=status.ticker,
                side=status.side,
                qty=status.qty,
                filled_qty=status.filled_qty,
                limit_price=status.limit_price,
                avg_fill_price=status.avg_fill_price,
                status="CANCELLED",
                fee_usd=status.fee_usd,
                client_order_id=status.client_order_id,
            )
        return status

    def get_us_commission_rate(self) -> float | None:
        payload = self._request_json("GET", "/api/v1/commissions", need_auth=True, need_account=True)
        items = payload.get("result")
        if not isinstance(items, list):
            return None
        for item in items:
            if isinstance(item, dict) and str(item.get("marketCountry") or "").upper() == "US":
                rate = item.get("commissionRate")
                if rate is not None:
                    return float(rate)
        return None
