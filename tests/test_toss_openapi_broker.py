"""Mocked HTTP unit & integration tests for TossOpenApiBroker (OpenAPI v1.2.32)."""

from __future__ import annotations

import datetime as dt
import json
import socket
import tempfile
import unittest
import urllib.parse
from pathlib import Path
from typing import Any

import disparity_softmax as ds
from ratchet_bot.cli import run_interactive_session
from ratchet_bot import (
    AuthExpiredError,
    BotConfig,
    BrokerError,
    FunctionMarketDataProvider,
    IpNotAllowedError,
    OrderRequest,
    OrderTimeoutError,
    RatchetBotEngine,
    TossOpenApiBroker,
    TransientApiError,
)


def _json_resp(status: int, payload: Any, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    return status, headers or {}, json.dumps(payload).encode("utf-8")


def _bars(prices: list[float], start: dt.date = dt.date(2025, 1, 2)) -> list[ds.PriceBar]:
    out: list[ds.PriceBar] = []
    cur = start
    idx = 0
    while idx < len(prices):
        if cur.weekday() < 5:
            p = prices[idx]
            out.append(
                ds.PriceBar(
                    date=cur,
                    open=p,
                    high=p * 1.005,
                    low=p * 0.995,
                    close=p,
                    adj_close=p,
                    volume=1_000_000,
                )
            )
            idx += 1
        cur += dt.timedelta(days=1)
    return out


class RecordingTransport:
    """Deterministic fake HTTP transport recording every call."""

    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
    ) -> tuple[int, dict[str, str], bytes]:
        parsed = urllib.parse.urlsplit(url)
        query = dict(urllib.parse.parse_qsl(parsed.query))
        record = {
            "method": method,
            "url": url,
            "path": parsed.path,
            "query": query,
            "headers": dict(headers),
            "body": body,
            "timeout": timeout,
        }
        self.calls.append(record)
        return self.handler(record)


class TestTossOpenApiBrokerUnit(unittest.TestCase):
    def _make_broker(
        self,
        handler: Any,
        *,
        account_seq: str | int | None = "7",
        account_no: str | None = None,
        now_iso: str = "2026-10-05T15:00:00+00:00",
    ) -> tuple[TossOpenApiBroker, RecordingTransport]:
        tr = RecordingTransport(handler)
        now = dt.datetime.fromisoformat(now_iso)
        broker = TossOpenApiBroker(
            client_id="test_cid",
            client_secret="test_csec",
            account_seq=account_seq,
            account_no=account_no,
            transport=tr,
            now_fn=lambda: now,
        )
        return broker, tr

    def test_oauth_token_form_encoding_and_caching(self) -> None:
        def handler(req: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
            if req["path"] == "/oauth2/token":
                self.assertEqual(req["method"], "POST")
                self.assertEqual(req["headers"]["Content-Type"], "application/x-www-form-urlencoded")
                form = dict(urllib.parse.parse_qsl(req["body"].decode("utf-8")))
                self.assertEqual(form["grant_type"], "client_credentials")
                self.assertEqual(form["client_id"], "test_cid")
                self.assertEqual(form["client_secret"], "test_csec")
                return _json_resp(200, {"access_token": "tok-123", "token_type": "Bearer", "expires_in": 3600})
            if req["path"] == "/api/v1/commissions":
                self.assertEqual(req["headers"]["Authorization"], "Bearer tok-123")
                self.assertEqual(req["headers"]["X-Tossinvest-Account"], "7")
                return _json_resp(
                    200,
                    {"result": [{"marketCountry": "KR", "commissionRate": "0.00015"}, {"marketCountry": "US", "commissionRate": "0.001"}]},
                )
            raise AssertionError(f"Unexpected path: {req['path']}")

        broker, tr = self._make_broker(handler, account_seq="7")
        self.assertAlmostEqual(broker.get_us_commission_rate() or 0.0, 0.001)
        self.assertAlmostEqual(broker.get_us_commission_rate() or 0.0, 0.001)
        token_calls = [c for c in tr.calls if c["path"] == "/oauth2/token"]
        self.assertEqual(len(token_calls), 1)

    def test_account_seq_resolution_modes(self) -> None:
        accounts = [
            {"accountNo": "123-456-7890", "accountSeq": 11, "accountType": "BROKERAGE"},
            {"accountNo": "999-888-7777", "accountSeq": 22, "accountType": "BROKERAGE"},
        ]

        def make_handler(acc_list: list[dict[str, Any]]) -> Any:
            def handler(req: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
                if req["path"] == "/oauth2/token":
                    return _json_resp(200, {"access_token": "tok", "token_type": "Bearer", "expires_in": 3600})
                if req["path"] == "/api/v1/accounts":
                    self.assertNotIn("X-Tossinvest-Account", req["headers"])
                    return _json_resp(200, {"result": acc_list})
                if req["path"] == "/api/v1/buying-power":
                    return _json_resp(200, {"result": {"currency": "USD", "cashBuyingPower": "100.0"}})
                if req["path"] == "/api/v1/holdings":
                    return _json_resp(200, {"result": {"items": []}})
                if req["path"] == "/api/v1/orders":
                    return _json_resp(200, {"result": {"orders": [], "nextCursor": None, "hasNext": False}})
                raise AssertionError(req["path"])

            return handler

        # Match by accountNo (ignoring hyphens)
        b1, tr1 = self._make_broker(make_handler(accounts), account_seq="", account_no="9998887777")
        b1.get_account_snapshot()
        bp_call = next(c for c in tr1.calls if c["path"] == "/api/v1/buying-power")
        self.assertEqual(bp_call["headers"]["X-Tossinvest-Account"], "22")

        # Single BROKERAGE auto-select
        b2, tr2 = self._make_broker(make_handler([accounts[0]]), account_seq="", account_no="")
        b2.get_account_snapshot()
        bp_call2 = next(c for c in tr2.calls if c["path"] == "/api/v1/buying-power")
        self.assertEqual(bp_call2["headers"]["X-Tossinvest-Account"], "11")

        # Multiple accounts without accountNo -> error
        b3, _ = self._make_broker(make_handler(accounts), account_seq="", account_no="")
        with self.assertRaises(BrokerError):
            b3.get_account_snapshot()

    def test_is_us_market_open_now_sessions_and_rollover(self) -> None:
        cal_open = {
            "result": {
                "today": {
                    "date": "2026-10-05",
                    "regularMarket": {
                        "startTime": "2026-10-05T22:30:00+09:00",  # 13:30 UTC
                        "endTime": "2026-10-06T05:00:00+09:00",    # 20:00 UTC
                    },
                },
                "previousBusinessDay": {
                    "date": "2026-10-02",
                    "regularMarket": {
                        "startTime": "2026-10-02T22:30:00+09:00",
                        "endTime": "2026-10-03T05:00:00+09:00",
                    },
                },
                "nextBusinessDay": {"date": "2026-10-06", "regularMarket": None},
            }
        }
        cal_holiday = {
            "result": {
                "today": {"date": "2026-11-26", "regularMarket": None},
                "previousBusinessDay": {
                    "date": "2026-11-25",
                    "regularMarket": {
                        "startTime": "2026-11-25T23:30:00+09:00",
                        "endTime": "2026-11-26T06:00:00+09:00",
                    },
                },
                "nextBusinessDay": {"date": "2026-11-27", "regularMarket": None},
            }
        }

        def make_handler(cal: dict[str, Any]) -> Any:
            def handler(req: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
                if req["path"] == "/oauth2/token":
                    return _json_resp(200, {"access_token": "tok", "token_type": "Bearer", "expires_in": 3600})
                if req["path"] == "/api/v1/market-calendar/US":
                    return _json_resp(200, cal)
                raise AssertionError(req["path"])

            return handler

        b_open, _ = self._make_broker(make_handler(cal_open), now_iso="2026-10-05T15:00:00+00:00")
        self.assertTrue(b_open.is_us_market_open_now())
        self.assertEqual(b_open._last_us_trade_date, "2026-10-05")

        b_pre, _ = self._make_broker(make_handler(cal_open), now_iso="2026-10-05T12:00:00+00:00")
        self.assertFalse(b_pre.is_us_market_open_now())

        # KST midnight rollover: still inside previousBusinessDay regular session!
        b_roll, _ = self._make_broker(make_handler(cal_holiday), now_iso="2026-11-25T20:00:00+00:00")
        self.assertTrue(b_roll.is_us_market_open_now())

        # Holiday outside previousBusinessDay session -> closed
        b_hol, _ = self._make_broker(make_handler(cal_holiday), now_iso="2026-11-26T16:00:00+00:00")
        self.assertFalse(b_hol.is_us_market_open_now())

    def test_get_account_snapshot_parses_cash_holdings_and_open_orders(self) -> None:
        def handler(req: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
            if req["path"] == "/oauth2/token":
                return _json_resp(200, {"access_token": "tok", "token_type": "Bearer", "expires_in": 3600})
            if req["path"] == "/api/v1/buying-power":
                self.assertEqual(req["query"], {"currency": "USD"})
                return _json_resp(200, {"result": {"currency": "USD", "cashBuyingPower": "4321.55"}})
            if req["path"] == "/api/v1/holdings":
                return _json_resp(
                    200,
                    {
                        "result": {
                            "items": [
                                {"symbol": "TQQQ", "quantity": "20", "averagePurchasePrice": "55.10"},
                                {"symbol": "VOO", "quantity": "3", "averagePurchasePrice": "500.00"},
                                {"symbol": "ZERO", "quantity": "0", "averagePurchasePrice": "10.00"},
                            ]
                        }
                    },
                )
            if req["path"] == "/api/v1/orders":
                self.assertEqual(req["query"], {"status": "OPEN"})
                return _json_resp(
                    200,
                    {
                        "result": {
                            "orders": [
                                {
                                    "orderId": "ORD-1",
                                    "symbol": "TQQQ",
                                    "side": "BUY",
                                    "status": "PARTIAL_FILLED",
                                    "quantity": "10",
                                    "price": "56.00",
                                    "clientOrderId": "cid-1",
                                    "execution": {
                                        "filledQuantity": "4",
                                        "averageFilledPrice": "55.50",
                                        "commission": "0.22",
                                    },
                                }
                            ],
                            "nextCursor": None,
                            "hasNext": False,
                        }
                    },
                )
            raise AssertionError(req["path"])

        broker, _ = self._make_broker(handler)
        snap = broker.get_account_snapshot()
        self.assertAlmostEqual(snap.usd_cash, 4321.55)
        self.assertIn("TQQQ", snap.positions)
        self.assertIn("VOO", snap.positions)
        self.assertNotIn("ZERO", snap.positions)
        self.assertEqual(len(snap.open_orders), 1)
        self.assertEqual(snap.open_orders[0].status, "PARTIAL")
        self.assertEqual(snap.open_orders[0].filled_qty, 4)
        self.assertAlmostEqual(snap.open_orders[0].fee_usd, 0.22)

    def test_get_quote_selects_prev_close_with_and_without_today_candle(self) -> None:
        candles_with_today = [
            {"timestamp": "2026-10-05T13:00:00+09:00", "closePrice": "505.00"},
            {"timestamp": "2026-10-02T13:00:00+09:00", "closePrice": "500.00"},
        ]
        candles_only_prev = [
            {"timestamp": "2026-10-02T13:00:00+09:00", "closePrice": "500.00"},
            {"timestamp": "2026-10-01T13:00:00+09:00", "closePrice": "495.00"},
        ]

        for candles, expected_prev in ((candles_with_today, 500.0), (candles_only_prev, 500.0), ([], 0.0)):
            def handler(req: dict[str, Any], _c: Any = candles) -> tuple[int, dict[str, str], bytes]:
                if req["path"] == "/oauth2/token":
                    return _json_resp(200, {"access_token": "tok", "token_type": "Bearer", "expires_in": 3600})
                if req["path"] == "/api/v1/prices":
                    self.assertEqual(req["query"], {"symbols": "QQQ"})
                    return _json_resp(200, {"result": [{"symbol": "QQQ", "lastPrice": "505.00", "timestamp": "2026-10-05T15:00:00Z"}]})
                if req["path"] == "/api/v1/candles":
                    self.assertEqual(req["query"]["interval"], "1d")
                    self.assertEqual(req["query"]["count"], "2")
                    self.assertEqual(req["query"]["adjusted"], "false")
                    return _json_resp(200, {"result": {"candles": _c, "nextBefore": None}})
                raise AssertionError(req["path"])

            broker, _ = self._make_broker(handler)
            broker._last_us_trade_date = "2026-10-05"
            q = broker.get_quote("QQQ")
            self.assertAlmostEqual(q.last_price, 505.0)
            self.assertAlmostEqual(q.prev_close, expected_prev)
            if expected_prev == 0.0:
                self.assertIsNone(q.daily_return)
            else:
                self.assertAlmostEqual(q.daily_return or 0.0, 0.01)

    def test_place_limit_order_formatting_and_timeout(self) -> None:
        captured: list[dict[str, Any]] = []

        def handler(req: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
            if req["path"] == "/oauth2/token":
                return _json_resp(200, {"access_token": "tok", "token_type": "Bearer", "expires_in": 3600})
            if req["path"] == "/api/v1/orders":
                body = json.loads(req["body"].decode("utf-8"))
                captured.append(body)
                return _json_resp(200, {"result": {"orderId": "OID-99", "clientOrderId": body["clientOrderId"]}})
            raise AssertionError(req["path"])

        broker, _ = self._make_broker(handler)
        long_cid = "ratchet:2026-10-05/buy/TQQQ/extra-very-long-suffix-123456"
        st1 = broker.place_limit_order(OrderRequest("TQQQ", "BUY", 15, 62.346, long_cid))
        st2 = broker.place_limit_order(OrderRequest("XYZ", "BUY", 10, 0.87654, "short-id"))

        self.assertEqual(st1.order_id, "OID-99")
        self.assertEqual(captured[0]["orderType"], "LIMIT")
        self.assertEqual(captured[0]["timeInForce"], "DAY")
        self.assertEqual(captured[0]["quantity"], "15")
        self.assertEqual(captured[0]["price"], "62.35")
        self.assertLessEqual(len(captured[0]["clientOrderId"]), 36)
        self.assertNotIn(":", captured[0]["clientOrderId"])
        self.assertNotIn("/", captured[0]["clientOrderId"])
        self.assertEqual(captured[1]["price"], "0.8765")
        self.assertEqual(st2.client_order_id, "short-id")

        # Socket timeout on order submit -> OrderTimeoutError
        def timeout_handler(req: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
            if req["path"] == "/oauth2/token":
                return _json_resp(200, {"access_token": "tok", "token_type": "Bearer", "expires_in": 3600})
            raise socket.timeout("read timed out")

        b_to, _ = self._make_broker(timeout_handler)
        with self.assertRaises(OrderTimeoutError):
            b_to.place_limit_order(OrderRequest("TQQQ", "BUY", 1, 50.0, "cid-to"))

    def test_order_status_mapping_and_cancel_already_filled(self) -> None:
        status_cases = {
            "PENDING": "OPEN",
            "PENDING_CANCEL": "OPEN",
            "PARTIAL_FILLED": "PARTIAL",
            "FILLED": "FILLED",
            "CANCELED": "CANCELLED",
            "REJECTED": "CANCELLED",
        }
        for toss_st, expected in status_cases.items():
            def handler(req: dict[str, Any], _st: str = toss_st) -> tuple[int, dict[str, str], bytes]:
                if req["path"] == "/oauth2/token":
                    return _json_resp(200, {"access_token": "tok", "token_type": "Bearer", "expires_in": 3600})
                if req["path"] == "/api/v1/orders/O1":
                    return _json_resp(
                        200,
                        {
                            "result": {
                                "orderId": "O1",
                                "symbol": "SGOV",
                                "side": "SELL",
                                "status": _st,
                                "quantity": "10",
                                "price": "100.00",
                                "execution": {"filledQuantity": "10" if _st == "FILLED" else "0", "averageFilledPrice": "100.00", "commission": "0.50"},
                            }
                        },
                    )
                raise AssertionError(req["path"])

            broker, _ = self._make_broker(handler)
            res = broker.get_order_status("O1")
            self.assertEqual(res.status, expected, f"{toss_st} -> {expected}")

        # Normal cancel when order still shows PENDING_CANCEL -> coerced to CANCELLED
        def cancel_pending_handler(req: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
            if req["path"] == "/oauth2/token":
                return _json_resp(200, {"access_token": "tok", "token_type": "Bearer", "expires_in": 3600})
            if req["path"] == "/api/v1/orders/O2/cancel":
                return _json_resp(200, {"result": {"orderId": "O2-CANCEL"}})
            if req["path"] == "/api/v1/orders/O2":
                return _json_resp(
                    200,
                    {"result": {"orderId": "O2", "symbol": "SGOV", "side": "SELL", "status": "PENDING_CANCEL", "quantity": "5", "price": "99.00", "execution": {"filledQuantity": "0"}}},
                )
            raise AssertionError(req["path"])

        b_cp, _ = self._make_broker(cancel_pending_handler)
        self.assertEqual(b_cp.cancel_order("O2").status, "CANCELLED")

        # 409 already-filled falls back cleanly to get_order_status
        def cancel_filled_handler(req: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
            if req["path"] == "/oauth2/token":
                return _json_resp(200, {"access_token": "tok", "token_type": "Bearer", "expires_in": 3600})
            if req["path"] == "/api/v1/orders/O3/cancel":
                return _json_resp(409, {"error": {"requestId": "req-409", "code": "already-filled", "message": "already filled"}})
            if req["path"] == "/api/v1/orders/O3":
                return _json_resp(
                    200,
                    {"result": {"orderId": "O3", "symbol": "SGOV", "side": "SELL", "status": "FILLED", "quantity": "5", "price": "100.00", "execution": {"filledQuantity": "5", "averageFilledPrice": "100.05", "commission": "0.50"}}},
                )
            raise AssertionError(req["path"])

        b_cf, _ = self._make_broker(cancel_filled_handler)
        st = b_cf.cancel_order("O3")
        self.assertEqual(st.status, "FILLED")
        self.assertEqual(st.filled_qty, 5)

    def test_http_error_mapping(self) -> None:
        cases = [
            (403, {"error": {"requestId": "r1", "code": "ip-not-allowed", "message": "blocked"}}, IpNotAllowedError, "ip-not-allowed"),
            (401, {"error": {"requestId": "r2", "code": "token-revoked", "message": "revoked"}}, AuthExpiredError, "token-revoked"),
            (429, {"error": {"requestId": "r3", "code": "rate-limit-exceeded", "message": "slow down"}}, TransientApiError, "Retry-After=2s"),
            (503, {"error": {"requestId": "r4", "code": "maintenance", "message": "down"}}, TransientApiError, "maintenance"),
            (422, {"error": {"requestId": "r5", "code": "prerequisite-required", "message": "agree terms"}}, BrokerError, "r5"),
        ]
        for code, payload, exc_cls, expected_substr in cases:
            def handler(req: dict[str, Any], _c: int = code, _p: Any = payload) -> tuple[int, dict[str, str], bytes]:
                if req["path"] == "/oauth2/token":
                    return _json_resp(200, {"access_token": "tok", "token_type": "Bearer", "expires_in": 3600})
                hdrs = {"Retry-After": "2"} if _c == 429 else {}
                return _json_resp(_c, _p, hdrs)

            broker, _ = self._make_broker(handler)
            with self.assertRaises(exc_cls) as ctx:
                broker.get_us_commission_rate()
            self.assertIn(expected_substr, str(ctx.exception))

    def test_engine_integration_reentry_and_token_refresh(self) -> None:
        # 160 flat -> gradual drawdown to -30.5% -> gradual rebound -> 30W breakout to 101 (+7.4%)
        seq = [100.0] * 160 + [90.0, 80.0, 69.5, 78.0, 86.0, 94.0, 101.0]
        bars = _bars(seq)
        state = {"sgov": 100.0, "tqqq": 0.0, "cash": 50.0, "orders": {}, "token_ver": 0, "revoked_once": False}

        def handler(req: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
            p = req["path"]
            if p == "/oauth2/token":
                state["token_ver"] += 1
                return _json_resp(200, {"access_token": f"tok-v{state['token_ver']}", "token_type": "Bearer", "expires_in": 3600})
            if p == "/api/v1/market-calendar/US":
                if not state["revoked_once"]:
                    state["revoked_once"] = True
                    return _json_resp(401, {"error": {"requestId": "r401", "code": "expired-token", "message": "expired"}})
                return _json_resp(
                    200,
                    {
                        "result": {
                            "today": {
                                "date": bars[-1].date.isoformat(),
                                "regularMarket": {"startTime": "2025-08-01T13:00:00+00:00", "endTime": "2025-09-01T20:00:00+00:00"},
                            },
                            "previousBusinessDay": {"date": bars[-2].date.isoformat(), "regularMarket": None},
                            "nextBusinessDay": {"date": "2025-09-02", "regularMarket": None},
                        }
                    },
                )
            if p == "/api/v1/buying-power":
                return _json_resp(200, {"result": {"currency": "USD", "cashBuyingPower": f"{state['cash']:.2f}"}})
            if p == "/api/v1/holdings":
                items = []
                if state["sgov"] > 0:
                    items.append({"symbol": "SGOV", "quantity": str(int(state["sgov"])), "averagePurchasePrice": "100.00"})
                if state["tqqq"] > 0:
                    items.append({"symbol": "TQQQ", "quantity": str(int(state["tqqq"])), "averagePurchasePrice": "50.00"})
                return _json_resp(200, {"result": {"items": items}})
            if p == "/api/v1/orders" and req["method"] == "GET":
                return _json_resp(200, {"result": {"orders": [], "nextCursor": None, "hasNext": False}})
            if p == "/api/v1/prices":
                sym = req["query"]["symbols"]
                px = {"QQQ": "101.00", "TQQQ": "50.00", "SGOV": "100.00"}[sym]
                return _json_resp(200, {"result": [{"symbol": sym, "lastPrice": px, "timestamp": "2025-08-25T15:00:00Z"}]})
            if p == "/api/v1/candles":
                sym = req["query"]["symbol"]
                prev_px = {"QQQ": "94.00", "TQQQ": "50.00", "SGOV": "100.00"}[sym]
                return _json_resp(
                    200,
                    {"result": {"candles": [{"timestamp": f"{bars[-2].date.isoformat()}T13:00:00+09:00", "closePrice": prev_px}], "nextBefore": None}},
                )
            if p == "/api/v1/orders" and req["method"] == "POST":
                body = json.loads(req["body"].decode("utf-8"))
                oid = f"TOSS-{len(state['orders']) + 1}"
                qty = int(body["quantity"])
                sym = body["symbol"]
                side = body["side"]
                fill_px = 100.0 if sym == "SGOV" else 50.0
                fee = round(qty * fill_px * 0.001, 2)
                if side == "SELL":
                    state["sgov"] -= qty
                    state["cash"] += qty * fill_px - fee
                else:
                    state["tqqq"] += qty
                    state["cash"] -= qty * fill_px + fee
                state["orders"][oid] = {
                    "orderId": oid,
                    "symbol": sym,
                    "side": side,
                    "status": "FILLED",
                    "quantity": str(qty),
                    "price": body["price"],
                    "clientOrderId": body["clientOrderId"],
                    "execution": {
                        "filledQuantity": str(qty),
                        "averageFilledPrice": f"{fill_px:.2f}",
                        "commission": f"{fee:.2f}",
                    },
                }
                return _json_resp(200, {"result": {"orderId": oid, "clientOrderId": body["clientOrderId"]}})
            if p.startswith("/api/v1/orders/TOSS-"):
                oid = p.split("/")[-1]
                return _json_resp(200, {"result": state["orders"][oid]})
            raise AssertionError(f"Unexpected {req['method']} {p}")

        broker, _ = self._make_broker(handler, now_iso="2025-08-25T15:00:00+00:00")
        provider = FunctionMarketDataProvider(lambda as_of: [b for b in bars if as_of is None or b.date <= as_of])
        cfg = BotConfig(dry_run=False)
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)

        self.assertEqual(rep.status, "EXECUTED")
        self.assertEqual(rep.plan.action_code, "REENTRY_BUY")
        self.assertEqual(state["token_ver"], 2)  # initial + 1 auto-refresh after 401
        self.assertEqual(state["sgov"], 0.0)
        self.assertGreater(state["tqqq"], 0.0)
        self.assertGreaterEqual(state["cash"], 0.0)
        self.assertEqual(len(rep.executed_orders), 2)
        self.assertEqual(rep.executed_orders[0].side, "SELL")
        self.assertEqual(rep.executed_orders[1].side, "BUY")


class TestInteractiveCli(unittest.TestCase):
    def _make_bull_env(self) -> tuple[Any, FunctionMarketDataProvider, list[ds.PriceBar]]:
        from ratchet_bot import PaperBroker

        bars = _bars([100.0] * 165)
        broker = PaperBroker(initial_cash_usd=5_000.0, fee_rate=0.001)
        broker.set_quote("QQQ", 500.0, 500.0, bars[-1].date.isoformat())
        broker.set_quote("TQQQ", 50.0, 50.0, bars[-1].date.isoformat())
        broker.set_quote("SGOV", 100.0, 100.0, bars[-1].date.isoformat())
        provider = FunctionMarketDataProvider(lambda as_of: [b for b in bars if as_of is None or b.date <= as_of])
        return broker, provider, bars

    def test_interactive_preview_cancel_submits_zero_orders(self) -> None:
        broker, provider, bars = self._make_bull_env()
        with tempfile.TemporaryDirectory() as tmp:
            rc = run_interactive_session(
                broker, provider, BotConfig(), Path(tmp), bars[-1].date, input_fn=lambda _: ""
            )
        self.assertEqual(rc, 0)
        self.assertEqual(len(broker.submitted_orders), 0)
        self.assertAlmostEqual(broker.usd_cash, 5_000.0)

    def test_interactive_execute_confirm_places_orders(self) -> None:
        broker, provider, bars = self._make_bull_env()
        with tempfile.TemporaryDirectory() as tmp:
            rc = run_interactive_session(
                broker, provider, BotConfig(), Path(tmp), bars[-1].date, input_fn=lambda _: "EXECUTE"
            )
        self.assertEqual(rc, 0)
        self.assertEqual(len(broker.submitted_orders), 1)
        self.assertIn("TQQQ", broker.positions)

    def test_interactive_hold_exits_without_prompt(self) -> None:
        broker, provider, bars = self._make_bull_env()
        broker.usd_cash = 50.0
        broker.user_deposit_usd(5_000.0)
        broker.user_manual_buy("TQQQ", 99, 50.0)
        broker.usd_cash = 50.0  # dust < $120 min
        prompted = False

        def fail_if_called(_: str) -> str:
            nonlocal prompted
            prompted = True
            return "EXECUTE"

        with tempfile.TemporaryDirectory() as tmp:
            rc = run_interactive_session(
                broker, provider, BotConfig(), Path(tmp), bars[-1].date, input_fn=fail_if_called
            )
        self.assertEqual(rc, 0)
        self.assertFalse(prompted)
        self.assertEqual(len(broker.submitted_orders), 0)


if __name__ == "__main__":
    unittest.main()
