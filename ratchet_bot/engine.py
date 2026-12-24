"""Deterministic execution engine with safety circuit breakers for ratchet_bot."""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Callable, TypeVar

from .broker import BrokerClient
from .market_data import MarketDataProvider
from .models import (
    AccountSnapshot,
    AuthExpiredError,
    BotConfig,
    IpNotAllowedError,
    OrderRequest,
    OrderStatus,
    OrderTimeoutError,
    Quote,
    RatchetState,
    RunReport,
    TransientApiError,
)
from .strategy import compute_affordable_buy_qty, decide_trade_plan, recompute_ratchet_state

T = TypeVar("T")


class RatchetBotEngine:
    """Orchestrates daily signal check, circuit breakers, 2-step serial orders, and audit logs."""

    def __init__(
        self,
        broker: BrokerClient,
        data_provider: MarketDataProvider,
        config: BotConfig | None = None,
        state_dir: Path | None = None,
    ) -> None:
        self.broker = broker
        self.data_provider = data_provider
        self.config = config or BotConfig()
        self.state_dir = state_dir
        self.state_path = (state_dir / "state.json") if state_dir else None
        self.audit_path = (state_dir / "audit.jsonl") if state_dir else None

    def _call_read(self, fn: Callable[[], T]) -> T:
        """Retry read calls once on AuthExpiredError and bounded times on TransientApiError."""
        refreshed = False
        transient_left = max(0, self.config.max_read_retries)
        while True:
            try:
                return fn()
            except IpNotAllowedError:
                raise
            except AuthExpiredError:
                if refreshed:
                    raise
                refreshed = True
                self.broker.refresh_token()
            except TransientApiError:
                if transient_left <= 0:
                    raise
                transient_left -= 1

    def _load_persisted_state(self) -> tuple[dict[str, object] | None, str | None]:
        if self.state_path is None or not self.state_path.exists():
            return {}, None
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            return None, f"state.json 파싱 실패: {exc}"
        if not isinstance(raw, dict):
            return None, "state.json 형식이 dict가 아닙니다."
        if "ratchet_state" in raw and raw["ratchet_state"] is not None:
            rs = raw["ratchet_state"]
            if not isinstance(rs, dict) or not {"peak_price", "allowed_weight", "as_of_date"}.issubset(rs.keys()):
                return None, "state.json ratchet_state 필수 필드가 누락되었습니다."
        return raw, None

    def _save_persisted_state(self, state: RatchetState, today: dt.date, public_ip: str) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "last_run_date": today.isoformat(),
            "last_public_ip": public_ip,
            "ratchet_state": state.to_dict(),
        }
        self.state_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _append_audit(self, report: RunReport) -> None:
        if self.audit_path is None:
            return
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(report.to_dict(), ensure_ascii=False) + "\n")

    def _place_order_safe(self, req: OrderRequest) -> OrderStatus:
        """Submit limit order with single token refresh on 401; NEVER retry on timeout."""
        refreshed = False
        while True:
            try:
                return self.broker.place_limit_order(req)
            except AuthExpiredError:
                if refreshed:
                    raise
                refreshed = True
                self.broker.refresh_token()

    def _poll_until_done(self, initial: OrderStatus) -> OrderStatus:
        st = initial
        for _ in range(max(1, self.config.max_poll_attempts)):
            if st.status in ("FILLED", "CANCELLED"):
                return st
            st = self._call_read(lambda oid=st.order_id: self.broker.get_order_status(oid))
            if st.status in ("FILLED", "CANCELLED"):
                return st
        return st

    def run_once(self, today: dt.date, force: bool = False) -> RunReport:
        d_str = today.isoformat()
        report = RunReport(date=d_str, status="UNKNOWN", message="", dry_run=self.config.dry_run)

        # 1. State integrity check & daily idempotency lock
        persisted, corrupt_err = self._load_persisted_state()
        if corrupt_err is not None:
            report.status = "ABORTED_STATE_CORRUPT"
            report.message = corrupt_err
            report.errors.append(corrupt_err)
            self._append_audit(report)
            return report

        assert persisted is not None
        if not self.config.dry_run and not force and persisted.get("last_run_date") == d_str:
            report.status = "SKIPPED_ALREADY_RAN"
            report.message = f"{d_str} 이미 실행 완료되어 중복 실행을 건너뜁니다."
            self._append_audit(report)
            return report

        # 2. Public IP check warning (optional drift detection for dynamic IP users)
        public_ip = ""
        try:
            public_ip = self.broker.get_public_ip()
            prev_ip = persisted.get("last_public_ip")
            if prev_ip and public_ip and prev_ip != public_ip:
                report.warnings.append(f"공인 IP 변경 감지: {prev_ip} -> {public_ip} (토스 화이트리스트 확인 필요)")
        except Exception:  # noqa: BLE001
            pass

        # 3. Market open check & IP/Auth handling
        try:
            is_open = self._call_read(self.broker.is_us_market_open_now)
        except IpNotAllowedError as exc:
            report.status = "ABORTED_IP_BLOCKED"
            report.message = str(exc)
            report.errors.append(str(exc))
            self._append_audit(report)
            return report
        except Exception as exc:  # noqa: BLE001
            report.status = "ABORTED_BROKER_ERROR"
            report.message = str(exc)
            report.errors.append(str(exc))
            self._append_audit(report)
            return report

        if not is_open:
            report.status = "SKIPPED_MARKET_CLOSED"
            report.message = f"{d_str} 미국 시장 휴장/마감 상태입니다."
            self._append_audit(report)
            return report

        # 4. Account snapshot & open-orders guard (managed tickers only)
        try:
            account = self._call_read(self.broker.get_account_snapshot)
        except IpNotAllowedError as exc:
            report.status = "ABORTED_IP_BLOCKED"
            report.message = str(exc)
            report.errors.append(str(exc))
            self._append_audit(report)
            return report
        except Exception as exc:  # noqa: BLE001
            report.status = "ABORTED_BROKER_ERROR"
            report.message = str(exc)
            report.errors.append(str(exc))
            self._append_audit(report)
            return report

        managed = set(self.config.managed_tickers())
        blocking = [o for o in account.open_orders if o.ticker in managed and o.status in ("OPEN", "PARTIAL")]
        if blocking:
            report.status = "ABORTED_OPEN_ORDERS"
            report.message = f"관리 종목 미체결 주문 {len(blocking)}건 존재 — 수동 확인 필요."
            report.errors.append(report.message)
            self._append_audit(report)
            return report

        # 5. Fetch ^NDX bars with dual-source fallback
        try:
            ndx_bars = self.data_provider.get_ndx_bars(as_of=today)
        except Exception as exc:  # noqa: BLE001
            report.status = "ABORTED_DATA_ERROR"
            report.message = f"^NDX 데이터 수집 실패: {exc}"
            report.errors.append(report.message)
            self._append_audit(report)
            return report

        if len(ndx_bars) < 2:
            report.status = "ABORTED_DATA_ERROR"
            report.message = "^NDX 데이터 행 수가 부족합니다."
            report.errors.append(report.message)
            self._append_audit(report)
            return report

        latest_bar = max(ndx_bars, key=lambda b: b.date)
        age_days = (today - latest_bar.date).days
        if age_days > self.config.max_data_age_days:
            report.status = "ABORTED_DATA_ERROR"
            report.message = f"^NDX 데이터가 오래되었습니다 ({latest_bar.date}, {age_days}일 경과)."
            report.errors.append(report.message)
            self._append_audit(report)
            return report

        try:
            state = recompute_ratchet_state(
                ndx_bars,
                d0=self.config.dd_start,
                d1=self.config.dd_end,
                power=self.config.curve_power,
                breakout_days=self.config.breakout_days,
            )
        except Exception as exc:  # noqa: BLE001
            report.status = "ABORTED_DATA_ERROR"
            report.message = f"신호 계산 실패(데이터 오염 의심): {exc}"
            report.errors.append(report.message)
            self._append_audit(report)
            return report

        report.state = state

        # 6. Circuit Breaker A: Single-day extreme ^NDX move
        if abs(state.daily_return) > self.config.max_daily_move_pct:
            report.status = "ABORTED_CIRCUIT_BREAKER"
            report.message = (
                f"^NDX 일간 변동률 이상 ({state.daily_return * 100:+.2f}%, "
                f"한도 ±{self.config.max_daily_move_pct * 100:.1f}%) — 주문 차단."
            )
            report.errors.append(report.message)
            self._append_audit(report)
            return report

        # 7. Fetch broker quotes for QQQ (cross-check), TQQQ, SGOV
        quotes: dict[str, Quote] = {}
        try:
            for tk in (self.config.crosscheck_ticker, self.config.exec_ticker, self.config.cash_ticker):
                q = self._call_read(lambda sym=tk: self.broker.get_quote(sym))
                if not (math.isfinite(q.last_price) and q.last_price > 0.0):
                    raise ValueError(f"Invalid quote for {tk}: {q.last_price}")
                quotes[tk] = q
        except IpNotAllowedError as exc:
            report.status = "ABORTED_IP_BLOCKED"
            report.message = str(exc)
            report.errors.append(str(exc))
            self._append_audit(report)
            return report
        except Exception as exc:  # noqa: BLE001
            report.status = "ABORTED_DATA_ERROR"
            report.message = f"브로커 시세 조회 실패: {exc}"
            report.errors.append(report.message)
            self._append_audit(report)
            return report

        # 8. Circuit Breaker B: ^NDX vs broker QQQ daily return divergence (catches QQQ splits!)
        qqq_ret = quotes[self.config.crosscheck_ticker].daily_return
        if qqq_ret is not None:
            div = abs(state.daily_return - qqq_ret)
            if div > self.config.max_feed_divergence_pct:
                report.status = "ABORTED_CIRCUIT_BREAKER"
                report.message = (
                    f"^NDX({state.daily_return * 100:+.2f}%) vs {self.config.crosscheck_ticker}({qqq_ret * 100:+.2f}%) "
                    f"괴리 {div * 100:.2f}% > {self.config.max_feed_divergence_pct * 100:.2f}% (액면분할/오염 의심) — 주문 차단."
                )
                report.errors.append(report.message)
                self._append_audit(report)
                return report

        # 9. Decide deterministic trade plan
        plan = decide_trade_plan(state, account, quotes, self.config)
        report.plan = plan

        if self.config.dry_run:
            report.status = "DRY_RUN"
            report.message = f"[DRY_RUN] {plan.action_code}: {plan.reason}"
            report.account_after = account
            self._append_audit(report)
            return report

        if plan.sell_order is None and plan.buy_order is None:
            report.status = "NO_ACTION"
            report.message = plan.reason
            report.account_after = account
            self._save_persisted_state(state, today, public_ip)
            self._append_audit(report)
            return report

        # 10. 2-Step Serial Execution
        sell_filled_qty = 0
        if plan.sell_order is not None:
            try:
                st = self._place_order_safe(plan.sell_order)
            except IpNotAllowedError as exc:
                report.status = "ABORTED_IP_BLOCKED"
                report.message = str(exc)
                report.errors.append(str(exc))
                self._append_audit(report)
                return report
            except OrderTimeoutError as exc:
                report.status = "ABORTED_ORDER_TIMEOUT"
                report.message = f"매도 주문 타임아웃 (중복 발주 방지 중단): {exc}"
                report.errors.append(report.message)
                self._append_audit(report)
                return report

            st = self._poll_until_done(st)
            if st.status != "FILLED":
                # Cancel remaining unfilled shares
                st = self._call_read(lambda oid=st.order_id: self.broker.cancel_order(oid))
                report.executed_orders.append(st)
                if st.filled_qty <= 0:
                    report.status = "ABORTED_SELL_UNFILLED"
                    report.message = f"매도 주문 미체결 취소({st.order_id}) — 2단계 매수를 실행하지 않습니다."
                    report.errors.append(report.message)
                    report.account_after = self._call_read(self.broker.get_account_snapshot)
                    self._append_audit(report)
                    return report
                report.partial_fill = True
                report.warnings.append(
                    f"매도 부분 체결({st.filled_qty}/{st.qty}주) 후 잔여 취소 — 실제 체결 대금만으로 2단계 진행."
                )
            else:
                report.executed_orders.append(st)
            sell_filled_qty = st.filled_qty

        # Step 2: Re-fetch live account snapshot for exact post-sell USD cash
        if plan.buy_ticker is not None:
            live_acct = self._call_read(self.broker.get_account_snapshot)
            deployable_cash = max(0.0, live_acct.usd_cash - max(0.0, self.config.keep_cash_reserve_usd))
            buy_quote = quotes[plan.buy_ticker]
            lim_buy = round(buy_quote.last_price * (1.0 + self.config.limit_slippage_pct), 2)
            buy_qty = compute_affordable_buy_qty(
                deployable_cash, lim_buy, self.config.fee_rate, self.config.buy_cash_buffer_pct
            )
            min_trade = self.config.effective_min_trade_usd(plan.strategy_equity_usd)
            if buy_qty >= 1 and (sell_filled_qty > 0 or deployable_cash >= min_trade):
                buy_req = OrderRequest(
                    ticker=plan.buy_ticker,
                    side="BUY",
                    qty=buy_qty,
                    limit_price=lim_buy,
                    client_order_id=f"ratchet-{d_str}-buy-{plan.buy_ticker}",
                    reason=plan.buy_order.reason if plan.buy_order else "현금 스윕 매수",
                )
                try:
                    bst = self._place_order_safe(buy_req)
                except IpNotAllowedError as exc:
                    report.status = "ABORTED_IP_BLOCKED"
                    report.message = str(exc)
                    report.errors.append(str(exc))
                    self._append_audit(report)
                    return report
                except OrderTimeoutError as exc:
                    report.status = "ABORTED_ORDER_TIMEOUT"
                    report.message = f"매수 주문 타임아웃 (중복 발주 방지 중단): {exc}"
                    report.errors.append(report.message)
                    self._append_audit(report)
                    return report

                bst = self._poll_until_done(bst)
                if bst.status != "FILLED":
                    bst = self._call_read(lambda oid=bst.order_id: self.broker.cancel_order(oid))
                    report.partial_fill = True
                    report.warnings.append(f"매수 미완료({bst.filled_qty}/{bst.qty}주) 후 잔여 취소.")
                report.executed_orders.append(bst)

        final_acct = self._call_read(self.broker.get_account_snapshot)
        report.account_after = final_acct
        report.status = "EXECUTED_PARTIAL" if report.partial_fill else "EXECUTED"
        report.message = f"{plan.action_code} 완료 (주문 {len(report.executed_orders)}건)"
        self._save_persisted_state(state, today, public_ip)
        self._append_audit(report)
        return report
