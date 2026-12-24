"""Pure deterministic strategy math for Ratchet 15-30/30 (10% DB, ^NDX signal)."""

from __future__ import annotations

import math
from typing import Sequence

import disparity_softmax as ds

from .models import (
    AccountSnapshot,
    BotConfig,
    OrderRequest,
    Quote,
    RatchetState,
    TradePlan,
)


def compute_concave_weight(
    dd: float,
    d0: float = 0.15,
    d1: float = 0.30,
    power: float = 2.0,
) -> float:
    """Return allowed risky weight in [0.0, 1.0] for non-negative drawdown `dd`."""
    if not math.isfinite(dd):
        raise ValueError(f"Non-finite drawdown: {dd}")
    if not (0.0 <= d0 < d1 < 1.0):
        raise ValueError(f"Invalid drawdown bounds: {(d0, d1)}")
    if power <= 0.0:
        raise ValueError(f"power must be positive: {power}")
    if dd <= d0:
        return 1.0
    if dd >= d1:
        return 0.0
    u = (dd - d0) / (d1 - d0)
    return max(0.0, min(1.0, 1.0 - (u ** power)))


def recompute_ratchet_state(
    ndx_bars: Sequence[ds.PriceBar],
    d0: float = 0.15,
    d1: float = 0.30,
    power: float = 2.0,
    breakout_days: int = 150,
) -> RatchetState:
    """Compute exact monotonic ratchet state from ^NDX history.

    - `peak_price` only resets on new highs while `allowed_w == 1.0`, or on a
      `breakout_days` high breakout while `allowed_w < 1.0`.
    - During a drawdown episode, `allowed_w` only ever decreases (monotonic).
    """
    if len(ndx_bars) < 2:
        raise ValueError("Need at least 2 signal bars.")
    bars = sorted({b.date: b for b in ndx_bars}.values(), key=lambda b: b.date)
    closes = [b.close if b.close > 0 else b.adj_close for b in bars]
    for b, c in zip(bars, closes):
        if not math.isfinite(c) or c <= 0.0:
            raise ValueError(f"Invalid price on {b.date}: {c}")

    allowed_w = 1.0
    peak_price = closes[0]
    peak_date = bars[0].date.isoformat()
    max_dd_ep = 0.0
    ep_start: str | None = None
    reentry_today = False
    breakout_high = closes[0]
    dd = 0.0
    w_curve = 1.0

    for i, bar in enumerate(bars):
        p = closes[i]
        d_str = bar.date.isoformat()
        lo = max(0, i - breakout_days)
        breakout_high = max(closes[lo:i]) if i > lo else p
        reentry_today = False

        if allowed_w >= 1.0 - 1e-12:
            if p > peak_price:
                peak_price = p
                peak_date = d_str
            dd = max(0.0, 1.0 - p / peak_price)
            w_curve = compute_concave_weight(dd, d0, d1, power)
            if w_curve < 1.0 - 1e-9:
                allowed_w = w_curve
                max_dd_ep = dd
                ep_start = d_str
        else:
            if i >= breakout_days and p >= breakout_high:
                allowed_w = 1.0
                peak_price = p
                peak_date = d_str
                max_dd_ep = 0.0
                ep_start = None
                dd = 0.0
                w_curve = 1.0
                reentry_today = True
            else:
                dd = max(0.0, 1.0 - p / peak_price)
                max_dd_ep = max(max_dd_ep, dd)
                w_curve = compute_concave_weight(dd, d0, d1, power)
                if w_curve < allowed_w:
                    allowed_w = w_curve

    return RatchetState(
        as_of_date=bars[-1].date.isoformat(),
        latest_price=closes[-1],
        prev_price=closes[-2],
        peak_price=peak_price,
        peak_date=peak_date,
        dd=dd,
        max_dd_ep=max_dd_ep,
        breakout_high=breakout_high,
        curve_weight=w_curve,
        allowed_weight=allowed_w,
        is_reentry_today=reentry_today,
        episode_start=ep_start,
    )


def compute_affordable_buy_qty(
    deployable_cash_usd: float,
    limit_price: float,
    fee_rate: float,
    buffer_pct: float = 0.0,
) -> int:
    """Compute max integer shares affordable reserving fee and safety buffer."""
    if deployable_cash_usd <= 0.0 or limit_price <= 0.0:
        return 0
    usable = deployable_cash_usd * max(0.0, 1.0 - buffer_pct)
    per_share_cost = limit_price * (1.0 + max(0.0, fee_rate))
    return max(0, int(math.floor(usable / per_share_cost + 1e-9)))


def _limit_buy_price(last_price: float, slippage_pct: float) -> float:
    return round(last_price * (1.0 + slippage_pct), 2)


def _limit_sell_price(last_price: float, slippage_pct: float) -> float:
    return round(max(0.01, last_price * (1.0 - slippage_pct)), 2)


def decide_trade_plan(
    state: RatchetState,
    account: AccountSnapshot,
    quotes: dict[str, Quote],
    config: BotConfig,
) -> TradePlan:
    """Determine deterministic 0, 1, or 2-step order plan respecting Ratchet rules.

    Unrelated holdings in `account.positions` are completely ignored.
    `config.keep_cash_reserve_usd` is excluded from deployable strategy USD.
    """
    exec_t = config.exec_ticker
    cash_t = config.cash_ticker
    q_exec = quotes[exec_t].last_price
    q_cash = quotes[cash_t].last_price
    if q_exec <= 0.0 or q_cash <= 0.0:
        raise ValueError("Execution/cash ETF quotes must be positive.")

    exec_pos = account.positions.get(exec_t)
    cash_pos = account.positions.get(cash_t)
    exec_sh = int(math.floor(exec_pos.shares + 1e-9)) if exec_pos else 0
    cash_sh = int(math.floor(cash_pos.shares + 1e-9)) if cash_pos else 0

    exec_val = exec_sh * q_exec
    cash_etf_val = cash_sh * q_cash
    deployable_usd = max(0.0, account.usd_cash - max(0.0, config.keep_cash_reserve_usd))
    total_eq = exec_val + cash_etf_val + deployable_usd
    min_trade = config.effective_min_trade_usd(total_eq)

    cur_w_pct = (exec_val / total_eq * 100.0) if total_eq > 0.0 else 0.0
    allowed_w_pct = state.allowed_weight * 100.0
    trim_gap_pct = cur_w_pct - allowed_w_pct

    cid_base = f"ratchet-{state.as_of_date}"

    if total_eq <= 1e-6:
        return TradePlan(
            action_code="HOLD",
            reason="전략 운용 가능 자산이 0원입니다.",
            strategy_equity_usd=0.0,
            exec_value_usd=0.0,
            cash_etf_value_usd=0.0,
            deployable_usd=0.0,
            current_exec_weight_pct=0.0,
            allowed_weight_pct=allowed_w_pct,
            trim_gap_pct=0.0,
        )

    # Case 1: Bull / 30W re-entry (100% target)
    if state.allowed_weight >= 0.9999:
        sell_order: OrderRequest | None = None
        buy_order: OrderRequest | None = None
        est_proceeds = 0.0
        if cash_sh >= 1:
            lim_sell = _limit_sell_price(q_cash, config.limit_slippage_pct)
            sell_order = OrderRequest(
                ticker=cash_t,
                side="SELL",
                qty=cash_sh,
                limit_price=lim_sell,
                client_order_id=f"{cid_base}-sell-{cash_t}",
                reason="100% 복귀/보유 구간 — SGOV 전량 매도",
            )
            est_proceeds = cash_sh * q_cash * (1.0 - config.fee_rate)

        total_buy_cash = deployable_usd + est_proceeds
        lim_buy = _limit_buy_price(q_exec, config.limit_slippage_pct)
        if sell_order is not None or total_buy_cash >= min_trade:
            buy_qty = compute_affordable_buy_qty(
                total_buy_cash, lim_buy, config.fee_rate, config.buy_cash_buffer_pct
            )
            if buy_qty >= 1:
                buy_order = OrderRequest(
                    ticker=exec_t,
                    side="BUY",
                    qty=buy_qty,
                    limit_price=lim_buy,
                    client_order_id=f"{cid_base}-buy-{exec_t}",
                    reason="100% 보유/재진입 — TQQQ 매수",
                )

        if sell_order is not None or buy_order is not None:
            code = "REENTRY_BUY" if (state.is_reentry_today or sell_order is not None) else "BUY_SWEEP"
            reason = (
                "30주 신고가 재진입 또는 SGOV→TQQQ 전환 실행"
                if code == "REENTRY_BUY"
                else f"정상 보유 구간(100%) — 유휴 USD(${deployable_usd:.2f})를 {exec_t}로 스윕"
            )
            return TradePlan(
                action_code=code,
                reason=reason,
                strategy_equity_usd=total_eq,
                exec_value_usd=exec_val,
                cash_etf_value_usd=cash_etf_val,
                deployable_usd=deployable_usd,
                current_exec_weight_pct=cur_w_pct,
                allowed_weight_pct=allowed_w_pct,
                trim_gap_pct=trim_gap_pct,
                sell_order=sell_order,
                buy_ticker=exec_t if buy_order else None,
                buy_target_usd=total_buy_cash if buy_order else 0.0,
                buy_order=buy_order,
            )

        return TradePlan(
            action_code="HOLD",
            reason=f"정상 보유 구간(100%) — 추가 매수 가능 현금(${deployable_usd:.2f})이 최소 기준(${min_trade:.0f}) 미만",
            strategy_equity_usd=total_eq,
            exec_value_usd=exec_val,
            cash_etf_value_usd=cash_etf_val,
            deployable_usd=deployable_usd,
            current_exec_weight_pct=cur_w_pct,
            allowed_weight_pct=allowed_w_pct,
            trim_gap_pct=trim_gap_pct,
        )

    # Case 2: Full exit (-30%, 0% target)
    if state.allowed_weight <= 0.0001:
        sell_order = None
        buy_order = None
        est_proceeds = 0.0
        if exec_sh >= 1:
            lim_sell = _limit_sell_price(q_exec, config.limit_slippage_pct)
            sell_order = OrderRequest(
                ticker=exec_t,
                side="SELL",
                qty=exec_sh,
                limit_price=lim_sell,
                client_order_id=f"{cid_base}-sell-{exec_t}-all",
                reason="-30% 전량 탈출 — TQQQ 전량 매도",
            )
            est_proceeds = exec_sh * q_exec * (1.0 - config.fee_rate)

        total_buy_cash = deployable_usd + est_proceeds
        lim_buy = _limit_buy_price(q_cash, config.limit_slippage_pct)
        if sell_order is not None or total_buy_cash >= min_trade:
            buy_qty = compute_affordable_buy_qty(
                total_buy_cash, lim_buy, config.fee_rate, config.buy_cash_buffer_pct
            )
            if buy_qty >= 1:
                buy_order = OrderRequest(
                    ticker=cash_t,
                    side="BUY",
                    qty=buy_qty,
                    limit_price=lim_buy,
                    client_order_id=f"{cid_base}-buy-{cash_t}",
                    reason="전량 탈출/현금 대기 — SGOV 매수",
                )

        if sell_order is not None or buy_order is not None:
            code = "FULL_EXIT" if sell_order is not None else "BUY_SWEEP"
            reason = (
                f"낙폭 -30% 도달 — {exec_t} 전량 매도 후 {cash_t} 전환"
                if code == "FULL_EXIT"
                else f"현금 대기 구간(0%) — 유휴 USD(${deployable_usd:.2f})를 {cash_t}로 스윕"
            )
            return TradePlan(
                action_code=code,
                reason=reason,
                strategy_equity_usd=total_eq,
                exec_value_usd=exec_val,
                cash_etf_value_usd=cash_etf_val,
                deployable_usd=deployable_usd,
                current_exec_weight_pct=cur_w_pct,
                allowed_weight_pct=allowed_w_pct,
                trim_gap_pct=trim_gap_pct,
                sell_order=sell_order,
                buy_ticker=cash_t if buy_order else None,
                buy_target_usd=total_buy_cash if buy_order else 0.0,
                buy_order=buy_order,
            )

        return TradePlan(
            action_code="HOLD",
            reason=f"전량 현금 대기(0%) — 유휴 USD(${deployable_usd:.2f})가 최소 기준(${min_trade:.0f}) 미만",
            strategy_equity_usd=total_eq,
            exec_value_usd=exec_val,
            cash_etf_value_usd=cash_etf_val,
            deployable_usd=deployable_usd,
            current_exec_weight_pct=cur_w_pct,
            allowed_weight_pct=allowed_w_pct,
            trim_gap_pct=trim_gap_pct,
        )

    # Case 3: Active drawdown ratchet episode (0 < allowed_weight < 100%) — NEVER BUY TQQQ!
    sell_order = None
    buy_order = None
    est_proceeds = 0.0
    if trim_gap_pct >= config.trim_deadband_pct and exec_sh >= 1:
        target_exec_val = total_eq * state.allowed_weight
        excess_usd = max(0.0, exec_val - target_exec_val)
        if excess_usd >= min_trade:
            sell_qty = min(exec_sh, max(1, int(round(excess_usd / q_exec))))
            lim_sell = _limit_sell_price(q_exec, config.limit_slippage_pct)
            sell_order = OrderRequest(
                ticker=exec_t,
                side="SELL",
                qty=sell_qty,
                limit_price=lim_sell,
                client_order_id=f"{cid_base}-trim-{exec_t}",
                reason=f"감축 DB({config.trim_deadband_pct:.0f}%p) 돌파 — {exec_t} 부분 매도",
            )
            est_proceeds = sell_qty * q_exec * (1.0 - config.fee_rate)

    total_buy_cash = deployable_usd + est_proceeds
    lim_buy = _limit_buy_price(q_cash, config.limit_slippage_pct)
    if sell_order is not None or total_buy_cash >= min_trade:
        buy_qty = compute_affordable_buy_qty(
            total_buy_cash, lim_buy, config.fee_rate, config.buy_cash_buffer_pct
        )
        if buy_qty >= 1:
            buy_order = OrderRequest(
                ticker=cash_t,
                side="BUY",
                qty=buy_qty,
                limit_price=lim_buy,
                client_order_id=f"{cid_base}-buy-{cash_t}",
                reason="감축 구간 (추매 금지) — SGOV 매수",
            )

    if sell_order is not None:
        return TradePlan(
            action_code="TRIM_SELL",
            reason=f"라쳇 상한({allowed_w_pct:.1f}%) 대비 초과(+{trim_gap_pct:.1f}%p ≥ {config.trim_deadband_pct:.0f}%p) — {exec_t} 부분 손절 후 {cash_t} 매수",
            strategy_equity_usd=total_eq,
            exec_value_usd=exec_val,
            cash_etf_value_usd=cash_etf_val,
            deployable_usd=deployable_usd,
            current_exec_weight_pct=cur_w_pct,
            allowed_weight_pct=allowed_w_pct,
            trim_gap_pct=trim_gap_pct,
            sell_order=sell_order,
            buy_ticker=cash_t if buy_order else None,
            buy_target_usd=total_buy_cash if buy_order else 0.0,
            buy_order=buy_order,
        )

    if buy_order is not None:
        return TradePlan(
            action_code="BUY_SWEEP",
            reason=f"라쳇 감축 구간 (추매 금지) — {exec_t} 유지, 유휴 USD(${deployable_usd:.2f})만 {cash_t}로 스윕",
            strategy_equity_usd=total_eq,
            exec_value_usd=exec_val,
            cash_etf_value_usd=cash_etf_val,
            deployable_usd=deployable_usd,
            current_exec_weight_pct=cur_w_pct,
            allowed_weight_pct=allowed_w_pct,
            trim_gap_pct=trim_gap_pct,
            sell_order=None,
            buy_ticker=cash_t,
            buy_target_usd=total_buy_cash,
            buy_order=buy_order,
        )

    return TradePlan(
        action_code="HOLD",
        reason=f"라쳇 감축 구간 (상한 {allowed_w_pct:.1f}%, 현재 {cur_w_pct:.1f}%) — 추매 금지 및 감축 DB 이내 관망",
        strategy_equity_usd=total_eq,
        exec_value_usd=exec_val,
        cash_etf_value_usd=cash_etf_val,
        deployable_usd=deployable_usd,
        current_exec_weight_pct=cur_w_pct,
        allowed_weight_pct=allowed_w_pct,
        trim_gap_pct=trim_gap_pct,
    )
