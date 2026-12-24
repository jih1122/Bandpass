"""Local CLI runner & 2022-2026 historical paper replay demo for ratchet_bot."""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import tempfile
from pathlib import Path
from typing import Callable, Sequence

import disparity_softmax as ds

from .broker import BrokerClient, PaperBroker, TossOpenApiBroker
from .engine import RatchetBotEngine
from .market_data import CsvStressDataProvider, LiveYahooStooqProvider, MarketDataProvider
from .models import BotConfig, RunReport

ROOT = Path(__file__).resolve().parent.parent


def run_replay_demo() -> int:
    """Replay 2022-01 ~ 2026-12 over real ^NDX/QQQ data with synthetic TQQQ/SGOV and user cashflows."""
    ndx_path = ROOT / "data" / "stress" / "NDX.csv"
    qqq_path = ROOT / "data" / "stress" / "QQQ.csv"
    bil_path = ROOT / "data" / "stress" / "BIL.csv"

    ndx_bars = ds.load_bars_csv(ndx_path)
    qqq_bars = {b.date: b for b in ds.load_bars_csv(qqq_path)}
    bil_bars = {b.date: b for b in ds.load_bars_csv(bil_path)}

    # Build aligned synthetic TQQQ & SGOV series for local offline replay
    dates = [b.date for b in ndx_bars if b.date in qqq_bars and b.date in bil_bars and b.date >= dt.date(2021, 1, 4)]
    tqqq_px: dict[dt.date, float] = {dates[0]: 45.0}
    sgov_px: dict[dt.date, float] = {dates[0]: 100.0}
    for i in range(1, len(dates)):
        d0, d1 = dates[i - 1], dates[i]
        rq = qqq_bars[d1].adj_close / qqq_bars[d0].adj_close - 1.0 + 0.0020 / 252.0
        rf = max(0.0, bil_bars[d1].adj_close / bil_bars[d0].adj_close - 1.0)
        r3 = 3.0 * rq - 0.0088 / 252.0 - 2.0 * (rf + 0.0040 / 252.0)
        tqqq_px[d1] = max(0.5, tqqq_px[d0] * (1.0 + r3))
        sgov_px[d1] = sgov_px[d0] * (1.0 + rf)

    replay_dates = [d for d in dates if d >= dt.date(2022, 1, 3)]
    broker = PaperBroker(initial_cash_usd=10_000.0, fee_rate=0.001)
    provider = CsvStressDataProvider(ndx_path)
    cfg = BotConfig(dry_run=False)

    # Irregular user cash events during replay
    deposits = {
        dt.date(2022, 6, 15): 2000.0,   # during 2022 bear -> MUST sweep to SGOV only!
        dt.date(2024, 3, 15): 3000.0,   # during 2024 bull -> sweeps to TQQQ!
        dt.date(2025, 4, 10): 2000.0,   # during 2025 tariff dip -> sweeps to SGOV only!
    }
    withdrawals = {
        dt.date(2024, 9, 10): 2000.0,   # manual partial TQQQ sell + cash withdrawal
    }

    total_dep = 10_000.0
    total_wd = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        engine = RatchetBotEngine(broker, provider, cfg, state_dir=Path(tmp))
        print("=== Ratchet 15-30/30 (^NDX) 로컬 모의투자 리플레이 (2022-01 ~ 2026-12) ===")
        for idx, d in enumerate(replay_dates):
            prev_d = dates[dates.index(d) - 1]
            broker.set_quote("QQQ", qqq_bars[d].close, qqq_bars[prev_d].close, d.isoformat())
            broker.set_quote("TQQQ", tqqq_px[d], tqqq_px[prev_d], d.isoformat())
            broker.set_quote("SGOV", sgov_px[d], sgov_px[prev_d], d.isoformat())

            if d in deposits:
                broker.user_deposit_usd(deposits[d])
                total_dep += deposits[d]
                print(f"  [사용자 입금] {d} +${deposits[d]:,.0f} (현금 잔고 ${broker.usd_cash:,.2f})")

            if d in withdrawals:
                amt = withdrawals[d]
                tq = broker.positions.get("TQQQ")
                if tq and tq.shares * tqqq_px[d] > amt:
                    sell_sh = int(amt / tqqq_px[d]) + 1
                    broker.user_manual_sell("TQQQ", sell_sh, tqqq_px[d])
                broker.user_withdraw_usd(min(amt, broker.usd_cash))
                total_wd += amt
                print(f"  [사용자 인출] {d} -${amt:,.0f}")

            rep = engine.run_once(d)
            if rep.status.startswith("EXECUTED") or rep.status.startswith("ABORTED"):
                orders_str = ", ".join(f"{o.side} {o.qty} {o.ticker}@${o.avg_fill_price:.2f}" for o in rep.executed_orders)
                print(
                    f"  {d} | {rep.status:10s} | {rep.plan.action_code:11s} | "
                    f"DD -{rep.state.dd * 100:5.2f}% | W={rep.state.allowed_weight * 100:5.1f}% | {orders_str or rep.message}"
                )

        last_d = replay_dates[-1]
        tq_sh = broker.positions["TQQQ"].shares if "TQQQ" in broker.positions else 0.0
        sg_sh = broker.positions["SGOV"].shares if "SGOV" in broker.positions else 0.0
        end_val = tq_sh * tqqq_px[last_d] + sg_sh * sgov_px[last_d] + broker.usd_cash
        print("----------------------------------------------------------------------")
        print(
            f"종료 ({last_d}): TQQQ {tq_sh:.0f}주 (${tq_sh * tqqq_px[last_d]:,.2f}) | "
            f"SGOV {sg_sh:.0f}주 (${sg_sh * sgov_px[last_d]:,.2f}) | USD ${broker.usd_cash:,.2f}"
        )
        print(f"총 자산: ${end_val:,.2f} (순투입 ${total_dep - total_wd:,.2f}) | 총 체결 건수: {len(broker.fills)}건")
    return 0


def _print_run_summary(rep: RunReport, public_ip: str = "", exec_ticker: str = "TQQQ", cash_ticker: str = "SGOV") -> None:
    print("=" * 68)
    if public_ip:
        print(f"현재 PC 공인 IP: {public_ip}")
    print(f"[{rep.status}] {rep.date}: {rep.message}")

    if rep.state:
        st = rep.state
        re_tag = " [30주 돌파!]" if st.is_reentry_today else ""
        print(
            f"  ^NDX 종가 {st.latest_price:,.2f} ({st.daily_return * 100:+.2f}%) | "
            f"기준 고점 {st.peak_price:,.2f} ({st.peak_date}) | "
            f"낙폭 -{st.dd * 100:.2f}%"
        )
        print(
            f"  라쳇 상한 {st.allowed_weight * 100:.1f}% (곡선값 {st.curve_weight * 100:.1f}%) | "
            f"30주 신고가 {st.breakout_high:,.2f}{re_tag}"
        )

    if rep.account_after:
        acct = rep.account_after
        exec_sh = acct.positions[exec_ticker].shares if exec_ticker in acct.positions else 0.0
        cash_sh = acct.positions[cash_ticker].shares if cash_ticker in acct.positions else 0.0
        other_cnt = sum(1 for k in acct.positions if k not in (exec_ticker, cash_ticker))
        print(
            f"  계좌 잔고: USD ${acct.usd_cash:,.2f} | "
            f"{exec_ticker} {exec_sh:g}주 | {cash_ticker} {cash_sh:g}주 | "
            f"미체결 {len(acct.open_orders)}건"
            + (f" (전략 외 보유 {other_cnt}종목 무시)" if other_cnt else "")
        )

    if rep.plan:
        pl = rep.plan
        print(
            f"  전략 자산 ${pl.strategy_equity_usd:,.2f} | "
            f"{exec_ticker} 비중 {pl.current_exec_weight_pct:.1f}% / 상한 {pl.allowed_weight_pct:.1f}% "
            f"(괴리 {pl.trim_gap_pct:+.1f}%p) | 액션: {pl.action_code}"
        )
        if pl.sell_order or pl.buy_order:
            print("  --- 예정 주문 ---")
            if pl.sell_order:
                o = pl.sell_order
                print(f"    1단계 매도: {o.ticker} {o.qty}주 @ 지정가 ${o.limit_price:.2f} (약 ${o.qty * o.limit_price:,.2f})")
            if pl.buy_order:
                o = pl.buy_order
                print(f"    2단계 매수: {o.ticker} {o.qty}주 @ 지정가 ${o.limit_price:.2f} (약 ${o.qty * o.limit_price:,.2f})")
        else:
            print("  --- 예정 주문 없음 (관망) ---")

    if rep.executed_orders:
        print("  --- 체결 결과 ---")
        for o in rep.executed_orders:
            print(f"    {o.side} {o.filled_qty}/{o.qty} {o.ticker} @ ${o.avg_fill_price:.2f} (수수료 ${o.fee_usd:.2f}, 상태={o.status})")

    for w in rep.warnings:
        print(f"  [경고] {w}")
    for e in rep.errors:
        print(f"  [오류] {e}")

    if rep.status == "ABORTED_IP_BLOCKED" and public_ip:
        print(
            f"  [안내] 토스증권 WTS '설정 > Open API > 허용 IP 관리'에 현재 IP({public_ip})를 등록한 뒤 다시 실행하세요."
        )
    print("=" * 68)


def run_interactive_session(
    broker: BrokerClient,
    provider: MarketDataProvider,
    cfg_base: BotConfig,
    state_dir: Path | None,
    as_of: dt.date,
    input_fn: Callable[[str], str] = input,
) -> int:
    """Two-step local interactive execution: DRY_RUN preview -> typed EXECUTE confirm -> live run."""
    public_ip = ""
    try:
        public_ip = broker.get_public_ip()
    except Exception:  # noqa: BLE001
        pass

    preview_cfg = dataclasses.replace(cfg_base, dry_run=True)
    preview_engine = RatchetBotEngine(broker, provider, preview_cfg, state_dir=state_dir)
    preview = preview_engine.run_once(as_of)
    _print_run_summary(preview, public_ip=public_ip, exec_ticker=cfg_base.exec_ticker, cash_ticker=cfg_base.cash_ticker)

    if preview.status != "DRY_RUN":
        return 1 if preview.status.startswith("ABORTED") else 0

    if preview.plan is None or (preview.plan.sell_order is None and preview.plan.buy_order is None):
        print("실행할 주문이 없어 종료합니다.")
        return 0

    try:
        answer = input_fn("실주문을 실행하려면 정확히 EXECUTE 를 입력하세요 (취소: Enter): ")
    except (EOFError, KeyboardInterrupt):
        print("\n사용자 취소 — 주문을 전송하지 않았습니다.")
        return 0

    if answer.strip() != "EXECUTE":
        print("사용자 취소 — 주문을 전송하지 않았습니다.")
        return 0

    live_cfg = dataclasses.replace(cfg_base, dry_run=False)
    live_engine = RatchetBotEngine(broker, provider, live_cfg, state_dir=state_dir)
    live_rep = live_engine.run_once(as_of)
    _print_run_summary(live_rep, public_ip=public_ip, exec_ticker=cfg_base.exec_ticker, cash_ticker=cfg_base.cash_ticker)
    return 0 if live_rep.status in ("EXECUTED", "EXECUTED_PARTIAL", "NO_ACTION") else 1


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local trading bot CLI for Ratchet 15-30/30 (^NDX).")
    p.add_argument("--replay-demo", action="store_true", help="Run 2022-2026 historical offline paper replay.")
    p.add_argument("--broker", choices=("paper", "toss"), default="paper", help="Broker backend (default: paper).")
    p.add_argument("--offline-ndx", action="store_true", help="Use local data/stress/NDX.csv even with --broker toss.")
    p.add_argument("--state-dir", type=Path, default=ROOT / "output" / "paper_bot", help="Bot state/audit directory.")
    p.add_argument("--init-cash", type=float, default=None, help="Set initial USD cash in local paper broker.")
    p.add_argument("--deposit", type=float, default=0.0, help="Simulate user USD deposit before run.")
    p.add_argument("--withdraw", type=float, default=0.0, help="Simulate user USD withdrawal before run.")
    p.add_argument("--as-of", type=str, default=None, help="Evaluation date YYYY-MM-DD (default: latest NDX date).")
    p.add_argument("--execute", action="store_true", help="Execute orders (default is dry-run).")
    p.add_argument("--interactive", action="store_true", help="Show DRY_RUN preview and require typing EXECUTE to place orders.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.replay_demo:
        return run_replay_demo()

    ndx_path = ROOT / "data" / "stress" / "NDX.csv"
    cfg = BotConfig(dry_run=not args.execute)

    if args.broker == "toss":
        broker: BrokerClient = TossOpenApiBroker()
        provider: MarketDataProvider = CsvStressDataProvider(ndx_path) if args.offline_ndx else LiveYahooStooqProvider()
        as_of = dt.date.fromisoformat(args.as_of) if args.as_of else dt.date.today()
        if args.interactive:
            return run_interactive_session(broker, provider, cfg, args.state_dir, as_of)
        engine = RatchetBotEngine(broker, provider, cfg, state_dir=args.state_dir)
        rep = engine.run_once(as_of)
    else:
        qqq_path = ROOT / "data" / "stress" / "QQQ.csv"
        tqqq_path = ROOT / "data" / "TQQQ.csv"
        sgov_path = ROOT / "data" / "BIL.csv"

        broker_state = args.state_dir / "paper_broker.json"
        paper_broker = PaperBroker(initial_cash_usd=args.init_cash or 0.0, fee_rate=0.001, state_file=broker_state)
        if args.init_cash is None:
            paper_broker.load_state()
        if args.deposit > 0:
            paper_broker.user_deposit_usd(args.deposit)
        if args.withdraw > 0:
            paper_broker.user_withdraw_usd(args.withdraw)

        ndx_bars = ds.load_bars_csv(ndx_path)
        as_of = dt.date.fromisoformat(args.as_of) if args.as_of else ndx_bars[-1].date
        qqq_bars = [b for b in ds.load_bars_csv(qqq_path) if b.date <= as_of]
        tqqq_bars = [b for b in ds.load_bars_csv(tqqq_path) if b.date <= as_of]
        sgov_bars = [b for b in ds.load_bars_csv(sgov_path) if b.date <= as_of]

        paper_broker.set_quote("QQQ", qqq_bars[-1].close, qqq_bars[-2].close, qqq_bars[-1].date.isoformat())
        paper_broker.set_quote("TQQQ", tqqq_bars[-1].close, tqqq_bars[-2].close, tqqq_bars[-1].date.isoformat())
        paper_broker.set_quote("SGOV", sgov_bars[-1].close, sgov_bars[-2].close, sgov_bars[-1].date.isoformat())

        provider = CsvStressDataProvider(ndx_path)
        if args.interactive:
            rc = run_interactive_session(paper_broker, provider, cfg, args.state_dir, as_of)
            paper_broker.save_state()
            return rc
        engine = RatchetBotEngine(paper_broker, provider, cfg, state_dir=args.state_dir)
        rep = engine.run_once(as_of)
        if args.execute:
            paper_broker.save_state()
    _print_run_summary(rep, exec_ticker=cfg.exec_ticker, cash_ticker=cfg.cash_ticker)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
