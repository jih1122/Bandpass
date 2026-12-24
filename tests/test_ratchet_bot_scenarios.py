"""Comprehensive 24-scenario verification suite for ratchet_bot (normal + adversarial)."""

from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

import disparity_softmax as ds
from ratchet_bot import (
    BotConfig,
    CsvStressDataProvider,
    DualSourceMarketDataProvider,
    FunctionMarketDataProvider,
    PaperBroker,
    Quote,
    RatchetBotEngine,
    compute_concave_weight,
)

ROOT = Path(__file__).resolve().parent.parent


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


def _std_quotes(qqq_ret: float = 0.0, tqqq_px: float = 50.0, sgov_px: float = 100.0) -> dict[str, Quote]:
    return {
        "QQQ": Quote("QQQ", last_price=500.0 * (1.0 + qqq_ret), prev_close=500.0),
        "TQQQ": Quote("TQQQ", last_price=tqqq_px, prev_close=tqqq_px),
        "SGOV": Quote("SGOV", last_price=sgov_px, prev_close=sgov_px),
    }


def _make_env(
    prices: list[float],
    cash: float = 10_000.0,
    qqq_ret: float | None = None,
    tqqq_px: float = 50.0,
    sgov_px: float = 100.0,
    dry_run: bool = False,
    **cfg_kwargs: object,
) -> tuple[PaperBroker, FunctionMarketDataProvider, BotConfig, list[ds.PriceBar]]:
    bars = _bars(prices)
    r_last = (bars[-1].close / bars[-2].close - 1.0) if len(bars) >= 2 else 0.0
    broker = PaperBroker(
        initial_cash_usd=cash,
        fee_rate=0.001,
        quotes=_std_quotes(qqq_ret=r_last if qqq_ret is None else qqq_ret, tqqq_px=tqqq_px, sgov_px=sgov_px),
    )
    provider = FunctionMarketDataProvider(lambda as_of: [b for b in bars if as_of is None or b.date <= as_of])
    cfg = BotConfig(dry_run=dry_run, **cfg_kwargs)  # type: ignore[arg-type]
    return broker, provider, cfg, bars


class TestRatchetBotNormalScenarios(unittest.TestCase):
    def test_01_bull_deposit_sweeps_to_tqqq(self) -> None:
        prices = [100.0] * 160 + [101.0, 102.0]
        broker, provider, cfg, bars = _make_env(prices, cash=5_000.0)
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "EXECUTED")
            self.assertEqual(rep.plan.action_code, "BUY_SWEEP")
            self.assertIn("TQQQ", broker.positions)
            self.assertNotIn("SGOV", broker.positions)
            self.assertGreaterEqual(broker.usd_cash, 0.0)

    def test_02_drawdown_deposit_sweeps_only_to_sgov_no_tqqq_buy(self) -> None:
        # -22.5% drawdown -> allowed_w = 75%; even with huge fresh USD, NEVER buy TQQQ!
        prices = [100.0] * 160 + [90.0, 82.0, 77.5]
        broker, provider, cfg, bars = _make_env(prices, cash=10_000.0)
        broker.user_manual_buy("TQQQ", 100, 50.0)  # $5,000 TQQQ
        broker.user_deposit_usd(5_000.0)  # ~$10,000 USD cash -> TQQQ ~33% < 75% allowed
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "EXECUTED")
            self.assertEqual(rep.plan.action_code, "BUY_SWEEP")
            self.assertEqual(rep.plan.buy_ticker, "SGOV")
            self.assertEqual(broker.positions["TQQQ"].shares, 100.0)  # untouched!
            self.assertIn("SGOV", broker.positions)
            self.assertGreaterEqual(broker.usd_cash, 0.0)

    def test_03_user_manual_sell_and_withdrawal_syncs_cleanly(self) -> None:
        prices = [100.0] * 160 + [90.0, 82.0, 77.5]  # allowed 75%
        broker, provider, cfg, bars = _make_env(prices, cash=10_000.0)
        broker.user_manual_buy("TQQQ", 150, 50.0)
        broker.user_manual_sell("TQQQ", 50, 50.0)   # user trims manually to 100 TQQQ ($5,000)
        broker.user_manual_buy("SGOV", 16, 100.0)   # $1,600 SGOV -> TQQQ ~75%
        broker.user_withdraw_usd(3_330.0)           # withdraw excess cash, leaves ~$58.40 dust (< $120 min)
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "NO_ACTION")
            self.assertEqual(broker.positions["TQQQ"].shares, 100.0)

    def test_04_sgov_dividend_sweeps_by_regime(self) -> None:
        # In drawdown -> SGOV dividend ($200) buys SGOV
        prices_dd = [100.0] * 160 + [90.0, 82.0, 77.5]
        broker, provider, cfg, bars = _make_env(prices_dd, cash=0.0)
        broker.user_deposit_usd(5_000.0)
        broker.user_manual_buy("TQQQ", 60, 50.0)
        broker.user_manual_buy("SGOV", 19, 100.0)
        broker.pay_dividend_usd(200.0)
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "EXECUTED")
            self.assertEqual(rep.plan.buy_ticker, "SGOV")
            self.assertGreater(broker.positions["SGOV"].shares, 19.0)
            self.assertEqual(broker.positions["TQQQ"].shares, 60.0)

        # In bull -> dividend ($200) buys TQQQ
        prices_bull = [100.0] * 165
        broker2, provider2, cfg2, bars2 = _make_env(prices_bull, cash=0.0)
        broker2.user_deposit_usd(5_000.0)
        broker2.user_manual_buy("TQQQ", 99, 50.0)
        broker2.pay_dividend_usd(200.0)
        with tempfile.TemporaryDirectory() as tmp:
            eng2 = RatchetBotEngine(broker2, provider2, cfg2, Path(tmp))
            rep2 = eng2.run_once(bars2[-1].date)
            self.assertEqual(rep2.status, "EXECUTED")
            self.assertEqual(rep2.plan.buy_ticker, "TQQQ")
            self.assertGreater(broker2.positions["TQQQ"].shares, 99.0)

    def test_05_full_lifecycle_trim_exit_bounce_nobuy_reentry(self) -> None:
        # 160 flat 100 -> -22.5% (75%, trim) -> -30% (0%, full exit) -> rebound 95 (NO buy!) -> breakout 101 (100% re-entry!)
        seq = [100.0] * 160 + [90.0, 82.0, 77.5, 73.0, 69.5, 80.0, 90.0, 95.0, 101.0]
        bars = _bars(seq)
        broker = PaperBroker(initial_cash_usd=10_000.0, fee_rate=0.001)
        provider = FunctionMarketDataProvider(lambda as_of: [b for b in bars if as_of is None or b.date <= as_of])
        cfg = BotConfig(dry_run=False)
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            # Day 159: bull buy
            d0 = bars[159].date
            broker.set_quote("QQQ", 100.0, 100.0)
            broker.set_quote("TQQQ", 50.0, 50.0)
            broker.set_quote("SGOV", 100.0, 100.0)
            r0 = eng.run_once(d0)
            self.assertEqual(r0.status, "EXECUTED")
            self.assertIn("TQQQ", broker.positions)
            init_tqqq = broker.positions["TQQQ"].shares

            # Day 162: 77.5 (-22.5%, W=75%, gap 25%p >= 10%p -> TRIM_SELL!)
            d1 = bars[162].date
            broker.set_quote("QQQ", 77.5, 82.0)
            r1 = eng.run_once(d1)
            self.assertEqual(r1.status, "EXECUTED")
            self.assertEqual(r1.plan.action_code, "TRIM_SELL")
            self.assertLess(broker.positions["TQQQ"].shares, init_tqqq)
            self.assertIn("SGOV", broker.positions)

            # Day 164: 69.5 (-30.5%, W=0% -> FULL_EXIT!)
            d2 = bars[164].date
            broker.set_quote("QQQ", 69.5, 73.0)
            r2 = eng.run_once(d2)
            self.assertEqual(r2.status, "EXECUTED")
            self.assertEqual(r2.plan.action_code, "FULL_EXIT")
            self.assertNotIn("TQQQ", broker.positions)
            self.assertIn("SGOV", broker.positions)

            # Day 167: 95.0 (bounce, still < 100 -> NO TQQQ BUY! Any leftover cash sweep may only buy SGOV)
            d3 = bars[167].date
            broker.set_quote("QQQ", 95.0, 90.0)
            r3 = eng.run_once(d3)
            self.assertIn(r3.status, ("NO_ACTION", "EXECUTED"))
            self.assertEqual(r3.state.allowed_weight, 0.0)
            self.assertNotIn("TQQQ", broker.positions)
            self.assertTrue(all(o.ticker != "TQQQ" for o in r3.executed_orders))

            # Day 168: 101.0 (30W breakout! -> REENTRY_BUY!)
            d4 = bars[168].date
            broker.set_quote("QQQ", 101.0, 95.0)
            r4 = eng.run_once(d4)
            self.assertEqual(r4.status, "EXECUTED")
            self.assertEqual(r4.plan.action_code, "REENTRY_BUY")
            self.assertIn("TQQQ", broker.positions)
            self.assertNotIn("SGOV", broker.positions)
            self.assertGreaterEqual(broker.usd_cash, 0.0)

    def test_06_dust_cash_holds_without_churn(self) -> None:
        prices = [100.0] * 165
        broker, provider, cfg, bars = _make_env(prices, cash=85.0)
        broker.set_quote("TQQQ", 50.0, 50.0)
        broker.positions["TQQQ"] = __import__("ratchet_bot").Position("TQQQ", 100.0, 50.0)
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "NO_ACTION")
            self.assertEqual(len(broker.fills), 0)

    def test_07_dry_run_makes_zero_trades_and_no_lock(self) -> None:
        prices = [100.0] * 165
        broker, provider, cfg, bars = _make_env(prices, cash=10_000.0, dry_run=True)
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "DRY_RUN")
            self.assertEqual(rep.plan.action_code, "BUY_SWEEP")
            self.assertEqual(len(broker.fills), 0)
            self.assertEqual(broker.usd_cash, 10_000.0)
            self.assertFalse((Path(tmp) / "state.json").exists())


class TestRatchetBotAbnormalScenarios(unittest.TestCase):
    def test_08_qqq_stock_split_triggers_circuit_breaker(self) -> None:
        # ^NDX +0.3%, broker QQQ overnight -50% (2-for-1 split!) -> ABORTED_CIRCUIT_BREAKER
        prices = [100.0] * 160 + [100.3]
        broker, provider, cfg, bars = _make_env(prices, cash=0.0, qqq_ret=-0.50)
        broker.user_deposit_usd(10_000.0)
        broker.user_manual_buy("TQQQ", 100, 50.0)
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "ABORTED_CIRCUIT_BREAKER")
            self.assertEqual(len(broker.submitted_orders), 0)
            self.assertEqual(broker.positions["TQQQ"].shares, 100.0)

    def test_09_corrupt_ndx_25pct_spike_triggers_circuit_breaker(self) -> None:
        prices = [100.0] * 160 + [75.0]  # -25% single-day glitch
        broker, provider, cfg, bars = _make_env(prices, cash=10_000.0, qqq_ret=-0.25)
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "ABORTED_CIRCUIT_BREAKER")
            self.assertEqual(len(broker.submitted_orders), 0)

    def test_10_stale_ndx_data_aborts(self) -> None:
        prices = [100.0] * 165
        broker, provider, cfg, bars = _make_env(prices, cash=10_000.0)
        stale_today = bars[-1].date + dt.timedelta(days=10)
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(stale_today)
            self.assertEqual(rep.status, "ABORTED_DATA_ERROR")
            self.assertEqual(len(broker.submitted_orders), 0)

    def test_11_primary_data_fails_fallback_succeeds(self) -> None:
        prices = [100.0] * 165
        broker, good_prov, cfg, bars = _make_env(prices, cash=5_000.0)

        def boom(_as_of: dt.date | None) -> list[ds.PriceBar]:
            raise ConnectionError("Yahoo timeout")

        dual = DualSourceMarketDataProvider(FunctionMarketDataProvider(boom), good_prov)
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, dual, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "EXECUTED")
            self.assertEqual(dual.last_source, "fallback")

    def test_12_both_data_sources_fail_aborts(self) -> None:
        prices = [100.0] * 165
        broker, _, cfg, bars = _make_env(prices, cash=5_000.0)
        fail = FunctionMarketDataProvider(lambda _: (_ for _ in ()).throw(RuntimeError("down")))
        dual = DualSourceMarketDataProvider(fail, fail)
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, dual, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "ABORTED_DATA_ERROR")
            self.assertEqual(len(broker.submitted_orders), 0)

    def test_13_market_closed_skips_safely(self) -> None:
        prices = [100.0] * 165
        broker, provider, cfg, bars = _make_env(prices, cash=5_000.0)
        broker.inject_market_closed = True
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "SKIPPED_MARKET_CLOSED")
            self.assertEqual(len(broker.submitted_orders), 0)

    def test_14_toss_403_ip_blocked_aborts(self) -> None:
        prices = [100.0] * 165
        broker, provider, cfg, bars = _make_env(prices, cash=5_000.0)
        broker.inject_ip_error = True
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "ABORTED_IP_BLOCKED")
            self.assertEqual(len(broker.submitted_orders), 0)

    def test_15_toss_401_auth_expired_refreshes_and_succeeds(self) -> None:
        prices = [100.0] * 165
        broker, provider, cfg, bars = _make_env(prices, cash=5_000.0)
        broker.inject_auth_expired_once = True
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "EXECUTED")
            self.assertEqual(broker.token_refresh_count, 1)

    def test_16_toss_503_transient_retries_and_succeeds(self) -> None:
        prices = [100.0] * 165
        broker, provider, cfg, bars = _make_env(prices, cash=5_000.0)
        broker.inject_transient_5xx_count = 2
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "EXECUTED")

    def test_17_order_timeout_never_resubmits_duplicate(self) -> None:
        prices = [100.0] * 165
        broker, provider, cfg, bars = _make_env(prices, cash=5_000.0)
        broker.inject_order_timeout = True
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "ABORTED_ORDER_TIMEOUT")
            self.assertEqual(len(broker.submitted_orders), 1)  # NO duplicate submit!

    def test_18_step1_sell_stuck_cancels_and_never_runs_step2_buy(self) -> None:
        prices = [100.0] * 160 + [90.0, 82.0, 75.0, 70.0]  # -30% full exit
        broker, provider, cfg, bars = _make_env(prices, cash=0.0)
        broker.user_deposit_usd(10_000.0)
        broker.user_manual_buy("TQQQ", 100, 50.0)
        broker.inject_sell_stuck = True
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "ABORTED_SELL_UNFILLED")
            self.assertEqual(len(broker.cancelled_order_ids), 1)
            self.assertEqual(len(broker.submitted_orders), 1)  # Step 2 BUY NEVER fired!
            self.assertNotIn("SGOV", broker.positions)

    def test_19_step1_sell_partial_fill_scales_step2_buy_safely(self) -> None:
        prices = [100.0] * 160 + [90.0, 82.0, 75.0, 70.0]  # -30% full exit
        broker, provider, cfg, bars = _make_env(prices, cash=0.0)
        broker.user_deposit_usd(6_000.0)
        broker.user_manual_buy("TQQQ", 100, 50.0)
        broker.inject_sell_partial_fill_ratio = 0.5  # fills 50/100 shares (~$2,500 proceeds)
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "EXECUTED_PARTIAL")
            self.assertTrue(rep.partial_fill)
            self.assertEqual(broker.positions["TQQQ"].shares, 50.0)
            # SGOV bought ONLY with actual cash (~$3,490), NOT $5,990!
            self.assertLessEqual(broker.positions["SGOV"].shares * 100.0, 3_600.0)
            self.assertGreaterEqual(broker.usd_cash, 0.0)

    def test_20_unrelated_holdings_and_cash_reserve_untouched(self) -> None:
        prices = [100.0] * 165
        broker, provider, cfg, bars = _make_env(prices, cash=0.0, keep_cash_reserve_usd=2_000.0)
        broker.user_deposit_usd(12_000.0)
        broker.user_manual_buy("VOO", 10, 500.0)    # $5,000 unrelated
        broker.user_manual_buy("BRK.B", 5, 400.0)   # $2,000 unrelated
        # Remaining cash ~$4,993; $2,000 reserved -> only ~$2,993 deployed to TQQQ
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "EXECUTED")
            self.assertEqual(broker.positions["VOO"].shares, 10.0)
            self.assertEqual(broker.positions["BRK.B"].shares, 5.0)
            self.assertGreaterEqual(broker.usd_cash, 2_000.0)

    def test_21_existing_manual_open_order_aborts(self) -> None:
        prices = [100.0] * 165
        broker, provider, cfg, bars = _make_env(prices, cash=5_000.0)
        broker.user_add_open_order("TQQQ", "BUY", 5, 45.0)
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "ABORTED_OPEN_ORDERS")
            self.assertEqual(len(broker.submitted_orders), 0)

    def test_22_duplicate_same_day_run_skipped(self) -> None:
        prices = [100.0] * 165
        broker, provider, cfg, bars = _make_env(prices, cash=5_000.0)
        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            r1 = eng.run_once(bars[-1].date)
            r2 = eng.run_once(bars[-1].date)
            self.assertEqual(r1.status, "EXECUTED")
            self.assertEqual(r2.status, "SKIPPED_ALREADY_RAN")

    def test_23_corrupt_state_json_fails_safe(self) -> None:
        prices = [100.0] * 165
        broker, provider, cfg, bars = _make_env(prices, cash=5_000.0)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "state.json").write_text("{not valid json", encoding="utf-8")
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            rep = eng.run_once(bars[-1].date)
            self.assertEqual(rep.status, "ABORTED_STATE_CORRUPT")
            self.assertEqual(len(broker.submitted_orders), 0)


class TestRatchetBotHistoricalReplay(unittest.TestCase):
    def test_24_real_2022_2026_ndx_replay(self) -> None:
        ndx_path = ROOT / "data" / "stress" / "NDX.csv"
        qqq_path = ROOT / "data" / "stress" / "QQQ.csv"
        bil_path = ROOT / "data" / "stress" / "BIL.csv"
        ndx_bars = ds.load_bars_csv(ndx_path)
        qqq_map = {b.date: b for b in ds.load_bars_csv(qqq_path)}
        bil_map = {b.date: b for b in ds.load_bars_csv(bil_path)}

        dates = [b.date for b in ndx_bars if b.date in qqq_map and b.date in bil_map and b.date >= dt.date(2021, 1, 4)]
        tqqq_px = {dates[0]: 45.0}
        sgov_px = {dates[0]: 100.0}
        for i in range(1, len(dates)):
            d0, d1 = dates[i - 1], dates[i]
            rq = qqq_map[d1].adj_close / qqq_map[d0].adj_close - 1.0 + 0.0020 / 252.0
            rf = max(0.0, bil_map[d1].adj_close / bil_map[d0].adj_close - 1.0)
            tqqq_px[d1] = max(0.5, tqqq_px[d0] * (1.0 + 3.0 * rq - 0.0088 / 252.0 - 2.0 * (rf + 0.0040 / 252.0)))
            sgov_px[d1] = sgov_px[d0] * (1.0 + rf)

        broker = PaperBroker(initial_cash_usd=10_000.0, fee_rate=0.001)
        provider = CsvStressDataProvider(ndx_path)
        cfg = BotConfig(dry_run=False)
        saw_full_exit = False
        saw_reentry = False
        saw_dd_tqqq_buy = False

        with tempfile.TemporaryDirectory() as tmp:
            eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
            for idx, d in enumerate(dates):
                if d < dt.date(2022, 1, 3):
                    continue
                prev_d = dates[idx - 1]
                broker.set_quote("QQQ", qqq_map[d].close, qqq_map[prev_d].close, d.isoformat())
                broker.set_quote("TQQQ", tqqq_px[d], tqqq_px[prev_d], d.isoformat())
                broker.set_quote("SGOV", sgov_px[d], sgov_px[prev_d], d.isoformat())
                if d == dt.date(2022, 6, 15):
                    broker.user_deposit_usd(2_000.0)
                if d == dt.date(2024, 3, 15):
                    broker.user_deposit_usd(3_000.0)
                rep = eng.run_once(d)
                self.assertGreaterEqual(broker.usd_cash, 0.0)
                if rep.status == "EXECUTED" and rep.plan and rep.state:
                    if rep.plan.action_code == "FULL_EXIT":
                        saw_full_exit = True
                    if rep.plan.action_code == "REENTRY_BUY":
                        saw_reentry = True
                    if 0.0 < rep.state.allowed_weight < 1.0:
                        for o in rep.executed_orders:
                            if o.ticker == "TQQQ" and o.side == "BUY":
                                saw_dd_tqqq_buy = True

        self.assertTrue(saw_full_exit, "Should fully exit TQQQ during 2022 bear market")
        self.assertTrue(saw_reentry, "Should re-enter TQQQ on 2023 breakout")
        self.assertFalse(saw_dd_tqqq_buy, "Must NEVER buy TQQQ during drawdown episodes")

    def test_25_option_a_zero_day_plus_one_dust_sweeps(self) -> None:
        cfg = BotConfig(dry_run=False)
        self.assertAlmostEqual(cfg.buy_cash_buffer_pct, 0.0025)
        self.assertAlmostEqual(cfg.min_trade_usd, 120.0)
        self.assertAlmostEqual(cfg.min_trade_pct, 0.01)
        self.assertAlmostEqual(cfg.limit_slippage_pct, 0.004)
        self.assertAlmostEqual(cfg.effective_min_trade_usd(10_000.0), 120.0)
        self.assertAlmostEqual(cfg.effective_min_trade_usd(100_000.0), 1_000.0)

        ndx_path = ROOT / "data" / "stress" / "NDX.csv"
        qqq_path = ROOT / "data" / "stress" / "QQQ.csv"
        bil_path = ROOT / "data" / "stress" / "BIL.csv"
        ndx_bars = ds.load_bars_csv(ndx_path)
        qqq_map = {b.date: b for b in ds.load_bars_csv(qqq_path)}
        bil_map = {b.date: b for b in ds.load_bars_csv(bil_path)}

        dates = [b.date for b in ndx_bars if b.date in qqq_map and b.date in bil_map and b.date >= dt.date(2021, 1, 4)]
        tqqq_px = {dates[0]: 45.0}
        sgov_px = {dates[0]: 100.0}
        for i in range(1, len(dates)):
            d0, d1 = dates[i - 1], dates[i]
            rq = qqq_map[d1].adj_close / qqq_map[d0].adj_close - 1.0 + 0.0020 / 252.0
            rf = max(0.0, bil_map[d1].adj_close / bil_map[d0].adj_close - 1.0)
            tqqq_px[d1] = max(0.5, tqqq_px[d0] * (1.0 + 3.0 * rq - 0.0088 / 252.0 - 2.0 * (rf + 0.0040 / 252.0)))
            sgov_px[d1] = sgov_px[d0] * (1.0 + rf)

        provider = CsvStressDataProvider(ndx_path)
        deposits = {
            dt.date(2022, 6, 15): 2_000.0,
            dt.date(2024, 3, 15): 3_000.0,
            dt.date(2025, 4, 10): 2_000.0,
        }
        for init_cash in (10_000.0, 100_000.0):
            broker = PaperBroker(initial_cash_usd=init_cash, fee_rate=0.001)
            d1_dust_sweeps = 0
            prev_was_trade = False
            with tempfile.TemporaryDirectory() as tmp:
                eng = RatchetBotEngine(broker, provider, cfg, Path(tmp))
                for idx, d in enumerate(dates):
                    if d < dt.date(2022, 1, 3):
                        continue
                    prev_d = dates[idx - 1]
                    broker.set_quote("QQQ", qqq_map[d].close, qqq_map[prev_d].close, d.isoformat())
                    broker.set_quote("TQQQ", tqqq_px[d], tqqq_px[prev_d], d.isoformat())
                    broker.set_quote("SGOV", sgov_px[d], sgov_px[prev_d], d.isoformat())
                    if d in deposits:
                        broker.user_deposit_usd(deposits[d])
                    rep = eng.run_once(d)
                    self.assertGreaterEqual(broker.usd_cash, 0.0)
                    if rep.status == "EXECUTED" and rep.plan:
                        if rep.plan.action_code == "BUY_SWEEP" and prev_was_trade and d not in deposits:
                            d1_dust_sweeps += 1
                        prev_was_trade = True
                    else:
                        prev_was_trade = False
            self.assertEqual(d1_dust_sweeps, 0, f"Expected 0 D+1 dust sweeps for initial ${init_cash:,.0f}")


if __name__ == "__main__":
    unittest.main()
