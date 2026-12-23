from __future__ import annotations

import datetime as dt
import math
import tempfile
import unittest
from pathlib import Path

import backtest as bt
import disparity_softmax as ds


def make_synthetic_bars(
    start: dt.date,
    num_days: int,
    seed_offset: float,
) -> list[ds.PriceBar]:
    bars: list[ds.PriceBar] = []
    cur = start
    price = 100.0
    for i in range(num_days):
        while cur.weekday() >= 5:
            cur += dt.timedelta(days=1)
        # Smooth trending + cyclical wave so MA60/MA200 disparities vary nicely
        daily_ret = 0.0004 + 0.004 * math.sin(i / 45.0 + seed_offset)
        price *= 1.0 + daily_ret
        bars.append(
            ds.PriceBar(
                date=cur,
                open=price,
                high=price * 1.01,
                low=price * 0.99,
                close=price,
                adj_close=price,
                volume=10000,
            )
        )
        cur += dt.timedelta(days=1)
    return bars


class TestBacktest(unittest.TestCase):
    def _build_temp_data(self, tmp: str) -> Path:
        data_dir = Path(tmp)
        for idx, ticker in enumerate(ds.DEFAULT_TICKERS):
            bars = make_synthetic_bars(dt.date(2015, 1, 2), num_days=1600, seed_offset=idx * 1.3)
            ds.save_bars_csv(data_dir / f"{ticker}.csv", bars)
        return data_dir

    def test_solve_rebalance_value_exact_conservation(self) -> None:
        holdings = [50_000.0, 20_000.0, 20_000.0, 10_000.0]
        target = [0.25, 0.25, 0.25, 0.25]
        buy_fee = 0.0007
        sell_fee = 0.0007
        v_post, fee, turnover = bt.solve_rebalance_value(holdings, target, buy_fee, sell_fee)

        buys = sum(max(tw * v_post - h, 0.0) for tw, h in zip(target, holdings))
        sells = sum(max(h - tw * v_post, 0.0) for tw, h in zip(target, holdings))
        expected_fee = buy_fee * buys + sell_fee * sells

        self.assertAlmostEqual(fee, expected_fee, places=9)
        self.assertAlmostEqual(v_post + fee, sum(holdings), places=9)
        self.assertAlmostEqual(turnover, 0.25, places=12)

    def test_quarterly_10th_trading_day_schedule(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = self._build_temp_data(tmp)
            data = bt.load_aligned_market_data(data_dir=data_dir, offline=True)
            self.assertGreater(len(data.rebalance_indices), 4)

            for r_idx in data.rebalance_indices:
                r_date = data.dates[r_idx]
                q = (r_date.month - 1) // 3 + 1
                same_q = [d for d in data.dates if d.year == r_date.year and (d.month - 1) // 3 + 1 == q]
                # Must be the exact 10th trading day (index 9)
                self.assertEqual(r_date, same_q[9])
                # Signal date must be strictly the immediately preceding trading day
                self.assertEqual(data.signal_dates[r_idx], data.dates[r_idx - 1])

    def test_no_look_ahead_bias(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = self._build_temp_data(tmp)
            base_data = bt.load_aligned_market_data(data_dir=data_dir, offline=True)
            probe_idx = base_data.rebalance_indices[2]
            probe_date = base_data.dates[probe_idx]

            # Corrupt ALL prices strictly on or after probe_date
            for ticker in ds.DEFAULT_TICKERS:
                bars = ds.load_bars_csv(data_dir / f"{ticker}.csv")
                mutated = []
                for b in bars:
                    if b.date >= probe_date:
                        factor = 10.0 if ticker == "VOO" else 0.1
                        mutated.append(
                            ds.PriceBar(
                                date=b.date,
                                open=b.open * factor,
                                high=b.high * factor,
                                low=b.low * factor,
                                close=b.close * factor,
                                adj_close=b.adj_close * factor,
                                volume=b.volume,
                            )
                        )
                    else:
                        mutated.append(b)
                ds.save_bars_csv(data_dir / f"{ticker}.csv", mutated)

            mutated_data = bt.load_aligned_market_data(data_dir=data_dir, offline=True)
            # Signal Z-scores and disparities for probe_date must be identical
            for a, b in zip(base_data.signal_robust_z[probe_idx], mutated_data.signal_robust_z[probe_idx]):
                self.assertAlmostEqual(a, b, places=12)

    def test_large_temperature_converges_to_equal_weight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = self._build_temp_data(tmp)
            data = bt.load_aligned_market_data(data_dir=data_dir, offline=True)
            eq_res = bt.simulate_strategy(
                data,
                "EQ-25%",
                bt.weights_for_temperature(data, math.inf),
                temperature=math.inf,
            )
            huge_t = bt.simulate_strategy(
                data,
                "tau=1e9",
                bt.weights_for_temperature(data, 1e9),
                temperature=1e9,
            )
            self.assertAlmostEqual(eq_res.equities[-1], huge_t.equities[-1], places=2)
            self.assertAlmostEqual(eq_res.metrics.sharpe, huge_t.metrics.sharpe, places=5)

    def test_zero_fee_beats_positive_fee(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = self._build_temp_data(tmp)
            data = bt.load_aligned_market_data(data_dir=data_dir, offline=True)
            w = bt.weights_for_temperature(data, 1.0)
            free = bt.simulate_strategy(data, "free", w, buy_fee=0.0, sell_fee=0.0)
            paid = bt.simulate_strategy(data, "paid", w, buy_fee=0.0007, sell_fee=0.0007)
            self.assertGreater(free.equities[-1], paid.equities[-1])
            self.assertGreater(paid.total_fee_paid, 0.0)


if __name__ == "__main__":
    unittest.main()
