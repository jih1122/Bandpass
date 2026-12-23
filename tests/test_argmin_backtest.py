from __future__ import annotations

import datetime as dt
import math
import tempfile
import unittest
from pathlib import Path

import argmin_backtest as ab
import disparity_softmax as ds


def make_bars(start: dt.date, count: int, drift: float, phase: float) -> list[ds.PriceBar]:
    cur = start
    price = 100.0
    out: list[ds.PriceBar] = []
    for i in range(count):
        while cur.weekday() >= 5:
            cur += dt.timedelta(days=1)
        price *= 1.0 + drift + 0.004 * math.sin(i / 40.0 + phase)
        out.append(
            ds.PriceBar(
                date=cur, open=price, high=price * 1.01, low=price * 0.99,
                close=price, adj_close=price, volume=1000,
            )
        )
        cur += dt.timedelta(days=1)
    return out


class TestArgminBacktest(unittest.TestCase):
    def test_choose_target_asset_threshold_direction_and_hysteresis(self) -> None:
        z = {"QQQ": 1.2, "SCHD": 0.8}
        # threshold = +inf => never escapes to BIL
        self.assertEqual(ab.choose_target_asset(z, "BIL", math.inf, None), "SCHD")
        # threshold = -inf => always escapes to BIL
        self.assertEqual(ab.choose_target_asset(z, "BIL", -math.inf, None), "BIL")
        # min(z) = 0.8 > 0.5 => escape to BIL
        self.assertEqual(ab.choose_target_asset(z, "BIL", 0.5, "QQQ"), "BIL")
        # min(z) = 0.8 <= 1.0 => stay invested, switch if no hysteresis
        self.assertEqual(ab.choose_target_asset(z, "BIL", 1.0, "QQQ", hysteresis=0.0), "SCHD")
        # hysteresis 0.5: 0.8 >= 1.2 - 0.5 (0.7) => keep QQQ
        self.assertEqual(ab.choose_target_asset(z, "BIL", 1.0, "QQQ", hysteresis=0.5), "QQQ")
        # hysteresis 0.3: 0.8 < 1.2 - 0.3 (0.9) => switch to SCHD
        self.assertEqual(ab.choose_target_asset(z, "BIL", 1.0, "QQQ", hysteresis=0.3), "SCHD")

    def test_bil_only_simulation_zero_excess_sharpe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for idx, t in enumerate(("QQQ", "SCHD", "BRK.B")):
                ds.save_bars_csv(d / f"{t}.csv", make_bars(dt.date(2015, 1, 2), 1600, 0.0004, idx))
            ds.save_bars_csv(d / "BIL.csv", make_bars(dt.date(2015, 1, 2), 1600, 0.00015, 0.0))
            md = ab.load_argmin_market_data(data_dir=d, offline=True)
            res = ab.simulate_argmin(
                md, "2A", ("QQQ", "SCHD"), threshold=-math.inf,
                common_eval_start=dt.date(2019, 1, 2), split_date=dt.date(2020, 1, 2),
            )
            self.assertAlmostEqual(res.time_in_asset_pct["BIL"], 1.0, places=6)
            self.assertAlmostEqual(res.metrics.sharpe_vs_bil, 0.0, places=6)

    def test_no_look_ahead_on_monthly_signals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for idx, t in enumerate(("QQQ", "SCHD", "BRK.B")):
                ds.save_bars_csv(d / f"{t}.csv", make_bars(dt.date(2015, 1, 2), 1600, 0.0004, idx))
            ds.save_bars_csv(d / "BIL.csv", make_bars(dt.date(2015, 1, 2), 1600, 0.00015, 0.0))
            md1 = ab.load_argmin_market_data(data_dir=d, offline=True)
            rebal, sdates, sz1 = ab.compute_monthly_signals(md1, ("QQQ", "SCHD"), rebalance_day=5)
            probe_idx = rebal[2]
            probe_date = md1.dates[probe_idx]
            self.assertEqual(sdates[probe_idx], md1.dates[probe_idx - 1])

            for t in ("QQQ", "SCHD", "BRK.B"):
                bars = ds.load_bars_csv(d / f"{t}.csv")
                mutated = [
                    ds.PriceBar(
                        date=b.date, open=b.open * (5.0 if t == "QQQ" else 0.2),
                        high=b.high * (5.0 if t == "QQQ" else 0.2),
                        low=b.low * (5.0 if t == "QQQ" else 0.2),
                        close=b.close * (5.0 if t == "QQQ" else 0.2),
                        adj_close=b.adj_close * (5.0 if t == "QQQ" else 0.2),
                        volume=b.volume,
                    ) if b.date >= probe_date else b
                    for b in bars
                ]
                ds.save_bars_csv(d / f"{t}.csv", mutated)

            md2 = ab.load_argmin_market_data(data_dir=d, offline=True)
            _, _, sz2 = ab.compute_monthly_signals(md2, ("QQQ", "SCHD"), rebalance_day=5)
            for t in ("QQQ", "SCHD"):
                self.assertAlmostEqual(sz1[probe_idx][t], sz2[probe_idx][t], places=12)


if __name__ == "__main__":
    unittest.main()
