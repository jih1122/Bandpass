from __future__ import annotations

import datetime as dt
import math
import tempfile
import unittest
from pathlib import Path

import disparity_softmax as ds


def make_bars(prices: list[float], start: dt.date = dt.date(2020, 1, 1)) -> list[ds.PriceBar]:
    bars: list[ds.PriceBar] = []
    current = start
    for p in prices:
        while current.weekday() >= 5:
            current += dt.timedelta(days=1)
        bars.append(
            ds.PriceBar(
                date=current,
                open=p,
                high=p * 1.01,
                low=p * 0.99,
                close=p,
                adj_close=p,
                volume=1000,
            )
        )
        current += dt.timedelta(days=1)
    return bars


class TestDisparitySoftmax(unittest.TestCase):
    def test_symbol_mapping(self) -> None:
        self.assertEqual(ds.yahoo_symbol("BRK.B"), "BRK-B")
        self.assertEqual(ds.yahoo_symbol("voo"), "VOO")
        self.assertEqual(ds.stooq_symbol("BRK.B"), "brk-b.us")
        self.assertEqual(ds.stooq_symbol("QQQ"), "qqq.us")
        self.assertEqual(ds.yahoo_symbol("^NDX"), "^NDX")
        self.assertEqual(ds.stooq_symbol("^NDX"), "^ndx")

    def test_subtract_years_leap_day(self) -> None:
        self.assertEqual(ds.subtract_years(dt.date(2024, 2, 29), 3), dt.date(2021, 2, 28))
        self.assertEqual(ds.subtract_years(dt.date(2026, 12, 21), 3), dt.date(2023, 12, 21))

    def test_compute_disparity_series_exact_values(self) -> None:
        # Linear sequence: 1..220
        prices = [float(i) for i in range(1, 221)]
        bars = make_bars(prices)
        series = ds.compute_disparity_series(bars, short_window=60, long_window=200)
        self.assertEqual(len(series), 21)

        # First point uses indices [0..199] => values 1..200
        # MA60 = mean(141..200) = 170.5, MA200 = mean(1..200) = 100.5
        first = series[0]
        self.assertAlmostEqual(first.ma_short, 170.5, places=10)
        self.assertAlmostEqual(first.ma_long, 100.5, places=10)
        self.assertAlmostEqual(first.disparity, (170.5 - 100.5) / 100.5, places=10)

        # Last point uses 21..220 => MA60 = 190.5, MA200 = 120.5
        last = series[-1]
        self.assertAlmostEqual(last.ma_short, 190.5, places=10)
        self.assertAlmostEqual(last.ma_long, 120.5, places=10)
        self.assertAlmostEqual(last.disparity, (190.5 - 120.5) / 120.5, places=10)

    def test_compute_disparity_series_requires_long_window(self) -> None:
        bars = make_bars([100.0] * 199)
        with self.assertRaises(ValueError):
            ds.compute_disparity_series(bars)

    def test_robust_z_score_exact_and_outlier_resistant(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        # median=3.0, abs_devs=[2,1,0,1,2], MAD=1.0
        med, mad, rz = ds.compute_robust_z_score(values, target=5.0)
        self.assertAlmostEqual(med, 3.0, places=12)
        self.assertAlmostEqual(mad, 1.0, places=12)
        self.assertAlmostEqual(rz, ds.NORMAL_MAD_SCALE * 2.0, places=12)

        # Adding an extreme outlier changes neither median nor MAD here
        values_with_outlier = [1.0, 2.0, 3.0, 4.0, 1000.0]
        med2, mad2, rz2 = ds.compute_robust_z_score(values_with_outlier, target=5.0)
        self.assertAlmostEqual(med2, 3.0, places=12)
        self.assertAlmostEqual(mad2, 1.0, places=12)
        self.assertAlmostEqual(rz2, rz, places=12)

    def test_robust_z_score_zero_mad(self) -> None:
        med, mad, rz = ds.compute_robust_z_score([0.05] * 10, target=0.05)
        self.assertEqual(med, 0.05)
        self.assertEqual(mad, 0.0)
        self.assertEqual(rz, 0.0)

        with self.assertRaises(ValueError):
            ds.compute_robust_z_score([0.05] * 10, target=0.06)

    def test_inverse_softmax_properties(self) -> None:
        z = [2.0, 0.5, -0.5, -1.5]
        weights = ds.compute_inverse_softmax(z, temperature=1.0)
        self.assertAlmostEqual(sum(weights), 1.0, places=12)
        # Strictly increasing because z is strictly decreasing
        self.assertTrue(weights[0] < weights[1] < weights[2] < weights[3])

        # Lower temperature concentrates weight on lowest z
        sharp = ds.compute_inverse_softmax(z, temperature=0.5)
        self.assertGreater(sharp[-1], weights[-1])
        self.assertAlmostEqual(sum(sharp), 1.0, places=12)

        # Numerical stability with extreme z values
        extreme = ds.compute_inverse_softmax([1000.0, -1000.0, 0.0])
        self.assertAlmostEqual(sum(extreme), 1.0, places=12)
        self.assertAlmostEqual(extreme[1], 1.0, places=12)

    def test_parse_yahoo_chart_json_dedup_and_adjclose_fallback(self) -> None:
        ts1 = int(dt.datetime(2025, 1, 2, 14, 30, tzinfo=dt.timezone.utc).timestamp())
        ts2 = int(dt.datetime(2025, 1, 3, 14, 30, tzinfo=dt.timezone.utc).timestamp())
        ts2_dup = int(dt.datetime(2025, 1, 3, 21, 0, tzinfo=dt.timezone.utc).timestamp())
        payload = {
            "chart": {
                "error": None,
                "result": [
                    {
                        "timestamp": [ts1, ts2, ts2_dup],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [100.0, 102.0, 102.0],
                                    "high": [101.0, 103.0, 104.0],
                                    "low": [99.0, 101.0, 101.0],
                                    "close": [100.5, 102.5, 103.0],
                                    "volume": [10, 20, 25],
                                }
                            ],
                            "adjclose": [{"adjclose": [98.5, None, 101.0]}],
                        },
                    }
                ],
            }
        }
        bars = ds.parse_yahoo_chart_json(payload)
        self.assertEqual(len(bars), 2)
        self.assertEqual(bars[0].date, dt.date(2025, 1, 2))
        self.assertAlmostEqual(bars[0].adj_close, 98.5)
        self.assertEqual(bars[1].date, dt.date(2025, 1, 3))
        self.assertAlmostEqual(bars[1].close, 103.0)
        self.assertAlmostEqual(bars[1].adj_close, 101.0)
        self.assertEqual(bars[1].volume, 25)

    def test_end_to_end_offline_cache_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            # Generate 1100 trading days (~4.2 years) so 200MA + 3yr lookback is full
            n = 1100
            for idx, ticker in enumerate(ds.DEFAULT_TICKERS):
                slope = 0.05 + idx * 0.03
                prices = [100.0 + slope * i + 5.0 * math.sin(i / 25.0 + idx) for i in range(n)]
                ds.save_bars_csv(data_dir / f"{ticker}.csv", make_bars(prices))

            results = ds.analyze_tickers(
                tickers=ds.DEFAULT_TICKERS,
                data_dir=data_dir,
                offline=True,
            )
            self.assertEqual(len(results), 4)
            self.assertAlmostEqual(sum(r.softmax_weight for r in results), 1.0, places=12)

            # Verify lower robust_z corresponds to strictly higher softmax weight
            by_z = sorted(results, key=lambda r: r.robust_z)
            for a, b in zip(by_z, by_z[1:]):
                self.assertGreaterEqual(a.softmax_weight, b.softmax_weight)

            # Verify CSV/JSON export works
            csv_out = data_dir / "out.csv"
            json_out = data_dir / "out.json"
            ds.export_csv(csv_out, results)
            ds.export_json(json_out, results, temperature=1.0)
            self.assertTrue(csv_out.exists() and csv_out.stat().st_size > 0)
            self.assertTrue(json_out.exists() and json_out.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
