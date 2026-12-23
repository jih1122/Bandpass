from __future__ import annotations

import datetime as dt
import json
import struct
import tempfile
import unittest
from pathlib import Path

import bandpass_pwa_build as bp
import disparity_softmax as ds


def _make_bars(start: dt.date, prices: list[float], adj_scale: float = 1.0) -> list[ds.PriceBar]:
    bars: list[ds.PriceBar] = []
    cur = start
    idx = 0
    while idx < len(prices):
        if cur.weekday() < 5:
            p = prices[idx]
            bars.append(
                ds.PriceBar(
                    date=cur,
                    open=p,
                    high=p * 1.01,
                    low=p * 0.99,
                    close=p,
                    adj_close=p * adj_scale,
                    volume=1_000_000,
                )
            )
            idx += 1
        cur += dt.timedelta(days=1)
    return bars


class TestBandPassPWA(unittest.TestCase):
    def test_weight_exact_boundaries_and_ramps(self) -> None:
        cases = [
            (95.0, 0.0),
            (99.9, 0.0),
            (100.0, 0.0),
            (102.5, 0.5),
            (105.0, 1.0),
            (108.0, 1.0),
            (112.0, 1.0),
            (114.5, 0.5),
            (117.0, 0.0),
            (125.0, 0.0),
        ]
        for disp, expected in cases:
            with self.subTest(disp=disp):
                self.assertAlmostEqual(bp.compute_bandpass_weight(disp), expected, places=9)

    def test_classify_zone(self) -> None:
        self.assertEqual(bp.classify_zone(99.5)["code"], "below_floor")
        self.assertEqual(bp.classify_zone(100.0)["code"], "below_floor")
        self.assertEqual(bp.classify_zone(102.5)["code"], "ramp_up")
        self.assertEqual(bp.classify_zone(105.0)["code"], "full_invest")
        self.assertEqual(bp.classify_zone(112.0)["code"], "full_invest")
        self.assertEqual(bp.classify_zone(114.0)["code"], "ramp_down")
        self.assertEqual(bp.classify_zone(117.0)["code"], "above_cap")
        self.assertEqual(bp.classify_zone(122.0)["code"], "above_cap")

    def test_boundary_distances(self) -> None:
        rows = bp.compute_boundary_distances(price=100.0, sma200=100.0)
        self.assertEqual([r["threshold"] for r in rows], [100.0, 105.0, 112.0, 117.0])
        self.assertEqual([r["trigger_price"] for r in rows], [100.0, 105.0, 112.0, 117.0])
        self.assertEqual([r["pct_diff"] for r in rows], [0.0, 5.0, 12.0, 17.0])

    def test_compute_payload_synthetic_300_days(self) -> None:
        # Flat 100 for 250 days, then rise to 108 for 50 days -> MA200 rises smoothly above 100
        qqq_prices = [100.0] * 250 + [100.0 + (i + 1) * 0.25 for i in range(50)]
        tqqq_prices = [40.0 + i * 0.1 for i in range(300)]
        qqq_bars = _make_bars(dt.date(2025, 1, 2), qqq_prices, adj_scale=0.95)
        tqqq_bars = _make_bars(dt.date(2025, 1, 2), tqqq_prices, adj_scale=1.0)

        payload = bp.compute_bandpass_payload(
            qqq_bars,
            tqqq_bars,
            data_sources={"QQQ": "test", "TQQQ": "test"},
            history_days=90,
            recent_days=30,
        )
        # Ensure strict JSON serialization (no NaN/Inf)
        encoded = json.dumps(payload, allow_nan=False)
        parsed = json.loads(encoded)

        snap = parsed["snapshot"]
        expected_sma_adj = sum(b.adj_close for b in qqq_bars[-200:]) / 200.0
        expected_disp = 100.0 * qqq_bars[-1].adj_close / expected_sma_adj
        expected_w = bp.compute_bandpass_weight(expected_disp) * 100.0

        self.assertAlmostEqual(snap["sma200_adj"], expected_sma_adj, places=2)
        self.assertAlmostEqual(snap["disparity"], expected_disp, places=2)
        self.assertAlmostEqual(snap["target_weight_pct"], expected_w, places=1)
        self.assertEqual(snap["tqqq_close"], round(tqqq_bars[-1].close, 2))
        self.assertGreaterEqual(snap["streak_days"], 1)
        self.assertEqual(len(parsed["series"]["dates"]), 90)
        self.assertEqual(len(parsed["recent_rows"]), 30)
        self.assertEqual(len(snap["boundaries"]), 4)

    def test_generate_png_icon_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for size in (192, 512):
                out = Path(tmp) / f"icon-{size}.png"
                bp.generate_png_icon(out, size)
                raw = out.read_bytes()
                self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
                ihdr_w, ihdr_h = struct.unpack(">II", raw[16:24])
                self.assertEqual((ihdr_w, ihdr_h), (size, size))

    def test_cli_offline_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            out_dir = Path(tmp) / "docs"
            qqq_bars = _make_bars(dt.date(2025, 1, 2), [200.0 + i * 0.2 for i in range(260)])
            tqqq_bars = _make_bars(dt.date(2025, 1, 2), [50.0 + i * 0.1 for i in range(260)])
            ds.save_bars_csv(data_dir / "QQQ.csv", qqq_bars)
            ds.save_bars_csv(data_dir / "TQQQ.csv", tqqq_bars)

            rc = bp.main(
                ["--offline", "--data-dir", str(data_dir), "--out-dir", str(out_dir), "--ensure-icons"]
            )
            self.assertEqual(rc, 0)
            sig_path = out_dir / "data" / "signal.json"
            self.assertTrue(sig_path.exists())
            data = json.loads(sig_path.read_text(encoding="utf-8"))
            self.assertEqual(data["meta"]["signal_ticker"], "QQQ")
            self.assertEqual(data["meta"]["exec_ticker"], "TQQQ")
            self.assertEqual(data["meta"]["cash_label"], "외화수시RP (USD)")
            self.assertTrue((out_dir / "icon-192.png").exists())
            self.assertTrue((out_dir / "icon-512.png").exists())


if __name__ == "__main__":
    unittest.main()
