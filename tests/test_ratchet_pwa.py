from __future__ import annotations

import datetime as dt
import json
import re
import struct
import tempfile
import unittest
from pathlib import Path

import disparity_softmax as ds
import ratchet_pwa_build as rp

ROOT = Path(__file__).resolve().parent.parent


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


class TestRatchetPWA(unittest.TestCase):
    def test_concave_weight_exact_points(self) -> None:
        cases = [
            (0.0, 1.0),
            (0.15, 1.0),
            (0.1875, 0.9375),   # u = 0.25 -> 1 - 0.0625
            (0.225, 0.75),      # u = 0.50 -> 1 - 0.25
            (0.2625, 0.4375),   # u = 0.75 -> 1 - 0.5625
            (0.30, 0.0),
            (0.45, 0.0),
        ]
        for dd, expected in cases:
            with self.subTest(dd=dd):
                self.assertAlmostEqual(rp.compute_concave_weight(dd), expected, places=9)

    def test_monotonic_ratchet_no_rebound_increase_then_breakout_reset(self) -> None:
        # 160 flat days at 20000 -> drop to 15500 (-22.5% => 75%) -> partial bounce to 19800 (ratchet MUST stay 75%!)
        # -> breakout to 20200 (>= prior 150d high 20000 => reset to 100%!)
        ndx_prices = (
            [20000.0] * 160
            + [18000.0, 16400.0, 15500.0]
            + [17000.0, 18400.0, 19000.0, 19600.0, 19800.0]
            + [20200.0, 20400.0]
        )
        n = len(ndx_prices)
        ndx_bars = _make_bars(dt.date(2025, 1, 2), ndx_prices)
        tqqq_bars = _make_bars(dt.date(2025, 1, 2), [50.0 + i * 0.05 for i in range(n)])
        qld_bars = _make_bars(dt.date(2025, 1, 2), [80.0 + i * 0.04 for i in range(n)])

        payload = rp.compute_ratchet_payload(
            ndx_bars, tqqq_bars, qld_bars, data_sources={"^NDX": "t", "TQQQ": "t", "QLD": "t"}
        )
        encoded = json.dumps(payload, allow_nan=False)
        self.assertNotIn("BIL", encoded)
        data = json.loads(encoded)

        rw = data["series"]["ratchet_weight_pct"]
        cw = data["series"]["curve_weight_pct"]
        self.assertAlmostEqual(cw[-4], 100.0, places=1)
        self.assertAlmostEqual(rw[-4], 75.0, places=1)
        self.assertAlmostEqual(rw[-2], 100.0, places=1)
        self.assertEqual(len(data["episodes"]), 1)
        ep = data["episodes"][0]
        self.assertEqual(ep["status"], "closed")
        self.assertAlmostEqual(ep["max_dd_pct"], -22.5, places=2)
        self.assertAlmostEqual(ep["min_weight_pct"], 75.0, places=1)
        self.assertEqual(data["meta"]["signal_ticker"], "^NDX")
        self.assertEqual(data["snapshot"]["peak_ndx"], 20400.0)
        self.assertEqual(data["snapshot"]["ndx_close"], 20400.0)
        self.assertEqual(data["snapshot"]["breakout_ndx"], 20200.0)
        self.assertEqual(data["snapshot"]["ratchet_weight_pct"], 100.0)
        self.assertEqual(data["meta"]["cash_label"], "외화수시RP (USD)")
        self.assertEqual(len(data["snapshot"]["triggers"]), 6)

    def test_trigger_table_values(self) -> None:
        rows = rp.compute_trigger_table(ndx_close=18000.0, peak_ndx=20000.0, breakout_150d_ndx=21000.0)
        by_key = {r["key"]: r for r in rows}
        self.assertAlmostEqual(by_key["breakout"]["trigger_price"], 21000.0, places=2)
        self.assertAlmostEqual(by_key["dd_start"]["trigger_price"], 17000.0, places=2)
        self.assertAlmostEqual(by_key["dd_75"]["trigger_price"], 15500.0, places=2)
        self.assertAlmostEqual(by_key["dd_end"]["trigger_price"], 14000.0, places=2)

    def test_generate_ratchet_png_icon(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for sz in (192, 512):
                out = Path(tmp) / f"icon-{sz}.png"
                rp.generate_ratchet_png_icon(out, sz)
                raw = out.read_bytes()
                self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
                w, h = struct.unpack(">II", raw[16:24])
                self.assertEqual((w, h), (sz, sz))

    def test_cli_offline_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            out_dir = Path(tmp) / "ratchet"
            prices = [18000.0 + i * 20.0 for i in range(180)]
            ds.save_bars_csv(data_dir / "NDX.csv", _make_bars(dt.date(2025, 1, 2), prices))
            ds.save_bars_csv(data_dir / "TQQQ.csv", _make_bars(dt.date(2025, 1, 2), [40.0 + i * 0.1 for i in range(180)]))
            ds.save_bars_csv(data_dir / "QLD.csv", _make_bars(dt.date(2025, 1, 2), [70.0 + i * 0.1 for i in range(180)]))

            rc = rp.main(["--offline", "--data-dir", str(data_dir), "--out-dir", str(out_dir), "--ensure-icons"])
            self.assertEqual(rc, 0)
            sig_path = out_dir / "data" / "signal.json"
            self.assertTrue(sig_path.exists())
            parsed = json.loads(sig_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["meta"]["strategy"], "Ratchet 15-30/30")
            self.assertEqual(parsed["meta"]["signal_ticker"], "^NDX")
            self.assertEqual(parsed["meta"]["exec_tickers"], ["TQQQ", "QLD"])
            self.assertTrue((out_dir / "icon-192.png").exists())
            self.assertTrue((out_dir / "icon-512.png").exists())

    def test_html_js_dom_ids_and_ndx_labels(self) -> None:
        html = (ROOT / "docs" / "ratchet" / "index.html").read_text(encoding="utf-8")
        js = (ROOT / "docs" / "ratchet" / "app.js").read_text(encoding="utf-8")
        html_ids = set(re.findall(r'\bid="([^"]+)"', html))
        js_ids = set(re.findall(r'\$\("([^"]+)"\)', js))
        missing = sorted(js_ids - html_ids)
        self.assertEqual(missing, [], f"Missing DOM IDs in docs/ratchet/index.html: {missing}")
        self.assertIn("^NDX", html)
        self.assertIsNone(re.search(r"\bQQQ\b", html), "Found stale standalone QQQ label in docs/ratchet/index.html")
        self.assertIn("sig-ndx-close", html_ids)
        self.assertNotIn("sig-qqq-close", js_ids)


if __name__ == "__main__":
    unittest.main()
