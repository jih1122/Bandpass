from __future__ import annotations

import datetime as dt
import json
import math
import tempfile
import unittest
from pathlib import Path

import disparity_softmax as ds
import signal_dashboard as sd


def make_wave_bars(start: dt.date, count: int, phase: float) -> list[ds.PriceBar]:
    cur = start
    price = 100.0
    out: list[ds.PriceBar] = []
    for i in range(count):
        while cur.weekday() >= 5:
            cur += dt.timedelta(days=1)
        price *= 1.0 + 0.0003 + 0.005 * math.sin(i / 35.0 + phase)
        out.append(
            ds.PriceBar(
                date=cur, open=price, high=price * 1.01, low=price * 0.99,
                close=price, adj_close=price, volume=5000,
            )
        )
        cur += dt.timedelta(days=1)
    return out


class TestSignalDashboard(unittest.TestCase):
    def test_defaults_are_qqq_brkb_ma50_200(self) -> None:
        self.assertEqual(sd.DEFAULT_SIGNAL_TICKERS, ("QQQ", "BRK.B"))
        self.assertEqual(sd.DEFAULT_SHORT_MA, 50)
        self.assertEqual(sd.DEFAULT_LONG_MA, 200)

    def test_classify_overheat_levels(self) -> None:
        self.assertEqual(sd.classify_overheat(0.49)["level"], "normal")
        self.assertEqual(sd.classify_overheat(0.50)["level"], "caution")
        self.assertEqual(sd.classify_overheat(1.00)["level"], "caution")
        self.assertEqual(sd.classify_overheat(1.01)["level"], "danger")

    def test_payload_ma60_matches_analyze_tickers_and_detects_crossovers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            tickers = ("QQQ", "BRK.B")
            for idx, t in enumerate(tickers):
                ds.save_bars_csv(data_dir / f"{t}.csv", make_wave_bars(dt.date(2019, 1, 2), 1400, idx * 2.2))

            payload = sd.build_dashboard_payload(
                tickers=tickers,
                data_dir=data_dir,
                start_date=dt.date(2019, 1, 2),
                short_window=60,
                long_window=200,
                offline=True,
            )
            analyzed = ds.analyze_tickers(tickers=tickers, data_dir=data_dir, offline=True)
            by_t = {r.ticker: r for r in analyzed}

            for t in tickers:
                self.assertAlmostEqual(payload["series"]["z"][t][-1], by_t[t].robust_z, places=3)

            for i in range(len(payload["series"]["dates"])):
                day_z = {t: payload["series"]["z"][t][i] for t in tickers}
                expected_winner = min(day_z, key=day_z.get)
                self.assertEqual(payload["series"]["argmin"][i], expected_winner)
                self.assertAlmostEqual(payload["series"]["min_z"][i], day_z[expected_winner], places=4)

                # V2 weights always sum to 100.0%
                total_w = sum(payload["series"]["v2_weights"][k][i] for k in (*tickers, sd.CASH_TICKER))
                self.assertAlmostEqual(total_w, 100.0, places=2)

            self.assertGreater(len(payload["crossovers"]), 0)
            date_to_idx = {d: i for i, d in enumerate(payload["series"]["dates"])}
            for ev in payload["crossovers"]:
                idx = date_to_idx[ev["date"]]
                self.assertEqual(payload["series"]["argmin"][idx - 1], ev["from_ticker"])
                self.assertEqual(payload["series"]["argmin"][idx], ev["to_ticker"])

    def test_v2_regime_gate_and_systemic_crisis_defense(self) -> None:
        # Build synthetic series where QQQ crashes hard (< -1% disp) while BRK.B rises (> +1%),
        # then both crash (< -1% disp) to trigger BIL defense.
        n = 1150
        start = dt.date(2018, 1, 2)
        dates: list[dt.date] = []
        cur = start
        for _ in range(n):
            while cur.weekday() >= 5:
                cur += dt.timedelta(days=1)
            dates.append(cur)
            cur += dt.timedelta(days=1)

        def build_bars(prices: list[float]) -> dict[dt.date, ds.PriceBar]:
            return {
                d: ds.PriceBar(d, p, p, p, p, p, 1000)
                for d, p in zip(dates, prices)
            }

        # Steady uptrend for 1000 days, then QQQ drops sharply while BRK.B stays up,
        # then BRK.B also drops sharply for last 100 days.
        q_prices = [100.0 * (1.0005 ** i) if i < 950 else 100.0 * (1.0005 ** 950) * (0.994 ** (i - 950)) for i in range(n)]
        b_prices = [100.0 * (1.0004 ** i) if i < 1030 else 100.0 * (1.0004 ** 1030) * (0.993 ** (i - 1030)) for i in range(n)]
        bars_map = {"QQQ": build_bars(q_prices), "BRK.B": build_bars(b_prices)}

        payload = sd._compute_history_from_aligned(
            tickers=("QQQ", "BRK.B"),
            common_dates=dates,
            bars_by_ticker=bars_map,
            sources={"QQQ": "test", "BRK.B": "test"},
            short_window=50,
            long_window=200,
        )

        # At the final bar, BOTH QQQ and BRK.B have fallen deeply -> systemic crisis BIL defense!
        v2_end = payload["snapshot"]["v2"]
        self.assertEqual(v2_end["regime_map"]["QQQ"], "bear")
        self.assertEqual(v2_end["regime_map"]["BRK.B"], "bear")
        self.assertEqual(v2_end["tactical_pick"], "BIL")
        self.assertAlmostEqual(v2_end["weights"]["QQQ"], 25.0, places=2)
        self.assertAlmostEqual(v2_end["weights"]["BRK.B"], 25.0, places=2)
        self.assertAlmostEqual(v2_end["weights"]["BIL"], 50.0, places=2)

        # Check intermediate point where QQQ is bear and BRK.B is bull
        found_one_bear = False
        for i in range(len(payload["series"]["dates"])):
            rq = payload["series"]["regime"]["QQQ"][i]
            rb = payload["series"]["regime"]["BRK.B"][i]
            if rq == "bear" and rb == "bull":
                found_one_bear = True
                self.assertEqual(payload["series"]["v2_tactical"][i], "BRK.B")
                self.assertAlmostEqual(payload["series"]["v2_weights"]["BRK.B"][i], 75.0, places=2)
                self.assertAlmostEqual(payload["series"]["v2_weights"]["QQQ"][i], 25.0, places=2)
                self.assertAlmostEqual(payload["series"]["v2_weights"]["BIL"][i], 0.0, places=2)
                break
        self.assertTrue(found_one_bear)

    def test_v2_disparity_buffer_prevents_premature_flip(self) -> None:
        # Synthetic small sine wave staying within [-0.8%, +0.8%] disparity around 0%
        n = 1100
        start = dt.date(2018, 1, 2)
        dates: list[dt.date] = []
        cur = start
        for _ in range(n):
            while cur.weekday() >= 5:
                cur += dt.timedelta(days=1)
            dates.append(cur)
            cur += dt.timedelta(days=1)

        p1 = [100.0 + 0.3 * math.sin(i / 40.0) for i in range(n)]
        p2 = [100.0 + 0.3 * math.cos(i / 40.0) for i in range(n)]
        bars_map = {
            "QQQ": {d: ds.PriceBar(d, p, p, p, p, p, 1000) for d, p in zip(dates, p1)},
            "BRK.B": {d: ds.PriceBar(d, p, p, p, p, p, 1000) for d, p in zip(dates, p2)},
        }
        payload = sd._compute_history_from_aligned(
            tickers=("QQQ", "BRK.B"),
            common_dates=dates,
            bars_by_ticker=bars_map,
            sources={"QQQ": "test", "BRK.B": "test"},
            disp_buffer=0.01,
        )
        # Regime must stay unchanged across the entire range since |disp| < 1%
        for t in ("QQQ", "BRK.B"):
            self.assertEqual(len(set(payload["series"]["regime"][t])), 1)

    def test_default_ma50_200_html_has_no_stale_ma60_or_schd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            for idx, t in enumerate(sd.DEFAULT_SIGNAL_TICKERS):
                ds.save_bars_csv(data_dir / f"{t}.csv", make_wave_bars(dt.date(2019, 1, 2), 1400, idx * 2.2))

            out_html = data_dir / "dash.html"
            sd.generate_dashboard(
                output_path=out_html,
                data_dir=data_dir,
                start_date=dt.date(2019, 1, 2),
                offline=True,
                open_browser=False,
            )
            html_text = out_html.read_text(encoding="utf-8")
            self.assertNotIn("MA60", html_text)
            tag = '<script id="signal-data" type="application/json">'
            s = html_text.index(tag) + len(tag)
            e = html_text.index("</script>", s)
            parsed = json.loads(html_text[s:e])
            self.assertEqual(parsed["meta"]["tickers"], ["QQQ", "BRK.B"])
            self.assertEqual(parsed["meta"]["short_ma"], 50)
            self.assertEqual(parsed["meta"]["long_ma"], 200)
            self.assertNotIn("SCHD", parsed["meta"]["tickers"])
            self.assertIn("v2", parsed["snapshot"])
            self.assertIn("v2_transitions", parsed)


if __name__ == "__main__":
    unittest.main()
