"""Download untouched long-term and cross-pair placebo daily histories to data/stress/.

Never modifies the production ./data/ directory.
Uses period1/period2 timestamps (avoiding Yahoo Finance's range=max monthly downsampling)
and URL-encodes index tickers such as ^NDX and ^IRX.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import disparity_softmax as ds

STRESS_DIR = ROOT / "data" / "stress"

# (safe_filename_key, yahoo_symbol, start_date, is_yield_index)
TARGETS: tuple[tuple[str, str, dt.date, bool], ...] = (
    ("NDX", "^NDX", dt.date(1995, 1, 1), False),
    ("QQQ", "QQQ", dt.date(1999, 1, 1), False),
    ("BRK.B", "BRK-B", dt.date(1996, 1, 1), False),
    ("IRX", "^IRX", dt.date(1995, 1, 1), True),
    ("BIL", "BIL", dt.date(2007, 1, 1), False),
    ("IWF", "IWF", dt.date(2000, 1, 1), False),
    ("IWD", "IWD", dt.date(2000, 1, 1), False),
    ("VUG", "VUG", dt.date(2004, 1, 1), False),
    ("VTV", "VTV", dt.date(2004, 1, 1), False),
    ("SPY", "SPY", dt.date(1995, 1, 1), False),
    ("IWM", "IWM", dt.date(2000, 1, 1), False),
    ("XLP", "XLP", dt.date(1998, 1, 1), False),
    ("TLT", "TLT", dt.date(2002, 1, 1), False),
)


def fetch_yahoo_symbol_daily(
    symbol: str,
    start_date: dt.date,
    end_date: dt.date | None = None,
    timeout: int = 20,
) -> list[ds.PriceBar]:
    p1 = int(
        dt.datetime(start_date.year, start_date.month, start_date.day, tzinfo=dt.timezone.utc).timestamp()
    )
    if end_date is not None:
        p2 = int(
            dt.datetime(end_date.year, end_date.month, end_date.day, 23, 59, 59, tzinfo=dt.timezone.utc).timestamp()
        )
    else:
        p2 = int(dt.datetime.now(tz=dt.timezone.utc).timestamp())

    encoded = urllib.parse.quote(symbol, safe="")
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}"
        f"?period1={p1}&period2={p2}&interval=1d&events=div%2Csplits&includeAdjustedClose=true"
    )
    req = urllib.request.Request(url, headers={"User-Agent": ds.USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return ds.parse_yahoo_chart_json(payload)


def main() -> int:
    STRESS_DIR.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    print(f"Downloading stress & placebo daily histories into {STRESS_DIR} ...")

    for key, sym, start_d, is_yield in TARGETS:
        out_path = STRESS_DIR / f"{key}.csv"
        try:
            bars = fetch_yahoo_symbol_daily(sym, start_date=start_d)
            if not bars:
                raise ValueError("empty bar list")
            ds.save_bars_csv(out_path, bars)

            # Integrity audit
            dates = [b.date for b in bars]
            assert len(dates) == len(set(dates)), f"duplicate dates in {key}"
            assert dates == sorted(dates), f"unsorted dates in {key}"

            if is_yield:
                min_y = min(b.close for b in bars)
                max_y = max(b.close for b in bars)
                print(
                    f"  OK {key:<6} ({sym:<6}): {len(bars):5d} rows | "
                    f"{dates[0]} .. {dates[-1]} | yield range {min_y:.3f}% .. {max_y:.3f}%"
                )
            else:
                adj = [b.adj_close for b in bars]
                max_jump, j_date, j_prev, j_cur = max(
                    (abs(adj[i] / adj[i - 1] - 1.0), bars[i].date, adj[i - 1], adj[i])
                    for i in range(1, len(adj))
                )
                flag = "  <-- CHECK JUMP" if max_jump > 0.25 else ""
                print(
                    f"  OK {key:<6} ({sym:<6}): {len(bars):5d} rows | "
                    f"{dates[0]} .. {dates[-1]} | max 1d move {max_jump*100:5.2f}% ({j_date}: {j_prev:.2f}->{j_cur:.2f}){flag}"
                )
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError, OSError, AssertionError) as exc:
            failures.append(f"{key} ({sym}): {exc}")
            print(f"  FAIL {key:<6} ({sym:<6}): {exc}", file=sys.stderr)

    if failures:
        print(f"\nCompleted with {len(failures)} failures:", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    print(f"\nAll {len(TARGETS)} datasets downloaded and verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
