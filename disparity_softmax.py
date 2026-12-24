"""Calculate Robust Z-Scores of mid-to-long-term MA disparity and inverse softmax weights.

Tickers: VOO, QQQ, SCHD, BRK.B
Disparity = (MA60 - MA200) / MA200
Lookback  = Most recent 3 calendar years (default)
Robust Z  = 0.67448975 * (x - median) / MAD
Weights   = softmax(-Robust Z / temperature)

Uses only the Python standard library (zero external dependencies).
Automatically fetches historical daily prices from Yahoo Finance chart API
(with Stooq CSV fallback) and caches them under ./data/.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import statistics
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

DEFAULT_TICKERS: tuple[str, ...] = ("VOO", "QQQ", "SCHD", "BRK.B")
SHORT_MA_WINDOW = 60
LONG_MA_WINDOW = 200
LOOKBACK_YEARS = 3
# 1 / Phi^-1(0.75) ~= 1.482602218505602  <=>  Phi^-1(0.75) ~= 0.6744897501960817
NORMAL_MAD_SCALE = statistics.NormalDist().inv_cdf(0.75)
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_MAX_AGE_HOURS = 12


@dataclass(frozen=True)
class PriceBar:
    date: dt.date
    open: float
    high: float
    low: float
    close: float
    adj_close: float
    volume: int


@dataclass(frozen=True)
class DisparityPoint:
    date: dt.date
    price: float
    ma_short: float
    ma_long: float
    disparity: float


@dataclass(frozen=True)
class TickerResult:
    ticker: str
    as_of_date: str
    price_column: str
    latest_price: float
    ma60: float
    ma200: float
    disparity: float
    lookback_start: str
    lookback_end: str
    lookback_count: int
    median_disparity: float
    mad_disparity: float
    robust_z: float
    softmax_weight: float
    data_source: str


def yahoo_symbol(ticker: str) -> str:
    """Convert display ticker (e.g. BRK.B) to Yahoo Finance symbol (BRK-B)."""
    return ticker.strip().upper().replace(".", "-")


def stooq_symbol(ticker: str) -> str:
    """Convert display ticker (e.g. BRK.B -> brk-b.us, ^NDX -> ^ndx) to Stooq symbol."""
    cleaned = ticker.strip()
    if cleaned.startswith("^"):
        return cleaned.lower()
    return f"{cleaned.lower().replace('.', '-')}.us"


def subtract_years(value: dt.date, years: int) -> dt.date:
    """Subtract calendar years safely, clamping Feb 29 to Feb 28."""
    target_year = value.year - years
    try:
        return value.replace(year=target_year)
    except ValueError:
        return dt.date(target_year, 2, 28)


def fetch_yahoo_history(
    ticker: str,
    range_str: str = "5y",
    timeout: int = 15,
    start_date: dt.date | None = None,
    end_date: dt.date | None = None,
) -> list[PriceBar]:
    """Fetch daily OHLCV + adjusted close bars from Yahoo Finance v8 chart API.

    When start_date is provided, uses period1/period2 timestamps so Yahoo returns
    true daily bars (passing range=max causes Yahoo to downsample to monthly bars).
    """
    symbol = yahoo_symbol(ticker)
    if start_date is not None:
        p1 = int(
            dt.datetime(start_date.year, start_date.month, start_date.day, tzinfo=dt.timezone.utc).timestamp()
        )
        if end_date is not None:
            p2 = int(
                dt.datetime(
                    end_date.year, end_date.month, end_date.day, 23, 59, 59, tzinfo=dt.timezone.utc
                ).timestamp()
            )
        else:
            p2 = int(dt.datetime.now(tz=dt.timezone.utc).timestamp())
        query = f"period1={p1}&period2={p2}"
    else:
        query = f"range={range_str}"
    encoded = urllib.parse.quote(symbol, safe="")
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}"
        f"?{query}&interval=1d&events=div%2Csplits&includeAdjustedClose=true"
    )
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return parse_yahoo_chart_json(payload)


def parse_yahoo_chart_json(payload: dict) -> list[PriceBar]:
    """Parse Yahoo Finance v8 chart JSON payload into sorted PriceBar objects."""
    chart = payload.get("chart") or {}
    error = chart.get("error")
    if error:
        raise ValueError(f"Yahoo Finance API error: {error}")

    results = chart.get("result") or []
    if not results:
        raise ValueError("Yahoo Finance response contained no result data.")

    entry = results[0]
    timestamps = entry.get("timestamp") or []
    indicators = entry.get("indicators") or {}
    quotes = (indicators.get("quote") or [{}])[0]
    adjclose_list = (indicators.get("adjclose") or [{}])[0].get("adjclose") or []

    opens = quotes.get("open") or []
    highs = quotes.get("high") or []
    lows = quotes.get("low") or []
    closes = quotes.get("close") or []
    volumes = quotes.get("volume") or []

    # Deduplicate by date keeping the latest entry (Yahoo occasionally appends
    # an intraday quote with the same date as the previous bar).
    by_date: dict[dt.date, PriceBar] = {}
    for idx, ts in enumerate(timestamps):
        if ts is None:
            continue
        close_val = closes[idx] if idx < len(closes) else None
        if close_val is None:
            continue
        adj_val = adjclose_list[idx] if idx < len(adjclose_list) else None
        if adj_val is None:
            adj_val = close_val

        # Yahoo daily timestamps represent market-open UTC instants; UTC date
        # matches the US trading date.
        bar_date = dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).date()
        open_val = opens[idx] if idx < len(opens) and opens[idx] is not None else close_val
        high_val = highs[idx] if idx < len(highs) and highs[idx] is not None else close_val
        low_val = lows[idx] if idx < len(lows) and lows[idx] is not None else close_val
        vol_val = volumes[idx] if idx < len(volumes) and volumes[idx] is not None else 0

        by_date[bar_date] = PriceBar(
            date=bar_date,
            open=float(open_val),
            high=float(high_val),
            low=float(low_val),
            close=float(close_val),
            adj_close=float(adj_val),
            volume=int(vol_val),
        )

    return [by_date[d] for d in sorted(by_date)]


def fetch_stooq_history(ticker: str, timeout: int = 15) -> list[PriceBar]:
    """Fallback fetcher using Stooq daily CSV download."""
    symbol = stooq_symbol(ticker)
    encoded = urllib.parse.quote(symbol, safe="")
    url = f"https://stooq.com/q/d/l/?s={encoded}&i=d"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8")

    bars: list[PriceBar] = []
    reader = csv.DictReader(text.splitlines())
    for row in reader:
        date_str = (row.get("Date") or "").strip()
        close_str = (row.get("Close") or "").strip()
        if not date_str or not close_str:
            continue
        try:
            bar_date = dt.date.fromisoformat(date_str)
            close_val = float(close_str)
            open_val = float(row.get("Open") or close_val)
            high_val = float(row.get("High") or close_val)
            low_val = float(row.get("Low") or close_val)
            vol_val = int(float(row.get("Volume") or 0))
        except ValueError:
            continue
        bars.append(
            PriceBar(
                date=bar_date,
                open=open_val,
                high=high_val,
                low=low_val,
                close=close_val,
                adj_close=close_val,
                volume=vol_val,
            )
        )
    if not bars:
        raise ValueError(f"Stooq returned no price rows for {ticker} ({symbol}).")
    bars.sort(key=lambda b: b.date)
    return bars


def save_bars_csv(path: Path, bars: Sequence[PriceBar]) -> None:
    """Persist price bars to a UTF-8 CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"])
        for b in bars:
            writer.writerow(
                [
                    b.date.isoformat(),
                    f"{b.open:.6f}",
                    f"{b.high:.6f}",
                    f"{b.low:.6f}",
                    f"{b.close:.6f}",
                    f"{b.adj_close:.6f}",
                    b.volume,
                ]
            )


def load_bars_csv(path: Path) -> list[PriceBar]:
    """Load price bars from a cached CSV file."""
    bars: list[PriceBar] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            date_str = (row.get("Date") or "").strip()
            if not date_str:
                continue
            close_val = float(row["Close"])
            adj_raw = row.get("Adj Close")
            adj_val = float(adj_raw) if adj_raw not in (None, "") else close_val
            bars.append(
                PriceBar(
                    date=dt.date.fromisoformat(date_str),
                    open=float(row.get("Open") or close_val),
                    high=float(row.get("High") or close_val),
                    low=float(row.get("Low") or close_val),
                    close=close_val,
                    adj_close=adj_val,
                    volume=int(float(row.get("Volume") or 0)),
                )
            )
    bars.sort(key=lambda b: b.date)
    return bars


def is_cache_fresh(path: Path, max_age_hours: float = CACHE_MAX_AGE_HOURS) -> bool:
    """Return True if the cache file exists and was modified within max_age_hours."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    mtime = dt.datetime.fromtimestamp(path.stat().st_mtime, tz=dt.timezone.utc)
    age = dt.datetime.now(tz=dt.timezone.utc) - mtime
    return age.total_seconds() <= max_age_hours * 3600


def prepare_ticker_data(
    ticker: str,
    data_dir: Path = DEFAULT_DATA_DIR,
    range_str: str = "5y",
    refresh: bool = False,
    offline: bool = False,
    max_age_hours: float = CACHE_MAX_AGE_HOURS,
    start_date: dt.date | None = None,
    end_date: dt.date | None = None,
) -> tuple[list[PriceBar], str]:
    """Automatically obtain price history using local cache, Yahoo Finance, and Stooq fallback."""
    normalized = ticker.strip().upper()
    cache_stem = normalized.lstrip("^") or normalized
    cache_path = data_dir / f"{cache_stem}.csv"

    if offline:
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Offline mode requested, but cache file not found: {cache_path}"
            )
        return load_bars_csv(cache_path), "cache(offline)"

    if not refresh and is_cache_fresh(cache_path, max_age_hours=max_age_hours):
        cached = load_bars_csv(cache_path)
        if start_date is None or (cached and cached[0].date <= start_date + dt.timedelta(days=750)):
            return cached, "cache"

    errors: list[str] = []
    for source_name, fetcher in (
        (
            "yahoo",
            lambda: fetch_yahoo_history(
                normalized,
                range_str=range_str,
                start_date=start_date,
                end_date=end_date,
            ),
        ),
        ("stooq", lambda: fetch_stooq_history(normalized)),
    ):
        try:
            bars = fetcher()
            if bars:
                save_bars_csv(cache_path, bars)
                return bars, source_name
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError, OSError) as exc:
            errors.append(f"{source_name}: {exc}")

    if cache_path.exists() and cache_path.stat().st_size > 0:
        print(
            f"[WARN] {normalized} 실시간 데이터 다운로드 실패({'; '.join(errors)}). "
            f"기존 캐시({cache_path})를 사용합니다.",
            file=sys.stderr,
        )
        return load_bars_csv(cache_path), "cache(stale)"

    raise RuntimeError(f"Failed to prepare data for {normalized}: {'; '.join(errors)}")


def compute_disparity_series(
    bars: Sequence[PriceBar],
    short_window: int = SHORT_MA_WINDOW,
    long_window: int = LONG_MA_WINDOW,
    price_column: str = "adj_close",
) -> list[DisparityPoint]:
    """Compute rolling MA60, MA200, and mid-to-long-term disparity (MA60 - MA200) / MA200."""
    if short_window <= 0 or long_window <= 0:
        raise ValueError("Moving average windows must be positive integers.")
    if short_window >= long_window:
        raise ValueError("short_window must be smaller than long_window.")
    if price_column not in ("adj_close", "close"):
        raise ValueError("price_column must be 'adj_close' or 'close'.")
    if len(bars) < long_window:
        raise ValueError(
            f"Need at least {long_window} trading days to compute MA{long_window}, got {len(bars)}."
        )

    prices = [b.adj_close if price_column == "adj_close" else b.close for b in bars]
    prefix = [0.0]
    for p in prices:
        prefix.append(prefix[-1] + p)

    series: list[DisparityPoint] = []
    for idx in range(long_window - 1, len(bars)):
        ma_short = (prefix[idx + 1] - prefix[idx + 1 - short_window]) / short_window
        ma_long = (prefix[idx + 1] - prefix[idx + 1 - long_window]) / long_window
        if ma_long == 0.0:
            raise ValueError(f"MA{long_window} is zero on {bars[idx].date.isoformat()}.")
        disparity = (ma_short - ma_long) / ma_long
        series.append(
            DisparityPoint(
                date=bars[idx].date,
                price=prices[idx],
                ma_short=ma_short,
                ma_long=ma_long,
                disparity=disparity,
            )
        )
    return series


def compute_robust_z_score(values: Sequence[float], target: float) -> tuple[float, float, float]:
    """Compute Modified (Robust) Z-Score using median and MAD.

    Returns (median, mad, robust_z).
    """
    if not values:
        raise ValueError("Lookback series cannot be empty.")
    med = statistics.median(values)
    abs_devs = [abs(v - med) for v in values]
    mad = statistics.median(abs_devs)
    if mad == 0.0:
        if math.isclose(target, med, rel_tol=0.0, abs_tol=1e-12):
            return med, mad, 0.0
        raise ValueError("MAD is zero while target differs from median; robust z-score is undefined.")
    robust_z = NORMAL_MAD_SCALE * (target - med) / mad
    return med, mad, robust_z


def compute_inverse_softmax(z_scores: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Compute softmax(-z_i / temperature) with numerical stability."""
    if not z_scores:
        return []
    if temperature <= 0.0:
        raise ValueError("temperature must be positive.")
    logits = [-z / temperature for z in z_scores]
    max_logit = max(logits)
    exps = [math.exp(x - max_logit) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]


def analyze_tickers(
    tickers: Sequence[str] = DEFAULT_TICKERS,
    data_dir: Path = DEFAULT_DATA_DIR,
    lookback_years: int = LOOKBACK_YEARS,
    lookback_days: int | None = None,
    price_column: str = "adj_close",
    temperature: float = 1.0,
    refresh: bool = False,
    offline: bool = False,
    max_age_hours: float = CACHE_MAX_AGE_HOURS,
    range_str: str = "5y",
) -> list[TickerResult]:
    """Run the full automated pipeline for all requested tickers."""
    if lookback_years <= 0:
        raise ValueError("lookback_years must be positive.")
    if lookback_days is not None and lookback_days <= 0:
        raise ValueError("lookback_days must be positive.")

    intermediate: list[tuple[str, DisparityPoint, list[DisparityPoint], float, float, float, str]] = []
    for raw_ticker in tickers:
        ticker = raw_ticker.strip().upper()
        bars, source = prepare_ticker_data(
            ticker=ticker,
            data_dir=data_dir,
            range_str=range_str,
            refresh=refresh,
            offline=offline,
            max_age_hours=max_age_hours,
        )
        series = compute_disparity_series(bars, price_column=price_column)
        latest = series[-1]

        if lookback_days is not None:
            if len(series) < lookback_days:
                raise ValueError(
                    f"{ticker}: requested {lookback_days} lookback days, "
                    f"but only {len(series)} disparity points are available."
                )
            window = series[-lookback_days:]
        else:
            start_cutoff = subtract_years(latest.date, lookback_years)
            window = [pt for pt in series if pt.date >= start_cutoff]
            if not window:
                raise ValueError(f"{ticker}: no disparity points in lookback window since {start_cutoff}.")
            if series[0].date > start_cutoff:
                print(
                    f"[WARN] {ticker}: 이격률 시계열 시작일({series[0].date})이 "
                    f"요청 참조 시작일({start_cutoff})보다 늦습니다. "
                    f"사용 가능한 전체 구간({len(window)}거래일)을 사용합니다.",
                    file=sys.stderr,
                )

        med, mad, rz = compute_robust_z_score([pt.disparity for pt in window], latest.disparity)
        intermediate.append((ticker, latest, window, med, mad, rz, source))

    weights = compute_inverse_softmax([item[5] for item in intermediate], temperature=temperature)
    as_of_dates = {item[1].date for item in intermediate}
    if len(as_of_dates) > 1:
        print(
            "[WARN] 종목별 최신 거래일이 일치하지 않습니다: "
            + ", ".join(f"{item[0]}={item[1].date.isoformat()}" for item in intermediate),
            file=sys.stderr,
        )

    results: list[TickerResult] = []
    for item, weight in zip(intermediate, weights):
        ticker, latest, window, med, mad, rz, source = item
        results.append(
            TickerResult(
                ticker=ticker,
                as_of_date=latest.date.isoformat(),
                price_column=price_column,
                latest_price=latest.price,
                ma60=latest.ma_short,
                ma200=latest.ma_long,
                disparity=latest.disparity,
                lookback_start=window[0].date.isoformat(),
                lookback_end=window[-1].date.isoformat(),
                lookback_count=len(window),
                median_disparity=med,
                mad_disparity=mad,
                robust_z=rz,
                softmax_weight=weight,
                data_source=source,
            )
        )
    return results


def format_report(results: Sequence[TickerResult], temperature: float) -> str:
    """Format results as a readable terminal table."""
    if not results:
        return "No results."

    price_label = "Adj Close (배당·분할 조정)" if results[0].price_column == "adj_close" else "Close (단순 종가)"
    lines = [
        "=== 중장기 이격률 기반 Robust Z-Score & 반비례 Softmax 비중 ===",
        f"가격 기준: {price_label}",
        f"이격률 공식: (MA{SHORT_MA_WINDOW} - MA{LONG_MA_WINDOW}) / MA{LONG_MA_WINDOW}",
        f"Robust Z-Score: {NORMAL_MAD_SCALE:.4f} * (이격률 - Median) / MAD",
        f"Softmax: softmax(-Robust Z / {temperature:g})",
        "",
        f"{'Ticker':<7} {'As-Of':<11} {'Price':>10} {'MA60':>10} {'MA200':>10} "
        f"{'Disparity':>10} {'Median':>10} {'MAD':>9} {'Robust Z':>9} {'Weight':>9} {'Days':>5} {'Source':<8}",
        "-" * 119,
    ]
    for r in results:
        lines.append(
            f"{r.ticker:<7} {r.as_of_date:<11} {r.latest_price:>10.2f} {r.ma60:>10.2f} {r.ma200:>10.2f} "
            f"{r.disparity * 100:>9.2f}% {r.median_disparity * 100:>9.2f}% {r.mad_disparity * 100:>8.2f}% "
            f"{r.robust_z:>9.3f} {r.softmax_weight * 100:>8.2f}% {r.lookback_count:>5d} {r.data_source:<8}"
        )
    lines.append("-" * 119)
    total_pct = sum(r.softmax_weight for r in results) * 100.0
    lines.append(f"{'Total Weight':<95}{total_pct:>8.2f}%")
    lookback_ranges = {(r.lookback_start, r.lookback_end, r.lookback_count) for r in results}
    if len(lookback_ranges) == 1:
        start, end, count = next(iter(lookback_ranges))
        lines.append(f"참조 기간(Lookback): {start} ~ {end} ({count} 거래일)")
    else:
        lines.append(
            "참조 기간(Lookback): "
            + ", ".join(f"{r.ticker}({r.lookback_start}~{r.lookback_end}, {r.lookback_count}일)" for r in results)
        )
    return "\n".join(lines)


def export_csv(path: Path, results: Sequence[TickerResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(results[0]).keys()) if results else []
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))


def export_json(path: Path, results: Sequence[TickerResult], temperature: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "formula": {
            "disparity": f"(MA{SHORT_MA_WINDOW} - MA{LONG_MA_WINDOW}) / MA{LONG_MA_WINDOW}",
            "robust_z": f"{NORMAL_MAD_SCALE:.8f} * (disparity - median) / MAD",
            "softmax": "softmax(-robust_z / temperature)",
            "temperature": temperature,
        },
        "results": [asdict(r) for r in results],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="VOO, QQQ, SCHD, BRK.B 중장기 이격률 Robust Z-Score 및 반비례 Softmax 비중 계산기"
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=list(DEFAULT_TICKERS),
        help="분석할 종목 티커 목록 (기본값: VOO QQQ SCHD BRK.B)",
    )
    parser.add_argument(
        "--lookback-years",
        type=int,
        default=LOOKBACK_YEARS,
        help="Robust Z-Score 참조 기간(달력 연수, 기본값: 3)",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=None,
        help="거래일 수로 참조 기간 지정 시 사용 (예: 756). 지정하면 --lookback-years보다 우선",
    )
    parser.add_argument(
        "--price-col",
        choices=("adj_close", "close"),
        default="adj_close",
        help="이동평균 계산 가격 기준 (기본값: adj_close)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Softmax 온도 파라미터 tau (기본값: 1.0, 작을수록 낮은 Z-Score 종목 집중)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="시세 CSV 캐시 디렉토리 (기본값: ./data)",
    )
    parser.add_argument(
        "--range",
        dest="range_str",
        default="5y",
        help="Yahoo Finance 조회 기간 (기본값: 5y)",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="캐시 유효시간과 무관하게 데이터를 새로 다운로드",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="네트워크 요청 없이 로컬 캐시 데이터만 사용",
    )
    parser.add_argument(
        "--max-age-hours",
        type=float,
        default=CACHE_MAX_AGE_HOURS,
        help="캐시 재사용 최대 시간(시간 단위, 기본값: 12)",
    )
    parser.add_argument(
        "--export-csv",
        type=Path,
        default=None,
        help="결과를 CSV 파일로 저장할 경로",
    )
    parser.add_argument(
        "--export-json",
        type=Path,
        default=None,
        help="결과를 JSON 파일로 저장할 경로",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="통합 Robust Z-Score · min(Z) · 교차점 HTML 계기판을 생성하고 브라우저로 열기",
    )
    parser.add_argument(
        "--dashboard-out",
        type=Path,
        default=Path(__file__).resolve().parent / "output" / "signal_dashboard.html",
        help="생성할 계기판 HTML 경로 (기본값: ./output/signal_dashboard.html)",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="--dashboard 사용 시 브라우저 자동 열기 비활성화",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    results = analyze_tickers(
        tickers=args.tickers,
        data_dir=args.data_dir,
        lookback_years=args.lookback_years,
        lookback_days=args.lookback_days,
        price_column=args.price_col,
        temperature=args.temperature,
        refresh=args.refresh,
        offline=args.offline,
        max_age_hours=args.max_age_hours,
        range_str=args.range_str,
    )
    print(format_report(results, temperature=args.temperature))

    if args.export_csv is not None:
        export_csv(args.export_csv, results)
        print(f"\nCSV 저장 완료: {args.export_csv}")
    if args.export_json is not None:
        export_json(args.export_json, results, temperature=args.temperature)
        print(f"JSON 저장 완료: {args.export_json}")
    if args.dashboard:
        import signal_dashboard as sd

        dash_path, _ = sd.generate_dashboard(
            tickers=args.tickers,
            output_path=args.dashboard_out,
            data_dir=args.data_dir,
            lookback_years=args.lookback_years,
            lookback_days=args.lookback_days,
            price_column=args.price_col,
            refresh=False,
            offline=args.offline,
            max_age_hours=args.max_age_hours,
            open_browser=not args.no_open,
        )
        print(f"계기판 HTML 생성 완료: {dash_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
