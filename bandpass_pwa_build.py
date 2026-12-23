"""Build daily signal JSON and PWA icons for the BandPass 200D Android PWA.

Strategy:
  Signal ticker : QQQ (adj_close vs 200-day simple moving average)
  Disparity     : 100 * (QQQ adj_close / SMA200)
  BandPass band : 100 - 105 - 112 - 117
    <= 100      -> 0% TQQQ
    100 ~ 105   -> linear 0% -> 100%
    105 ~ 112   -> 100% TQQQ
    112 ~ 117   -> linear 100% -> 0%
    >= 117      -> 0% TQQQ
  Execution     : TQQQ + USD 외화수시RP (cash), Daily + 20% Deadband (evaluated client-side)

Uses only the Python standard library (zero external dependencies).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import struct
import sys
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Sequence

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import disparity_softmax as ds

SIGNAL_TICKER = "QQQ"
EXEC_TICKER = "TQQQ"
MA_WINDOW = 200
BAND_L0 = 100.0
BAND_L1 = 105.0
BAND_U0 = 112.0
BAND_U1 = 117.0
DEFAULT_DEADBAND_PCT = 20.0
DEFAULT_FEE_RATE = 0.0007
DEFAULT_OUT_DIR = ROOT_DIR / "docs"
DEFAULT_HISTORY_DAYS = 900
DEFAULT_RECENT_DAYS = 30


def compute_bandpass_weight(
    disparity: float,
    l0: float = BAND_L0,
    l1: float = BAND_L1,
    u0: float = BAND_U0,
    u1: float = BAND_U1,
) -> float:
    """Return target risky weight in [0.0, 1.0] for the BandPass trapezoid filter."""
    if not math.isfinite(disparity):
        raise ValueError(f"Non-finite disparity: {disparity}")
    if not (l0 < l1 <= u0 < u1):
        raise ValueError(f"Invalid bandpass thresholds: {(l0, l1, u0, u1)}")
    if disparity <= l0 or disparity >= u1:
        return 0.0
    if disparity < l1:
        return (disparity - l0) / (l1 - l0)
    if disparity <= u0:
        return 1.0
    return (u1 - disparity) / (u1 - u0)


def classify_zone(
    disparity: float,
    l0: float = BAND_L0,
    l1: float = BAND_L1,
    u0: float = BAND_U0,
    u1: float = BAND_U1,
) -> dict[str, str]:
    """Classify QQQ disparity into one of five BandPass regimes."""
    if disparity <= l0:
        return {"code": "below_floor", "label": "하한 이탈 (전량 현금)", "level": "danger"}
    if disparity < l1:
        return {"code": "ramp_up", "label": "진입 램프 (비중 확대)", "level": "caution"}
    if disparity <= u0:
        return {"code": "full_invest", "label": "풀투자 구간 (100%)", "level": "bull"}
    if disparity < u1:
        return {"code": "ramp_down", "label": "과열 램프 (비중 축소)", "level": "warning"}
    return {"code": "above_cap", "label": "상한 초과 (과열 대피)", "level": "overheat"}


def compute_boundary_distances(
    price: float,
    sma200: float,
    l0: float = BAND_L0,
    l1: float = BAND_L1,
    u0: float = BAND_U0,
    u1: float = BAND_U1,
) -> list[dict[str, object]]:
    """Return trigger QQQ price and percentage distance to each band threshold."""
    if price <= 0.0 or sma200 <= 0.0:
        raise ValueError("Price and SMA200 must be positive.")
    specs = (
        ("l0", l0, "0% 하한"),
        ("l1", l1, "100% 진입"),
        ("u0", u0, "축소 시작"),
        ("u1", u1, "0% 과열"),
    )
    rows: list[dict[str, object]] = []
    for key, threshold, desc in specs:
        trigger_price = sma200 * (threshold / 100.0)
        pct_diff = (trigger_price / price - 1.0) * 100.0
        rows.append(
            {
                "key": key,
                "threshold": round(threshold, 2),
                "label": desc,
                "trigger_price": round(trigger_price, 2),
                "pct_diff": round(pct_diff, 2),
            }
        )
    return rows


def _round_clean(value: float, digits: int = 4) -> float:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite numeric value encountered: {value}")
    return round(float(value), digits)


def compute_bandpass_payload(
    qqq_bars: Sequence[ds.PriceBar],
    tqqq_bars: Sequence[ds.PriceBar],
    data_sources: dict[str, str],
    ma_window: int = MA_WINDOW,
    l0: float = BAND_L0,
    l1: float = BAND_L1,
    u0: float = BAND_U0,
    u1: float = BAND_U1,
    history_days: int = DEFAULT_HISTORY_DAYS,
    recent_days: int = DEFAULT_RECENT_DAYS,
) -> dict[str, object]:
    """Compute full JSON payload for the BandPass 200D Android PWA."""
    if len(qqq_bars) < ma_window + 2:
        raise ValueError(
            f"Need at least {ma_window + 2} {SIGNAL_TICKER} bars, got {len(qqq_bars)}."
        )
    if not tqqq_bars:
        raise ValueError(f"{EXEC_TICKER} bars are empty.")

    qqq_sorted = sorted({b.date: b for b in qqq_bars}.values(), key=lambda b: b.date)
    tqqq_by_date = {b.date: b for b in tqqq_bars}

    # Prefix sum over QQQ adj_close for exact SMA calculation (matches 30.8Y backtest)
    adj_closes = [b.adj_close for b in qqq_sorted]
    prefix = [0.0]
    for v in adj_closes:
        prefix.append(prefix[-1] + v)

    computed: list[dict[str, object]] = []
    for i in range(ma_window - 1, len(qqq_sorted)):
        bar = qqq_sorted[i]
        t_bar = tqqq_by_date.get(bar.date)
        if t_bar is None:
            continue
        sma = (prefix[i + 1] - prefix[i + 1 - ma_window]) / ma_window
        if sma <= 0.0:
            continue
        disp = 100.0 * bar.adj_close / sma
        weight_pct = compute_bandpass_weight(disp, l0, l1, u0, u1) * 100.0
        zone = classify_zone(disp, l0, l1, u0, u1)
        computed.append(
            {
                "date": bar.date.isoformat(),
                "qqq_close": bar.close,
                "qqq_adj_close": bar.adj_close,
                "sma200": sma,
                "disparity": disp,
                "target_weight_pct": weight_pct,
                "tqqq_close": t_bar.close,
                "zone_code": zone["code"],
                "zone_label": zone["label"],
                "zone_level": zone["level"],
            }
        )

    if len(computed) < 2:
        raise ValueError(
            f"Insufficient overlapping dates between {SIGNAL_TICKER} and {EXEC_TICKER}."
        )

    # Calculate consecutive trading days in the current zone
    latest_zone_code = str(computed[-1]["zone_code"])
    streak_days = 0
    for row in reversed(computed):
        if row["zone_code"] == latest_zone_code:
            streak_days += 1
        else:
            break

    cur = computed[-1]
    prev = computed[-2]
    qqq_1d_pct = (float(cur["qqq_adj_close"]) / float(prev["qqq_adj_close"]) - 1.0) * 100.0
    tqqq_1d_pct = (float(cur["tqqq_close"]) / float(prev["tqqq_close"]) - 1.0) * 100.0
    disp_delta = float(cur["disparity"]) - float(prev["disparity"])

    # Convert adj_close SMA200 into nominal-price equivalent trigger levels for intuitive display
    # Ratio preserves exact percentage distances relative to current close.
    boundaries = compute_boundary_distances(
        price=float(cur["qqq_adj_close"]),
        sma200=float(cur["sma200"]),
        l0=l0,
        l1=l1,
        u0=u0,
        u1=u1,
    )
    adj_ratio = float(cur["qqq_close"]) / float(cur["qqq_adj_close"]) if float(cur["qqq_adj_close"]) > 0 else 1.0
    for b in boundaries:
        b["trigger_price"] = round(float(b["trigger_price"]) * adj_ratio, 2)

    hist = computed[-history_days:] if history_days > 0 else computed
    recent_slice = computed[-recent_days:] if recent_days > 0 else computed
    recent_rows: list[dict[str, object]] = []
    for idx in range(len(recent_slice) - 1, -1, -1):
        row = recent_slice[idx]
        global_idx = len(computed) - len(recent_slice) + idx
        if global_idx > 0:
            prev_r = computed[global_idx - 1]
            q_chg = (float(row["qqq_adj_close"]) / float(prev_r["qqq_adj_close"]) - 1.0) * 100.0
            t_chg = (float(row["tqqq_close"]) / float(prev_r["tqqq_close"]) - 1.0) * 100.0
        else:
            q_chg = 0.0
            t_chg = 0.0
        recent_rows.append(
            {
                "date": row["date"],
                "qqq_close": _round_clean(float(row["qqq_close"]), 2),
                "qqq_1d_pct": _round_clean(q_chg, 2),
                "sma200": _round_clean(float(row["sma200"]) * (float(row["qqq_close"]) / float(row["qqq_adj_close"])), 2),
                "disparity": _round_clean(float(row["disparity"]), 2),
                "target_weight_pct": _round_clean(float(row["target_weight_pct"]), 1),
                "tqqq_close": _round_clean(float(row["tqqq_close"]), 2),
                "tqqq_1d_pct": _round_clean(t_chg, 2),
                "zone_code": row["zone_code"],
                "zone_label": row["zone_label"],
            }
        )

    now_utc = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    payload: dict[str, object] = {
        "meta": {
            "strategy": "BandPass 200D SMA",
            "signal_ticker": SIGNAL_TICKER,
            "exec_ticker": EXEC_TICKER,
            "cash_label": "외화수시RP (USD)",
            "ma_window": ma_window,
            "bands": {"l0": l0, "l1": l1, "u0": u0, "u1": u1},
            "default_deadband_pct": DEFAULT_DEADBAND_PCT,
            "default_fee_rate": DEFAULT_FEE_RATE,
            "price_basis": "QQQ Adj Close (SMA200/이격도) · TQQQ Close (체결·평가)",
            "data_sources": dict(data_sources),
            "generated_at_utc": now_utc,
            "total_points": len(computed),
        },
        "snapshot": {
            "date": str(cur["date"]),
            "prev_date": str(prev["date"]),
            "qqq_close": _round_clean(float(cur["qqq_close"]), 2),
            "qqq_adj_close": _round_clean(float(cur["qqq_adj_close"]), 2),
            "qqq_1d_pct": _round_clean(qqq_1d_pct, 2),
            "sma200": _round_clean(float(cur["sma200"]) * adj_ratio, 2),
            "sma200_adj": _round_clean(float(cur["sma200"]), 2),
            "disparity": _round_clean(float(cur["disparity"]), 2),
            "prev_disparity": _round_clean(float(prev["disparity"]), 2),
            "disp_delta": _round_clean(disp_delta, 2),
            "target_weight_pct": _round_clean(float(cur["target_weight_pct"]), 1),
            "prev_target_weight_pct": _round_clean(float(prev["target_weight_pct"]), 1),
            "tqqq_close": _round_clean(float(cur["tqqq_close"]), 2),
            "tqqq_1d_pct": _round_clean(tqqq_1d_pct, 2),
            "zone": {
                "code": cur["zone_code"],
                "label": cur["zone_label"],
                "level": cur["zone_level"],
            },
            "boundaries": boundaries,
            "streak_days": streak_days,
        },
        "series": {
            "dates": [str(r["date"]) for r in hist],
            "qqq": [_round_clean(float(r["qqq_close"]), 2) for r in hist],
            "sma200": [
                _round_clean(
                    float(r["sma200"]) * (float(r["qqq_close"]) / float(r["qqq_adj_close"])), 2
                )
                for r in hist
            ],
            "disparity": [_round_clean(float(r["disparity"]), 2) for r in hist],
            "target_weight_pct": [_round_clean(float(r["target_weight_pct"]), 1) for r in hist],
            "tqqq": [_round_clean(float(r["tqqq_close"]), 2) for r in hist],
        },
        "recent_rows": recent_rows,
    }
    return payload


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _signed_rounded_rect_dist(x: float, y: float, cx: float, cy: float, hw: float, hh: float, r: float) -> float:
    dx = max(abs(x - cx) - (hw - r), 0.0)
    dy = max(abs(y - cy) - (hh - r), 0.0)
    outside = math.hypot(dx, dy)
    inside = min(max(abs(x - cx) - (hw - r), abs(y - cy) - (hh - r)), 0.0)
    return outside + inside - r


def generate_png_icon(path: Path, size: int = 192) -> None:
    """Generate a crisp dark-navy BandPass trapezoid PNG icon using only stdlib."""
    if size < 16:
        raise ValueError(f"Icon size too small: {size}")
    path.parent.mkdir(parents=True, exist_ok=True)

    bg_outer = (11, 17, 32)   # #0b1120
    bg_card = (19, 29, 49)    # #131d31
    border = (46, 65, 98)     # #2e4162
    band_fill = (16, 185, 129)  # #10b981
    wave_main = (56, 217, 169)  # #38d9a9
    wave_glow = (34, 211, 238)  # #22d3ee

    # Normalized trapezoid bandpass vertices: (0.14,0.72) -> (0.31,0.32) -> (0.69,0.32) -> (0.86,0.72)
    def wave_y(nx: float) -> float:
        if nx <= 0.14 or nx >= 0.86:
            return 0.72
        if nx < 0.31:
            t = (nx - 0.14) / (0.31 - 0.14)
            return 0.72 + t * (0.32 - 0.72)
        if nx <= 0.69:
            return 0.32
        t = (nx - 0.69) / (0.86 - 0.69)
        return 0.32 + t * (0.72 - 0.32)

    def blend(base: tuple[int, int, int], top: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
        a = max(0.0, min(1.0, alpha))
        return (
            int(round(base[0] * (1.0 - a) + top[0] * a)),
            int(round(base[1] * (1.0 - a) + top[1] * a)),
            int(round(base[2] * (1.0 - a) + top[2] * a)),
        )

    # Approximate distance to the 5-segment polyline for smooth anti-aliased stroke
    pts = [(0.08, 0.72), (0.20, 0.72), (0.34, 0.31), (0.66, 0.31), (0.80, 0.72), (0.92, 0.72)]

    def seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
        vx, vy = bx - ax, by - ay
        wx, wy = px - ax, py - ay
        c1 = vx * wx + vy * wy
        if c1 <= 0.0:
            return math.hypot(px - ax, py - ay)
        c2 = vx * vx + vy * vy
        if c2 <= c1:
            return math.hypot(px - bx, py - by)
        t = c1 / c2
        return math.hypot(px - (ax + t * vx), py - (ay + t * vy))

    rows = bytearray()
    for y in range(size):
        rows.append(0)  # PNG filter type 0 (None)
        ny = (y + 0.5) / size
        for x in range(size):
            nx = (x + 0.5) / size
            col = bg_outer
            card_d = _signed_rounded_rect_dist(nx, ny, 0.5, 0.5, 0.44, 0.44, 0.16)
            if card_d <= 0.0:
                col = bg_card
                if card_d > -0.018:
                    col = blend(col, border, 0.85)
                # Subtle horizontal baseline and top guide
                if abs(ny - 0.72) < 0.006 and 0.08 <= nx <= 0.92:
                    col = blend(col, border, 0.6)
                if abs(ny - 0.31) < 0.005 and 0.12 <= nx <= 0.88:
                    col = blend(col, border, 0.35)
                # Shaded green trapezoid area
                wy = wave_y(nx)
                if 0.20 <= nx <= 0.80 and wy <= ny <= 0.72:
                    grad = 0.28 * (1.0 - (ny - 0.31) / 0.45)
                    col = blend(col, band_fill, max(0.06, grad))
                # Highlighted active dots at corner breakpoints
                d_poly = min(
                    seg_dist(nx, ny, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
                    for i in range(len(pts) - 1)
                )
                if d_poly < 0.055:
                    glow = max(0.0, 1.0 - d_poly / 0.055) ** 2 * 0.28
                    col = blend(col, wave_glow, glow)
                if d_poly < 0.032:
                    stroke_a = max(0.0, min(1.0, (0.032 - d_poly) / 0.012))
                    col = blend(col, wave_main if 0.26 <= nx <= 0.74 else wave_glow, stroke_a)
                # Center live badge dot
                d_dot = math.hypot(nx - 0.5, ny - 0.31)
                if d_dot < 0.058:
                    dot_a = max(0.0, min(1.0, (0.058 - d_dot) / 0.014))
                    col = blend(col, (236, 253, 245), dot_a)
            rows.extend(col)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=6)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")
    path.write_bytes(png)


def maybe_send_telegram(payload: dict[str, object], only_if_new_us_day: bool = False) -> bool:
    """Send a concise Korean signal alert via Telegram Bot API if configured."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False

    snap = payload["snapshot"]
    assert isinstance(snap, dict)
    sig_date_str = str(snap["date"])

    if only_if_new_us_day:
        sig_date = dt.date.fromisoformat(sig_date_str)
        # US Eastern market close check: signal must be within the last 1 calendar day in UTC-5
        us_now = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=5)
        age_days = (us_now.date() - sig_date).days
        if age_days > 1:
            print(f"[Telegram] Skip alert: latest signal {sig_date_str} is {age_days}d old (holiday/weekend).")
            return False

    zone = snap["zone"]
    assert isinstance(zone, dict)
    boundaries = snap["boundaries"]
    assert isinstance(boundaries, list)
    bnd_lines = [
        f"  · {b['label']} ({b['threshold']:.0f}): ${b['trigger_price']:.2f} ({b['pct_diff']:+.2f}%)"
        for b in boundaries
    ]
    pwa_url = os.environ.get("PWA_URL", "").strip()
    lines = [
        f"<b>[BandPass 200D] {sig_date_str} 신호 업데이트</b>",
        f"QQQ: ${snap['qqq_close']:.2f} ({snap['qqq_1d_pct']:+.2f}%) | SMA200: ${snap['sma200']:.2f}",
        f"이격도: <b>{snap['disparity']:.2f}</b> ({snap['disp_delta']:+.2f}) · {zone['label']}",
        f"이론 목표 비중(TQQQ): <b>{snap['target_weight_pct']:.1f}%</b> (전일 {snap['prev_target_weight_pct']:.1f}%)",
        f"TQQQ 종가: ${snap['tqqq_close']:.2f} ({snap['tqqq_1d_pct']:+.2f}%)",
        "주요 경계 거리:",
        *bnd_lines,
        "※ 실제 매매 여부는 PWA의 현재 비중·20% 데드밴드 판정을 확인하세요.",
    ]
    if pwa_url:
        lines.append(f'<a href="{pwa_url}">모바일 계기판 열기</a>')

    body = json.dumps(
        {
            "chat_id": chat_id,
            "text": "\n".join(lines),
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            ok = 200 <= resp.status < 300
            if ok:
                print(f"[Telegram] Sent alert for {sig_date_str}.")
            return ok
    except urllib.error.URLError as exc:
        print(f"[Telegram] Alert failed: {exc}", file=sys.stderr)
        return False


def build_and_save(
    data_dir: Path = ds.DEFAULT_DATA_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    range_str: str = "5y",
    refresh: bool = False,
    offline: bool = False,
    ensure_icons: bool = False,
    notify_telegram: bool = False,
    only_if_today: bool = False,
) -> dict[str, object]:
    qqq_bars, qqq_src = ds.prepare_ticker_data(
        SIGNAL_TICKER,
        data_dir=data_dir,
        range_str=range_str,
        refresh=refresh,
        offline=offline,
    )
    tqqq_bars, tqqq_src = ds.prepare_ticker_data(
        EXEC_TICKER,
        data_dir=data_dir,
        range_str=range_str,
        refresh=refresh,
        offline=offline,
    )
    payload = compute_bandpass_payload(
        qqq_bars,
        tqqq_bars,
        data_sources={SIGNAL_TICKER: qqq_src, EXEC_TICKER: tqqq_src},
    )

    signal_path = out_dir / "data" / "signal.json"
    signal_path.parent.mkdir(parents=True, exist_ok=True)
    signal_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if ensure_icons:
        generate_png_icon(out_dir / "icon-192.png", 192)
        generate_png_icon(out_dir / "icon-512.png", 512)

    if notify_telegram:
        maybe_send_telegram(payload, only_if_new_us_day=only_if_today)

    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build BandPass 200D SMA (100-105-112-117) signal JSON & PWA icons."
    )
    parser.add_argument("--data-dir", type=Path, default=ds.DEFAULT_DATA_DIR, help="CSV cache directory.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="PWA output directory.")
    parser.add_argument("--range", dest="range_str", default="5y", help="Yahoo fetch range (default: 5y).")
    parser.add_argument("--refresh", action="store_true", help="Force refresh from Yahoo/Stooq.")
    parser.add_argument("--offline", action="store_true", help="Use local cached CSV files only.")
    parser.add_argument("--ensure-icons", action="store_true", help="Generate icon-192.png and icon-512.png.")
    parser.add_argument("--notify-telegram", action="store_true", help="Send Telegram notification if env vars exist.")
    parser.add_argument("--only-if-today", action="store_true", help="Skip Telegram alert on US market holidays.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    payload = build_and_save(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        range_str=args.range_str,
        refresh=args.refresh,
        offline=args.offline,
        ensure_icons=args.ensure_icons,
        notify_telegram=args.notify_telegram,
        only_if_today=args.only_if_today,
    )
    snap = payload["snapshot"]
    assert isinstance(snap, dict)
    zone = snap["zone"]
    assert isinstance(zone, dict)
    print(f"=== BandPass 200D PWA 데이터 생성 완료 ({snap['date']}) ===")
    print(
        f"QQQ: ${snap['qqq_close']:.2f} ({snap['qqq_1d_pct']:+.2f}%) | "
        f"SMA200: ${snap['sma200']:.2f} | 이격도: {snap['disparity']:.2f} ({snap['disp_delta']:+.2f})"
    )
    print(
        f"이론 목표 비중(TQQQ): {snap['target_weight_pct']:.1f}% [{zone['label']}, {snap['streak_days']}일째] | "
        f"TQQQ 종가: ${snap['tqqq_close']:.2f} ({snap['tqqq_1d_pct']:+.2f}%)"
    )
    print(f"출력 파일: {args.out_dir / 'data' / 'signal.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
