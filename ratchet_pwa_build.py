"""Build daily signal JSON and PNG icons for the Ratchet 15-30/30 Android PWA.

Strategy (Decoupled Concave Ratchet Stop-Loss + 30-Week Breakout Re-Entry):
  Signal ticker : QQQ (adj_close vs running peak since last re-entry)
  Exit curve    : w(u) = 1 - u^2, u = (dd - 15%) / (30% - 15%)
    dd <= 15%   -> 100%
    15% ~ 30%   -> concave drop (slow at first, steep near -30%)
    dd >= 30%   -> 0%
    Monotonic   -> allowed weight = min(allowed_w, w(dd))  (NEVER increases during rebound)
  Re-entry      : 30-week (150 trading days) high breakout -> reset peak = current price & allowed_w = 100%
  Deadband      : 10%p trim deadband (evaluated client-side in PWA against current holdings)
  Execution     : TQQQ (default) or QLD + 외화수시RP (USD) cash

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
EXEC_TICKERS: tuple[str, ...] = ("TQQQ", "QLD")
DEFAULT_EXEC_TICKER = "TQQQ"
DD_START = 0.15
DD_END = 0.30
CURVE_POWER = 2.0
BREAKOUT_WEEKS = 30
BREAKOUT_DAYS = BREAKOUT_WEEKS * 5  # 150 trading days
DEFAULT_TRIM_DEADBAND_PCT = 10.0
DEFAULT_FEE_RATE = 0.0007
DEFAULT_OUT_DIR = ROOT_DIR / "docs" / "ratchet"
DEFAULT_HISTORY_DAYS = 900
DEFAULT_RECENT_DAYS = 30


def compute_concave_weight(
    dd: float,
    d0: float = DD_START,
    d1: float = DD_END,
    power: float = CURVE_POWER,
) -> float:
    """Return allowed risky weight in [0.0, 1.0] for a non-negative drawdown `dd`."""
    if not math.isfinite(dd):
        raise ValueError(f"Non-finite drawdown: {dd}")
    if not (0.0 <= d0 < d1 < 1.0):
        raise ValueError(f"Invalid drawdown bounds: {(d0, d1)}")
    if power <= 0.0:
        raise ValueError(f"Curve power must be positive: {power}")
    if dd <= d0:
        return 1.0
    if dd >= d1:
        return 0.0
    u = (dd - d0) / (d1 - d0)
    return max(0.0, min(1.0, 1.0 - (u ** power)))


def _round_clean(value: float, digits: int = 4) -> float:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite numeric value: {value}")
    return round(float(value), digits)


def compute_trigger_table(
    qqq_close: float,
    qqq_adj_close: float,
    peak_adj: float,
    breakout_150d_adj: float,
    d0: float = DD_START,
    d1: float = DD_END,
    power: float = CURVE_POWER,
) -> list[dict[str, object]]:
    """Build trigger price table scaled to nominal QQQ close price."""
    if qqq_close <= 0.0 or qqq_adj_close <= 0.0 or peak_adj <= 0.0:
        raise ValueError("Prices and peak must be positive.")
    adj_ratio = qqq_close / qqq_adj_close

    def dd_for_weight(w_target: float) -> float:
        if w_target >= 1.0:
            return d0
        if w_target <= 0.0:
            return d1
        u = (1.0 - w_target) ** (1.0 / power)
        return d0 + (d1 - d0) * u

    rows: list[dict[str, object]] = []
    # Re-entry row first
    re_px = breakout_150d_adj * adj_ratio
    rows.append(
        {
            "key": "breakout",
            "label": "30주 신고가 재진입",
            "target_pct": 100.0,
            "dd_pct": None,
            "trigger_price": _round_clean(re_px, 2),
            "pct_diff": _round_clean((re_px / qqq_close - 1.0) * 100.0, 2),
        }
    )

    specs = (
        ("dd_start", "감축 시작 (-15%)", 1.0),
        ("dd_90", "첫 10% 감축", 0.90),
        ("dd_75", "75% 지점", 0.75),
        ("dd_50", "50% 지점", 0.50),
        ("dd_end", "전량 탈출 (-30%)", 0.0),
    )
    for key, label, wt in specs:
        dd_val = dd_for_weight(wt)
        px = peak_adj * (1.0 - dd_val) * adj_ratio
        if key == "dd_90":
            label = f"첫 10% 감축 (-{dd_val * 100:.1f}%)"
        elif key == "dd_75":
            label = f"75% 지점 (-{dd_val * 100:.1f}%)"
        elif key == "dd_50":
            label = f"50% 지점 (-{dd_val * 100:.1f}%)"
        rows.append(
            {
                "key": key,
                "label": label,
                "target_pct": _round_clean(wt * 100.0, 1),
                "dd_pct": _round_clean(-dd_val * 100.0, 2),
                "trigger_price": _round_clean(px, 2),
                "pct_diff": _round_clean((px / qqq_close - 1.0) * 100.0, 2),
            }
        )
    return rows


def classify_state(allowed_w: float, is_reentry_today: bool) -> dict[str, str]:
    """Classify current ratchet state for UI badge display."""
    if is_reentry_today:
        return {"code": "reentry_today", "label": "30주 신고가 재진입 (100%)", "level": "reentry"}
    if allowed_w >= 1.0 - 1e-9:
        return {"code": "full_bull", "label": "정상 보유 구간 (100%)", "level": "bull"}
    if allowed_w <= 1e-9:
        return {"code": "full_cash", "label": "전량 탈출 · 현금 대기 (0%)", "level": "danger"}
    return {"code": "ratchet_trim", "label": "라쳇 감축 구간 (추매 금지)", "level": "warning"}


def compute_ratchet_payload(
    qqq_bars: Sequence[ds.PriceBar],
    tqqq_bars: Sequence[ds.PriceBar],
    qld_bars: Sequence[ds.PriceBar],
    data_sources: dict[str, str],
    d0: float = DD_START,
    d1: float = DD_END,
    power: float = CURVE_POWER,
    breakout_weeks: int = BREAKOUT_WEEKS,
    history_days: int = DEFAULT_HISTORY_DAYS,
    recent_days: int = DEFAULT_RECENT_DAYS,
) -> dict[str, object]:
    """Run exact monotonic concave ratchet state machine and build PWA JSON payload."""
    win = int(round(breakout_weeks * 5))
    if len(qqq_bars) < win + 2:
        raise ValueError(f"Need at least {win + 2} {SIGNAL_TICKER} bars, got {len(qqq_bars)}.")
    if not tqqq_bars or not qld_bars:
        raise ValueError("Execution ticker bars (TQQQ, QLD) must not be empty.")

    qqq_sorted = sorted({b.date: b for b in qqq_bars}.values(), key=lambda b: b.date)
    tqqq_by_date = {b.date: b for b in tqqq_bars}
    qld_by_date = {b.date: b for b in qld_bars}

    adj_list = [b.adj_close for b in qqq_sorted]

    allowed_w = 1.0
    peak_adj = adj_list[0]
    peak_date = qqq_sorted[0].date.isoformat()
    ep_start: str | None = None
    ep_peak_date: str | None = None
    max_dd_ep = 0.0
    min_w_ep = 1.0

    episodes: list[dict[str, object]] = []
    computed: list[dict[str, object]] = []

    for i, bar in enumerate(qqq_sorted):
        p = bar.adj_close
        d_str = bar.date.isoformat()
        lo_idx = max(0, i - win)
        prev_hi = max(adj_list[lo_idx:i]) if i > lo_idx else p
        reentry_today = False

        if allowed_w >= 1.0 - 1e-12:
            if p > peak_adj:
                peak_adj = p
                peak_date = d_str
            dd = max(0.0, 1.0 - p / peak_adj) if peak_adj > 0 else 0.0
            w_curve = compute_concave_weight(dd, d0, d1, power)
            if w_curve < 1.0 - 1e-9:
                allowed_w = w_curve
                ep_start = d_str
                ep_peak_date = peak_date
                max_dd_ep = dd
                min_w_ep = w_curve
        else:
            if i >= win and p >= prev_hi:
                # Complete drawdown episode and reset peak & allowed weight to 100%
                episodes.append(
                    {
                        "status": "closed",
                        "peak_date": ep_peak_date or peak_date,
                        "start_date": ep_start or d_str,
                        "end_date": d_str,
                        "max_dd_pct": _round_clean(-max_dd_ep * 100.0, 2),
                        "min_weight_pct": _round_clean(min_w_ep * 100.0, 1),
                    }
                )
                allowed_w = 1.0
                peak_adj = p
                peak_date = d_str
                ep_start = None
                ep_peak_date = None
                max_dd_ep = 0.0
                min_w_ep = 1.0
                dd = 0.0
                w_curve = 1.0
                reentry_today = True
            else:
                dd = max(0.0, 1.0 - p / peak_adj) if peak_adj > 0 else 0.0
                max_dd_ep = max(max_dd_ep, dd)
                w_curve = compute_concave_weight(dd, d0, d1, power)
                # Strictly monotonic ratchet: NEVER increase allowed_w before breakout
                if w_curve < allowed_w:
                    allowed_w = w_curve
                min_w_ep = min(min_w_ep, allowed_w)

        t_bar = tqqq_by_date.get(bar.date)
        q_bar = qld_by_date.get(bar.date)
        if t_bar is None or q_bar is None:
            continue

        state = classify_state(allowed_w, reentry_today)
        adj_ratio = bar.close / p if p > 0 else 1.0
        computed.append(
            {
                "date": d_str,
                "qqq_close": bar.close,
                "qqq_adj_close": p,
                "peak_adj": peak_adj,
                "peak_qqq": peak_adj * adj_ratio,
                "peak_date": peak_date,
                "breakout_adj": prev_hi,
                "breakout_qqq": prev_hi * adj_ratio,
                "dd_pct": -dd * 100.0,
                "max_dd_ep_pct": -max_dd_ep * 100.0,
                "curve_weight_pct": w_curve * 100.0,
                "ratchet_weight_pct": allowed_w * 100.0,
                "reentry_today": reentry_today,
                "tqqq_close": t_bar.close,
                "qld_close": q_bar.close,
                "state_code": state["code"],
                "state_label": state["label"],
                "state_level": state["level"],
            }
        )

    if len(computed) < 2:
        raise ValueError("Insufficient overlapping dates across QQQ, TQQQ, and QLD.")

    if ep_start is not None:
        episodes.append(
            {
                "status": "open",
                "peak_date": ep_peak_date or peak_date,
                "start_date": ep_start,
                "end_date": None,
                "max_dd_pct": _round_clean(-max_dd_ep * 100.0, 2),
                "min_weight_pct": _round_clean(min_w_ep * 100.0, 1),
            }
        )

    cur = computed[-1]
    prev = computed[-2]
    streak_days = 0
    for row in reversed(computed):
        if row["state_code"] == cur["state_code"]:
            streak_days += 1
        else:
            break

    qqq_1d_pct = (float(cur["qqq_adj_close"]) / float(prev["qqq_adj_close"]) - 1.0) * 100.0
    tqqq_1d_pct = (float(cur["tqqq_close"]) / float(prev["tqqq_close"]) - 1.0) * 100.0
    qld_1d_pct = (float(cur["qld_close"]) / float(prev["qld_close"]) - 1.0) * 100.0

    triggers = compute_trigger_table(
        qqq_close=float(cur["qqq_close"]),
        qqq_adj_close=float(cur["qqq_adj_close"]),
        peak_adj=float(cur["peak_adj"]),
        breakout_150d_adj=float(cur["breakout_adj"]),
        d0=d0,
        d1=d1,
        power=power,
    )

    breakout_pct_diff = (float(cur["breakout_adj"]) / float(cur["qqq_adj_close"]) - 1.0) * 100.0
    hist = computed[-history_days:] if history_days > 0 else computed
    recent_slice = computed[-recent_days:] if recent_days > 0 else computed

    recent_rows: list[dict[str, object]] = []
    for idx in range(len(recent_slice) - 1, -1, -1):
        row = recent_slice[idx]
        recent_rows.append(
            {
                "date": str(row["date"]),
                "qqq_close": _round_clean(float(row["qqq_close"]), 2),
                "peak_qqq": _round_clean(float(row["peak_qqq"]), 2),
                "dd_pct": _round_clean(float(row["dd_pct"]), 2),
                "ratchet_weight_pct": _round_clean(float(row["ratchet_weight_pct"]), 1),
                "curve_weight_pct": _round_clean(float(row["curve_weight_pct"]), 1),
                "tqqq_close": _round_clean(float(row["tqqq_close"]), 2),
                "qld_close": _round_clean(float(row["qld_close"]), 2),
                "state_code": str(row["state_code"]),
            }
        )

    now_utc = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    return {
        "meta": {
            "strategy": "Ratchet 15-30/30",
            "signal_ticker": SIGNAL_TICKER,
            "exec_tickers": list(EXEC_TICKERS),
            "default_exec_ticker": DEFAULT_EXEC_TICKER,
            "cash_label": "외화수시RP (USD)",
            "dd_start_pct": _round_clean(d0 * 100.0, 1),
            "dd_end_pct": _round_clean(d1 * 100.0, 1),
            "curve_power": power,
            "breakout_weeks": breakout_weeks,
            "breakout_days": win,
            "default_trim_deadband_pct": DEFAULT_TRIM_DEADBAND_PCT,
            "default_fee_rate": DEFAULT_FEE_RATE,
            "price_basis": "QQQ Adj Close (고점·낙폭·30주 신고가) · TQQQ/QLD Close (체결·평가)",
            "data_sources": dict(data_sources),
            "generated_at_utc": now_utc,
            "history_start": str(qqq_sorted[0].date.isoformat()),
            "total_points": len(computed),
        },
        "snapshot": {
            "date": str(cur["date"]),
            "prev_date": str(prev["date"]),
            "qqq_close": _round_clean(float(cur["qqq_close"]), 2),
            "qqq_adj_close": _round_clean(float(cur["qqq_adj_close"]), 2),
            "qqq_1d_pct": _round_clean(qqq_1d_pct, 2),
            "peak_qqq": _round_clean(float(cur["peak_qqq"]), 2),
            "peak_date": str(cur["peak_date"]),
            "dd_pct": _round_clean(float(cur["dd_pct"]), 2),
            "max_dd_ep_pct": _round_clean(float(cur["max_dd_ep_pct"]), 2),
            "breakout_qqq": _round_clean(float(cur["breakout_qqq"]), 2),
            "breakout_pct_diff": _round_clean(breakout_pct_diff, 2),
            "curve_weight_pct": _round_clean(float(cur["curve_weight_pct"]), 1),
            "ratchet_weight_pct": _round_clean(float(cur["ratchet_weight_pct"]), 1),
            "prev_ratchet_weight_pct": _round_clean(float(prev["ratchet_weight_pct"]), 1),
            "is_reentry_today": bool(cur["reentry_today"]),
            "tqqq_close": _round_clean(float(cur["tqqq_close"]), 2),
            "tqqq_1d_pct": _round_clean(tqqq_1d_pct, 2),
            "qld_close": _round_clean(float(cur["qld_close"]), 2),
            "qld_1d_pct": _round_clean(qld_1d_pct, 2),
            "state": {
                "code": str(cur["state_code"]),
                "label": str(cur["state_label"]),
                "level": str(cur["state_level"]),
            },
            "streak_days": streak_days,
            "triggers": triggers,
        },
        "series": {
            "dates": [str(r["date"]) for r in hist],
            "qqq": [_round_clean(float(r["qqq_close"]), 2) for r in hist],
            "peak_qqq": [_round_clean(float(r["peak_qqq"]), 2) for r in hist],
            "breakout_150d": [_round_clean(float(r["breakout_qqq"]), 2) for r in hist],
            "dd_pct": [_round_clean(float(r["dd_pct"]), 2) for r in hist],
            "ratchet_weight_pct": [_round_clean(float(r["ratchet_weight_pct"]), 1) for r in hist],
            "curve_weight_pct": [_round_clean(float(r["curve_weight_pct"]), 1) for r in hist],
            "tqqq": [_round_clean(float(r["tqqq_close"]), 2) for r in hist],
            "qld": [_round_clean(float(r["qld_close"]), 2) for r in hist],
        },
        "episodes": list(reversed(episodes)),
        "recent_rows": recent_rows,
    }


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _signed_rounded_rect_dist(x: float, y: float, cx: float, cy: float, hw: float, hh: float, r: float) -> float:
    dx = max(abs(x - cx) - (hw - r), 0.0)
    dy = max(abs(y - cy) - (hh - r), 0.0)
    outside = math.hypot(dx, dy)
    inside = min(max(abs(x - cx) - (hw - r), abs(y - cy) - (hh - r)), 0.0)
    return outside + inside - r


def generate_ratchet_png_icon(path: Path, size: int = 192) -> None:
    """Generate a crisp midnight-indigo concave-curve + breakout PNG icon using stdlib."""
    if size < 16:
        raise ValueError(f"Icon size too small: {size}")
    path.parent.mkdir(parents=True, exist_ok=True)

    bg_outer = (12, 15, 29)     # #0c0f1d
    bg_card = (22, 27, 51)      # #161b33
    border = (62, 72, 122)      # #3e487a
    area_fill = (129, 140, 248) # #818cf8
    curve_col = (165, 180, 252) # #a5b4fc
    arrow_col = (34, 211, 238)  # #22d3ee

    def blend(base: tuple[int, int, int], top: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
        a = max(0.0, min(1.0, alpha))
        return (
            int(round(base[0] * (1.0 - a) + top[0] * a)),
            int(round(base[1] * (1.0 - a) + top[1] * a)),
            int(round(base[2] * (1.0 - a) + top[2] * a)),
        )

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

    # Concave curve from (0.16, 0.30) -> (0.64, 0.72) following y = 0.30 + 0.42 * u^2
    curve_pts = []
    for k in range(25):
        u = k / 24.0
        curve_pts.append((0.16 + 0.48 * u, 0.30 + 0.42 * (u * u)))

    # Breakout vertical arrow on the right side
    arrow_segs = [
        ((0.64, 0.72), (0.78, 0.72)),
        ((0.78, 0.72), (0.78, 0.28)),
        ((0.70, 0.39), (0.78, 0.28)),
        ((0.86, 0.39), (0.78, 0.28)),
    ]

    rows = bytearray()
    for y in range(size):
        rows.append(0)
        ny = (y + 0.5) / size
        for x in range(size):
            nx = (x + 0.5) / size
            col = bg_outer
            card_d = _signed_rounded_rect_dist(nx, ny, 0.5, 0.5, 0.44, 0.44, 0.16)
            if card_d <= 0.0:
                col = bg_card
                if card_d > -0.018:
                    col = blend(col, border, 0.85)
                # Subtle guide lines
                if (abs(ny - 0.30) < 0.005 or abs(ny - 0.72) < 0.005) and 0.12 <= nx <= 0.88:
                    col = blend(col, border, 0.45)
                # Shaded area under concave curve
                if 0.16 <= nx <= 0.64:
                    u = (nx - 0.16) / 0.48
                    cy = 0.30 + 0.42 * (u * u)
                    if cy <= ny <= 0.72:
                        grad = 0.26 * (1.0 - (ny - 0.30) / 0.48)
                        col = blend(col, area_fill, max(0.06, grad))
                # Concave curve stroke
                d_curve = min(
                    seg_dist(nx, ny, curve_pts[i][0], curve_pts[i][1], curve_pts[i + 1][0], curve_pts[i + 1][1])
                    for i in range(len(curve_pts) - 1)
                )
                if d_curve < 0.032:
                    a = max(0.0, min(1.0, (0.032 - d_curve) / 0.012))
                    col = blend(col, curve_col, a)
                # Breakout cyan arrow
                d_arrow = min(seg_dist(nx, ny, a[0], a[1], b[0], b[1]) for a, b in arrow_segs)
                if d_arrow < 0.052:
                    glow = max(0.0, 1.0 - d_arrow / 0.052) ** 2 * 0.24
                    col = blend(col, arrow_col, glow)
                if d_arrow < 0.028:
                    a = max(0.0, min(1.0, (0.028 - d_arrow) / 0.012))
                    col = blend(col, arrow_col, a)
                # Active highlight dot near -19.7% bend
                d_dot = math.hypot(nx - 0.40, ny - 0.405)
                if d_dot < 0.052:
                    a = max(0.0, min(1.0, (0.052 - d_dot) / 0.014))
                    col = blend(col, (238, 242, 255), a)
            rows.extend(col)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=6)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")
    path.write_bytes(png)


def maybe_send_telegram(payload: dict[str, object], only_if_new_us_day: bool = False) -> bool:
    """Send concise Korean Telegram alert for Ratchet 15-30/30 if configured."""
    token = (
        os.environ.get("RATCHET_TELEGRAM_BOT_TOKEN", "").strip()
        or os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    )
    chat_id = (
        os.environ.get("RATCHET_TELEGRAM_CHAT_ID", "").strip()
        or os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    )
    if not token or not chat_id:
        return False

    snap = payload["snapshot"]
    assert isinstance(snap, dict)
    sig_date_str = str(snap["date"])

    if only_if_new_us_day:
        sig_date = dt.date.fromisoformat(sig_date_str)
        us_now = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=5)
        age_days = (us_now.date() - sig_date).days
        if age_days > 1:
            print(f"[Telegram/Ratchet] Skip alert: signal {sig_date_str} is {age_days}d old.")
            return False

    state = snap["state"]
    assert isinstance(state, dict)
    pwa_url = os.environ.get("RATCHET_PWA_URL", "").strip()
    lines = [
        f"<b>[Ratchet 15-30/30] {sig_date_str} 신호</b>",
        f"QQQ: ${snap['qqq_close']:.2f} ({snap['qqq_1d_pct']:+.2f}%) | 기준 고점: ${snap['peak_qqq']:.2f} ({snap['peak_date']})",
        f"현재 낙폭: <b>{snap['dd_pct']:.2f}%</b> (사이클 최악 {snap['max_dd_ep_pct']:.2f}%)",
        f"라쳇 허용 비중: <b>{snap['ratchet_weight_pct']:.1f}%</b> · {state['label']}",
        f"30주 신고가 재진입: ${snap['breakout_qqq']:.2f} ({snap['breakout_pct_diff']:+.2f}%)",
        f"TQQQ: ${snap['tqqq_close']:.2f} ({snap['tqqq_1d_pct']:+.2f}%) | QLD: ${snap['qld_close']:.2f} ({snap['qld_1d_pct']:+.2f}%)",
        "※ 감축 10% DB 판정 및 추매 금지 여부는 PWA에서 확인하세요.",
    ]
    if pwa_url:
        lines.append(f'<a href="{pwa_url}">Ratchet PWA 열기</a>')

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
                print(f"[Telegram/Ratchet] Sent alert for {sig_date_str}.")
            return ok
    except urllib.error.URLError as exc:
        print(f"[Telegram/Ratchet] Alert failed: {exc}", file=sys.stderr)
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
        SIGNAL_TICKER, data_dir=data_dir, range_str=range_str, refresh=refresh, offline=offline
    )
    tqqq_bars, tqqq_src = ds.prepare_ticker_data(
        "TQQQ", data_dir=data_dir, range_str=range_str, refresh=refresh, offline=offline
    )
    qld_bars, qld_src = ds.prepare_ticker_data(
        "QLD", data_dir=data_dir, range_str=range_str, refresh=refresh, offline=offline
    )
    payload = compute_ratchet_payload(
        qqq_bars,
        tqqq_bars,
        qld_bars,
        data_sources={SIGNAL_TICKER: qqq_src, "TQQQ": tqqq_src, "QLD": qld_src},
    )

    sig_path = out_dir / "data" / "signal.json"
    sig_path.parent.mkdir(parents=True, exist_ok=True)
    sig_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if ensure_icons:
        generate_ratchet_png_icon(out_dir / "icon-192.png", 192)
        generate_ratchet_png_icon(out_dir / "icon-512.png", 512)

    if notify_telegram:
        maybe_send_telegram(payload, only_if_new_us_day=only_if_today)

    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Ratchet 15-30/30 (10% DB) signal JSON & PWA icons."
    )
    parser.add_argument("--data-dir", type=Path, default=ds.DEFAULT_DATA_DIR, help="CSV cache directory.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="PWA output directory.")
    parser.add_argument("--range", dest="range_str", default="5y", help="Yahoo fetch range (default: 5y).")
    parser.add_argument("--refresh", action="store_true", help="Force refresh from Yahoo/Stooq.")
    parser.add_argument("--offline", action="store_true", help="Use local cached CSV files only.")
    parser.add_argument("--ensure-icons", action="store_true", help="Generate icon-192.png and icon-512.png.")
    parser.add_argument("--notify-telegram", action="store_true", help="Send Telegram alert if env vars exist.")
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
    state = snap["state"]
    assert isinstance(state, dict)
    print(f"=== Ratchet 15-30/30 PWA 데이터 생성 완료 ({snap['date']}) ===")
    print(
        f"QQQ: ${snap['qqq_close']:.2f} ({snap['qqq_1d_pct']:+.2f}%) | "
        f"기준 고점: ${snap['peak_qqq']:.2f} ({snap['peak_date']}) | "
        f"낙폭: {snap['dd_pct']:.2f}% (사이클 최악 {snap['max_dd_ep_pct']:.2f}%)"
    )
    print(
        f"라쳇 허용 비중: {snap['ratchet_weight_pct']:.1f}% [{state['label']}, {snap['streak_days']}일째] | "
        f"30주 신고가: ${snap['breakout_qqq']:.2f} ({snap['breakout_pct_diff']:+.2f}%)"
    )
    print(
        f"TQQQ: ${snap['tqqq_close']:.2f} ({snap['tqqq_1d_pct']:+.2f}%) | "
        f"QLD: ${snap['qld_close']:.2f} ({snap['qld_1d_pct']:+.2f}%)"
    )
    print(f"출력 파일: {args.out_dir / 'data' / 'signal.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
