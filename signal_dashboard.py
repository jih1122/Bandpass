"""Interactive Robust Z-Score & argmin signal dashboard generator.

One-click pipeline:
  1. Automatically downloads/refreshes daily Adj Close history (via Yahoo Finance,
     with Stooq CSV fallback and local ./data/ cache).
  2. Computes rolling MA60/MA200 disparity and 3-year Robust Z-Score history
     for every common trading day.
  3. Identifies min(Z), overheating caution zone (+0.5 ~ +1.0), and every
     argmin crossover point.
  4. Writes a 100% self-contained offline-ready HTML dashboard
     (output/signal_dashboard.html) and opens it in the default web browser.

Uses only the Python standard library (zero external dependencies).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import webbrowser
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import disparity_softmax as ds

DEFAULT_SIGNAL_TICKERS: tuple[str, ...] = ("QQQ", "BRK.B")
DEFAULT_SHORT_MA = 50
DEFAULT_LONG_MA = 200
DEFAULT_START_DATE = dt.date(2010, 1, 1)
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "output" / "signal_dashboard.html"
OVERHEAT_LOW = 0.5
OVERHEAT_HIGH = 1.0
HYSTERESIS_REF = 0.30
DEFAULT_CORE_FRAC = 0.50
DEFAULT_DISP_BUFFER = 0.01  # ±1.0% Golden/Death Cross hysteresis buffer
CASH_TICKER = "BIL"


def classify_overheat(min_z: float, low: float = OVERHEAT_LOW, high: float = OVERHEAT_HIGH) -> dict[str, str]:
    """Classify current market overheating state from min(Robust Z)."""
    if min_z > high:
        return {
            "level": "danger",
            "badge": "과열 경고",
            "message": f"min(Z)가 +{high:g}을 상회합니다. 시장 전반 과열 가능성이 높으므로 현금 비중·차익실현 점검을 권장합니다.",
        }
    if min_z >= low:
        return {
            "level": "caution",
            "badge": "과열 주의",
            "message": f"min(Z)가 +{low:g} ~ +{high:g} 참고 구간에 진입했습니다. 신규 비중 확대 전 과열 여부를 점검하세요.",
        }
    return {
        "level": "normal",
        "badge": "정상 / 기회 구간",
        "message": f"min(Z)가 +{low:g} 미만입니다. 과열 참고 구간 아래로 정상적인 역추세 배분 구간입니다.",
    }


def _compute_history_from_aligned(
    tickers: tuple[str, ...],
    common_dates: list[dt.date],
    bars_by_ticker: dict[str, dict[dt.date, ds.PriceBar]],
    sources: dict[str, str],
    short_window: int = DEFAULT_SHORT_MA,
    long_window: int = DEFAULT_LONG_MA,
    lookback_years: int = ds.LOOKBACK_YEARS,
    lookback_days: int | None = None,
    price_column: str = "adj_close",
    overheat_low: float = OVERHEAT_LOW,
    overheat_high: float = OVERHEAT_HIGH,
    core_frac: float = DEFAULT_CORE_FRAC,
    disp_buffer: float = DEFAULT_DISP_BUFFER,
    hysteresis: float = HYSTERESIS_REF,
) -> dict[str, object]:
    """Compute aligned daily disparity, 3Y Robust Z history, min(Z), crossovers, and V2 signals."""
    disp_series: dict[str, list[ds.DisparityPoint]] = {}
    for t in tickers:
        aligned = [bars_by_ticker[t][d] for d in common_dates]
        disp_series[t] = ds.compute_disparity_series(
            aligned,
            short_window=short_window,
            long_window=long_window,
            price_column=price_column,
        )

    disp_dates = [pt.date for pt in disp_series[tickers[0]]]
    disp_vals = {t: [pt.disparity for pt in disp_series[t]] for t in tickers}

    if lookback_days is not None:
        if len(disp_dates) < lookback_days:
            raise ValueError(
                f"Need at least {lookback_days} disparity points, got {len(disp_dates)}."
            )
        first_valid_pos = lookback_days - 1
    else:
        first_disp_date = disp_dates[0]
        first_valid_pos = -1
        for pos, d in enumerate(disp_dates):
            if ds.subtract_years(d, lookback_years) >= first_disp_date:
                first_valid_pos = pos
                break
        if first_valid_pos < 0:
            raise ValueError(
                f"Insufficient history for a full {lookback_years}-year Robust Z-Score lookback."
            )

    dates_out: list[str] = []
    z_hist: dict[str, list[float]] = {t: [] for t in tickers}
    d_hist: dict[str, list[float]] = {t: [] for t in tickers}
    min_z_list: list[float] = []
    argmin_list: list[str] = []
    crossovers: list[dict[str, object]] = []

    # V2 stateful tracking (Core + Regime-Gated Contrarian Tactical)
    regime_hist: dict[str, list[str]] = {t: [] for t in tickers}
    v2_weights_hist: dict[str, list[float]] = {t: [] for t in (*tickers, CASH_TICKER)}
    v2_tactical_list: list[str] = []
    v2_transitions: list[dict[str, object]] = []
    regime_state: dict[str, str] = {}
    prev_tactical: str | None = None
    last_v2_switch_idx = 0
    core_each = core_frac / len(tickers)
    tact_frac = 1.0 - core_frac

    start_pos = 0
    prev_winner: str | None = None
    last_switch_idx = 0
    last_med: dict[str, float] = {}
    last_mad: dict[str, float] = {}

    for pos in range(first_valid_pos, len(disp_dates)):
        cur_date = disp_dates[pos]
        if lookback_days is not None:
            start_pos = pos - lookback_days + 1
        else:
            cutoff = ds.subtract_years(cur_date, lookback_years)
            while start_pos < pos and disp_dates[start_pos] < cutoff:
                start_pos += 1

        day_z: dict[str, float] = {}
        day_disp: dict[str, float] = {}
        for t in tickers:
            window = disp_vals[t][start_pos : pos + 1]
            target = disp_vals[t][pos]
            med, mad, rz = ds.compute_robust_z_score(window, target)
            day_z[t] = rz
            day_disp[t] = target
            z_hist[t].append(round(rz, 4))
            d_hist[t].append(round(target * 100.0, 4))
            if pos == len(disp_dates) - 1:
                last_med[t] = med
                last_mad[t] = mad

            # Update Golden/Death Cross regime with ±disp_buffer hysteresis
            if t not in regime_state:
                regime_state[t] = "bull" if target >= 0.0 else "bear"
            elif regime_state[t] == "bull" and target < -disp_buffer:
                regime_state[t] = "bear"
            elif regime_state[t] == "bear" and target > disp_buffer:
                regime_state[t] = "bull"
            regime_hist[t].append(regime_state[t])

        ranked = sorted(day_z.items(), key=lambda kv: kv[1])
        winner, min_val = ranked[0]
        runner_up, runner_val = ranked[1] if len(ranked) > 1 else (winner, min_val)

        out_idx = len(dates_out)
        dates_out.append(cur_date.isoformat())
        min_z_list.append(round(min_val, 4))
        argmin_list.append(winner)

        if prev_winner is not None and winner != prev_winner:
            if crossovers:
                crossovers[-1]["duration_days"] = out_idx - int(crossovers[-1]["_idx"])
            crossovers.append(
                {
                    "_idx": out_idx,
                    "date": cur_date.isoformat(),
                    "from_ticker": prev_winner,
                    "to_ticker": winner,
                    "min_z": round(min_val, 3),
                    "runner_up": runner_up,
                    "gap": round(runner_val - min_val, 3),
                    "z_scores": {t: round(day_z[t], 3) for t in tickers},
                    "duration_days": None,
                }
            )
            last_switch_idx = out_idx
        prev_winner = winner

        # V2 tactical decision
        healthy = [t for t in tickers if regime_state[t] == "bull"]
        if not healthy:
            tact_pick = CASH_TICKER
        elif len(healthy) == 1:
            tact_pick = healthy[0]
        else:
            cand = min(healthy, key=lambda t: day_z[t])
            if (
                prev_tactical in healthy
                and cand != prev_tactical
                and day_z[cand] >= day_z[prev_tactical] - hysteresis
            ):
                tact_pick = prev_tactical
            else:
                tact_pick = cand

        day_w = {t: round(core_each * 100.0, 2) for t in tickers}
        day_w[CASH_TICKER] = 0.0
        day_w[tact_pick] = round(day_w[tact_pick] + tact_frac * 100.0, 2)
        for k in (*tickers, CASH_TICKER):
            v2_weights_hist[k].append(day_w[k])
        v2_tactical_list.append(tact_pick)

        if prev_tactical is not None and tact_pick != prev_tactical:
            if v2_transitions:
                v2_transitions[-1]["duration_days"] = out_idx - int(v2_transitions[-1]["_idx"])
            if tact_pick == CASH_TICKER:
                reason = "시스템 위기 (BIL 대피)"
            elif prev_tactical == CASH_TICKER:
                reason = "골든크로스 복귀"
            elif regime_state.get(prev_tactical) == "bear":
                reason = "데드크로스 방어"
            else:
                reason = "argmin 교차"
            v2_transitions.append(
                {
                    "_idx": out_idx,
                    "date": cur_date.isoformat(),
                    "from_tactical": prev_tactical,
                    "to_tactical": tact_pick,
                    "reason": reason,
                    "min_z": round(min_val, 3),
                    "weights": dict(day_w),
                    "z_scores": {t: round(day_z[t], 3) for t in tickers},
                    "duration_days": None,
                }
            )
            last_v2_switch_idx = out_idx
        prev_tactical = tact_pick

    if crossovers:
        crossovers[-1]["duration_days"] = (len(dates_out) - 1) - last_switch_idx
    for ev in crossovers:
        ev.pop("_idx", None)

    if v2_transitions:
        v2_transitions[-1]["duration_days"] = (len(dates_out) - 1) - last_v2_switch_idx
    for ev in v2_transitions:
        ev.pop("_idx", None)

    # Latest snapshot cards
    latest_date = disp_dates[-1].isoformat()
    latest_z_map = {t: z_hist[t][-1] for t in tickers}
    ranked_latest = sorted(latest_z_map.items(), key=lambda kv: kv[1])
    top_ticker, top_z = ranked_latest[0]
    second_ticker, second_z = ranked_latest[1] if len(ranked_latest) > 1 else (top_ticker, top_z)
    gap_top2 = second_z - top_z

    # Softmax reference weights (tau=1.0)
    sw = ds.compute_inverse_softmax([latest_z_map[t] for t in tickers], temperature=1.0)
    sw_map = dict(zip(tickers, sw))

    # Latest V2 snapshot
    latest_v2_weights = {k: v2_weights_hist[k][-1] for k in (*tickers, CASH_TICKER)}
    latest_tactical = v2_tactical_list[-1]
    latest_regimes = {t: regime_hist[t][-1] for t in tickers}
    healthy_now = [t for t in tickers if latest_regimes[t] == "bull"]
    bear_now = [t for t in tickers if latest_regimes[t] == "bear"]
    if not healthy_now:
        v2_level = "danger"
        v2_status = "시스템 위기 (BIL 대피)"
        v2_reason = f"모든 종목이 데드크로스(이격률 < -{disp_buffer*100:g}%) 구간입니다. 전술 {tact_frac*100:g}%를 {CASH_TICKER}로 방어합니다."
    elif bear_now:
        v2_level = "caution"
        v2_status = "데드크로스 방어 모드"
        overridden = " (순수 argmin 무시)" if top_ticker in bear_now else ""
        v2_reason = f"{', '.join(bear_now)} 데드크로스 레짐 감지 → 전술 {tact_frac*100:g}%를 건강한 {latest_tactical}에 배정{overridden}."
    else:
        v2_level = "normal"
        v2_status = "정상 역추세 배분"
        v2_reason = f"모든 종목 상승 레짐 유지. 전술 {tact_frac*100:g}%를 {latest_tactical}에 배정 (히스테리시스 δ={hysteresis:g})."

    v2_streak = 0
    for tp in reversed(v2_tactical_list):
        if tp == latest_tactical:
            v2_streak += 1
        else:
            break

    cards: list[dict[str, object]] = []
    rank_by_ticker = {t: i + 1 for i, (t, _) in enumerate(ranked_latest)}
    for t in tickers:
        pt = disp_series[t][-1]
        cards.append(
            {
                "ticker": t,
                "rank": rank_by_ticker[t],
                "price": round(pt.price, 2),
                "ma60": round(pt.ma_short, 2),
                "ma200": round(pt.ma_long, 2),
                "disparity_pct": round(pt.disparity * 100.0, 2),
                "median_pct": round(last_med[t] * 100.0, 2),
                "mad_pct": round(last_mad[t] * 100.0, 2),
                "robust_z": round(latest_z_map[t], 3),
                "softmax_tau1_pct": round(sw_map[t] * 100.0, 1),
                "v2_weight_pct": latest_v2_weights[t],
                "regime": latest_regimes[t],
                "source": sources.get(t, "cache"),
            }
        )
    cards.sort(key=lambda c: int(c["rank"]))

    # Current streak length in trading days
    streak_days = 0
    for winner in reversed(argmin_list):
        if winner == top_ticker:
            streak_days += 1
        else:
            break

    # Share of historical days in each argmin regime and overheat zone
    total_days = len(argmin_list)
    regime_pct = {t: round(argmin_list.count(t) / total_days * 100.0, 1) for t in tickers}
    overheat_days = sum(1 for v in min_z_list if v >= overheat_low)
    overheat_pct = round(overheat_days / total_days * 100.0, 1)

    return {
        "meta": {
            "tickers": list(tickers),
            "as_of": latest_date,
            "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "start_date": dates_out[0],
            "end_date": dates_out[-1],
            "trading_days": total_days,
            "lookback_label": f"최근 {lookback_days}거래일" if lookback_days else f"최근 {lookback_years}년",
            "short_ma": short_window,
            "long_ma": long_window,
            "price_column": price_column,
            "overheat_low": overheat_low,
            "overheat_high": overheat_high,
            "hysteresis_ref": HYSTERESIS_REF,
            "v2_rules": {
                "core_frac": core_frac,
                "disp_buffer_pct": round(disp_buffer * 100.0, 2),
                "hysteresis": hysteresis,
                "cash_ticker": CASH_TICKER,
            },
            "sources": sources,
        },
        "snapshot": {
            "winner": top_ticker,
            "min_z": round(top_z, 3),
            "runner_up": second_ticker,
            "runner_up_z": round(second_z, 3),
            "gap_top2": round(gap_top2, 3),
            "border_warning": bool(len(tickers) > 1 and gap_top2 < HYSTERESIS_REF),
            "streak_days": streak_days,
            "overheat": classify_overheat(top_z, overheat_low, overheat_high),
            "regime_pct": regime_pct,
            "overheat_history_pct": overheat_pct,
            "v2": {
                "weights": latest_v2_weights,
                "tactical_pick": latest_tactical,
                "regime_map": latest_regimes,
                "level": v2_level,
                "status_label": v2_status,
                "status_reason": v2_reason,
                "streak_days": v2_streak,
                "overrides_argmin": latest_tactical != top_ticker,
            },
            "cards": cards,
        },
        "series": {
            "dates": dates_out,
            "z": z_hist,
            "disparity_pct": d_hist,
            "min_z": min_z_list,
            "argmin": argmin_list,
            "regime": regime_hist,
            "v2_weights": v2_weights_hist,
            "v2_tactical": v2_tactical_list,
        },
        "crossovers": crossovers,
        "v2_transitions": v2_transitions,
    }


def build_dashboard_payload(
    tickers: Sequence[str] = DEFAULT_SIGNAL_TICKERS,
    data_dir: Path = ds.DEFAULT_DATA_DIR,
    start_date: dt.date = DEFAULT_START_DATE,
    short_window: int = DEFAULT_SHORT_MA,
    long_window: int = DEFAULT_LONG_MA,
    lookback_years: int = ds.LOOKBACK_YEARS,
    lookback_days: int | None = None,
    price_column: str = "adj_close",
    refresh: bool = False,
    offline: bool = False,
    max_age_hours: float = ds.CACHE_MAX_AGE_HOURS,
    overheat_low: float = OVERHEAT_LOW,
    overheat_high: float = OVERHEAT_HIGH,
) -> dict[str, object]:
    """Fetch/load prices for all tickers and build the full signal dashboard payload."""
    norm_tickers = tuple(dict.fromkeys(t.strip().upper() for t in tickers))
    if not norm_tickers:
        raise ValueError("At least one ticker is required.")

    bars_by_ticker: dict[str, dict[dt.date, ds.PriceBar]] = {}
    sources: dict[str, str] = {}
    for t in norm_tickers:
        bars, src = ds.prepare_ticker_data(
            ticker=t,
            data_dir=data_dir,
            start_date=start_date,
            refresh=refresh,
            offline=offline,
            max_age_hours=max_age_hours,
        )
        bars_by_ticker[t] = {b.date: b for b in bars}
        sources[t] = src

    common_dates = sorted(set.intersection(*(set(m.keys()) for m in bars_by_ticker.values())))
    if not common_dates:
        raise ValueError("No overlapping trading dates found across requested tickers.")

    return _compute_history_from_aligned(
        tickers=norm_tickers,
        common_dates=common_dates,
        bars_by_ticker=bars_by_ticker,
        sources=sources,
        short_window=short_window,
        long_window=long_window,
        lookback_years=lookback_years,
        lookback_days=lookback_days,
        price_column=price_column,
        overheat_low=overheat_low,
        overheat_high=overheat_high,
    )


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Robust Z-Score &amp; argmin 신호 계기판</title>
  <style>
    :root {
      --bg: #f4f6fa;
      --card: #ffffff;
      --card-subtle: #f8fafc;
      --border: #e2e8f0;
      --fg: #0f172a;
      --muted: #64748b;
      --primary: #2563eb;
      --primary-fg: #ffffff;
      --ok: #16a34a;
      --ok-bg: rgba(22, 163, 74, 0.10);
      --warn: #d97706;
      --warn-bg: rgba(217, 119, 6, 0.12);
      --danger: #dc2626;
      --danger-bg: rgba(220, 38, 38, 0.11);
      --band-overheat: rgba(217, 119, 6, 0.14);
      --grid: rgba(100, 116, 139, 0.18);
      --shadow: 0 1px 2px rgba(15, 23, 42, 0.05), 0 4px 12px rgba(15, 23, 42, 0.04);
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #0b1120;
        --card: #111827;
        --card-subtle: #0f172a;
        --border: #1f2937;
        --fg: #f1f5f9;
        --muted: #94a3b8;
        --primary: #60a5fa;
        --primary-fg: #0f172a;
        --ok: #4ade80;
        --ok-bg: rgba(74, 222, 128, 0.12);
        --warn: #fbbf24;
        --warn-bg: rgba(251, 191, 36, 0.14);
        --danger: #f87171;
        --danger-bg: rgba(248, 113, 113, 0.14);
        --band-overheat: rgba(251, 191, 36, 0.14);
        --grid: rgba(148, 163, 184, 0.16);
        --shadow: 0 2px 10px rgba(0, 0, 0, 0.35);
      }
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 20px 16px 40px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Malgun Gothic", "Apple SD Gothic Neo", sans-serif;
      background: var(--bg);
      color: var(--fg);
      line-height: 1.5;
    }
    .wrap { max-width: 1180px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }
    .tabular { font-variant-numeric: tabular-nums; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 12px;
      padding-bottom: 14px; border-bottom: 1px solid var(--border);
    }
    h1 { margin: 0; font-size: 22px; font-weight: 700; letter-spacing: -0.02em; }
    h2 { margin: 0; font-size: 15px; font-weight: 600; }
    .sub { color: var(--muted); font-size: 13px; margin-top: 4px; }
    .meta-pills { display: flex; flex-wrap: wrap; gap: 8px; font-size: 12px; }
    .pill {
      padding: 5px 10px; border-radius: 999px; background: var(--card);
      border: 1px solid var(--border); color: var(--muted);
    }
    .pill strong { color: var(--fg); }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 14px;
      padding: 16px 18px; box-shadow: var(--shadow);
    }
    .hero-grid {
      display: grid; grid-template-columns: 1.25fr 1fr 1fr; gap: 14px;
    }
    @media (max-width: 860px) { .hero-grid { grid-template-columns: 1fr; } }
    .hero-title { font-size: 12px; color: var(--muted); font-weight: 500; }
    .hero-main { display: flex; align-items: baseline; gap: 10px; margin-top: 6px; }
    .hero-ticker { font-size: 32px; font-weight: 800; letter-spacing: -0.02em; }
    .hero-z { font-size: 18px; font-weight: 600; color: var(--muted); }
    .badge {
      display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px;
      border-radius: 999px; font-size: 12px; font-weight: 600; margin-top: 6px;
    }
    .badge.normal { background: var(--ok-bg); color: var(--ok); }
    .badge.caution { background: var(--warn-bg); color: var(--warn); }
    .badge.danger { background: var(--danger-bg); color: var(--danger); }
    .gauge {
      position: relative; height: 10px; border-radius: 999px; margin: 12px 0 6px;
      background: linear-gradient(90deg, var(--ok-bg) 0%, var(--ok-bg) 58.3%, var(--warn-bg) 58.3%, var(--warn-bg) 66.7%, var(--danger-bg) 66.7%, var(--danger-bg) 100%);
      border: 1px solid var(--border);
    }
    .gauge-dot {
      position: absolute; top: 50%; width: 14px; height: 14px; border-radius: 50%;
      transform: translate(-50%, -50%); border: 2px solid var(--card); box-shadow: 0 1px 4px rgba(0,0,0,0.3);
    }
    .gauge-labels { display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); }
    .ticker-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px;
    }
    .t-card {
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 14px 16px; box-shadow: var(--shadow); transition: border-color 0.15s;
    }
    .t-card.winner { border-width: 2px; }
    .t-head { display: flex; justify-content: space-between; align-items: center; }
    .t-name { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 16px; }
    .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
    .rank-tag {
      font-size: 11px; padding: 2px 8px; border-radius: 999px;
      background: var(--card-subtle); border: 1px solid var(--border); color: var(--muted); font-weight: 600;
    }
    .t-z { font-size: 26px; font-weight: 700; margin: 8px 0 4px; }
    .t-stats {
      display: grid; grid-template-columns: 1fr 1fr; gap: 4px 10px;
      font-size: 12px; color: var(--muted); margin-top: 8px; padding-top: 8px;
      border-top: 1px solid var(--border);
    }
    .t-stats span strong { color: var(--fg); font-weight: 600; }
    .toolbar {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
      margin-bottom: 10px;
    }
    .btn-group { display: flex; flex-wrap: wrap; gap: 6px; }
    .ctrl-btn {
      font-size: 12px; padding: 5px 10px; border-radius: 8px; cursor: pointer;
      border: 1px solid var(--border); background: var(--card-subtle); color: var(--muted);
      transition: all 0.12s; display: inline-flex; align-items: center; gap: 6px;
    }
    .ctrl-btn:hover { color: var(--fg); }
    .ctrl-btn[data-active="true"] {
      background: var(--primary); color: var(--primary-fg); border-color: var(--primary); font-weight: 600;
    }
    .layer-btn[data-active="false"] { opacity: 0.45; }
    .layer-btn[data-active="true"] { color: var(--fg); background: var(--card); font-weight: 600; }
    .chart-box { position: relative; width: 100%; }
    canvas { display: block; width: 100%; }
    .tooltip {
      position: absolute; z-index: 20; pointer-events: none; display: none;
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      padding: 10px 12px; font-size: 12px; box-shadow: 0 8px 24px rgba(0,0,0,0.18);
      min-width: 190px;
    }
    .tt-row { display: flex; justify-content: space-between; align-items: center; gap: 14px; margin-top: 3px; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }
    th { color: var(--muted); font-weight: 600; font-size: 12px; background: var(--card-subtle); position: sticky; top: 0; }
    td.num, th.num { text-align: right; }
    .table-wrap { overflow-x: auto; max-height: 360px; overflow-y: auto; border: 1px solid var(--border); border-radius: 10px; }
    .hint { font-size: 12px; color: var(--muted); margin-top: 8px; }
    .cross-pill {
      display: inline-flex; align-items: center; gap: 5px; font-size: 12px; font-weight: 600;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Robust Z-Score &amp; argmin 신호 계기판</h1>
        <div class="sub" id="subtitle"></div>
      </div>
      <div class="meta-pills" id="meta-pills"></div>
    </header>

    <section class="hero-grid" id="hero-grid"></section>
    <section class="ticker-grid" id="ticker-grid"></section>

    <section class="card">
      <div class="toolbar">
        <h2>종목별 Robust Z-Score 추이 · min(Z) · 교차점 통합 차트</h2>
        <div class="btn-group" id="range-buttons"></div>
      </div>
      <div class="toolbar" style="margin-bottom: 6px;">
        <div class="btn-group" id="layer-toggles"></div>
        <div style="font-size: 12px; color: var(--muted);" id="range-summary"></div>
      </div>
      <div class="chart-box">
        <canvas id="chart-z"></canvas>
        <div class="tooltip" id="tip-z"></div>
      </div>
      <div class="hint">
        굵은 선은 <strong>min(Z)</strong>, 차트 위 원형 마커는 <strong>argmin 교차점(1위 종목 변경일)</strong>, 반투명 띠는 <strong>과열 참고 구간(+0.5 ~ +1.0)</strong>입니다. 마우스를 올리면 해당 거래일의 종목별 Z-Score와 교차 여부를 확인할 수 있습니다.
      </div>
    </section>

    <section class="card">
      <div class="toolbar">
        <h2 id="disp-chart-title">중장기 이격률 추이</h2>
        <div style="font-size: 12px; color: var(--muted);">상단 통합 차트와 동일한 기간 적용</div>
      </div>
      <div class="chart-box">
        <canvas id="chart-disp"></canvas>
        <div class="tooltip" id="tip-disp"></div>
      </div>
    </section>

    <section class="card">
      <div class="toolbar">
        <div class="btn-group">
          <button class="ctrl-btn" id="tbl-v2" data-active="true">V2 전술 비중 전환 이력</button>
          <button class="ctrl-btn" id="tbl-raw" data-active="false">순수 argmin(Z) 교차 이력</button>
        </div>
        <div style="font-size: 12px; color: var(--muted);" id="cross-count"></div>
      </div>
      <div class="table-wrap">
        <table class="tabular" id="cross-table"></table>
      </div>
    </section>
  </div>

  <script id="signal-data" type="application/json">__PAYLOAD_JSON__</script>
  <script>
    const D = JSON.parse(document.getElementById('signal-data').textContent);
    const TICKERS = D.meta.tickers;
    const BASE_COLORS = {
      'QQQ': '#2563eb',
      'SCHD': '#16a34a',
      'BRK.B': '#9333ea',
      'VOO': '#ea580c',
      'SPY': '#0891b2',
      'TLT': '#dc2626',
    };
    const FALLBACK_COLORS = ['#2563eb', '#16a34a', '#9333ea', '#ea580c', '#0891b2', '#e11d48', '#ca8a04'];
    const T_COLOR = {};
    TICKERS.forEach((t, i) => T_COLOR[t] = BASE_COLORS[t] || FALLBACK_COLORS[i % FALLBACK_COLORS.length]);

    const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    const state = {
      range: '3y',
      showTicker: Object.fromEntries(TICKERS.map(t => [t, true])),
      showMinZ: true,
      showCross: true,
      showOverheat: true,
      showRegime: true,
    };

    // Index crossovers by date for O(1) lookup
    const crossByDate = {};
    D.crossovers.forEach(c => { crossByDate[c.date] = c; });

    // Header
    const MA_LABEL = `(MA${D.meta.short_ma} - MA${D.meta.long_ma}) / MA${D.meta.long_ma}`;
    document.getElementById('subtitle').textContent =
      `${TICKERS.join(' · ')} | 이격률 = ${MA_LABEL} | ${D.meta.lookback_label} Robust Z-Score`;
    document.getElementById('disp-chart-title').textContent =
      `중장기 이격률 추이: ${MA_LABEL} (%)`;
    document.getElementById('meta-pills').innerHTML = `
      <span class="pill">기준일 <strong>${D.meta.as_of}</strong></span>
      <span class="pill">전체 구간 <strong>${D.meta.start_date} ~ ${D.meta.end_date}</strong> (${D.meta.trading_days.toLocaleString()}일)</span>
      <span class="pill">생성 <strong>${D.meta.generated_at}</strong></span>
    `;

    // Hero cards (V2 Primary + Overheat Reference + Raw argmin & DeltaZ)
    const snap = D.snapshot;
    const v2 = snap.v2;
    const oh = snap.overheat;
    const dotPct = Math.max(0, Math.min(100, ((snap.min_z - (-3)) / 6) * 100));
    const ohColor = oh.level === 'danger' ? 'var(--danger)' : oh.level === 'caution' ? 'var(--warn)' : 'var(--ok)';
    const wEntries = [...TICKERS, D.meta.v2_rules.cash_ticker].filter(k => (v2.weights[k] || 0) > 0 || TICKERS.includes(k));
    const v2WeightBadges = wEntries.map(k => {
      const col = k === 'BIL' ? 'var(--warn)' : T_COLOR[k];
      return `<span class="pill" style="border-color:${col};color:var(--fg);"><strong>${k} ${v2.weights[k].toFixed(0)}%</strong></span>`;
    }).join(' ');
    const pickColor = v2.tactical_pick === 'BIL' ? 'var(--warn)' : T_COLOR[v2.tactical_pick];

    document.getElementById('hero-grid').innerHTML = `
      <div class="card" style="border-color: ${pickColor}; border-width: 2px;">
        <div class="hero-title">V2 확정 목표 비중 (Core 50% + 전술 50%)</div>
        <div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:8px;">${v2WeightBadges}</div>
        <div class="badge ${v2.level}">● ${v2.status_label} (${v2.streak_days}일째)</div>
        <div class="sub" style="margin-top:6px;">${v2.status_reason}</div>
      </div>

      <div class="card">
        <div class="hero-title">시장 과열 참고 지표 (min(Z) 기준)</div>
        <div class="badge ${oh.level}">● ${oh.badge}</div>
        <div class="gauge">
          <div class="gauge-dot" style="left: ${dotPct}%; background: ${ohColor};"></div>
        </div>
        <div class="gauge-labels tabular">
          <span>-3.0 (극단 저평가)</span><span>+0.5</span><span>+1.0</span><span>+3.0</span>
        </div>
        <div class="sub" style="margin-top:6px;">${oh.message}</div>
      </div>

      <div class="card">
        <div class="hero-title">순수 argmin(Z) &amp; 1·2위 격차 (ΔZ)</div>
        <div class="hero-main">
          <span class="hero-ticker" style="font-size:26px;color:${T_COLOR[snap.winner]}">${snap.winner}</span>
          <span class="hero-z tabular" style="font-size:15px;">Z=${snap.min_z >= 0 ? '+' : ''}${snap.min_z.toFixed(3)} · ΔZ=${snap.gap_top2.toFixed(3)}</span>
        </div>
        <div class="badge ${v2.overrides_argmin ? 'caution' : (snap.border_warning ? 'caution' : 'normal')}">
          ${v2.overrides_argmin ? `데드크로스 방어로 전술=${v2.tactical_pick}` : (snap.border_warning ? `경계선 근접 (< ${D.meta.hysteresis_ref})` : `신호 격차 뚜렷 (≥ ${D.meta.hysteresis_ref})`)}
        </div>
        <div class="sub tabular" style="margin-top:6px;">
          2위 <strong>${snap.runner_up}</strong> (Z = ${snap.runner_up_z >= 0 ? '+' : ''}${snap.runner_up_z.toFixed(3)}) · 역대 과열주의 비중 ${snap.overheat_history_pct}%
        </div>
      </div>
    `;

    // Ticker cards
    document.getElementById('ticker-grid').innerHTML = snap.cards.map(c => {
      const isBear = c.regime === 'bear';
      return `
      <div class="t-card ${c.ticker === v2.tactical_pick ? 'winner' : ''}" style="${c.ticker === v2.tactical_pick ? `border-color:${T_COLOR[c.ticker]}` : ''}">
        <div class="t-head">
          <span class="t-name"><span class="dot" style="background:${T_COLOR[c.ticker]}"></span>${c.ticker}</span>
          <span style="display:flex;gap:5px;align-items:center;">
            <span class="badge ${isBear ? 'danger' : 'normal'}" style="margin-top:0;padding:2px 8px;font-size:11px;">${isBear ? '데드크로스 방어' : '상승 레짐'}</span>
            <span class="rank-tag">V2 ${c.v2_weight_pct.toFixed(0)}%</span>
          </span>
        </div>
        <div class="t-z tabular" style="color:${c.robust_z < 0 ? 'var(--ok)' : (c.robust_z > 0.5 ? 'var(--warn)' : 'var(--fg)')}">
          ${c.robust_z >= 0 ? '+' : ''}${c.robust_z.toFixed(3)}
        </div>
        <div class="sub tabular" style="margin-top:0;">현재가 $${c.price.toFixed(2)} · 이격률 <strong>${c.disparity_pct >= 0 ? '+' : ''}${c.disparity_pct.toFixed(2)}%</strong> (Z순위 ${c.rank}위)</div>
        <div class="t-stats tabular">
          <span>MA${D.meta.short_ma} <strong>$${c.ma60.toFixed(2)}</strong></span>
          <span>MA${D.meta.long_ma} <strong>$${c.ma200.toFixed(2)}</strong></span>
          <span>중앙값 <strong>${c.median_pct >= 0 ? '+' : ''}${c.median_pct.toFixed(2)}%</strong></span>
          <span>MAD <strong>${c.mad_pct.toFixed(2)}%</strong></span>
          <span>Softmax(τ=1) <strong>${c.softmax_tau1_pct.toFixed(1)}%</strong></span>
          <span>출처 <strong>${c.source}</strong></span>
        </div>
      </div>`;
    }).join('');

    // Range & layer buttons
    const RANGES = [
      { id: '3m', label: '3개월', days: 63 },
      { id: '6m', label: '6개월', days: 126 },
      { id: '1y', label: '1년', days: 252 },
      { id: '3y', label: '3년', days: 756 },
      { id: '5y', label: '5년', days: 1260 },
      { id: 'all', label: '전체', days: Infinity },
    ];
    function renderControls() {
      document.getElementById('range-buttons').innerHTML = RANGES.map(r =>
        `<button class="ctrl-btn" data-range="${r.id}" data-active="${state.range === r.id}">${r.label}</button>`
      ).join('');
      document.querySelectorAll('#range-buttons button').forEach(b => b.onclick = () => {
        state.range = b.dataset.range;
        renderControls();
        drawAll();
      });

      const layers = [
        ...TICKERS.map(t => ({ key: 't:' + t, label: t, color: T_COLOR[t], active: state.showTicker[t] })),
        { key: 'minZ', label: 'min(Z)', color: css('--fg'), active: state.showMinZ },
        { key: 'cross', label: '교차점', color: css('--danger'), active: state.showCross },
        { key: 'overheat', label: '과열밴드', color: css('--warn'), active: state.showOverheat },
        { key: 'regime', label: '1위 배경', color: css('--muted'), active: state.showRegime },
      ];
      document.getElementById('layer-toggles').innerHTML = layers.map(l =>
        `<button class="ctrl-btn layer-btn" data-layer="${l.key}" data-active="${l.active}" style="border-color:${l.active ? l.color : 'var(--border)'}">
          <span class="dot" style="background:${l.color}"></span>${l.label}
        </button>`
      ).join('');
      document.querySelectorAll('#layer-toggles button').forEach(b => b.onclick = () => {
        const k = b.dataset.layer;
        if (k.startsWith('t:')) {
          const t = k.slice(2);
          state.showTicker[t] = !state.showTicker[t];
        } else if (k === 'minZ') state.showMinZ = !state.showMinZ;
        else if (k === 'cross') state.showCross = !state.showCross;
        else if (k === 'overheat') state.showOverheat = !state.showOverheat;
        else if (k === 'regime') state.showRegime = !state.showRegime;
        renderControls();
        drawAll();
      });
    }

    function getSliceBounds() {
      const n = D.series.dates.length;
      const spec = RANGES.find(r => r.id === state.range) || RANGES[3];
      const start = Number.isFinite(spec.days) ? Math.max(0, n - spec.days) : 0;
      return { start, end: n - 1, count: n - start };
    }

    function setupCanvas(id, h) {
      const c = document.getElementById(id);
      const w = Math.max(300, Math.floor(c.parentElement.getBoundingClientRect().width));
      const dpr = window.devicePixelRatio || 1;
      c.width = w * dpr;
      c.height = h * dpr;
      c.style.height = h + 'px';
      const ctx = c.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      return { ctx, w, h, c };
    }

    function hexToRgba(hex, alpha) {
      const clean = hex.replace('#', '');
      if (clean.length !== 6) return `rgba(128,128,128,${alpha})`;
      const r = parseInt(clean.slice(0, 2), 16);
      const g = parseInt(clean.slice(2, 4), 16);
      const b = parseInt(clean.slice(4, 6), 16);
      return `rgba(${r},${g},${b},${alpha})`;
    }

    function drawZChart() {
      const { start, count } = getSliceBounds();
      const dates = D.series.dates.slice(start);
      const argmins = D.series.argmin.slice(start);
      const minZ = D.series.min_z.slice(start);
      const crossCount = dates.filter(d => crossByDate[d]).length;
      document.getElementById('range-summary').textContent =
        `${dates[0]} ~ ${dates[dates.length - 1]} (${count.toLocaleString()}거래일 · 교차 ${crossCount}회)`;

      const { ctx, w, h, c } = setupCanvas('chart-z', 340);
      const fg = css('--fg'), muted = css('--muted'), grid = css('--grid');
      const pad = { l: 50, r: 18, t: 18, b: 32 };
      const pw = w - pad.l - pad.r;
      const ph = h - pad.t - pad.b;

      let vals = [D.meta.overheat_high + 0.3, -1.5, 0];
      TICKERS.forEach(t => {
        if (!state.showTicker[t]) return;
        const arr = D.series.z[t];
        for (let i = start; i < arr.length; i++) vals.push(arr[i]);
      });
      if (state.showMinZ) minZ.forEach(v => vals.push(v));
      let yMin = Math.min(...vals), yMax = Math.max(...vals);
      const padY = (yMax - yMin) * 0.08 || 1;
      yMin -= padY; yMax += padY;
      // Clamp visual outliers lightly only when full range has extreme values? No, keep true values visible.

      const xPos = i => pad.l + (i / Math.max(1, count - 1)) * pw;
      const yPos = v => pad.t + ph - ((v - yMin) / (yMax - yMin)) * ph;

      // Subtle regime background strip
      if (state.showRegime) {
        const bw = pw / Math.max(1, count - 1);
        for (let i = 0; i < count; i++) {
          ctx.fillStyle = hexToRgba(T_COLOR[argmins[i]], 0.075);
          ctx.fillRect(xPos(i) - bw * 0.5, pad.t, Math.ceil(bw + 0.5), ph);
        }
      }

      // Overheating caution band (+0.5 ~ +1.0)
      if (state.showOverheat) {
        const yTop = Math.max(pad.t, yPos(D.meta.overheat_high));
        const yBot = Math.min(pad.t + ph, yPos(D.meta.overheat_low));
        if (yBot > yTop) {
          ctx.fillStyle = css('--band-overheat');
          ctx.fillRect(pad.l, yTop, pw, yBot - yTop);
          ctx.strokeStyle = css('--warn');
          ctx.lineWidth = 1;
          ctx.setLineDash([4, 4]);
          [D.meta.overheat_low, D.meta.overheat_high].forEach(lv => {
            const y = yPos(lv);
            if (y >= pad.t && y <= pad.t + ph) {
              ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
            }
          });
          ctx.setLineDash([]);
          ctx.fillStyle = css('--warn');
          ctx.font = '11px sans-serif';
          ctx.textAlign = 'right';
          ctx.textBaseline = 'bottom';
          ctx.fillText(`과열 참고 (+${D.meta.overheat_low}~+${D.meta.overheat_high})`, pad.l + pw - 4, Math.max(pad.t + 12, yTop - 2));
        }
      }

      // Grid Y
      ctx.font = '12px sans-serif';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      const step = (yMax - yMin) > 8 ? 2 : (yMax - yMin) > 4 ? 1 : 0.5;
      const gStart = Math.ceil(yMin / step) * step;
      for (let v = gStart; v <= yMax; v += step) {
        const y = yPos(v);
        ctx.strokeStyle = Math.abs(v) < 1e-6 ? muted : grid;
        ctx.lineWidth = Math.abs(v) < 1e-6 ? 1.2 : 1;
        ctx.setLineDash(Math.abs(v) < 1e-6 ? [] : [3, 3]);
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = muted;
        ctx.fillText((v > 0 ? '+' : '') + v.toFixed(step < 1 ? 1 : 0), pad.l - 6, y);
      }

      // X ticks
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillStyle = muted;
      const xTicks = Math.min(7, count);
      for (let i = 0; i < xTicks; i++) {
        const idx = Math.round((i / Math.max(1, xTicks - 1)) * (count - 1));
        ctx.fillText(dates[idx].slice(0, count <= 260 ? 10 : 7), xPos(idx), pad.t + ph + 10);
      }

      // Ticker lines
      TICKERS.forEach(t => {
        if (!state.showTicker[t]) return;
        const arr = D.series.z[t];
        ctx.strokeStyle = T_COLOR[t];
        ctx.lineWidth = 1.65;
        ctx.globalAlpha = state.showMinZ ? 0.78 : 0.95;
        ctx.beginPath();
        for (let i = 0; i < count; i++) {
          const x = xPos(i), y = yPos(arr[start + i]);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.globalAlpha = 1;
      });

      // min(Z) emphasized line
      if (state.showMinZ) {
        ctx.strokeStyle = fg;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        for (let i = 0; i < count; i++) {
          const x = xPos(i), y = yPos(minZ[i]);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }

      // Crossover dot markers
      if (state.showCross) {
        for (let i = 0; i < count; i++) {
          const d = dates[i];
          const ev = crossByDate[d];
          if (!ev) continue;
          const x = xPos(i), y = yPos(minZ[i]);
          ctx.fillStyle = T_COLOR[ev.to_ticker];
          ctx.strokeStyle = css('--card');
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.arc(x, y, count <= 300 ? 5 : 3.8, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }

      // Interactive hover tooltip
      const tip = document.getElementById('tip-z');
      c.onmousemove = ev => {
        const rect = c.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        const idx = Math.round(Math.min(1, Math.max(0, (mx - pad.l) / pw)) * (count - 1));
        const d = dates[idx];
        const ce = crossByDate[d];
        const rows = TICKERS.map(t => {
          const z = D.series.z[t][start + idx];
          const isW = argmins[idx] === t;
          return `<div class="tt-row">
            <span style="display:flex;align-items:center;gap:6px;${isW ? 'font-weight:700;' : ''}">
              <span class="dot" style="background:${T_COLOR[t]};width:8px;height:8px;"></span>${t}${isW ? ' ★' : ''}
            </span>
            <span class="tabular" style="${isW ? 'font-weight:700;' : ''}">${z >= 0 ? '+' : ''}${z.toFixed(3)}</span>
          </div>`;
        }).join('');
        const crossHtml = ce
          ? `<div style="margin-top:6px;padding-top:6px;border-top:1px solid var(--border);color:var(--warn);font-weight:600;">교차: ${ce.from_ticker} → ${ce.to_ticker}</div>`
          : '';
        tip.innerHTML = `<div style="font-weight:700;margin-bottom:4px;">${d}</div>${rows}
          <div class="tt-row" style="margin-top:5px;padding-top:4px;border-top:1px solid var(--border);">
            <span style="color:var(--muted);">min(Z)</span>
            <strong class="tabular">${minZ[idx] >= 0 ? '+' : ''}${minZ[idx].toFixed(3)}</strong>
          </div>${crossHtml}`;
        tip.style.display = 'block';
        tip.style.left = Math.max(8, mx > w * 0.65 ? mx - 210 : mx + 14) + 'px';
        tip.style.top = '16px';
      };
      c.onmouseleave = () => { tip.style.display = 'none'; };
    }

    function drawDispChart() {
      const { start, count } = getSliceBounds();
      const dates = D.series.dates.slice(start);
      const { ctx, w, h, c } = setupCanvas('chart-disp', 220);
      const muted = css('--muted'), grid = css('--grid');
      const pad = { l: 50, r: 18, t: 14, b: 30 };
      const pw = w - pad.l - pad.r;
      const ph = h - pad.t - pad.b;

      let vals = [0];
      TICKERS.forEach(t => {
        if (!state.showTicker[t]) return;
        const arr = D.series.disparity_pct[t];
        for (let i = start; i < arr.length; i++) vals.push(arr[i]);
      });
      let yMin = Math.min(...vals), yMax = Math.max(...vals);
      const padY = (yMax - yMin) * 0.1 || 1;
      yMin -= padY; yMax += padY;
      const xPos = i => pad.l + (i / Math.max(1, count - 1)) * pw;
      const yPos = v => pad.t + ph - ((v - yMin) / (yMax - yMin)) * ph;

      ctx.font = '12px sans-serif';
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      for (let i = 0; i <= 4; i++) {
        const v = yMin + ((yMax - yMin) * i) / 4;
        const y = yPos(v);
        ctx.strokeStyle = grid; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke(); ctx.setLineDash([]);
        ctx.fillStyle = muted;
        ctx.fillText(v.toFixed(1) + '%', pad.l - 6, y);
      }
      const buf = D.meta.v2_rules.disp_buffer_pct;
      if (yMin < buf && yMax > -buf) {
        const yTop = Math.max(pad.t, yPos(buf));
        const yBot = Math.min(pad.t + ph, yPos(-buf));
        ctx.fillStyle = css('--band-overheat');
        ctx.fillRect(pad.l, yTop, pw, Math.max(0, yBot - yTop));
        ctx.strokeStyle = css('--warn'); ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
        [buf, -buf].forEach(lv => {
          const y = yPos(lv);
          if (y >= pad.t && y <= pad.t + ph) {
            ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
          }
        });
        ctx.setLineDash([]);
        ctx.fillStyle = css('--warn'); ctx.font = '11px sans-serif';
        ctx.textAlign = 'right'; ctx.textBaseline = 'bottom';
        ctx.fillText(`레짐 전환 버퍼 (±${buf.toFixed(1)}%)`, pad.l + pw - 4, Math.max(pad.t + 12, yTop - 2));
      }
      if (yMin < 0 && yMax > 0) {
        ctx.strokeStyle = muted; ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.moveTo(pad.l, yPos(0)); ctx.lineTo(pad.l + pw, yPos(0)); ctx.stroke();
      }
      ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillStyle = muted;
      const xTicks = Math.min(7, count);
      for (let i = 0; i < xTicks; i++) {
        const idx = Math.round((i / Math.max(1, xTicks - 1)) * (count - 1));
        ctx.fillText(dates[idx].slice(0, count <= 260 ? 10 : 7), xPos(idx), pad.t + ph + 8);
      }
      TICKERS.forEach(t => {
        if (!state.showTicker[t]) return;
        const arr = D.series.disparity_pct[t];
        ctx.strokeStyle = T_COLOR[t]; ctx.lineWidth = 1.8;
        ctx.beginPath();
        for (let i = 0; i < count; i++) {
          const x = xPos(i), y = yPos(arr[start + i]);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();
      });

      const tip = document.getElementById('tip-disp');
      c.onmousemove = ev => {
        const rect = c.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        const idx = Math.round(Math.min(1, Math.max(0, (mx - pad.l) / pw)) * (count - 1));
        const rows = TICKERS.map(t => {
          const v = D.series.disparity_pct[t][start + idx];
          return `<div class="tt-row"><span style="display:flex;align-items:center;gap:6px;"><span class="dot" style="background:${T_COLOR[t]};width:8px;height:8px;"></span>${t}</span><span class="tabular">${v >= 0 ? '+' : ''}${v.toFixed(2)}%</span></div>`;
        }).join('');
        tip.innerHTML = `<div style="font-weight:700;margin-bottom:4px;">${dates[idx]}</div>${rows}`;
        tip.style.display = 'block';
        tip.style.left = Math.max(8, mx > w * 0.65 ? mx - 190 : mx + 14) + 'px';
        tip.style.top = '12px';
      };
      c.onmouseleave = () => { tip.style.display = 'none'; };
    }

    let activeTable = 'v2';
    function renderHistoryTable() {
      if (activeTable === 'v2') {
        const recent = [...D.v2_transitions].reverse().slice(0, 30);
        document.getElementById('cross-count').textContent =
          `전체 ${D.v2_transitions.length}회 중 최근 ${recent.length}회 표시`;
        const colOf = k => k === 'BIL' ? 'var(--warn)' : T_COLOR[k];
        document.getElementById('cross-table').innerHTML = `
          <thead><tr>
            <th>전환 날짜</th>
            <th>전술 자산 (이전 → 신규)</th>
            <th>사유</th>
            <th class="num">목표 비중</th>
            <th class="num">당시 min(Z)</th>
            <th class="num">유지 기간</th>
          </tr></thead>
          <tbody>
            ${recent.map(ev => {
              const wStr = [...TICKERS, 'BIL'].filter(k => (ev.weights[k] || 0) > 0).map(k => `${k} ${ev.weights[k].toFixed(0)}%`).join(' / ');
              return `<tr>
                <td><strong>${ev.date}</strong></td>
                <td><span class="cross-pill">
                  <span class="dot" style="background:${colOf(ev.from_tactical)};width:8px;height:8px;"></span>${ev.from_tactical}
                  <span style="color:var(--muted);">→</span>
                  <span class="dot" style="background:${colOf(ev.to_tactical)};width:8px;height:8px;"></span>${ev.to_tactical}
                </span></td>
                <td><span class="badge ${ev.reason.includes('위기') ? 'danger' : (ev.reason.includes('방어') ? 'caution' : 'normal')}" style="margin-top:0;padding:2px 8px;font-size:11px;">${ev.reason}</span></td>
                <td class="num">${wStr}</td>
                <td class="num">${ev.min_z >= 0 ? '+' : ''}${ev.min_z.toFixed(3)}</td>
                <td class="num">${ev.duration_days != null ? ev.duration_days + '일' : '-'}</td>
              </tr>`;
            }).join('')}
          </tbody>`;
      } else {
        const recent = [...D.crossovers].reverse().slice(0, 30);
        document.getElementById('cross-count').textContent =
          `전체 ${D.crossovers.length}회 중 최근 ${recent.length}회 표시`;
        document.getElementById('cross-table').innerHTML = `
          <thead><tr>
            <th>교차 날짜</th>
            <th>스위칭 (이전 → 신규)</th>
            <th class="num">당시 min(Z)</th>
            <th class="num">2위 격차</th>
            <th class="num">유지 기간</th>
            ${TICKERS.map(t => `<th class="num">${t} Z</th>`).join('')}
          </tr></thead>
          <tbody>
            ${recent.map(ev => `<tr>
              <td><strong>${ev.date}</strong></td>
              <td>
                <span class="cross-pill">
                  <span class="dot" style="background:${T_COLOR[ev.from_ticker]};width:8px;height:8px;"></span>${ev.from_ticker}
                  <span style="color:var(--muted);">→</span>
                  <span class="dot" style="background:${T_COLOR[ev.to_ticker]};width:8px;height:8px;"></span>${ev.to_ticker}
                </span>
              </td>
              <td class="num" style="color:${ev.min_z >= D.meta.overheat_low ? 'var(--warn)' : 'var(--fg)'}">${ev.min_z >= 0 ? '+' : ''}${ev.min_z.toFixed(3)}</td>
              <td class="num">${ev.gap.toFixed(3)}</td>
              <td class="num">${ev.duration_days != null ? ev.duration_days + '일' : '-'}</td>
              ${TICKERS.map(t => `<td class="num" style="color:${t === ev.to_ticker ? T_COLOR[t] : 'var(--muted)'};font-weight:${t === ev.to_ticker ? 700 : 400}">${ev.z_scores[t] >= 0 ? '+' : ''}${ev.z_scores[t].toFixed(3)}</td>`).join('')}
            </tr>`).join('')}
          </tbody>`;
      }
    }
    document.getElementById('tbl-v2').onclick = () => {
      activeTable = 'v2';
      document.getElementById('tbl-v2').dataset.active = 'true';
      document.getElementById('tbl-raw').dataset.active = 'false';
      renderHistoryTable();
    };
    document.getElementById('tbl-raw').onclick = () => {
      activeTable = 'raw';
      document.getElementById('tbl-raw').dataset.active = 'true';
      document.getElementById('tbl-v2').dataset.active = 'false';
      renderHistoryTable();
    };

    function drawAll() {
      drawZChart();
      drawDispChart();
    }
    renderControls();
    renderHistoryTable();
    drawAll();
    window.addEventListener('resize', drawAll);
    if (window.matchMedia) {
      window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', drawAll);
    }
  </script>
</body>
</html>
"""


def render_dashboard_html(payload: dict[str, object]) -> str:
    """Render payload into a standalone self-contained HTML document."""
    # Escape closing script sequences defensively
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace(
        "</script>", "<\\/script>"
    )
    return HTML_TEMPLATE.replace("__PAYLOAD_JSON__", encoded, 1)


def generate_dashboard(
    tickers: Sequence[str] = DEFAULT_SIGNAL_TICKERS,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    data_dir: Path = ds.DEFAULT_DATA_DIR,
    start_date: dt.date = DEFAULT_START_DATE,
    short_window: int = DEFAULT_SHORT_MA,
    long_window: int = DEFAULT_LONG_MA,
    lookback_years: int = ds.LOOKBACK_YEARS,
    lookback_days: int | None = None,
    price_column: str = "adj_close",
    refresh: bool = False,
    offline: bool = False,
    max_age_hours: float = ds.CACHE_MAX_AGE_HOURS,
    open_browser: bool = True,
    overheat_low: float = OVERHEAT_LOW,
    overheat_high: float = OVERHEAT_HIGH,
) -> tuple[Path, dict[str, object]]:
    """Run data fetch -> Z-score history -> HTML write -> optional browser launch."""
    payload = build_dashboard_payload(
        tickers=tickers,
        data_dir=data_dir,
        start_date=start_date,
        short_window=short_window,
        long_window=long_window,
        lookback_years=lookback_years,
        lookback_days=lookback_days,
        price_column=price_column,
        refresh=refresh,
        offline=offline,
        max_age_hours=max_age_hours,
        overheat_low=overheat_low,
        overheat_high=overheat_high,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_dashboard_html(payload), encoding="utf-8")

    if open_browser:
        webbrowser.open(output_path.resolve().as_uri())

    return output_path, payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Robust Z-Score & argmin 신호 통합 계기판 (데이터 수집 → 계산 → 브라우저 열기)"
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=list(DEFAULT_SIGNAL_TICKERS),
        help="분석할 종목 목록 (기본값: QQQ BRK.B)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="생성할 HTML 대시보드 경로 (기본값: ./output/signal_dashboard.html)",
    )
    parser.add_argument("--data-dir", type=Path, default=ds.DEFAULT_DATA_DIR)
    parser.add_argument("--start-date", default=DEFAULT_START_DATE.isoformat())
    parser.add_argument("--short-ma", type=int, default=DEFAULT_SHORT_MA, help="단기 이동평균 일수 (기본값: 50)")
    parser.add_argument("--long-ma", type=int, default=DEFAULT_LONG_MA, help="장기 이동평균 일수 (기본값: 200)")
    parser.add_argument("--lookback-years", type=int, default=ds.LOOKBACK_YEARS)
    parser.add_argument("--lookback-days", type=int, default=None)
    parser.add_argument("--price-col", choices=("adj_close", "close"), default="adj_close")
    parser.add_argument("--overheat-low", type=float, default=OVERHEAT_LOW)
    parser.add_argument("--overheat-high", type=float, default=OVERHEAT_HIGH)
    parser.add_argument("--refresh", action="store_true", help="최신 시세를 강제 재다운로드")
    parser.add_argument("--offline", action="store_true", help="로컬 캐시만 사용")
    parser.add_argument("--no-open", action="store_true", help="브라우저 자동 열기 비활성화")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_path, payload = generate_dashboard(
        tickers=args.tickers,
        output_path=args.output,
        data_dir=args.data_dir,
        start_date=dt.date.fromisoformat(args.start_date),
        short_window=args.short_ma,
        long_window=args.long_ma,
        lookback_years=args.lookback_years,
        lookback_days=args.lookback_days,
        price_column=args.price_col,
        refresh=args.refresh,
        offline=args.offline,
        open_browser=not args.no_open,
        overheat_low=args.overheat_low,
        overheat_high=args.overheat_high,
    )
    snap = payload["snapshot"]
    v2 = snap["v2"]
    meta = payload["meta"]
    w_str = " / ".join(f"{k} {v:.0f}%" for k, v in v2["weights"].items() if v > 0)
    print(f"=== Robust Z-Score & V2 신호 계기판 생성 완료 ({meta['as_of']}) ===")
    print(f"기준: MA{meta['short_ma']}/MA{meta['long_ma']} | {meta['lookback_label']} | 버퍼 ±{meta['v2_rules']['disp_buffer_pct']:g}% | δ={meta['v2_rules']['hysteresis']:g}")
    print(f"V2 확정 목표 비중: {w_str} [{v2['status_label']}]")
    print(f"V2 사유: {v2['status_reason']}")
    print(f"순수 argmin(Z): {snap['winner']} (Z={snap['min_z']:+.3f}) | 1·2위 격차: {snap['gap_top2']:.3f} | 과열 상태: {snap['overheat']['badge']}")
    print(f"대시보드 파일: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
