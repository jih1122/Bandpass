"""Phase 3: Divergent -> Convergent Improvement Tournament across Pre-2013, Post-2013, and Full 27Y.

Tests orthogonal families:
- B0: Baseline (QQQ + BRK.B, MA50/200, 3Y Robust Z, 100/0 monthly argmin)
- F1: Falling-knife / structural crash defense (Dual momentum gate, MA200 slope, both-bear cash, crash-cap Z)
- F2: Tax-drag & concentration control (Bounded 80/20 & 70/30, hysteresis 0.30/0.50, 2-step switching)
- F3: Single-company BRK.B risk reduction (50% BRK.B + 50% IWD, pure IWD, plus 2007+ VTV comparison)
- F4: Timing-luck & noise reduction (2-tranche staggered D5/D15, 5-day smoothed Z)
- F5: Lookback / scale stabilization (5Y lookback, 3Y percentile rank)
- F6: Convergent hybrids combining cleanest winners from F1, F2, F3, F4

Saves results to output/improvement_tournament.json.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import research.stress_common as sc

OUT_JSON = ROOT / "output" / "improvement_tournament.json"
EVAL_DAYS = (1, 5, 10, 15, 20)
PRE_END = dt.date(2013, 11, 29)


def evaluate_candidate(
    name: str,
    dates,
    prices,
    all_tickers,
    weight_fn_factory,
    eval_start: dt.date,
    two_step: bool = False,
    custom_schedules=None,
) -> dict[str, object]:
    eval_end = dates[-1]
    s_i = next(i for i, d in enumerate(dates) if d >= eval_start)
    bil_eval = prices["BIL"][s_i:]

    if custom_schedules is None:
        schedules = [sc.monthly_rebalance_indices(dates, dn) for dn in EVAL_DAYS]
    else:
        schedules = custom_schedules

    outs = [
        sc.simulate_weighted_portfolio(
            name=f"{name}_{i}", dates=dates, prices=prices,
            all_tickers=all_tickers, cash_ticker="BIL",
            schedule=sched, weight_fn=weight_fn_factory(i),
            eval_start=eval_start, two_step_switch=two_step,
        )
        for i, sched in enumerate(schedules)
    ]

    def agg(ps, pe):
        ms = [sc.slice_metrics(o.dates, o.equities, bil_eval, ps, pe) for o in outs]
        ms = [m for m in ms if m is not None]
        if not ms:
            return None
        return {
            "cagr": statistics.mean(m["cagr"] for m in ms),
            "vol": statistics.mean(m["vol"] for m in ms),
            "mdd": statistics.mean(m["mdd"] for m in ms),
            "sharpe": statistics.mean(m["sharpe"] for m in ms),
            "calmar": statistics.mean(m["calmar"] for m in ms),
        }

    full = agg(eval_start, eval_end)
    pre = agg(eval_start, PRE_END) if eval_start < dt.date(2010, 1, 1) else None
    post = agg(sc.SPLIT_DATE, eval_end)
    years_full = (eval_end - eval_start).days / 365.25

    # Also compute D1..D21 Sharpe std for stability check if standard single-day schedule
    d_std = None
    if custom_schedules is None and len(schedules) == 5:
        shps = [sc.slice_metrics(o.dates, o.equities, bil_eval, eval_start, eval_end)["sharpe"] for o in outs]
        d_std = statistics.stdev(shps)

    return {
        "name": name,
        "full": full,
        "pre": pre,
        "post": post,
        "post_tax_cagr": statistics.mean(o.post_tax_liq_cagr for o in outs),
        "tax_paid": statistics.mean(o.total_tax_paid for o in outs),
        "switches": statistics.mean(o.switch_count for o in outs),
        "ann_turnover": statistics.mean(o.total_turnover / years_full for o in outs),
        "cash_pct": statistics.mean(o.cash_days_pct for o in outs),
        "avg_weights": {t: statistics.mean(o.avg_weights[t] for o in outs) for t in all_tickers},
        "d5_std": d_std,
    }


def make_core_fn(
    feats,
    ta: str,
    tb: str,
    cash: str = "BIL",
    hi_w: float = 1.0,
    hyst: float = 0.0,
    gate: str = "none",
    use_pct_rank: bool = False,
    smooth_z: int = 1,
    tb_split: tuple[str, float] | None = None,
    overheat_th: float = math.inf,
    crash_z_cap: float | None = None,
    both_bear_cash_frac: float = 0.0,
):
    """Composable policy builder with zero look-ahead."""
    lo_w = 1.0 - hi_w

    def get_score(t: str, sig_i: int) -> float | None:
        key = "pct_rank" if use_pct_rank else "rz"
        if smooth_z <= 1:
            return feats[t][key][sig_i]
        vals = [feats[t][key][j] for j in range(max(0, sig_i - smooth_z + 1), sig_i + 1)]
        vals = [v for v in vals if v is not None]
        return statistics.mean(vals) if vals else None

    def alloc(winner: str, cash_frac: float = 0.0) -> dict[str, float]:
        risky_w = 1.0 - cash_frac
        if winner == cash:
            return {cash: 1.0}
        other = tb if winner == ta else ta
        wa = hi_w * risky_w if winner == ta else lo_w * risky_w
        wb = hi_w * risky_w if winner == tb else lo_w * risky_w
        out = {ta: wa, cash: cash_frac}
        if tb_split is not None:
            alt_t, alt_frac = tb_split
            out[tb] = wb * (1.0 - alt_frac)
            out[alt_t] = wb * alt_frac
        else:
            out[tb] = wb
        return out

    def is_bear_gate(t: str, sig_i: int) -> bool:
        p = feats[t]["price"][sig_i]
        ma_l = feats[t]["ma_l"][sig_i]
        if ma_l is None:
            return False
        if gate == "dual_mom":
            r12 = feats[t]["ret_12m"][sig_i]
            return p < ma_l and (r12 is not None and r12 < 0.0)
        if gate == "ma200_slope":
            sl = feats[t]["ma_l_slope20"][sig_i]
            return p < ma_l and (sl is not None and sl < 0.0)
        if gate == "price_lt_ma200":
            return p < ma_l
        return False

    def current_winner(cur_w: dict[str, float]) -> str | None:
        if cur_w.get(cash, 0.0) > 0.6:
            return cash
        wa = cur_w.get(ta, 0.0)
        wb = cur_w.get(tb, 0.0) + (cur_w.get(tb_split[0], 0.0) if tb_split else 0.0)
        if wa == 0.0 and wb == 0.0:
            return None
        return ta if wa >= wb else tb

    def fn(sig_i: int, cur_w: dict[str, float]) -> dict[str, float]:
        za = get_score(ta, sig_i)
        zb = get_score(tb, sig_i)
        if za is None or zb is None:
            return alloc(ta, 0.0)

        # Optional overheating escape
        if min(za, zb) > overheat_th:
            return {cash: 1.0}

        # Pick argmin with optional hysteresis
        best = ta if za <= zb else tb
        other = tb if best == ta else ta
        cur_win = current_winner(cur_w)
        if hyst > 0.0 and cur_win in (ta, tb) and cur_win != best:
            z_best = za if best == ta else zb
            z_cur = za if cur_win == ta else zb
            if z_best >= z_cur - hyst:
                best = cur_win
                other = tb if best == ta else ta

        # Crash cap Z: avoid extreme falling knives until Price > MA50
        if crash_z_cap is not None:
            z_best = za if best == ta else zb
            p_b = feats[best]["price"][sig_i]
            ma_l_b = feats[best]["ma_l"][sig_i]
            ma_s_b = feats[best]["ma_s"][sig_i]
            if ma_l_b is not None and ma_s_b is not None and p_b < ma_l_b and p_b < ma_s_b and z_best < crash_z_cap:
                p_o = feats[other]["price"][sig_i]
                ma_l_o = feats[other]["ma_l"][sig_i]
                if ma_l_o is not None and p_o >= ma_l_o:
                    return alloc(other, 0.0)
                return {cash: 1.0}

        # Both below MA200 cash rule
        if both_bear_cash_frac > 0.0:
            ma_la = feats[ta]["ma_l"][sig_i]
            ma_lb = feats[tb]["ma_l"][sig_i]
            if ma_la is not None and ma_lb is not None:
                if feats[ta]["price"][sig_i] < ma_la and feats[tb]["price"][sig_i] < ma_lb:
                    return alloc(best, both_bear_cash_frac)

        # Single-asset bear gate fallback
        if gate != "none":
            if is_bear_gate(best, sig_i):
                if not is_bear_gate(other, sig_i):
                    return alloc(other, 0.0)
                return {cash: 1.0}

        return alloc(best, 0.0)

    return fn


def print_row(r: dict[str, object]) -> None:
    p = r["pre"]
    po = r["post"]
    f = r["full"]
    pre_s = f"{p['cagr']*100:5.1f}%/{p['mdd']*100:5.1f}%/{p['sharpe']:.2f}" if p else "       -          "
    print(
        f"{r['name']:<26} | {pre_s:<19} | {po['cagr']*100:5.1f}%/{po['mdd']*100:5.1f}%/{po['sharpe']:.2f} | "
        f"{f['cagr']*100:5.2f}% {f['mdd']*100:6.1f}% {f['sharpe']:.3f} {f['calmar']:.3f} | "
        f"{r['post_tax_cagr']*100:5.2f}% {r['switches']:4.1f} {r['ann_turnover']*100:4.0f}% {r['cash_pct']*100:4.1f}%"
    )


def main() -> int:
    qqq_sp, _ = sc.build_spliced_qqq()
    bil_sp, _ = sc.build_spliced_bil()
    brkb = sc.load_stress_bars("BRK.B")
    iwd = sc.load_stress_bars("IWD")
    vtv = sc.load_stress_bars("VTV")

    # Core 27Y universe (QQQ, BRK.B, BIL)
    dates, prices = sc.load_aligned_universe({"QQQ": qqq_sp, "BRK.B": brkb, "BIL": bil_sp})
    feats3 = sc.compute_rolling_features(dates, prices, ("QQQ", "BRK.B"), short_ma=50, long_ma=200, lookback_years=3)
    feats5 = sc.compute_rolling_features(dates, prices, ("QQQ", "BRK.B"), short_ma=50, long_ma=200, lookback_years=5)
    eval_start = sc.PRE_START
    all_t = ("QQQ", "BRK.B", "BIL")

    # Staggered 2-tranche schedule (50% D5 + 50% D15) evaluated as average equity curve
    results: list[dict[str, object]] = []

    def add(name, fn_builder, two_step=False, custom_t=all_t, d_use=dates, p_use=prices, st=eval_start, custom_sched=None):
        r = evaluate_candidate(name, d_use, p_use, custom_t, fn_builder, st, two_step=two_step, custom_schedules=custom_sched)
        results.append(r)
        return r

    # Baselines & Benchmarks
    add("B0_baseline_100_0", lambda i: make_core_fn(feats3, "QQQ", "BRK.B"))
    add("B0_oh_0.5", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", overheat_th=0.5))
    add("BM_EQ_50_50", lambda i: (lambda s, w: {"QQQ": 0.5, "BRK.B": 0.5}))
    add("BM_BH_QQQ", lambda i: (lambda s, w: {"QQQ": 1.0}))
    add("BM_BH_BRKB", lambda i: (lambda s, w: {"BRK.B": 1.0}))

    # Family 1: Falling-Knife / Crash Defense
    add("F1a_dual_mom_gate", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", gate="dual_mom"))
    add("F1b_ma200_slope_gate", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", gate="ma200_slope"))
    add("F1c_price_lt_ma200", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", gate="price_lt_ma200"))
    add("F1d_both_bear_cash100", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", both_bear_cash_frac=1.0))
    add("F1e_both_bear_cash50", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", both_bear_cash_frac=0.5))
    add("F1f_crash_cap_z25", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", crash_z_cap=-2.5))

    # Family 2: Tax-Drag & Concentration Control
    add("F2a_bound_80_20", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", hi_w=0.80))
    add("F2b_bound_70_30", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", hi_w=0.70))
    add("F2c_hyst_0.30", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", hyst=0.30))
    add("F2d_hyst_0.50", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", hyst=0.50))
    add("F2e_bound80_hyst0.30", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", hi_w=0.80, hyst=0.30))
    add("F2f_two_step_switch", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", hyst=0.30), two_step=True)

    # Family 4: Noise Reduction
    add("F4b_smooth_z5", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", smooth_z=5))
    add("F4c_smooth_z10", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", smooth_z=10))

    # Family 5: Lookback / Scale Stabilization (common start 2002-06-01 compared separately below too)
    add("F5a_lookback_5y", lambda i: make_core_fn(feats5, "QQQ", "BRK.B"), st=dt.date(2002, 6, 1))
    add("F5b_pct_rank_3y", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", use_pct_rank=True))

    # Family 6: Convergent Hybrids (combining best structural mechanisms)
    add("H1_slope_bound80_h03", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", gate="ma200_slope", hi_w=0.80, hyst=0.30))
    add("H2_dual_bound80_h03", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", gate="dual_mom", hi_w=0.80, hyst=0.30))
    add("H3_both50_hyst030", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", both_bear_cash_frac=0.5, hyst=0.30))
    add("H4_both100_hyst030", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", both_bear_cash_frac=1.0, hyst=0.30))
    add("H5_both100_b80_h03", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", both_bear_cash_frac=1.0, hi_w=0.80, hyst=0.30))
    add("H6_dual_smz5_h03", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", gate="dual_mom", smooth_z=5, hyst=0.30))
    add("H7_slope_smz5_b80_h03", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", gate="ma200_slope", smooth_z=5, hi_w=0.80, hyst=0.30))
    add("H8_dual_100_h03", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", gate="dual_mom", hi_w=1.0, hyst=0.30))
    add("H9_slope_100_h03", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", gate="ma200_slope", hi_w=1.0, hyst=0.30))
    add("H10_both100_smz5_h03", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", both_bear_cash_frac=1.0, smooth_z=5, hyst=0.30))
    add("H11_both100_b70_h03", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", both_bear_cash_frac=1.0, hi_w=0.70, hyst=0.30))
    add("H12_slope_b80_h03_2step", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", gate="ma200_slope", hi_w=0.80, hyst=0.30), two_step=True)
    add("H13_pct_both100_h01", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", use_pct_rank=True, both_bear_cash_frac=1.0, hyst=0.10))
    add("H14_oh075_both100_h03", lambda i: make_core_fn(feats3, "QQQ", "BRK.B", overheat_th=0.75, both_bear_cash_frac=1.0, hyst=0.30))

    print("=== [A] 27-Year Improvement Tournament (2000-03 ~ 2026-12, 5-day mean D1/5/10/15/20) ===")
    print(f"{'Candidate':<26} | {'Pre00-13 C/M/S':<19} | {'Post13-26 C/M/S':<18} | {'FullCAGR':>7} {'MDD%':>6} {'Shp':>5} {'Cal':>5} | {'TaxC%':>5} {'Sw':>4} {'TO%':>4} {'BIL%':>4}")
    print("-" * 124)
    for r in results:
        print_row(r)

    # Family 3: Single-company BRK.B risk reduction (IWD from 2000-05 -> common start 2004-02 for fair comparison with VTV!)
    d_f3, p_f3 = sc.load_aligned_universe({"QQQ": qqq_sp, "BRK.B": brkb, "IWD": iwd, "VTV": vtv, "BIL": bil_sp})
    f_f3 = sc.compute_rolling_features(d_f3, p_f3, ("QQQ", "BRK.B", "IWD", "VTV"), short_ma=50, long_ma=200, lookback_years=3)
    st_f3 = dt.date(2007, 10, 1)  # Earliest valid date after VTV 2004-01-30 + MA200 + 3Y!
    f3_results = []
    for name, all_tk, factory in [
        ("F3_ref_Q_BRKB", ("QQQ", "BRK.B", "BIL"), lambda i: make_core_fn(f_f3, "QQQ", "BRK.B")),
        ("F3a_Q_50BRK_50IWD", ("QQQ", "BRK.B", "IWD", "BIL"), lambda i: make_core_fn(f_f3, "QQQ", "BRK.B", tb_split=("IWD", 0.5))),
        ("F3b_Q_50BRK_50VTV", ("QQQ", "BRK.B", "VTV", "BIL"), lambda i: make_core_fn(f_f3, "QQQ", "BRK.B", tb_split=("VTV", 0.5))),
        ("F3c_Q_pure_IWD", ("QQQ", "IWD", "BIL"), lambda i: make_core_fn(f_f3, "QQQ", "IWD")),
        ("F3d_Q_pure_VTV", ("QQQ", "VTV", "BIL"), lambda i: make_core_fn(f_f3, "QQQ", "VTV")),
        ("F3e_both100_h03_50VTV", ("QQQ", "BRK.B", "VTV", "BIL"), lambda i: make_core_fn(f_f3, "QQQ", "BRK.B", both_bear_cash_frac=1.0, hyst=0.30, tb_split=("VTV", 0.5))),
        ("F3f_dual_h03_50VTV", ("QQQ", "BRK.B", "VTV", "BIL"), lambda i: make_core_fn(f_f3, "QQQ", "BRK.B", gate="dual_mom", hyst=0.30, tb_split=("VTV", 0.5))),
        ("F3g_slope_b80_h03_50VTV", ("QQQ", "BRK.B", "VTV", "BIL"), lambda i: make_core_fn(f_f3, "QQQ", "BRK.B", gate="ma200_slope", hi_w=0.80, hyst=0.30, tb_split=("VTV", 0.5))),
        ("F3h_EQ_Q_VTV_BRK", ("QQQ", "BRK.B", "VTV", "BIL"), lambda i: (lambda s, w: {"QQQ": 0.5, "BRK.B": 0.25, "VTV": 0.25})),
    ]:
        f3_results.append(evaluate_candidate(name, d_f3, p_f3, all_tk, factory, st_f3))

    print(f"\n=== [B] Single-Company BRK.B Diversification Check ({st_f3} ~ {d_f3[-1]}, 5-day mean) ===")
    print(f"{'Candidate':<26} | {'Pre07-13 C/M/S':<19} | {'Post13-26 C/M/S':<18} | {'FullCAGR':>7} {'MDD%':>6} {'Shp':>5} {'Cal':>5} | {'TaxC%':>5} {'Sw':>4} {'TO%':>4} {'BIL%':>4}")
    print("-" * 124)
    for r in f3_results:
        print_row(r)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps({"tournament_27y": results, "family3_vtv_2007": f3_results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved tournament JSON: {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
