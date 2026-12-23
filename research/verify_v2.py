"""Step 1: Verify V2 (50% Core + 50% Tactical Regime-Gated Contrarian).

Computes:
1. Stationary block-bootstrap (B=2000, block=21d, seed=42) of (V2 - EQ) and (V2 - B0)
   on Pre-2013 (2000-03~2013-11), Post-2013 (2013-12~2026-12), and Full 27Y.
2. Exact Untouched Buy-and-Hold Core (25% QQQ + 25% BRK.B never rebalanced) +
   50% Tactical Sleeve under Korean 22% overseas stock capital gains tax
   ($1,800/yr deduction, annual year-end settlement, same-year loss offset)
   vs Rebalanced Core V2, EQ(Q+B), B0, B&H QQQ, and B&H BRK.B.
3. Exact Sub-Regime Breakdown (Dot-Com, GFC, COVID, Inflation Bear, AI/Rate Rotation).

Saves results to output/v2_verification.json.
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

EVAL_DAYS = (1, 5, 10, 15, 20)
PRE_END = dt.date(2013, 11, 29)
OUT_JSON = ROOT / "output" / "v2_verification.json"


def make_v2_tactical_fn(feats, ta="QQQ", tb="BRK.B", cash="BIL", disp_buf=0.01, hyst=0.30):
    """Stateful V2 tactical 100%-sleeve policy (applied to the 50% tactical sleeve)."""
    state = {"ha": None, "hb": None}

    def update_health(t: str, key: str, sig_i: int) -> bool:
        d = feats[t]["disp"][sig_i]
        if d is None:
            return True
        if state[key] is None:
            state[key] = d >= 0.0
            return state[key]
        if state[key]:
            if d < -disp_buf:
                state[key] = False
        else:
            if d > disp_buf:
                state[key] = True
        return state[key]

    def fn(sig_i: int, cur_w: dict[str, float]) -> dict[str, float]:
        za = feats[ta]["rz"][sig_i]
        zb = feats[tb]["rz"][sig_i]
        if za is None or zb is None:
            return {ta: 0.5, tb: 0.5, cash: 0.0}
        ha = update_health(ta, "ha", sig_i)
        hb = update_health(tb, "hb", sig_i)
        if ha and hb:
            best = ta if za <= zb else tb
            cur_win = (
                ta if cur_w.get(ta, 0.0) > cur_w.get(tb, 0.0) + 0.1
                else (tb if cur_w.get(tb, 0.0) > cur_w.get(ta, 0.0) + 0.1 else None)
            )
            if hyst > 0 and cur_win in (ta, tb) and cur_win != best:
                zb_v = za if best == ta else zb
                zc_v = za if cur_win == ta else zb
                if zb_v >= zc_v - hyst:
                    best = cur_win
            return {best: 1.0}
        if ha and not hb:
            return {ta: 1.0}
        if hb and not ha:
            return {tb: 1.0}
        return {cash: 1.0}

    return fn


def make_v2_combined_fn(feats, ta="QQQ", tb="BRK.B", cash="BIL", core_frac=0.50, disp_buf=0.01, hyst=0.30):
    """Combined single-portfolio V2 policy (monthly rebalances Core drift back to 25/25)."""
    state = {"ha": None, "hb": None}

    def update_health(t: str, key: str, sig_i: int) -> bool:
        d = feats[t]["disp"][sig_i]
        if d is None:
            return True
        if state[key] is None:
            state[key] = d >= 0.0
            return state[key]
        if state[key]:
            if d < -disp_buf:
                state[key] = False
        else:
            if d > disp_buf:
                state[key] = True
        return state[key]

    def fn(sig_i: int, cur_w: dict[str, float]) -> dict[str, float]:
        za = feats[ta]["rz"][sig_i]
        zb = feats[tb]["rz"][sig_i]
        if za is None or zb is None:
            return {ta: 0.5, tb: 0.5, cash: 0.0}
        ha = update_health(ta, "ha", sig_i)
        hb = update_health(tb, "hb", sig_i)
        if ha and hb:
            best = ta if za <= zb else tb
            cur_win = (
                ta if cur_w.get(ta, 0.0) > cur_w.get(tb, 0.0) + 0.05
                else (tb if cur_w.get(tb, 0.0) > cur_w.get(ta, 0.0) + 0.05 else None)
            )
            if hyst > 0 and cur_win in (ta, tb) and cur_win != best:
                zb_v = za if best == ta else zb
                zc_v = za if cur_win == ta else zb
                if zb_v >= zc_v - hyst:
                    best = cur_win
            tact = {ta: 1.0 if best == ta else 0.0, tb: 1.0 if best == tb else 0.0, cash: 0.0}
        elif ha and not hb:
            tact = {ta: 1.0, tb: 0.0, cash: 0.0}
        elif hb and not ha:
            tact = {ta: 0.0, tb: 1.0, cash: 0.0}
        else:
            tact = {ta: 0.0, tb: 0.0, cash: 1.0}
        return {
            ta: core_frac * 0.5 + (1.0 - core_frac) * tact[ta],
            tb: core_frac * 0.5 + (1.0 - core_frac) * tact[tb],
            cash: (1.0 - core_frac) * tact[cash],
        }

    return fn


def sim_untouched_core_v2(dates, prices, feats, day_n, eval_start, eval_end=None, initial_capital=100_000.0):
    """Exact separate-account Core (25% QQQ + 25% BRK.B pure B&H, NEVER sold) + 50% Tactical.

    Korean 22% tax is settled annually ONLY on the Tactical sleeve's realized gains (single
    $1,800/yr deduction), while Core compounds tax-deferred until final liquidation.
    """
    sched = sc.monthly_rebalance_indices(dates, day_n)
    # 50% Core: two independent B&H sleeves ($25k QQQ, $25k BRK.B)
    core_q = sc.simulate_weighted_portfolio(
        "CoreQ", dates, prices, ("QQQ", "BRK.B", "BIL"), "BIL",
        sched, lambda s, w: {"QQQ": 1.0}, eval_start, eval_end,
        initial_capital=initial_capital * 0.25, tax_rate=0.0,
    )
    core_b = sc.simulate_weighted_portfolio(
        "CoreB", dates, prices, ("QQQ", "BRK.B", "BIL"), "BIL",
        sched, lambda s, w: {"BRK.B": 1.0}, eval_start, eval_end,
        initial_capital=initial_capital * 0.25, tax_rate=0.0,
    )
    # 50% Tactical: full Korean 22% tax with the single $1,800/yr deduction
    tact = sc.simulate_weighted_portfolio(
        "Tact", dates, prices, ("QQQ", "BRK.B", "BIL"), "BIL",
        sched, make_v2_tactical_fn(feats), eval_start, eval_end,
        initial_capital=initial_capital * 0.50,
    )
    sim_dates = tact.dates
    years = max((sim_dates[-1] - sim_dates[0]).days / 365.25, 1e-9)

    pre_tax_eq = [q + b + t for q, b, t in zip(core_q.equities, core_b.equities, tact.equities)]
    # Core untouched basis (including 0.07% buy fee)
    core_basis = initial_capital * 0.50
    core_end = core_q.equities[-1] + core_b.equities[-1]
    core_end_tax = max(0.0, core_end - core_basis) * sc.DEFAULT_TAX_RATE

    ongoing_end = core_end + tact.post_tax_ongoing_end
    liq_end = (core_end - core_end_tax) + tact.post_tax_liq_end
    total_tax = core_end_tax + tact.total_tax_paid

    return {
        "dates": sim_dates,
        "equities": pre_tax_eq,
        "pre_tax_cagr": (pre_tax_eq[-1] / initial_capital) ** (1.0 / years) - 1.0,
        "ongoing_after_tax_cagr": (ongoing_end / initial_capital) ** (1.0 / years) - 1.0,
        "liq_after_tax_cagr": (liq_end / initial_capital) ** (1.0 / years) - 1.0,
        "liq_end": liq_end,
        "total_tax": total_tax,
        "tact_switches": tact.switch_count,
        "tact_turnover_ann": tact.total_turnover / years,
    }


def main() -> int:
    qqq_sp, _ = sc.build_spliced_qqq()
    bil_sp, _ = sc.build_spliced_bil()
    brkb = sc.load_stress_bars("BRK.B")
    dates, prices = sc.load_aligned_universe({"QQQ": qqq_sp, "BRK.B": brkb, "BIL": bil_sp})
    feats = sc.compute_rolling_features(dates, prices, ("QQQ", "BRK.B"), short_ma=50, long_ma=200, lookback_years=3)

    eval_start = sc.PRE_START
    eval_end = dates[-1]
    s_i = next(i for i, d in enumerate(dates) if d >= eval_start)
    bil_eval = prices["BIL"][s_i:]

    # Untouched Core V2 vs Combined V2 vs EQ vs B0
    untouched_27 = [sim_untouched_core_v2(dates, prices, feats, dn, eval_start) for dn in EVAL_DAYS]
    untouched_13 = [sim_untouched_core_v2(dates, prices, feats, dn, sc.SPLIT_DATE) for dn in EVAL_DAYS]

    comb_27 = [
        sc.simulate_weighted_portfolio(
            f"V2c_{dn}", dates, prices, ("QQQ", "BRK.B", "BIL"), "BIL",
            sc.monthly_rebalance_indices(dates, dn), make_v2_combined_fn(feats), eval_start,
        )
        for dn in EVAL_DAYS
    ]
    eq_27 = [
        sc.simulate_weighted_portfolio(
            f"EQ_{dn}", dates, prices, ("QQQ", "BRK.B", "BIL"), "BIL",
            sc.monthly_rebalance_indices(dates, dn), lambda s, w: {"QQQ": 0.5, "BRK.B": 0.5}, eval_start,
        )
        for dn in EVAL_DAYS
    ]
    b0_27 = [
        sc.simulate_weighted_portfolio(
            f"B0_{dn}", dates, prices, ("QQQ", "BRK.B", "BIL"), "BIL",
            sc.monthly_rebalance_indices(dates, dn),
            lambda s, w: {min(("QQQ", "BRK.B"), key=lambda t: feats[t]["rz"][s]): 1.0} if all(feats[t]["rz"][s] is not None for t in ("QQQ", "BRK.B")) else {"QQQ": 0.5, "BRK.B": 0.5},
            eval_start,
        )
        for dn in EVAL_DAYS
    ]

    # Exact metrics table
    print("=== [1] Untouched Core (50% Pure B&H) + 50% Tactical V2 (5-day mean) ===")
    tax_summary = {}
    for label, outs in (
        ("V2 Untouched Core (00~26)", untouched_27),
        ("V2 Untouched Core (13~26)", untouched_13),
    ):
        st_d = eval_start if "00~26" in label else sc.SPLIT_DATE
        bil_s = prices["BIL"][next(i for i, d in enumerate(dates) if d >= st_d):]
        ms = [sc.slice_metrics(o["dates"], o["equities"], bil_s, st_d, eval_end) for o in outs]
        row = {
            "pre_tax_cagr": statistics.mean(m["cagr"] for m in ms),
            "mdd": statistics.mean(m["mdd"] for m in ms),
            "sharpe": statistics.mean(m["sharpe"] for m in ms),
            "calmar": statistics.mean(m["calmar"] for m in ms),
            "ongoing_after_tax_cagr": statistics.mean(o["ongoing_after_tax_cagr"] for o in outs),
            "liq_after_tax_cagr": statistics.mean(o["liq_after_tax_cagr"] for o in outs),
            "total_tax": statistics.mean(o["total_tax"] for o in outs),
            "tact_switches": statistics.mean(o["tact_switches"] for o in outs),
        }
        tax_summary[label] = row
        print(
            f"  {label}: Pre={row['pre_tax_cagr']*100:.2f}% | MDD={row['mdd']*100:.2f}% | Shp={row['sharpe']:.3f} | "
            f"Cal={row['calmar']:.3f} | OngoingTax={row['ongoing_after_tax_cagr']*100:.2f}% | "
            f"LiqTax={row['liq_after_tax_cagr']*100:.2f}% (Tax=${row['total_tax']:,.0f}, TactSw={row['tact_switches']:.1f})"
        )

    print("\n=== [2] Comparison on Full 27Y (00~26, 5-day mean) ===")
    for lbl, outs in (("V2 Rebalanced Core", comb_27), ("EQ(Q+B)", eq_27), ("B0 Baseline", b0_27)):
        ms = [sc.slice_metrics(o.dates, o.equities, bil_eval, eval_start, eval_end) for o in outs]
        print(
            f"  {lbl:<20}: Pre={statistics.mean(m['cagr'] for m in ms)*100:.2f}% | "
            f"MDD={statistics.mean(m['mdd'] for m in ms)*100:.2f}% | "
            f"Shp={statistics.mean(m['sharpe'] for m in ms):.3f} | "
            f"Cal={statistics.mean(m['calmar'] for m in ms):.3f} | "
            f"LiqTax={statistics.mean(o.post_tax_liq_cagr for o in outs)*100:.2f}%"
        )

    # Also compare Untouched EQ (25/25 pure B&H never rebalanced!) on 00~26
    eq_bh_q = sc.simulate_weighted_portfolio("Q", dates, prices, ("QQQ", "BRK.B", "BIL"), "BIL", sc.monthly_rebalance_indices(dates, 1), lambda s, w: {"QQQ": 1.0}, eval_start, initial_capital=50_000.0)
    eq_bh_b = sc.simulate_weighted_portfolio("B", dates, prices, ("QQQ", "BRK.B", "BIL"), "BIL", sc.monthly_rebalance_indices(dates, 1), lambda s, w: {"BRK.B": 1.0}, eval_start, initial_capital=50_000.0)
    eq_bh_eq = [q + b for q, b in zip(eq_bh_q.equities, eq_bh_b.equities)]
    m_eqbh = sc.slice_metrics(eq_bh_q.dates, eq_bh_eq, bil_eval, eval_start, eval_end)
    liq_eqbh = (eq_bh_eq[-1] - max(0.0, eq_bh_eq[-1] - 100_000.0 - 1800.0) * 0.22)
    eqbh_tax_cagr = (liq_eqbh / 100_000.0) ** (1.0 / m_eqbh["years"]) - 1.0
    print(f"  {'Untouched 50/50 B&H':<20}: Pre={m_eqbh['cagr']*100:.2f}% | MDD={m_eqbh['mdd']*100:.2f}% | Shp={m_eqbh['sharpe']:.3f} | Cal={m_eqbh['calmar']:.3f} | LiqTax={eqbh_tax_cagr*100:.2f}%")

    # Bootstrap: V2 (Untouched Core) vs EQ(Q+B), and V2 vs B0
    print("\n=== [3] Stationary Block Bootstrap (B=2000, block=21d, 5-day mean) ===")
    boot = {}
    for pname, ps, pe in (
        ("Pre-2013 (00~13)", eval_start, PRE_END),
        ("Post-2013 (13~26)", sc.SPLIT_DATE, eval_end),
        ("Full 27Y (00~26)", eval_start, eval_end),
    ):
        idxs = [i for i, d in enumerate(untouched_27[0]["dates"]) if ps <= d <= pe]
        diff_eq = [
            statistics.mean(o["equities"][idxs[k]] / o["equities"][idxs[k - 1]] - 1.0 for o in untouched_27)
            - statistics.mean(o.equities[idxs[k]] / o.equities[idxs[k - 1]] - 1.0 for o in eq_27)
            for k in range(1, len(idxs))
        ]
        diff_b0 = [
            statistics.mean(o["equities"][idxs[k]] / o["equities"][idxs[k - 1]] - 1.0 for o in untouched_27)
            - statistics.mean(o.equities[idxs[k]] / o.equities[idxs[k - 1]] - 1.0 for o in b0_27)
            for k in range(1, len(idxs))
        ]
        br_eq = sc.stationary_block_bootstrap(diff_eq, n_boot=2000, avg_block=21, seed=42)
        br_b0 = sc.stationary_block_bootstrap(diff_b0, n_boot=2000, avg_block=21, seed=42)
        print(f"  {pname:<18} V2-EQ: alpha={br_eq['ann_alpha']*100:+.2f}%, IR={br_eq['ir']:.3f}, t={br_eq['t_stat']:.2f}, p(1s)={br_eq['p_one_sided']:.4f}")
        print(f"  {'':<18} V2-B0: alpha={br_b0['ann_alpha']*100:+.2f}%, IR={br_b0['ir']:.3f}, t={br_b0['t_stat']:.2f}, p(1s)={br_b0['p_one_sided']:.4f}")
        boot[pname] = {"V2_vs_EQ": br_eq, "V2_vs_B0": br_b0}

    # Sub-regime breakdown (V2 Untouched Core vs B0 vs EQ)
    print("\n=== [4] Sub-Regime Breakdown (V2 Untouched Core vs B0 vs EQ) ===")
    sub = {}
    for rname, rs, re in sc.SUB_REGIMES:
        mv = [sc.slice_metrics(o["dates"], o["equities"], bil_eval, rs, re) for o in untouched_27]
        mb = [sc.slice_metrics(o.dates, o.equities, bil_eval, rs, re) for o in b0_27]
        me = [sc.slice_metrics(o.dates, o.equities, bil_eval, rs, re) for o in eq_27]
        v_tot, v_mdd = statistics.mean(m["total_return"] for m in mv), statistics.mean(m["mdd"] for m in mv)
        b_tot, b_mdd = statistics.mean(m["total_return"] for m in mb), statistics.mean(m["mdd"] for m in mb)
        e_tot, e_mdd = statistics.mean(m["total_return"] for m in me), statistics.mean(m["mdd"] for m in me)
        print(f"  {rname:<18} V2={v_tot*100:>+6.1f}% (MDD {v_mdd*100:>5.1f}%) | B0={b_tot*100:>+6.1f}% (MDD {b_mdd*100:>5.1f}%) | EQ={e_tot*100:>+6.1f}% (MDD {e_mdd*100:>5.1f}%)")
        sub[rname] = {"V2_tot": v_tot, "V2_mdd": v_mdd, "B0_tot": b_tot, "B0_mdd": b_mdd, "EQ_tot": e_tot, "EQ_mdd": e_mdd}

    OUT_JSON.write_text(
        json.dumps({"tax_summary": tax_summary, "untouched_50_50_bh": {"cagr": m_eqbh["cagr"], "mdd": m_eqbh["mdd"], "sharpe": m_eqbh["sharpe"], "calmar": m_eqbh["calmar"], "liq_after_tax_cagr": eqbh_tax_cagr}, "bootstrap": boot, "sub_regimes": sub}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
