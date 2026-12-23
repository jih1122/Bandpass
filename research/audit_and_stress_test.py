"""Phase 2: 27-year stress test, Dot-Com/GFC forensic audit, placebo test, and implementation friction audit.

Saves full structured output to output/stress_audit.json and prints summary tables.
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

OUT_JSON = ROOT / "output" / "stress_audit.json"
EVAL_DAYS = (1, 5, 10, 15, 20)


def make_argmin_fn(feats, tickers, cash_ticker, threshold=math.inf):
    def fn(sig_i, cur_w):
        z_map = {t: feats[t]["rz"][sig_i] for t in tickers}
        if any(v is None for v in z_map.values()):
            return {t: 1.0 / len(tickers) for t in tickers}
        winner = min(z_map, key=lambda t: z_map[t])
        if z_map[winner] > threshold:
            return {cash_ticker: 1.0}
        return {winner: 1.0}
    return fn


def avg_metrics_across_days(outputs, bil_prices, start, end):
    ms = [sc.slice_metrics(o.dates, o.equities, bil_prices, start, end) for o in outputs]
    ms = [m for m in ms if m is not None]
    return {
        "cagr": statistics.mean(m["cagr"] for m in ms),
        "vol": statistics.mean(m["vol"] for m in ms),
        "mdd": statistics.mean(m["mdd"] for m in ms),
        "sharpe": statistics.mean(m["sharpe"] for m in ms),
        "calmar": statistics.mean(m["calmar"] for m in ms),
        "total_return": statistics.mean(m["total_return"] for m in ms),
        "post_tax_liq_cagr": statistics.mean(o.post_tax_liq_cagr for o in outputs),
        "switches": statistics.mean(o.switch_count for o in outputs),
        "turnover_ann": statistics.mean(o.total_turnover / max(m["years"], 1e-9) for o, m in zip(outputs, ms)) if len(outputs) == len(ms) else 0.0,
    }


def main() -> int:
    qqq_sp, qqq_anchor = sc.build_spliced_qqq()
    bil_sp, bil_anchor = sc.build_spliced_bil()
    brkb = sc.load_stress_bars("BRK.B")

    # Verify splice smoothness
    q_dates = sorted(qqq_sp.keys())
    qi = q_dates.index(qqq_anchor)
    qqq_splice_ret = qqq_sp[q_dates[qi]] / qqq_sp[q_dates[qi - 1]] - 1.0
    b_dates = sorted(bil_sp.keys())
    bi = b_dates.index(bil_anchor)
    bil_splice_ret = bil_sp[b_dates[bi]] / bil_sp[b_dates[bi - 1]] - 1.0
    print(f"Splice audit: QQQ anchor {qqq_anchor} 1d ret={qqq_splice_ret*100:+.4f}% | BIL anchor {bil_anchor} 1d ret={bil_splice_ret*100:+.4f}%")
    if abs(qqq_splice_ret) > 0.15 or abs(bil_splice_ret) > 0.02:
        raise RuntimeError("Anomalous splice jump detected!")

    dates, prices = sc.load_aligned_universe({"QQQ": qqq_sp, "BRK.B": brkb, "BIL": bil_sp})
    print(f"Core aligned universe: {len(dates)} rows ({dates[0]} .. {dates[-1]})")
    # Sanity check max 1d move in aligned QQQ, BRK.B, BIL
    for k in ("QQQ", "BRK.B", "BIL"):
        p = prices[k]
        mj, jd = max((abs(p[i] / p[i - 1] - 1.0), dates[i]) for i in range(1, len(p)))
        print(f"  {k:<5} max 1d move: {mj*100:.2f}% on {jd}")

    feats = sc.compute_rolling_features(dates, prices, ("QQQ", "BRK.B"), short_ma=50, long_ma=200, lookback_years=3)
    eval_start = sc.PRE_START
    eval_end = dates[-1]
    pre_end = dt.date(2013, 11, 29)
    post_start = sc.SPLIT_DATE

    # Slice BIL array matching eval_start..eval_end
    s_i = next(i for i, d in enumerate(dates) if d >= eval_start)
    bil_eval = prices["BIL"][s_i:]

    def run_set(threshold=math.inf, fee=sc.DEFAULT_BUY_FEE, delay=0, feats_use=feats):
        outs = []
        for dn in EVAL_DAYS:
            sched = sc.monthly_rebalance_indices(dates, dn, delay_days=delay)
            outs.append(
                sc.simulate_weighted_portfolio(
                    name=f"B0_D{dn}", dates=dates, prices=prices,
                    all_tickers=("QQQ", "BRK.B", "BIL"), cash_ticker="BIL",
                    schedule=sched, weight_fn=make_argmin_fn(feats_use, ("QQQ", "BRK.B"), "BIL", threshold),
                    eval_start=eval_start, buy_fee=fee, sell_fee=fee,
                )
            )
        return outs

    b0_outs = run_set(threshold=math.inf)
    b0_oh_outs = run_set(threshold=0.5)
    eq_outs = [
        sc.simulate_weighted_portfolio(
            name=f"EQ_D{dn}", dates=dates, prices=prices,
            all_tickers=("QQQ", "BRK.B", "BIL"), cash_ticker="BIL",
            schedule=sc.monthly_rebalance_indices(dates, dn),
            weight_fn=lambda s, w: {"QQQ": 0.5, "BRK.B": 0.5},
            eval_start=eval_start,
        )
        for dn in EVAL_DAYS
    ]
    bh_qqq = sc.simulate_weighted_portfolio(
        "B&H QQQ", dates, prices, ("QQQ", "BRK.B", "BIL"), "BIL",
        sc.monthly_rebalance_indices(dates, 1), lambda s, w: {"QQQ": 1.0}, eval_start,
    )
    bh_brk = sc.simulate_weighted_portfolio(
        "B&H BRK.B", dates, prices, ("QQQ", "BRK.B", "BIL"), "BIL",
        sc.monthly_rebalance_indices(dates, 1), lambda s, w: {"BRK.B": 1.0}, eval_start,
    )
    bh_bil = sc.simulate_weighted_portfolio(
        "B&H BIL", dates, prices, ("QQQ", "BRK.B", "BIL"), "BIL",
        sc.monthly_rebalance_indices(dates, 1), lambda s, w: {"BIL": 1.0}, eval_start,
    )

    # [1] Pre-2013 vs Post-2013 vs Full 27Y
    print("\n=== [1] 27-Year Spliced Evaluation (2000-03 ~ 2026-12, MA50/200, 3Y Robust Z, 0.07% fee) ===")
    periods = [
        ("Pre-2013 OOS (00~13)", eval_start, pre_end),
        ("Post-2013 IS (13~26)", post_start, eval_end),
        ("Full 27Y (00~26)", eval_start, eval_end),
    ]
    summary_periods = {}
    for pname, ps, pe in periods:
        print(f"\n  -- {pname} --")
        print(f"  {'Strategy':<20} {'CAGR%':>7} {'Vol%':>6} {'MDD%':>8} {'Sharpe':>7} {'Calmar':>7} {'TotRet%':>9}")
        pdict = {}
        rows = [
            ("B0 5d-mean (+inf)", avg_metrics_across_days(b0_outs, bil_eval, ps, pe)),
            ("B0 D5 (+inf)", sc.slice_metrics(b0_outs[1].dates, b0_outs[1].equities, bil_eval, ps, pe)),
            ("B0 D10 (+inf)", sc.slice_metrics(b0_outs[2].dates, b0_outs[2].equities, bil_eval, ps, pe)),
            ("B0+OH 5d-mean (0.5)", avg_metrics_across_days(b0_oh_outs, bil_eval, ps, pe)),
            ("EQ(Q+B) 5d-mean", avg_metrics_across_days(eq_outs, bil_eval, ps, pe)),
            ("B&H QQQ", sc.slice_metrics(bh_qqq.dates, bh_qqq.equities, bil_eval, ps, pe)),
            ("B&H BRK.B", sc.slice_metrics(bh_brk.dates, bh_brk.equities, bil_eval, ps, pe)),
            ("B&H Spliced BIL", sc.slice_metrics(bh_bil.dates, bh_bil.equities, bil_eval, ps, pe)),
        ]
        for lbl, m in rows:
            print(f"  {lbl:<20} {m['cagr']*100:>6.2f}% {m['vol']*100:>5.2f}% {m['mdd']*100:>7.2f}% {m['sharpe']:>7.3f} {m['calmar']:>7.3f} {m['total_return']*100:>8.1f}%")
            pdict[lbl] = {k: round(v, 5) for k, v in m.items()}
        summary_periods[pname] = pdict

    # [2] Sub-regime breakdown (D10 vs 5d-mean vs EQ vs QQQ vs BRK.B)
    print("\n=== [2] Sub-Regime Breakdown (5-day mean B0 vs B0+OH vs EQ vs QQQ vs BRK.B) ===")
    print(f"  {'Regime':<18} {'B0 Tot%':>8} {'B0 MDD%':>8} {'OH Tot%':>8} {'OH MDD%':>8} {'EQ Tot%':>8} {'QQQ%':>8} {'BRK%':>8} | {'B0-EQ%':>7}")
    sub_regimes = {}
    for rname, rs, re in sc.SUB_REGIMES:
        mb = avg_metrics_across_days(b0_outs, bil_eval, rs, re)
        mo = avg_metrics_across_days(b0_oh_outs, bil_eval, rs, re)
        me = avg_metrics_across_days(eq_outs, bil_eval, rs, re)
        mq = sc.slice_metrics(bh_qqq.dates, bh_qqq.equities, bil_eval, rs, re)
        mk = sc.slice_metrics(bh_brk.dates, bh_brk.equities, bil_eval, rs, re)
        print(
            f"  {rname:<18} {mb['total_return']*100:>+7.1f}% {mb['mdd']*100:>7.1f}% "
            f"{mo['total_return']*100:>+7.1f}% {mo['mdd']*100:>7.1f}% "
            f"{me['total_return']*100:>+7.1f}% {mq['total_return']*100:>+7.1f}% {mk['total_return']*100:>+7.1f}% | "
            f"{(mb['total_return']-me['total_return'])*100:>+6.1f}%"
        )
        sub_regimes[rname] = {"B0": mb, "B0_OH": mo, "EQ": me, "QQQ": mq, "BRK": mk}

    # [3] Exact Dot-Com & GFC switches on D10
    print("\n=== [3] Exact Switches During Dot-Com (2000~2002) & GFC (2007-10~2009-06) — B0 D10 ===")
    d10_out = b0_outs[2]
    for ev in d10_out.events:
        d = ev["date"]
        if ("2000-03" <= d <= "2003-01") or ("2007-10" <= d <= "2009-06"):
            w = max(ev["weights"], key=ev["weights"].get)
            print(f"  {d} (sig {ev['sig_date']}): -> {w:<5} (to={ev['turnover']*100:5.1f}%)")

    # [4] Stationary Block Bootstrap (Strategy - EQ)
    print("\n=== [4] Stationary Block Bootstrap vs EQ(Q+B) (B=2000, block=21d) ===")
    boot_results = {}
    for pname, ps, pe in periods:
        # Use 5-day average daily return curve to remove Day-N luck
        eq_avg_rets = []
        b0_avg_rets = []
        rows_b0 = [(d, e) for d, e in zip(b0_outs[2].dates, b0_outs[2].equities) if ps <= d <= pe]
        idxs = [i for i, d in enumerate(b0_outs[0].dates) if ps <= d <= pe]
        for k in range(1, len(idxs)):
            i0, i1 = idxs[k - 1], idxs[k]
            b0_r = statistics.mean(o.equities[i1] / o.equities[i0] - 1.0 for o in b0_outs)
            eq_r = statistics.mean(o.equities[i1] / o.equities[i0] - 1.0 for o in eq_outs)
            b0_avg_rets.append(b0_r - eq_r)
        br = sc.stationary_block_bootstrap(b0_avg_rets, n_boot=2000, avg_block=21, seed=42)
        d10_diff = [
            (b0_outs[2].equities[idxs[k]] / b0_outs[2].equities[idxs[k - 1]] - 1.0)
            - (eq_outs[2].equities[idxs[k]] / eq_outs[2].equities[idxs[k - 1]] - 1.0)
            for k in range(1, len(idxs))
        ]
        br_d10 = sc.stationary_block_bootstrap(d10_diff, n_boot=2000, avg_block=21, seed=42)
        print(f"  {pname:<22} | 5d-mean: alpha={br['ann_alpha']*100:+.2f}%, IR={br['ir']:.3f}, t={br['t_stat']:.2f}, p(1s)={br['p_one_sided']:.4f}")
        print(f"  {'':<22} | D10    : alpha={br_d10['ann_alpha']*100:+.2f}%, IR={br_d10['ir']:.3f}, t={br_d10['t_stat']:.2f}, p(1s)={br_d10['p_one_sided']:.4f}")
        boot_results[pname] = {"5d_mean": br, "D10": br_d10}

    # [5] Annual Leave-One-Year-Out & concentration (2000..2026)
    print("\n=== [5] Annual Beat Rate & Leave-One-Year-Out (D10, Full 27Y) ===")
    ann_b0 = sc.annual_returns_map(d10_out.dates, d10_out.equities)
    ann_eq = sc.annual_returns_map(eq_outs[2].dates, eq_outs[2].equities)
    ann_diffs = {y: ann_b0[y] - ann_eq[y] for y in ann_b0}
    wins = sum(1 for v in ann_diffs.values() if v > 0)
    print(f"  Beat EQ(Q+B) years: {wins}/{len(ann_diffs)} ({wins/len(ann_diffs)*100:.1f}%)")
    best_yr = max(ann_diffs, key=ann_diffs.get)
    worst_yr = min(ann_diffs, key=ann_diffs.get)
    print(f"  Best active year : {best_yr} ({ann_diffs[best_yr]*100:+.1f}%p | B0={ann_b0[best_yr]*100:+.1f}% vs EQ={ann_eq[best_yr]*100:+.1f}%)")
    print(f"  Worst active year: {worst_yr} ({ann_diffs[worst_yr]*100:+.1f}%p | B0={ann_b0[worst_yr]*100:+.1f}% vs EQ={ann_eq[worst_yr]*100:+.1f}%)")
    # Drop top 1 and top 3 active years CAGR
    log_b0 = {y: math.log(1.0 + v) for y, v in ann_b0.items()}
    log_eq = {y: math.log(1.0 + v) for y, v in ann_eq.items()}
    yrs_sorted_active = sorted(ann_diffs.keys(), key=lambda y: ann_diffs[y], reverse=True)
    for k in (0, 1, 3):
        keep = [y for y in ann_b0 if y not in yrs_sorted_active[:k]]
        c_b0 = math.exp(sum(log_b0[y] for y in keep) / len(keep)) - 1.0
        c_eq = math.exp(sum(log_eq[y] for y in keep) / len(keep)) - 1.0
        print(f"  Excl top-{k} active years ({', '.join(yrs_sorted_active[:k]) or 'none'}): B0={c_b0*100:.2f}% vs EQ={c_eq*100:.2f}% (diff={(c_b0-c_eq)*100:+.2f}%p)")

    # [6] Cross-Pair Placebo Test
    print("\n=== [6] Cross-Pair Generalization (Placebo Test, MA50/200, 3Y Robust Z, 5d-mean vs Pair EQ) ===")
    pairs = [
        ("QQQ / BRK.B", qqq_sp, brkb, "QQQ", "BRK.B"),
        ("IWF / IWD", sc.load_stress_bars("IWF"), sc.load_stress_bars("IWD"), "IWF", "IWD"),
        ("VUG / VTV", sc.load_stress_bars("VUG"), sc.load_stress_bars("VTV"), "VUG", "VTV"),
        ("QQQ / VTV", qqq_sp, sc.load_stress_bars("VTV"), "QQQ", "VTV"),
        ("QQQ / XLP", qqq_sp, sc.load_stress_bars("XLP"), "QQQ", "XLP"),
        ("SPY / IWM", sc.load_stress_bars("SPY"), sc.load_stress_bars("IWM"), "SPY", "IWM"),
    ]
    print(f"  {'Pair':<13} {'Start':<11} {'Strat CAGR':>10} {'EQ CAGR':>8} {'Strat Shp':>9} {'EQ Shp':>7} {'dShp':>7} {'Strat MDD':>9} {'EQ MDD':>8}")
    placebo_results = {}
    for label, map_a, map_b, ta, tb in pairs:
        pdates, pprices = sc.load_aligned_universe({ta: map_a, tb: map_b, "BIL": bil_sp})
        pfeats = sc.compute_rolling_features(pdates, pprices, (ta, tb), short_ma=50, long_ma=200, lookback_years=3)
        first_valid = max(
            next(i for i, v in enumerate(pfeats[ta]["rz"]) if v is not None),
            next(i for i, v in enumerate(pfeats[tb]["rz"]) if v is not None),
        )
        pstart = pdates[min(first_valid + 25, len(pdates) - 1)]
        pbil = pprices["BIL"][next(i for i, d in enumerate(pdates) if d >= pstart):]
        p_outs = [
            sc.simulate_weighted_portfolio(
                label, pdates, pprices, (ta, tb, "BIL"), "BIL",
                sc.monthly_rebalance_indices(pdates, dn),
                make_argmin_fn(pfeats, (ta, tb), "BIL", math.inf), pstart,
            )
            for dn in EVAL_DAYS
        ]
        peq_outs = [
            sc.simulate_weighted_portfolio(
                label + "_EQ", pdates, pprices, (ta, tb, "BIL"), "BIL",
                sc.monthly_rebalance_indices(pdates, dn),
                lambda s, w, a=ta, b=tb: {a: 0.5, b: 0.5}, pstart,
            )
            for dn in EVAL_DAYS
        ]
        ms = avg_metrics_across_days(p_outs, pbil, pstart, pdates[-1])
        me = avg_metrics_across_days(peq_outs, pbil, pstart, pdates[-1])
        print(
            f"  {label:<13} {pstart.isoformat():<11} {ms['cagr']*100:>9.2f}% {me['cagr']*100:>7.2f}% "
            f"{ms['sharpe']:>9.3f} {me['sharpe']:>7.3f} {ms['sharpe']-me['sharpe']:>+7.3f} "
            f"{ms['mdd']*100:>8.1f}% {me['mdd']*100:>7.1f}%"
        )
        placebo_results[label] = {"start": pstart.isoformat(), "strat": ms, "eq": me}

    # [7] Real-world friction, tax, delay, lookback stress tests (Full 27Y, 5-day mean)
    print("\n=== [7] Implementation Stress Tests (Full 27Y, 5-day mean) ===")
    print("  -- Korean 22% Tax (Full-Liquidation CAGR, $100k start, $1,800/yr deduction) --")
    print(f"    B0 5d-mean  : Pre={avg_metrics_across_days(b0_outs, bil_eval, eval_start, eval_end)['cagr']*100:.2f}% -> AfterTax={statistics.mean(o.post_tax_liq_cagr for o in b0_outs)*100:.2f}% (AvgTax=${statistics.mean(o.total_tax_paid for o in b0_outs):,.0f})")
    print(f"    B0 D10      : Pre={sc.slice_metrics(b0_outs[2].dates, b0_outs[2].equities, bil_eval, eval_start, eval_end)['cagr']*100:.2f}% -> AfterTax={b0_outs[2].post_tax_liq_cagr*100:.2f}% (Tax=${b0_outs[2].total_tax_paid:,.0f})")
    print(f"    EQ 5d-mean  : Pre={avg_metrics_across_days(eq_outs, bil_eval, eval_start, eval_end)['cagr']*100:.2f}% -> AfterTax={statistics.mean(o.post_tax_liq_cagr for o in eq_outs)*100:.2f}%")
    print(f"    B&H QQQ     : Pre={sc.slice_metrics(bh_qqq.dates, bh_qqq.equities, bil_eval, eval_start, eval_end)['cagr']*100:.2f}% -> AfterTax={bh_qqq.post_tax_liq_cagr*100:.2f}% (EndTax=${bh_qqq.total_tax_paid:,.0f})")
    print(f"    B&H BRK.B   : Pre={sc.slice_metrics(bh_brk.dates, bh_brk.equities, bil_eval, eval_start, eval_end)['cagr']*100:.2f}% -> AfterTax={bh_brk.post_tax_liq_cagr*100:.2f}% (EndTax=${bh_brk.total_tax_paid:,.0f})")

    print("  -- Slippage / One-Way Fee Stress --")
    fee_stress = {}
    for fee in (0.0007, 0.0015, 0.0030, 0.0050):
        outs = run_set(fee=fee)
        m = avg_metrics_across_days(outs, bil_eval, eval_start, eval_end)
        print(f"    fee={fee*100:.2f}%: CAGR={m['cagr']*100:.2f}%, Sharpe={m['sharpe']:.3f}, MDD={m['mdd']*100:.2f}%")
        fee_stress[f"{fee*100:.2f}%"] = m

    print("  -- Execution Delay Stress (signal t-1 -> execute t+delay) --")
    delay_stress = {}
    for dly in (0, 1, 2, 5):
        outs = run_set(delay=dly)
        m = avg_metrics_across_days(outs, bil_eval, eval_start, eval_end)
        print(f"    delay=+{dly}d: CAGR={m['cagr']*100:.2f}%, Sharpe={m['sharpe']:.3f}, MDD={m['mdd']*100:.2f}%")
        delay_stress[f"+{dly}d"] = m

    print("  -- Lookback Window Sensitivity (2Y, 3Y, 4Y, 5Y) --")
    lb_stress = {}
    for lb in (2, 3, 4, 5):
        lf = sc.compute_rolling_features(dates, prices, ("QQQ", "BRK.B"), short_ma=50, long_ma=200, lookback_years=lb)
        # Note: 5Y lookback starts valid ~2002, so evaluate all on common 2002-06-01..2026-12-21
        lb_start = dt.date(2002, 6, 1)
        lb_bil = prices["BIL"][next(i for i, d in enumerate(dates) if d >= lb_start):]
        outs = [
            sc.simulate_weighted_portfolio(
                f"LB{lb}", dates, prices, ("QQQ", "BRK.B", "BIL"), "BIL",
                sc.monthly_rebalance_indices(dates, dn),
                make_argmin_fn(lf, ("QQQ", "BRK.B"), "BIL", math.inf), lb_start,
            )
            for dn in EVAL_DAYS
        ]
        m = avg_metrics_across_days(outs, lb_bil, lb_start, eval_end)
        print(f"    LB={lb}Y (02~26): CAGR={m['cagr']*100:.2f}%, Sharpe={m['sharpe']:.3f}, MDD={m['mdd']*100:.2f}%, Sw={m['switches']:.1f}")
        lb_stress[f"{lb}Y"] = m

    print("  -- Single-Company BRK.B Instantaneous Tail Shock Test (across all months holding BRK.B) --")
    # Worst-case portfolio drop if BRK.B suffers an idiosyncratic overnight gap shock
    d10_w = d10_out.weights_history
    brk_w_held = [w["BRK.B"] for w in d10_w if w["BRK.B"] > 0.01]
    print(f"    B0 (100/0) BRK.B held {len(brk_w_held)/len(d10_w)*100:.1f}% of days:")
    for shock in (-0.30, -0.50):
        print(f"      If BRK.B gaps {shock*100:.0f}%: 100/0 loss={shock*100:.1f}% | 80/20 loss={shock*0.8*100:.1f}% | 70/30 loss={shock*0.7*100:.1f}% | 50%BRK+50%VTV loss={shock*0.5*100:.1f}%")

    # Save structured JSON
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "splice_audit": {"qqq_anchor": qqq_anchor.isoformat(), "qqq_ret": qqq_splice_ret, "bil_anchor": bil_anchor.isoformat(), "bil_ret": bil_splice_ret},
                "periods": summary_periods,
                "sub_regimes": sub_regimes,
                "bootstrap": boot_results,
                "annual_b0_d10": ann_b0,
                "annual_eq_d10": ann_eq,
                "placebo": placebo_results,
                "fee_stress": fee_stress,
                "delay_stress": delay_stress,
                "lookback_stress": lb_stress,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved audit JSON: {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
