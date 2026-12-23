"""Shared helpers for 27-year stress testing and improvement tournament.

All reads come strictly from ./data/stress/. Production ./data/ is untouched.
Provides:
- Seamless backward splicing of ^NDX -> QQQ (net of 0.20%/yr ER) and ^IRX -> BIL.
- Zero-look-ahead signal builders (t-1 close signal -> t close execution).
- Exact self-financing buy/sell fee accounting.
- Korean 22% overseas stock capital gains tax simulator ($1,800/yr deduction).
- Stationary block-bootstrap p-value for daily active return vs benchmark.
"""

from __future__ import annotations

import datetime as dt
import math
import random
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import backtest as bt
import disparity_softmax as ds

STRESS_DIR = ROOT / "data" / "stress"
QQQ_ER_ANNUAL = 0.0020
DEFAULT_BUY_FEE = 0.0007
DEFAULT_SELL_FEE = 0.0007
DEFAULT_TAX_RATE = 0.22
DEFAULT_ANNUAL_DEDUCTION_USD = 1800.0
DEFAULT_INITIAL_CAPITAL = 100_000.0

PRE_START = dt.date(2000, 3, 1)
SPLIT_DATE = dt.date(2013, 12, 1)
SUB_REGIMES: tuple[tuple[str, dt.date, dt.date], ...] = (
    ("Dot-Com Crash", dt.date(2000, 3, 1), dt.date(2002, 10, 9)),
    ("Value/Pre-GFC", dt.date(2002, 10, 10), dt.date(2007, 10, 9)),
    ("GFC Crash", dt.date(2007, 10, 10), dt.date(2009, 3, 9)),
    ("Post-GFC Bull", dt.date(2009, 3, 10), dt.date(2019, 12, 31)),
    ("COVID 2020", dt.date(2020, 1, 1), dt.date(2020, 12, 31)),
    ("Inflation Bear", dt.date(2021, 1, 1), dt.date(2022, 12, 31)),
    ("AI/Rate Rotation", dt.date(2023, 1, 1), dt.date(2026, 12, 31)),
)


@dataclass(frozen=True)
class SimOutput:
    name: str
    dates: list[dt.date]
    equities: list[float]
    weights_history: list[dict[str, float]]
    events: list[dict[str, object]]
    switch_count: int
    total_turnover: float
    total_fee_paid: float
    cash_days_pct: float
    avg_weights: dict[str, float]
    post_tax_ongoing_end: float
    post_tax_ongoing_cagr: float
    post_tax_liq_end: float
    post_tax_liq_cagr: float
    total_tax_paid: float


def load_stress_bars(key: str) -> dict[dt.date, float]:
    path = STRESS_DIR / f"{key}.csv"
    bars = ds.load_bars_csv(path)
    return {b.date: b.adj_close for b in bars}


def load_stress_close(key: str) -> dict[dt.date, float]:
    path = STRESS_DIR / f"{key}.csv"
    bars = ds.load_bars_csv(path)
    return {b.date: b.close for b in bars}


def build_spliced_qqq() -> tuple[dict[dt.date, float], dt.date]:
    """Splice ^NDX daily returns (minus 0.20%/yr ER) backwards before QQQ inception."""
    ndx = load_stress_bars("NDX")
    qqq = load_stress_bars("QQQ")
    qqq_start = min(qqq.keys())
    spliced: dict[dt.date, float] = dict(qqq)

    # Walk backwards over NDX dates <= qqq_start
    pre_dates = sorted(d for d in ndx if d <= qqq_start)
    if not pre_dates or pre_dates[-1] != qqq_start:
        raise ValueError(f"NDX missing QQQ splice anchor date {qqq_start}")

    anchor_price = qqq[qqq_start]
    cur_val = anchor_price
    er_daily = QQQ_ER_ANNUAL / 252.0
    for i in range(len(pre_dates) - 2, -1, -1):
        d_prev = pre_dates[i]
        d_next = pre_dates[i + 1]
        raw_ret = ndx[d_next] / ndx[d_prev] - 1.0
        net_ret = raw_ret - er_daily
        cur_val = cur_val / (1.0 + net_ret)
        spliced[d_prev] = cur_val

    return spliced, qqq_start


def build_spliced_bil() -> tuple[dict[dt.date, float], dt.date]:
    """Splice ^IRX (13-week T-Bill annualized yield %) backwards before BIL inception.

    Forward-fills ^IRX yields across the ~17 bond-market-only holidays (e.g., Columbus/Veterans Day)
    using the NDX equity trading calendar so no equity trading days are dropped.
    """
    irx_pct = load_stress_close("IRX")
    ndx_dates = sorted(load_stress_bars("NDX").keys())
    bil = load_stress_bars("BIL")
    bil_start = min(bil.keys())
    spliced: dict[dt.date, float] = dict(bil)

    # Forward-fill IRX yields onto equity dates <= bil_start
    filled_yield: dict[dt.date, float] = {}
    last_y: float | None = None
    all_irx_dates = sorted(irx_pct.keys())
    irx_i = 0
    for d in ndx_dates:
        if d > bil_start:
            break
        while irx_i < len(all_irx_dates) and all_irx_dates[irx_i] <= d:
            last_y = max(0.0, irx_pct[all_irx_dates[irx_i]] / 100.0)
            irx_i += 1
        if last_y is not None:
            filled_yield[d] = last_y

    pre_dates = sorted(filled_yield.keys())
    if not pre_dates:
        raise ValueError("IRX has no dates prior to BIL inception")

    cur_val = bil[bil_start]
    if pre_dates[-1] != bil_start:
        cur_val = cur_val / (1.0 + filled_yield[pre_dates[-1]] / 252.0)
        spliced[pre_dates[-1]] = cur_val

    for i in range(len(pre_dates) - 2, -1, -1):
        d_prev = pre_dates[i]
        y = filled_yield[d_prev]
        cur_val = cur_val / (1.0 + y / 252.0)
        spliced[d_prev] = cur_val

    return spliced, bil_start


def load_aligned_universe(
    price_maps: dict[str, dict[dt.date, float]],
    start_date: dt.date | None = None,
    end_date: dt.date | None = None,
) -> tuple[list[dt.date], dict[str, list[float]]]:
    common = set.intersection(*(set(m.keys()) for m in price_maps.values()))
    if start_date is not None:
        common = {d for d in common if d >= start_date}
    if end_date is not None:
        common = {d for d in common if d <= end_date}
    dates = sorted(common)
    if not dates:
        raise ValueError("No overlapping dates for universe.")
    return dates, {k: [price_maps[k][d] for d in dates] for k in price_maps}


def compute_rolling_features(
    dates: Sequence[dt.date],
    prices: dict[str, list[float]],
    risky_tickers: Sequence[str],
    short_ma: int = 50,
    long_ma: int = 200,
    lookback_years: int = 3,
) -> dict[str, dict[str, list[float | None]]]:
    """Precompute MA, disparity, robust Z, percentile rank, 12M return, MA200 slope."""
    n = len(dates)
    feats: dict[str, dict[str, list[float | None]]] = {}

    for t in risky_tickers:
        p = prices[t]
        prefix = [0.0]
        for v in p:
            prefix.append(prefix[-1] + v)

        ma_s: list[float | None] = [None] * n
        ma_l: list[float | None] = [None] * n
        disp: list[float | None] = [None] * n
        ret_12m: list[float | None] = [None] * n
        ma_l_slope20: list[float | None] = [None] * n
        rz: list[float | None] = [None] * n
        pct_rank: list[float | None] = [None] * n

        for i in range(n):
            if i >= short_ma - 1:
                ma_s[i] = (prefix[i + 1] - prefix[i + 1 - short_ma]) / short_ma
            if i >= long_ma - 1:
                ma_l[i] = (prefix[i + 1] - prefix[i + 1 - long_ma]) / long_ma
                if ma_s[i] is not None and ma_l[i] not in (None, 0.0):
                    disp[i] = (ma_s[i] - ma_l[i]) / ma_l[i]
            if i >= 252:
                ret_12m[i] = p[i] / p[i - 252] - 1.0
            if i >= long_ma - 1 + 20 and ma_l[i - 20] not in (None, 0.0) and ma_l[i] is not None:
                ma_l_slope20[i] = ma_l[i] / ma_l[i - 20] - 1.0

        # Valid disparity start
        first_disp_i = next((i for i, v in enumerate(disp) if v is not None), n)
        start_p = first_disp_i
        for i in range(first_disp_i, n):
            cutoff = ds.subtract_years(dates[i], lookback_years)
            if dates[first_disp_i] > cutoff:
                continue
            while start_p < i and dates[start_p] < cutoff:
                start_p += 1
            win = [disp[j] for j in range(start_p, i + 1) if disp[j] is not None]
            target = disp[i]
            if not win or target is None:
                continue
            _, _, zval = ds.compute_robust_z_score(win, target)
            rz[i] = zval
            le = sum(1 for v in win if v <= target)
            pct_rank[i] = le / len(win)

        feats[t] = {
            "price": p,
            "ma_s": ma_s,
            "ma_l": ma_l,
            "disp": disp,
            "ret_12m": ret_12m,
            "ma_l_slope20": ma_l_slope20,
            "rz": rz,
            "pct_rank": pct_rank,
        }
    return feats


def monthly_rebalance_indices(dates: Sequence[dt.date], day_n: int, delay_days: int = 0) -> list[tuple[int, int]]:
    """Return list of (signal_idx, exec_idx) pairs for monthly Nth trading day.

    Signal is strictly from trading day (Nth - 1); execution is at (Nth + delay_days).
    """
    by_m: dict[tuple[int, int], list[int]] = {}
    for i, d in enumerate(dates):
        by_m.setdefault((d.year, d.month), []).append(i)
    pairs: list[tuple[int, int]] = []
    for _, idxs in sorted(by_m.items()):
        if len(idxs) < day_n:
            continue
        exec_i = idxs[day_n - 1] + delay_days
        sig_i = idxs[day_n - 1] - 1
        if sig_i >= 0 and exec_i < len(dates):
            pairs.append((sig_i, exec_i))
    return pairs


def simulate_weighted_portfolio(
    name: str,
    dates: Sequence[dt.date],
    prices: dict[str, list[float]],
    all_tickers: Sequence[str],
    cash_ticker: str,
    schedule: Sequence[tuple[int, int]],
    weight_fn: Callable[[int, dict[str, float]], dict[str, float]],
    eval_start: dt.date,
    eval_end: dt.date | None = None,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    buy_fee: float = DEFAULT_BUY_FEE,
    sell_fee: float = DEFAULT_SELL_FEE,
    tax_rate: float = DEFAULT_TAX_RATE,
    annual_deduction: float = DEFAULT_ANNUAL_DEDUCTION_USD,
    two_step_switch: bool = False,
) -> SimOutput:
    """Generic exact self-financing multi-asset simulator with Korean 22% tax lot tracking.

    weight_fn(sig_idx, current_weights) -> target_weights dict summing to 1.0 over all_tickers.
    Tax tracking uses proportional average-cost basis per asset with annual year-end settlement
    and same-year loss offsetting across assets.
    """
    start_idx = next(i for i, d in enumerate(dates) if d >= eval_start)
    end_idx = len(dates) - 1 if eval_end is None else max(i for i, d in enumerate(dates) if d <= eval_end)

    sched_by_exec: dict[int, int] = {e: s for s, e in schedule if start_idx <= e <= end_idx}
    prior = [(s, e) for s, e in schedule if e <= start_idx]
    if not prior:
        raise ValueError(f"{name}: no schedule entry <= {eval_start}")
    anchor_sig, _ = prior[-1]

    zero_w = {t: 0.0 for t in all_tickers}
    init_tw_raw = weight_fn(anchor_sig, zero_w)
    init_tw = _normalize_weights(init_tw_raw, all_tickers)

    v_post = initial_capital / (1.0 + buy_fee)
    init_fee = initial_capital - v_post
    holdings = {t: v_post * init_tw[t] for t in all_tickers}
    basis = {t: v_post * init_tw[t] for t in all_tickers}

    # Separate tax-adjusted ledger (identical trades, pays annual realized gains tax at year-end)
    tax_holdings = dict(holdings)
    tax_basis = dict(basis)
    realized_by_year: dict[str, float] = {}
    total_tax_paid = 0.0

    sim_dates: list[dt.date] = [dates[start_idx]]
    equities: list[float] = [v_post]
    w_hist: list[dict[str, float]] = [dict(init_tw)]
    events: list[dict[str, object]] = [
        {"date": dates[start_idx].isoformat(), "sig_date": dates[anchor_sig].isoformat(), "weights": dict(init_tw), "turnover": 1.0, "is_initial": True}
    ]
    total_fee = init_fee
    total_turnover = 0.0
    switch_count = 0
    cash_days = 1 if init_tw.get(cash_ticker, 0.0) >= 0.99 else 0
    cash_weighted_sum = init_tw.get(cash_ticker, 0.0)

    prev_major_weights = dict(init_tw)
    pending_target: dict[str, float] | None = None

    for idx in range(start_idx + 1, end_idx + 1):
        for t in all_tickers:
            ratio = prices[t][idx] / prices[t][idx - 1]
            holdings[t] *= ratio
            tax_holdings[t] *= ratio

        v_pre = sum(holdings.values())
        cur_w = {t: holdings[t] / v_pre for t in all_tickers}

        if idx in sched_by_exec:
            sig_i = sched_by_exec[idx]
            desired = _normalize_weights(weight_fn(sig_i, cur_w), all_tickers)
            if two_step_switch:
                # If shifting fully away from an asset, step 50/50 first, then finish next month
                max_delta = max(abs(desired[t] - cur_w[t]) for t in all_tickers)
                if pending_target is not None and all(abs(pending_target[t] - desired[t]) < 0.05 for t in all_tickers):
                    tw = desired
                    pending_target = None
                elif max_delta > 0.65:
                    tw = _normalize_weights({t: 0.5 * cur_w[t] + 0.5 * desired[t] for t in all_tickers}, all_tickers)
                    pending_target = desired
                else:
                    tw = desired
                    pending_target = None
            else:
                tw = desired

            h_list = [holdings[t] for t in all_tickers]
            tw_list = [tw[t] for t in all_tickers]
            v_after, fee, to = bt.solve_rebalance_value(h_list, tw_list, buy_fee, sell_fee)

            if to > 0.01:
                if max(abs(tw[t] - prev_major_weights[t]) for t in all_tickers) > 0.15:
                    switch_count += 1
                    prev_major_weights = dict(tw)
                total_fee += fee
                total_turnover += to
                holdings = {t: v_after * tw[t] for t in all_tickers}

                # Tax ledger rebalance using average cost basis per asset
                tv_pre = sum(tax_holdings.values())
                tv_after, _, _ = bt.solve_rebalance_value(
                    [tax_holdings[t] for t in all_tickers], tw_list, buy_fee, sell_fee
                )
                yr = dates[idx].isoformat()[:4]
                for t in all_tickers:
                    target_val = tv_after * tw[t]
                    cur_val = tax_holdings[t]
                    if target_val < cur_val - 1e-9 and cur_val > 0.0:
                        sold_val = cur_val - target_val
                        frac = sold_val / cur_val
                        cost_sold = tax_basis[t] * frac
                        # Subtract proportional sell fee from proceeds
                        proceeds = sold_val * (1.0 - sell_fee)
                        realized_by_year[yr] = realized_by_year.get(yr, 0.0) + (proceeds - cost_sold)
                        tax_basis[t] -= cost_sold
                        tax_holdings[t] = target_val
                    elif target_val > cur_val + 1e-9:
                        bought_val = target_val - cur_val
                        tax_basis[t] += bought_val * (1.0 + buy_fee)
                        tax_holdings[t] = target_val
                    else:
                        tax_holdings[t] = target_val

                cur_w = dict(tw)
                events.append(
                    {"date": dates[idx].isoformat(), "sig_date": dates[sig_i].isoformat(), "weights": dict(tw), "turnover": to, "is_initial": False}
                )
                equities.append(v_after)
            else:
                equities.append(v_pre)
        else:
            equities.append(v_pre)

        # Year-end Korean 22% tax settlement (deducted proportionally across holdings)
        yr = dates[idx].isoformat()[:4]
        is_yr_end = (idx == end_idx) or (dates[idx + 1].isoformat()[:4] != yr)
        if is_yr_end and tax_rate > 0.0:
            net_gain = realized_by_year.get(yr, 0.0)
            taxable = max(0.0, net_gain - annual_deduction)
            tax = taxable * tax_rate
            if tax > 0.0:
                tv_now = sum(tax_holdings.values())
                frac_liq = min(1.0, tax / tv_now) if tv_now > 0 else 0.0
                for t in all_tickers:
                    tax_holdings[t] *= 1.0 - frac_liq
                    tax_basis[t] *= 1.0 - frac_liq
                total_tax_paid += tax

        if cur_w.get(cash_ticker, 0.0) >= 0.99:
            cash_days += 1
        cash_weighted_sum += cur_w.get(cash_ticker, 0.0)
        w_hist.append(cur_w)
        sim_dates.append(dates[idx])

    years = max((sim_dates[-1] - sim_dates[0]).days / 365.25, 1e-9)
    tax_end = sum(tax_holdings.values())
    rem_gain = sum(max(0.0, tax_holdings[t] - tax_basis[t]) for t in all_tickers) - annual_deduction
    # If the final year already deducted annual_deduction against realized gains, don't double count
    final_yr = sim_dates[-1].isoformat()[:4]
    if realized_by_year.get(final_yr, 0.0) > 0:
        used_ded = min(annual_deduction, realized_by_year[final_yr])
        rem_gain = sum(tax_holdings[t] - tax_basis[t] for t in all_tickers) - max(0.0, annual_deduction - used_ded)
    else:
        rem_gain = sum(tax_holdings[t] - tax_basis[t] for t in all_tickers) - annual_deduction
    rem_tax = max(0.0, rem_gain) * tax_rate
    tax_liq_end = tax_end - rem_tax

    avg_w = {t: statistics.mean(w[t] for w in w_hist) for t in all_tickers}

    return SimOutput(
        name=name,
        dates=sim_dates,
        equities=equities,
        weights_history=w_hist,
        events=events,
        switch_count=switch_count,
        total_turnover=total_turnover,
        total_fee_paid=total_fee,
        cash_days_pct=cash_weighted_sum / len(w_hist),
        avg_weights=avg_w,
        post_tax_ongoing_end=tax_end,
        post_tax_ongoing_cagr=(tax_end / initial_capital) ** (1.0 / years) - 1.0,
        post_tax_liq_end=tax_liq_end,
        post_tax_liq_cagr=(tax_liq_end / initial_capital) ** (1.0 / years) - 1.0,
        total_tax_paid=total_tax_paid + rem_tax,
    )


def _normalize_weights(w: dict[str, float], all_tickers: Sequence[str]) -> dict[str, float]:
    out = {t: max(0.0, float(w.get(t, 0.0))) for t in all_tickers}
    s = sum(out.values())
    if s <= 0.0:
        raise ValueError("Target weights sum to zero.")
    return {t: out[t] / s for t in all_tickers}


def slice_metrics(
    dates: Sequence[dt.date],
    equities: Sequence[float],
    bil_prices: Sequence[float],
    start: dt.date,
    end: dt.date,
) -> dict[str, float] | None:
    rows = [(d, e, b) for d, e, b in zip(dates, equities, bil_prices) if start <= d <= end]
    if len(rows) < 10:
        return None
    ds_s = [r[0] for r in rows]
    eq_s = [r[1] for r in rows]
    bi_s = [r[2] for r in rows]
    years = max((ds_s[-1] - ds_s[0]).days / 365.25, 1e-9)
    total_ret = eq_s[-1] / eq_s[0] - 1.0
    cagr = (eq_s[-1] / eq_s[0]) ** (1.0 / years) - 1.0
    rets = [eq_s[i] / eq_s[i - 1] - 1.0 for i in range(1, len(eq_s))]
    brets = [bi_s[i] / bi_s[i - 1] - 1.0 for i in range(1, len(bi_s))]
    exc = [r - b for r, b in zip(rets, brets)]
    vol = statistics.stdev(rets) * math.sqrt(252) if len(rets) > 1 else 0.0
    exc_std = statistics.stdev(exc) if len(exc) > 1 else 0.0
    sharpe = (statistics.mean(exc) / exc_std) * math.sqrt(252) if exc_std > 1e-12 else 0.0

    peak = eq_s[0]
    mdd = 0.0
    for v in eq_s:
        if v > peak:
            peak = v
        mdd = min(mdd, v / peak - 1.0)
    calmar = cagr / abs(mdd) if mdd < 0.0 else math.inf
    return {
        "years": years,
        "total_return": total_ret,
        "cagr": cagr,
        "vol": vol,
        "mdd": mdd,
        "sharpe": sharpe,
        "calmar": calmar,
    }


def stationary_block_bootstrap(
    diff_rets: Sequence[float],
    n_boot: int = 2000,
    avg_block: int = 21,
    seed: int = 42,
) -> dict[str, float]:
    """Circular stationary block bootstrap (Politis & Romano) test for mean > 0."""
    n = len(diff_rets)
    if n < 30:
        return {"ann_alpha": 0.0, "ir": 0.0, "t_stat": 0.0, "p_one_sided": 1.0, "p_two_sided": 1.0}
    mean_obs = statistics.mean(diff_rets)
    std_obs = statistics.stdev(diff_rets)
    ann_alpha = mean_obs * 252.0
    te = std_obs * math.sqrt(252.0)
    ir = ann_alpha / te if te > 0 else 0.0
    t_stat = (mean_obs / (std_obs / math.sqrt(n))) if std_obs > 0 else 0.0

    # Center under H0: mean == 0
    centered = [x - mean_obs for x in diff_rets]
    p_new = 1.0 / avg_block
    rng = random.Random(seed)
    ge_one = 0
    ge_two = 0
    abs_obs = abs(mean_obs)

    for _ in range(n_boot):
        s = 0.0
        idx = rng.randrange(n)
        for _ in range(n):
            s += centered[idx]
            if rng.random() < p_new:
                idx = rng.randrange(n)
            else:
                idx = (idx + 1) % n
        bm = s / n
        if bm >= mean_obs:
            ge_one += 1
        if abs(bm) >= abs_obs:
            ge_two += 1

    return {
        "ann_alpha": ann_alpha,
        "te": te,
        "ir": ir,
        "t_stat": t_stat,
        "p_one_sided": (ge_one + 1) / (n_boot + 1),
        "p_two_sided": (ge_two + 1) / (n_boot + 1),
    }


def annual_returns_map(dates: Sequence[dt.date], equities: Sequence[float]) -> dict[str, float]:
    return bt.compute_annual_returns(dates, equities)
