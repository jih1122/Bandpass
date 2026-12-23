"""Monthly argmin Robust Z-Score switching backtest with BIL overheating filter.

Compares:
- 2-asset universe: QQQ, SCHD (+ BIL as risk-free escape asset)
- 3-asset universe: QQQ, SCHD, BRK.B (+ BIL as risk-free escape asset)

Rule on the Nth trading day of each calendar month (default N = 5):
- Signal uses strictly previous trading day's close (t - 1) to prevent look-ahead bias.
- Compute 3-year Robust Z-Score of (MA60 - MA200) / MA200 for each risky asset.
- If min(z_i) > threshold: allocate 100% to BIL (risk-free T-Bill ETF).
  (Set threshold = +inf to disable the overheating filter and stay 100% invested.)
- Otherwise: allocate 100% to argmin_i(z_i).
  Optional hysteresis band delta: when already holding risky asset c and staying
  invested, switch only if min(z_i) < z_c - delta.
- Execute at rebalance day's close (t) with exact buy 0.07% / sell 0.07% fees
  (including trades into/out of BIL).

Sharpe & Sortino are computed using actual BIL daily returns as the risk-free series.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import backtest as bt
import disparity_softmax as ds

CASH_TICKER = "BIL"
UNIVERSE_2A: tuple[str, ...] = ("QQQ", "SCHD")
UNIVERSE_3A: tuple[str, ...] = ("QQQ", "SCHD", "BRK.B")
DEFAULT_THRESHOLDS: tuple[float, ...] = (
    0.0,
    0.25,
    0.5,
    0.75,
    1.0,
    1.25,
    1.5,
    1.75,
    2.0,
    2.5,
    math.inf,
)
DEFAULT_DAYS: tuple[int, ...] = (1, 5, 10, 15, 20)
DEFAULT_BANDS: tuple[float, ...] = (0.0, 0.15, 0.30, 0.50)
DEFAULT_START_DATE = dt.date(2010, 1, 1)
DEFAULT_COMMON_EVAL_START = dt.date(2015, 10, 1)
DEFAULT_SPLIT_DATE = dt.date(2022, 1, 1)
DEFAULT_INITIAL_CAPITAL = 100_000.0
DEFAULT_BUY_FEE = 0.0007
DEFAULT_SELL_FEE = 0.0007


@dataclass(frozen=True)
class ArgminMarketData:
    all_tickers: tuple[str, ...]  # risky tickers + BIL
    risky_tickers: tuple[str, ...]
    cash_ticker: str
    dates: list[dt.date]
    prices: dict[str, list[float]]
    disp_dates: list[dt.date]
    disp_idx_by_date: dict[dt.date, int]
    disp_vals: dict[str, list[float]]
    first_disp_date: dt.date
    sources: dict[str, str]


@dataclass(frozen=True)
class ExcessMetrics:
    start_date: str
    end_date: str
    trading_days: int
    years: float
    total_return: float
    cagr: float
    volatility: float
    mdd: float
    max_dd_duration_days: int
    sharpe_vs_bil: float
    sortino_vs_bil: float
    calmar: float


@dataclass(frozen=True)
class SwitchEvent:
    date: str
    signal_date: str
    is_initial: bool
    chosen_asset: str
    switched: bool
    turnover: float
    fee_paid: float
    portfolio_value_post: float
    min_z: float
    z_scores: dict[str, float]


@dataclass(frozen=True)
class ArgminResult:
    universe_name: str
    label: str
    threshold: float | None
    rebalance_day: int
    hysteresis: float
    metrics: ExcessMetrics
    is_metrics: ExcessMetrics | None
    oos_metrics: ExcessMetrics | None
    switch_count: int
    annualized_turnover: float
    total_fee_paid: float
    time_in_asset_pct: dict[str, float]
    annual_returns: dict[str, float]
    equity_dates: list[str]
    equities: list[float]
    drawdowns: list[float]
    events: list[SwitchEvent]


def fmt_threshold(val: float | None) -> str:
    if val is None:
        return "-"
    if math.isinf(val):
        return "+inf"
    return f"{val:g}"


def load_argmin_market_data(
    risky_tickers: Sequence[str] = UNIVERSE_3A,
    cash_ticker: str = CASH_TICKER,
    data_dir: Path = ds.DEFAULT_DATA_DIR,
    start_date: dt.date = DEFAULT_START_DATE,
    refresh: bool = False,
    offline: bool = False,
) -> ArgminMarketData:
    """Load and align daily Adj Close prices for risky assets + BIL."""
    norm_risky = tuple(t.strip().upper() for t in risky_tickers)
    norm_cash = cash_ticker.strip().upper()
    all_tickers = (*norm_risky, norm_cash)

    bars_map: dict[str, dict[dt.date, ds.PriceBar]] = {}
    sources: dict[str, str] = {}
    for t in all_tickers:
        bars, src = ds.prepare_ticker_data(
            ticker=t,
            data_dir=data_dir,
            start_date=start_date,
            refresh=refresh,
            offline=offline,
        )
        bars_map[t] = {b.date: b for b in bars}
        sources[t] = src

    common_dates = sorted(set.intersection(*(set(m.keys()) for m in bars_map.values())))
    if not common_dates:
        raise ValueError("No overlapping trading dates found across tickers.")

    prices = {t: [bars_map[t][d].adj_close for d in common_dates] for t in all_tickers}

    disp_series = {}
    for t in norm_risky:
        aligned_bars = [bars_map[t][d] for d in common_dates]
        disp_series[t] = ds.compute_disparity_series(aligned_bars, price_column="adj_close")

    disp_dates = [pt.date for pt in disp_series[norm_risky[0]]]
    disp_idx_by_date = {d: i for i, d in enumerate(disp_dates)}
    disp_vals = {t: [pt.disparity for pt in disp_series[t]] for t in norm_risky}
    first_disp_date = max(disp_series[t][0].date for t in norm_risky)

    return ArgminMarketData(
        all_tickers=all_tickers,
        risky_tickers=norm_risky,
        cash_ticker=norm_cash,
        dates=common_dates,
        prices=prices,
        disp_dates=disp_dates,
        disp_idx_by_date=disp_idx_by_date,
        disp_vals=disp_vals,
        first_disp_date=first_disp_date,
        sources=sources,
    )


def compute_monthly_signals(
    data: ArgminMarketData,
    risky_subset: Sequence[str],
    rebalance_day: int,
    lookback_years: int = ds.LOOKBACK_YEARS,
) -> tuple[list[int], dict[int, dt.date], dict[int, dict[str, float]]]:
    """Return monthly Nth-trading-day rebalance indices and strictly t-1 robust z-scores."""
    by_month: dict[tuple[int, int], list[int]] = {}
    for idx, d in enumerate(data.dates):
        by_month.setdefault((d.year, d.month), []).append(idx)

    rebal_indices: list[int] = []
    sig_dates: dict[int, dt.date] = {}
    sig_z: dict[int, dict[str, float]] = {}

    for _, m_indices in sorted(by_month.items()):
        if len(m_indices) < rebalance_day:
            continue
        t_idx = m_indices[rebalance_day - 1]
        if t_idx <= 0:
            continue
        sd = data.dates[t_idx - 1]
        cutoff = ds.subtract_years(sd, lookback_years)
        if cutoff < data.first_disp_date or sd not in data.disp_idx_by_date:
            continue

        end_p = data.disp_idx_by_date[sd]
        start_p = end_p
        while start_p > 0 and data.disp_dates[start_p - 1] >= cutoff:
            start_p -= 1

        z_map: dict[str, float] = {}
        for t in risky_subset:
            window = data.disp_vals[t][start_p : end_p + 1]
            target = data.disp_vals[t][end_p]
            _, _, rz = ds.compute_robust_z_score(window, target)
            z_map[t] = rz

        rebal_indices.append(t_idx)
        sig_dates[t_idx] = sd
        sig_z[t_idx] = z_map

    return rebal_indices, sig_dates, sig_z


def compute_excess_metrics(
    dates: Sequence[dt.date],
    equities: Sequence[float],
    bil_prices: Sequence[float],
) -> ExcessMetrics:
    """Compute return, drawdown, and excess-over-BIL Sharpe/Sortino metrics."""
    if len(dates) < 2:
        raise ValueError("Need at least 2 observations for metrics.")

    start_val = equities[0]
    end_val = equities[-1]
    years = max((dates[-1] - dates[0]).days / 365.25, 1e-9)
    total_ret = end_val / start_val - 1.0
    cagr = (end_val / start_val) ** (1.0 / years) - 1.0

    daily_rets = [equities[i] / equities[i - 1] - 1.0 for i in range(1, len(equities))]
    bil_rets = [bil_prices[i] / bil_prices[i - 1] - 1.0 for i in range(1, len(bil_prices))]
    excess = [r - b for r, b in zip(daily_rets, bil_rets)]

    vol = statistics.stdev(daily_rets) * math.sqrt(252) if len(daily_rets) > 1 else 0.0
    exc_std = statistics.stdev(excess) if len(excess) > 1 else 0.0
    sharpe = (statistics.mean(excess) / exc_std) * math.sqrt(252) if exc_std > 1e-12 else 0.0

    down_sq = [min(e, 0.0) ** 2 for e in excess]
    down_dev = math.sqrt(sum(down_sq) / len(down_sq)) if down_sq else 0.0
    sortino = (
        (statistics.mean(excess) * 252) / (down_dev * math.sqrt(252))
        if down_dev > 1e-12
        else 0.0
    )

    peak = equities[0]
    peak_i = 0
    mdd = 0.0
    dd_start = 0
    max_dur = 0
    in_dd = False
    for i, val in enumerate(equities):
        if val >= peak:
            if in_dd:
                max_dur = max(max_dur, i - dd_start)
                in_dd = False
            peak = val
            peak_i = i
        else:
            if not in_dd:
                dd_start = peak_i
                in_dd = True
            mdd = min(mdd, val / peak - 1.0)
    if in_dd:
        max_dur = max(max_dur, (len(equities) - 1) - dd_start)

    calmar = cagr / abs(mdd) if mdd < 0.0 else math.inf
    return ExcessMetrics(
        start_date=dates[0].isoformat(),
        end_date=dates[-1].isoformat(),
        trading_days=len(dates),
        years=years,
        total_return=total_ret,
        cagr=cagr,
        volatility=vol,
        mdd=mdd,
        max_dd_duration_days=max_dur,
        sharpe_vs_bil=sharpe,
        sortino_vs_bil=sortino,
        calmar=calmar,
    )


def choose_target_asset(
    z_map: dict[str, float],
    cash_ticker: str,
    threshold: float,
    current_asset: str | None,
    hysteresis: float = 0.0,
) -> str:
    """Pick cash if min(z) > threshold; otherwise argmin(z) with optional hysteresis."""
    best_asset = min(z_map, key=lambda t: z_map[t])
    min_z = z_map[best_asset]
    if min_z > threshold:
        return cash_ticker
    if (
        hysteresis > 0.0
        and current_asset is not None
        and current_asset != cash_ticker
        and current_asset in z_map
        and current_asset != best_asset
        and z_map[best_asset] >= z_map[current_asset] - hysteresis
    ):
        return current_asset
    return best_asset


def simulate_argmin(
    data: ArgminMarketData,
    universe_name: str,
    risky_subset: Sequence[str],
    threshold: float = math.inf,
    rebalance_day: int = 5,
    hysteresis: float = 0.0,
    common_eval_start: dt.date = DEFAULT_COMMON_EVAL_START,
    split_date: dt.date = DEFAULT_SPLIT_DATE,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    buy_fee: float = DEFAULT_BUY_FEE,
    sell_fee: float = DEFAULT_SELL_FEE,
    label_override: str | None = None,
    precomputed_signals: tuple[list[int], dict[int, dt.date], dict[int, dict[str, float]]] | None = None,
) -> ArgminResult:
    """Simulate monthly argmin switching (+ BIL cash escape) over a common window."""
    if precomputed_signals is not None:
        rebal_indices, sig_dates, sig_z = precomputed_signals
    else:
        rebal_indices, sig_dates, sig_z = compute_monthly_signals(data, risky_subset, rebalance_day)

    rebal_set = set(rebal_indices)
    start_idx = next(i for i, d in enumerate(data.dates) if d >= common_eval_start)
    prior = [idx for idx in rebal_indices if idx <= start_idx]
    if not prior:
        raise ValueError(f"No valid signal prior to {common_eval_start}")

    anchor_idx = prior[-1]
    universe_all = (*risky_subset, data.cash_ticker)
    init_asset = choose_target_asset(sig_z[anchor_idx], data.cash_ticker, threshold, None, hysteresis=0.0)

    v_post = initial_capital / (1.0 + buy_fee)
    init_fee = initial_capital - v_post
    current_asset = init_asset
    holdings = {t: (v_post if t == current_asset else 0.0) for t in universe_all}

    events: list[SwitchEvent] = [
        SwitchEvent(
            date=data.dates[start_idx].isoformat(),
            signal_date=sig_dates[anchor_idx].isoformat(),
            is_initial=True,
            chosen_asset=current_asset,
            switched=True,
            turnover=1.0,
            fee_paid=init_fee,
            portfolio_value_post=v_post,
            min_z=min(sig_z[anchor_idx].values()),
            z_scores=dict(sig_z[anchor_idx]),
        )
    ]

    sim_dates: list[dt.date] = [data.dates[start_idx]]
    equities: list[float] = [v_post]
    bil_slice: list[float] = [data.prices[data.cash_ticker][start_idx]]
    asset_days = {t: 0 for t in universe_all}
    asset_days[current_asset] += 1
    total_fee = init_fee
    turnover_sum = 0.0
    switch_count = 0

    for idx in range(start_idx + 1, len(data.dates)):
        for t in universe_all:
            holdings[t] *= data.prices[t][idx] / data.prices[t][idx - 1]
        v_pre = sum(holdings.values())

        if idx in rebal_set:
            z_map = sig_z[idx]
            chosen = choose_target_asset(
                z_map, data.cash_ticker, threshold, current_asset, hysteresis=hysteresis
            )
            switched = chosen != current_asset
            if switched:
                target_w = [1.0 if t == chosen else 0.0 for t in universe_all]
                h_list = [holdings[t] for t in universe_all]
                v_after, fee, to = bt.solve_rebalance_value(h_list, target_w, buy_fee, sell_fee)
                holdings = {t: (v_after if t == chosen else 0.0) for t in universe_all}
                current_asset = chosen
                total_fee += fee
                turnover_sum += to
                switch_count += 1
            else:
                v_after, fee, to = v_pre, 0.0, 0.0

            events.append(
                SwitchEvent(
                    date=data.dates[idx].isoformat(),
                    signal_date=sig_dates[idx].isoformat(),
                    is_initial=False,
                    chosen_asset=current_asset,
                    switched=switched,
                    turnover=to,
                    fee_paid=fee,
                    portfolio_value_post=v_after,
                    min_z=min(z_map.values()),
                    z_scores=dict(z_map),
                )
            )
            equities.append(v_after)
        else:
            equities.append(v_pre)

        asset_days[current_asset] += 1
        sim_dates.append(data.dates[idx])
        bil_slice.append(data.prices[data.cash_ticker][idx])

    metrics = compute_excess_metrics(sim_dates, equities, bil_slice)
    is_m = None
    oos_m = None
    is_rows = [(d, e, b) for d, e, b in zip(sim_dates, equities, bil_slice) if d < split_date]
    oos_rows = [(d, e, b) for d, e, b in zip(sim_dates, equities, bil_slice) if d >= split_date]
    if len(is_rows) >= 2:
        is_m = compute_excess_metrics(
            [r[0] for r in is_rows], [r[1] for r in is_rows], [r[2] for r in is_rows]
        )
    if len(oos_rows) >= 2:
        oos_m = compute_excess_metrics(
            [r[0] for r in oos_rows], [r[1] for r in oos_rows], [r[2] for r in oos_rows]
        )

    total_days = sum(asset_days.values())
    time_pct = {t: asset_days[t] / total_days for t in universe_all}
    label = label_override or f"{universe_name} th={fmt_threshold(threshold)}"

    return ArgminResult(
        universe_name=universe_name,
        label=label,
        threshold=threshold,
        rebalance_day=rebalance_day,
        hysteresis=hysteresis,
        metrics=metrics,
        is_metrics=is_m,
        oos_metrics=oos_m,
        switch_count=switch_count,
        annualized_turnover=turnover_sum / metrics.years if metrics.years > 0 else 0.0,
        total_fee_paid=total_fee,
        time_in_asset_pct=time_pct,
        annual_returns=bt.compute_annual_returns(sim_dates, equities),
        equity_dates=[d.isoformat() for d in sim_dates],
        equities=equities,
        drawdowns=bt.compute_drawdown_series(equities),
        events=events,
    )


def simulate_equal_weight_monthly(
    data: ArgminMarketData,
    universe_name: str,
    risky_subset: Sequence[str],
    rebalance_day: int = 5,
    common_eval_start: dt.date = DEFAULT_COMMON_EVAL_START,
    split_date: dt.date = DEFAULT_SPLIT_DATE,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    buy_fee: float = DEFAULT_BUY_FEE,
    sell_fee: float = DEFAULT_SELL_FEE,
) -> ArgminResult:
    """Equal-weight monthly rebalance benchmark using exact same fees and BIL excess Sharpe."""
    by_month: dict[tuple[int, int], list[int]] = {}
    for idx, d in enumerate(data.dates):
        by_month.setdefault((d.year, d.month), []).append(idx)
    rebal_set = {
        m_idxs[rebalance_day - 1]
        for _, m_idxs in by_month.items()
        if len(m_idxs) >= rebalance_day
    }

    start_idx = next(i for i, d in enumerate(data.dates) if d >= common_eval_start)
    n = len(risky_subset)
    eq_w = [1.0 / n] * n

    v_post = initial_capital / (1.0 + buy_fee)
    init_fee = initial_capital - v_post
    holdings = {t: v_post / n for t in risky_subset}

    sim_dates: list[dt.date] = [data.dates[start_idx]]
    equities: list[float] = [v_post]
    bil_slice: list[float] = [data.prices[data.cash_ticker][start_idx]]
    total_fee = init_fee
    turnover_sum = 0.0

    for idx in range(start_idx + 1, len(data.dates)):
        for t in risky_subset:
            holdings[t] *= data.prices[t][idx] / data.prices[t][idx - 1]
        v_pre = sum(holdings.values())
        if idx in rebal_set:
            v_after, fee, to = bt.solve_rebalance_value(
                [holdings[t] for t in risky_subset], eq_w, buy_fee, sell_fee
            )
            holdings = {t: v_after / n for t in risky_subset}
            total_fee += fee
            turnover_sum += to
            equities.append(v_after)
        else:
            equities.append(v_pre)
        sim_dates.append(data.dates[idx])
        bil_slice.append(data.prices[data.cash_ticker][idx])

    metrics = compute_excess_metrics(sim_dates, equities, bil_slice)
    is_rows = [(d, e, b) for d, e, b in zip(sim_dates, equities, bil_slice) if d < split_date]
    oos_rows = [(d, e, b) for d, e, b in zip(sim_dates, equities, bil_slice) if d >= split_date]
    is_m = compute_excess_metrics([r[0] for r in is_rows], [r[1] for r in is_rows], [r[2] for r in is_rows])
    oos_m = compute_excess_metrics([r[0] for r in oos_rows], [r[1] for r in oos_rows], [r[2] for r in oos_rows])

    return ArgminResult(
        universe_name=universe_name,
        label=f"EQ-{universe_name}",
        threshold=None,
        rebalance_day=rebalance_day,
        hysteresis=0.0,
        metrics=metrics,
        is_metrics=is_m,
        oos_metrics=oos_m,
        switch_count=0,
        annualized_turnover=turnover_sum / metrics.years,
        total_fee_paid=total_fee,
        time_in_asset_pct={t: 1.0 / n for t in risky_subset} | {data.cash_ticker: 0.0},
        annual_returns=bt.compute_annual_returns(sim_dates, equities),
        equity_dates=[d.isoformat() for d in sim_dates],
        equities=equities,
        drawdowns=bt.compute_drawdown_series(equities),
        events=[],
    )


def simulate_buy_hold(
    data: ArgminMarketData,
    ticker: str,
    common_eval_start: dt.date = DEFAULT_COMMON_EVAL_START,
    split_date: dt.date = DEFAULT_SPLIT_DATE,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    buy_fee: float = DEFAULT_BUY_FEE,
) -> ArgminResult:
    start_idx = next(i for i, d in enumerate(data.dates) if d >= common_eval_start)
    v_post = initial_capital / (1.0 + buy_fee)
    sim_dates = data.dates[start_idx:]
    base_p = data.prices[ticker][start_idx]
    equities = [v_post * (p / base_p) for p in data.prices[ticker][start_idx:]]
    bil_slice = data.prices[data.cash_ticker][start_idx:]

    metrics = compute_excess_metrics(sim_dates, equities, bil_slice)
    is_rows = [(d, e, b) for d, e, b in zip(sim_dates, equities, bil_slice) if d < split_date]
    oos_rows = [(d, e, b) for d, e, b in zip(sim_dates, equities, bil_slice) if d >= split_date]
    is_m = compute_excess_metrics([r[0] for r in is_rows], [r[1] for r in is_rows], [r[2] for r in is_rows])
    oos_m = compute_excess_metrics([r[0] for r in oos_rows], [r[1] for r in oos_rows], [r[2] for r in oos_rows])

    return ArgminResult(
        universe_name="BENCH",
        label=f"B&H {ticker}",
        threshold=None,
        rebalance_day=0,
        hysteresis=0.0,
        metrics=metrics,
        is_metrics=is_m,
        oos_metrics=oos_m,
        switch_count=0,
        annualized_turnover=0.0,
        total_fee_paid=initial_capital - v_post,
        time_in_asset_pct={ticker: 1.0},
        annual_returns=bt.compute_annual_returns(sim_dates, equities),
        equity_dates=[d.isoformat() for d in sim_dates],
        equities=equities,
        drawdowns=bt.compute_drawdown_series(equities),
        events=[],
    )


def print_table(title: str, results: Sequence[ArgminResult], show_assets: Sequence[str]) -> None:
    print(f"\n{title}")
    asset_hdr = " ".join(f"{a[:4]:>5}" for a in show_assets)
    print(
        f"{'Label':<18} {'CAGR%':>7} {'Vol%':>6} {'MDD%':>8} {'Shp(BIL)':>8} {'Calmar':>7} "
        f"{'IS_Shp':>7} {'OOS_Shp':>7} {'Sw':>4} {'Turn%':>6} | {asset_hdr}"
    )
    print("-" * (88 + 6 * len(show_assets)))
    for r in results:
        ap = " ".join(f"{r.time_in_asset_pct.get(a, 0.0) * 100:>4.1f}%" for a in show_assets)
        is_s = f"{r.is_metrics.sharpe_vs_bil:>7.3f}" if r.is_metrics else "      -"
        oos_s = f"{r.oos_metrics.sharpe_vs_bil:>7.3f}" if r.oos_metrics else "      -"
        print(
            f"{r.label:<18} {r.metrics.cagr * 100:>6.2f}% {r.metrics.volatility * 100:>5.2f}% "
            f"{r.metrics.mdd * 100:>7.2f}% {r.metrics.sharpe_vs_bil:>8.3f} {r.metrics.calmar:>7.3f} "
            f"{is_s} {oos_s} {r.switch_count:>4d} {r.annualized_turnover * 100:>5.0f}% | {ap}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="월별 argmin Robust Z-Score 스위칭 + BIL 과열 대피 필터 백테스트"
    )
    parser.add_argument("--rebalance-day", type=int, default=5)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "output")
    args = parser.parse_args(argv)

    data = load_argmin_market_data(refresh=args.refresh, offline=args.offline)
    sig_2a = compute_monthly_signals(data, UNIVERSE_2A, args.rebalance_day)
    sig_3a = compute_monthly_signals(data, UNIVERSE_3A, args.rebalance_day)

    res_2a = [
        simulate_argmin(data, "2A", UNIVERSE_2A, th, args.rebalance_day, precomputed_signals=sig_2a)
        for th in DEFAULT_THRESHOLDS
    ]
    res_3a = [
        simulate_argmin(data, "3A", UNIVERSE_3A, th, args.rebalance_day, precomputed_signals=sig_3a)
        for th in DEFAULT_THRESHOLDS
    ]

    eq_2a = simulate_equal_weight_monthly(data, "2A", UNIVERSE_2A, args.rebalance_day)
    eq_3a = simulate_equal_weight_monthly(data, "3A", UNIVERSE_3A, args.rebalance_day)
    bhs = [simulate_buy_hold(data, t) for t in ("QQQ", "SCHD", "BRK.B", "BIL")]

    print("=== 월별 argmin Robust Z-Score 스위칭 + BIL 과열 대피 백테스트 ===")
    print(
        f"기간: {eq_2a.metrics.start_date} ~ {eq_2a.metrics.end_date} "
        f"({eq_2a.metrics.years:.2f}년, 매월 {args.rebalance_day}번째 거래일, 전일 종가 시그널)"
    )
    print("수수료: 매수 0.07% / 매도 0.07% | 초과수익 Sharpe/Sortino 기준: 실제 BIL 일별 수익률")
    print(f"BIL 실제 기간 CAGR: {bhs[-1].metrics.cagr * 100:.2f}% | IS/OOS 분할: {DEFAULT_SPLIT_DATE.isoformat()}")

    print_table("[1] 2자산 (QQQ, SCHD + BIL) 임계값별 성과", res_2a, ("QQQ", "SCHD", "BIL"))
    print_table("[2] 3자산 (QQQ, SCHD, BRK.B + BIL) 임계값별 성과", res_3a, ("QQQ", "SCHD", "BRK.B", "BIL"))
    print_table("[3] 벤치마크", [eq_2a, eq_3a, *bhs], ("QQQ", "SCHD", "BRK.B", "BIL"))

    # Rebalance-day bias audit (Days 1, 5, 10, 15, 20) for threshold=+inf and key finite thresholds
    print("\n[4] 월별 리밸런싱 거래일(1·5·10·15·20일차) 편향 점검")
    day_sens: list[dict[str, object]] = []
    for u_name, subset in (("2A", UNIVERSE_2A), ("3A", UNIVERSE_3A)):
        for th in (math.inf, 1.5, 1.0, 0.5):
            shps, cagrs, mdds = [], [], []
            per_day = {}
            for dn in DEFAULT_DAYS:
                r = simulate_argmin(data, u_name, subset, th, rebalance_day=dn)
                shps.append(r.metrics.sharpe_vs_bil)
                cagrs.append(r.metrics.cagr)
                mdds.append(r.metrics.mdd)
                per_day[str(dn)] = {
                    "sharpe": round(r.metrics.sharpe_vs_bil, 3),
                    "cagr": round(r.metrics.cagr * 100, 2),
                    "mdd": round(r.metrics.mdd * 100, 2),
                    "cash_pct": round(r.time_in_asset_pct.get("BIL", 0.0) * 100, 1),
                }
            print(
                f"  {u_name} th={fmt_threshold(th):<4} | "
                + " ".join(f"D{d}:{per_day[str(d)]['sharpe']:.3f}" for d in DEFAULT_DAYS)
                + f" | Mean={statistics.mean(shps):.3f} (CAGR {statistics.mean(cagrs)*100:.2f}%, MDD {statistics.mean(mdds)*100:.2f}%)"
            )
            day_sens.append({"universe": u_name, "threshold": fmt_threshold(th), "days": per_day, "mean_sharpe": round(statistics.mean(shps), 3), "mean_cagr": round(statistics.mean(cagrs) * 100, 2)})

    # Hysteresis band comparison (threshold=+inf)
    print(f"\n[5] 히스테리시스 밴드(δ) 비교 (매월 {args.rebalance_day}일차, th=+inf)")
    hyst_rows: list[dict[str, object]] = []
    for u_name, subset, sig in (("2A", UNIVERSE_2A, sig_2a), ("3A", UNIVERSE_3A, sig_3a)):
        for band in DEFAULT_BANDS:
            r = simulate_argmin(data, u_name, subset, math.inf, args.rebalance_day, hysteresis=band, precomputed_signals=sig)
            print(
                f"  {u_name} δ={band:<4.2f} | CAGR {r.metrics.cagr*100:>6.2f}% | MDD {r.metrics.mdd*100:>7.2f}% "
                f"| Shp {r.metrics.sharpe_vs_bil:.3f} | Sw {r.switch_count:>2d} | Turn {r.annualized_turnover*100:>5.0f}% | Fee ${r.total_fee_paid:,.0f}"
            )
            hyst_rows.append({
                "universe": u_name, "band": band, "cagr": round(r.metrics.cagr * 100, 2),
                "mdd": round(r.metrics.mdd * 100, 2), "sharpe": round(r.metrics.sharpe_vs_bil, 3),
                "switches": r.switch_count, "turnover": round(r.annualized_turnover * 100, 1),
                "fee": round(r.total_fee_paid, 0),
            })

    # Export CSV & JSON
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "argmin_summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "Universe", "Label", "Threshold", "RebalanceDay", "Hysteresis",
            "TotalReturn", "CAGR", "Volatility", "MDD", "Sharpe_vs_BIL", "Sortino_vs_BIL", "Calmar",
            "IS_Sharpe", "OOS_Sharpe", "IS_CAGR", "OOS_CAGR",
            "Switches", "AnnualTurnover", "FeePaid", "QQQ_Pct", "SCHD_Pct", "BRKB_Pct", "BIL_Pct",
        ])
        for r in [*res_2a, *res_3a, eq_2a, eq_3a, *bhs]:
            w.writerow([
                r.universe_name, r.label, fmt_threshold(r.threshold), r.rebalance_day, r.hysteresis,
                f"{r.metrics.total_return:.6f}", f"{r.metrics.cagr:.6f}", f"{r.metrics.volatility:.6f}",
                f"{r.metrics.mdd:.6f}", f"{r.metrics.sharpe_vs_bil:.6f}", f"{r.metrics.sortino_vs_bil:.6f}",
                f"{r.metrics.calmar:.6f}",
                f"{r.is_metrics.sharpe_vs_bil:.6f}" if r.is_metrics else "",
                f"{r.oos_metrics.sharpe_vs_bil:.6f}" if r.oos_metrics else "",
                f"{r.is_metrics.cagr:.6f}" if r.is_metrics else "",
                f"{r.oos_metrics.cagr:.6f}" if r.oos_metrics else "",
                r.switch_count, f"{r.annualized_turnover:.6f}", f"{r.total_fee_paid:.2f}",
                f"{r.time_in_asset_pct.get('QQQ', 0.0):.4f}",
                f"{r.time_in_asset_pct.get('SCHD', 0.0):.4f}",
                f"{r.time_in_asset_pct.get('BRK.B', 0.0):.4f}",
                f"{r.time_in_asset_pct.get('BIL', 0.0):.4f}",
            ])

    # Export detailed logs for threshold=+inf and best finite Sharpe in 2A/3A
    for u_name, lst in (("2a", res_2a), ("3a", res_3a)):
        base_r = next(r for r in lst if r.threshold is not None and math.isinf(r.threshold))
        log_path = args.output_dir / f"argmin_log_{u_name}_no_filter.csv"
        with log_path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            z_cols = list(base_r.events[0].z_scores.keys())
            w.writerow(["Date", "SignalDate", "IsInitial", "Chosen", "Switched", "Turnover", "Fee", "ValuePost", "MinZ", *[f"Z_{c}" for c in z_cols]])
            for ev in base_r.events:
                w.writerow([
                    ev.date, ev.signal_date, ev.is_initial, ev.chosen_asset, ev.switched,
                    f"{ev.turnover:.4f}", f"{ev.fee_paid:.2f}", f"{ev.portfolio_value_post:.2f}",
                    f"{ev.min_z:.4f}", *[f"{ev.z_scores[c]:.4f}" for c in z_cols],
                ])

    def compact_row(r: ArgminResult) -> dict[str, object]:
        return {
            "universe": r.universe_name,
            "label": r.label,
            "threshold": fmt_threshold(r.threshold),
            "threshold_num": None if (r.threshold is None or math.isinf(r.threshold)) else r.threshold,
            "total_ret": round(r.metrics.total_return * 100, 2),
            "cagr": round(r.metrics.cagr * 100, 2),
            "vol": round(r.metrics.volatility * 100, 2),
            "mdd": round(r.metrics.mdd * 100, 2),
            "sharpe": round(r.metrics.sharpe_vs_bil, 3),
            "sortino": round(r.metrics.sortino_vs_bil, 3),
            "calmar": round(r.metrics.calmar, 3),
            "is_sharpe": round(r.is_metrics.sharpe_vs_bil, 3) if r.is_metrics else None,
            "oos_sharpe": round(r.oos_metrics.sharpe_vs_bil, 3) if r.oos_metrics else None,
            "is_cagr": round(r.is_metrics.cagr * 100, 2) if r.is_metrics else None,
            "oos_cagr": round(r.oos_metrics.cagr * 100, 2) if r.oos_metrics else None,
            "switches": r.switch_count,
            "turnover": round(r.annualized_turnover * 100, 1),
            "fee": round(r.total_fee_paid, 0),
            "asset_pct": {k: round(v * 100, 1) for k, v in r.time_in_asset_pct.items()},
            "annual": {y: round(v * 100, 1) for y, v in r.annual_returns.items()},
        }

    json_path = args.output_dir / "argmin_summary.json"
    json_path.write_text(
        json.dumps(
            {
                "config": {
                    "start_date": eq_2a.metrics.start_date,
                    "end_date": eq_2a.metrics.end_date,
                    "years": round(eq_2a.metrics.years, 2),
                    "rebalance_day": args.rebalance_day,
                    "buy_fee_pct": DEFAULT_BUY_FEE * 100,
                    "sell_fee_pct": DEFAULT_SELL_FEE * 100,
                    "bil_cagr_pct": round(bhs[-1].metrics.cagr * 100, 2),
                    "split_date": DEFAULT_SPLIT_DATE.isoformat(),
                },
                "res_2a": [compact_row(r) for r in res_2a],
                "res_3a": [compact_row(r) for r in res_3a],
                "benchmarks": [compact_row(r) for r in (eq_2a, eq_3a, *bhs)],
                "day_sensitivity": day_sens,
                "hysteresis": hyst_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n저장 완료: {csv_path}, {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
