"""Quarterly 10th-trading-day rebalancing backtest for VOO, QQQ, SCHD, BRK.B.

Strategy:
- Rebalance on the 10th trading day of each calendar quarter (Q1-Q4).
- Compute MA60, MA200, mid-to-long-term disparity (MA60 - MA200) / MA200,
  3-year Robust Z-Score, and inverse Softmax weights strictly from data up to
  the previous trading day's close (t - 1) to eliminate look-ahead bias.
- Execute at the rebalance day's close (t) with exact self-financing buy/sell
  transaction fees (default: 0.07% buy, 0.07% sell).
- Evaluate a grid of Softmax temperatures and compare optimal temperatures
  selected by Sharpe Ratio (rf = 3.5%), Calmar Ratio, and CAGR.

Uses only the Python standard library and reuses disparity_softmax.py.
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

import disparity_softmax as ds

DEFAULT_START_DATE = dt.date(2010, 1, 1)
DEFAULT_INITIAL_CAPITAL = 100_000.0
DEFAULT_BUY_FEE = 0.0007   # 0.07%
DEFAULT_SELL_FEE = 0.0007  # 0.07%
DEFAULT_RF_RATE = 0.035    # 3.5%
DEFAULT_SPLIT_DATE = dt.date(2022, 1, 1)
DEFAULT_REBALANCE_DAY_N = 10
TRADING_DAYS_PER_YEAR = 252
DEFAULT_TEMPERATURES: tuple[float, ...] = (
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.4,
    0.5,
    0.6,
    0.75,
    1.0,
    1.25,
    1.5,
    2.0,
    2.5,
    3.0,
    4.0,
    5.0,
    7.5,
    10.0,
    20.0,
    math.inf,
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"


@dataclass(frozen=True)
class AlignedMarketData:
    tickers: tuple[str, ...]
    dates: list[dt.date]
    prices: dict[str, list[float]]
    disparity_by_ticker: dict[str, dict[dt.date, float]]
    rebalance_indices: list[int]
    # For each rebalance index t, signal comes strictly from t - 1
    signal_dates: dict[int, dt.date]
    signal_disparities: dict[int, list[float]]
    signal_robust_z: dict[int, list[float]]
    sources: dict[str, str]


@dataclass(frozen=True)
class RebalanceEvent:
    date: str
    signal_date: str
    is_initial: bool
    robust_z: dict[str, float]
    disparity: dict[str, float]
    pre_weights: dict[str, float]
    target_weights: dict[str, float]
    turnover: float
    fee_paid: float
    portfolio_value_pre: float
    portfolio_value_post: float


@dataclass(frozen=True)
class PeriodMetrics:
    start_date: str
    end_date: str
    trading_days: int
    years: float
    total_return: float
    cagr: float
    volatility: float
    mdd: float
    mdd_peak_date: str
    mdd_trough_date: str
    max_dd_duration_days: int
    sharpe: float
    sortino: float
    calmar: float


@dataclass(frozen=True)
class SimulationResult:
    label: str
    temperature: float | None  # None for benchmarks other than EQ-25%
    is_benchmark: bool
    metrics: PeriodMetrics
    is_metrics: PeriodMetrics | None
    oos_metrics: PeriodMetrics | None
    annualized_turnover: float
    total_turnover: float
    total_fee_paid: float
    fee_drag_pct_of_initial: float
    avg_weights: dict[str, float]
    min_weights: dict[str, float]
    max_weights: dict[str, float]
    annual_returns: dict[str, float]
    equity_dates: list[str]
    equities: list[float]
    drawdowns: list[float]
    rebalance_events: list[RebalanceEvent]


def format_temp(temp: float | None) -> str:
    if temp is None:
        return "-"
    if math.isinf(temp):
        return "inf"
    return f"{temp:g}"


def parse_temperature(text: str) -> float:
    cleaned = text.strip().lower()
    if cleaned in ("inf", "infinity", "eq", "equal"):
        return math.inf
    val = float(cleaned)
    if val <= 0.0:
        raise ValueError(f"Temperature must be positive or 'inf', got {text!r}")
    return val


def load_aligned_market_data(
    tickers: Sequence[str] = ds.DEFAULT_TICKERS,
    data_dir: Path = ds.DEFAULT_DATA_DIR,
    start_date: dt.date = DEFAULT_START_DATE,
    price_column: str = "adj_close",
    lookback_years: int = ds.LOOKBACK_YEARS,
    rebalance_day_n: int = DEFAULT_REBALANCE_DAY_N,
    refresh: bool = False,
    offline: bool = False,
) -> AlignedMarketData:
    """Download/load full daily history, align common dates, and precompute t-1 signals."""
    norm_tickers = tuple(t.strip().upper() for t in tickers)
    bars_by_ticker: dict[str, dict[dt.date, ds.PriceBar]] = {}
    sources: dict[str, str] = {}

    for ticker in norm_tickers:
        bars, src = ds.prepare_ticker_data(
            ticker=ticker,
            data_dir=data_dir,
            start_date=start_date,
            refresh=refresh,
            offline=offline,
        )
        bars_by_ticker[ticker] = {b.date: b for b in bars}
        sources[ticker] = src

    common_dates = sorted(set.intersection(*(set(m.keys()) for m in bars_by_ticker.values())))
    if not common_dates:
        raise ValueError("No overlapping trading dates found across tickers.")

    prices: dict[str, list[float]] = {}
    disparity_by_ticker: dict[str, dict[dt.date, float]] = {}
    disparity_series_by_ticker: dict[str, list[ds.DisparityPoint]] = {}

    for ticker in norm_tickers:
        aligned_bars = [bars_by_ticker[ticker][d] for d in common_dates]
        prices[ticker] = [
            b.adj_close if price_column == "adj_close" else b.close for b in aligned_bars
        ]
        series = ds.compute_disparity_series(aligned_bars, price_column=price_column)
        disparity_series_by_ticker[ticker] = series
        disparity_by_ticker[ticker] = {pt.date: pt.disparity for pt in series}

    # Build quarterly Nth trading day schedule (1-indexed -> N - 1)
    by_quarter: dict[tuple[int, int], list[int]] = {}
    for idx, d in enumerate(common_dates):
        q = (d.month - 1) // 3 + 1
        by_quarter.setdefault((d.year, q), []).append(idx)

    # First valid signal date requires a full lookback_years window of disparity points.
    first_disp_date = max(series[0].date for series in disparity_series_by_ticker.values())

    # Precompute date -> index in disparity series for fast window slicing
    disp_dates = [pt.date for pt in disparity_series_by_ticker[norm_tickers[0]]]
    disp_idx_by_date = {d: i for i, d in enumerate(disp_dates)}
    disp_vals = {
        t: [pt.disparity for pt in disparity_series_by_ticker[t]] for t in norm_tickers
    }

    rebalance_indices: list[int] = []
    signal_dates: dict[int, dt.date] = {}
    signal_disparities: dict[int, list[float]] = {}
    signal_robust_z: dict[int, list[float]] = {}

    for _, q_indices in sorted(by_quarter.items()):
        if len(q_indices) < rebalance_day_n:
            continue
        t_idx = q_indices[rebalance_day_n - 1]
        if t_idx <= 0:
            continue
        sig_date = common_dates[t_idx - 1]
        cutoff = ds.subtract_years(sig_date, lookback_years)
        if cutoff < first_disp_date:
            continue
        if sig_date not in disp_idx_by_date:
            continue

        end_pos = disp_idx_by_date[sig_date]
        # Walk backwards from end_pos to find the first date >= cutoff
        start_pos = end_pos
        while start_pos > 0 and disp_dates[start_pos - 1] >= cutoff:
            start_pos -= 1

        disps: list[float] = []
        rzs: list[float] = []
        for t in norm_tickers:
            window_vals = disp_vals[t][start_pos : end_pos + 1]
            target_val = disp_vals[t][end_pos]
            _, _, rz = ds.compute_robust_z_score(window_vals, target_val)
            disps.append(target_val)
            rzs.append(rz)

        rebalance_indices.append(t_idx)
        signal_dates[t_idx] = sig_date
        signal_disparities[t_idx] = disps
        signal_robust_z[t_idx] = rzs

    if len(rebalance_indices) < 2:
        raise ValueError(
            "Insufficient history to run backtest with at least 2 quarterly rebalance dates."
        )

    return AlignedMarketData(
        tickers=norm_tickers,
        dates=common_dates,
        prices=prices,
        disparity_by_ticker=disparity_by_ticker,
        rebalance_indices=rebalance_indices,
        signal_dates=signal_dates,
        signal_disparities=signal_disparities,
        signal_robust_z=signal_robust_z,
        sources=sources,
    )


def solve_rebalance_value(
    holdings: Sequence[float],
    target_weights: Sequence[float],
    buy_fee: float,
    sell_fee: float,
) -> tuple[float, float, float]:
    """Solve exact self-financing post-fee portfolio value after rebalancing.

    Satisfies:
      V_post = sum(holdings) - buy_fee * sum(max(w_i * V_post - h_i, 0))
                             - sell_fee * sum(max(h_i - w_i * V_post, 0))
    Returns (V_post, fee_paid, one_way_turnover).
    """
    v_pre = sum(holdings)
    if v_pre <= 0.0:
        return 0.0, 0.0, 0.0

    pre_weights = [h / v_pre for h in holdings]
    turnover = 0.5 * sum(abs(tw - pw) for tw, pw in zip(target_weights, pre_weights))

    v_post = v_pre
    for _ in range(15):
        buys = sum(max(tw * v_post - h, 0.0) for tw, h in zip(target_weights, holdings))
        sells = sum(max(h - tw * v_post, 0.0) for tw, h in zip(target_weights, holdings))
        fee = buy_fee * buys + sell_fee * sells
        next_v = v_pre - fee
        if abs(next_v - v_post) <= 1e-12 * max(1.0, v_pre):
            v_post = next_v
            break
        v_post = next_v

    return v_post, v_pre - v_post, turnover


def compute_drawdown_series(equities: Sequence[float]) -> list[float]:
    peak = -math.inf
    drawdowns: list[float] = []
    for val in equities:
        if val > peak:
            peak = val
        drawdowns.append(val / peak - 1.0 if peak > 0 else 0.0)
    return drawdowns


def compute_period_metrics(
    dates: Sequence[dt.date],
    equities: Sequence[float],
    rf_rate: float = DEFAULT_RF_RATE,
) -> PeriodMetrics:
    """Compute return, risk, drawdown, and risk-adjusted metrics for a slice."""
    if len(dates) < 2 or len(equities) != len(dates):
        raise ValueError("Need at least 2 matching dates and equities to compute metrics.")

    start_val = equities[0]
    end_val = equities[-1]
    years = max((dates[-1] - dates[0]).days / 365.25, 1e-9)
    total_return = end_val / start_val - 1.0
    cagr = (end_val / start_val) ** (1.0 / years) - 1.0

    daily_rets = [equities[i] / equities[i - 1] - 1.0 for i in range(1, len(equities))]
    vol = statistics.stdev(daily_rets) * math.sqrt(TRADING_DAYS_PER_YEAR) if len(daily_rets) > 1 else 0.0

    rf_daily = (1.0 + rf_rate) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    excess_rets = [r - rf_daily for r in daily_rets]
    excess_std = statistics.stdev(excess_rets) if len(excess_rets) > 1 else 0.0
    sharpe = (
        (statistics.mean(excess_rets) / excess_std) * math.sqrt(TRADING_DAYS_PER_YEAR)
        if excess_std > 0.0
        else 0.0
    )

    downside_sq = [min(er, 0.0) ** 2 for er in excess_rets]
    downside_dev = math.sqrt(sum(downside_sq) / len(downside_sq)) if downside_sq else 0.0
    sortino = (
        (statistics.mean(excess_rets) * TRADING_DAYS_PER_YEAR)
        / (downside_dev * math.sqrt(TRADING_DAYS_PER_YEAR))
        if downside_dev > 0.0
        else 0.0
    )

    peak = equities[0]
    peak_idx = 0
    mdd = 0.0
    mdd_peak_idx = 0
    mdd_trough_idx = 0
    dd_start_idx = 0
    max_dd_duration = 0
    in_dd = False

    for idx, val in enumerate(equities):
        if val >= peak:
            if in_dd:
                max_dd_duration = max(max_dd_duration, idx - dd_start_idx)
                in_dd = False
            peak = val
            peak_idx = idx
        else:
            if not in_dd:
                dd_start_idx = peak_idx
                in_dd = True
            dd = val / peak - 1.0
            if dd < mdd:
                mdd = dd
                mdd_peak_idx = peak_idx
                mdd_trough_idx = idx
    if in_dd:
        max_dd_duration = max(max_dd_duration, (len(equities) - 1) - dd_start_idx)

    calmar = cagr / abs(mdd) if mdd < 0.0 else math.inf

    return PeriodMetrics(
        start_date=dates[0].isoformat(),
        end_date=dates[-1].isoformat(),
        trading_days=len(dates),
        years=years,
        total_return=total_return,
        cagr=cagr,
        volatility=vol,
        mdd=mdd,
        mdd_peak_date=dates[mdd_peak_idx].isoformat(),
        mdd_trough_date=dates[mdd_trough_idx].isoformat(),
        max_dd_duration_days=max_dd_duration,
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
    )


def compute_annual_returns(dates: Sequence[dt.date], equities: Sequence[float]) -> dict[str, float]:
    """Compute calendar-year returns using prior year-end equity as the base."""
    year_end_equity: dict[int, float] = {}
    first_equity = equities[0]
    first_year = dates[0].year
    for d, eq in zip(dates, equities):
        year_end_equity[d.year] = eq

    returns: dict[str, float] = {}
    prev_val = first_equity
    for year in sorted(year_end_equity):
        end_val = year_end_equity[year]
        base = first_equity if year == first_year else prev_val
        returns[str(year)] = end_val / base - 1.0
        prev_val = end_val
    return returns


def simulate_strategy(
    data: AlignedMarketData,
    label: str,
    target_weights_by_rebalance: dict[int, list[float]],
    temperature: float | None = None,
    is_benchmark: bool = False,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    buy_fee: float = DEFAULT_BUY_FEE,
    sell_fee: float = DEFAULT_SELL_FEE,
    rf_rate: float = DEFAULT_RF_RATE,
    split_date: dt.date | None = DEFAULT_SPLIT_DATE,
    start_idx_override: int | None = None,
    end_idx_override: int | None = None,
    rebalance_active: bool = True,
) -> SimulationResult:
    """Simulate a portfolio over the aligned trading calendar with exact buy/sell fees."""
    tickers = data.tickers
    n = len(tickers)
    start_idx = start_idx_override if start_idx_override is not None else data.rebalance_indices[0]
    end_idx = end_idx_override if end_idx_override is not None else len(data.dates) - 1

    # Initial entry at start_idx close: charge buy_fee on purchased positions
    init_weights = target_weights_by_rebalance[start_idx]
    v_post_init = initial_capital / (1.0 + buy_fee)
    init_fee = initial_capital - v_post_init
    holdings = [v_post_init * w for w in init_weights]

    rebalance_events: list[RebalanceEvent] = []
    if start_idx in data.signal_dates:
        sig_date_str = data.signal_dates[start_idx].isoformat()
        rz_map = dict(zip(tickers, data.signal_robust_z[start_idx]))
        disp_map = dict(zip(tickers, data.signal_disparities[start_idx]))
    else:
        sig_date_str = data.dates[start_idx].isoformat()
        rz_map = {t: 0.0 for t in tickers}
        disp_map = {t: 0.0 for t in tickers}

    rebalance_events.append(
        RebalanceEvent(
            date=data.dates[start_idx].isoformat(),
            signal_date=sig_date_str,
            is_initial=True,
            robust_z=rz_map,
            disparity=disp_map,
            pre_weights={t: 0.0 for t in tickers},
            target_weights=dict(zip(tickers, init_weights)),
            turnover=1.0,
            fee_paid=init_fee,
            portfolio_value_pre=initial_capital,
            portfolio_value_post=v_post_init,
        )
    )

    sim_dates: list[dt.date] = [data.dates[start_idx]]
    equities: list[float] = [v_post_init]
    total_fee = init_fee
    rebalance_turnover_sum = 0.0

    for idx in range(start_idx + 1, end_idx + 1):
        for i, t in enumerate(tickers):
            prev_p = data.prices[t][idx - 1]
            cur_p = data.prices[t][idx]
            holdings[i] *= cur_p / prev_p

        v_pre = sum(holdings)
        if rebalance_active and idx in target_weights_by_rebalance:
            pre_w = [h / v_pre for h in holdings]
            tw = target_weights_by_rebalance[idx]
            v_post, fee, turnover = solve_rebalance_value(holdings, tw, buy_fee, sell_fee)
            holdings = [v_post * w for w in tw]
            total_fee += fee
            rebalance_turnover_sum += turnover
            rebalance_events.append(
                RebalanceEvent(
                    date=data.dates[idx].isoformat(),
                    signal_date=data.signal_dates[idx].isoformat(),
                    is_initial=False,
                    robust_z=dict(zip(tickers, data.signal_robust_z[idx])),
                    disparity=dict(zip(tickers, data.signal_disparities[idx])),
                    pre_weights=dict(zip(tickers, pre_w)),
                    target_weights=dict(zip(tickers, tw)),
                    turnover=turnover,
                    fee_paid=fee,
                    portfolio_value_pre=v_pre,
                    portfolio_value_post=v_post,
                )
            )
            equities.append(v_post)
        else:
            equities.append(v_pre)
        sim_dates.append(data.dates[idx])

    drawdowns = compute_drawdown_series(equities)
    metrics = compute_period_metrics(sim_dates, equities, rf_rate=rf_rate)

    is_metrics: PeriodMetrics | None = None
    oos_metrics: PeriodMetrics | None = None
    if split_date is not None:
        is_pairs = [(d, e) for d, e in zip(sim_dates, equities) if d < split_date]
        oos_pairs = [(d, e) for d, e in zip(sim_dates, equities) if d >= split_date]
        if len(is_pairs) >= 2:
            is_metrics = compute_period_metrics(
                [p[0] for p in is_pairs], [p[1] for p in is_pairs], rf_rate=rf_rate
            )
        if len(oos_pairs) >= 2:
            oos_metrics = compute_period_metrics(
                [p[0] for p in oos_pairs], [p[1] for p in oos_pairs], rf_rate=rf_rate
            )

    avg_w = {
        t: statistics.mean(ev.target_weights[t] for ev in rebalance_events) for t in tickers
    }
    min_w = {t: min(ev.target_weights[t] for ev in rebalance_events) for t in tickers}
    max_w = {t: max(ev.target_weights[t] for ev in rebalance_events) for t in tickers}

    return SimulationResult(
        label=label,
        temperature=temperature,
        is_benchmark=is_benchmark,
        metrics=metrics,
        is_metrics=is_metrics,
        oos_metrics=oos_metrics,
        annualized_turnover=rebalance_turnover_sum / metrics.years if metrics.years > 0 else 0.0,
        total_turnover=rebalance_turnover_sum,
        total_fee_paid=total_fee,
        fee_drag_pct_of_initial=total_fee / initial_capital,
        avg_weights=avg_w,
        min_weights=min_w,
        max_weights=max_w,
        annual_returns=compute_annual_returns(sim_dates, equities),
        equity_dates=[d.isoformat() for d in sim_dates],
        equities=equities,
        drawdowns=drawdowns,
        rebalance_events=rebalance_events,
    )


def weights_for_temperature(
    data: AlignedMarketData,
    temperature: float,
) -> dict[int, list[float]]:
    n = len(data.tickers)
    if math.isinf(temperature):
        eq = [1.0 / n] * n
        return {idx: eq for idx in data.rebalance_indices}
    return {
        idx: ds.compute_inverse_softmax(data.signal_robust_z[idx], temperature=temperature)
        for idx in data.rebalance_indices
    }


def run_temperature_sweep(
    data: AlignedMarketData,
    temperatures: Sequence[float] = DEFAULT_TEMPERATURES,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    buy_fee: float = DEFAULT_BUY_FEE,
    sell_fee: float = DEFAULT_SELL_FEE,
    rf_rate: float = DEFAULT_RF_RATE,
    split_date: dt.date = DEFAULT_SPLIT_DATE,
) -> tuple[list[SimulationResult], list[SimulationResult]]:
    """Run all temperature simulations and standard benchmarks."""
    temp_results: list[SimulationResult] = []
    for temp in temperatures:
        label = "EQ-25%" if math.isinf(temp) else f"τ={temp:g}"
        res = simulate_strategy(
            data=data,
            label=label,
            target_weights_by_rebalance=weights_for_temperature(data, temp),
            temperature=temp,
            is_benchmark=math.isinf(temp),
            initial_capital=initial_capital,
            buy_fee=buy_fee,
            sell_fee=sell_fee,
            rf_rate=rf_rate,
            split_date=split_date,
        )
        temp_results.append(res)

    benchmarks: list[SimulationResult] = []
    n = len(data.tickers)
    start_idx = data.rebalance_indices[0]
    for i, ticker in enumerate(data.tickers):
        one_hot = [1.0 if j == i else 0.0 for j in range(n)]
        res = simulate_strategy(
            data=data,
            label=f"B&H {ticker}",
            target_weights_by_rebalance={start_idx: one_hot},
            temperature=None,
            is_benchmark=True,
            initial_capital=initial_capital,
            buy_fee=buy_fee,
            sell_fee=sell_fee,
            rf_rate=rf_rate,
            split_date=split_date,
            rebalance_active=False,
        )
        benchmarks.append(res)

    return temp_results, benchmarks


def select_best_by_criteria(
    temp_results: Sequence[SimulationResult],
    include_eq_benchmark: bool = False,
) -> dict[str, SimulationResult]:
    """Select optimal temperature independently for Sharpe, Calmar, and CAGR."""
    candidates = [
        r for r in temp_results if include_eq_benchmark or (r.temperature is not None and not math.isinf(r.temperature))
    ]
    return {
        "sharpe": max(candidates, key=lambda r: r.metrics.sharpe),
        "calmar": max(candidates, key=lambda r: r.metrics.calmar),
        "cagr": max(candidates, key=lambda r: r.metrics.cagr),
    }


def run_expanding_walk_forward(
    data: AlignedMarketData,
    temperatures: Sequence[float],
    criterion: str,
    buy_fee: float = DEFAULT_BUY_FEE,
    sell_fee: float = DEFAULT_SELL_FEE,
    rf_rate: float = DEFAULT_RF_RATE,
    min_train_years: int = 3,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
) -> tuple[PeriodMetrics, list[dict[str, object]]]:
    """Run annual expanding walk-forward selection of temperature for one criterion.

    Uses a single seamless simulation across all test years so no artificial
    year-boundary liquidation/re-entry fees are introduced.
    """
    finite_temps = [t for t in temperatures if not math.isinf(t)]
    first_year = data.dates[data.rebalance_indices[0]].year
    last_year = data.dates[-1].year
    start_test_year = first_year + min_train_years

    weight_maps = {t: weights_for_temperature(data, t) for t in finite_temps}
    metric_fn = {
        "sharpe": lambda m: m.sharpe,
        "calmar": lambda m: m.calmar,
        "cagr": lambda m: m.cagr,
    }[criterion]

    # Select best temperature for each test year using strictly data prior to test_year
    selected_temp_by_year: dict[int, tuple[float, float]] = {}
    for test_year in range(start_test_year, last_year + 1):
        train_end_indices = [i for i, d in enumerate(data.dates) if d.year < test_year]
        test_indices = [i for i, d in enumerate(data.dates) if d.year == test_year]
        if not train_end_indices or len(test_indices) < 2:
            continue
        train_end_idx = train_end_indices[-1]

        best_temp = finite_temps[0]
        best_score = -math.inf
        for t in finite_temps:
            sim_train = simulate_strategy(
                data=data,
                label=f"train-{t}",
                target_weights_by_rebalance=weight_maps[t],
                temperature=t,
                initial_capital=initial_capital,
                buy_fee=buy_fee,
                sell_fee=sell_fee,
                rf_rate=rf_rate,
                split_date=None,
                end_idx_override=train_end_idx,
            )
            score = metric_fn(sim_train.metrics)
            if score > best_score:
                best_score = score
                best_temp = t
        selected_temp_by_year[test_year] = (best_temp, best_score)

    test_years = sorted(selected_temp_by_year)
    if not test_years:
        raise ValueError("Not enough years for walk-forward validation.")

    # Anchor walk-forward simulation at the first rebalance date of the first test year
    wf_rebal_indices = [
        idx for idx in data.rebalance_indices if data.dates[idx].year in selected_temp_by_year
    ]
    wf_weights: dict[int, list[float]] = {}
    for idx in wf_rebal_indices:
        y = data.dates[idx].year
        tau, _ = selected_temp_by_year[y]
        wf_weights[idx] = weight_maps[tau][idx]

    wf_sim = simulate_strategy(
        data=data,
        label=f"wf-{criterion}",
        target_weights_by_rebalance=wf_weights,
        temperature=None,
        initial_capital=initial_capital,
        buy_fee=buy_fee,
        sell_fee=sell_fee,
        rf_rate=rf_rate,
        split_date=None,
        start_idx_override=wf_rebal_indices[0],
        end_idx_override=len(data.dates) - 1,
    )

    # Summarize realized calendar-year return/MDD/Sharpe per test year
    selections: list[dict[str, object]] = []
    eq_dates = [dt.date.fromisoformat(d) for d in wf_sim.equity_dates]
    for y in test_years:
        tau, train_score = selected_temp_by_year[y]
        yr_pairs = [(d, e) for d, e in zip(eq_dates, wf_sim.equities) if d.year == y]
        if len(yr_pairs) >= 2:
            ym = compute_period_metrics(
                [p[0] for p in yr_pairs], [p[1] for p in yr_pairs], rf_rate=rf_rate
            )
            oos_ret, oos_mdd, oos_shp = ym.total_return, ym.mdd, ym.sharpe
        else:
            oos_ret, oos_mdd, oos_shp = 0.0, 0.0, 0.0
        selections.append(
            {
                "year": y,
                "selected_tau": tau,
                "train_score": train_score,
                "oos_return": oos_ret,
                "oos_mdd": oos_mdd,
                "oos_sharpe": oos_shp,
            }
        )

    return wf_sim.metrics, selections


def export_outputs(
    output_dir: Path,
    data: AlignedMarketData,
    temp_results: Sequence[SimulationResult],
    benchmarks: Sequence[SimulationResult],
    winners: dict[str, SimulationResult],
    no_fee_winners: dict[str, SimulationResult],
    wf_summary: dict[str, tuple[PeriodMetrics, list[dict[str, object]]]],
    buy_fee: float,
    sell_fee: float,
    rf_rate: float,
    split_date: dt.date,
) -> dict[str, Path]:
    """Export summary CSV/JSON, equity curves CSV, and per-criterion rebalance logs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    summary_csv = output_dir / "temperature_summary.csv"
    with summary_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Label",
                "Temperature",
                "IsBenchmark",
                "TotalReturn",
                "CAGR",
                "Volatility",
                "MDD",
                "MaxDDDurationDays",
                "Sharpe",
                "Sortino",
                "Calmar",
                "AnnualizedTurnover",
                "TotalFeePaid",
                "FeeDragPct",
                "IS_CAGR",
                "IS_MDD",
                "IS_Sharpe",
                "IS_Calmar",
                "OOS_CAGR",
                "OOS_MDD",
                "OOS_Sharpe",
                "OOS_Calmar",
                *[f"AvgW_{t}" for t in data.tickers],
            ]
        )
        for r in [*temp_results, *benchmarks]:
            writer.writerow(
                [
                    r.label,
                    format_temp(r.temperature),
                    r.is_benchmark,
                    f"{r.metrics.total_return:.6f}",
                    f"{r.metrics.cagr:.6f}",
                    f"{r.metrics.volatility:.6f}",
                    f"{r.metrics.mdd:.6f}",
                    r.metrics.max_dd_duration_days,
                    f"{r.metrics.sharpe:.6f}",
                    f"{r.metrics.sortino:.6f}",
                    f"{r.metrics.calmar:.6f}",
                    f"{r.annualized_turnover:.6f}",
                    f"{r.total_fee_paid:.2f}",
                    f"{r.fee_drag_pct_of_initial:.6f}",
                    f"{r.is_metrics.cagr:.6f}" if r.is_metrics else "",
                    f"{r.is_metrics.mdd:.6f}" if r.is_metrics else "",
                    f"{r.is_metrics.sharpe:.6f}" if r.is_metrics else "",
                    f"{r.is_metrics.calmar:.6f}" if r.is_metrics else "",
                    f"{r.oos_metrics.cagr:.6f}" if r.oos_metrics else "",
                    f"{r.oos_metrics.mdd:.6f}" if r.oos_metrics else "",
                    f"{r.oos_metrics.sharpe:.6f}" if r.oos_metrics else "",
                    f"{r.oos_metrics.calmar:.6f}" if r.oos_metrics else "",
                    *[f"{r.avg_weights[t]:.6f}" for t in data.tickers],
                ]
            )
    paths["summary_csv"] = summary_csv

    # Equity curves CSV: winners + EQ-25% + tau=1 + B&H
    eq_series: dict[str, list[float]] = {}
    eq_result = next(r for r in temp_results if r.label == "EQ-25%")
    for key, r in winners.items():
        eq_series[f"Best_{key.upper()}_{r.label}"] = r.equities
    t1 = next((r for r in temp_results if r.temperature == 1.0), None)
    if t1 is not None:
        eq_series["tau=1"] = t1.equities
    eq_series["EQ-25%"] = eq_result.equities
    for b in benchmarks:
        eq_series[b.label] = b.equities

    eq_csv = output_dir / "equity_curves.csv"
    with eq_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Date", *eq_series.keys()])
        dates = eq_result.equity_dates
        for idx, d_str in enumerate(dates):
            writer.writerow([d_str, *[f"{eq_series[k][idx]:.4f}" for k in eq_series]])
    paths["equity_csv"] = eq_csv

    # Rebalance logs for each winning criterion
    for crit, r in winners.items():
        log_path = output_dir / f"rebalance_log_{crit}.csv"
        with log_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "RebalanceDate",
                    "SignalDate",
                    "IsInitial",
                    "Turnover",
                    "FeePaid",
                    "ValuePre",
                    "ValuePost",
                    *[f"Z_{t}" for t in data.tickers],
                    *[f"Disp_{t}" for t in data.tickers],
                    *[f"TargetW_{t}" for t in data.tickers],
                ]
            )
            for ev in r.rebalance_events:
                writer.writerow(
                    [
                        ev.date,
                        ev.signal_date,
                        ev.is_initial,
                        f"{ev.turnover:.6f}",
                        f"{ev.fee_paid:.2f}",
                        f"{ev.portfolio_value_pre:.2f}",
                        f"{ev.portfolio_value_post:.2f}",
                        *[f"{ev.robust_z[t]:.4f}" for t in data.tickers],
                        *[f"{ev.disparity[t]:.6f}" for t in data.tickers],
                        *[f"{ev.target_weights[t]:.6f}" for t in data.tickers],
                    ]
                )
        paths[f"rebalance_log_{crit}"] = log_path

    # Structured JSON (compact enough for inspection and report regeneration)
    summary_json = output_dir / "summary.json"
    payload = {
        "config": {
            "tickers": list(data.tickers),
            "start_date": eq_result.metrics.start_date,
            "end_date": eq_result.metrics.end_date,
            "trading_days": eq_result.metrics.trading_days,
            "years": eq_result.metrics.years,
            "rebalance_count": len(eq_result.rebalance_events),
            "rebalance_rule": "매분기 10번째 거래일 (전일 종가 시그널, 당일 종가 체결)",
            "buy_fee_rate": buy_fee,
            "sell_fee_rate": sell_fee,
            "risk_free_rate": rf_rate,
            "split_date": split_date.isoformat(),
            "sources": data.sources,
        },
        "winners": {
            k: {
                "label": r.label,
                "temperature": r.temperature,
                "metrics": asdict(r.metrics),
                "is_metrics": asdict(r.is_metrics) if r.is_metrics else None,
                "oos_metrics": asdict(r.oos_metrics) if r.oos_metrics else None,
                "annualized_turnover": r.annualized_turnover,
                "total_fee_paid": r.total_fee_paid,
                "fee_drag_pct_of_initial": r.fee_drag_pct_of_initial,
                "avg_weights": r.avg_weights,
                "min_weights": r.min_weights,
                "max_weights": r.max_weights,
                "annual_returns": r.annual_returns,
            }
            for k, r in winners.items()
        },
        "no_fee_winners": {
            k: {
                "label": r.label,
                "temperature": r.temperature,
                "cagr": r.metrics.cagr,
                "mdd": r.metrics.mdd,
                "sharpe": r.metrics.sharpe,
                "calmar": r.metrics.calmar,
            }
            for k, r in no_fee_winners.items()
        },
        "walk_forward": {
            k: {"metrics": asdict(m), "selections": sel}
            for k, (m, sel) in wf_summary.items()
        },
        "temperatures": [
            {
                "label": r.label,
                "temperature": None if (r.temperature is not None and math.isinf(r.temperature)) else r.temperature,
                "is_eq_benchmark": r.is_benchmark,
                "metrics": asdict(r.metrics),
                "is_metrics": asdict(r.is_metrics) if r.is_metrics else None,
                "oos_metrics": asdict(r.oos_metrics) if r.oos_metrics else None,
                "annualized_turnover": r.annualized_turnover,
                "total_fee_paid": r.total_fee_paid,
                "avg_weights": r.avg_weights,
                "annual_returns": r.annual_returns,
            }
            for r in temp_results
        ],
        "benchmarks": [
            {
                "label": r.label,
                "metrics": asdict(r.metrics),
                "is_metrics": asdict(r.is_metrics) if r.is_metrics else None,
                "oos_metrics": asdict(r.oos_metrics) if r.oos_metrics else None,
                "annual_returns": r.annual_returns,
            }
            for r in benchmarks
        ],
    }
    summary_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    paths["summary_json"] = summary_json

    return paths


def format_console_report(
    data: AlignedMarketData,
    temp_results: Sequence[SimulationResult],
    benchmarks: Sequence[SimulationResult],
    winners: dict[str, SimulationResult],
    no_fee_winners: dict[str, SimulationResult],
    wf_summary: dict[str, tuple[PeriodMetrics, list[dict[str, object]]]],
    buy_fee: float,
    sell_fee: float,
    rf_rate: float,
    split_date: dt.date,
) -> str:
    eq_res = next(r for r in temp_results if r.label == "EQ-25%")
    lines = [
        "=== 매분기 10번째 거래일 반비례 Softmax 리밸런싱 백테스트 ===",
        f"종목: {', '.join(data.tickers)} | 가격 기준: Adj Close",
        f"기간: {eq_res.metrics.start_date} ~ {eq_res.metrics.end_date} "
        f"({eq_res.metrics.trading_days}거래일, {eq_res.metrics.years:.2f}년, "
        f"리밸런싱 {len(eq_res.rebalance_events)}회)",
        f"수수료: 매수 {buy_fee * 100:.2f}% / 매도 {sell_fee * 100:.2f}% | 무위험수익률: {rf_rate * 100:.2f}%",
        f"IS/OOS 분할일: {split_date.isoformat()}",
        "",
        "[1] 온도별 전체 기간 성과 비교",
        f"{'Strategy':<11} {'Total%':>8} {'CAGR%':>7} {'Vol%':>7} {'MDD%':>8} "
        f"{'Sharpe':>7} {'Sortino':>8} {'Calmar':>7} {'Turn%/y':>8} {'Fee$':>8} "
        f"{'IS_Shp':>7} {'OOS_Shp':>7}",
        "-" * 108,
    ]
    for r in [*temp_results, *benchmarks]:
        is_shp = f"{r.is_metrics.sharpe:>7.3f}" if r.is_metrics else "      -"
        oos_shp = f"{r.oos_metrics.sharpe:>7.3f}" if r.oos_metrics else "      -"
        lines.append(
            f"{r.label:<11} {r.metrics.total_return * 100:>7.1f}% {r.metrics.cagr * 100:>6.2f}% "
            f"{r.metrics.volatility * 100:>6.2f}% {r.metrics.mdd * 100:>7.2f}% "
            f"{r.metrics.sharpe:>7.3f} {r.metrics.sortino:>8.3f} {r.metrics.calmar:>7.3f} "
            f"{r.annualized_turnover * 100:>7.1f}% {r.total_fee_paid:>8.0f} {is_shp} {oos_shp}"
        )

    lines.extend(
        [
            "",
            "[2] 세 가지 기준별 최적 Softmax 온도 비교 (유한 τ 후보군 기준)",
            f"{'Criterion':<10} {'Best τ':<9} {'CAGR%':>7} {'Vol%':>7} {'MDD%':>8} "
            f"{'Sharpe':>7} {'Calmar':>7} {'Turn%/y':>8} {'OOS_CAGR':>9} {'OOS_MDD':>8} {'OOS_Shp':>7}",
            "-" * 102,
        ]
    )
    for crit in ("sharpe", "calmar", "cagr"):
        r = winners[crit]
        oos_c = f"{r.oos_metrics.cagr * 100:>8.2f}%" if r.oos_metrics else "        -"
        oos_m = f"{r.oos_metrics.mdd * 100:>7.2f}%" if r.oos_metrics else "       -"
        oos_s = f"{r.oos_metrics.sharpe:>7.3f}" if r.oos_metrics else "      -"
        lines.append(
            f"{crit.upper():<10} {r.label:<9} {r.metrics.cagr * 100:>6.2f}% "
            f"{r.metrics.volatility * 100:>6.2f}% {r.metrics.mdd * 100:>7.2f}% "
            f"{r.metrics.sharpe:>7.3f} {r.metrics.calmar:>7.3f} "
            f"{r.annualized_turnover * 100:>7.1f}% {oos_c} {oos_m} {oos_s}"
        )

    lines.extend(["", "[3] 무비용(0%) 민감도 비교"])
    for crit in ("sharpe", "calmar", "cagr"):
        r0 = no_fee_winners[crit]
        lines.append(
            f"  - {crit.upper():<6} (0% fee): {r0.label:<8} "
            f"CAGR {r0.metrics.cagr * 100:.2f}% | MDD {r0.metrics.mdd * 100:.2f}% | "
            f"Sharpe {r0.metrics.sharpe:.3f} | Calmar {r0.metrics.calmar:.3f}"
        )

    lines.extend(["", "[4] 연도별 확장 워크포워드(Expanding Walk-Forward) 검증"])
    for crit in ("sharpe", "calmar", "cagr"):
        m, sel = wf_summary[crit]
        chosen = ", ".join(f"{s['year']}:τ={s['selected_tau']:g}" for s in sel)
        lines.append(
            f"  - {crit.upper():<6} WF ({m.start_date}~{m.end_date}): "
            f"CAGR {m.cagr * 100:.2f}% | MDD {m.mdd * 100:.2f}% | "
            f"Sharpe {m.sharpe:.3f} | Calmar {m.calmar:.3f}"
        )
        lines.append(f"    선택된 τ: {chosen}")

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="VOO, QQQ, SCHD, BRK.B 매분기 10번째 거래일 Softmax 리밸런싱 백테스트"
    )
    parser.add_argument("--tickers", nargs="+", default=list(ds.DEFAULT_TICKERS))
    parser.add_argument("--start-date", default=DEFAULT_START_DATE.isoformat())
    parser.add_argument("--split-date", default=DEFAULT_SPLIT_DATE.isoformat())
    parser.add_argument("--rebalance-day", type=int, default=DEFAULT_REBALANCE_DAY_N)
    parser.add_argument("--buy-fee-pct", type=float, default=DEFAULT_BUY_FEE * 100.0)
    parser.add_argument("--sell-fee-pct", type=float, default=DEFAULT_SELL_FEE * 100.0)
    parser.add_argument("--rf-rate-pct", type=float, default=DEFAULT_RF_RATE * 100.0)
    parser.add_argument("--initial-capital", type=float, default=DEFAULT_INITIAL_CAPITAL)
    parser.add_argument(
        "--temperatures",
        nargs="+",
        default=[format_temp(t) for t in DEFAULT_TEMPERATURES],
        help="탐색할 Softmax 온도 목록 (inf는 동일비중 EQ-25%%)",
    )
    parser.add_argument("--data-dir", type=Path, default=ds.DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--offline", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    start_date = dt.date.fromisoformat(args.start_date)
    split_date = dt.date.fromisoformat(args.split_date)
    temperatures = [parse_temperature(t) for t in args.temperatures]
    buy_fee = args.buy_fee_pct / 100.0
    sell_fee = args.sell_fee_pct / 100.0
    rf_rate = args.rf_rate_pct / 100.0

    data = load_aligned_market_data(
        tickers=args.tickers,
        data_dir=args.data_dir,
        start_date=start_date,
        rebalance_day_n=args.rebalance_day,
        refresh=args.refresh,
        offline=args.offline,
    )
    temp_results, benchmarks = run_temperature_sweep(
        data=data,
        temperatures=temperatures,
        initial_capital=args.initial_capital,
        buy_fee=buy_fee,
        sell_fee=sell_fee,
        rf_rate=rf_rate,
        split_date=split_date,
    )
    winners = select_best_by_criteria(temp_results)

    # Zero-fee sensitivity check
    no_fee_temps, _ = run_temperature_sweep(
        data=data,
        temperatures=temperatures,
        initial_capital=args.initial_capital,
        buy_fee=0.0,
        sell_fee=0.0,
        rf_rate=rf_rate,
        split_date=split_date,
    )
    no_fee_winners = select_best_by_criteria(no_fee_temps)

    # Annual expanding walk-forward validation
    wf_summary = {
        crit: run_expanding_walk_forward(
            data=data,
            temperatures=temperatures,
            criterion=crit,
            buy_fee=buy_fee,
            sell_fee=sell_fee,
            rf_rate=rf_rate,
            initial_capital=args.initial_capital,
        )
        for crit in ("sharpe", "calmar", "cagr")
    }

    print(
        format_console_report(
            data=data,
            temp_results=temp_results,
            benchmarks=benchmarks,
            winners=winners,
            no_fee_winners=no_fee_winners,
            wf_summary=wf_summary,
            buy_fee=buy_fee,
            sell_fee=sell_fee,
            rf_rate=rf_rate,
            split_date=split_date,
        )
    )
    paths = export_outputs(
        output_dir=args.output_dir,
        data=data,
        temp_results=temp_results,
        benchmarks=benchmarks,
        winners=winners,
        no_fee_winners=no_fee_winners,
        wf_summary=wf_summary,
        buy_fee=buy_fee,
        sell_fee=sell_fee,
        rf_rate=rf_rate,
        split_date=split_date,
    )
    print("\n저장된 파일:")
    for name, p in paths.items():
        print(f"  - {name}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
