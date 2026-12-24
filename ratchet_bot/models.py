"""Data models, configuration, and typed exceptions for ratchet_bot."""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field
from typing import Any


class BrokerError(Exception):
    """Base error raised by BrokerClient implementations."""


class IpNotAllowedError(BrokerError):
    """HTTP 403 — public IP is not registered in Toss Open API whitelist."""


class AuthExpiredError(BrokerError):
    """HTTP 401 — OAuth access token expired or invalid."""


class TransientApiError(BrokerError):
    """HTTP 429 / 5xx — temporary rate-limit or server outage."""


class OrderTimeoutError(BrokerError):
    """Network timeout during order submission (execution state uncertain)."""


class CircuitBreakerError(Exception):
    """Safety circuit breaker halted execution before any order was placed."""


@dataclass(frozen=True)
class BotConfig:
    exec_ticker: str = "TQQQ"
    cash_ticker: str = "SGOV"
    signal_ticker: str = "^NDX"
    crosscheck_ticker: str = "QQQ"
    dd_start: float = 0.15
    dd_end: float = 0.30
    curve_power: float = 2.0
    breakout_days: int = 150
    trim_deadband_pct: float = 10.0
    min_trade_usd: float = 120.0
    min_trade_pct: float = 0.01  # 1.0% of strategy equity (Option A: beats 0.25% buffer + 0.40% slippage)
    fee_rate: float = 0.001  # Toss Securities US equity default 0.1%
    buy_cash_buffer_pct: float = 0.0025
    limit_slippage_pct: float = 0.004
    max_daily_move_pct: float = 0.15
    max_feed_divergence_pct: float = 0.015
    max_data_age_days: int = 4
    keep_cash_reserve_usd: float = 0.0
    dry_run: bool = True
    max_poll_attempts: int = 5
    max_read_retries: int = 2

    def managed_tickers(self) -> tuple[str, str]:
        return (self.exec_ticker, self.cash_ticker)

    def effective_min_trade_usd(self, strategy_equity_usd: float) -> float:
        return max(self.min_trade_usd, max(0.0, strategy_equity_usd) * max(0.0, self.min_trade_pct))


@dataclass(frozen=True)
class Quote:
    ticker: str
    last_price: float
    prev_close: float
    timestamp: str = ""

    @property
    def daily_return(self) -> float | None:
        if self.prev_close <= 0.0 or self.last_price <= 0.0:
            return None
        return self.last_price / self.prev_close - 1.0


@dataclass(frozen=True)
class Position:
    ticker: str
    shares: float
    avg_cost: float


@dataclass(frozen=True)
class OrderRequest:
    ticker: str
    side: str  # "BUY" | "SELL"
    qty: int
    limit_price: float
    client_order_id: str
    reason: str = ""


@dataclass(frozen=True)
class OrderStatus:
    order_id: str
    ticker: str
    side: str  # "BUY" | "SELL"
    qty: int
    filled_qty: int
    limit_price: float
    avg_fill_price: float
    status: str  # "OPEN" | "PARTIAL" | "FILLED" | "CANCELLED"
    fee_usd: float = 0.0
    client_order_id: str = ""


@dataclass(frozen=True)
class AccountSnapshot:
    usd_cash: float
    positions: dict[str, Position]
    open_orders: list[OrderStatus] = field(default_factory=list)


@dataclass(frozen=True)
class RatchetState:
    as_of_date: str
    latest_price: float
    prev_price: float
    peak_price: float
    peak_date: str
    dd: float  # non-negative (e.g. 0.20 means -20%)
    max_dd_ep: float
    breakout_high: float
    curve_weight: float  # [0.0, 1.0]
    allowed_weight: float  # [0.0, 1.0], strictly monotonic until breakout
    is_reentry_today: bool
    episode_start: str | None = None

    @property
    def daily_return(self) -> float:
        if self.prev_price <= 0.0:
            return 0.0
        return self.latest_price / self.prev_price - 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TradePlan:
    action_code: str  # "HOLD" | "BUY_SWEEP" | "REENTRY_BUY" | "FULL_EXIT" | "TRIM_SELL"
    reason: str
    strategy_equity_usd: float
    exec_value_usd: float
    cash_etf_value_usd: float
    deployable_usd: float
    current_exec_weight_pct: float
    allowed_weight_pct: float
    trim_gap_pct: float
    sell_order: OrderRequest | None = None
    buy_ticker: str | None = None
    buy_target_usd: float = 0.0
    buy_order: OrderRequest | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunReport:
    date: str
    status: str
    message: str
    dry_run: bool = True
    state: RatchetState | None = None
    plan: TradePlan | None = None
    executed_orders: list[OrderStatus] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    partial_fill: bool = False
    account_after: AccountSnapshot | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "date": self.date,
            "status": self.status,
            "message": self.message,
            "dry_run": self.dry_run,
            "state": self.state.to_dict() if self.state else None,
            "plan": self.plan.to_dict() if self.plan else None,
            "executed_orders": [asdict(o) for o in self.executed_orders],
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "partial_fill": self.partial_fill,
            "account_after": {
                "usd_cash": self.account_after.usd_cash,
                "positions": {k: asdict(v) for k, v in self.account_after.positions.items()},
                "open_order_count": len(self.account_after.open_orders),
            }
            if self.account_after
            else None,
        }
