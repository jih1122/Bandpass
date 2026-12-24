"""Deterministic local paper-trading bot draft for Ratchet 15-30/30 (^NDX -> TQQQ/SGOV)."""

from .broker import BrokerClient, PaperBroker, TossOpenApiBroker
from .engine import RatchetBotEngine
from .market_data import (
    CsvStressDataProvider,
    DualSourceMarketDataProvider,
    FunctionMarketDataProvider,
    LiveYahooStooqProvider,
    MarketDataProvider,
)
from .models import (
    AccountSnapshot,
    AuthExpiredError,
    BotConfig,
    BrokerError,
    CircuitBreakerError,
    IpNotAllowedError,
    OrderRequest,
    OrderStatus,
    OrderTimeoutError,
    Position,
    Quote,
    RatchetState,
    RunReport,
    TradePlan,
    TransientApiError,
)
from .strategy import (
    compute_affordable_buy_qty,
    compute_concave_weight,
    decide_trade_plan,
    recompute_ratchet_state,
)

__all__ = [
    "AccountSnapshot",
    "AuthExpiredError",
    "BotConfig",
    "BrokerClient",
    "BrokerError",
    "CircuitBreakerError",
    "CsvStressDataProvider",
    "DualSourceMarketDataProvider",
    "FunctionMarketDataProvider",
    "IpNotAllowedError",
    "LiveYahooStooqProvider",
    "MarketDataProvider",
    "OrderRequest",
    "OrderStatus",
    "OrderTimeoutError",
    "PaperBroker",
    "Position",
    "Quote",
    "RatchetBotEngine",
    "RatchetState",
    "RunReport",
    "TossOpenApiBroker",
    "TradePlan",
    "TransientApiError",
    "compute_affordable_buy_qty",
    "compute_concave_weight",
    "decide_trade_plan",
    "recompute_ratchet_state",
]
