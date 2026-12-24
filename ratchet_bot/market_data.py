"""Market data providers with dual-source fallback for ^NDX signal."""

from __future__ import annotations

import datetime as dt
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Sequence

import disparity_softmax as ds


class MarketDataProvider(ABC):
    """Abstract source for ^NDX daily bars."""

    @abstractmethod
    def get_ndx_bars(self, as_of: dt.date | None = None) -> list[ds.PriceBar]:
        raise NotImplementedError


class DualSourceMarketDataProvider(MarketDataProvider):
    """Try primary provider first, falling back to secondary on any failure."""

    def __init__(self, primary: MarketDataProvider, fallback: MarketDataProvider) -> None:
        self.primary = primary
        self.fallback = fallback
        self.last_source: str = ""

    def get_ndx_bars(self, as_of: dt.date | None = None) -> list[ds.PriceBar]:
        errors: list[str] = []
        for label, provider in (("primary", self.primary), ("fallback", self.fallback)):
            try:
                bars = provider.get_ndx_bars(as_of=as_of)
                if bars:
                    self.last_source = label
                    return bars
                errors.append(f"{label}: empty bars")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{label}: {exc}")
        raise RuntimeError("All market data sources failed: " + " | ".join(errors))


class FunctionMarketDataProvider(MarketDataProvider):
    """Simple adapter for deterministic tests and synthetic scenarios."""

    def __init__(self, fn: Callable[[dt.date | None], list[ds.PriceBar]]) -> None:
        self._fn = fn

    def get_ndx_bars(self, as_of: dt.date | None = None) -> list[ds.PriceBar]:
        return self._fn(as_of)


class CsvStressDataProvider(MarketDataProvider):
    """Load local CSV bars (e.g. data/stress/NDX.csv) sliced to `<= as_of`."""

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path
        self._cache: list[ds.PriceBar] | None = None

    def _load(self) -> list[ds.PriceBar]:
        if self._cache is None:
            self._cache = ds.load_bars_csv(self.csv_path)
        return self._cache

    def get_ndx_bars(self, as_of: dt.date | None = None) -> list[ds.PriceBar]:
        bars = self._load()
        if as_of is not None:
            bars = [b for b in bars if b.date <= as_of]
        return list(bars)


class LiveYahooStooqProvider(MarketDataProvider):
    """Production ^NDX fetcher using Yahoo Finance with Stooq fallback."""

    def __init__(self, range_str: str = "5y") -> None:
        self.range_str = range_str
        self.last_source: str = ""

    def get_ndx_bars(self, as_of: dt.date | None = None) -> list[ds.PriceBar]:
        errors: list[str] = []
        for label, sym, fetcher in (
            ("yahoo", "^NDX", lambda: ds.fetch_yahoo_history("^NDX", range_str=self.range_str)),
            ("stooq", "^ndx", lambda: ds.fetch_stooq_history("^ndx")),
        ):
            try:
                bars = fetcher()
                if as_of is not None:
                    bars = [b for b in bars if b.date <= as_of]
                if bars:
                    self.last_source = f"{label}({sym})"
                    return bars
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{label}: {exc}")
        raise RuntimeError("Failed to fetch ^NDX: " + " | ".join(errors))


def slice_bars_as_of(bars: Sequence[ds.PriceBar], as_of: dt.date) -> list[ds.PriceBar]:
    return [b for b in bars if b.date <= as_of]
