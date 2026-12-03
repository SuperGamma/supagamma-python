"""Stand-ins for the parts of prediction-market-backtesting the adapter touches.

The backtester (github.com/evan-kolberg/prediction-market-backtesting) is not on
PyPI. These mirror the public shapes of its ``HistoricalReplayAdapter`` API
(base class, result dataclasses, ``BookReplay``, the market-data registry and
the slug loader); none of its code is copied.
"""

from __future__ import annotations

import sys
import types
from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pytest

from supagamma.integrations import pm_backtesting

TOKEN = "71321045679252212594626385532706912750332728571942532289631379312455583992563"
COND = "0x" + "ab" * 32

# --- stand-ins for the backtester -------------------------------------------------------


@dataclass(frozen=True)
class ReplayAdapterKey:
    platform: str
    vendor: str
    data_type: str


@dataclass(frozen=True)
class ReplayWindow:
    start_ns: Optional[int] = None
    end_ns: Optional[int] = None


@dataclass(frozen=True)
class ReplayCoverageStats:
    count: int
    count_key: str
    market_key: str
    market_id: str
    prices: Tuple[float, ...] = ()


@dataclass(frozen=True)
class ReplayLoadRequest:
    min_record_count: int = 0
    min_price_range: float = 0.0
    default_lookback_days: Optional[float] = None
    default_lookback_hours: Optional[float] = None
    default_start_time: Any = None
    default_end_time: Any = None


@dataclass(frozen=True)
class LoadedReplay:
    replay: Any
    instrument: Any
    records: Tuple[Any, ...]
    outcome: str
    realized_outcome: Optional[float]
    metadata: Any
    requested_window: ReplayWindow
    loaded_window: Optional[ReplayWindow]
    coverage_stats: ReplayCoverageStats
    catalog: Any = None
    instrument_ids: Tuple[Any, ...] = ()


class HistoricalReplayAdapter(ABC):
    @property
    @abstractmethod
    def key(self) -> Any: ...

    @property
    @abstractmethod
    def replay_spec_type(self) -> Any: ...

    def build_single_market_replay(self, *, field_values: Any) -> Any:
        raise NotImplementedError

    @abstractmethod
    def configure_sources(self, *, sources: Any) -> Any: ...

    @property
    @abstractmethod
    def engine_profile(self) -> Any: ...

    @abstractmethod
    async def load_replay(self, replay: Any, *, request: Any) -> Any: ...


@dataclass(frozen=True)
class BookReplay:
    market_slug: str
    token_index: int = 0
    lookback_hours: Optional[float] = None
    start_time: Any = None
    end_time: Any = None
    outcome: Optional[str] = None
    metadata: Any = None


@dataclass(frozen=True)
class MarketDataSupport:
    key: Tuple[str, str, str]
    adapter: Any


class FakeLoader:
    calls: List[Tuple[str, int]] = []

    def __init__(self) -> None:
        self.instrument = FakeInstrument(f"{COND}-{TOKEN}", outcome="Yes")
        self.token_id = TOKEN
        self.resolution_metadata = {"winner": "Yes"}

    @classmethod
    async def from_market_slug(cls, slug: str, token_index: int = 0) -> FakeLoader:
        cls.calls.append((slug, token_index))
        return cls()


@dataclass
class FakeInstrument:
    symbol: str
    outcome: str

    @property
    def id(self) -> Any:
        return SimpleNamespace(symbol=SimpleNamespace(value=self.symbol), value=self.symbol)


ENGINE_PROFILE = object()


def install(monkeypatch: pytest.MonkeyPatch) -> Dict[tuple, MarketDataSupport]:
    """Install the stand-in backtester modules; return its registry."""
    registry: Dict[tuple, MarketDataSupport] = {}
    mods = {
        "prediction_market_extensions": {},
        "prediction_market_extensions.adapters": {},
        "prediction_market_extensions.adapters.prediction_market": {
            "HistoricalReplayAdapter": HistoricalReplayAdapter,
            "LoadedReplay": LoadedReplay,
            "ReplayAdapterKey": ReplayAdapterKey,
            "ReplayCoverageStats": ReplayCoverageStats,
            "ReplayWindow": ReplayWindow,
        },
        "prediction_market_extensions.adapters.prediction_market.backtest_utils": {
            "infer_realized_outcome": lambda instrument: None,
            "infer_realized_outcome_from_metadata": (
                lambda meta, outcome: 1.0 if meta.get("winner") == outcome else 0.0
            ),
        },
        "prediction_market_extensions.adapters.polymarket": {},
        "prediction_market_extensions.adapters.polymarket.loaders": {
            "PolymarketDataLoader": FakeLoader
        },
        "prediction_market_extensions.backtesting": {},
        "prediction_market_extensions.backtesting._replay_specs": {"BookReplay": BookReplay},
        "prediction_market_extensions.backtesting.data_sources": {},
        "prediction_market_extensions.backtesting.data_sources.registry": {
            "MarketDataSupport": MarketDataSupport,
            "register_market_data_support": lambda s: registry.__setitem__(s.key, s),
            "unregister_market_data_support": lambda k: registry.pop(k, None),
        },
        "prediction_market_extensions.backtesting.data_sources.replay_adapters": {
            "L2_BOOK_ENGINE_PROFILE": ENGINE_PROFILE
        },
    }
    for name, attrs in mods.items():
        module = types.ModuleType(name)
        for attr, value in attrs.items():
            setattr(module, attr, value)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(pm_backtesting, "_ADAPTER_CLASS", None)
    FakeLoader.calls = []
    return registry
