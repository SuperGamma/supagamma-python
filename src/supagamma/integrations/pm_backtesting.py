"""prediction-market-backtesting integration: SupaGamma as a replay data vendor.

`prediction-market-backtesting <https://github.com/evan-kolberg/prediction-market-backtesting>`_
(Evan Kolberg's NautilusTrader-based backtester) loads each replay through a
``HistoricalReplayAdapter`` chosen by ``(platform, data_type, vendor)``. This
module adds one more: ``("polymarket", "book", "supagamma")``. Polymarket L2
books and on-chain fills then come from the SupaGamma API.

Install the SDK into the backtester's own environment (it already has
NautilusTrader; ``supagamma[nautilus]`` would also work but asks for a newer
NautilusTrader than the backtester pins)::

    uv pip install supagamma pyarrow
    export SUPAGAMMA_API_KEY=sg_...

Then register the adapter once, before building the experiment::

    from supagamma.integrations import pm_backtesting

    pm_backtesting.register()

    data = MarketDataConfig(
        platform="polymarket",
        data_type="book",
        vendor="supagamma",
        sources=("book:snapshots", "trades:fills"),   # the default
    )
    replays = (
        BookReplay(
            market_slug="will-ludvig-aberg-win-the-2026-masters-tournament",
            token_index=0,
            start_time="2026-04-05T00:00:00Z",
            end_time="2026-04-06T00:00:00Z",
        ),
    )

**Sources.** ``sources`` picks what is downloaded, one ``kind:choice`` per entry:

- ``book:snapshots`` (default): the token's full L2 book every 5 s to 15 min, by
  time to expiry (``GET /v1/download/orderbook``, filtered to the token on the
  server). Each snapshot is one ``OrderBookDeltas`` batch (``CLEAR`` + ``ADD``\\ s).
- ``book:tape``: every ``book`` and ``price_change`` frame the venue sent, since
  2026-06-13, for the ~2,000 tokens the recorder follows. **The tape is served
  venue-wide** (several GB a day, all metered): keep windows to hours. The
  adapter downloads each distinct window once and reuses the file for every
  other replay with the same window (a temporary file, removed with the adapter),
  so give replays that share a period the same start and end.
- ``trades:fills`` (default): every on-chain fill as a ``TradeTick``.
  ``trades:none`` replays the book alone.

**Instruments.** By default the market is resolved the way the backtester's own
vendors do it, with its ``PolymarketDataLoader.from_market_slug`` (Polymarket's
public API, so fees, tick size and the resolution come from the venue). Where
that API is unreachable, give the ids in the replay's ``metadata`` and no
Polymarket request is made::

    BookReplay(
        market_slug="any-label",
        start_time=..., end_time=...,
        metadata={
            "condition_id": "0x...",       # 66 characters
            "token_id": "7132...",         # the outcome token, decimal
            "outcome": "Yes",
            "price_increment": "0.01",     # optional, the finest tick in the window
        },
    )

On this path ``token_index`` is ignored (``token_id`` already names the outcome)
and the realized outcome is unknown, so the backtester cannot settle the position
at resolution. ``price_increment`` defaults to ``"0.01"``; a book price off that
grid raises, so set it to the finest tick the market used in the window.

A replay with no data in its window is skipped (``None``), as the built-in
vendors do. Every other failure (a bad key, a plan that does not cover the
window, a quota, a download cut at its row limit) raises: a backtest should not
quietly run on fewer markets or partial data. A replay is cut at 100,000 fills
and a tape window at 2,000,000 rows (about five busy hours): narrow the window
if either raises ``TruncationWarning``.

Times without a timezone are read as UTC, the backtester's convention.

Call :func:`register` at module level in your experiment script, not under
``if __name__ == "__main__"``: the backtester's optimizer and isolated replays
run in ``spawn``\\ ed processes, which re-import the script and so register too.

The SDK imports neither the backtester nor NautilusTrader until :func:`register`
or :func:`create_adapter` is called; either raises
:class:`~supagamma.MissingDependencyError` when one is missing.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import heapq
import logging
import tempfile
import threading
import weakref
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from .._errors import MissingDependencyError
from ..replay import _parse_iso
from . import nautilus as sgn

if TYPE_CHECKING:  # pragma: no cover
    from .._client import SupaGamma

__all__ = [
    "PLATFORM",
    "DATA_TYPE",
    "VENDOR",
    "DEFAULT_SOURCES",
    "SourceSelection",
    "create_adapter",
    "register",
    "unregister",
]

PLATFORM = "polymarket"
DATA_TYPE = "book"
VENDOR = "supagamma"
DEFAULT_SOURCES: Tuple[str, ...] = ("book:snapshots", "trades:fills")

_BOOK_CHOICES = ("snapshots", "tape")
_TRADE_CHOICES = ("fills", "none")
_INSTALL_HINT = (
    "the prediction-market-backtesting integration runs inside that project's "
    "environment: install supagamma there (uv pip install supagamma pyarrow) and "
    "run from its checkout, so prediction_market_extensions and nautilus_trader import"
)
_UTC = timezone.utc
_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceSelection:
    """What a backtest's ``sources`` resolved to. ``summary`` is what the runner logs."""

    book: str = "snapshots"
    trades: str = "fills"
    summary: str = field(default="", compare=False)


def _parse_sources(sources: Optional[Sequence[str]]) -> SourceSelection:
    """``("book:tape", "trades:none")`` -> a selection. Unknown entries raise.

    The message names the accepted values, never the entry itself.
    """
    book, trades = "snapshots", "fills"
    seen = set()
    for raw in sources or ():
        if not isinstance(raw, str):
            raise TypeError("each source must be a string such as 'book:snapshots'.")
        kind, _, choice = raw.strip().casefold().partition(":")
        if kind in seen:
            raise ValueError(f"the '{kind}' source is given more than once.")
        if kind == "book" and choice in _BOOK_CHOICES:
            book = choice
        elif kind == "trades" and choice in _TRADE_CHOICES:
            trades = choice
        else:
            raise ValueError(
                "SupaGamma sources are 'book:snapshots' or 'book:tape', and "
                "'trades:fills' or 'trades:none'."
            )
        seen.add(kind)
    summary = f"SupaGamma API: book={book}, trades={trades}"
    return SourceSelection(book=book, trades=trades, summary=summary)


_SELECTION: contextvars.ContextVar[Optional[SourceSelection]] = contextvars.ContextVar(
    "supagamma_pm_backtesting_sources", default=None
)


def _current_selection() -> SourceSelection:
    """The sources the runner configured, or the defaults outside ``configure_sources``."""
    selection = _SELECTION.get()
    return selection if selection is not None else _parse_sources(())


@contextlib.contextmanager
def _configured(sources: Optional[Sequence[str]]) -> Iterator[SourceSelection]:
    selection = _parse_sources(sources)
    token = _SELECTION.set(selection)
    try:
        yield selection
    finally:
        _SELECTION.reset(token)


# --- lazy imports ---------------------------------------------------------------------


def _pm() -> SimpleNamespace:
    """The backtester's names this module uses, imported on first use."""
    try:
        from prediction_market_extensions.adapters.prediction_market import (
            HistoricalReplayAdapter,
            LoadedReplay,
            ReplayAdapterKey,
            ReplayCoverageStats,
            ReplayWindow,
        )
        from prediction_market_extensions.adapters.prediction_market.backtest_utils import (
            infer_realized_outcome,
            infer_realized_outcome_from_metadata,
        )
        from prediction_market_extensions.backtesting._replay_specs import BookReplay
        from prediction_market_extensions.backtesting.data_sources.registry import (
            MarketDataSupport,
            register_market_data_support,
            unregister_market_data_support,
        )
    except ImportError:
        raise MissingDependencyError(_INSTALL_HINT) from None
    return SimpleNamespace(
        HistoricalReplayAdapter=HistoricalReplayAdapter,
        LoadedReplay=LoadedReplay,
        ReplayAdapterKey=ReplayAdapterKey,
        ReplayCoverageStats=ReplayCoverageStats,
        ReplayWindow=ReplayWindow,
        infer_realized_outcome=infer_realized_outcome,
        infer_realized_outcome_from_metadata=infer_realized_outcome_from_metadata,
        BookReplay=BookReplay,
        MarketDataSupport=MarketDataSupport,
        register_market_data_support=register_market_data_support,
        unregister_market_data_support=unregister_market_data_support,
    )


def _engine_profile() -> Any:
    """The backtester's own L2 Polymarket venue profile (passive-book fills, its fee model)."""
    try:
        from prediction_market_extensions.backtesting.data_sources.replay_adapters import (
            L2_BOOK_ENGINE_PROFILE,
        )
    except ImportError:
        raise MissingDependencyError(_INSTALL_HINT) from None
    return L2_BOOK_ENGINE_PROFILE


def _slug_loader() -> Any:
    try:
        from prediction_market_extensions.adapters.polymarket.loaders import (
            PolymarketDataLoader,
        )
    except ImportError:
        raise MissingDependencyError(_INSTALL_HINT) from None
    return PolymarketDataLoader


def _book_tools() -> SimpleNamespace:
    try:
        from nautilus_trader.model.book import OrderBook
        from nautilus_trader.model.data import OrderBookDeltas
        from nautilus_trader.model.enums import BookType, RecordFlag
    except ImportError:
        raise MissingDependencyError(_INSTALL_HINT) from None
    return SimpleNamespace(
        OrderBook=OrderBook,
        OrderBookDeltas=OrderBookDeltas,
        BookType=BookType,
        RecordFlag=RecordFlag,
    )


# --- conversions --------------------------------------------------------------------


def _batch(deltas: Sequence[Any]) -> List[Any]:
    """``OrderBookDelta`` list -> one ``OrderBookDeltas`` per ``F_LAST``-closed batch.

    The backtester counts and replays books as ``OrderBookDeltas``. A trailing
    batch without ``F_LAST`` (never produced by the SDK's converters) is kept.
    """
    tools = _book_tools()
    last = int(tools.RecordFlag.F_LAST)
    out: List[Any] = []
    pending: List[Any] = []
    for delta in deltas:
        pending.append(delta)
        if int(delta.flags) & last:
            out.append(tools.OrderBookDeltas(pending[0].instrument_id, pending))
            pending = []
    if pending:
        out.append(tools.OrderBookDeltas(pending[0].instrument_id, pending))
    return out


def _midpoints(instrument: Any, batches: Sequence[Any]) -> Tuple[float, ...]:
    """Mid prices after each batch, for the backtester's ``min_price_range`` filter."""
    tools = _book_tools()
    book = tools.OrderBook(instrument.id, book_type=tools.BookType.L2_MBP)
    prices: List[float] = []
    for batch in batches:
        book.apply_deltas(batch)
        bid, ask = book.best_bid_price(), book.best_ask_price()
        if bid is not None and ask is not None:
            prices.append((float(bid) + float(ask)) / 2.0)
    return tuple(prices)


def _merge(books: Sequence[Any], trades: Sequence[Any]) -> Tuple[Any, ...]:
    """Both streams in ``ts_init`` order; at equal times the book comes first."""
    keyed_books = ((int(b.ts_init), 0, i, b) for i, b in enumerate(books))
    keyed_trades = ((int(t.ts_init), 1, i, t) for i, t in enumerate(trades))
    return tuple(item[3] for item in heapq.merge(keyed_books, keyed_trades))


def _moment(value: Any, name: str) -> datetime:
    """A backtester time (ISO string, datetime or pandas Timestamp) as aware UTC.

    Naive values are UTC, the backtester's own convention. Never echoes input.
    """
    if isinstance(value, str):
        text = value.strip()
        parsed = _parse_iso(text)
        if parsed is None:
            try:
                parsed = datetime.fromisoformat(text)
            except ValueError:
                raise ValueError(
                    f"{name} must be an ISO-8601 time, e.g. '2026-04-05T00:00:00Z'."
                ) from None
    elif isinstance(value, datetime):  # pandas.Timestamp is a datetime
        parsed = value
    else:
        raise TypeError(f"{name} must be a datetime or an ISO-8601 string.")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        parsed = parsed.replace(tzinfo=_UTC)
    return parsed.astimezone(_UTC)


def _window(replay: Any, request: Any) -> Tuple[datetime, datetime]:
    end_raw = replay.end_time if replay.end_time is not None else request.default_end_time
    end = _moment(end_raw, "end_time") if end_raw is not None else datetime.now(_UTC)
    start_raw = replay.start_time if replay.start_time is not None else request.default_start_time
    if start_raw is not None:
        start = _moment(start_raw, "start_time")
    else:
        hours = replay.lookback_hours
        if hours is None:
            hours = request.default_lookback_hours
        if hours is None and request.default_lookback_days is not None:
            hours = float(request.default_lookback_days) * 24.0
        if hours is None:
            raise ValueError("a SupaGamma book replay needs start_time/end_time or lookback_hours.")
        start = end - timedelta(hours=float(hours))
    if start >= end:
        raise ValueError("start_time must be earlier than end_time.")
    return start, end


def _ns(moment: datetime) -> int:
    return sgn._to_ns(moment)


# --- the adapter ----------------------------------------------------------------------


_SINGLE_MARKET_FIELDS = (
    "market_slug",
    "token_index",
    "lookback_hours",
    "start_time",
    "end_time",
    "outcome",
    "metadata",
)

_ADAPTER_CLASS: Optional[type] = None


def _adapter_class() -> type:
    """Build the adapter class on first use: its base class lives in the backtester."""
    global _ADAPTER_CLASS
    if _ADAPTER_CLASS is not None:
        return _ADAPTER_CLASS
    pm = _pm()

    class SupaGammaBookReplayAdapter(pm.HistoricalReplayAdapter):  # type: ignore[misc,name-defined]
        """``("polymarket", "book", "supagamma")``: L2 books and fills from SupaGamma."""

        def __init__(self, client: Optional[SupaGamma] = None) -> None:
            self._client = client
            self._lock = threading.Lock()
            # book:tape downloads, one per distinct window, shared across replays.
            # A window's entry is its file, None for an empty window, or the error
            # its download raised (re-raised, so a cut tape is paid for only once).
            self._tapes: Dict[Tuple[int, int], Union[Path, None, BaseException]] = {}
            self._tape_locks: Dict[Tuple[int, int], threading.Lock] = {}
            self._tape_dir: Optional[str] = None

        @property
        def key(self) -> Any:
            return pm.ReplayAdapterKey(PLATFORM, VENDOR, DATA_TYPE)

        @property
        def replay_spec_type(self) -> type:
            return pm.BookReplay

        @property
        def engine_profile(self) -> Any:
            return _engine_profile()

        def configure_sources(
            self, *, sources: Sequence[str]
        ) -> contextlib.AbstractContextManager[Any]:
            return _configured(sources)

        def build_single_market_replay(self, *, field_values: Mapping[str, Any]) -> Any:
            if field_values.get("market_slug") is None:
                raise ValueError("market_slug is required for this backtest selection.")
            fields = {
                name: field_values[name]
                for name in _SINGLE_MARKET_FIELDS
                if field_values.get(name) is not None
            }
            fields["market_slug"] = str(fields["market_slug"])
            fields["token_index"] = int(fields.get("token_index", 0))
            return pm.BookReplay(**fields)

        def client(self) -> SupaGamma:
            with self._lock:  # loads run in worker threads
                if self._client is None:
                    from .._client import SupaGamma

                    self._client = SupaGamma()  # SUPAGAMMA_API_KEY
                return self._client

        def _tape_deltas(
            self, client: Any, instrument: Any, token: str, start: datetime, end: datetime
        ) -> List[Any]:
            """One venue-wide download per window; other tokens are read from the file."""
            key = (_ns(start), _ns(end))
            with self._lock:
                key_lock = self._tape_locks.setdefault(key, threading.Lock())
                if self._tape_dir is None:
                    tmp = tempfile.TemporaryDirectory(prefix="supagamma-tapes-")
                    weakref.finalize(self, tmp.cleanup)
                    self._tape_dir = tmp.name
                tape_dir = self._tape_dir
            with key_lock:
                if key in self._tapes:
                    cached = self._tapes[key]
                    if cached is None:
                        return []
                    if isinstance(cached, BaseException):
                        raise cached
                    if cached.exists():
                        records = list(sgn.read_tape(cached, token_id=token))
                        return sgn.deltas_from_tape(records, instrument, token_id=token)
                    del self._tapes[key]  # removed from disk meanwhile: download again
                target = Path(tape_dir) / f"tape-{key[0]}-{key[1]}.parquet"
                try:
                    deltas = sgn.load_book_deltas(
                        client,
                        instrument,
                        start,
                        end,
                        token_id=token,
                        save_to=target,
                        raise_on_truncation=True,
                    )
                except sgn.TruncationWarning as exc:
                    self._tapes[key] = exc
                    raise
                except BaseException:
                    with contextlib.suppress(OSError):
                        target.unlink()
                    raise
                # Nothing is saved for an empty window.
                self._tapes[key] = target if target.exists() else None
                return deltas

        async def _instrument(self, replay: Any) -> Tuple[Any, str, Optional[float]]:
            """(instrument, token id, realized outcome or None)."""
            meta = dict(replay.metadata or {})
            if meta.get("condition_id") is not None or meta.get("token_id") is not None:
                outcome = meta.get("outcome") or replay.outcome
                if meta.get("condition_id") is None or meta.get("token_id") is None:
                    raise ValueError("metadata needs both condition_id and token_id.")
                if not outcome:
                    raise ValueError("metadata ids need an outcome name, e.g. 'Yes'.")
                instrument = sgn.binary_option(
                    str(meta["condition_id"]),
                    str(meta["token_id"]),
                    outcome=str(outcome),
                    price_increment=str(meta.get("price_increment", "0.01")),
                )
                return instrument, sgn.token_id_of(instrument), None
            loader = await _slug_loader().from_market_slug(
                replay.market_slug, token_index=int(replay.token_index)
            )
            instrument = loader.instrument
            token = getattr(loader, "token_id", None) or sgn.token_id_of(instrument)
            resolution = getattr(loader, "resolution_metadata", None)
            if resolution:
                realized = pm.infer_realized_outcome_from_metadata(
                    resolution, str(getattr(instrument, "outcome", "") or "")
                )
            else:
                realized = pm.infer_realized_outcome(instrument)
            return instrument, str(token), realized

        def _fetch(
            self,
            selection: SourceSelection,
            instrument: Any,
            token: str,
            start: datetime,
            end: datetime,
            min_record_count: int,
            min_price_range: float,
        ) -> Tuple[List[Any], List[Any], Tuple[float, ...]]:
            """Download and convert, off the event loop: (book batches, trades, mids)."""
            client = self.client()
            if selection.book == "tape":
                deltas = self._tape_deltas(client, instrument, token, start, end)
            else:
                # The orderbook route accepts an outcome token as market_id.
                deltas = sgn.load_book_snapshots(
                    client, token, instrument, start, end, token_id=token
                )
            trades: List[Any] = []
            if selection.trades == "fills":
                trades = sgn.load_trades(
                    client,
                    instrument,
                    start,
                    end,
                    token_id=token,
                    raise_on_truncation=True,
                )
            books = _batch(deltas)
            wanted = min_price_range > 0.0 and len(books) >= min_record_count
            prices = _midpoints(instrument, books) if wanted else ()
            return books, trades, prices

        async def load_replay(self, replay: Any, *, request: Any) -> Any:
            selection = _current_selection()
            start, end = _window(replay, request)
            instrument, token, realized = await self._instrument(replay)
            books, trades, prices = await asyncio.to_thread(
                self._fetch,
                selection,
                instrument,
                token,
                start,
                end,
                int(request.min_record_count),
                float(request.min_price_range),
            )
            label = str(replay.market_slug)
            if not books and not trades:
                _log.warning("Skip %s: SupaGamma returned no data in the window", label)
                return None
            if len(books) < int(request.min_record_count):
                _log.warning(
                    "Skip %s: %d book events < %d required",
                    label,
                    len(books),
                    int(request.min_record_count),
                )
                return None
            if float(request.min_price_range) > 0.0:
                spread = (max(prices) - min(prices)) if prices else 0.0
                if spread < float(request.min_price_range):
                    _log.warning("Skip %s: price range %.3f too small", label, spread)
                    return None
            records = await asyncio.to_thread(_merge, books, trades)
            stamps = [int(r.ts_init) for r in records]
            return pm.LoadedReplay(
                replay=replay,
                instrument=instrument,
                records=records,
                outcome=str(getattr(instrument, "outcome", "") or replay.outcome or ""),
                realized_outcome=realized,
                metadata=dict(replay.metadata or {}),
                requested_window=pm.ReplayWindow(start_ns=_ns(start), end_ns=_ns(end)),
                loaded_window=pm.ReplayWindow(start_ns=min(stamps), end_ns=max(stamps)),
                coverage_stats=pm.ReplayCoverageStats(
                    count=len(books),
                    count_key="book_events",
                    market_key="slug",
                    market_id=label,
                    prices=prices,
                ),
                instrument_ids=(instrument.id,),
            )

    _ADAPTER_CLASS = SupaGammaBookReplayAdapter
    return _ADAPTER_CLASS


def create_adapter(client: Optional[SupaGamma] = None) -> Any:
    """A SupaGamma ``HistoricalReplayAdapter``. Without ``client``, one is made on first
    load from ``SUPAGAMMA_API_KEY``."""
    return _adapter_class()(client)


def register(client: Optional[SupaGamma] = None) -> Any:
    """Register the adapter under ``("polymarket", "book", "supagamma")`` and return it.

    Calling it again replaces the earlier registration (for example with another client).
    """
    pm = _pm()
    adapter = create_adapter(client)
    pm.register_market_data_support(
        pm.MarketDataSupport(key=(PLATFORM, DATA_TYPE, VENDOR), adapter=adapter)
    )
    return adapter


def unregister() -> None:
    """Remove the registration, if any."""
    _pm().unregister_market_data_support((PLATFORM, DATA_TYPE, VENDOR))
