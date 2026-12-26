"""NautilusTrader integration: SupaGamma Polymarket data as Nautilus objects.

    pip install "supagamma[nautilus]"      # NautilusTrader needs Python 3.12+

    from supagamma import SupaGamma
    from supagamma.integrations import nautilus as sgn

    client = SupaGamma()
    instrument = sgn.binary_option(
        condition_id="0xabc...", token_id="7123...", outcome="Yes", price_increment="0.01"
    )
    deltas = sgn.load_book_snapshots(client, "1254468", instrument, start, end)
    trades = sgn.load_trades(client, instrument, start, end)
    sgn.write_catalog("./catalog", instrument, deltas, trades)

Polymarket stopped serving its CLOB ``/orderbook-history`` endpoint around
2026-02-20, and NautilusTrader's ``PolymarketDataLoader`` dropped its
order-book history methods with it. This module fills that gap from SupaGamma.

**Three sources, one output.** Every loader returns plain lists of Nautilus
``OrderBookDelta`` or ``TradeTick`` objects for ONE outcome token, ready for
``BacktestEngine.add_data`` or :func:`write_catalog`.

- :func:`load_book_snapshots` / :func:`deltas_from_snapshots`: per-market L2
  snapshots from ``GET /v1/download/orderbook`` (every 5 s to 15 min, by time to
  expiry). Filtered to one token on the server, so cheap. Each snapshot becomes
  a ``CLEAR`` plus one ``ADD`` per level, all flagged ``F_SNAPSHOT``. This is
  what the removed Nautilus loader produced.
- :func:`load_book_deltas` / :func:`deltas_from_tape`: the event-granular delta
  tape (``polymarket_l2_deltas`` via ``GET /v1/download/raw``): every ``book``
  and ``price_change`` frame the venue sent, for the ~2,000 tokens the recorder
  follows (ranked by volume, refreshed through the day), since 2026-06-13.
  **The tape is served venue-wide**: there is no per-market filter, so a window
  downloads (and meters) every recorded token, about 9-10 million rows and
  several GB a day. Keep windows short; the token is picked out locally.
- :func:`load_trades` / :func:`trades_from_fills`: every on-chain fill since
  2024-02-01 from ``GET /v1/download/trades``. :func:`trades_from_tape` reads the
  venue's own ``last_trade_price`` prints from the ``polymarket_trades`` tape.

**Conversion rules** (they mirror NautilusTrader's live Polymarket adapter, so
a backtest sees what a live strategy would):

- ``ts_event`` is the venue's timestamp (frame ``timestamp``, block time for a
  fill, capture time for a snapshot); ``ts_init`` is when SupaGamma received
  it (``recv_ts``) where that is known, else ``ts_event``. Both in nanoseconds.
- ``sequence`` is ``0``: Polymarket publishes no sequence numbers, and Nautilus
  asks for zero when the source has none.
- ``F_LAST`` closes every batch: the last level of a snapshot, the last change
  for this token in a ``price_change`` frame. A ``price_change`` with size 0 is
  a ``DELETE``; any other size is the level's new absolute size (``UPDATE``).
- Book prices must fit the instrument's precision exactly; a price that does
  not (for example after a ``tick_size_change`` to a finer tick) raises
  ``ValueError`` rather than being rounded into a different level. Build the
  instrument with the finest tick the market used in your window.

The base SDK does not depend on NautilusTrader: it is imported on first use,
and a missing install raises :class:`~supagamma.MissingDependencyError` before
any request is sent.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import tempfile
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from pathlib import Path
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from .._errors import MissingDependencyError, NoDataInRangeError, ResponseShapeError
from ..replay import BookState, _is_token_id, _parse_iso, _parse_time, parse_row

if TYPE_CHECKING:  # pragma: no cover
    from .._client import SupaGamma

__all__ = [
    "POLYMARKET_VENUE",
    "EXCHANGE_ADDRESSES",
    "ConversionStats",
    "TruncationWarning",
    "polymarket_instrument_id",
    "binary_option",
    "token_id_of",
    "deltas_from_snapshots",
    "deltas_from_tape",
    "trades_from_fills",
    "trades_from_tape",
    "read_tape",
    "load_book_snapshots",
    "load_book_deltas",
    "load_trades",
    "write_catalog",
]

#: The venue NautilusTrader's Polymarket adapter registers instruments under.
POLYMARKET_VENUE = "POLYMARKET"

#: Polymarket's exchange contracts (lowercase). An on-chain match emits one
#: ``OrderFilled`` per order: one per maker order, plus one for the taker's order
#: in which the exchange contract itself is the counterparty (``taker``). Those
#: taker-order rows repeat volume already counted on the maker rows, at the
#: taker's average price, so :func:`trades_from_fills` leaves them out.
EXCHANGE_ADDRESSES: FrozenSet[str] = frozenset(
    {
        "0x4bfb41d5b3570defd03c39a9a4d8de6bd8b8982e",  # CTF Exchange v1 (to 2026-04-28)
        "0xc5d563a36ae78145c45a50134d48a1215220f80a",  # Neg-risk CTF Exchange v1
        "0xe111180000d2663c0091e4f400237545b87b996b",  # CTF Exchange v2 (from 2026-04-28)
        "0xe2222d279d744050d28e00520010520000310f59",  # Neg-risk CTF Exchange v2
        "0xe3333700ca9d93003f00f0f71f8515005f6c00aa",  # Exchange v3
    }
)

_INSTALL_HINT = (
    'the NautilusTrader integration needs nautilus_trader: pip install "supagamma[nautilus]" '
    "(NautilusTrader requires Python 3.12 or newer)"
)
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_NS_PER_MS = 1_000_000
#: The server's ceiling on ``limit`` for ``/v1/download/raw``.
MAX_TAPE_LIMIT = 2_000_000
#: Book prices are the venue's decimal strings: anything off the instrument's
#: grid by more than float noise is a precision mismatch, not rounding.
_BOOK_PRICE_TOLERANCE = 1e-9


class TruncationWarning(UserWarning):
    """A tape download came back with exactly ``limit`` rows, so it is probably a prefix.

    ``/v1/download/raw`` cuts a window at ``limit`` rows and the SDK cannot see
    the server's truncation header, so a full page is reported this way. The
    events after the cut are missing: split the window and fetch the rest.
    """


@dataclass
class ConversionStats:
    """Counters a conversion fills in when you pass one. Useful for checking coverage."""

    #: Records read (tape rows, snapshots or fill rows), before the token filter.
    records: int = 0
    #: ``book`` frames / snapshots turned into a CLEAR + ADD batch.
    snapshots: int = 0
    #: ``price_change`` entries turned into UPDATE / DELETE deltas.
    changes: int = 0
    #: ``price_change`` entries dropped because no snapshot of this token had been
    #: seen yet in the window (there is no book to apply them to).
    changes_before_snapshot: int = 0
    #: ``price_change`` entries dropped after a ``tick_size_change``, until the
    #: venue's next ``book`` frame (what the live adapter does).
    changes_after_tick_change: int = 0
    #: ``price_change`` entries dropped after a recorder reconnect (``gap_marker``),
    #: until this token's next ``book`` frame: changes during the outage were not
    #: captured, so the book is unknown until it is re-anchored.
    changes_after_gap: int = 0
    #: Non-zero book sizes that round to zero at the instrument's size precision.
    #: The update (or snapshot level) is skipped, never turned into a DELETE.
    size_underflow: int = 0
    #: Tape rows with no ``recv_ts``, skipped.
    missing_recv_ts: int = 0
    #: ``tick_size_change`` frames for this token.
    tick_size_changes: int = 0
    #: Recorder reconnect markers (``gap_marker``) in the window.
    gap_markers: int = 0
    #: Trade ticks produced.
    trades: int = 0
    #: Fill rows skipped because they are the taker order's own fill.
    taker_fills_skipped: int = 0
    #: Fills whose share quantity rounds to zero at the instrument's size precision.
    dust_skipped: int = 0
    #: Trade prices that were not on the instrument's price grid and were rounded.
    prices_rounded: int = 0


# --- lazy import -------------------------------------------------------------------


_NT: Optional[SimpleNamespace] = None


def _nt() -> SimpleNamespace:
    """The NautilusTrader names this module uses, imported once, on first use."""
    global _NT
    if _NT is None:
        try:
            from nautilus_trader.model.currencies import pUSD
            from nautilus_trader.model.data import BookOrder, OrderBookDelta, TradeTick
            from nautilus_trader.model.enums import (
                AggressorSide,
                AssetClass,
                BookAction,
                OrderSide,
                RecordFlag,
            )
            from nautilus_trader.model.identifiers import InstrumentId, Symbol, TradeId
            from nautilus_trader.model.instruments import BinaryOption
            from nautilus_trader.model.objects import Price, Quantity
        except ImportError:
            raise MissingDependencyError(_INSTALL_HINT) from None
        _NT = SimpleNamespace(
            pUSD=pUSD,
            BookOrder=BookOrder,
            OrderBookDelta=OrderBookDelta,
            TradeTick=TradeTick,
            AggressorSide=AggressorSide,
            AssetClass=AssetClass,
            BookAction=BookAction,
            OrderSide=OrderSide,
            RecordFlag=RecordFlag,
            InstrumentId=InstrumentId,
            Symbol=Symbol,
            TradeId=TradeId,
            BinaryOption=BinaryOption,
            Price=Price,
            Quantity=Quantity,
        )
    return _NT


def _require_pyarrow() -> Any:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise MissingDependencyError(
            'reading a Parquet download needs pyarrow: pip install "supagamma[nautilus]"'
        ) from None
    return pq


# --- instruments --------------------------------------------------------------------


def polymarket_instrument_id(condition_id: str, token_id: str) -> Any:
    """``InstrumentId`` in the form NautilusTrader's Polymarket adapter uses.

    ``{condition_id}-{token_id}.POLYMARKET``, so data written here lines up with
    instruments from ``PolymarketInstrumentProvider`` and ``PolymarketDataLoader``.
    """
    nt = _nt()
    condition, token = _check_condition(condition_id), _check_token(token_id)
    return nt.InstrumentId.from_str(f"{condition}-{token}.{POLYMARKET_VENUE}")


def binary_option(
    condition_id: str,
    token_id: str,
    *,
    outcome: str,
    price_increment: str = "0.01",
    size_increment: str = "0.000001",
    description: Optional[str] = None,
    expiration: Optional[Union[datetime, str]] = None,
    maker_fee: Union[Decimal, str, int] = 0,
    taker_fee: Union[Decimal, str, int] = 0,
    ts_init: int = 0,
) -> Any:
    """A Nautilus ``BinaryOption`` for one Polymarket outcome token.

    Mirrors ``PolymarketInstrumentProvider``: venue ``POLYMARKET``, pUSD
    collateral, ``size_increment`` 0.000001 (fills settle in 6-decimal units).
    Use it when you have no Polymarket API access; with access, the adapter's own
    provider or ``PolymarketDataLoader.from_market_slug`` gives the same id plus
    the live fee schedule.

    ``price_increment`` is the market's tick size (``"0.01"`` for most markets,
    ``"0.001"`` near 0 or 1). Pick the finest tick the market used in your
    window: book prices that do not fit raise rather than round. ``expiration``
    defaults to "never" (the market's end date, if you have it, is better).
    Fees default to zero; Polymarket charges taker fees on some markets, so set
    them for a realistic fill model.
    """
    nt = _nt()
    if not isinstance(outcome, str) or not outcome.strip():
        raise ValueError("outcome must be the outcome's name, e.g. 'Yes'.")
    instrument_id = polymarket_instrument_id(condition_id, token_id)
    price_inc = nt.Price.from_str(_check_increment(price_increment, "price_increment"))
    size_inc = nt.Quantity.from_str(_check_increment(size_increment, "size_increment"))
    if expiration is None:
        expiration_ns = 2**63 - 1
    else:
        expiration_ns = _to_ns(_parse_time(expiration, "expiration"))
    return nt.BinaryOption(
        instrument_id=instrument_id,
        raw_symbol=nt.Symbol(_check_token(token_id)),
        asset_class=nt.AssetClass.ALTERNATIVE,
        currency=nt.pUSD,
        price_precision=price_inc.precision,
        size_precision=size_inc.precision,
        price_increment=price_inc,
        size_increment=size_inc,
        activation_ns=0,
        expiration_ns=expiration_ns,
        ts_event=ts_init,
        ts_init=ts_init,
        maker_fee=_check_fee(maker_fee, "maker_fee"),
        taker_fee=_check_fee(taker_fee, "taker_fee"),
        outcome=outcome.strip(),
        description=description,
    )


def token_id_of(instrument: Any) -> str:
    """The outcome token id inside a Polymarket instrument id (``{condition}-{token}``)."""
    symbol = str(instrument.id.symbol.value)
    parts = symbol.split("-")
    if len(parts) != 2 or not _is_token_id(parts[1]):
        raise ValueError(
            "the instrument id is not a Polymarket '{condition_id}-{token_id}' id; "
            "pass token_id= explicitly."
        )
    return parts[1]


# --- order book: snapshots ---------------------------------------------------------------


def deltas_from_snapshots(
    snapshots: Iterable[Union[BookState, Mapping[str, Any]]],
    instrument: Any,
    *,
    token_id: Optional[str] = None,
    stats: Optional[ConversionStats] = None,
) -> List[Any]:
    """Full-depth snapshots as Nautilus ``OrderBookDelta`` batches, oldest first.

    ``snapshots`` are :class:`~supagamma.BookState` objects (from
    ``client.replay(...).snapshots()``) or raw ``/v1/download/orderbook`` JSON
    rows. Rows for other tokens are skipped. Each snapshot becomes ``CLEAR`` then
    one ``ADD`` per level, every delta flagged ``F_SNAPSHOT`` and the last one
    also ``F_LAST``; ``ts_event`` and ``ts_init`` are the capture time. An empty
    book (both sides empty, as near resolution) is a lone ``CLEAR`` with
    ``F_LAST``, so the book empties instead of keeping stale levels.
    """
    nt = _nt()
    token = _check_token(token_id) if token_id is not None else token_id_of(instrument)
    stats = stats if stats is not None else ConversionStats()
    books: List[BookState] = []
    for item in snapshots:
        stats.records += 1
        book = item if isinstance(item, BookState) else parse_row(item)
        if book.token_id == token:
            books.append(book)
    books.sort(key=lambda b: b.timestamp)  # stable: equal times keep their order

    out: List[Any] = []
    for book in books:
        ts = _to_ns(book.timestamp)
        levels: List[Tuple[Any, Any, Any]] = []
        for side, raw_levels in ((nt.OrderSide.BUY, book.bids), (nt.OrderSide.SELL, book.asks)):
            for price, size in raw_levels:
                levels.append((side, price, size))
        out.extend(_snapshot_batch(nt, instrument, levels, ts, ts, stats))
        stats.snapshots += 1
    return out


def _snapshot_batch(
    nt: SimpleNamespace,
    instrument: Any,
    levels: Sequence[Tuple[Any, Any, Any]],
    ts_event: int,
    ts_init: int,
    stats: ConversionStats,
) -> List[Any]:
    """CLEAR + ADDs, all ``F_SNAPSHOT``, ``F_LAST`` on the last.

    Zero sizes are skipped; a non-zero size that rounds to zero is skipped and
    counted as ``size_underflow``.
    """
    snap = int(nt.RecordFlag.F_SNAPSHOT)
    last = int(nt.RecordFlag.F_LAST)
    orders = []
    for side, price, size in levels:
        qty = _size(instrument, size)
        if qty is None:
            if _float(size, "size") > 0:
                stats.size_underflow += 1
            continue
        orders.append(nt.BookOrder(side, _book_price(instrument, price), qty, 0))
    batch = [
        nt.OrderBookDelta(
            instrument.id,
            nt.BookAction.CLEAR,
            None,
            snap | (last if not orders else 0),
            0,
            ts_event,
            ts_init,
        )
    ]
    for i, order in enumerate(orders):
        flags = snap | (last if i == len(orders) - 1 else 0)
        batch.append(
            nt.OrderBookDelta(instrument.id, nt.BookAction.ADD, order, flags, 0, ts_event, ts_init)
        )
    return batch


# --- order book: the delta tape --------------------------------------------------------


def deltas_from_tape(
    records: Iterable[Mapping[str, Any]],
    instrument: Any,
    *,
    token_id: Optional[str] = None,
    stats: Optional[ConversionStats] = None,
) -> List[Any]:
    """The ``polymarket_l2_deltas`` tape as Nautilus ``OrderBookDelta`` batches for one token.

    ``records`` are ``shape='raw'`` rows: ``{"recv_ts": <epoch ms>, "frame":
    <venue frame, JSON text>}`` (see :func:`read_tape` for files). Frames are
    applied in ``recv_ts`` order:

    - ``book``: the token's full book. ``CLEAR`` + ``ADD`` per level, all
      ``F_SNAPSHOT``, ``F_LAST`` on the last.
    - ``price_change``: this token's entries in the frame (a frame can carry
      both outcomes) become one batch, ``F_LAST`` on the last. Size 0 is a
      ``DELETE``, anything else an ``UPDATE`` to that absolute size. Entries
      before the window's first ``book`` for the token are dropped (counted in
      ``stats``): applying them to an empty book would invent a book.
    - ``tick_size_change``: checked against the instrument's precision; then,
      as the live adapter does, changes are dropped until the next ``book``.
    - ``gap_marker`` (a recorder reconnect): changes are dropped until the
      token's next ``book``, because changes during the outage were not
      captured. The marker names a shard, not tokens, so every token is held.
    - A non-zero size too small for the instrument's size precision is skipped
      and counted (``size_underflow``), never turned into a ``DELETE``.
    - Rows without ``recv_ts`` are skipped and counted (``missing_recv_ts``).

    So start the window a little before the moment you care about, to catch a
    ``book`` frame. The venue sends one on subscription and after trades.
    """
    nt = _nt()
    token = _check_token(token_id) if token_id is not None else token_id_of(instrument)
    stats = stats if stats is not None else ConversionStats()

    # Filter first (cheap substring test, then parse), then order by recv_ts.
    picked: List[Tuple[int, int, Dict[str, Any]]] = []
    for index, record in enumerate(records):
        stats.records += 1
        frame = record.get("frame")
        if isinstance(frame, str):
            if token not in frame and "gap_marker" not in frame:
                continue
            msg = _load_frame(frame)
        elif isinstance(frame, Mapping):
            msg = dict(frame)
        else:
            raise ResponseShapeError("a tape row carried no frame")
        recv_ms = _recv_ms(record.get("recv_ts"))
        if recv_ms is None:
            stats.missing_recv_ts += 1
            continue
        picked.append((recv_ms, index, msg))
    picked.sort(key=lambda item: (item[0], item[1]))

    out: List[Any] = []
    have_book = False
    # Why changes are on hold until the next ``book``: "tick", "gap" or None.
    awaiting: Optional[str] = None
    last = int(nt.RecordFlag.F_LAST)
    for recv_ms, _, msg in picked:
        if msg.get("event") == "gap_marker":
            # The marker names a shard, not tokens, so assume ours was on it.
            stats.gap_markers += 1
            if have_book and awaiting is None:
                awaiting = "gap"
            continue
        ts_init = recv_ms * _NS_PER_MS
        ts_event = _frame_ts(msg, ts_init)
        kind = msg.get("event_type")
        if kind == "book":
            if str(msg.get("asset_id")) != token:
                continue
            levels: List[Tuple[Any, Any, Any]] = []
            for side, key in ((nt.OrderSide.BUY, "bids"), (nt.OrderSide.SELL, "asks")):
                for level in _frame_levels(msg.get(key), key):
                    levels.append((side, level[0], level[1]))
            out.extend(_snapshot_batch(nt, instrument, levels, ts_event, ts_init, stats))
            stats.snapshots += 1
            have_book, awaiting = True, None
        elif kind == "price_change":
            entries = _changes_for(msg, token)
            if not entries:
                continue
            if not have_book:
                stats.changes_before_snapshot += len(entries)
                continue
            if awaiting == "tick":
                stats.changes_after_tick_change += len(entries)
                continue
            if awaiting == "gap":
                stats.changes_after_gap += len(entries)
                continue
            batch = []
            for entry in entries:
                side = _order_side(nt, entry.get("side"))
                price = _book_price(instrument, entry.get("price"))
                if _float(entry.get("size"), "size") == 0:
                    action = nt.BookAction.DELETE
                    qty = nt.Quantity(0, instrument.size_precision)
                else:
                    rounded = _size(instrument, entry.get("size"))
                    if rounded is None:
                        # Too small for the instrument's size precision. Not a removal:
                        # skip it (the level keeps its last size) and count it.
                        stats.size_underflow += 1
                        continue
                    action, qty = nt.BookAction.UPDATE, rounded
                batch.append((action, nt.BookOrder(side, price, qty, 0)))
            for i, (action, order) in enumerate(batch):
                flags = last if i == len(batch) - 1 else 0
                out.append(
                    nt.OrderBookDelta(instrument.id, action, order, flags, 0, ts_event, ts_init)
                )
            stats.changes += len(batch)
        elif kind == "tick_size_change":
            if str(msg.get("asset_id")) != token:
                continue
            stats.tick_size_changes += 1
            _check_tick(nt, instrument, msg.get("new_tick_size"))
            awaiting = "tick"
    return out


def _changes_for(msg: Mapping[str, Any], token: str) -> List[Mapping[str, Any]]:
    """This token's entries in a ``price_change`` frame.

    Current frames carry ``price_changes``, each entry with its own
    ``asset_id``. The older layout (a top-level ``asset_id`` with ``changes``)
    is accepted too.
    """
    entries = msg.get("price_changes")
    if isinstance(entries, list):
        return [e for e in entries if isinstance(e, Mapping) and str(e.get("asset_id")) == token]
    legacy = msg.get("changes")
    if isinstance(legacy, list) and str(msg.get("asset_id")) == token:
        return [e for e in legacy if isinstance(e, Mapping)]
    return []


def _check_tick(nt: SimpleNamespace, instrument: Any, raw: Any) -> None:
    try:
        tick = nt.Price.from_str(str(raw))
    except (TypeError, ValueError):
        raise ResponseShapeError("a tick_size_change frame carried an unreadable tick") from None
    if tick.precision > instrument.price_precision:
        raise ValueError(
            f"the market's tick size became finer ({tick.precision} decimals) than the "
            f"instrument's price precision ({instrument.price_precision}). Build the "
            "instrument with the finer price_increment and convert again."
        )


# --- trades ------------------------------------------------------------------------------


def trades_from_fills(
    rows: Iterable[Mapping[str, Any]],
    instrument: Any,
    *,
    token_id: Optional[str] = None,
    include_taker_fills: bool = False,
    stats: Optional[ConversionStats] = None,
) -> List[Any]:
    """``/v1/download/trades`` rows (on-chain fills) as Nautilus ``TradeTick`` objects.

    Each row is one ``OrderFilled`` event. Its ``side`` is the MAKER's side, so
    the aggressor is the other side (maker ``buy`` means a seller hit the bid).
    ``size`` is the fill's collateral value, so the tick's size is shares:
    ``size / price``, at the instrument's size precision. The taker order's own
    fill (the exchange contract as ``taker``) repeats volume already on the maker
    rows and is skipped unless ``include_taker_fills``; its ``side`` is then the
    taker's, so its aggressor is that side. ``ts_event`` = ``ts_init`` = block
    time. ``trade_id`` is a 32-hex digest of the row's id (Nautilus caps ids at
    36 characters; a transaction hash plus log index is longer).
    """
    nt = _nt()
    token = _check_token(token_id) if token_id is not None else token_id_of(instrument)
    stats = stats if stats is not None else ConversionStats()
    picked: List[Tuple[int, int, int, int, Any]] = []
    for index, row in enumerate(rows):
        stats.records += 1
        if str(row.get("market_id", row.get("token_id"))) != token:
            continue
        taker = str(row.get("taker") or "").lower()
        is_taker_fill = taker in EXCHANGE_ADDRESSES
        if is_taker_fill and not include_taker_fills:
            stats.taker_fills_skipped += 1
            continue
        side = str(row.get("side") or "").lower()
        if side not in ("buy", "sell"):
            raise ResponseShapeError("a trade row carried no buy/sell side")
        # A maker row's aggressor is the other side: the maker sold, so a buyer hit it.
        buyer = side == "buy" if is_taker_fill else side == "sell"
        price_raw = _decimal(row.get("price"), "price")
        size_raw = _decimal(row.get("size"), "size")
        if price_raw <= 0:
            raise ResponseShapeError("a trade row carried a non-positive price")
        shares = (size_raw / price_raw).quantize(
            Decimal(1).scaleb(-instrument.size_precision), rounding=ROUND_HALF_EVEN
        )
        if shares <= 0:
            stats.dust_skipped += 1
            continue
        price = _trade_price(instrument, float(price_raw), stats)
        ts = _to_ns(_row_time(row.get("timestamp")))
        raw_id = str(row.get("trade_id") or row.get("id") or "")
        if not raw_id:
            # Without a log index a transaction's fills are told apart by row position.
            tx, log = row.get("transaction_hash"), row.get("log_index")
            if tx is not None and log is not None:
                raw_id = f"{tx}-{log}"
            else:
                raw_id = f"{tx}-{ts}-row{index}"
        tick = nt.TradeTick(
            instrument.id,
            price,
            nt.Quantity(float(shares), instrument.size_precision),
            nt.AggressorSide.BUYER if buyer else nt.AggressorSide.SELLER,
            nt.TradeId(_digest(raw_id)),
            ts,
            ts,
        )
        block = row.get("block_number")
        log_index = row.get("log_index")
        picked.append(
            (
                ts,
                int(block) if isinstance(block, int) else 0,
                int(log_index) if isinstance(log_index, int) else 0,
                index,
                tick,
            )
        )
    picked.sort(key=lambda item: item[:4])
    stats.trades += len(picked)
    return [item[4] for item in picked]


def trades_from_tape(
    records: Iterable[Mapping[str, Any]],
    instrument: Any,
    *,
    token_id: Optional[str] = None,
    stats: Optional[ConversionStats] = None,
) -> List[Any]:
    """``polymarket_trades`` tape rows (``last_trade_price`` frames) as ``TradeTick`` objects.

    The venue's own trade prints: ``side`` is the aggressor's, ``size`` is
    shares. ``ts_event`` is the frame's timestamp and ``ts_init`` the receive
    time. ``trade_id`` is a digest of the print's fields; identical prints in
    the same millisecond get an occurrence suffix so ids stay unique.
    """
    nt = _nt()
    token = _check_token(token_id) if token_id is not None else token_id_of(instrument)
    stats = stats if stats is not None else ConversionStats()
    picked: List[Tuple[int, int, Dict[str, Any]]] = []
    for index, record in enumerate(records):
        stats.records += 1
        frame = record.get("frame")
        if isinstance(frame, str):
            if token not in frame or "last_trade_price" not in frame:
                continue
            msg = _load_frame(frame)
        elif isinstance(frame, Mapping):
            msg = dict(frame)
        else:
            raise ResponseShapeError("a tape row carried no frame")
        if msg.get("event_type") != "last_trade_price" or str(msg.get("asset_id")) != token:
            continue
        recv_ms = _recv_ms(record.get("recv_ts"))
        if recv_ms is None:
            stats.missing_recv_ts += 1
            continue
        picked.append((recv_ms, index, msg))
    picked.sort(key=lambda item: (item[0], item[1]))

    seen: Dict[str, int] = {}
    out: List[Any] = []
    for recv_ms, _, msg in picked:
        ts_init = recv_ms * _NS_PER_MS
        ts_event = _frame_ts(msg, ts_init)
        side = _order_side(nt, msg.get("side"))
        qty = _size(instrument, msg.get("size"))
        if qty is None:
            stats.dust_skipped += 1
            continue
        key = "|".join(str(msg.get(k)) for k in ("asset_id", "side", "price", "size", "timestamp"))
        count = seen.get(key, 0)
        seen[key] = count + 1
        out.append(
            nt.TradeTick(
                instrument.id,
                _trade_price(instrument, _float(msg.get("price"), "price"), stats),
                qty,
                nt.AggressorSide.BUYER if side == nt.OrderSide.BUY else nt.AggressorSide.SELLER,
                nt.TradeId(_digest(f"{key}|{count}")),
                ts_event,
                ts_init,
            )
        )
    stats.trades += len(out)
    return out


# --- reading files -----------------------------------------------------------------------


def read_tape(
    source: Union[str, os.PathLike[str], bytes],
    *,
    token_id: Optional[str] = None,
) -> Iterator[Dict[str, Any]]:
    """Rows of a ``/v1/download/raw`` file (``shape='raw'``), JSON or Parquet.

    ``source`` is a path or the downloaded bytes. Parquet is read in batches, so
    a day of tape never has to fit in memory as Python objects; with
    ``token_id``, rows whose frame does not mention the token (and are not a
    reconnect marker) are dropped while reading.
    """
    data: Optional[bytes] = source if isinstance(source, bytes) else None
    path = None if data is not None else Path(source)  # type: ignore[arg-type]
    head = data[:4] if data is not None else _head(path)
    if head == b"PAR1":
        pq = _require_pyarrow()
        import io

        import pyarrow.compute as pc

        handle = pq.ParquetFile(io.BytesIO(data) if data is not None else str(path))
        try:
            for batch in handle.iter_batches(columns=["recv_ts", "frame"]):
                if token_id is not None:
                    # Filter in Arrow, before any row becomes a Python object. A null
                    # frame is kept, so the converter reports it.
                    frames = batch.column("frame")
                    keep = pc.or_(
                        pc.match_substring(frames, token_id),
                        pc.match_substring(frames, "gap_marker"),
                    )
                    batch = batch.filter(pc.fill_null(keep, True))
                yield from batch.to_pylist()
        finally:
            handle.close()  # so a temporary download can be deleted on Windows
        return
    text = data if data is not None else path.read_bytes()  # type: ignore[union-attr]
    try:
        rows = json.loads(text)
    except ValueError:
        raise ResponseShapeError("the tape file is neither Parquet nor a JSON list") from None
    if not isinstance(rows, list):
        raise ResponseShapeError("the tape file is neither Parquet nor a JSON list")
    for row in rows:
        if not isinstance(row, dict):
            raise ResponseShapeError("a tape row was not a JSON object")
        if _keep_row(row, token_id):
            yield row


def _keep_row(row: Mapping[str, Any], token_id: Optional[str]) -> bool:
    """Whether a tape row can matter for ``token_id`` (its frame names it, or a reconnect)."""
    frame = row.get("frame")
    if token_id is None or not isinstance(frame, str):
        return True
    return token_id in frame or "gap_marker" in frame


def _head(path: Optional[Path]) -> bytes:
    if path is None:
        return b""
    with open(path, "rb") as handle:
        return handle.read(4)


def _read_rows(content: bytes) -> List[Dict[str, Any]]:
    """A downloaded Parquet or JSON file's rows as dicts."""
    if content[:4] == b"PAR1":
        pq = _require_pyarrow()
        import io

        rows: List[Dict[str, Any]] = pq.read_table(io.BytesIO(content)).to_pylist()
        return rows
    try:
        parsed = json.loads(content)
    except ValueError:
        raise ResponseShapeError("the download is neither Parquet nor a JSON list") from None
    if not isinstance(parsed, list):
        raise ResponseShapeError("the download is neither Parquet nor a JSON list")
    return parsed


# --- fetch + convert (metered) ----------------------------------------------------------------


def load_book_snapshots(
    client: SupaGamma,
    market_id: str,
    instrument: Any,
    start: Union[datetime, str],
    end: Union[datetime, str],
    *,
    token_id: Optional[str] = None,
    page_size: int = 2_500,
    stats: Optional[ConversionStats] = None,
) -> List[Any]:
    """Fetch one token's L2 snapshots for ``[start, end]`` and convert them. **Metered.**

    Pages through ``GET /v1/download/orderbook`` with ``client.replay``, the
    server filtering to the token, so only that outcome is served and counted.
    ``market_id`` is SupaGamma's ``markets.id``; the token defaults to the one
    in the instrument id. See :func:`deltas_from_snapshots` for the mapping.
    """
    _nt()  # fail before any request when Nautilus is missing
    token = _check_token(token_id) if token_id is not None else token_id_of(instrument)
    replay = client.replay(market_id, start, end, token_id=token, page_size=page_size)
    return deltas_from_snapshots(replay.snapshots(), instrument, token_id=token, stats=stats)


def load_book_deltas(
    client: SupaGamma,
    instrument: Any,
    start: Union[datetime, str],
    end: Union[datetime, str],
    *,
    token_id: Optional[str] = None,
    limit: int = MAX_TAPE_LIMIT,
    save_to: Optional[Union[str, os.PathLike[str]]] = None,
    stats: Optional[ConversionStats] = None,
    raise_on_truncation: bool = False,
) -> List[Any]:
    """Download the venue-wide delta tape for ``[start, end]`` and convert one token. **Metered.**

    One ``GET /v1/download/raw?data_type=polymarket_l2_deltas`` request in
    Parquet. The tape has no per-market filter, so this downloads every recorded
    token in the window (about 9-10 million rows and several GB a day) and keeps
    one. Use short windows, call ``client.download.raw_estimate`` first if the
    size matters, and reuse the file: pass ``save_to`` to keep it, then convert
    other tokens with :func:`read_tape` + :func:`deltas_from_tape` at no cost.

    A response of exactly ``limit`` rows is probably cut short (the server keeps
    the first ``limit`` rows) and raises :class:`TruncationWarning`: as a warning,
    or as an exception with ``raise_on_truncation=True``.
    """
    _nt()
    token = _check_token(token_id) if token_id is not None else token_id_of(instrument)
    start_dt, end_dt = _window(start, end)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_TAPE_LIMIT:
        raise ValueError(f"limit must be an integer between 1 and {MAX_TAPE_LIMIT:,}.")
    pq = _require_pyarrow()
    with _target_file(save_to) as target:
        try:
            saved = client.download.raw(
                "polymarket_l2_deltas",
                start_dt,
                end_dt,
                format="parquet",
                limit=limit,
                save_to=target,
            )
        except NoDataInRangeError:
            return []
        # `save_to` may be a directory: the file is wherever the download says.
        tape_path = Path(saved.path)
        handle = pq.ParquetFile(str(tape_path))
        try:
            rows = int(handle.metadata.num_rows)
        finally:
            handle.close()
        records = list(read_tape(tape_path, token_id=token))
        if rows >= limit:
            message = (
                f"the tape download returned {rows:,} rows, the limit: it is probably "
                "cut short, and events after the cut are missing. Split the window."
            )
            if raise_on_truncation:
                # A kept file would look complete: remove it.
                with contextlib.suppress(OSError):
                    tape_path.unlink()
                raise TruncationWarning(message)
            warnings.warn(message, TruncationWarning, stacklevel=2)
    local = stats if stats is not None else ConversionStats()
    deltas = deltas_from_tape(records, instrument, token_id=token, stats=local)
    local.records += rows - len(records)
    return deltas


def load_trades(
    client: SupaGamma,
    instrument: Any,
    start: Optional[Union[datetime, str]] = None,
    end: Optional[Union[datetime, str]] = None,
    *,
    token_id: Optional[str] = None,
    limit: int = 100_000,
    include_taker_fills: bool = False,
    stats: Optional[ConversionStats] = None,
    raise_on_truncation: bool = False,
) -> List[Any]:
    """Fetch one token's on-chain fills and convert them to ``TradeTick``. **Metered.**

    ``GET /v1/download/trades`` with the token id as ``market_id``, which the
    route narrows to that outcome. Returns ``[]`` when the window holds no fill.
    ``limit`` caps the rows (the server allows up to 1,000,000); the SDK's usual
    :class:`~supagamma.resources.download.CostWarning` fires when the cap's metered size is large.
    A response of ``limit`` rows raises :class:`TruncationWarning` (an exception
    with ``raise_on_truncation=True``).
    See :func:`trades_from_fills` for the mapping.
    """
    _nt()
    _require_pyarrow()
    token = _check_token(token_id) if token_id is not None else token_id_of(instrument)
    start_dt = _parse_time(start, "start") if start is not None else None
    end_dt = _parse_time(end, "end") if end is not None else None
    if start_dt is not None and end_dt is not None and start_dt >= end_dt:
        raise ValueError("start must be before end.")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1_000_000:
        raise ValueError("limit must be an integer between 1 and 1,000,000.")
    try:
        result = client.download.trades(
            market_id=token, start=start_dt, end=end_dt, format="parquet", limit=limit
        )
    except NoDataInRangeError:
        return []
    rows = _read_rows(result.content)
    if len(rows) >= limit:
        message = (
            f"the trades download returned {len(rows):,} rows, the limit: it is "
            "probably cut short. Narrow the window or raise limit."
        )
        if raise_on_truncation:
            raise TruncationWarning(message)
        warnings.warn(message, TruncationWarning, stacklevel=2)
    return trades_from_fills(
        rows, instrument, token_id=token, include_taker_fills=include_taker_fills, stats=stats
    )


# --- catalog ----------------------------------------------------------------------------------


def write_catalog(
    catalog: Any,
    instrument: Any,
    *data: Sequence[Any],
) -> Any:
    """Write the instrument and data lists into a Nautilus ``ParquetDataCatalog``.

    ``catalog`` is a ``ParquetDataCatalog`` or a directory path (created if
    needed). Each list (deltas, trades, ...) is sorted by ``ts_init`` (stable,
    so a batch keeps its order) and written in one call; empty lists are
    skipped. Returns the catalog, ready for ``BacktestNode`` / ``catalog.query``.

    Nothing is overwritten. In NautilusTrader 1.231 a list whose first-to-last
    ``ts_init`` matches a file already in the catalog is skipped (the old file
    stays; Nautilus prints a line), and one overlapping an existing file's
    interval raises ``ValueError``. To rewrite a window, delete that
    instrument's data directory under the catalog first.
    """
    _nt()
    try:
        from nautilus_trader.persistence.catalog import ParquetDataCatalog
    except ImportError:
        raise MissingDependencyError(_INSTALL_HINT) from None
    if isinstance(catalog, (str, os.PathLike)):
        Path(catalog).mkdir(parents=True, exist_ok=True)
        catalog = ParquetDataCatalog(str(catalog))
    catalog.write_data([instrument])
    for items in data:
        if not items:
            continue
        ordered = sorted(items, key=lambda item: item.ts_init)
        catalog.write_data(ordered)
    return catalog


# --- helpers ------------------------------------------------------------------------------------


class _target_file:
    """``save_to`` if given, else a temporary file removed afterwards."""

    def __init__(self, save_to: Optional[Union[str, os.PathLike[str]]]) -> None:
        self._keep = save_to is not None
        if save_to is not None:
            self.path = Path(save_to)
        else:
            handle, name = tempfile.mkstemp(prefix="supagamma-tape-", suffix=".parquet")
            os.close(handle)
            self.path = Path(name)

    def __enter__(self) -> Path:
        return self.path

    def __exit__(self, *exc: Any) -> None:
        if not self._keep:
            with contextlib.suppress(OSError):
                self.path.unlink()


def _window(start: Any, end: Any) -> Tuple[datetime, datetime]:
    start_dt, end_dt = _parse_time(start, "start"), _parse_time(end, "end")
    if start_dt >= end_dt:
        raise ValueError("start must be before end.")
    return start_dt, end_dt


def _to_ns(moment: datetime) -> int:
    """Exact nanoseconds since the epoch (no float rounding)."""
    return ((moment - _EPOCH) // timedelta(microseconds=1)) * 1_000


def _row_time(value: Any) -> datetime:
    if isinstance(value, datetime):
        parsed: Optional[datetime] = value
    elif isinstance(value, str):
        parsed = _parse_iso(value)
    else:
        parsed = None
    if parsed is None:
        raise ResponseShapeError("a trade row carried an unreadable timestamp")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)  # the archive writes UTC
    return parsed.astimezone(timezone.utc)


def _recv_ms(value: Any) -> Optional[int]:
    """A row's receive time in epoch ms; None when the row has none."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ResponseShapeError("a tape row carried an unreadable recv_ts")
    try:
        ms = int(value)
    except ValueError:
        raise ResponseShapeError("a tape row carried an unreadable recv_ts") from None
    if ms <= 0:
        raise ResponseShapeError("a tape row carried an unreadable recv_ts")
    return ms


def _frame_ts(msg: Mapping[str, Any], fallback_ns: int) -> int:
    """The venue's own event time (``timestamp``, epoch ms as text), else the receive time."""
    raw = msg.get("timestamp")
    if raw is None:
        return fallback_ns
    try:
        ms = int(str(raw))
    except ValueError:
        return fallback_ns
    return ms * _NS_PER_MS if ms > 0 else fallback_ns


def _load_frame(frame: str) -> Dict[str, Any]:
    try:
        msg = json.loads(frame)
    except ValueError:
        raise ResponseShapeError("a tape frame was not valid JSON") from None
    if not isinstance(msg, dict):
        raise ResponseShapeError("a tape frame was not a JSON object")
    return msg


def _frame_levels(raw: Any, side: str) -> List[Tuple[Any, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ResponseShapeError(f"a book frame's {side} were not a list")
    out: List[Tuple[Any, Any]] = []
    for level in raw:
        if isinstance(level, Mapping):
            out.append((level.get("price"), level.get("size")))
        elif isinstance(level, (list, tuple)) and len(level) >= 2:
            out.append((level[0], level[1]))
        else:
            raise ResponseShapeError(f"a book frame held an unreadable {side} level")
    return out


def _float(raw: Any, what: str) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ResponseShapeError(f"a row carried a non-numeric {what}") from None
    if not math.isfinite(value):
        raise ResponseShapeError(f"a row carried a non-finite {what}")
    return value


def _decimal(raw: Any, what: str) -> Decimal:
    if isinstance(raw, bool) or raw is None:
        raise ResponseShapeError(f"a row carried no {what}")
    try:
        value = Decimal(str(raw))
    except InvalidOperation:
        raise ResponseShapeError(f"a row carried a non-numeric {what}") from None
    if not value.is_finite():
        raise ResponseShapeError(f"a row carried a non-finite {what}")
    return value


def _book_price(instrument: Any, raw: Any) -> Any:
    value = _float(raw, "price")
    price = instrument.make_price(value)
    if abs(price.as_double() - value) > _BOOK_PRICE_TOLERANCE:
        raise ValueError(
            f"a book price does not fit the instrument's price precision "
            f"({instrument.price_precision} decimals). Build the instrument with the "
            "market's finer tick (price_increment) and convert again."
        )
    return price


def _trade_price(instrument: Any, value: float, stats: ConversionStats) -> Any:
    price = instrument.make_price(value)
    if abs(price.as_double() - value) > _BOOK_PRICE_TOLERANCE:
        stats.prices_rounded += 1
    return price


def _size(instrument: Any, raw: Any) -> Optional[Any]:
    """The level's size as a Quantity, or None when it is zero at this precision."""
    value = _float(raw, "size")
    if value < 0:
        raise ResponseShapeError("a row carried a negative size")
    # Checked first: Nautilus refuses to build a quantity that rounds to zero.
    if round(value, instrument.size_precision) <= 0:
        return None
    return instrument.make_qty(value)


def _order_side(nt: SimpleNamespace, raw: Any) -> Any:
    side = str(raw or "").upper()
    if side in ("BUY", "BID"):
        return nt.OrderSide.BUY
    if side in ("SELL", "ASK"):
        return nt.OrderSide.SELL
    raise ResponseShapeError("a frame carried no BUY/SELL side")


def _digest(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def _check_token(value: Any) -> str:
    # The same rule the orderbook route enforces: 1-80 ASCII digits.
    if not isinstance(value, str) or not _is_token_id(value.strip()):
        raise ValueError("token_id must be an outcome token id (decimal digits).")
    return value.strip()


_CONDITION_HINT = "condition_id must be the market's 0x-prefixed 32-byte condition id."


def _check_condition(value: Any) -> str:
    text = value.strip() if isinstance(value, str) else ""
    if not (text.startswith("0x") and len(text) == 66):
        raise ValueError(_CONDITION_HINT)
    try:
        int(text[2:], 16)
    except ValueError:
        raise ValueError(_CONDITION_HINT) from None
    return text


def _check_increment(value: Any, name: str) -> str:
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        raise ValueError(f"{name} must be a positive decimal string, e.g. '0.01'.") from None
    if not number.is_finite() or number <= 0:
        raise ValueError(f"{name} must be a positive decimal string, e.g. '0.01'.")
    # Plain notation, so '1E-3' reaches Price/Quantity.from_str as '0.001'.
    return format(number, "f")


def _check_fee(value: Any, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, str, int, float)):
        raise ValueError(f"{name} must be a decimal fee rate, e.g. '0.02'.")
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        raise ValueError(f"{name} must be a decimal fee rate, e.g. '0.02'.") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be a decimal fee rate, e.g. '0.02'.")
    return number
