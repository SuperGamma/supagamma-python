"""``supagamma.integrations.nautilus``: SupaGamma rows -> NautilusTrader objects.

Runs only where nautilus_trader is installed (the ``nautilus`` extra, Python
3.12+); elsewhere the module is skipped. Fixtures are small hand-written rows in
the exact shapes the API documents: raw tape rows ``{recv_ts, frame}`` holding
Polymarket market-channel frames as the recorder stores them, ``/v1/download/
orderbook`` snapshot rows, and ``/v1/download/trades`` archive rows. No network.
"""

from __future__ import annotations

import importlib.util
import io
import json
import random
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
import respx

pytest.importorskip("nautilus_trader")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from nautilus_trader.model.book import OrderBook  # noqa: E402
from nautilus_trader.model.enums import (  # noqa: E402
    AggressorSide,
    BookAction,
    BookType,
    OrderSide,
    RecordFlag,
)
from nautilus_trader.persistence.catalog import ParquetDataCatalog  # noqa: E402

from supagamma import BookState, MissingDependencyError, SupaGamma  # noqa: E402
from supagamma.integrations import nautilus as sgn  # noqa: E402

KEY = "sg_" + "e" * 32
BASE = "https://api.test"
UTC = timezone.utc
COND = "0x" + "ab" * 32
TOKEN = "71321045679252212594626385532706912750332728571942532289631379312455583992563"
OTHER = "48331043336612883890938759509493159234755048973500640148014422747788308965732"
SNAP = int(RecordFlag.F_SNAPSHOT)
LAST = int(RecordFlag.F_LAST)
MS = 1_000_000


# --- fixtures -----------------------------------------------------------------------


@pytest.fixture
def instrument() -> Any:
    return sgn.binary_option(COND, TOKEN, outcome="Yes", price_increment="0.01")


def frame(obj: Dict[str, Any]) -> str:
    return json.dumps(obj, separators=(",", ":"))


def book(asset: str, ts_ms: int, bids: List[tuple], asks: List[tuple]) -> str:
    # The venue lists bids low -> high and asks high -> low (best last).
    return frame(
        {
            "event_type": "book",
            "market": COND,
            "asset_id": asset,
            "bids": [{"price": p, "size": s} for p, s in bids],
            "asks": [{"price": p, "size": s} for p, s in asks],
            "timestamp": str(ts_ms),
            "hash": "1a2b3c4d",
        }
    )


def change(ts_ms: int, *entries: tuple) -> str:
    return frame(
        {
            "event_type": "price_change",
            "market": COND,
            "price_changes": [
                {
                    "asset_id": asset,
                    "price": price,
                    "size": size,
                    "side": side,
                    "hash": "deadbeef",
                    "best_bid": "0.48",
                    "best_ask": "0.52",
                }
                for asset, price, size, side in entries
            ],
            "timestamp": str(ts_ms),
        }
    )


T0 = 1_793_000_000_000  # epoch ms


def tape() -> List[Dict[str, Any]]:
    """book (TOKEN) -> book (OTHER) -> price_change touching both -> a removal."""
    return [
        {
            "recv_ts": T0 + 5,
            "frame": book(
                TOKEN, T0, [("0.47", "100"), ("0.48", "50")], [("0.53", "80"), ("0.52", "40")]
            ),
        },
        {"recv_ts": T0 + 6, "frame": book(OTHER, T0, [("0.51", "10")], [("0.53", "10")])},
        {
            "recv_ts": T0 + 1_007,
            "frame": change(
                T0 + 1_000,
                (TOKEN, "0.49", "25", "BUY"),
                (OTHER, "0.50", "5", "SELL"),
                (TOKEN, "0.52", "60", "SELL"),
            ),
        },
        {"recv_ts": T0 + 2_009, "frame": change(T0 + 2_000, (TOKEN, "0.47", "0", "BUY"))},
    ]


# --- instruments ------------------------------------------------------------------------


def test_instrument_id_matches_the_polymarket_adapter(instrument: Any) -> None:
    # The adapter's get_polymarket_instrument_id builds exactly this string; importing it
    # needs the adapter's own extra (py_clob_client_v2), so the format is pinned here.
    assert str(instrument.id) == f"{COND}-{TOKEN}.POLYMARKET"
    assert sgn.token_id_of(instrument) == TOKEN
    assert instrument.price_precision == 2
    assert instrument.size_precision == 6
    assert str(instrument.quote_currency) == "pUSD"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"condition_id": "abc", "token_id": TOKEN},
        {"condition_id": COND, "token_id": "0xnotdigits"},
        {"condition_id": COND, "token_id": TOKEN, "price_increment": "-1"},
    ],
)
def test_binary_option_rejects_bad_ids(kwargs: Dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        sgn.binary_option(outcome="Yes", **kwargs)


# --- the delta tape ------------------------------------------------------------------------


def test_book_frame_is_a_flagged_snapshot(instrument: Any) -> None:
    deltas = sgn.deltas_from_tape(tape()[:1], instrument)
    assert [d.action for d in deltas] == [BookAction.CLEAR] + [BookAction.ADD] * 4
    assert all(d.flags & SNAP for d in deltas)
    assert [bool(d.flags & LAST) for d in deltas] == [False, False, False, False, True]
    assert all(d.sequence == 0 for d in deltas)
    assert all(d.ts_event == T0 * MS and d.ts_init == (T0 + 5) * MS for d in deltas)
    sides = [d.order.side for d in deltas[1:]]
    assert sides == [OrderSide.BUY, OrderSide.BUY, OrderSide.SELL, OrderSide.SELL]
    assert deltas[1].order.price.precision == 2


def test_price_change_batches_one_token_with_f_last_and_deletes(instrument: Any) -> None:
    stats = sgn.ConversionStats()
    deltas = sgn.deltas_from_tape(tape(), instrument, stats=stats)
    changes = [d for d in deltas if not d.flags & SNAP]
    # frame 3: two TOKEN entries (OTHER's is not ours) -> one batch, F_LAST on the 2nd
    first, second, removal = changes
    assert (first.action, str(first.order.price), first.flags) == (BookAction.UPDATE, "0.49", 0)
    assert (second.action, str(second.order.price), second.flags) == (
        BookAction.UPDATE,
        "0.52",
        LAST,
    )
    assert first.ts_event == (T0 + 1_000) * MS and first.ts_init == (T0 + 1_007) * MS
    # frame 4: size 0 is a DELETE, alone in its batch
    assert removal.action == BookAction.DELETE and removal.flags == LAST
    assert stats.snapshots == 1 and stats.changes == 3 and stats.records == 4


def test_deltas_rebuild_the_right_book(instrument: Any) -> None:
    book_ = OrderBook(instrument.id, BookType.L2_MBP)
    for delta in sgn.deltas_from_tape(tape(), instrument):
        book_.apply_delta(delta)
    assert [(str(p.price), p.size()) for p in book_.bids()] == [("0.49", 25.0), ("0.48", 50.0)]
    assert [(str(p.price), p.size()) for p in book_.asks()] == [("0.52", 60.0), ("0.53", 80.0)]


def test_order_follows_recv_ts_not_input_order(instrument: Any) -> None:
    rows = tape()
    shuffled = rows[:]
    random.Random(7).shuffle(shuffled)
    expected = sgn.deltas_from_tape(rows, instrument)
    assert sgn.deltas_from_tape(shuffled, instrument) == expected
    assert [d.ts_init for d in expected] == sorted(d.ts_init for d in expected)


def test_changes_before_the_first_snapshot_are_dropped(instrument: Any) -> None:
    stats = sgn.ConversionStats()
    rows = [
        {"recv_ts": T0, "frame": change(T0, (TOKEN, "0.40", "5", "BUY"))},
        *tape(),
    ]
    deltas = sgn.deltas_from_tape(rows, instrument, stats=stats)
    assert stats.changes_before_snapshot == 1
    assert deltas[0].action == BookAction.CLEAR


def test_legacy_price_change_layout_is_read(instrument: Any) -> None:
    legacy = frame(
        {
            "event_type": "price_change",
            "asset_id": TOKEN,
            "market": COND,
            "changes": [{"price": "0.46", "size": "7", "side": "BUY"}],
            "timestamp": str(T0 + 10),
        }
    )
    deltas = sgn.deltas_from_tape([*tape()[:1], {"recv_ts": T0 + 11, "frame": legacy}], instrument)
    assert deltas[-1].action == BookAction.UPDATE and str(deltas[-1].order.price) == "0.46"


def test_gap_markers_are_counted(instrument: Any) -> None:
    stats = sgn.ConversionStats()
    marker = {"event": "gap_marker", "shard": 3, "reason": "ws_reconnect", "recv_ts": T0 + 1}
    rows = [{"recv_ts": T0 + 1, "frame": frame(marker)}, *tape()]
    sgn.deltas_from_tape(rows, instrument, stats=stats)
    assert stats.gap_markers == 1


def test_gap_marker_holds_changes_until_the_next_book(instrument: Any) -> None:
    marker = frame({"event": "gap_marker", "shard": 3, "reason": "ws_reconnect"})
    rows = [
        tape()[0],
        {"recv_ts": T0 + 100, "frame": marker},
        tape()[2],  # two TOKEN changes during the hold
        {"recv_ts": T0 + 1_500, "frame": book(TOKEN, T0 + 1_499, [("0.45", "9")], [])},
        tape()[3],  # after the re-anchor: applied
    ]
    stats = sgn.ConversionStats()
    deltas = sgn.deltas_from_tape(rows, instrument, stats=stats)
    assert stats.gap_markers == 1 and stats.changes_after_gap == 2
    assert stats.snapshots == 2 and stats.changes == 1
    assert deltas[-1].action == BookAction.DELETE


def test_rows_without_recv_ts_are_skipped_and_counted(instrument: Any) -> None:
    stats = sgn.ConversionStats()
    rows = [
        *tape(),
        {"recv_ts": None, "frame": book(TOKEN, T0, [], [])},
        {"frame": book(TOKEN, T0, [], [])},
    ]
    deltas = sgn.deltas_from_tape(rows, instrument, stats=stats)
    assert stats.missing_recv_ts == 2
    assert deltas == sgn.deltas_from_tape(tape(), instrument)


def test_size_underflow_is_skipped_not_deleted() -> None:
    whole = sgn.binary_option(COND, TOKEN, outcome="Yes", size_increment="1")
    rows = [
        {"recv_ts": T0, "frame": book(TOKEN, T0, [("0.48", "50"), ("0.47", "0.2")], [])},
        {"recv_ts": T0 + 1, "frame": change(T0 + 1, (TOKEN, "0.48", "0.3", "BUY"))},
    ]
    stats = sgn.ConversionStats()
    deltas = sgn.deltas_from_tape(rows, whole, stats=stats)
    assert stats.size_underflow == 2  # the 0.2 level and the 0.3 update
    assert all(d.action != BookAction.DELETE for d in deltas)
    assert [d.action for d in deltas] == [BookAction.CLEAR, BookAction.ADD]


def test_token_ids_must_be_ascii_digits() -> None:
    arabic_indic = chr(0x661) + chr(0x662)  # str.isdigit() accepts these; the route does not
    with pytest.raises(ValueError, match="token_id"):
        sgn.binary_option(COND, arabic_indic, outcome="Yes")
    with pytest.raises(ValueError, match="token_id"):
        sgn.binary_option(COND, "1" * 81, outcome="Yes")


def test_binary_option_normalises_increments_and_checks_fees() -> None:
    inst = sgn.binary_option(COND, TOKEN, outcome="Yes", price_increment="1E-3", taker_fee="0.02")
    assert inst.price_precision == 3 and str(inst.price_increment) == "0.001"
    assert str(inst.taker_fee) == "0.02"
    for bad in ("abc", "NaN", True, None):
        with pytest.raises(ValueError, match="fee"):
            sgn.binary_option(COND, TOKEN, outcome="Yes", maker_fee=bad)


def test_empty_book_clears_with_f_last(instrument: Any) -> None:
    deltas = sgn.deltas_from_tape([{"recv_ts": T0, "frame": book(TOKEN, T0, [], [])}], instrument)
    assert len(deltas) == 1
    assert deltas[0].action == BookAction.CLEAR and deltas[0].flags == SNAP | LAST


def test_off_grid_book_price_raises_instead_of_rounding(instrument: Any) -> None:
    rows = [{"recv_ts": T0, "frame": book(TOKEN, T0, [("0.475", "1")], [])}]
    with pytest.raises(ValueError, match="price precision"):
        sgn.deltas_from_tape(rows, instrument)


def test_finer_tick_size_change_raises(instrument: Any) -> None:
    tick = frame(
        {
            "event_type": "tick_size_change",
            "market": COND,
            "asset_id": TOKEN,
            "old_tick_size": "0.01",
            "new_tick_size": "0.001",
            "timestamp": str(T0 + 3),
        }
    )
    with pytest.raises(ValueError, match="tick size became finer"):
        sgn.deltas_from_tape([*tape()[:1], {"recv_ts": T0 + 3, "frame": tick}], instrument)


def test_after_tick_change_changes_wait_for_the_next_book() -> None:
    fine = sgn.binary_option(COND, TOKEN, outcome="Yes", price_increment="0.001")
    tick = frame(
        {
            "event_type": "tick_size_change",
            "market": COND,
            "asset_id": TOKEN,
            "old_tick_size": "0.01",
            "new_tick_size": "0.001",
            "timestamp": str(T0 + 500),
        }
    )
    rows = [
        tape()[0],
        {"recv_ts": T0 + 501, "frame": tick},
        tape()[2],
        {"recv_ts": T0 + 3_000, "frame": book(TOKEN, T0 + 2_999, [("0.471", "3")], [])},
    ]
    stats = sgn.ConversionStats()
    deltas = sgn.deltas_from_tape(rows, fine, stats=stats)
    assert stats.changes_after_tick_change == 2 and stats.tick_size_changes == 1
    assert str(deltas[-1].order.price) == "0.471"


def test_bad_frames_raise_shape_errors(instrument: Any) -> None:
    from supagamma import ResponseShapeError

    with pytest.raises(ResponseShapeError):
        sgn.deltas_from_tape([{"recv_ts": T0, "frame": "{" + TOKEN}], instrument)


# --- snapshots --------------------------------------------------------------------------------


def test_snapshots_from_bookstates_and_rows(instrument: Any) -> None:
    when = datetime(2026, 11, 1, 12, 0, 5, 250000, tzinfo=UTC)
    state = BookState(
        timestamp=when,
        token_id=TOKEN,
        outcome="Yes",
        bids=((0.48, 50.0), (0.47, 100.0)),
        asks=((0.52, 40.0),),
        snapshot_time=when,
    )
    row = {
        "timestamp": "2026-11-01T12:00:10+00:00",
        "token_id": TOKEN,
        "outcome": "Yes",
        "bids": json.dumps([{"price": "0.49", "size": "3"}]),
        "asks": "[]",
    }
    other = dict(row, token_id=OTHER, outcome="No")
    stats = sgn.ConversionStats()
    deltas = sgn.deltas_from_snapshots([row, other, state], instrument, stats=stats)
    assert stats.snapshots == 2 and stats.records == 3
    first = deltas[:4]  # the BookState is older, so it comes first
    assert [d.action for d in first] == [BookAction.CLEAR] + [BookAction.ADD] * 3
    assert [d.flags for d in first] == [SNAP, SNAP, SNAP, SNAP | LAST]
    assert first[0].ts_event == first[0].ts_init == 1_793_534_405_250_000_000
    assert [str(d.order.price) for d in deltas[5:]] == ["0.49"]
    assert deltas[-1].flags == SNAP | LAST


# --- trades -----------------------------------------------------------------------------------


def fill(**overrides: Any) -> Dict[str, Any]:
    row = {
        "trade_id": "0x" + "1f" * 32 + "-17",
        "market_id": TOKEN,
        "timestamp": "2026-11-01T12:00:03+00:00",
        "block_number": 70_000_000,
        "transaction_hash": "0x" + "1f" * 32,
        "log_index": 17,
        "order_hash": "0x" + "aa" * 32,
        "side": "buy",
        "price": 0.52,
        "size": 5.2,
        "maker": "0x" + "11" * 20,
        "taker": "0x" + "22" * 20,
        "fee": 0.0,
        "collateral": "pUSD",
    }
    row.update(overrides)
    return row


def test_fill_aggressor_is_the_makers_opposite(instrument: Any) -> None:
    rows = [
        fill(),
        fill(trade_id="b-1", side="sell", log_index=18, price=0.53, size=2.65),
        fill(trade_id="c-1", market_id=OTHER),
    ]
    stats = sgn.ConversionStats()
    ticks = sgn.trades_from_fills(rows, instrument, stats=stats)
    assert [t.aggressor_side for t in ticks] == [AggressorSide.SELLER, AggressorSide.BUYER]
    assert [str(t.size) for t in ticks] == ["10.000000", "5.000000"]  # shares = size / price
    assert [str(t.price) for t in ticks] == ["0.52", "0.53"]
    assert ticks[0].ts_event == ticks[0].ts_init == 1_793_534_403_000_000_000
    ids = {t.trade_id.value for t in ticks}
    assert len(ids) == 2 and all(len(i) == 32 for i in ids)
    assert stats.trades == 2 and stats.records == 3


def test_taker_order_fills_are_skipped_by_default(instrument: Any) -> None:
    exchange = "0xE111180000d2663C0091e4f400237545B87B996B"
    rows = [fill(), fill(trade_id="t-1", taker=exchange, side="sell", log_index=19)]
    stats = sgn.ConversionStats()
    assert len(sgn.trades_from_fills(rows, instrument, stats=stats)) == 1
    assert stats.taker_fills_skipped == 1
    both = sgn.trades_from_fills(rows, instrument, include_taker_fills=True)
    # the taker order's own row: its side IS the aggressor's
    assert both[-1].aggressor_side == AggressorSide.SELLER


def test_fills_are_sorted_and_dust_and_off_grid_handled(instrument: Any) -> None:
    rows = [
        fill(trade_id="late", timestamp="2026-11-01T12:00:09Z"),
        fill(trade_id="dust", size=0.0000001),
        fill(trade_id="odd", price=0.5299997, size=5.299997),
    ]
    stats = sgn.ConversionStats()
    ticks = sgn.trades_from_fills(rows, instrument, stats=stats)
    assert [t.ts_event for t in ticks] == sorted(t.ts_event for t in ticks)
    assert stats.dust_skipped == 1 and stats.prices_rounded == 1
    assert str(ticks[0].price) == "0.53"


def test_fills_without_ids_or_log_index_get_distinct_trade_ids(instrument: Any) -> None:
    tx = "0x" + "3c" * 32
    rows = [
        fill(trade_id=None, transaction_hash=tx, log_index=None),
        fill(trade_id=None, transaction_hash=tx, log_index=None, side="sell"),
        fill(trade_id=None, transaction_hash=None, log_index=None),
    ]
    ticks = sgn.trades_from_fills(rows, instrument)
    assert len({t.trade_id.value for t in ticks}) == 3


def test_tape_trades_use_the_venue_aggressor(instrument: Any) -> None:
    def ltp(side: str, ts: int) -> str:
        return frame(
            {
                "event_type": "last_trade_price",
                "market": COND,
                "asset_id": TOKEN,
                "fee_rate_bps": "0",
                "price": "0.51",
                "side": side,
                "size": "12.5",
                "timestamp": str(ts),
            }
        )

    rows = [
        {"recv_ts": T0 + 9, "frame": ltp("BUY", T0)},
        {"recv_ts": T0 + 9, "frame": ltp("BUY", T0)},  # an identical print
        {"recv_ts": T0 + 20, "frame": ltp("SELL", T0 + 15)},
    ]
    ticks = sgn.trades_from_tape(rows, instrument)
    assert [t.aggressor_side for t in ticks] == [
        AggressorSide.BUYER,
        AggressorSide.BUYER,
        AggressorSide.SELLER,
    ]
    assert ticks[0].ts_event == T0 * MS and ticks[0].ts_init == (T0 + 9) * MS
    assert len({t.trade_id for t in ticks}) == 3
    assert str(ticks[0].size) == "12.500000"


# --- files and the catalog ----------------------------------------------------------------------


def parquet_bytes(rows: List[Dict[str, Any]]) -> bytes:
    sink = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), sink)
    return sink.getvalue()


def test_read_tape_json_and_parquet(tmp_path: Path) -> None:
    rows = tape()
    as_json = json.dumps(rows).encode()
    assert list(sgn.read_tape(as_json)) == rows
    path = tmp_path / "tape.parquet"
    path.write_bytes(parquet_bytes(rows))
    assert list(sgn.read_tape(path)) == rows
    # OTHER-only frames are dropped while reading
    assert len(list(sgn.read_tape(path, token_id=TOKEN))) == 3


def test_write_catalog_round_trip(tmp_path: Path, instrument: Any) -> None:
    deltas = sgn.deltas_from_tape(tape(), instrument)
    ticks = sgn.trades_from_fills([fill()], instrument)
    catalog = sgn.write_catalog(tmp_path / "catalog", instrument, deltas, ticks, [])
    assert isinstance(catalog, ParquetDataCatalog)
    assert [i.id for i in catalog.instruments()] == [instrument.id]
    back = catalog.order_book_deltas(instrument_ids=[str(instrument.id)])
    assert len(back) == len(deltas)
    assert [d.flags for d in back] == [d.flags for d in deltas]
    assert len(catalog.trade_ticks(instrument_ids=[str(instrument.id)])) == 1


def test_write_catalog_never_overwrites(tmp_path: Path, instrument: Any) -> None:
    deltas = sgn.deltas_from_tape(tape(), instrument)
    catalog = sgn.write_catalog(tmp_path / "c", instrument, deltas)
    # the same window again: skipped, the existing file stays
    sgn.write_catalog(catalog, instrument, deltas)
    assert len(catalog.order_book_deltas(instrument_ids=[str(instrument.id)])) == len(deltas)
    # an overlapping window: refused
    with pytest.raises(ValueError, match="disjoint"):
        sgn.write_catalog(catalog, instrument, deltas[:-2])  # same start, earlier end


# NautilusTrader's engine calls deprecated pandas APIs (Timestamp.utcnow, the 'd' unit);
# those warnings come from the engine, not from this SDK.
@pytest.mark.filterwarnings("ignore::DeprecationWarning:pandas")
@pytest.mark.filterwarnings("ignore::DeprecationWarning:nautilus_trader")
@pytest.mark.filterwarnings("ignore:.*is deprecated and will be removed:DeprecationWarning")
def test_example_backtest_runs(instrument: Any) -> None:
    path = Path(__file__).resolve().parent.parent / "examples" / "nautilus_backtest.py"
    spec = importlib.util.spec_from_file_location("nautilus_backtest_example", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        deltas = sgn.deltas_from_tape(tape(), instrument)
        ticks = sgn.trades_from_fills([fill(timestamp="2026-11-01T12:00:04Z")], instrument)
        strategy = module.run_backtest(instrument, deltas, ticks, threshold="0.60")
    finally:
        sys.modules.pop(spec.name, None)
    assert strategy.books_seen >= 3
    assert strategy.trades_seen == 1
    assert strategy.bought


# --- fetch helpers (mocked HTTP) ---------------------------------------------------


@pytest.fixture
def client() -> Iterator[Any]:
    c = SupaGamma(api_key=KEY, base_url=BASE, max_retries=0)
    yield c
    c.close()


START = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
END = datetime(2026, 11, 1, 13, 0, tzinfo=UTC)


def test_load_book_deltas_downloads_parquet_tape(client: Any, instrument: Any) -> None:
    with respx.mock(base_url=BASE) as router:
        route = router.get("/v1/download/raw").mock(
            return_value=httpx.Response(200, content=parquet_bytes(tape()))
        )
        stats = sgn.ConversionStats()
        deltas = sgn.load_book_deltas(client, instrument, START, END, stats=stats)
    query = parse_qs(urlparse(str(route.calls[0].request.url)).query)
    assert query["data_type"] == ["polymarket_l2_deltas"]
    assert query["format"] == ["parquet"] and query["shape"] == ["raw"]
    assert query["start"] == ["2026-11-01T12:00:00+00:00"]
    assert len(deltas) == 8 and stats.records == 4


def test_load_book_deltas_warns_on_a_full_page(client: Any, instrument: Any) -> None:
    with respx.mock(base_url=BASE) as router:
        router.get("/v1/download/raw").mock(
            return_value=httpx.Response(200, content=parquet_bytes(tape()))
        )
        with pytest.warns(sgn.TruncationWarning):
            sgn.load_book_deltas(client, instrument, START, END, limit=4)


def test_truncation_can_raise_instead(client: Any, instrument: Any, tmp_path: Path) -> None:
    with respx.mock(base_url=BASE) as router:
        router.get("/v1/download/raw").mock(
            return_value=httpx.Response(200, content=parquet_bytes(tape()))
        )
        router.get("/v1/download/trades").mock(
            return_value=httpx.Response(200, content=parquet_bytes([fill()]))
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", sgn.TruncationWarning)  # must raise, not warn
            with pytest.raises(sgn.TruncationWarning, match="cut short"):
                sgn.load_book_deltas(
                    client,
                    instrument,
                    START,
                    END,
                    limit=4,
                    save_to=tmp_path / "tape.parquet",
                    raise_on_truncation=True,
                )
            assert not (tmp_path / "tape.parquet").exists()  # a cut file is not kept
            with pytest.raises(sgn.TruncationWarning, match="cut short"):
                sgn.load_trades(client, instrument, START, END, limit=1, raise_on_truncation=True)


def test_load_book_deltas_keeps_the_file_when_asked(
    client: Any, instrument: Any, tmp_path: Path
) -> None:
    target = tmp_path / "tape.parquet"
    with respx.mock(base_url=BASE) as router:
        router.get("/v1/download/raw").mock(
            return_value=httpx.Response(200, content=parquet_bytes(tape()))
        )
        sgn.load_book_deltas(client, instrument, START, END, save_to=target)
    assert target.exists()
    assert len(sgn.deltas_from_tape(sgn.read_tape(target), instrument)) == 8


def test_load_book_deltas_save_to_a_directory(client: Any, instrument: Any, tmp_path: Path) -> None:
    headers = {"content-disposition": 'attachment; filename="polymarket_l2_deltas.parquet"'}
    with respx.mock(base_url=BASE) as router:
        router.get("/v1/download/raw").mock(
            return_value=httpx.Response(200, content=parquet_bytes(tape()), headers=headers)
        )
        deltas = sgn.load_book_deltas(client, instrument, START, END, save_to=tmp_path)
    assert len(deltas) == 8
    assert [f.name for f in tmp_path.iterdir()] == ["polymarket_l2_deltas.parquet"]


def test_load_trades_validates_before_any_request(client: Any, instrument: Any) -> None:
    with respx.mock(base_url=BASE) as router:
        for kwargs in ({"limit": 0}, {"limit": 1_000_001}, {"limit": True}):
            with pytest.raises(ValueError, match="limit"):
                sgn.load_trades(client, instrument, START, END, **kwargs)
        with pytest.raises(ValueError, match="start must be before end"):
            sgn.load_trades(client, instrument, END, START, limit=10)
        with pytest.raises(ValueError, match="timezone-aware"):
            sgn.load_trades(client, instrument, datetime(2026, 11, 1), limit=10)
        assert not router.calls


def test_load_trades_accepts_strings_and_one_sided_windows(client: Any, instrument: Any) -> None:
    with respx.mock(base_url=BASE) as router:
        route = router.get("/v1/download/trades").mock(
            return_value=httpx.Response(200, content=parquet_bytes([fill()]))
        )
        sgn.load_trades(client, instrument, "2026-11-01T12:00:00Z", limit=10)
    query = parse_qs(urlparse(str(route.calls[0].request.url)).query)
    assert query["start"] == ["2026-11-01T12:00:00+00:00"] and "end" not in query


def test_load_trades_narrows_to_the_token(client: Any, instrument: Any) -> None:
    with respx.mock(base_url=BASE) as router:
        route = router.get("/v1/download/trades").mock(
            return_value=httpx.Response(200, content=parquet_bytes([fill()]))
        )
        ticks = sgn.load_trades(client, instrument, START, END, limit=1_000)
    query = parse_qs(urlparse(str(route.calls[0].request.url)).query)
    assert query["market_id"] == [TOKEN] and query["format"] == ["parquet"]
    assert len(ticks) == 1


def test_load_trades_empty_window(client: Any, instrument: Any) -> None:
    with respx.mock(base_url=BASE) as router:
        router.get("/v1/download/trades").mock(
            return_value=httpx.Response(404, json={"detail": "No trades data in this range"})
        )
        assert sgn.load_trades(client, instrument, START, END, limit=1_000) == []


def test_load_book_snapshots_pages_one_token(client: Any, instrument: Any) -> None:
    rows = [
        {
            "timestamp": "2026-11-01T12:00:05+00:00",
            "token_id": TOKEN,
            "outcome": "Yes",
            "bids": json.dumps([{"price": "0.48", "size": "10"}]),
            "asks": json.dumps([{"price": "0.52", "size": "11"}]),
        }
    ]
    page = {"data": rows, "meta": {"next_cursor": None, "has_more": False, "count": 1}}
    with respx.mock(base_url=BASE) as router:
        route = router.get("/v1/download/orderbook").mock(
            return_value=httpx.Response(200, json=page)
        )
        deltas = sgn.load_book_snapshots(client, "1254468", instrument, START, END)
    query = parse_qs(urlparse(str(route.calls[0].request.url)).query)
    assert query["token_id"] == [TOKEN] and query["paginate"] == ["true"]
    assert [d.flags for d in deltas] == [SNAP, SNAP, SNAP | LAST]


def test_missing_nautilus_fails_before_any_request(
    client: Any, instrument: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sgn, "_NT", None)
    monkeypatch.setitem(sys.modules, "nautilus_trader.model.data", None)
    with respx.mock(base_url=BASE) as router, warnings.catch_warnings():
        with pytest.raises(MissingDependencyError, match="supagamma\\[nautilus\\]"):
            sgn.load_trades(client, instrument, START, END)
        assert not router.calls
