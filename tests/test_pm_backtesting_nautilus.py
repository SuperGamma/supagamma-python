"""The prediction-market-backtesting adapter with real NautilusTrader objects.

Runs only where nautilus_trader is installed (CI's ``nautilus`` job). The
backtester itself is still the stand-in from ``pm_backtester_fakes.py``; what is
real here is everything the backtester's engine would receive: the instrument,
``OrderBookDeltas`` batches, ``TradeTick``\\ s and the book they rebuild. No network.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import pytest

import pm_backtester_fakes as fakes
from pm_backtester_fakes import COND, TOKEN, BookReplay, ReplayLoadRequest

pytest.importorskip("nautilus_trader")

from nautilus_trader.model.book import OrderBook  # noqa: E402
from nautilus_trader.model.data import OrderBookDeltas, TradeTick  # noqa: E402
from nautilus_trader.model.enums import BookType, RecordFlag  # noqa: E402

from supagamma import BookState  # noqa: E402
from supagamma.integrations import nautilus as sgn  # noqa: E402
from supagamma.integrations import pm_backtesting as pmb  # noqa: E402

UTC = timezone.utc
T0 = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)


@pytest.fixture
def backtester(monkeypatch: pytest.MonkeyPatch) -> Dict[tuple, Any]:
    return fakes.install(monkeypatch)


@pytest.fixture
def instrument() -> Any:
    return sgn.binary_option(COND, TOKEN, outcome="Yes", price_increment="0.01")


def state(seconds: int, bid: float, ask: float) -> BookState:
    when = T0 + timedelta(seconds=seconds)
    return BookState(
        timestamp=when,
        token_id=TOKEN,
        outcome="Yes",
        bids=((bid, 10.0), (bid - 0.01, 20.0)),
        asks=((ask, 15.0),),
        snapshot_time=when,
    )


def fill(seconds: int, price: float) -> Dict[str, Any]:
    stamp = (T0 + timedelta(seconds=seconds)).isoformat()
    return {
        "trade_id": f"0x{'1f' * 32}-{seconds}",
        "market_id": TOKEN,
        "timestamp": stamp,
        "transaction_hash": "0x" + "1f" * 32,
        "log_index": seconds,
        "side": "buy",
        "price": price,
        "size": 5.0,
        "maker": "0x" + "11" * 20,
        "taker": "0x" + "22" * 20,
    }


def test_batches_are_order_book_deltas_closed_by_f_last(instrument: Any) -> None:
    deltas = sgn.deltas_from_snapshots([state(0, 0.48, 0.52), state(5, 0.50, 0.53)], instrument)
    batches = pmb._batch(deltas)
    assert [type(b) for b in batches] == [OrderBookDeltas, OrderBookDeltas]
    assert [len(b.deltas) for b in batches] == [4, 4]
    assert all(b.deltas[-1].flags & int(RecordFlag.F_LAST) for b in batches)
    book = OrderBook(instrument.id, book_type=BookType.L2_MBP)
    for b in batches:
        book.apply_deltas(b)
    assert float(book.best_bid_price()) == 0.50 and float(book.best_ask_price()) == 0.53
    assert pmb._midpoints(instrument, batches) == pytest.approx((0.50, 0.515))


async def test_load_replay_hands_the_engine_real_objects(
    backtester: Any, instrument: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    deltas = sgn.deltas_from_snapshots(
        [state(0, 0.48, 0.52), state(10, 0.50, 0.53), state(20, 0.55, 0.57)], instrument
    )
    trades: List[Any] = sgn.trades_from_fills([fill(5, 0.52), fill(10, 0.53)], instrument)
    monkeypatch.setattr(sgn, "load_book_snapshots", lambda *a, **k: list(deltas))
    monkeypatch.setattr(sgn, "load_trades", lambda *a, **k: list(trades))
    replay = BookReplay(
        market_slug="label",
        start_time="2026-11-01T12:00:00Z",
        end_time="2026-11-01T12:01:00Z",
        metadata={"condition_id": COND, "token_id": TOKEN, "outcome": "Yes"},
    )
    adapter = pmb.create_adapter(object())  # type: ignore[arg-type]
    request = ReplayLoadRequest(min_record_count=3, min_price_range=0.05)
    loaded = await adapter.load_replay(replay, request=request)

    assert loaded is not None
    assert loaded.instrument.id == instrument.id
    assert [type(r).__name__ for r in loaded.records] == [
        "OrderBookDeltas",
        "TradeTick",
        "OrderBookDeltas",  # the book at t=10 comes before the trade at t=10
        "TradeTick",
        "OrderBookDeltas",
    ]
    assert isinstance(loaded.records[1], TradeTick)
    stamps = [int(r.ts_init) for r in loaded.records]
    assert stamps == sorted(stamps)
    assert loaded.coverage_stats.count == 3
    assert loaded.coverage_stats.prices == pytest.approx((0.50, 0.515, 0.56))
    assert loaded.instrument_ids == (instrument.id,)
