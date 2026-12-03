"""``supagamma.integrations.pm_backtesting``: the prediction-market-backtesting adapter.

The backtester is not on PyPI, so these tests install the stand-ins in
``pm_backtester_fakes.py`` for the parts of its API the adapter touches.
NautilusTrader is faked too (record objects only carry ``ts_init`` / ``flags``);
tests/test_pm_backtesting_nautilus.py repeats the conversion with real Nautilus
objects. No network.
"""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pytest

import pm_backtester_fakes as fakes
from pm_backtester_fakes import (
    COND,
    ENGINE_PROFILE,
    TOKEN,
    BookReplay,
    FakeInstrument,
    FakeLoader,
    HistoricalReplayAdapter,
    ReplayAdapterKey,
    ReplayLoadRequest,
    ReplayWindow,
)
from supagamma import MissingDependencyError
from supagamma.integrations import pm_backtesting as pmb

F_LAST = 2


@pytest.fixture
def backtester(monkeypatch: pytest.MonkeyPatch) -> Dict[tuple, Any]:
    return fakes.install(monkeypatch)


@pytest.fixture
def fake_nautilus(monkeypatch: pytest.MonkeyPatch) -> None:
    """Record objects with ts_init / flags; a batch is a list carrying the last ts_init."""

    class Deltas(list):  # type: ignore[type-arg]
        def __init__(self, instrument_id: Any, deltas: List[Any]) -> None:
            super().__init__(deltas)
            self.instrument_id = instrument_id
            self.ts_init = deltas[-1].ts_init

    monkeypatch.setattr(
        pmb,
        "_book_tools",
        lambda: SimpleNamespace(OrderBookDeltas=Deltas, RecordFlag=SimpleNamespace(F_LAST=F_LAST)),
    )


def delta(ts: int, last: bool = False) -> Any:
    return SimpleNamespace(ts_init=ts, flags=F_LAST if last else 0, instrument_id="I")


def trade(ts: int) -> Any:
    return SimpleNamespace(ts_init=ts, kind="trade")


def stub_loaders(
    monkeypatch: pytest.MonkeyPatch, deltas: List[Any], trades: List[Any]
) -> List[Tuple[str, tuple, dict]]:
    calls: List[Tuple[str, tuple, dict]] = []

    def record(name: str, result: List[Any]) -> Any:
        def fn(*args: Any, **kwargs: Any) -> List[Any]:
            calls.append((name, args, kwargs))
            return list(result)

        return fn

    monkeypatch.setattr(pmb.sgn, "load_book_snapshots", record("snapshots", deltas))
    monkeypatch.setattr(pmb.sgn, "load_book_deltas", record("tape", deltas))
    monkeypatch.setattr(pmb.sgn, "load_trades", record("trades", trades))
    monkeypatch.setattr(pmb.sgn, "token_id_of", lambda instrument: TOKEN)
    return calls


REPLAY = BookReplay(
    market_slug="some-market",
    start_time="2026-11-01T12:00:00Z",
    end_time="2026-11-01T14:00:00Z",
)


# --- optional dependency ------------------------------------------------------------------


def test_importing_the_module_pulls_in_neither_framework() -> None:
    code = (
        "import sys, supagamma.integrations.pm_backtesting; "
        "print('prediction_market_extensions' in sys.modules, 'nautilus_trader' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "False False"


def test_register_outside_the_backtester_says_how_to_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pmb, "_ADAPTER_CLASS", None)
    monkeypatch.setitem(sys.modules, "prediction_market_extensions", None)
    with pytest.raises(MissingDependencyError, match="uv pip install supagamma") as info:
        pmb.register()
    assert isinstance(info.value, ImportError)


# --- registration ------------------------------------------------------------------------


def test_register_uses_the_registry_key_order(backtester: Dict[tuple, Any]) -> None:
    adapter = pmb.register(client=object())  # type: ignore[arg-type]
    # The registry keys supports by (platform, data_type, vendor) ...
    assert backtester[("polymarket", "book", "supagamma")].adapter is adapter
    # ... while the adapter's own key is (platform, vendor, data_type).
    assert adapter.key == ReplayAdapterKey("polymarket", "supagamma", "book")
    assert isinstance(adapter, HistoricalReplayAdapter)
    assert adapter.replay_spec_type is BookReplay
    assert adapter.engine_profile is ENGINE_PROFILE
    pmb.unregister()
    assert backtester == {}


def test_single_market_replay_forwards_known_fields(backtester: Any) -> None:
    adapter = pmb.create_adapter()
    replay = adapter.build_single_market_replay(
        field_values={
            "market_slug": "m",
            "token_index": "1",
            "start_time": "2026-11-01T00:00:00Z",
            "market_ticker": "ignored",
            "lookback_days": None,
        }
    )
    assert replay == BookReplay(market_slug="m", token_index=1, start_time="2026-11-01T00:00:00Z")
    with pytest.raises(ValueError, match="market_slug is required"):
        adapter.build_single_market_replay(field_values={"market_slug": None})


# --- sources --------------------------------------------------------------------------


def test_sources_default_and_choices(backtester: Any) -> None:
    adapter = pmb.create_adapter()
    with adapter.configure_sources(sources=()) as sel:
        assert (sel.book, sel.trades) == ("snapshots", "fills")
        assert "SupaGamma" in sel.summary
    with adapter.configure_sources(sources=(" Book:Tape ", "trades:none")) as sel:
        assert (sel.book, sel.trades) == ("tape", "none")
        assert pmb._SELECTION.get() == sel
    assert pmb._SELECTION.get() is None  # reset on exit
    assert pmb._current_selection().book == "snapshots"


@pytest.mark.parametrize(
    "sources",
    [("book:everything",), ("archive:r2.pmxt.dev",), ("book:tape", "book:snapshots"), (3,)],
)
def test_bad_sources_raise_without_echoing(backtester: Any, sources: tuple) -> None:
    adapter = pmb.create_adapter()
    with pytest.raises((ValueError, TypeError)) as info, adapter.configure_sources(sources=sources):
        pass
    assert "pmxt" not in str(info.value) and "everything" not in str(info.value)


# --- loading -----------------------------------------------------------------------------


async def test_load_replay_by_slug_merges_books_and_trades(
    backtester: Any, fake_nautilus: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    deltas = [delta(10), delta(10, last=True), delta(30), delta(30, last=True)]
    trades = [trade(5), trade(10), trade(40)]
    calls = stub_loaders(monkeypatch, deltas, trades)
    client = object()
    adapter = pmb.create_adapter(client)  # type: ignore[arg-type]

    async def go() -> Any:
        with adapter.configure_sources(sources=()):
            return await adapter.load_replay(REPLAY, request=ReplayLoadRequest())

    loaded = await go()
    assert FakeLoader.calls == [("some-market", 0)]
    # Snapshots: the token goes as market_id (the route resolves it) and as token_id.
    name, args, kwargs = calls[0]
    assert name == "snapshots" and args[0] is client and args[1] == TOKEN
    assert kwargs == {"token_id": TOKEN}
    assert args[3].isoformat() == "2026-11-01T12:00:00+00:00"
    assert calls[1][0] == "trades"
    # Two batches; trades interleaved by ts_init, the book first on a tie.
    kinds = [getattr(r, "kind", "book") for r in loaded.records]
    assert kinds == ["trade", "book", "trade", "book", "trade"]
    assert loaded.coverage_stats.count == 2
    assert loaded.coverage_stats.count_key == "book_events"
    assert loaded.coverage_stats.market_id == "some-market"
    assert loaded.realized_outcome == 1.0
    assert loaded.outcome == "Yes"
    assert loaded.loaded_window == ReplayWindow(5, 40)
    assert loaded.requested_window.end_ns - loaded.requested_window.start_ns == 2 * 3600 * 10**9


async def test_tape_and_no_trades(
    backtester: Any, fake_nautilus: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = stub_loaders(monkeypatch, [delta(1, last=True)], [trade(2)])
    adapter = pmb.create_adapter(object())  # type: ignore[arg-type]

    async def go() -> Any:
        with adapter.configure_sources(sources=("book:tape", "trades:none")):
            return await adapter.load_replay(REPLAY, request=ReplayLoadRequest())

    loaded = await go()
    assert [c[0] for c in calls] == ["tape"]
    assert len(loaded.records) == 1
    assert calls[0][2]["raise_on_truncation"] is True


async def test_tape_is_downloaded_once_per_window(
    backtester: Any, fake_nautilus: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    downloads: List[Any] = []
    read_back: List[str] = []

    def download(*args: Any, save_to: Any, **kwargs: Any) -> List[Any]:
        downloads.append(save_to)
        save_to.write_bytes(b"tape")
        return [delta(1, last=True)]

    monkeypatch.setattr(pmb.sgn, "load_book_deltas", download)
    monkeypatch.setattr(
        pmb.sgn, "read_tape", lambda path, token_id: read_back.append(token_id) or []
    )
    monkeypatch.setattr(
        pmb.sgn, "deltas_from_tape", lambda rows, instrument, token_id: [delta(2, last=True)]
    )
    monkeypatch.setattr(pmb.sgn, "token_id_of", lambda instrument: TOKEN)
    adapter = pmb.create_adapter(object())  # type: ignore[arg-type]
    with adapter.configure_sources(sources=("book:tape", "trades:none")):
        first = await adapter.load_replay(REPLAY, request=ReplayLoadRequest())
        second = await adapter.load_replay(REPLAY, request=ReplayLoadRequest())
    assert len(downloads) == 1 and read_back == [TOKEN]
    assert first.records[0].ts_init == 1 and second.records[0].ts_init == 2


async def test_truncated_downloads_fail_the_replay(
    backtester: Any, fake_nautilus: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = stub_loaders(monkeypatch, [delta(1, last=True)], [])

    def cut(*args: Any, **kwargs: Any) -> Any:
        calls.append(("trades", args, kwargs))
        raise pmb.sgn.TruncationWarning("cut short")

    monkeypatch.setattr(pmb.sgn, "load_trades", cut)
    with pytest.raises(pmb.sgn.TruncationWarning):
        await pmb.create_adapter(object()).load_replay(REPLAY, request=ReplayLoadRequest())
    assert "limit" not in calls[-1][2] and calls[-1][2]["raise_on_truncation"] is True


@pytest.mark.parametrize("outcome", ["cut", "empty"])
async def test_a_failed_or_empty_tape_window_is_not_downloaded_again(
    backtester: Any, fake_nautilus: None, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    downloads: List[Any] = []

    def download(*args: Any, save_to: Any, **kwargs: Any) -> List[Any]:
        downloads.append(save_to)
        if outcome == "cut":
            raise pmb.sgn.TruncationWarning("cut short")
        return []  # an empty window saves nothing

    stub_loaders(monkeypatch, [], [])
    monkeypatch.setattr(pmb.sgn, "load_book_deltas", download)
    adapter = pmb.create_adapter(object())  # type: ignore[arg-type]
    with adapter.configure_sources(sources=("book:tape", "trades:none")):
        for _ in range(3):
            if outcome == "cut":
                with pytest.raises(pmb.sgn.TruncationWarning):
                    await adapter.load_replay(REPLAY, request=ReplayLoadRequest())
            else:
                assert await adapter.load_replay(REPLAY, request=ReplayLoadRequest()) is None
    assert len(downloads) == 1


async def test_a_tape_file_removed_meanwhile_is_downloaded_again(
    backtester: Any, fake_nautilus: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    downloads: List[Any] = []

    def download(*args: Any, save_to: Any, **kwargs: Any) -> List[Any]:
        downloads.append(save_to)
        save_to.write_bytes(b"tape")
        return [delta(1, last=True)]

    stub_loaders(monkeypatch, [], [])
    monkeypatch.setattr(pmb.sgn, "load_book_deltas", download)
    adapter = pmb.create_adapter(object())  # type: ignore[arg-type]
    with adapter.configure_sources(sources=("book:tape", "trades:none")):
        await adapter.load_replay(REPLAY, request=ReplayLoadRequest())
        downloads[0].unlink()
        await adapter.load_replay(REPLAY, request=ReplayLoadRequest())
    assert len(downloads) == 2


def test_the_client_is_created_once_across_threads(
    backtester: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    import supagamma._client as client_module

    made: List[Any] = []
    monkeypatch.setattr(client_module, "SupaGamma", lambda: made.append(1) or object())
    adapter = pmb.create_adapter()
    threads = [threading.Thread(target=adapter.client) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(made) == 1


async def test_metadata_ids_skip_polymarket(
    backtester: Any, fake_nautilus: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_loaders(monkeypatch, [delta(1, last=True)], [])
    built: List[tuple] = []

    def fake_option(cond: str, token: str, **kwargs: Any) -> FakeInstrument:
        built.append((cond, token, kwargs))
        return FakeInstrument(f"{cond}-{token}", outcome=kwargs["outcome"])

    monkeypatch.setattr(pmb.sgn, "binary_option", fake_option)
    replay = BookReplay(
        market_slug="label",
        lookback_hours=1,
        end_time="2026-11-01T14:00:00Z",
        metadata={"condition_id": COND, "token_id": TOKEN, "outcome": "No"},
    )
    loaded = await pmb.create_adapter(object()).load_replay(replay, request=ReplayLoadRequest())
    assert FakeLoader.calls == []
    assert built == [(COND, TOKEN, {"outcome": "No", "price_increment": "0.01"})]
    assert loaded.realized_outcome is None
    assert loaded.metadata["outcome"] == "No"


@pytest.mark.parametrize(
    "metadata, message",
    [
        ({"condition_id": COND}, "both condition_id and token_id"),
        ({"condition_id": COND, "token_id": TOKEN}, "outcome name"),
    ],
)
async def test_incomplete_metadata_ids_raise(
    backtester: Any,
    fake_nautilus: None,
    monkeypatch: pytest.MonkeyPatch,
    metadata: dict,
    message: str,
) -> None:
    stub_loaders(monkeypatch, [], [])
    replay = BookReplay(market_slug="x", lookback_hours=1, metadata=metadata)
    with pytest.raises(ValueError, match=message):
        (await pmb.create_adapter(object()).load_replay(replay, request=ReplayLoadRequest()))


async def test_empty_window_is_skipped(
    backtester: Any, fake_nautilus: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_loaders(monkeypatch, [], [])
    adapter = pmb.create_adapter(object())  # type: ignore[arg-type]
    assert (await adapter.load_replay(REPLAY, request=ReplayLoadRequest())) is None


async def test_min_record_count_and_price_range_filters(
    backtester: Any, fake_nautilus: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_loaders(monkeypatch, [delta(1, last=True), delta(2, last=True)], [])
    adapter = pmb.create_adapter(object())  # type: ignore[arg-type]
    assert (
        await adapter.load_replay(REPLAY, request=ReplayLoadRequest(min_record_count=3))
    ) is None

    monkeypatch.setattr(pmb, "_midpoints", lambda instrument, books: (0.50, 0.51))
    narrow = ReplayLoadRequest(min_price_range=0.05)
    assert (await adapter.load_replay(REPLAY, request=narrow)) is None
    wide = ReplayLoadRequest(min_price_range=0.005)
    assert (await adapter.load_replay(REPLAY, request=wide)).coverage_stats.prices == (0.50, 0.51)


async def test_api_errors_propagate(
    backtester: Any, fake_nautilus: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_loaders(monkeypatch, [], [])

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise PermissionError("plan does not cover the window")

    monkeypatch.setattr(pmb.sgn, "load_book_snapshots", boom)
    with pytest.raises(PermissionError):
        (await pmb.create_adapter(object()).load_replay(REPLAY, request=ReplayLoadRequest()))


# --- windows ------------------------------------------------------------------------------


def test_window_rules() -> None:
    req = ReplayLoadRequest()
    start, end = pmb._window(BookReplay("m", lookback_hours=2, end_time="2026-11-01T14:00Z"), req)
    assert (end - start).total_seconds() == 7200
    # Naive times are UTC, the backtester's convention.
    start, _ = pmb._window(
        BookReplay("m", start_time="2026-11-01T12:00:00", end_time="2026-11-01T13:00:00"), req
    )
    assert start.utcoffset() is not None and start.hour == 12
    days = ReplayLoadRequest(default_lookback_days=1, default_end_time="2026-11-02T00:00:00Z")
    start, end = pmb._window(BookReplay("m"), days)
    assert (end - start).days == 1
    with pytest.raises(ValueError, match="lookback_hours"):
        pmb._window(BookReplay("m"), req)
    with pytest.raises(ValueError, match="earlier than"):
        pmb._window(
            BookReplay("m", start_time="2026-11-02T00:00:00Z", end_time="2026-11-01T00:00:00Z"),
            req,
        )
    with pytest.raises(ValueError) as info:
        pmb._window(BookReplay("m", start_time="secret-ish", end_time="2026-11-01Z"), req)
    assert "secret-ish" not in str(info.value)
