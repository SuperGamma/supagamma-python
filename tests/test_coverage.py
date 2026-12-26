"""``client.coverage.search``: ``GET /v1/coverage/search``."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import httpx
import pytest
import respx

from supagamma import AsyncSupaGamma, ServiceUnavailableError, SupaGamma, ValidationError
from supagamma.resources.coverage import build_search

KEY = "sg_" + "e" * 32
BASE = "https://api.test"
URL = BASE + "/v1/coverage/search"

PAGE = {
    "data": [{"venue": "polymarket-us", "market_id": "nfl-kc", "coverage": []}],
    "meta": {"limit": 1, "offset": 0, "count": 1, "has_more": True},
}
NOT_READY = httpx.Response(
    503,
    json={"detail": "Coverage search is still being prepared. Try again later."},
    headers={"Retry-After": "3600"},
)


def test_defaults_and_unset_dates():
    assert build_search("nfl kc")[2] == {
        "q": "nfl kc",
        "venue": "polymarket-us",
        "from_date": None,
        "to_date": None,
        "limit": 20,
        "offset": 0,
    }


def test_dates_are_sent_as_utc_days():
    ahead = timezone(timedelta(hours=5))
    params = build_search(
        "nfl",
        from_date=datetime(2026, 11, 2, 3, 0, tzinfo=ahead),
        to_date=date(2026, 11, 30),
    )[2]
    assert (params["from_date"], params["to_date"]) == ("2026-11-01", "2026-11-30")
    assert build_search("nfl", from_date="2026-11-01")[2]["from_date"] == "2026-11-01"


@respx.mock
def test_search_sends_the_params_and_returns_the_paging_meta():
    route = respx.get(URL).mock(return_value=httpx.Response(200, json=PAGE))
    with SupaGamma(api_key=KEY, base_url=BASE) as client:
        result = client.coverage.search("nfl kc", limit=1, offset=2)
    assert result == PAGE
    assert dict(route.calls.last.request.url.params) == {
        "q": "nfl kc",
        "venue": "polymarket-us",
        "limit": "1",
        "offset": "2",
    }


@respx.mock
async def test_async_search():
    route = respx.get(URL).mock(return_value=httpx.Response(200, json=PAGE))
    async with AsyncSupaGamma(api_key=KEY, base_url=BASE) as client:
        result = await client.coverage.search("election", venue="polymarket")
    assert result["meta"]["has_more"] is True
    assert route.calls.last.request.url.params["venue"] == "polymarket"


@respx.mock
def test_still_being_prepared_is_raised_at_once(monkeypatch):
    slept: list = []
    monkeypatch.setattr("supagamma._client.time.sleep", slept.append)
    route = respx.get(URL).mock(return_value=NOT_READY)
    client = SupaGamma(api_key=KEY, base_url=BASE)
    with pytest.raises(ServiceUnavailableError, match="still being prepared") as info:
        client.coverage.search("nfl kc")
    assert info.value.retry_after == 3600
    assert route.call_count == 1
    assert slept == []


@respx.mock
async def test_async_still_being_prepared_is_raised_at_once():
    route = respx.get(URL).mock(return_value=NOT_READY)
    async with AsyncSupaGamma(api_key=KEY, base_url=BASE) as client:
        with pytest.raises(ServiceUnavailableError, match="still being prepared"):
            await client.coverage.search("nfl kc")
    assert route.call_count == 1


@respx.mock
def test_a_short_503_is_still_retried(monkeypatch):
    monkeypatch.setattr("supagamma._client.time.sleep", lambda _s: None)
    route = respx.get(URL).mock(
        side_effect=[
            httpx.Response(503, json={"detail": "busy"}, headers={"Retry-After": "1"}),
            httpx.Response(200, json=PAGE),
        ]
    )
    with SupaGamma(api_key=KEY, base_url=BASE) as client:
        assert client.coverage.search("nfl kc") == PAGE
    assert route.call_count == 2


@respx.mock
def test_a_bad_search_is_a_validation_error():
    respx.get(URL).mock(return_value=httpx.Response(422, json={"detail": "Use at most 6 words."}))
    client = SupaGamma(api_key=KEY, base_url=BASE)
    with pytest.raises(ValidationError, match="at most 6 words"):
        client.coverage.search("one two three")
