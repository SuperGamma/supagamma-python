"""``client.coverage``: do we hold a market? (``/v1/coverage/search``).

Any signed-in user, on any plan. Coverage only (days and record counts), never
a data value, and nothing here charges.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Dict, Optional, Union

from .._client import SAFE_READ
from ._base import AsyncResource, Call, SyncResource, call

__all__ = ["build_search", "Coverage", "AsyncCoverage"]


def _day(value: Union[date, str, None]) -> Optional[str]:
    """``YYYY-MM-DD``. A ``datetime`` is reduced to its UTC day (naive means UTC),
    because coverage days are UTC and the server rejects a time of day."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc)
        value = value.date()
    return value.isoformat()


def build_search(
    q: str,
    *,
    venue: str = "polymarket-us",
    from_date: Union[date, str, None] = None,
    to_date: Union[date, str, None] = None,
    limit: int = 20,
    offset: int = 0,
) -> Call:
    params = {
        "q": q,
        "venue": venue,
        "from_date": _day(from_date),
        "to_date": _day(to_date),
        "limit": limit,
        "offset": offset,
    }
    return call("GET", "/v1/coverage/search", params, SAFE_READ)


class Coverage(SyncResource):
    """What data is held, per market."""

    def search(
        self,
        q: str,
        *,
        venue: str = "polymarket-us",
        from_date: Union[date, str, None] = None,
        to_date: Union[date, str, None] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """Search by words for markets we hold: first and last day, days held and
        record counts. Never charges.

        :param q: Words that must all match, 3 to 80 characters, at most 6 words.
            For ``polymarket-us`` use the exchange's short market codes (for
            example ``"nfl kc"``, not full team names). For ``polymarket`` use
            words from the market question.
        :param venue: ``"polymarket-us"`` (default) or ``"polymarket"``. A venue
            that cannot be searched is not an error: ``data`` is empty,
            ``meta["supported"]`` is ``False`` and ``meta["message"]`` says why.
        :param from_date: ``polymarket-us`` only. First day of interest (UTC).
            ``days`` and ``records`` then count only the window.
        :param to_date: ``polymarket-us`` only. Last day of interest (UTC).
        :param limit: Page size, 1 to 50.
        :param offset: Markets to skip, at most 1000.
        :returns: ``{"data": [...], "meta": {...}}``. Each entry of ``data`` has
            ``venue``, ``market_id``, ``title``, ``first_date``, ``last_date``
            and ``coverage`` (one entry per stream). ``meta`` has ``venue``,
            ``supported``, ``message``, ``limit``, ``offset``, ``count``,
            ``has_more`` and, for a searchable venue, ``note``. For the next
            page pass ``offset=meta["offset"] + meta["count"]`` while
            ``meta["has_more"]``.

        New days appear the day after capture.

        :raises ValidationError: the search is too short, too long or too broad,
            or dates were given for a venue that does not take them.
        :raises ServiceUnavailableError: (503) coverage search is still being
            prepared. This is not "no match"; try again after ``.retry_after``
            seconds.
        """
        return self._json(
            build_search(
                q,
                venue=venue,
                from_date=from_date,
                to_date=to_date,
                limit=limit,
                offset=offset,
            )
        )


class AsyncCoverage(AsyncResource):
    """Async twin of :class:`Coverage`."""

    async def search(
        self,
        q: str,
        *,
        venue: str = "polymarket-us",
        from_date: Union[date, str, None] = None,
        to_date: Union[date, str, None] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> Dict[str, Any]:
        return await self._json(
            build_search(
                q,
                venue=venue,
                from_date=from_date,
                to_date=to_date,
                limit=limit,
                offset=offset,
            )
        )


AsyncCoverage.search.__doc__ = Coverage.search.__doc__
