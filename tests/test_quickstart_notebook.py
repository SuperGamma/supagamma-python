"""``examples/quickstart.ipynb`` runs top to bottom against a stubbed API.

The notebook is the first thing a new user opens, so its cells are executed here
in order, in one namespace, the way Colab runs them. ``%`` magic lines (the
install) are skipped.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace

import httpx
import matplotlib
import pytest
import respx

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.cbook import is_math_text  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "examples" / "quickstart.ipynb"
API = "https://api.supagamma.com"
KEY = "sg_" + "f" * 32
MARKETS = [
    {"id": "1", "question": "Will A win?", "outcomes": ["Yes", "No"]},
    {"id": "2", "question": "Will B win?", "outcomes": ["Yes", "No"]},
]
CAP = {"detail": {"code": "free_tier_cap", "message": "Free plan monthly export limit reached"}}


def _cells():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]


def _run():
    namespace: dict = {}
    for index, cell in enumerate(_cells()):
        if cell["cell_type"] != "code":
            continue
        lines = "".join(cell["source"]).splitlines()
        source = "\n".join(line for line in lines if not line.startswith("%"))
        exec(compile(source, f"quickstart.ipynb cell {index}", "exec"), namespace)
    return namespace


def _candles(request):
    start = datetime.fromisoformat(request.url.params["start"])
    rows = [
        {
            "market_id": f"token-{outcome}",
            "outcome": outcome,
            "bucket": (start + timedelta(days=day)).isoformat(),
            "open": price,
            "high": price + 0.02,
            "low": price - 0.02,
            "close": price,
            "volume": 100.0,
            "trade_count": 5,
        }
        for day in range(5)
        for outcome, price in ((0, 0.30), (1, 0.71))
    ]
    return httpx.Response(200, json=rows)


@pytest.fixture(autouse=True)
def notebook_env(monkeypatch):
    monkeypatch.setenv("SUPAGAMMA_API_KEY", KEY)
    monkeypatch.delenv("SUPAGAMMA_BASE_URL", raising=False)
    monkeypatch.delitem(sys.modules, "google.colab", raising=False)
    monkeypatch.setattr(plt, "show", lambda: None)
    yield
    plt.close("all")


@pytest.fixture
def api():
    with respx.mock(base_url=API, assert_all_called=False) as router:
        router.get("/v1/markets", name="markets").mock(
            return_value=httpx.Response(200, json=MARKETS)
        )
        router.get("/v1/download/ohlcv", name="ohlcv").mock(side_effect=_candles)
        yield router


def test_runs_and_stays_inside_the_free_plan(api, capsys):
    namespace = _run()

    (call,) = api["ohlcv"].calls
    params = call.request.url.params
    assert (params["market_id"], params["timeframe"], params["format"]) == ("1", "1d", "json")
    now = datetime.now(timezone.utc)
    start, end = (datetime.fromisoformat(params[k]) for k in ("start", "end"))
    # The API's Free window: the last 30 days, and the last daily bar (end + 1 day)
    # at least 24 hours old.
    assert now - timedelta(days=30) <= start < end
    assert end + timedelta(days=1) <= now - timedelta(hours=24)

    assert len(namespace["bars"]) == 10
    assert namespace["fig"].axes[0].get_title() == "Will A win?"
    out = capsys.readouterr().out
    assert "Days where both sides traded: 5" in out
    assert "distance from 1: 1.00 cents" in out
    assert KEY not in out


def test_key_comes_from_the_colab_secret(api, monkeypatch):
    secret = "sg_" + "a" * 32
    colab = ModuleType("google.colab")
    colab.userdata = SimpleNamespace(get=lambda name: secret)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.delenv("SUPAGAMMA_API_KEY")
    _run()
    assert api["markets"].calls.last.request.headers["X-API-Key"] == secret


def test_tries_the_next_market_when_one_has_no_candles(api):
    def respond(request):
        if request.url.params["market_id"] == "1":
            return httpx.Response(404, json={"detail": "No OHLCV data found"})
        return _candles(request)

    api["ohlcv"].mock(side_effect=respond)
    assert _run()["fig"].axes[0].get_title() == "Will B win?"
    assert api["ohlcv"].call_count == 2


def test_dollar_signs_in_a_market_are_drawn_as_text(api):
    market = {
        "id": "1",
        "question": "Will BTC be between $90,000 and $92,000?",
        "outcomes": ["$1 to $2", "No"],
    }
    api["markets"].mock(return_value=httpx.Response(200, json=[market]))
    namespace = _run()
    namespace["fig"].canvas.draw()
    axes = namespace["fig"].axes[0]
    for text in (axes.title.get_text(), axes.yaxis.label.get_text()):
        assert not is_math_text(text), text
    assert axes.title.get_text().replace("\\$", "$") == market["question"]


@pytest.mark.parametrize("days_apart", [5, None], ids=["no-shared-day", "one-side-only"])
def test_nothing_to_add_up(api, capsys, days_apart):
    def respond(request):
        rows = json.loads(_candles(request).content)
        for row in rows:
            if row["outcome"] == 1 and days_apart:
                later = datetime.fromisoformat(row["bucket"]) + timedelta(days=days_apart)
                row["bucket"] = later.isoformat()
        return httpx.Response(200, json=[r for r in rows if days_apart or r["outcome"] == 0])

    api["ohlcv"].mock(side_effect=respond)
    _run()
    out = capsys.readouterr().out
    assert "there is nothing to add up" in out
    assert "nan" not in out


@pytest.mark.parametrize(
    ("route", "response", "message"),
    [
        ("markets", httpx.Response(401, json={"detail": "Invalid API key"}), "did not accept"),
        ("markets", httpx.Response(200, json=[]), "No open market matches"),
        ("ohlcv", httpx.Response(429, json=CAP), "10 MB Free download limit"),
        (
            "ohlcv",
            httpx.Response(429, json={"detail": "Slow down"}, headers={"Retry-After": "600"}),
            "Wait about 11 minutes",
        ),
        ("ohlcv", httpx.Response(403, json={"detail": "Missing scope"}), "'download' scope"),
        ("ohlcv", httpx.Response(404, json={"detail": "No OHLCV data found"}), "No candles"),
    ],
)
def test_likely_errors_are_explained(api, route, response, message):
    api[route].mock(return_value=response)
    with pytest.raises(RuntimeError, match=message):
        _run()


@pytest.mark.parametrize(("typed", "message"), [("", "No API key"), ("abc", "does not look like")])
def test_missing_or_malformed_key(api, monkeypatch, typed, message):
    monkeypatch.delenv("SUPAGAMMA_API_KEY")
    monkeypatch.setattr("getpass.getpass", lambda prompt: typed)
    with pytest.raises(RuntimeError, match=message):
        _run()
    assert not api.calls


def test_saved_without_outputs_or_keys():
    for cell in _cells():
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
    assert not re.search(r"sg_[0-9a-f]{32}", NOTEBOOK.read_text(encoding="utf-8"))


def test_readme_links_to_the_notebook_in_colab():
    link = (
        "https://colab.research.google.com/github/SuperGamma/supagamma-python"
        "/blob/main/examples/quickstart.ipynb"
    )
    assert link in (ROOT / "README.md").read_text(encoding="utf-8")
