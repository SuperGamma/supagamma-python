# supagamma

Official Python SDK for the [SupaGamma](https://supagamma.com) API — institutional-grade historical data for prediction markets.

```bash
pip install supagamma
```

```python
from supagamma import SupaGamma

client = SupaGamma(api_key="sg_...")        # or set SUPAGAMMA_API_KEY

for market in client.markets.auto_paginate(limit=500):
    print(market["id"], market["question"])
```

Async works identically:

```python
from supagamma import AsyncSupaGamma

async with AsyncSupaGamma() as client:
    bars = await client.trades.ohlcv(market_id="546814", timeframe="1d")
```

## Getting a key

Create one in your [dashboard](https://supagamma.com/dashboard/api-keys). Keys look like `sg_` followed by 32 hex characters, and carry scopes — `read` for browsing, `download` for anything that pulls data (`client.download` and `client.exports`). The SDK validates the format locally so a typo fails immediately instead of costing a round trip.

## What's here

| Namespace | What it does |
| --- | --- |
| `client.markets` | Market catalogue, stats, cost estimates |
| `client.trades` | Raw fills, OHLCV bars, recent trades |
| `client.series` | The stream catalogue and its estimates |
| `client.coverage` | Do we hold a market? Days and record counts, never charges |
| `client.download` | **Metered data delivery** — see below |
| `client.exports` | Background exports for anything large: submit, poll, signed URL |
| `client.orders` | Cart checkout with idempotency |
| `client.billing` | Balance, transactions, subscription |
| `client.account` | Identity, usage, API keys, GDPR export |
| `client.system` | `/health`, platform stats |
| `client.public_markets` | Public market metadata (usually disabled) |
| `client.replay(...)` | Rebuild a market's L2 order book at any moment (metered) |

## Typed responses

Every response is still the plain dict the server sent. Where the API publishes a
response schema, the SDK also declares its shape as a `TypedDict` in
`supagamma.types`, so your editor and type checker know every field:

```python
from supagamma.types import Market

market: Market = client.markets.get("1254468")
market["trade_count"]      # int: the data you can buy
market["volume"]           # Optional[float]: None when zero OR unknown
```

Two rules hold for every model. A declared key is always present (a missing
value is `None`, never an absent key), and timestamps are ISO-8601 strings, as
sent. The models are pinned to a snapshot of the API's published OpenAPI spec,
so a server-side change fails this SDK's CI instead of drifting. Routes the API
publishes no schema for, such as `markets.stats()` and the subscription
endpoints, still return `Dict[str, Any]`.

## Checking coverage

Before you buy, check that we hold the market. `client.coverage.search()` returns
first and last day, days held and record counts (no data values), on any plan,
and never charges. The async client has the same method.

```python
offset = 0
while True:
    page = client.coverage.search(
        "nfl kc", from_date="2026-11-01", to_date="2026-11-30", offset=offset
    )
    for market in page["data"]:
        print(market["market_id"], market["first_date"], market["last_date"])
    if not page["meta"]["has_more"]:
        break
    offset += page["meta"]["count"]
```

- Polymarket US (the default venue) is searched by the exchange's short market
  codes, for example `"nfl kc"`, not full team names. New days appear the day
  after.
- `venue="polymarket"` searches market questions by words and takes no dates.
- A venue that cannot be searched answers with `meta["supported"]` `False` and a
  `meta["message"]`, not an error.
- While the search is still being prepared the call raises
  `ServiceUnavailableError` (503). That is not "no match": try again later
  (`.retry_after`).

## Backtesting

`supagamma.backtest` is a dependency-free harness for scoring prediction-market
strategies against resolved markets — plus the calibration analysis behind the
"does the favourite-longshot bias exist?" study. The engine takes no network, so
it unit-tests offline; the `data` helper bridges it to a live client.

```python
from supagamma import SupaGamma
from supagamma.backtest import Backtest, BetFavourite, calibration
from supagamma.backtest.data import resolved_markets, calibration_pairs

client = SupaGamma(api_key="sg_...")
universe = list(resolved_markets(client, max_markets=1_000))

# Is the market's price an honest probability?
print(calibration(calibration_pairs(universe)).as_table())

# Does backing the favourite beat the book?
result = Backtest(bankroll=1_000).run(universe, BetFavourite(stake=10))
print(result.summary())
```

By default `resolved_markets` prices each market from the free market record, and on
a *resolved* market that is often the settlement price (about 0 or 1), which is
useless for calibration. For a real study, price at a horizon from the trade tape:

```python
from supagamma.backtest.data import vwap_price_fn

# needs pyarrow:  pip install "supagamma[parquet]"
universe = list(resolved_markets(client, max_markets=200, price_fn=vwap_price_fn(horizon_hours=24)))
```

This is **metered**: every priced market is one `download.trades` request, so it
counts toward your plan's fair-use volume (or debits a pay-as-you-go balance).
With a `price_fn`, `max_markets` bounds the *paid attempts*, not the markets
yielded: `max_markets=200` makes at most 200 requests even if some markets are
skipped, and raise `max_price_attempts` to look further. `price_fn` with neither
bound is refused. A missing `pyarrow` raises `MissingDependencyError` before any
request is made, and any error other than "no trades before the cutoff" stops the
run rather than carrying on paying.

A trade file holds the fills of **both** of a market's outcome tokens, and they
price each other (YES at 0.80 is NO at 0.20). The helper converts NO fills to the
YES scale (`1 - price`) before it takes the size-weighted average; averaging the
raw column would put every market near 0.5. It needs the `outcome_token_ids` field
on market records, and raises before spending anything if the API does not send it.
`yes_vwap(trades, yes_token=..., no_token=...)` is the same calculation on rows you
already have.

The strategy only ever sees a `MarketView` with no outcome field, so it *cannot*
peek at the answer — look-ahead safety is enforced, not trusted. Write your own
by returning an `Order(side, stake)` (or `None`) from any callable. A full worked
example lives in [`examples/calibration.py`](examples/calibration.py).

It's a research tool, not investment advice, and makes no performance promise:
it shows what *did* happen in historical data. Fees, liquidity, and slippage make
live results different.

## Order-book replay

`client.replay(market_id, start, end)` rebuilds a market's full-depth L2 book over a
window, so you can see what the book looked like at any moment without parsing
snapshot files yourself:

```python
from supagamma import SupaGamma

client = SupaGamma(api_key="sg_...")
replay = client.replay(
    "1254468",
    start="2026-11-01T12:00:00Z",   # or a timezone-aware datetime
    end="2026-11-01T13:00:00Z",
    outcome="Yes",                  # or token_id=...; omit for every outcome
)

for book in replay:                 # oldest first, one page at a time
    print(book.timestamp, book.best_bid, book.best_ask, book.spread)

book = replay.at("2026-11-01T12:30:00Z")   # newest snapshot at or before that moment
book.bids[:5]                               # [(price, size), ...], best first
```

- Each `BookState` has `timestamp`, `token_id`, `outcome`, `bids` (highest first),
  `asks` (lowest first), `snapshot_time`, and `best_bid` / `best_ask` / `mid` /
  `spread`.
- `interval=60` (seconds, or a `timedelta`) puts the books on a fixed grid from
  `start` to `end`. Each tick shows the newest snapshot at or before it, and
  `snapshot_time` tells you how old that snapshot is.
- `at(when)` returns `None` when no snapshot comes before `when` inside the
  window, and raises `ValueError` for a `when` outside `[start, end]`. It needs one
  outcome (`outcome=` or `token_id=`); `books_at(when)` returns every outcome,
  keyed by token id.
- `to_pandas()` returns one row per price level (`pip install "supagamma[pandas]"`).
  It is the only call that holds the whole window in memory.

Replay reads the market's captured L2 **snapshots** (`GET /v1/download/orderbook`),
every 5 s to 15 min depending on how close the market is to expiry. It does not
replay the per-update delta tape, because that is only served venue-wide.

Where the API supports it, replay pages with the server's cursor (`paginate=true`)
and asks for one outcome's rows only (`token_id`). An `outcome=` name is turned
into its token id with one `client.markets.get` call. On an API without those
parameters, replay pages by time and filters outcomes after download instead;
the first response decides which. The cursor is the more complete of the two: time
paging needs a `page_size` larger than one capture tick, and cannot reach a row the
capture wrote late, behind a page it has already passed.

**It is metered.** Each page (`page_size`, default 2,500 rows, about 5 MB) is an
orderbook download. It counts toward your fair-use volume and the download rate
limit, and iterating twice downloads twice. With the server-side outcome filter
only the outcome you asked for is metered; without it (an older API, or an outcome
that cannot be mapped to a token id) every outcome's rows are fetched and metered. The cost warning and `client.download.confirm_cost` are
checked before every page against the running total, so a long replay of small
pages still warns (once) and still asks the hook. `at()` downloads only a short
window before `when` (5 minutes first, doubling until a snapshot turns up). A page the rate limiter refuses
is waited out and retried, since nothing was served or charged. Nothing else is
retried, and a billing quota (`QuotaExceededError`) never is. An empty window is an
empty replay, not an error.

## NautilusTrader

Polymarket stopped serving its CLOB `/orderbook-history` endpoint around
2026-02-20, and NautilusTrader's `PolymarketDataLoader` dropped its order-book
history methods with it ([nautilus_trader#3635](https://github.com/nautechsystems/nautilus_trader/issues/3635)).
`supagamma.integrations.nautilus` turns SupaGamma's Polymarket data into
NautilusTrader `OrderBookDelta` and `TradeTick` objects and writes them to a
`ParquetDataCatalog`, so a Polymarket strategy can be backtested on recorded
books again.

```bash
pip install "supagamma[nautilus]"   # NautilusTrader needs Python 3.12+; tested on 1.231
```

```python
from datetime import datetime, timezone
from supagamma import SupaGamma
from supagamma.integrations import nautilus as sgn

client = SupaGamma(api_key="sg_...")
instrument = sgn.binary_option(        # same id as Nautilus's Polymarket adapter
    condition_id="0x...", token_id="7132...", outcome="Yes", price_increment="0.01"
)
start = datetime(2026, 11, 1, 12, tzinfo=timezone.utc)
end = datetime(2026, 11, 1, 14, tzinfo=timezone.utc)

deltas = sgn.load_book_snapshots(client, "1254468", instrument, start, end)
trades = sgn.load_trades(client, instrument, start, end)
catalog = sgn.write_catalog("./catalog", instrument, deltas, trades)
```

A full runnable backtest (a `BacktestEngine` with an L2 venue and a toy
strategy) is in [`examples/nautilus_backtest.py`](examples/nautilus_backtest.py).

**What data, from where**

| Loader | Source | Coverage | Granularity |
|---|---|---|---|
| `load_book_snapshots` | `GET /v1/download/orderbook`, filtered to one token on the server | markets SupaGamma snapshots (`client.markets.get(id)["data_from"]`) | full book every 5 s to 15 min, by time to expiry |
| `load_book_deltas` | `GET /v1/download/raw`, `polymarket_l2_deltas` | since 2026-06-13, the ~2,000 tokens the recorder follows (volume-ranked, refreshed through the day), not every market | every `book` and `price_change` the venue sent |
| `load_trades` | `GET /v1/download/trades`, narrowed to the token | every on-chain fill since 2024-02-01 | one tick per maker fill, block time |

Each `load_*` call is metered like any download. Each has a pure twin
(`deltas_from_snapshots`, `deltas_from_tape`, `trades_from_fills`, plus
`trades_from_tape` for the venue's `last_trade_price` prints) that converts rows
you already have, at no cost.

**The delta tape is venue-wide.** `polymarket_l2_deltas` has no per-market
filter: a window downloads every recorded token (about 9-10 million rows, several
GB, per day) and the loader keeps one. Keep windows to hours, check
`client.download.raw_estimate(...)` first, and pass `save_to=` to keep the file.
`read_tape(path)` + `deltas_from_tape(...)` then convert any other token from it
offline. One request returns at most 2,000,000 rows (roughly the first five hours
of a busy day); a response that fills the limit raises a `TruncationWarning`.

**How rows become Nautilus objects** (this mirrors Nautilus's live Polymarket
adapter, so a backtest sees what a live strategy would):

- A `book` frame or a snapshot becomes `CLEAR` plus one `ADD` per level, every
  delta flagged `F_SNAPSHOT`, the last also `F_LAST`. An empty book is a lone
  `CLEAR` with `F_LAST`.
- A `price_change` frame becomes one batch per token, `F_LAST` on its last delta.
  Size 0 is a `DELETE`; any other size is the level's new absolute size
  (`UPDATE`). Changes before the window's first `book` for that token are dropped,
  so start the window a little early.
- After a `tick_size_change`, changes are dropped until the next `book`, as the
  live adapter does. A tick finer than the instrument's precision raises
  `ValueError`: rebuild the instrument with the finer `price_increment`.
- After a recorder reconnect (`gap_marker`), changes are also dropped until the
  token's next `book`, since changes during the outage were not captured.
- A non-zero size too small for the instrument's size precision is skipped and
  counted (`size_underflow`); it never becomes a `DELETE`. Tape rows without a
  `recv_ts` are skipped and counted.
- `ts_event` is the venue's timestamp; `ts_init` is SupaGamma's receive time
  (`recv_ts`) where known. Both in nanoseconds. `sequence` is 0, because
  Polymarket publishes none.
- A book price that does not fit the instrument's precision raises; it is never
  rounded into another level.
- Fills: the archive's `side` is the maker's, so the aggressor is the other side.
  Size is converted from collateral to shares (`size / price`). The taker order's
  own fill row repeats the makers' volume and is skipped
  (`include_taker_fills=True` keeps it). `trade_id` is a 32-hex digest of the row
  id, because Nautilus caps trade ids at 36 characters.

Pass a `ConversionStats()` as `stats=` to see what was converted and skipped
(snapshots, changes, changes held after a tick change or a reconnect, size
underflow, dust).

### prediction-market-backtesting

[evan-kolberg/prediction-market-backtesting](https://github.com/evan-kolberg/prediction-market-backtesting)
runs NautilusTrader backtests over prediction markets and picks each replay's data
with a `(platform, data_type, vendor)` key. `supagamma.integrations.pm_backtesting`
registers one more vendor, `supagamma`, so its `BookReplay` experiments can run on
SupaGamma's Polymarket books and fills. Install the SDK into that project's own
environment (it already has NautilusTrader) and register once:

```bash
uv pip install supagamma pyarrow       # inside the backtester's checkout
export SUPAGAMMA_API_KEY=sg_...
```

```python
from supagamma.integrations import pm_backtesting

pm_backtesting.register()

data = MarketDataConfig(
    platform="polymarket",
    data_type="book",
    vendor="supagamma",
    sources=("book:snapshots", "trades:fills"),  # the default; or "book:tape", "trades:none"
)
replays = (
    BookReplay(
        market_slug="will-ludvig-aberg-win-the-2026-masters-tournament",
        start_time="2026-04-05T00:00:00Z",
        end_time="2026-04-06T00:00:00Z",
    ),
)
```

Each snapshot becomes one `OrderBookDeltas` batch, merged with the fills in
`ts_init` order, on the backtester's own L2 venue profile (passive-book fills,
its Polymarket fee model). Markets are resolved through the backtester's
`PolymarketDataLoader.from_market_slug`, like its other vendors; where
Polymarket's API is unreachable, put `condition_id`, `token_id` and `outcome` in
the replay's `metadata` and no Polymarket request is made. An empty window skips
the replay; any other API error (key, plan, quota) stops the run. A full script is
in [`examples/pm_backtesting_replay.py`](examples/pm_backtesting_replay.py).

## Big pulls: stream to disk, or export

A download is read into memory by default (`result.content`), which is fine for a day of trades and not for a month of orderbook. Pass `save_to=` and the body is written to disk as it arrives, so memory stays flat whatever the size:

```python
file = client.download.trades(
    market_id="1254468", start=start, end=end, format="parquet", save_to="trades.parquet"
)
print(file.path, file.size)        # a DownloadedFile, which is also os.PathLike
```

The write is all-or-nothing: bytes land in a temporary file that replaces the target only once the body is complete, a body shorter than the server declared is an error and not a file that looks fine, and the filename the server suggests can never choose the directory (`save_to` may be an existing directory). A streamed request that costs something is still never retried.

Anything that could outrun the ~100 seconds a synchronous request gets should be an export. It builds the file in the background and hands back a short-lived signed URL, which you can re-issue free until the file expires (7 days):

```python
job = client.exports.create(kind="trades", market_id="1254468", format="parquet")
job = client.exports.wait(job["id"])                   # polls, backing off, until it succeeds
client.exports.download(job["id"], "trades.parquet")   # streams it to disk
```

`exports.wait` raises `ExportFailedError` if the job ends `failed` or `expired` (`.job["error"]` says why) and `ExportTimeoutError` if you run out of patience first; the latter cancels nothing. The request that fetches the signed URL carries none of your credentials. `exports.list()` and `exports.get(job_id)` are free reads.

`exports.create` is never retried automatically, but it is the one metered POST that is safe to replay *by hand*: it always carries an `idempotency_key` (a body field, generated if you pass none), and a repeat returns the same job instead of building it twice. If the call fails, the key is on the exception:

```python
try:
    job = client.exports.create(kind="trades", market_id="1254468")
except (supagamma.APIConnectionError, supagamma.OrderStatusUnknownError) as exc:
    # a timeout, a dropped connection or a 502: the job may or may not exist
    job = client.exports.create(
        kind="trades", market_id="1254468", idempotency_key=exc.idempotency_key
    )
```

Never reuse a key for a different pull: the server returns the old job for a known key without comparing the request.

## Four things worth knowing

These are properties of the API, not of this library, and the SDK surfaces them rather than hiding them.

### Downloads are metered, so they are never retried

Every `client.download.*` call except the two estimates is metered. On a subscription (the production mode, which `client.billing.payg_enabled()` reports as `False`) a pull counts toward your plan's monthly fair-use volume and fails with a 402 or 429 once you are out of allowance; on a pay-as-you-go deployment it debits your balance. The SDK sets a no-retry policy on those routes regardless of how you configure `max_retries`.

The reason is specific. The server meters *after* serialising your data but *before* the body finishes arriving, and the only protection against paying twice is a 7-day entitlement waiver matched on an exact parameter tuple. A retry that re-derives `end=datetime.now()` looks like a *different* request to that matcher and is metered again in full. If you retry a download yourself, freeze your parameters first and replay them byte-identically:

```python
start, end = window()          # compute ONCE
try:
    result = client.download.trades(market_id="546814", start=start, end=end)
except supagamma.APITimeoutError:
    time.sleep(2)              # the entitlement row is written in the background
    result = client.download.trades(market_id="546814", start=start, end=end)
```

### 429 means two different things

```python
try:
    client.download.orderbook(market_id="546814")
except supagamma.RateLimitError as e:
    time.sleep(e.retry_after)   # transient — the limiter
except supagamma.QuotaExceededError:
    ...                         # a billing cap; retrying can never succeed
```

`RateLimitError` clears after `retry_after` seconds. `QuotaExceededError` — your monthly fair-use or free-tier cap — clears on a billing-period boundary, carries no `Retry-After`, and retrying it just burns limiter budget on top. They share a status code and nothing else, which is why they are separate classes.

### Truncation is silent

A download that hits its row cap looks exactly like a complete one: no flag, no header, no marker. When completeness matters, estimate first:

```python
est = client.download.raw_estimate(data_type="polymarket_l2_deltas", start=start, end=end)
if est["capped_by_limit"]:
    ...   # narrow the window; paging cannot reach the rest
```

Downloads have no `offset`. A dataset larger than the cap is reachable only by narrowing `start`/`end`.

### Orderbook data is large

At roughly 2 KB per row, the default 100,000-row orderbook pull can be about **200 MB**. Nothing is billed per MB: a download counts toward your plan's monthly allowance (50 GB on Professional, 100 GB on annual, 10 MB on Free). The SDK warns before a pull whose ceiling is large (from 5 MB of orderbook rows) and lets you gate it. The hook receives a metering figure, the estimated MB times a per-type reference rate (5 for orderbook), not a price:

```python
client.download.confirm_cost = lambda estimate: estimate < 500    # orderbook: stop above 100 MB
```

## Errors

Everything derives from `supagamma.SupaGammaError`. The ones you will actually branch on:

| Exception | Meaning |
| --- | --- |
| `InsufficientCreditsError` | 402 — pay-as-you-go deployments only; `.shortfall` is how much is missing |
| `SubscriptionRequiredError` / `UpgradeRequiredError` | 402 — plan doesn't cover this |
| `RateLimitError` | 429 — transient, honour `.retry_after` |
| `QuotaExceededError` | 429 — billing cap, do not retry |
| `NoDataInRangeError` | 404 — the id is fine, the window is empty |
| `OrderStatusUnknownError` | 502 on order creation — replay with `exc.idempotency_key` |
| `OriginBlockedError` | 403 — you pointed `base_url` at the origin, not the API |
| `ExportFailedError` / `ExportTimeoutError` | `exports.wait` — the job failed or expired / you stopped waiting (`.job` has the last state) |
| `MissingDependencyError` | an optional dependency (`pyarrow`) is not installed; raised before any request |

Every exception that came from an HTTP response carries `.status_code`, `.code`, `.request_id` and the raw `.detail`. Quote `request_id` to support; it is the only correlation handle. An error from a call that carried an idempotency key (`orders.create`, `exports.create`) also has `.idempotency_key`.

## Orders and idempotency

`client.orders.create()` is the one route with real idempotency protection, and it is a **body field**, not an `Idempotency-Key` header. The SDK generates a key for you and returns it:

```python
order = client.orders.create([
    supagamma.resources.orders.OrderItem(data_type="trades", market_id="546814"),
])

# On an ambiguous failure, replay with the SAME key — the server returns the
# original order instead of charging again. The key is on the result, and, since
# a failed call has no result, on the exception too:
try:
    order = client.orders.create(items)
except (supagamma.APIConnectionError, supagamma.OrderStatusUnknownError) as exc:
    order = client.orders.create(items, idempotency_key=exc.idempotency_key)
```

## Configuration

```python
SupaGamma(
    api_key=None,               # env SUPAGAMMA_API_KEY
    jwt=None,                   # env SUPAGAMMA_JWT — mutually exclusive with api_key
    base_url="https://api.supagamma.com",
    timeout=httpx.Timeout(connect=10, read=300, write=30, pool=10),
    max_retries=3,              # applies only to safe reads
    max_retry_wait_seconds=60,  # refuse to block longer than this on a 429
)
```

Pass `api_key` **or** `jwt`, never both — sending both makes the server silently use the key and ignore the JWT, so the SDK refuses it up front.

## Changes

**Unreleased**

- The cost warning no longer quotes a dollar amount (per-MB purchases are retired).
  It gives the size ceiling against the monthly allowance. A candle pull is sized
  from its window, and `download.ohlcv` with no window and the default `limit` no
  longer warns (the `confirm_cost` hook is still asked).

**0.4.1**

- `client.coverage.search()` (`GET /v1/coverage/search`): check whether we hold a
  market, by words, before buying. Sync and async.
- A 503 whose `Retry-After` is longer than `max_retry_wait_seconds` is now raised
  at once instead of being slept through, as a long 429 already was.
- Fix: the NautilusTrader trade replay did not know Polymarket's Exchange v3, so it
  replayed the taker's own row as a second trade. Those rows are now left out.

**0.4.0**

- `download.raw()`, `build_raw()` and `BulkItem` take `extended=True`: the
  normalized Polymarket delta tape then also carries `hash`, `best_bid` and
  `best_ask`. The default output is unchanged.
- `supagamma.integrations.nautilus` (`pip install "supagamma[nautilus]"`, Python
  3.12+): Polymarket L2 snapshots, the delta tape and on-chain fills as
  NautilusTrader `OrderBookDelta` / `TradeTick` objects, a `BinaryOption` builder
  matching the Polymarket adapter's instrument ids, and a `ParquetDataCatalog`
  writer. NautilusTrader is imported lazily; the base package gains no dependency.
- `supagamma.integrations.pm_backtesting`: a `("polymarket", "book", "supagamma")`
  replay adapter for evan-kolberg/prediction-market-backtesting (snapshots or the
  delta tape, plus on-chain fills). The backtester is imported lazily, inside its
  own environment.
- `client.replay(market_id, start, end)`: order-book replay over
  `/v1/download/orderbook`, with `.at()`, `.books_at()`, an `interval=` grid and
  `.to_pandas()`. Pages oldest first with flat memory; sync and async.
- A billing quota (`QuotaExceededError`) is no longer retried by read policies
  that list 429. It used to fall through to the generic backoff.
- The server's `too_many_concurrent_reads` 429 is now a `RateLimitError`, not a
  `QuotaExceededError`: it is transient, sends a Retry-After, and is refused before
  anything is charged, so the read policies retry it.

**0.3.0**

- `client.exports`: the documented `/v1/exports` workflow, which the SDK had no
  way to call. `create` (never retried automatically, always carries an
  `idempotency_key`), `list`, `get`, `url`, `wait` (polls with back-off and
  raises `ExportFailedError` / `ExportTimeoutError`) and `download` (streams the
  signed URL to disk, sending none of your credentials).
- Downloads can stream to disk. Every `client.download.*` method takes
  `save_to=` and returns a `DownloadedFile`; `download.bulk(..., save_to=)`
  returns a `BulkFile`. Memory stays flat, the write is all-or-nothing, and a
  server-supplied filename cannot choose the directory. `client.request` used to
  accept a `stream` argument and ignore it, so every download was buffered whole.
- `orders.create` and `exports.create` put the idempotency key on the exception
  (`exc.idempotency_key`) when the call fails. A key the SDK generated was lost
  with the failed call, so the documented replay was impossible in exactly the
  cases it exists for.
- `backtest.data.vwap_price_fn` and `resolved_markets`:
  - the VWAP is now computed on the YES scale. A trade file holds the fills of
    both outcome tokens, and the old code averaged their prices together, which
    lands every market near 0.5. It reads the new `outcome_token_ids` field of a
    market record, and refuses (before spending) if the API does not send it.
  - `pyarrow` is checked before any request is made. It used to be checked after
    the paid download, so a file was paid for and then could not be read. A new
    `supagamma[parquet]` extra installs it.
  - only "no trades before the cutoff" skips a market. Every other exception was
    swallowed, so an expired key or a spent quota carried on to the next request.
  - with a `price_fn`, `max_markets` bounds the paid *attempts* (and there is a
    new `max_price_attempts`). It counted markets yielded, so markets that were
    skipped could make as many paid requests as the catalogue has resolved markets.
- `markets.list` and `markets.auto_paginate` take `series_id` (every market in
  a series, such as `polymarket:btc-15m`), `ending_after` and `ending_before`,
  and accept `sort_by="end_date"`. `sort_by` is now unset by default, which
  lets the server choose (`top`, or `end_date` for a series); the SDK used to
  send `top` on every call, which would have overridden the series default.
- `billing.subscription.checkout` / `redeem` accept `tier="professional"` only,
  as the API does since Researcher, Academic and Enterprise were retired, and the
  documented prices are current.
- The cost warning states the size in MB and that a subscription counts it
  toward fair use instead of billing per MB.
- Typed responses follow the API again: `Market.outcome_token_ids`,
  `Trade.outcome_label` / `collateral`, the plan fields on balances and
  estimates, and `Trade.outcome` / `OHLCVBar.outcome` are `Optional`.
- `trades.ohlcv` no longer warns about `5m`/`15m`/`4h`: the API aggregates them
  since 2026-09-29. `FakeTimeframeWarning` stays importable but is never emitted.
- The vendored OpenAPI snapshot behind `tests/test_types_contract.py` had fallen
  21 contract differences behind the API. It is refreshed, and
  `tests/spec_drift.py` compares it with the API's current spec so that cannot
  happen silently again (see Development).

**0.2.0**

- `supagamma.backtest`: the prediction-market backtesting harness.
- Typed responses in `supagamma.types`, plus a `py.typed` marker so type
  checkers actually read the SDK's annotations. 0.1.0 advertised
  `Typing :: Typed` without the marker, so mypy and pyright ignored its types
  entirely.
- `client.markets`, `client.trades` and the other namespaces are now visible to
  type checkers. They are attached at runtime, and every call on them used to
  resolve as `Any`.
- `markets.list(tag=...)` now raises `ValueError`. The API removed the tag
  filter on 2026-08-26 and ignores the parameter, so the call had been silently
  returning an unfiltered list.

## Development

```bash
pip install -e ".[dev]"
pytest                                   # offline: no key, no network
ruff check . && ruff format --check . && mypy
```

### Keeping the contract tests honest

`tests/test_types_contract.py` pins every typed model and every query parameter
to `tests/fixtures/openapi.json`, a copy of the API's spec. A copy goes stale, and
nothing used to notice, so compare it with the API's current spec:

```bash
python tests/spec_drift.py --url https://api.supagamma.com/openapi.json    # exit 1 on drift
python tests/spec_drift.py --url ... --update                              # rewrite the snapshot
```

Maintainers with a checkout of the API can compare against it instead, which is
offline, deterministic and needs no credentials (it imports the app and calls
`app.openapi()`; the interpreter needs the API's requirements):

```bash
python tests/spec_drift.py --monorepo ../supagamma --python path/to/api-venv/python
SUPAGAMMA_MONOREPO=../supagamma pytest tests/test_spec_drift.py   # the same check, as a test
```

Only the contract is compared (operations, parameters, schemas and their types);
descriptions, titles and examples are ignored. After `--update`, fix whatever
`tests/test_types_contract.py` then flags.

## Requirements

Python 3.9+. The only runtime dependency is `httpx`; `pyarrow` is optional
(`supagamma[parquet]`), `pandas` is optional (`supagamma[pandas]`), and so is
NautilusTrader (`supagamma[nautilus]`, which needs Python 3.12+).

## Licence

MIT — see [LICENSE](LICENSE).
