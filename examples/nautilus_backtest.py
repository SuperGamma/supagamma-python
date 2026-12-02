"""Backtest a Polymarket strategy in NautilusTrader on SupaGamma data.

    pip install "supagamma[nautilus]"          # Python 3.12+
    export SUPAGAMMA_API_KEY=sg_...
    python examples/nautilus_backtest.py

What it does:

1. Builds the Nautilus instrument for one outcome token (``binary_option``).
   Fill in CONDITION_ID / TOKEN_ID / MARKET_ID for a market you care about;
   ``client.markets.get(MARKET_ID)["outcome_token_ids"]`` lists its tokens, and
   the condition id is on the market's Polymarket page (or in any tape frame's
   ``market`` field).
2. Fetches the token's L2 book snapshots and on-chain fills for a short window
   (both metered: they count toward your plan's monthly volume).
3. Writes them to a ParquetDataCatalog, so later runs need no download.
4. Runs a toy strategy (buy once when the ask drops below a threshold) in a
   ``BacktestEngine`` with an L2 book venue.

The strategy is a placeholder: the point is the data path. For event-level
books (every ``price_change``), swap step 2's ``load_book_snapshots`` for
``load_book_deltas``, which downloads the venue-wide delta tape: read its
docstring for what that costs first.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Optional, Sequence

from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.config import LoggingConfig, StrategyConfig
from nautilus_trader.model.book import OrderBook
from nautilus_trader.model.currencies import pUSD
from nautilus_trader.model.data import OrderBookDeltas, TradeTick
from nautilus_trader.model.enums import AccountType, BookType, OmsType, OrderSide
from nautilus_trader.model.identifiers import InstrumentId, Venue
from nautilus_trader.model.objects import Money
from nautilus_trader.trading.strategy import Strategy

from supagamma import SupaGamma
from supagamma.integrations import nautilus as sgn

# A market to replay. Replace with your own (see the docstring).
MARKET_ID = "1254468"
CONDITION_ID = "0x" + "0" * 64
TOKEN_ID = "0"
OUTCOME = "Yes"
TICK = "0.01"
START = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)
END = datetime(2026, 11, 1, 14, 0, tzinfo=timezone.utc)
CATALOG = "./catalog"


class BuyBelowConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    threshold: Decimal = Decimal("0.40")
    quantity: Decimal = Decimal("10")


class BuyBelow(Strategy):
    """Buys ``quantity`` once, at market, the first time the best ask is under ``threshold``."""

    def __init__(self, config: BuyBelowConfig) -> None:
        super().__init__(config)
        self.bought = False
        self.trades_seen = 0
        self.books_seen = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.subscribe_order_book_deltas(self.config.instrument_id, book_type=BookType.L2_MBP)
        self.subscribe_trade_ticks(self.config.instrument_id)

    def on_order_book_deltas(self, deltas: OrderBookDeltas) -> None:
        self.books_seen += 1
        book: Optional[OrderBook] = self.cache.order_book(self.config.instrument_id)
        if self.bought or book is None:
            return
        ask = book.best_ask_price()
        if ask is not None and ask.as_decimal() < self.config.threshold:
            order = self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=self.instrument.make_qty(self.config.quantity),
            )
            self.submit_order(order)
            self.bought = True

    def on_trade_tick(self, tick: TradeTick) -> None:
        self.trades_seen += 1


def run_backtest(instrument: Any, *data: Sequence[Any], threshold: str = "0.40") -> BuyBelow:
    """Run the toy strategy over ``data`` (lists of deltas / trades) and return it."""
    engine = BacktestEngine(BacktestEngineConfig(logging=LoggingConfig(log_level="ERROR")))
    engine.add_venue(
        venue=Venue(sgn.POLYMARKET_VENUE),
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        base_currency=pUSD,
        starting_balances=[Money(1_000, pUSD)],
        book_type=BookType.L2_MBP,
    )
    engine.add_instrument(instrument)
    for items in data:
        if items:
            engine.add_data(list(items))
    strategy = BuyBelow(BuyBelowConfig(instrument_id=instrument.id, threshold=Decimal(threshold)))
    engine.add_strategy(strategy)
    engine.run()
    engine.dispose()
    return strategy


def main() -> None:
    client = SupaGamma()  # reads SUPAGAMMA_API_KEY
    instrument = sgn.binary_option(
        CONDITION_ID, TOKEN_ID, outcome=OUTCOME, price_increment=TICK, description=MARKET_ID
    )
    stats = sgn.ConversionStats()
    deltas = sgn.load_book_snapshots(client, MARKET_ID, instrument, START, END, stats=stats)
    trades = sgn.load_trades(client, instrument, START, END, stats=stats)
    print(f"{stats.snapshots} snapshots -> {len(deltas)} deltas, {len(trades)} trades")

    sgn.write_catalog(CATALOG, instrument, deltas, trades)
    print(f"wrote {CATALOG}")

    strategy = run_backtest(instrument, deltas, trades)
    print(
        f"book updates: {strategy.books_seen}, trades: {strategy.trades_seen}, "
        f"bought: {strategy.bought}"
    )


if __name__ == "__main__":
    main()
