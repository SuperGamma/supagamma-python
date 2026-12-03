"""Run a prediction-market-backtesting experiment on SupaGamma data.

github.com/evan-kolberg/prediction-market-backtesting picks each replay's data by
``(platform, data_type, vendor)``. This script registers SupaGamma as a vendor and
runs the backtester's own EMA-crossover strategy on one Polymarket market.

From the backtester's checkout (after its ``make install``)::

    uv pip install supagamma pyarrow
    export SUPAGAMMA_API_KEY=sg_...
    uv run python /path/to/pm_backtesting_replay.py

Both downloads (the token's L2 snapshots and its on-chain fills) are metered:
they count toward your plan's monthly volume. Keep the first window short.

``register()`` runs at module level, not under ``if __name__ == "__main__"``, so
worker processes the backtester spawns (its optimizer, isolated replays) re-import
this file and register the vendor too.
"""

from __future__ import annotations

from decimal import Decimal

from prediction_market_extensions.backtesting._experiments import (
    build_replay_experiment,
    run_experiment,
)
from prediction_market_extensions.backtesting._prediction_market_backtest import (
    MarketReportConfig,
)
from prediction_market_extensions.backtesting._prediction_market_runner import (
    MarketDataConfig,
)
from prediction_market_extensions.backtesting._replay_specs import BookReplay

from supagamma.integrations import pm_backtesting

pm_backtesting.register()  # ("polymarket", "book", "supagamma"); key from SUPAGAMMA_API_KEY

# A market and window to replay. Replace with your own: any Polymarket slug that
# SupaGamma holds books for (client.markets.list(search=...) shows data_from/data_to).
MARKET_SLUG = "will-ludvig-aberg-win-the-2026-masters-tournament"
START = "2026-04-05T00:00:00Z"
END = "2026-04-05T06:00:00Z"


def main() -> None:
    run_experiment(
        build_replay_experiment(
            name="supagamma_book_ema_crossover",
            description="EMA crossover on one Polymarket market, SupaGamma L2 snapshots",
            data=MarketDataConfig(
                platform="polymarket",
                data_type="book",
                vendor="supagamma",
                # "book:tape" replays every price_change instead (venue-wide download:
                # read supagamma.integrations.nautilus.load_book_deltas first).
                sources=("book:snapshots", "trades:fills"),
            ),
            replays=(
                BookReplay(
                    market_slug=MARKET_SLUG,
                    token_index=0,
                    start_time=START,
                    end_time=END,
                    # Where Polymarket's API is unreachable, name the token instead:
                    # metadata={"condition_id": "0x...", "token_id": "...", "outcome": "Yes"},
                ),
            ),
            strategy_configs=[
                {
                    "strategy_path": "strategies:BookEMACrossoverStrategy",
                    "config_path": "strategies:BookEMACrossoverConfig",
                    "config": {
                        "trade_size": Decimal(5),
                        "fast_period": 16,
                        "slow_period": 64,
                        "entry_buffer": 0.0005,
                        "take_profit": 0.01,
                        "stop_loss": 0.01,
                    },
                }
            ],
            initial_cash=100.0,
            min_book_events=50,
            report=MarketReportConfig(
                count_key="book_events",
                count_label="Book Events",
                pnl_label="PnL (pUSD)",
            ),
            empty_message="SupaGamma returned no book data for this window.",
        )
    )


if __name__ == "__main__":
    main()
