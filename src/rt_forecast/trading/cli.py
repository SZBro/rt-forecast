"""Prove the trader's mechanics on past prices, before any model exists.

    uv run rt-sim-trade                          # dev films, p = market price + 0.10
    uv run rt-sim-trade --offset -0.10           # p below the market: buys NO
    uv run rt-sim-trade --constant 0.5           # p = 0.5 everywhere
    uv run rt-sim-trade --split train --assume-depth 10

The probability is a PLACEHOLDER, not a forecast: the market's own price at
as_of (midpoint, or last trade if the spread is wide: market_baseline.price_at)
plus a fixed offset, or a constant. It has no skill, so expect to lose roughly
the spread plus fees. The point is to check fills, fees, sizing, caps, the
stale check and restarts on real prices, then score P&L on settled results.

Each market is visited at 7 days, 3 days and 24 hours before its scheduled
settlement, all films together in time order, so cash spent on one film comes
back only after that film settles.

Hourly candles have no order-book sizes, so --assume-depth sets how many
contracts the book is assumed to hold (default 25). That is an assumption, not
data; the live collector records the real sizes.

The run_id is built from the arguments, so running the same command twice
records nothing new (every decision comes back 'duplicate'). The test split
is refused: it is touched once, at the end.
"""

from __future__ import annotations

import argparse
import hashlib
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import timedelta

from rt_forecast.db.db import get_connection, init_db, load_settings, to_utc_iso
from rt_forecast.models.market_baseline import HORIZONS_HOURS, price_at
from rt_forecast.splits import events_in
from rt_forecast.trading.rules import TraderConfig
from rt_forecast.trading.sim import OUTCOMES, SimTrader, _parse


def placeholder_prob(market_p: float, offset: float, constant: float | None) -> float:
    """The stand-in probability, kept away from 0 and 1."""
    p = constant if constant is not None else market_p + offset
    return min(0.99, max(0.01, p))


def decision_points(
    conn: sqlite3.Connection, events: list[str], hours: tuple[int, ...]
) -> list[tuple[str, str]]:
    """(as_of, ticker) for every market of these films at each horizon, in time order."""
    if not events:
        return []
    marks = ",".join("?" * len(events))
    rows = conn.execute(
        f"SELECT ticker, settles_at FROM markets "
        f"WHERE event_ticker IN ({marks}) AND settles_at IS NOT NULL",
        events,
    ).fetchall()
    points = [
        (to_utc_iso(_parse(settles_at) - timedelta(hours=h)), ticker)
        for ticker, settles_at in rows
        for h in hours
    ]
    return sorted(points)


def report(conn: sqlite3.Connection, run_id: str, bankroll: float) -> None:
    """Trades, fees and P&L against settled results. Evaluation: may read `result`."""
    rows = conn.execute(
        """
        SELECT t.side, t.contracts, t.fill_price, t.fee, t.status, m.result
        FROM trades t
        JOIN predictions p ON p.id = t.prediction_id
        JOIN markets m ON m.ticker = t.ticker
        WHERE p.run_id = ?
        """,
        (run_id,),
    ).fetchall()
    settled = [r for r in rows if r["result"] is not None]
    cost = sum(r["contracts"] * r["fill_price"] for r in settled)
    fees = sum(r["fee"] for r in settled)
    payout = sum(r["contracts"] for r in settled if r["result"] == r["side"])
    wins = sum(r["result"] == r["side"] for r in settled)
    pnl = payout - cost - fees
    print(f"\nTrades: {len(rows)} ({len(settled)} settled, {len(rows) - len(settled)} not)")
    for side in ("yes", "no"):
        n = sum(r["side"] == side for r in rows)
        print(f"  buy {side.upper():3s} {n:5d}")
    partial = sum(r["status"] == "partial" for r in rows)
    print(f"  partial fills (book smaller than wanted): {partial}")
    if not settled:
        return
    contracts = sum(r["contracts"] for r in settled)
    print(f"Contracts {contracts:.0f}, won {wins} of {len(settled)} trades")
    print(f"Cost ${cost:,.2f} + fees ${fees:,.2f} -> payout ${payout:,.2f}")
    print(f"P&L ${pnl:,.2f} ({pnl / (cost + fees):+.1%} on money spent)")
    print(f"Bankroll ${bankroll:,.2f} -> ${bankroll + pnl:,.2f} (settled trades only)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Simulated trader on past prices (no model).")
    parser.add_argument("--split", choices=("train", "dev"), default="dev")
    parser.add_argument("--offset", type=float, default=0.10, help="p = market price + offset")
    parser.add_argument("--constant", type=float, help="p = this everywhere (ignores --offset)")
    parser.add_argument("--hours", type=int, nargs="+", default=list(HORIZONS_HOURS))
    parser.add_argument("--assume-depth", type=float, default=25.0)
    parser.add_argument("--max-age-hours", type=float, default=6.0, help="stale after this")
    parser.add_argument("--bankroll", type=float, default=1000.0)
    parser.add_argument("--margin", type=float, default=0.03)
    parser.add_argument("--run-id", help="default: built from the arguments")
    args = parser.parse_args(argv)

    cfg = TraderConfig(
        bankroll=args.bankroll,
        margin=args.margin,
        max_quote_age=timedelta(hours=args.max_age_hours),
        assumed_depth=args.assume_depth,
    )
    prob_spec = f"const{args.constant}" if args.constant is not None else f"mid{args.offset:+}"
    model_version = f"placeholder-{prob_spec}"
    fingerprint = hashlib.sha256(repr((vars(args), cfg)).encode()).hexdigest()[:8]
    run_id = args.run_id or f"sim-{args.split}-{prob_spec}-{fingerprint}"

    load_settings()
    # init_db() adds columns newer code writes (e.g. predictions.calibrator_version)
    # to an older database, so the trader's inserts don't fail on it.
    with closing(get_connection(init_db())) as conn:
        events = events_in(conn, args.split)
        trader = SimTrader(conn, cfg, run_id, model_version, run_mode="backtest")
        outcomes: Counter[str] = Counter()
        for as_of, ticker in decision_points(conn, events, tuple(args.hours)):
            price = price_at(conn, ticker, as_of)
            if price is None:
                outcomes["no_price"] += 1  # no placeholder without a market price
                continue
            p = placeholder_prob(price[0], args.offset, args.constant)
            outcomes[trader.step(ticker, as_of, p).outcome] += 1

        print(f"Simulated trader on {args.split}: {len(events)} films, run_id {run_id}")
        print(f"Placeholder p = {prob_spec}; assumed depth {args.assume_depth:g} contracts")
        print("Decisions: " + ", ".join(f"{k} {outcomes[k]}" for k in (*OUTCOMES, "no_price")))
        report(conn, run_id, args.bankroll)


if __name__ == "__main__":
    main()
