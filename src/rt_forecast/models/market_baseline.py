"""Market baseline: Kalshi's own price, read as a probability, scored on settled films.

Every model has to beat this. If our forecasts aren't better than the market's
price at the same moment, there's no edge to trade on.

    uv run rt-market-baseline              # dev films (default)
    uv run rt-market-baseline --split train

For each settled market and each horizon (7 days, 3 days, 24 hours before its
scheduled settlement), the forecast is the market's price at as_of:

- Only candles with ts <= as_of count. A candle's ts is the END of its hour
  (see kalshi_backfill), so its prices were known by then: no look-ahead.
- Never after close_at: once trading stops, the quotes mean nothing.
- Price = the bid/ask midpoint. If the spread is wider than MAX_SPREAD (an
  empty book shows bid 0 / ask 1, whose midpoint 0.50 means "no quotes", not
  "coin flip"), the last trade price is used instead.
- Kalshi sends no candle for an hour with no activity, so the latest candle
  can be old. Its age is kept, not hidden.
- A market with no candle yet at as_of (Kalshi often adds thresholds later) is
  skipped and counted, never filled in.

The outcome (result) is the answer, so only this scoring step reads it.
The test split is refused here: it is scored once, at the very end.
"""

from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from rt_forecast.db.db import get_connection, load_settings, to_utc_iso
from rt_forecast.evaluation import (
    bootstrap_ci,
    brier_score,
    calibration_table,
    log_loss,
    plot_calibration,
)
from rt_forecast.splits import events_in

HORIZONS_HOURS = (168, 72, 24)  # 7 days, 3 days, 24 hours before settlement
MAX_SPREAD = 0.20  # wider than this, the midpoint isn't a real price
CONTESTED = (0.05, 0.95)  # forecasts strictly inside this range are "contested"


@dataclass(frozen=True)
class Forecast:
    event: str
    ticker: str
    threshold: float
    as_of: str
    p: float  # the market's probability of YES at as_of
    y: int  # 1 if the market settled YES
    price_source: str  # "mid" or "last"
    age_hours: float  # how old the candle was at as_of


def _parse(ts: str) -> datetime:
    return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def price_at(conn: sqlite3.Connection, ticker: str, as_of: str) -> tuple[float, str, str] | None:
    """(probability, "mid" or "last", candle ts) from the latest candle at or before as_of."""
    row = conn.execute(
        """
        SELECT ts, yes_bid, yes_ask, last_price
        FROM price_snapshots
        WHERE ticker = ? AND source = 'candlestick' AND ts <= ?
        ORDER BY ts DESC
        LIMIT 1
        """,
        (ticker, as_of),
    ).fetchone()
    if row is None:
        return None
    ts, bid, ask, last = row
    if bid is not None and ask is not None and ask - bid <= MAX_SPREAD:
        return (bid + ask) / 2, "mid", ts
    if last is not None:
        return last, "last", ts
    return None


def market_forecasts(
    conn: sqlite3.Connection, events: list[str], hours_before: int
) -> tuple[list[Forecast], int]:
    """The market's forecast for every settled market of these films, and how many had no price."""
    if not events:
        return [], 0
    marks = ",".join("?" * len(events))
    markets = conn.execute(
        f"""
        SELECT ticker, event_ticker, threshold, settles_at, close_at, result
        FROM markets
        WHERE event_ticker IN ({marks}) AND result IS NOT NULL AND settles_at IS NOT NULL
        ORDER BY event_ticker, threshold
        """,
        events,
    ).fetchall()
    forecasts, missing = [], 0
    for ticker, event, threshold, settles_at, close_at, result in markets:
        as_of = to_utc_iso(_parse(settles_at) - timedelta(hours=hours_before))
        if close_at is not None:
            as_of = min(as_of, close_at)
        price = price_at(conn, ticker, as_of)
        if price is None:
            missing += 1
            continue
        p, source, ts = price
        age = (_parse(as_of) - _parse(ts)).total_seconds() / 3600
        forecasts.append(
            Forecast(event, ticker, threshold, as_of, p, int(result == "yes"), source, age)
        )
    return forecasts, missing


@dataclass(frozen=True)
class Summary:
    hours_before: int
    n_markets: int
    n_films: int
    n_missing: int
    brier: float
    brier_ci: tuple[float, float]
    log_loss: float
    log_loss_ci: tuple[float, float]
    n_contested: int
    brier_contested: float | None


def summarize(forecasts: list[Forecast], hours_before: int, n_missing: int) -> Summary:
    p = [f.p for f in forecasts]
    y = [f.y for f in forecasts]
    films = [f.event for f in forecasts]
    lo, hi = CONTESTED
    contested = [f for f in forecasts if lo < f.p < hi]
    return Summary(
        hours_before=hours_before,
        n_markets=len(forecasts),
        n_films=len(set(films)),
        n_missing=n_missing,
        brier=brier_score(p, y),
        brier_ci=bootstrap_ci(brier_score, p, y, films),
        log_loss=log_loss(p, y),
        log_loss_ci=bootstrap_ci(log_loss, p, y, films),
        n_contested=len(contested),
        brier_contested=(
            brier_score([f.p for f in contested], [f.y for f in contested]) if contested else None
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Kalshi's own prices as forecasts.")
    parser.add_argument("--split", choices=("train", "dev"), default="dev")
    parser.add_argument("--bins", type=int, default=10, help="calibration bins (default 10)")
    parser.add_argument(
        "--plot",
        nargs="?",
        const="",
        metavar="PATH",
        help="save a calibration plot (default: data/reports/market_calibration_<split>.png)",
    )
    args = parser.parse_args()

    load_settings()
    with closing(get_connection()) as conn:
        events = events_in(conn, args.split)
        results = [(h, *market_forecasts(conn, events, h)) for h in HORIZONS_HOURS]

    print(f"Market baseline on {args.split}: {len(events)} films")
    print("(lower is better; always saying 50% scores Brier 0.250, log loss 0.693)\n")
    print("before  markets films skipped  Brier [90% CI]         log loss [90% CI]      contested")
    for hours, forecasts, missing in results:
        s = summarize(forecasts, hours, missing)
        contested = f"{s.n_contested:3d}  Brier {s.brier_contested:.3f}" if s.n_contested else "-"
        print(
            f"{hours:4d}h  {s.n_markets:7d} {s.n_films:5d} {s.n_missing:7d}  "
            f"{s.brier:.3f} [{s.brier_ci[0]:.3f}, {s.brier_ci[1]:.3f}]  "
            f"{s.log_loss:.3f} [{s.log_loss_ci[0]:.3f}, {s.log_loss_ci[1]:.3f}]  {contested}"
        )

    hours, forecasts, _ = results[-1]
    stale = sum(f.age_hours > 24 for f in forecasts)
    print(f"\nAt {hours}h: {stale} of {len(forecasts)} prices were over 24 hours old.")
    print(f"\nCalibration at {hours}h before settlement:")
    print("forecast bin   markets  avg forecast  actually YES")
    for b in calibration_table([f.p for f in forecasts], [f.y for f in forecasts], args.bins):
        print(f"{b.lo:.1f} - {b.hi:.1f}   {b.n:7d}  {b.mean_forecast:12.2f}  {b.frac_yes:12.2f}")

    if args.plot is not None:
        path = args.plot or f"data/reports/market_calibration_{args.split}.png"
        series = {
            f"{h}h before": ([f.p for f in fc], [f.y for f in fc]) for h, fc, _ in results if fc
        }
        title = f"Kalshi price as a forecast: {args.split} films ({len(events)})"
        print(f"\nSaved calibration plot to {plot_calibration(series, path, title, args.bins)}")


if __name__ == "__main__":
    main()
