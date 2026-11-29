"""Train / dev / test splits, by film and by time (CLAUDE.md rule 4).

Every script that trains, tunes or scores a model gets its films from here,
so the groups are the same everywhere.

    train   settles before DEV_START        the model learns from these
    dev     DEV_START  <= date < TEST_START  used to compare and tune models
    test    TEST_START <= date < TEST_END    scored ONCE, at the very end
    live    on or after TEST_END             the future: never in a backtest

Rules:
- By film, not by market. A film's threshold markets (above 60, above 70, ...)
  are nearly the same bet, so they always land in the same group.
- By time, never at random. Training on later films to predict earlier ones
  would be look-ahead, and it isn't how the live system is used.
- Fixed dates, not percentages. A film's group never changes when new films
  arrive; anything after TEST_END is "live", so the test set stays frozen.

Cutoffs (chosen 2026-11-29 from 95 settled KXRT films, Jan 26 to Nov 23 2026):
58 train / 20 dev / 17 test, about 60/20/20. Each cutoff is a Tuesday, because
Kalshi settles films on Mondays, often several at once; a cutoff on a Monday
could split films that settled together.

Films without Kalshi markets (e.g. the Kaggle reviews, up to about 2020) go
through split_of() too, using the date Kalshi would have settled them on (the
Monday after wide release). They are all older than DEV_START, so all train.
"""

from __future__ import annotations

import argparse
import re
import sqlite3
from contextlib import closing

from rt_forecast.db.db import get_connection, load_settings

DEV_START = "2026-08-18T00:00:00Z"
TEST_START = "2026-10-13T00:00:00Z"
TEST_END = "2026-11-24T00:00:00Z"

SPLITS = ("train", "dev", "test", "live")

# The one timestamp format the schema accepts. Plain string comparison sorts
# these correctly ("2026-08-17..." < "2026-08-18..."), but only if every date
# has exactly this shape, so split_of() checks it first.
_UTC_ISO = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")


def split_of(settle_date: str) -> str:
    """Which group a film belongs to, from the date it settles (UTC ISO text)."""
    if not isinstance(settle_date, str) or not _UTC_ISO.fullmatch(settle_date):
        raise ValueError(f"expected a UTC date like '2026-08-24T14:00:00Z', got {settle_date!r}")
    if settle_date < DEV_START:
        return "train"
    if settle_date < TEST_START:
        return "dev"
    if settle_date < TEST_END:
        return "test"
    return "live"


def event_splits(conn: sqlite3.Connection) -> dict[str, str]:
    """Every KXRT film (event ticker) and its group.

    A film's date is the latest *scheduled* settlement time (settles_at) of its
    markets: one date per film, so all its markets share a group. Scheduled,
    not actual (settled_at), because live films have it too, and a film's
    group shouldn't depend on Kalshi settling late.

    A film due before TEST_END with no settled result (voided by Kalshi, e.g.
    KXRT-SEND) has no answer to score against, so it is left out.
    """
    rows = conn.execute(
        """
        SELECT event_ticker,
               MAX(settles_at)           AS settles_at,
               COUNT(result)             AS n_results
        FROM markets
        WHERE settles_at IS NOT NULL
        GROUP BY event_ticker
        """
    ).fetchall()
    groups = {}
    for event, settles_at, n_results in rows:
        split = split_of(settles_at)
        if split != "live" and n_results == 0:
            continue  # voided: nothing to score against
        groups[event] = split
    return groups


def events_in(conn: sqlite3.Connection, split: str) -> list[str]:
    """The film (event) tickers in one group, sorted."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    return sorted(event for event, s in event_splits(conn).items() if s == split)


def main() -> None:
    """`uv run rt-splits`: how many films are in each group."""
    parser = argparse.ArgumentParser(description="Count KXRT films per split.")
    parser.add_argument("--list", action="store_true", help="also print each group's tickers")
    args = parser.parse_args()

    load_settings()
    with closing(get_connection()) as conn:
        groups = event_splits(conn)
    print(f"cutoffs: dev from {DEV_START}, test from {TEST_START}, live from {TEST_END}")
    for split in SPLITS:
        events = sorted(e for e, s in groups.items() if s == split)
        print(f"{split:5s} {len(events):4d}")
        if args.list:
            print("      " + " ".join(events))


if __name__ == "__main__":
    main()
