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
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from rt_forecast.db.db import get_connection, load_settings, to_utc_iso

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


def film_dates(conn: sqlite3.Connection) -> dict[str, str]:
    """Every KXRT film (event ticker) and the one date that decides its group.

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
    dates = {}
    for event, settles_at, n_results in rows:
        if split_of(settles_at) != "live" and n_results == 0:
            continue  # voided: nothing to score against
        dates[event] = settles_at
    return dates


def event_splits(conn: sqlite3.Connection) -> dict[str, str]:
    """Every KXRT film (event ticker) and its group (see film_dates for the rules)."""
    return {event: split_of(date) for event, date in film_dates(conn).items()}


def events_in(conn: sqlite3.Connection, split: str) -> list[str]:
    """The film (event) tickers in one group, sorted."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    return sorted(event for event, s in event_splits(conn).items() if s == split)


@dataclass(frozen=True)
class Fold:
    """One walk-forward round: learn from `train`, check on `validate`."""

    train: list[str]  # event tickers or stringified film IDs before validate_from
    validate: list[str]  # event tickers or stringified film IDs in this round's block
    validate_from: str  # first settlement date in the block
    validate_to: str  # last settlement date in the block


def walk_forward_folds(
    conn: sqlite3.Connection, n_folds: int = 4, min_train: int = 20
) -> list[Fold]:
    """Time-ordered rounds over train + dev films, for comparing and tuning models.

    One dev block covers one season (late summer), so a model tuned only on it
    might just be good at late-summer films. Walk-forward checks it on several
    later blocks instead, each time learning only from films that came before:

        round 1: learn from films 1..20     check on the next block
        round 2: learn from films 1..34     check on the next block
        ...                                  (the training set only grows)

    - Test films are never in any round: test is still scored once, at the end.
    - Blocks are cut between settlement dates, never inside one, so films that
      settled the same Monday stay together.
    - The first `min_train` films are only ever learned from, so no round
      trains on too few films. The rest of the dates are split into `n_folds`
      blocks with about the same number of settlement Mondays each.
    - Train and dev are frozen (fixed cutoffs, all settled), so the rounds are
      the same on every run.

    Average a model's scores across rounds to compare models; the spread
    between rounds shows how much results vary from season to season.
    """
    dates = {e: d for e, d in film_dates(conn).items() if split_of(d) in ("train", "dev")}
    return _walk_forward_from_dates(dates, n_folds, min_train)


def kaggle_settlement_at(release_date: str) -> str:
    """Settlement proxy for Kaggle films: Monday 10:00 ET after the release date.

    Kaggle has no wide-release date, so its original release date is the best
    available proxy. A Monday release settles the following Monday.
    """
    try:
        released = date.fromisoformat(release_date)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"expected a YYYY-MM-DD release date, got {release_date!r}") from exc
    if released.isoformat() != release_date:
        raise ValueError(f"expected a YYYY-MM-DD release date, got {release_date!r}")

    days_until_monday = (-released.weekday()) % 7 or 7
    monday = released + timedelta(days=days_until_monday)
    local_settlement = datetime.combine(monday, time(10), tzinfo=ZoneInfo("America/New_York"))
    return to_utc_iso(local_settlement.astimezone(UTC))


def kaggle_film_dates(conn: sqlite3.Connection) -> dict[str, str]:
    """Kaggle film IDs and their proxy settlement dates, when a label exists by then.

    Reviews have date-only publication timestamps, so reviews on settlement day
    are excluded rather than assuming they were known before 10:00 ET.
    """
    weekday = "CAST(strftime('%w', f.release_date) AS INTEGER)"
    days_until_monday = f"CASE WHEN {weekday} = 1 THEN 7 ELSE (8 - {weekday}) % 7 END"
    settlement_date = f"date(f.release_date, printf('+%d days', {days_until_monday}))"
    rows = conn.execute(
        f"""
        SELECT f.film_id, f.release_date
        FROM films AS f
        WHERE f.kaggle_id IS NOT NULL
          AND f.release_date IS NOT NULL
          AND EXISTS (
              SELECT 1
              FROM reviews AS r
              WHERE r.film_id = f.film_id
                AND r.source = 'kaggle'
                AND r.rt_label IN ('fresh', 'rotten')
                AND r.published_date < {settlement_date}
          )
        ORDER BY f.release_date, f.film_id
        """
    ).fetchall()
    return {str(film_id): kaggle_settlement_at(released) for film_id, released in rows}


def walk_forward_kaggle_folds(
    conn: sqlite3.Connection, n_folds: int = 4, min_train: int = 1000
) -> list[Fold]:
    """Chronological Kaggle folds using the original-release settlement proxy.

    Fold IDs are stringified ``film_id`` values. The test/live KXRT split
    remains untouched; this separate cohort exists because Kaggle rows are
    historical training examples, not KXRT events.
    """
    return _walk_forward_from_dates(kaggle_film_dates(conn), n_folds, min_train)


def _walk_forward_from_dates(dates: dict[str, str], n_folds: int, min_train: int) -> list[Fold]:
    if n_folds < 1 or min_train < 1:
        raise ValueError("n_folds and min_train must be at least 1")
    by_date: dict[str, list[str]] = {}
    for event, settle_date in dates.items():
        by_date.setdefault(settle_date, []).append(event)
    days = sorted(by_date)

    # The first day whose earlier films reach min_train starts the first block.
    seen, first = 0, None
    for i, day in enumerate(days):
        if seen >= min_train:
            first = i
            break
        seen += len(by_date[day])
    if first is None or len(days) - first < n_folds:
        raise ValueError(
            f"not enough films for {n_folds} folds after {min_train} training films "
            f"({len(dates)} films on {len(days)} dates)"
        )

    folds = []
    for block in _even_chunks(days[first:], n_folds):
        start = block[0]
        folds.append(
            Fold(
                train=sorted(e for e, d in dates.items() if d < start),
                validate=sorted(e for day in block for e in by_date[day]),
                validate_from=start,
                validate_to=block[-1],
            )
        )
    return folds


def _even_chunks(items: list[str], n: int) -> list[list[str]]:
    """Split items into n consecutive chunks whose sizes differ by at most one."""
    size, extra = divmod(len(items), n)
    chunks, start = [], 0
    for i in range(n):
        end = start + size + (1 if i < extra else 0)
        chunks.append(items[start:end])
        start = end
    return chunks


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
