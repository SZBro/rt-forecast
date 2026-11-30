"""Tests for the train/dev/test splits. The database is temporary."""

from contextlib import closing
from datetime import date, timedelta

import pytest

from rt_forecast.db.db import get_connection, init_db
from rt_forecast.splits import (
    DEV_START,
    SPLITS,
    TEST_END,
    TEST_START,
    event_splits,
    events_in,
    film_dates,
    split_of,
    walk_forward_folds,
)

NOW = "2026-11-29T00:00:00Z"


@pytest.fixture
def conn(tmp_path):
    with closing(get_connection(init_db(tmp_path / "rt.db"))) as conn:
        yield conn


def add_market(conn, ticker, settles_at, result="yes"):
    """One market row with just the columns the splits read."""
    conn.execute(
        """
        INSERT INTO markets (ticker, event_ticker, series_ticker, settles_at, result,
                             first_seen_at, updated_at)
        VALUES (?, ?, 'KXRT', ?, ?, ?, ?)
        """,
        (ticker, ticker.rsplit("-", 1)[0], settles_at, result, NOW, NOW),
    )


# --- split_of: one date at a time ------------------------------------------


def test_cutoffs_are_in_order():
    assert DEV_START < TEST_START < TEST_END


@pytest.mark.parametrize(
    ("date", "expected"),
    [
        ("2026-01-26T15:00:00Z", "train"),  # first KXRT film
        ("2026-08-17T23:59:59Z", "train"),  # last second before dev
        (DEV_START, "dev"),  # each group includes its start date...
        ("2026-10-12T23:59:59Z", "dev"),  # ...but not its end date
        (TEST_START, "test"),
        ("2026-11-23T15:00:00Z", "test"),  # last settled film so far
        (TEST_END, "live"),
        ("2026-12-28T15:00:00Z", "live"),
        ("2015-06-01T00:00:00Z", "train"),  # an old Kaggle film
    ],
)
def test_split_of_boundaries(date, expected):
    assert split_of(date) == expected


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "",
        "2026-8-24T14:00:00Z",  # no leading zero: sorts wrong as text
        "2026-08-24",  # date only
        "2026-08-24 14:00:00",  # space instead of T, no Z
        "2026-08-24T14:00:00+00:00",  # UTC, but not the schema's format
    ],
)
def test_split_of_rejects_other_formats(bad):
    # String comparison is only correct for the exact schema format, so anything
    # else must fail loudly instead of quietly landing in the wrong group.
    with pytest.raises(ValueError):
        split_of(bad)


# --- event_splits / events_in: films from the database ---------------------


def test_hand_picked_films_land_where_expected(conn):
    add_market(conn, "KXRT-BRIN-80", "2026-08-17T14:00:00Z")  # Monday before dev
    add_market(conn, "KXRT-INS-70", "2026-08-24T14:00:00Z")  # first Monday of dev
    add_market(conn, "KXRT-SOC-60", "2026-10-12T14:00:00Z")  # last Monday of dev
    add_market(conn, "KXRT-SENS-50", "2026-10-19T14:00:00Z")  # first Monday of test
    add_market(conn, "KXRT-FOC-20", "2026-11-30T15:00:00Z", result=None)  # not settled
    assert event_splits(conn) == {
        "KXRT-BRIN": "train",
        "KXRT-INS": "dev",
        "KXRT-SOC": "dev",
        "KXRT-SENS": "test",
        "KXRT-FOC": "live",
    }


def test_all_markets_of_a_film_share_one_group(conn):
    # Real case: one KXRT-INS market was scheduled a day before the other 11.
    # Even across a cutoff, the film's latest date decides for all its markets.
    add_market(conn, "KXRT-ODD-60", "2026-08-17T14:00:00Z")
    add_market(conn, "KXRT-ODD-70", "2026-08-18T14:00:00Z")
    add_market(conn, "KXRT-ODD-80", "2026-08-18T14:00:00Z", result="no")
    assert event_splits(conn) == {"KXRT-ODD": "dev"}


def test_voided_film_is_left_out(conn):
    # KXRT-SEND: due 2026-02-02, closed, but Kalshi never posted a result.
    add_market(conn, "KXRT-SEND-45", "2026-02-02T15:00:00Z", result=None)
    add_market(conn, "KXRT-SEND-60", "2026-02-02T15:00:00Z", result=None)
    add_market(conn, "KXRT-OK-60", "2026-02-02T15:00:00Z")
    assert event_splits(conn) == {"KXRT-OK": "train"}


def test_groups_never_overlap_and_stay_in_time_order(conn):
    mondays = ["2026-03-02", "2026-08-10", "2026-08-24", "2026-09-28", "2026-10-19", "2026-11-23"]
    for i, day in enumerate(mondays):
        add_market(conn, f"KXRT-F{i}-50", f"{day}T15:00:00Z")
    add_market(conn, "KXRT-F6-50", "2026-12-07T15:00:00Z", result=None)  # not settled yet
    groups = {split: events_in(conn, split) for split in SPLITS}

    every_film = [e for events in groups.values() for e in events]
    assert len(every_film) == len(set(every_film)) == 7  # each film exactly once

    query = "SELECT event_ticker, MAX(settles_at) FROM markets GROUP BY event_ticker"
    dates = dict(conn.execute(query).fetchall())
    for earlier, later in [("train", "dev"), ("dev", "test"), ("test", "live")]:
        assert max(dates[e] for e in groups[earlier]) < min(dates[e] for e in groups[later])


def test_events_in_rejects_unknown_split(conn):
    with pytest.raises(ValueError):
        events_in(conn, "validation")


# --- walk_forward_folds: time-ordered rounds over train + dev --------------


def add_history(conn):
    """Films on 20 Mondays from 2026-03-02 (1 to 3 films each), plus test and live films."""
    day = date(2026, 3, 2)
    for week in range(20):
        for film in range(week % 3 + 1):
            add_market(conn, f"KXRT-W{week}F{film}-50", f"{day.isoformat()}T15:00:00Z")
        day += timedelta(weeks=1)
    add_market(conn, "KXRT-TEST-50", "2026-10-19T15:00:00Z")
    add_market(conn, "KXRT-LIVE-50", "2026-12-07T15:00:00Z", result=None)


def test_folds_only_learn_from_the_past(conn):
    add_history(conn)
    dates = film_dates(conn)
    for fold in walk_forward_folds(conn, n_folds=4, min_train=10):
        assert max(dates[e] for e in fold.train) < min(dates[e] for e in fold.validate)
        assert all(dates[e] < fold.validate_from for e in fold.train)


def test_folds_cover_each_later_film_once_in_order(conn):
    add_history(conn)
    folds = walk_forward_folds(conn, n_folds=4, min_train=10)
    assert len(folds) == 4
    validated = [e for fold in folds for e in fold.validate]
    assert len(validated) == len(set(validated))  # no film checked twice
    assert set(validated) | set(folds[0].train) == set(
        events_in(conn, "train") + events_in(conn, "dev")
    )
    starts = [fold.validate_from for fold in folds]
    assert starts == sorted(starts)
    sizes = [len(fold.train) for fold in folds]
    assert sizes == sorted(sizes) and sizes[0] >= 10  # training set only grows


def test_folds_never_touch_test_or_live(conn):
    add_history(conn)
    for fold in walk_forward_folds(conn, n_folds=4, min_train=10):
        assert "KXRT-TEST" not in fold.train + fold.validate
        assert "KXRT-LIVE" not in fold.train + fold.validate


def test_films_from_the_same_monday_stay_together(conn):
    add_history(conn)
    dates = film_dates(conn)
    for fold in walk_forward_folds(conn, n_folds=4, min_train=10):
        same_days = {e for e, d in dates.items() if fold.validate_from <= d <= fold.validate_to}
        assert set(fold.validate) == same_days - {"KXRT-TEST", "KXRT-LIVE"}


def test_too_few_films_is_an_error(conn):
    add_history(conn)
    with pytest.raises(ValueError):
        walk_forward_folds(conn, n_folds=4, min_train=1000)
    with pytest.raises(ValueError):
        walk_forward_folds(conn, n_folds=0)
