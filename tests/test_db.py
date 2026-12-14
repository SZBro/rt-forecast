import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta, timezone

import pytest

from rt_forecast.db.db import get_connection, init_db, to_utc_iso

EXPECTED_TABLES = {
    "raw_fetches",
    "films",
    "film_genres",
    "people",
    "film_people",
    "markets",
    "kalshi_events",
    "price_snapshots",
    "reviews",
    "rt_snapshots",
    "rss_items",
    "rss_item_events",
    "rss_feed_state",
    "classifications",
    "predictions",
    "live_passes",
    "trades",
}


@pytest.fixture
def conn(tmp_path):
    c = get_connection(init_db(tmp_path / "rt.db"))
    yield c
    c.close()


def table_names(conn) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    return {r["name"] for r in rows}


def test_init_db_creates_every_table(conn):
    assert table_names(conn) == EXPECTED_TABLES


def test_init_db_is_safe_to_run_twice(tmp_path):
    path = tmp_path / "rt.db"
    init_db(path)
    init_db(path)
    with closing(get_connection(path)) as c:
        assert table_names(c) == EXPECTED_TABLES


def test_init_db_migrates_original_date_and_preserves_wide_release_date(tmp_path):
    path = tmp_path / "rt.db"
    init_db(path)
    with closing(get_connection(path)) as conn:
        conn.execute(
            "INSERT INTO films (title, release_date, wide_release_date, created_at) "
            "VALUES (?, ?, ?, ?)",
            ("Test Film", None, "2020-05-02", "2026-11-24T15:00:00Z"),
        )
        conn.execute("ALTER TABLE films RENAME COLUMN release_date TO original_release_date")
        conn.execute(
            "UPDATE films SET original_release_date = ? WHERE title = ?",
            ("2020-05-01", "Test Film"),
        )
        conn.commit()

    init_db(path)
    with closing(get_connection(path)) as conn:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(films)")}
        film = conn.execute("SELECT release_date, wide_release_date FROM films").fetchone()
        assert "release_date" in columns
        assert "original_release_date" not in columns
        assert "wide_release_date" in columns
        assert film["release_date"] == "2020-05-01"
        assert film["wide_release_date"] == "2020-05-02"


def test_init_db_preserves_both_release_date_columns_when_both_exist(tmp_path):
    path = tmp_path / "rt.db"
    init_db(path)
    with closing(get_connection(path)) as conn:
        conn.execute("ALTER TABLE films ADD COLUMN original_release_date TEXT")
        conn.executemany(
            "INSERT INTO films (title, release_date, original_release_date, created_at) "
            "VALUES (?, ?, ?, ?)",
            [
                ("Existing date wins", "2020-05-02", "2020-05-01", "2026-11-24T15:00:00Z"),
                ("Fill missing date", None, "2020-06-01", "2026-11-24T15:00:00Z"),
            ],
        )
        conn.commit()

    init_db(path)
    with closing(get_connection(path)) as conn:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(films)")}
        film = conn.execute(
            "SELECT release_date, original_release_date, wide_release_date "
            "FROM films WHERE title = 'Existing date wins'"
        ).fetchone()
        filled = conn.execute(
            "SELECT release_date, original_release_date "
            "FROM films WHERE title = 'Fill missing date'"
        ).fetchone()
        assert {"release_date", "original_release_date", "wide_release_date"} <= columns
        assert tuple(film) == ("2020-05-02", "2020-05-01", None)
        assert tuple(filled) == ("2020-06-01", "2020-06-01")


def test_bad_timestamp_format_is_rejected(conn):
    # '+00:00' is what datetime.isoformat() gives; the schema only takes 'Z'.
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO films (title, created_at) VALUES (?, ?)",
            ("Test", "2026-11-24T15:00:00+00:00"),
        )


def test_foreign_keys_are_enforced(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO film_genres (film_id, genre) VALUES (?, ?)", (999, "Drama"))


def test_to_utc_iso_converts_to_utc():
    eastern = timezone(timedelta(hours=-5))
    assert to_utc_iso(datetime(2026, 11, 30, 10, 0, tzinfo=eastern)) == "2026-11-30T15:00:00Z"
    assert to_utc_iso(datetime(2026, 11, 30, 15, 0, 0, 999, tzinfo=UTC)) == "2026-11-30T15:00:00Z"


def test_to_utc_iso_rejects_naive_datetime():
    with pytest.raises(ValueError):
        to_utc_iso(datetime(2026, 11, 30, 10, 0))


def insert_prediction(conn) -> int:
    ts = "2026-11-24T15:00:00Z"
    conn.execute(
        "INSERT INTO markets (ticker, event_ticker, series_ticker, first_seen_at, updated_at)"
        " VALUES ('KXRT-TEST-80', 'KXRT-TEST', 'KXRT', ?, ?)",
        (ts, ts),
    )
    cur = conn.execute(
        "INSERT INTO predictions (run_id, run_mode, ticker, as_of, model_version, prob_raw,"
        " created_at) VALUES ('test', 'live', 'KXRT-TEST-80', ?, 'v0', 0.6, ?)",
        (ts, ts),
    )
    return cur.lastrowid


def insert_trade(conn, prediction_id: int, trade_key: str, contracts: int, book_size: int):
    conn.execute(
        "INSERT INTO trades (prediction_id, ticker, side, action, contracts, book_size,"
        " limit_price, trade_key, status, placed_at)"
        " VALUES (?, 'KXRT-TEST-80', 'yes', 'buy', ?, ?, 0.5, ?, 'filled',"
        " '2026-11-24T15:00:00Z')",
        (prediction_id, contracts, book_size, trade_key),
    )


def test_trade_cannot_exceed_book_size(conn):
    pid = insert_prediction(conn)
    insert_trade(conn, pid, "t1", contracts=10, book_size=10)
    with pytest.raises(sqlite3.IntegrityError):
        insert_trade(conn, pid, "t2", contracts=11, book_size=10)


def test_duplicate_trade_key_is_rejected(conn):
    # A restart that repeats the same decision must not record a second trade.
    pid = insert_prediction(conn)
    insert_trade(conn, pid, "pred-1-yes-buy", contracts=5, book_size=10)
    with pytest.raises(sqlite3.IntegrityError):
        insert_trade(conn, pid, "pred-1-yes-buy", contracts=5, book_size=10)
