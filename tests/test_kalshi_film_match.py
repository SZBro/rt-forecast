"""Tests for linking Kalshi events to the shared films catalog."""

from contextlib import closing

import pytest

from rt_forecast.collectors.kalshi_film_match import (
    _normalize_title,
    match_kalshi_films,
)
from rt_forecast.db.db import get_connection, init_db, utc_now_iso


def insert_film(conn, title, release_year):
    return conn.execute(
        """INSERT INTO films (title, release_year, created_at)
           VALUES (?, ?, ?)""",
        (title, release_year, utc_now_iso()),
    ).lastrowid


def insert_event(conn, ticker, title, release_date):
    conn.execute(
        """INSERT INTO kalshi_events
               (event_ticker, series_ticker, clean_title, release_date, odd_cases, updated_at)
           VALUES (?, 'KXRT', ?, ?, '[]', ?)""",
        (ticker, title, release_date, utc_now_iso()),
    )
    conn.execute(
        """INSERT INTO markets
               (ticker, event_ticker, series_ticker, first_seen_at, updated_at)
           VALUES (?, ?, 'KXRT', ?, ?)""",
        (f"{ticker}-80", ticker, utc_now_iso(), utc_now_iso()),
    )


def test_normalize_title_handles_colons_years_and_sequel_forms():
    assert _normalize_title("Dune: Part III (2026)") == "dune part 3"
    assert _normalize_title("Dune Part Three") == "dune part 3"
    assert _normalize_title("You, Me & Tuscany") == "you me and tuscany"
    assert _normalize_title("The Strangers � Chapter 3") == "the strangers chapter 3"
    assert _normalize_title("Scream 7") != _normalize_title("Scream")


def test_matching_uses_title_and_nearby_year_and_updates_all_market_rows(tmp_path):
    db_path = init_db(tmp_path / "rt.db")
    with closing(get_connection(db_path)) as conn:
        wrong_year_id = insert_film(conn, "Dune Part 3", 1984)
        expected_id = insert_film(conn, "Dune: Part III", 2025)
        insert_event(conn, "KXRT-DUNE", "Dune: Part Three (2026)", "2026-12-18")
        conn.execute(
            """INSERT INTO markets
                   (ticker, event_ticker, series_ticker, first_seen_at, updated_at)
               VALUES ('KXRT-DUNE-85', 'KXRT-DUNE', 'KXRT', ?, ?)""",
            (utc_now_iso(), utc_now_iso()),
        )
        conn.commit()

        result = match_kalshi_films(conn)

        assert [(match.film_id, match.film_title) for match in result.matched] == [
            (expected_id, "Dune: Part III")
        ]
        assert wrong_year_id != expected_id
        assert result.unmatched == []
        linked_ids = {
            row["film_id"]
            for row in conn.execute("SELECT film_id FROM markets WHERE event_ticker = 'KXRT-DUNE'")
        }
        assert linked_ids == {expected_id}


def test_manual_title_alias_matches_mandalorian_and_grogu(tmp_path):
    db_path = init_db(tmp_path / "rt.db")
    with closing(get_connection(db_path)) as conn:
        expected_id = insert_film(conn, "The Mandalorian and Grogu", 2026)
        insert_event(
            conn,
            "KXRT-STA",
            "Star Wars: The Mandalorian and Grogu",
            "2026-05-22",
        )

        result = match_kalshi_films(conn)

        assert [(match.film_id, match.film_title) for match in result.matched] == [
            (expected_id, "The Mandalorian and Grogu")
        ]
        assert result.unmatched == []
        assert (
            conn.execute("SELECT film_id FROM markets WHERE event_ticker = 'KXRT-STA'").fetchone()[
                "film_id"
            ]
            == expected_id
        )


def test_matching_rejects_old_same_title_and_preserves_sequel_number(tmp_path):
    db_path = init_db(tmp_path / "rt.db")
    with closing(get_connection(db_path)) as conn:
        insert_film(conn, "Mortal Kombat", 1995)
        insert_film(conn, "Mortal Kombat II", 1997)
        insert_film(conn, "Scream 4", 2011)
        insert_event(conn, "KXRT-MK", "Mortal Kombat II", "2026-05-08")
        insert_event(conn, "KXRT-SCREAM", "Scream 7", "2026-02-27")
        conn.commit()

        result = match_kalshi_films(conn)

        assert result.matched == []
        assert [(item.event_ticker, item.reason) for item in result.unmatched] == [
            ("KXRT-MK", "title match exists, but no film is within one release year"),
            ("KXRT-SCREAM", "no normalized title match"),
        ]
        linked_count = conn.execute(
            "SELECT COUNT(*) FROM markets WHERE film_id IS NOT NULL"
        ).fetchone()[0]
        assert linked_count == 0


def test_matching_leaves_same_year_ambiguity_unlinked(tmp_path):
    db_path = init_db(tmp_path / "rt.db")
    with closing(get_connection(db_path)) as conn:
        insert_film(conn, "The Bride", 2026)
        insert_film(conn, "The Bride!", 2026)
        insert_event(conn, "KXRT-BRIDE", "The Bride!", "2026-03-06")
        conn.commit()

        result = match_kalshi_films(conn)

        assert result.matched == []
        assert result.unmatched[0].reason == "multiple films match the title and release year"


def test_matching_refuses_conflicting_existing_link_without_partial_updates(tmp_path):
    db_path = init_db(tmp_path / "rt.db")
    with closing(get_connection(db_path)) as conn:
        expected_id = insert_film(conn, "New Film", 2026)
        existing_id = insert_film(conn, "Different Film", 2026)
        insert_event(conn, "KXRT-A", "New Film", "2026-01-02")
        insert_event(conn, "KXRT-B", "New Film", "2026-01-02")
        conn.execute(
            """INSERT INTO markets
                   (ticker, event_ticker, series_ticker, film_id, first_seen_at, updated_at)
               VALUES ('KXRT-B-85', 'KXRT-B', 'KXRT', ?, ?, ?)""",
            (existing_id, utc_now_iso(), utc_now_iso()),
        )
        conn.commit()

        with pytest.raises(ValueError, match="refusing to replace"):
            match_kalshi_films(conn)

        linked_ids = {
            row["film_id"]
            for row in conn.execute("SELECT film_id FROM markets WHERE event_ticker = 'KXRT-A'")
        }
        assert linked_ids == {None}
        assert expected_id != existing_id
