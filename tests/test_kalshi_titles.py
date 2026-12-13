"""Tests for extracting event-level titles from the public Kalshi API."""

from contextlib import closing

import httpx

from rt_forecast.collectors.kalshi import Event, KalshiClient
from rt_forecast.collectors.kalshi_titles import (
    TitleExtractor,
    _clean_title,
    _release_date,
    _title_odd_cases,
)
from rt_forecast.db.db import get_connection, init_db


def insert_market(conn, event_ticker, settles_at):
    conn.execute(
        """INSERT INTO markets
               (ticker, event_ticker, series_ticker, settles_at, first_seen_at, updated_at)
           VALUES (?, ?, 'KXRT', ?, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')""",
        (f"{event_ticker}-80", event_ticker, settles_at),
    )
    conn.commit()


def test_release_date_inferred_only_from_monday():
    assert _release_date("2026-09-21T14:00:00Z") == "2026-09-18"
    assert _release_date("2026-09-22T14:00:00Z") is None
    assert _release_date(None) is None


def test_title_odd_cases_identify_requested_patterns():
    assert _title_odd_cases("Scream 7: Year One (2028)") == [
        "title_has_colon",
        "title_contains_year",
        "numbered_or_sequel_title",
    ]
    assert _title_odd_cases("Dune") == []
    assert _title_odd_cases(None) == ["missing_clean_title"]


def test_clean_title_uses_subtitle_only_when_it_appears_in_event_title():
    event = Event(
        "KXRT-SEND",
        "KXRT",
        '"Send Help" Rotten Tomatoes score?',
        "Send Help",
        {},
    )
    assert _clean_title(event) == ("Send Help", False)

    event = Event(
        "KXRT-FILM",
        "KXRT",
        "Film (2026): Rotten Tomatoes score",
        "Film (2026)",
        {},
    )
    assert _clean_title(event) == ("Film (2026)", False)


def test_clean_title_fallback_strips_supported_rotten_tomatoes_suffixes():
    for event_title in (
        '"Send Help" Rotten Tomatoes score?',
        "Send Help: Rotten Tomatoes score",
        "Send Help · Rotten Tomatoes score",
        "Send Help | Rotten Tomatoes score?",
    ):
        event = Event("KXRT-SEND", "KXRT", event_title, "Outdated subtitle", {})
        assert _clean_title(event) == ("Send Help", True)


def test_extract_saves_clean_title_date_odd_cases_and_raw_response(tmp_path):
    db_path = init_db(tmp_path / "rt.db")
    with closing(get_connection(db_path)) as conn:
        insert_market(conn, "KXRT-TEST", "2026-09-21T14:00:00Z")
        response_body = {
            "event": {
                "event_ticker": "KXRT-TEST",
                "series_ticker": "KXRT",
                "title": "Scream 7: Year One (2028) · Rotten Tomatoes score",
                "sub_title": "Scream 7: Year One (2028)",
            }
        }

        def fake_api(request):
            assert request.url.path.endswith("/events/KXRT-TEST")
            return httpx.Response(200, json=response_body)

        with KalshiClient(
            tmp_path / "raw",
            transport=httpx.MockTransport(fake_api),
            min_interval_s=0,
            sleep=lambda _: None,
        ) as client:
            result = TitleExtractor(conn, client).extract()

        assert result.ok
        assert result.saved == 1
        assert result.odd_cases["KXRT-TEST"] == (
            "title_has_colon",
            "title_contains_year",
            "numbered_or_sequel_title",
        )
        row = conn.execute(
            "SELECT * FROM kalshi_events WHERE event_ticker = 'KXRT-TEST'"
        ).fetchone()
        assert row["clean_title"] == "Scream 7: Year One (2028)"
        assert row["release_date"] == "2026-09-18"
        assert row["release_date_method"] == "settles_at_minus_3_days"
        assert row["raw_fetch_id"] is not None
        fetch = conn.execute(
            "SELECT file_path FROM raw_fetches WHERE id = ?", (row["raw_fetch_id"],)
        ).fetchone()
        assert fetch["file_path"].startswith("kalshi/")


def test_duplicate_titles_are_flagged_on_both_events(tmp_path):
    db_path = init_db(tmp_path / "rt.db")
    with closing(get_connection(db_path)) as conn:
        insert_market(conn, "KXRT-DUN", "2026-09-22T14:00:00Z")
        insert_market(conn, "KXRT-DUNE", "2026-09-21T14:00:00Z")
        conn.execute(
            """INSERT INTO kalshi_events
                   (event_ticker, series_ticker, kalshi_title, clean_title, settles_at,
                    release_date, release_date_method, odd_cases, updated_at)
               VALUES ('KXRT-DUN', 'KXRT', ?, 'Dune: Part Three', ?, NULL, NULL, ?, ?)""",
            (
                '"Dune: Part Three" Rotten Tomatoes score?',
                "2026-09-22T14:00:00Z",
                '["title_has_colon", "settlement_not_monday"]',
                "2026-01-01T00:00:00Z",
            ),
        )
        conn.commit()

        def fake_api(request):
            ticker = request.url.path.rsplit("/", 1)[-1]
            assert ticker == "KXRT-DUNE"
            return httpx.Response(
                200,
                json={
                    "event": {
                        "event_ticker": "KXRT-DUNE",
                        "series_ticker": "KXRT",
                        "title": "Dune: Part Three: Rotten Tomatoes score",
                        "sub_title": "Dune: Part Three",
                    }
                },
            )

        with KalshiClient(
            tmp_path / "raw",
            transport=httpx.MockTransport(fake_api),
            min_interval_s=0,
            sleep=lambda _: None,
        ) as client:
            result = TitleExtractor(conn, client).extract({"KXRT-DUNE"})

        assert result.odd_cases["KXRT-DUN"] == (
            "title_has_colon",
            "settlement_not_monday",
            "duplicate_title",
        )
        assert result.odd_cases["KXRT-DUNE"] == ("title_has_colon", "duplicate_title")
        rows = conn.execute(
            "SELECT event_ticker, clean_title, odd_cases FROM kalshi_events ORDER BY event_ticker"
        ).fetchall()
        assert [row["clean_title"] for row in rows] == ["Dune: Part Three", "Dune: Part Three"]
        assert all("duplicate_title" in row["odd_cases"] for row in rows)


def test_non_monday_settlement_is_saved_without_release_date(tmp_path):
    db_path = init_db(tmp_path / "rt.db")
    with closing(get_connection(db_path)) as conn:
        insert_market(conn, "KXRT-ODD", "2026-09-22T14:00:00Z")

        def fake_api(_request):
            return httpx.Response(
                200,
                json={
                    "event": {
                        "event_ticker": "KXRT-ODD",
                        "series_ticker": "KXRT",
                        "title": "Odd Film · Rotten Tomatoes score",
                        "sub_title": "Odd Film",
                    }
                },
            )

        with KalshiClient(
            tmp_path / "raw",
            transport=httpx.MockTransport(fake_api),
            min_interval_s=0,
            sleep=lambda _: None,
        ) as client:
            result = TitleExtractor(conn, client).extract()

        row = conn.execute(
            "SELECT release_date, odd_cases FROM kalshi_events WHERE event_ticker = 'KXRT-ODD'"
        ).fetchone()
        assert result.ok
        assert row["release_date"] is None
        assert "settlement_not_monday" in row["odd_cases"]


def test_extract_reports_missing_backfill_data(tmp_path):
    db_path = init_db(tmp_path / "rt.db")
    with closing(get_connection(db_path)) as conn:
        with KalshiClient(
            tmp_path / "raw",
            transport=httpx.MockTransport(lambda _: httpx.Response(500)),
            min_interval_s=0,
            sleep=lambda _: None,
        ) as client:
            result = TitleExtractor(conn, client).extract()

    assert not result.ok
    assert "run rt-backfill-kalshi first" in result.errors[0]
