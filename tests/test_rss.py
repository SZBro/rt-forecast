"""Tests for the critic RSS collector. HTTP is mocked; feeds are saved sample XML."""

import gzip
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from rt_forecast.collectors import kalshi_live, rss
from rt_forecast.collectors.kalshi_live import PassResult
from rt_forecast.collectors.rss import (
    Event,
    Feed,
    FeedFetcher,
    RssCollector,
    canonical_url,
    match_events,
    normalize,
    parse_feed,
)
from rt_forecast.db.db import get_connection, init_db

FIXTURES = Path(__file__).parent / "fixtures" / "rss"
SLASHFILM_XML = (FIXTURES / "slashfilm.xml").read_bytes()
NPR_XML = (FIXTURES / "npr.xml").read_bytes()

SLASHFILM = Feed("slashfilm", "/Film", "https://www.slashfilm.example/feed/", "terms")
NPR = Feed("npr", "NPR", "https://feeds.npr.example/movies.xml", "terms")
FEEDS = (SLASHFILM, NPR)

# event_ticker -> (Kalshi market title, close_at)
EVENTS = {
    "KXRT-VIO": ("Violent Night 2 Rotten Tomatoes score?", "2026-12-07T15:00:00Z"),
    "KXRT-OLDV": ("Violent Night 2 Rotten Tomatoes score?", "2024-12-01T15:00:00Z"),
    "KXRT-FOC": ("Focker-In-Law Rotten Tomatoes score?", "2026-11-30T15:00:00Z"),
    "KXRT-DUNE": ("Dune: Part Three Rotten Tomatoes score?", "2026-12-21T15:00:00Z"),
    "KXRT-DUN": ("Dune Rotten Tomatoes score?", "2026-12-18T15:00:00Z"),
    "KXRT-IPL": ("I Play Rocky Rotten Tomatoes score?", "2026-11-23T15:00:00Z"),
    "KXRT-ELS": ("Elsinore Rotten Tomatoes score?", "2026-11-30T15:00:00Z"),
}


def add_market(conn, event_ticker, title, close_at):
    conn.execute(
        """INSERT INTO markets (ticker, event_ticker, series_ticker, kalshi_title, close_at,
                                first_seen_at, updated_at)
           VALUES (?, ?, 'KXRT', ?, ?, '2026-11-01T00:00:00Z', '2026-11-01T00:00:00Z')""",
        (f"{event_ticker}-80", event_ticker, title, close_at),
    )
    conn.commit()


@pytest.fixture
def db_path(tmp_path):
    path = init_db(tmp_path / "rt.db")
    with closing(get_connection(path)) as conn:
        for ticker, (title, close_at) in EVENTS.items():
            add_market(conn, ticker, title, close_at)
    return path


class FakeSites:
    """Serves each feed URL from a queue of responses; records request headers."""

    def __init__(self, responses):
        self.responses = {url: list(r) for url, r in responses.items()}
        self.requests: list[httpx.Request] = []

    def __call__(self, request):
        self.requests.append(request)
        queue = self.responses[str(request.url)]
        resp = queue.pop(0) if len(queue) > 1 else queue[0]
        return resp() if callable(resp) else resp


def xml(body, etag=None):
    headers = {"Content-Type": "application/rss+xml"}
    if etag:
        headers["ETag"] = etag
    return httpx.Response(200, content=body, headers=headers)


def run(db_path, tmp_path, sites, feeds=FEEDS):
    return rss.collect_once(
        db_path,
        tmp_path / "raw",
        feeds=feeds,
        transport=httpx.MockTransport(sites),
        sleep=lambda s: None,
    )


# -- parsing ----------------------------------------------------------------


def test_parse_feed_fields():
    items = parse_feed(SLASHFILM_XML)
    assert len(items) == 4  # the item without a link is skipped
    first = items[0]
    assert first.url == "https://www.slashfilm.example/1001/violent-night-2-review/"  # utm_ dropped
    assert first.headline == "Violent Night 2 Review: A Test Headline About Santa"
    assert first.author == "Test Critic"  # from 'staff@... (Test Critic)'
    assert first.published_at == "2026-12-03T12:16:04Z"  # -0500 converted to UTC
    assert first.summary == "A short & made-up summary of the review."  # HTML stripped
    assert first.categories == ("Movie News", "Movie Reviews")
    assert first.is_review


def test_is_review_heuristic():
    by_url = {i.url.rsplit("/", 2)[-2]: i for i in parse_feed(SLASHFILM_XML)}
    assert not by_url["some-show-season-2-review"].is_review  # tagged TV
    npr = parse_feed(NPR_XML)
    assert npr[0].is_review  # 'review' only in the URL slug
    assert not npr[1].is_review  # roundup: no 'review' anywhere
    assert npr[0].author == "Test Reviewer"  # dc:creator


def test_parse_feed_rejects_non_feed():
    with pytest.raises(ValueError):
        parse_feed(b"<html><body>Access denied</body></html")


def test_canonical_url_keeps_real_params():
    assert (
        canonical_url("https://x.example/a?id=5&utm_source=rss#top") == "https://x.example/a?id=5"
    )


# -- matching ----------------------------------------------------------------


def event(ticker, title, close="2026-12-07T15:00:00Z"):
    when = datetime.strptime(close, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    return Event(ticker, title, normalize(title), when)


def test_normalize():
    assert normalize("Focker-In-Law") == normalize("Focker In-Law") == "focker in law"
    assert normalize("Amélie & Co.") == "amelie and co"


def test_match_whole_words_and_window():
    events = [
        event("A", "Violent Night 2"),
        event("OLD", "Violent Night 2", "2024-12-01T15:00:00Z"),
    ]
    assert match_events(
        "Violent Night 2 Review: fun", "https://x/y", "2026-12-03T12:00:00Z", events
    ) == ["A"]
    # 'Violent Night 23' is a different title
    assert (
        match_events("Violent Night 23 Review", "https://x/y", "2026-12-03T12:00:00Z", events) == []
    )


def test_match_prefers_longer_title():
    events = [event("DUNE", "Dune: Part Three"), event("DUN", "Dune")]
    got = match_events("'Dune: Part Three' review", "https://x/y", "2026-12-10T00:00:00Z", events)
    assert got == ["DUNE"]


def test_match_two_films_in_one_review():
    events = [event("IPL", "I Play Rocky"), event("ELS", "Elsinore")]
    got = match_events(
        "‘I Play Rocky’ and ‘Elsinore’ miss",
        "https://x/elsinore-i-play-rocky-review",
        "2026-11-18T17:00:00Z",
        events,
    )
    assert got == ["ELS", "IPL"]


def test_leading_article_is_optional(db_path):
    with closing(get_connection(db_path)) as conn:
        add_market(
            conn,
            "KXRT-HUN",
            "The Hunger Games: Sunrise on the Reaping Rotten Tomatoes score?",
            "2026-11-23T15:00:00Z",
        )
        events = rss.load_events(conn)
    url = "https://x/2026/11/20/nx-9/hunger-games-sunrise-on-the-reaping"
    assert match_events("A sunset for the franchise", url, "2026-11-20T16:00:00Z", events) == [
        "KXRT-HUN"
    ]


def test_short_title_needs_quotes_or_lead():
    events = [event("HIM", "Him")]
    when = "2026-12-03T12:00:00Z"
    assert match_events("Him review: scary", "https://x/y", when, events) == ["HIM"]
    assert match_events("‘Him’ is a scary review", "https://x/y", when, events) == ["HIM"]
    assert match_events("Why I root for him: a review", "https://x/y", when, events) == []


def test_short_title_with_leading_article_matches_when_it_leads():
    # load_events strips "The" from the event, so the headline's article must not block it.
    events = [Event("RING", "The Ring", "ring", datetime(2026, 12, 7, 15, tzinfo=UTC))]
    when = "2026-12-03T12:00:00Z"
    assert match_events("The Ring Review: still scary", "https://x/y", when, events) == ["RING"]
    assert match_events("Ring review: still scary", "https://x/y", when, events) == ["RING"]
    assert match_events("Lord of the ring review", "https://x/y", when, events) == []


# -- collector ----------------------------------------------------------------


def test_pass_stores_items_raw_files_and_matches(db_path, tmp_path):
    sites = FakeSites({SLASHFILM.url: [xml(SLASHFILM_XML, etag='"v1"')], NPR.url: [xml(NPR_XML)]})
    result = run(db_path, tmp_path, sites)

    assert result.ok
    sf, npr = result.feeds
    assert (sf.items, sf.new, sf.new_reviews, sf.new_matched) == (4, 4, 3, 3)
    assert (npr.items, npr.new, npr.new_reviews, npr.new_matched) == (3, 3, 2, 1)

    with closing(get_connection(db_path)) as conn:
        links = conn.execute(
            """SELECT i.headline, e.event_ticker FROM rss_item_events e
               JOIN rss_items i ON i.id = e.item_id ORDER BY e.event_ticker"""
        ).fetchall()
        assert [r["event_ticker"] for r in links] == [
            "KXRT-DUNE",
            "KXRT-ELS",
            "KXRT-FOC",
            "KXRT-IPL",
            "KXRT-VIO",
        ]  # not KXRT-OLDV (too old) or KXRT-DUN (shorter title)

        fetches = conn.execute("SELECT * FROM raw_fetches WHERE source = 'rss'").fetchall()
        assert len(fetches) == 2
        raw = tmp_path / "raw" / fetches[0]["file_path"]
        assert gzip.decompress(raw.read_bytes()) == SLASHFILM_XML  # saved before parsing

        row = conn.execute("SELECT * FROM rss_items WHERE feed = 'slashfilm' LIMIT 1").fetchone()
        assert row["first_seen_at"].endswith("Z") and row["raw_fetch_id"] == fetches[0]["id"]


def test_rerun_adds_nothing_and_uses_conditional_get(db_path, tmp_path):
    sites = FakeSites({SLASHFILM.url: [xml(SLASHFILM_XML, etag='"v1"')], NPR.url: [xml(NPR_XML)]})
    run(db_path, tmp_path, sites)

    # Second pass: /Film answers 304 to our If-None-Match; NPR has no ETag and resends.
    sites.responses[SLASHFILM.url] = [httpx.Response(304)]
    result = run(db_path, tmp_path, sites)

    sf, npr = result.feeds
    assert sf.status == "not modified" and sf.new == 0
    assert npr.status == "new data" and npr.items == 3 and npr.new == 0  # UNIQUE url
    assert sites.requests[-2].headers["If-None-Match"] == '"v1"'
    with closing(get_connection(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM rss_items").fetchone()[0] == 7
        assert conn.execute("SELECT COUNT(*) FROM rss_item_events").fetchone()[0] == 5
        # 304 stores no file; NPR's two 200s are both kept (never overwrite data)
        assert conn.execute("SELECT COUNT(*) FROM raw_fetches").fetchone()[0] == 3


@pytest.mark.parametrize(
    "bad",
    [
        httpx.Response(404),
        httpx.Response(503),  # retried, then given up
        httpx.Response(200, content=b"<html>not a feed</html"),
        lambda: (_ for _ in ()).throw(httpx.ConnectError("down")),
    ],
)
def test_one_bad_feed_does_not_stop_the_others(db_path, tmp_path, bad):
    sites = FakeSites({SLASHFILM.url: [bad], NPR.url: [xml(NPR_XML)]})
    result = run(db_path, tmp_path, sites)

    assert not result.ok
    sf, npr = result.feeds
    assert sf.status == "error" and sf.error
    assert npr.new == 3
    with closing(get_connection(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM rss_items").fetchone()[0] == 3


def test_retry_then_success(db_path, tmp_path):
    sleeps = []
    sites = FakeSites({SLASHFILM.url: [httpx.Response(503), xml(SLASHFILM_XML)]})
    with (
        closing(get_connection(db_path)) as conn,
        FeedFetcher(
            tmp_path / "raw", transport=httpx.MockTransport(sites), sleep=sleeps.append
        ) as fetcher,
    ):
        result = RssCollector(conn, fetcher).run_pass([SLASHFILM])
    assert result.ok and result.feeds[0].new == 4
    assert sleeps == [2.0]  # one backoff before the retry


def test_old_review_matched_once_kalshi_lists_the_film(tmp_path):
    path = init_db(tmp_path / "rt.db")  # no markets yet
    sites = FakeSites({SLASHFILM.url: [xml(SLASHFILM_XML)]})
    first = run(path, tmp_path, sites, feeds=[SLASHFILM])
    assert first.feeds[0].new_matched == 0

    with closing(get_connection(path)) as conn:
        add_market(conn, "KXRT-VIO", *EVENTS["KXRT-VIO"])
    second = run(path, tmp_path, sites, feeds=[SLASHFILM])
    assert second.rematched == 1
    with closing(get_connection(path)) as conn:
        assert (
            conn.execute("SELECT event_ticker FROM rss_item_events").fetchall()[0][0] == "KXRT-VIO"
        )


# -- hook into the 15-minute pass ---------------------------------------------


def test_rss_crash_never_breaks_kalshi_pass(monkeypatch):
    calls = []
    monkeypatch.setattr(
        kalshi_live, "collect_once", lambda *a: calls.append("kalshi") or PassResult()
    )

    def boom(*a, **k):
        calls.append("rss")
        raise RuntimeError("bug in rss code")

    monkeypatch.setattr(rss, "collect_once", boom)
    assert kalshi_live.collect_all("db", "raw") is False  # run marked failed...
    assert calls == ["kalshi", "rss"]  # ...but Kalshi ran first and fully


def test_rss_still_runs_when_kalshi_fails(monkeypatch):
    calls = []
    monkeypatch.setattr(
        kalshi_live, "collect_once", lambda *a: calls.append("kalshi") or PassResult(aborted=True)
    )
    monkeypatch.setattr(
        rss, "collect_once", lambda *a, **k: calls.append("rss") or rss.RssPassResult()
    )
    assert kalshi_live.collect_all("db", "raw") is False
    assert calls == ["kalshi", "rss"]


def test_no_rss_flag_skips_feeds(monkeypatch):
    monkeypatch.setattr(kalshi_live, "collect_once", lambda *a: PassResult())
    monkeypatch.setattr(rss, "collect_once", lambda *a, **k: pytest.fail("rss should not run"))
    assert kalshi_live.collect_all("db", "raw", with_rss=False) is True
