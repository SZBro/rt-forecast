"""Critic RSS collector: new film reviews from outlets whose terms allow it.

One pass does, for each feed in FEEDS (a few seconds apart):
  1. Conditional GET (If-None-Match / If-Modified-Since): a 304 means
     nothing changed, so nothing is downloaded or stored.
  2. Save the raw response gzipped under data/raw/rss/ and log it in
     raw_fetches before parsing (rule 3).
  3. Insert each item into rss_items (UNIQUE url, so reruns add nothing),
     with first_seen_at = now (UTC).
Then it links review items to KXRT events by title (rss_item_events).

Commands:

    uv run rt-collect-rss          # one pass over the feeds, prints counts per feed

The 15-minute `rt-collect-once` runs this after the Kalshi pass.

Feed terms (checked 2026-12-06, see LOG.md): most outlets' terms forbid bots,
storing their content in a database, or machine-learning use, so only feeds
whose terms allow automated personal, non-commercial use are listed. Read a
publisher's terms before adding its feed. Article pages are never fetched.
"""

from __future__ import annotations

import argparse
import calendar
import gzip
import hashlib
import html
import json
import logging
import re
import sqlite3
import sys
import time
import unicodedata
from collections.abc import Callable, Iterable
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import feedparser
import httpx

import rt_forecast
from rt_forecast.collectors.kalshi import RawFetch
from rt_forecast.db.db import (
    default_db_path,
    default_raw_dir,
    get_connection,
    init_db,
    load_settings,
    to_utc_iso,
    utc_now_iso,
)

log = logging.getLogger("rt_forecast.rss")

USER_AGENT = (
    f"rt-forecast/{rt_forecast.__version__} "
    "(student class project; polls this RSS feed every 15 minutes)"
)


@dataclass(frozen=True)
class Feed:
    key: str  # short id stored in rss_items.feed and used in raw file names
    outlet: str
    url: str
    terms_url: str  # where we read that automated use is allowed


FEEDS: tuple[Feed, ...] = (
    # Static Media terms: personal, non-commercial use; link back when
    # reproducing; no bot or machine-learning clause. Film, TV and food reviews.
    Feed(
        "slashfilm",
        "/Film",
        "https://www.slashfilm.com/category/reviews/feed/",
        "https://www.static.com/terms",
    ),
    # NPR terms explicitly allow its content feeds for personal, non-commercial
    # use, but forbid using NPR content to build or train ML models: classify
    # these reviews, never train on them. Mixed film coverage, not only reviews.
    Feed(
        "npr",
        "NPR",
        "https://feeds.npr.org/4467349/rss.xml",
        "https://www.npr.org/about-npr/179876898/terms-of-use",
    ),
)

DELAY_BETWEEN_FEEDS_S = 3.0
# Rate limits and server hiccups are worth retrying; a 403/404 is not.
RETRY_STATUSES = {429, 500, 502, 503, 504}
SUMMARY_MAX_CHARS = 500  # keep a summary, not the article (full feed is in the raw file)
MATCHER = "title_v1"
# An event can match a review published this close to its settlement window.
MATCH_WINDOW = timedelta(days=60)


class FeedError(Exception):
    """A feed request failed for good (not retryable, or out of retries)."""


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------


@dataclass
class FetchResult:
    status_code: int  # 200 or 304
    content: bytes = b""
    etag: str | None = None
    last_modified: str | None = None
    raw: RawFetch | None = None  # set when a 200 body was saved


class FeedFetcher:
    """GETs feeds politely and saves every 200 body to disk before parsing.

    transport and sleep can be swapped out in tests (httpx.MockTransport), so
    pytest never touches the network or actually waits.
    """

    def __init__(
        self,
        raw_root: str | Path = "data/raw",
        *,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 3,
        backoff_s: float = 2.0,
        max_backoff_s: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.raw_root = Path(raw_root)
        self.http = httpx.Client(
            transport=transport,
            timeout=30.0,
            follow_redirects=True,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/rss+xml, application/atom+xml, application/xml;q=0.9",
            },
        )
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.max_backoff_s = max_backoff_s
        self._sleep = sleep

    def close(self) -> None:
        self.http.close()

    def __enter__(self) -> FeedFetcher:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _retry_delay(self, attempt: int, response: httpx.Response | None) -> float:
        """Exponential backoff (2, 4, 8 s), or what the server asks for."""
        if response is not None:
            retry_after = response.headers.get("Retry-After", "")
            if retry_after.isdigit():
                return min(float(retry_after), self.max_backoff_s)
        return min(self.backoff_s * 2**attempt, self.max_backoff_s)

    def _save_raw(self, feed: Feed, response: httpx.Response) -> RawFetch:
        """Gzip the body to data/raw/rss/YYYY/MM/DD/<utc time>_<feed>.xml.gz."""
        now = datetime.now(UTC)
        stamp = now.strftime("%Y%m%dT%H%M%S.%fZ")  # microseconds: names never collide
        rel = Path("rss", now.strftime("%Y/%m/%d"), f"{stamp}_{feed.key}.xml.gz")
        path = self.raw_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        data = gzip.compress(response.content)
        path.write_bytes(data)
        return RawFetch(
            url=str(response.url),
            fetched_at=to_utc_iso(now),
            status_code=response.status_code,
            file_path=rel.as_posix(),
            sha256=hashlib.sha256(data).hexdigest(),
            byte_size=len(data),
        )

    def fetch(
        self, feed: Feed, etag: str | None = None, last_modified: str | None = None
    ) -> FetchResult:
        headers = {}
        if etag:
            headers["If-None-Match"] = etag
        if last_modified:
            headers["If-Modified-Since"] = last_modified
        error = ""
        response: httpx.Response | None = None
        for attempt in range(self.max_retries + 1):
            response = None
            try:
                response = self.http.get(feed.url, headers=headers)
            except httpx.TransportError as exc:  # timeout, connection reset, DNS...
                error = f"{type(exc).__name__}: {exc}"
            else:
                if response.status_code == 304:
                    return FetchResult(304, etag=etag, last_modified=last_modified)
                if response.status_code == 200:
                    return FetchResult(
                        200,
                        content=response.content,
                        etag=response.headers.get("ETag"),
                        last_modified=response.headers.get("Last-Modified"),
                        raw=self._save_raw(feed, response),
                    )
                error = f"HTTP {response.status_code}"
                if response.status_code not in RETRY_STATUSES:
                    raise FeedError(f"{feed.key}: {error}")
            if attempt < self.max_retries:
                self._sleep(self._retry_delay(attempt, response))
        raise FeedError(f"{feed.key}: failed after {self.max_retries + 1} tries: {error}")


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeedItem:
    url: str
    guid: str | None
    headline: str
    author: str | None
    summary: str | None
    categories: tuple[str, ...]
    published_at: str | None  # UTC, schema format

    @property
    def is_review(self) -> bool:
        """Heuristic: 'review' in the headline or URL, and not tagged as TV.

        Feeds mix in news, roundups and TV reviews; matching only reviews
        keeps a "17 films to see" roundup from linking to a dozen films.
        """
        if any(c.lower().startswith("tv ") for c in self.categories):
            return False
        return bool(re.search(r"review", f"{self.headline} {url_slug(self.url)}", re.I))


def canonical_url(url: str) -> str:
    """Drop the #fragment and utm_* tracking parameters so one article is one row."""
    parts = urlsplit(url.strip())
    query = [(k, v) for k, v in parse_qsl(parts.query) if not k.lower().startswith("utm_")]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))


def url_slug(url: str) -> str:
    """The last path segment, e.g. 'violent-night-2-review'."""
    segments = [s for s in urlsplit(url).path.split("/") if s]
    return segments[-1] if segments else ""


def strip_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _author(entry: feedparser.FeedParserDict) -> str | None:
    """'staff@slashfilm.com (Bill Bria)' -> 'Bill Bria'.

    Parses the raw author string ourselves: feedparser's author_detail.name
    garbles 'email (Name)' when the email's domain isn't one it knows.
    """
    name = entry.get("author") or (entry.get("author_detail") or {}).get("name")
    if not name:
        return None
    m = re.search(r"\(([^)]+)\)", name)
    return (m.group(1) if m else name).strip() or None


def _published(entry: feedparser.FeedParserDict) -> str | None:
    """feedparser gives a UTC time tuple; turn it into our ISO format."""
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if not parsed:
        return None
    return to_utc_iso(datetime.fromtimestamp(calendar.timegm(parsed), UTC))


def parse_feed(content: bytes) -> list[FeedItem]:
    """Every item with a link. Raises ValueError if the body isn't a feed at all."""
    parsed = feedparser.parse(content)
    if parsed.bozo and not parsed.entries:
        raise ValueError(f"not a feed: {parsed.get('bozo_exception')}")
    items = []
    for entry in parsed.entries:
        link = entry.get("link")
        headline = strip_html(entry.get("title", ""))
        if not link or not headline:
            continue
        summary = strip_html(entry.get("summary", ""))[:SUMMARY_MAX_CHARS] or None
        items.append(
            FeedItem(
                url=canonical_url(link),
                guid=entry.get("id"),
                headline=headline,
                author=_author(entry),
                summary=summary,
                categories=tuple(t.get("term", "") for t in entry.get("tags", []) if t.get("term")),
                published_at=_published(entry),
            )
        )
    return items


# ---------------------------------------------------------------------------
# Film matching
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Event:
    event_ticker: str
    title: str  # film title from Kalshi, e.g. 'Violent Night 2'
    norm: str  # normalize(title)
    close_at: datetime


def normalize(text: str) -> str:
    """Lowercase, no accents or punctuation: "Focker-In-Law" -> 'focker in law'."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = text.replace("&", " and ")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


_LEADING_ARTICLE = re.compile(r"^(the|a|an) (?=\S)")


def _strip_article(norm: str) -> str:
    """Critics often drop a leading article ('Hunger Games: Sunrise...')."""
    return _LEADING_ARTICLE.sub("", norm)


def load_events(conn: sqlite3.Connection) -> list[Event]:
    """One entry per KXRT event, titled from Kalshi's market title."""
    events = []
    for row in conn.execute(
        """SELECT event_ticker, MAX(kalshi_title) AS title, MAX(close_at) AS close_at
           FROM markets
           WHERE series_ticker = 'KXRT' AND kalshi_title IS NOT NULL AND close_at IS NOT NULL
           GROUP BY event_ticker"""
    ):
        title = re.sub(r"\s*Rotten Tomatoes score\??\s*$", "", row["title"], flags=re.I).strip()
        norm = _strip_article(normalize(title))
        if norm:
            close = datetime.strptime(row["close_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
            events.append(Event(row["event_ticker"], title, norm, close))
    return events


def _contains(haystack_norm: str, needle_norm: str) -> bool:
    """Whole-word match: 'hexed' is in 'hexed review' but not in 'unhexed'."""
    return f" {needle_norm} " in f" {haystack_norm} "


def _short_title_ok(event: Event, headline: str) -> bool:
    """One short word ("Him", "Up") needs quotes or to lead the headline."""
    if " " in event.norm or len(event.norm) >= 5:
        return True
    quoted = re.search(
        r"[\"'‘’“”]\s*" + re.escape(event.title) + r"\s*[\"'‘’“”.,!?]", headline, re.I
    )
    # The event's article was stripped in load_events, so strip the headline's too:
    # "The Ring Review" must still lead with "ring".
    return bool(quoted) or _strip_article(normalize(headline)).startswith(event.norm + " ")


def match_events(
    headline: str, url: str, published_at: str | None, events: Iterable[Event]
) -> list[str]:
    """KXRT events whose film title appears in the headline or URL slug.

    Only events closing within MATCH_WINDOW of the review count, so an old
    film with the same title isn't matched. If one title contains another
    ('Dune' vs 'Dune: Part Three'), only the longer one is kept.
    """
    when = (
        datetime.strptime(published_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
        if published_at
        else datetime.now(UTC)
    )
    head_norm = normalize(headline)
    slug_norm = normalize(url_slug(url))
    hits = [
        e
        for e in events
        if abs(e.close_at - when) <= MATCH_WINDOW
        and (_contains(head_norm, e.norm) or _contains(slug_norm, e.norm))
        and _short_title_ok(e, headline)
    ]
    titles = {e.norm for e in hits}
    return sorted(
        e.event_ticker
        for e in hits
        if not any(t != e.norm and _contains(t, e.norm) for t in titles)
    )


# ---------------------------------------------------------------------------
# Collector
# ---------------------------------------------------------------------------


@dataclass
class FeedResult:
    feed: str
    status: str = ""  # 'new data', 'not modified' or 'error'
    items: int = 0  # items in the feed
    new: int = 0  # items not seen before
    new_reviews: int = 0
    new_matched: int = 0  # new reviews linked to a KXRT event
    error: str = ""


@dataclass
class RssPassResult:
    feeds: list[FeedResult] = field(default_factory=list)
    rematched: int = 0  # older unmatched reviews linked this pass

    @property
    def ok(self) -> bool:
        return not any(f.error for f in self.feeds)


class RssCollector:
    """Writes feed items into the database. Takes a connection and fetcher so
    tests can pass a temporary database and a mocked transport."""

    def __init__(self, conn: sqlite3.Connection, fetcher: FeedFetcher):
        self.conn = conn
        self.fetcher = fetcher

    def _record_fetch(self, fetch: RawFetch) -> int:
        cur = self.conn.execute(
            """INSERT INTO raw_fetches
                   (source, url, fetched_at, status_code, file_path, sha256, byte_size)
               VALUES ('rss', ?, ?, ?, ?, ?, ?)""",
            (
                fetch.url,
                fetch.fetched_at,
                fetch.status_code,
                fetch.file_path,
                fetch.sha256,
                fetch.byte_size,
            ),
        )
        self.conn.commit()  # the file is already on disk: record it even if parsing fails
        return cur.lastrowid

    def _link(self, item_id: int, tickers: list[str], now: str) -> int:
        cur = self.conn.executemany(
            """INSERT INTO rss_item_events (item_id, event_ticker, matched_by, matched_at)
               VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING""",
            [(item_id, t, MATCHER, now) for t in tickers],
        )
        return cur.rowcount

    def collect_feed(self, feed: Feed, events: list[Event]) -> FeedResult:
        result = FeedResult(feed.key)
        state = self.conn.execute(
            "SELECT etag, last_modified FROM rss_feed_state WHERE feed = ?", (feed.key,)
        ).fetchone()
        fetched = self.fetcher.fetch(
            feed, state["etag"] if state else None, state["last_modified"] if state else None
        )
        if fetched.status_code == 304:
            result.status = "not modified"
            return result

        assert fetched.raw is not None
        fetch_id = self._record_fetch(fetched.raw)
        items = parse_feed(fetched.content)
        result.status = "new data"
        result.items = len(items)
        now = utc_now_iso()
        for item in items:
            cur = self.conn.execute(
                """INSERT INTO rss_items
                       (url, feed, outlet, guid, headline, author, summary, categories,
                        is_review, published_at, first_seen_at, raw_fetch_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (url) DO NOTHING""",
                (
                    item.url,
                    feed.key,
                    feed.outlet,
                    item.guid,
                    item.headline,
                    item.author,
                    item.summary,
                    json.dumps(list(item.categories)),
                    int(item.is_review),
                    item.published_at,
                    now,
                    fetch_id,
                ),
            )
            if cur.rowcount != 1:
                continue  # seen before
            result.new += 1
            if item.is_review:
                result.new_reviews += 1
                tickers = match_events(item.headline, item.url, item.published_at, events)
                if tickers:
                    self._link(cur.lastrowid, tickers, now)
                    result.new_matched += 1
        # Saved only after the items, so a crash mid-feed refetches it next pass.
        self.conn.execute(
            """INSERT INTO rss_feed_state (feed, etag, last_modified, updated_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT (feed) DO UPDATE SET
                   etag = excluded.etag,
                   last_modified = excluded.last_modified,
                   updated_at = excluded.updated_at""",
            (feed.key, fetched.etag, fetched.last_modified, now),
        )
        self.conn.commit()
        return result

    def rematch_unmatched(self, events: list[Event]) -> int:
        """Link older reviews whose film had no KXRT event yet when first seen.

        Kalshi often lists a film after the first reviews are out. Only adds
        links (never edits rows); first_seen_at still says when we saw it.
        """
        rows = self.conn.execute(
            """SELECT id, headline, url, published_at FROM rss_items i
               WHERE is_review = 1
                 AND NOT EXISTS (SELECT 1 FROM rss_item_events e WHERE e.item_id = i.id)"""
        ).fetchall()
        now = utc_now_iso()
        linked = 0
        for row in rows:
            tickers = match_events(row["headline"], row["url"], row["published_at"], events)
            if tickers:
                self._link(row["id"], tickers, now)
                linked += 1
        self.conn.commit()
        return linked

    def run_pass(
        self,
        feeds: Iterable[Feed] = FEEDS,
        *,
        delay_s: float = DELAY_BETWEEN_FEEDS_S,
        sleep: Callable[[float], None] = time.sleep,
    ) -> RssPassResult:
        """Every feed once. One feed failing never stops the others."""
        result = RssPassResult()
        events = load_events(self.conn)
        result.rematched = self.rematch_unmatched(events)
        for i, feed in enumerate(feeds):
            if i:
                sleep(delay_s)  # be polite: never hit sites back to back
            try:
                result.feeds.append(self.collect_feed(feed, events))
            except Exception as exc:
                self.conn.rollback()
                log.warning("feed %s failed: %s", feed.key, exc)
                result.feeds.append(FeedResult(feed.key, status="error", error=str(exc)))
        return result


def collect_once(
    db_path: str | Path | None = None,
    raw_dir: str | Path | None = None,
    *,
    feeds: Iterable[Feed] = FEEDS,
    transport: httpx.BaseTransport | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> RssPassResult:
    """Open the database and a fetcher, run one pass over the feeds, close both."""
    db_path = Path(db_path or default_db_path())
    raw_dir = Path(raw_dir or default_raw_dir())
    started = time.monotonic()
    with (
        closing(get_connection(db_path)) as conn,
        FeedFetcher(raw_dir, transport=transport, sleep=sleep) as fetcher,
    ):
        result = RssCollector(conn, fetcher).run_pass(feeds, sleep=sleep)
    log.info(
        "rss pass done in %.1fs: %d new items, %d new matched reviews, %d errors",
        time.monotonic() - started,
        sum(f.new for f in result.feeds),
        sum(f.new_matched for f in result.feeds),
        sum(bool(f.error) for f in result.feeds),
    )
    return result


# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------


def match_rates(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Per feed: items stored, how many look like reviews, how many matched."""
    return conn.execute(
        """SELECT feed,
                  COUNT(*) AS items,
                  SUM(is_review) AS reviews,
                  SUM(EXISTS (SELECT 1 FROM rss_item_events e WHERE e.item_id = i.id))
                      AS matched
           FROM rss_items i GROUP BY feed ORDER BY feed"""
    ).fetchall()


def print_report(result: RssPassResult, conn: sqlite3.Connection) -> None:
    print(f"{'feed':<10} {'status':<13} {'items':>5} {'new':>4} {'reviews':>7} {'matched':>7}")
    for f in result.feeds:
        print(
            f"{f.feed:<10} {f.status:<13} {f.items:>5} {f.new:>4} "
            f"{f.new_reviews:>7} {f.new_matched:>7}  {f.error}"
        )
    if result.rematched:
        print(f"older reviews matched this pass: {result.rematched}")
    print("\nstored so far (matched = linked to a KXRT event):")
    for r in match_rates(conn):
        rate = f"{r['matched'] / r['reviews']:.0%}" if r["reviews"] else "-"
        print(
            f"  {r['feed']:<10} {r['items']:>4} items, {r['reviews']:>4} reviews, "
            f"{r['matched']:>4} matched ({rate} of reviews)"
        )


def main(argv: list[str] | None = None) -> None:
    load_settings()
    parser = argparse.ArgumentParser(description="Fetch the critic RSS feeds once.")
    parser.add_argument("--db", type=Path, help="database file (default: $RT_DB_PATH)")
    parser.add_argument("--raw-dir", type=Path, help="raw response folder (default: $RT_RAW_DIR)")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    logging.Formatter.converter = time.gmtime  # log times in UTC (rule 9)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    db_path = init_db(args.db)
    result = collect_once(db_path, args.raw_dir)
    with closing(get_connection(db_path)) as conn:
        print_report(result, conn)
    sys.exit(0 if result.ok else 1)


if __name__ == "__main__":
    main()
