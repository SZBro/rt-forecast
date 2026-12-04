"""Year-by-year film metadata backfill from Wikidata.

Each year uses two separate WDQS queries: film metadata, then director/writer
credits. Successful response bodies are gzipped before parsing and recorded in
`raw_fetches`; the corresponding SPARQL text is saved beside each response.
Film metadata is committed before the credits request, so a failed credits
query does not discard the successful film pull.

    uv run rt-backfill-wikidata --year 2015

This collector reads public Wikidata data only.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import logging
import re
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

import rt_forecast
from rt_forecast.db.db import (
    default_db_path,
    default_raw_dir,
    get_connection,
    init_db,
    load_settings,
    utc_now_iso,
)

log = logging.getLogger("rt_forecast.wikidata")

ENDPOINT = "https://query.wikidata.org/sparql"
USER_AGENT = (
    f"rt-forecast/{rt_forecast.__version__} "
    "(Wikidata metadata collector; https://github.com/SZBro/rt-forecast)"
)
MIN_REQUEST_INTERVAL_S = 1.0
RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_RETRIES = 3
MAX_GET_QUERY_LENGTH = 1800
CREDITS_BATCH_SIZE = 100


@dataclass(frozen=True)
class RawFetch:
    url: str
    fetched_at: str
    status_code: int
    file_path: str
    sha256: str
    byte_size: int


class WikidataError(Exception):
    """A WDQS request failed after its retry policy or was not retryable."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class YearResult:
    year: int
    films: int
    genres: int
    people: int
    film_people: int


def _year_bounds(year: int) -> tuple[str, str]:
    if not 2015 <= year <= 2026:
        raise ValueError(f"year must be between 2015 and 2026, not {year}")
    return (
        f'"{year}-01-01T00:00:00Z"^^xsd:dateTime',
        f'"{year + 1}-01-01T00:00:00Z"^^xsd:dateTime',
    )


def films_query(year: int) -> str:
    """Return one year's film metadata query, aggregating multi-value fields."""
    start, end = _year_bounds(year)
    return f"""
SELECT ?movie ?movieLabel (SAMPLE(?rtIdValue) AS ?rtId) (MIN(?publicationDate) AS ?releaseDate)
       (GROUP_CONCAT(DISTINCT ?genreLabel; separator="|") AS ?genres)
       (GROUP_CONCAT(DISTINCT ?distributorLabel; separator="|") AS ?distributors)
       (SAMPLE(?runtimeValue) AS ?runtime)
       (GROUP_CONCAT(DISTINCT ?ratingLabel; separator="|") AS ?ratings)
WHERE {{
  ?movie wdt:P31 wd:Q11424;
         wdt:P1258 ?rtIdValue;
         wdt:P577 ?publicationDate.
  ?movie rdfs:label ?movieLabel.
  FILTER(LANG(?movieLabel) = "en")
  FILTER(?publicationDate >= {start} && ?publicationDate < {end})

  OPTIONAL {{
    ?movie wdt:P136 ?genre.
    ?genre rdfs:label ?genreLabel.
    FILTER(LANG(?genreLabel) = "en")
  }}
  OPTIONAL {{
    ?movie wdt:P750 ?distributor.
    ?distributor rdfs:label ?distributorLabel.
    FILTER(LANG(?distributorLabel) = "en")
  }}
  OPTIONAL {{ ?movie wdt:P2047 ?runtimeValue. }}
  OPTIONAL {{
    ?movie wdt:P1657 ?rating.
    ?rating rdfs:label ?ratingLabel.
    FILTER(LANG(?ratingLabel) = "en")
  }}
}}
GROUP BY ?movie ?movieLabel
""".strip()


def credits_query(year: int, film_qids: list[str]) -> str:
    """Return the separate directors-and-writers query for that year's films."""
    _year_bounds(year)
    if any(not re.fullmatch(r"Q\d+", qid) for qid in film_qids):
        raise ValueError("film_qids must contain Wikidata QIDs")
    if not film_qids:
        raise ValueError("credits query requires at least one film QID")
    values = " ".join(f"wd:{qid}" for qid in sorted(set(film_qids)))
    return f"""
SELECT DISTINCT ?movie ?person ?personLabel ?role
WHERE {{
  VALUES ?movie {{ {values} }}

  {{
    {{ ?movie wdt:P57 ?person. BIND("director" AS ?role) }}
    UNION
    {{ ?movie wdt:P58 ?person. BIND("writer" AS ?role) }}
  }}
  ?person rdfs:label ?personLabel.
  FILTER(LANG(?personLabel) = "en")
}}
""".strip()


class WikidataClient:
    """Paced, retrying WDQS client that archives each successful response."""

    def __init__(
        self,
        raw_root: str | Path = "data/raw",
        *,
        transport: httpx.BaseTransport | None = None,
        on_fetch: Callable[[RawFetch], None] | None = None,
        min_interval_s: float = MIN_REQUEST_INTERVAL_S,
        timeout_s: float = 70.0,
        max_retries: int = MAX_RETRIES,
        backoff_s: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.raw_root = Path(raw_root)
        self.http = httpx.Client(
            transport=transport,
            timeout=timeout_s,
            headers={"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"},
        )
        self.on_fetch = on_fetch
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self._sleep = sleep
        self._clock = clock
        self._last_request_at: float | None = None

    def close(self) -> None:
        self.http.close()

    def __enter__(self) -> WikidataClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _throttle(self) -> None:
        if self._last_request_at is not None:
            wait = self._last_request_at + self.min_interval_s - self._clock()
            if wait > 0:
                self._sleep(wait)
        self._last_request_at = self._clock()

    def _save_raw(self, response: httpx.Response, sparql: str) -> RawFetch:
        now = datetime.now(UTC)
        rel = Path(
            "wikidata",
            now.strftime("%Y/%m/%d"),
            f"{now.strftime('%Y%m%dT%H%M%S.%fZ')}_response.json.gz",
        )
        path = self.raw_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        compressed = gzip.compress(response.content)
        path.write_bytes(compressed)
        query_path = path.with_name(path.name.removesuffix("_response.json.gz") + "_request.sparql")
        query_path.write_text(sparql, encoding="utf-8")
        fetch = RawFetch(
            url=str(response.url),
            fetched_at=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            status_code=response.status_code,
            file_path=rel.as_posix(),
            sha256=hashlib.sha256(compressed).hexdigest(),
            byte_size=len(compressed),
        )
        if self.on_fetch:
            self.on_fetch(fetch)
        return fetch

    def query(self, sparql: str) -> list[dict[str, Any]]:
        """Run a SPARQL SELECT query and return its result bindings."""
        for attempt in range(self.max_retries + 1):
            self._throttle()
            response: httpx.Response | None = None
            try:
                form = {"query": sparql, "format": "json"}
                if len(sparql) <= MAX_GET_QUERY_LENGTH:
                    response = self.http.get(ENDPOINT, params=form)
                else:
                    response = self.http.post(ENDPOINT, data=form)
            except httpx.TransportError:
                if attempt == self.max_retries:
                    raise
            else:
                if response.status_code == 200:
                    self._save_raw(response, sparql)
                    body = response.json()
                    return body["results"]["bindings"]
                if response.status_code not in RETRY_STATUSES or attempt == self.max_retries:
                    detail = response.text[:200].replace("\n", " ")
                    raise WikidataError(
                        f"WDQS returned HTTP {response.status_code}: {detail}",
                        response.status_code,
                    )

            if attempt < self.max_retries:
                retry_after = response.headers.get("Retry-After") if response else None
                delay = (
                    float(retry_after)
                    if retry_after and retry_after.isdigit()
                    else (self.backoff_s * 2**attempt)
                )
                self._sleep(delay)
        raise RuntimeError("unreachable: Wikidata retry loop exited without a result")


def _value(binding: dict[str, Any], key: str) -> str | None:
    value = binding.get(key)
    return value["value"] if value else None


def _qid(uri: str | None) -> str:
    match = re.search(r"/entity/(Q\d+)$", uri or "")
    if not match:
        raise ValueError(f"expected a Wikidata entity URI, got {uri!r}")
    return match.group(1)


def _split_values(value: str | None) -> list[str]:
    return sorted({part.strip() for part in (value or "").split("|") if part.strip()})


class WikidataCollector:
    """Loads one year's metadata and credits into the project reference tables."""

    def __init__(self, conn, client: WikidataClient):
        self.conn = conn
        self.client = client
        self.client.on_fetch = self._record_fetch

    def _record_fetch(self, fetch: RawFetch) -> None:
        self.conn.execute(
            """INSERT INTO raw_fetches
                   (source, url, fetched_at, status_code, file_path, sha256, byte_size)
               VALUES ('wikidata', ?, ?, ?, ?, ?, ?)""",
            (
                fetch.url,
                fetch.fetched_at,
                fetch.status_code,
                fetch.file_path,
                fetch.sha256,
                fetch.byte_size,
            ),
        )
        self.conn.commit()

    def _upsert_film(self, binding: dict[str, Any], created_at: str) -> tuple[int, int]:
        qid = _qid(_value(binding, "movie"))
        rt_slug = _value(binding, "rtId")
        title = _value(binding, "movieLabel")
        release_value = _value(binding, "releaseDate")
        if not rt_slug or not title or not release_value:
            raise ValueError(f"incomplete Wikidata film binding for {qid}")
        release_date = release_value[:10]
        genres = _split_values(_value(binding, "genres"))
        distributors = _split_values(_value(binding, "distributors"))
        ratings = _split_values(_value(binding, "ratings"))
        runtime_value = _value(binding, "runtime")
        runtime = int(round(float(runtime_value))) if runtime_value else None

        rows = self.conn.execute(
            "SELECT film_id, wikidata_qid, rt_slug FROM films "
            "WHERE wikidata_qid = ? OR rt_slug = ?",
            (qid, rt_slug),
        ).fetchall()
        if len(rows) > 1:
            raise ValueError(
                f"Wikidata QID {qid} and Rotten Tomatoes ID {rt_slug} match different films"
            )
        if rows:
            row = rows[0]
            if row["wikidata_qid"] not in (None, qid) or row["rt_slug"] not in (None, rt_slug):
                raise ValueError(f"conflicting identifiers for Wikidata film {qid}")
            film_id = row["film_id"]
            self.conn.execute(
                """UPDATE films
                   SET title = COALESCE(title, ?),
                       release_year = COALESCE(release_year, ?),
                       release_date = COALESCE(release_date, ?),
                       mpaa_rating = COALESCE(mpaa_rating, ?),
                       runtime_min = COALESCE(?, runtime_min),
                       distributor = COALESCE(?, distributor),
                       wikidata_qid = ?, rt_slug = ?
                   WHERE film_id = ?""",
                (
                    title,
                    int(release_date[:4]),
                    release_date,
                    " | ".join(ratings) or None,
                    runtime,
                    " | ".join(distributors) or None,
                    qid,
                    rt_slug,
                    film_id,
                ),
            )
        else:
            cursor = self.conn.execute(
                """INSERT INTO films
                       (title, release_year, release_date, mpaa_rating, runtime_min, distributor,
                        wikidata_qid, rt_slug, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    title,
                    int(release_date[:4]),
                    release_date,
                    " | ".join(ratings) or None,
                    runtime,
                    " | ".join(distributors) or None,
                    qid,
                    rt_slug,
                    created_at,
                ),
            )
            film_id = cursor.lastrowid

        changes_before_genres = self.conn.total_changes
        self.conn.executemany(
            "INSERT INTO film_genres (film_id, genre) VALUES (?, ?) "
            "ON CONFLICT (film_id, genre) DO NOTHING",
            [(film_id, genre) for genre in genres],
        )
        return film_id, self.conn.total_changes - changes_before_genres

    def run_year(self, year: int) -> YearResult:
        """Fetch and load the two query results for exactly one release year."""
        _year_bounds(year)
        film_bindings = self.client.query(films_query(year))
        now = utc_now_iso()
        film_ids: dict[str, int] = {}
        genres_added = 0
        for binding in film_bindings:
            qid = _qid(_value(binding, "movie"))
            film_id, new_genres = self._upsert_film(binding, now)
            genres_added += new_genres
            film_ids[qid] = film_id

        self.conn.commit()
        log.info("year %d: loaded %d films; querying credits in batches", year, len(film_ids))
        people_ids: dict[str, int] = {}
        links_added = 0
        qids = sorted(film_ids)
        batches = (len(qids) + CREDITS_BATCH_SIZE - 1) // CREDITS_BATCH_SIZE
        for batch_number, offset in enumerate(range(0, len(qids), CREDITS_BATCH_SIZE), 1):
            batch_qids = qids[offset : offset + CREDITS_BATCH_SIZE]
            credit_bindings = self.client.query(credits_query(year, batch_qids))
            for binding in credit_bindings:
                movie_qid = _qid(_value(binding, "movie"))
                person_qid = _qid(_value(binding, "person"))
                person_name = _value(binding, "personLabel")
                role = _value(binding, "role")
                if movie_qid not in film_ids:
                    raise ValueError(
                        f"credit refers to film {movie_qid}, absent from its year query"
                    )
                if movie_qid not in batch_qids:
                    raise ValueError(f"credit for film {movie_qid} is outside its query batch")
                if not person_name or role not in {"director", "writer"}:
                    raise ValueError(f"incomplete Wikidata credit for {movie_qid} / {person_qid}")

                self.conn.execute(
                    """INSERT INTO people (name, wikidata_qid, created_at)
                       VALUES (?, ?, ?)
                       ON CONFLICT (wikidata_qid) DO UPDATE SET name = excluded.name""",
                    (person_name, person_qid, now),
                )
                person_row = self.conn.execute(
                    "SELECT person_id FROM people WHERE wikidata_qid = ?", (person_qid,)
                ).fetchone()
                people_ids[person_qid] = person_row["person_id"]
                cursor = self.conn.execute(
                    """INSERT INTO film_people (film_id, person_id, role)
                       VALUES (?, ?, ?)
                       ON CONFLICT (film_id, person_id, role) DO NOTHING""",
                    (film_ids[movie_qid], person_row["person_id"], role),
                )
                links_added += cursor.rowcount
            self.conn.commit()
            log.info("year %d: completed credits batch %d/%d", year, batch_number, batches)

        return YearResult(
            year=year,
            films=len(film_ids),
            genres=genres_added,
            people=len(people_ids),
            film_people=links_added,
        )


def backfill_year(
    year: int,
    db_path: str | Path | None = None,
    raw_dir: str | Path | None = None,
    *,
    client_factory: Callable[..., WikidataClient] = WikidataClient,
) -> YearResult:
    db_path = Path(db_path or default_db_path())
    raw_dir = Path(raw_dir or default_raw_dir())
    with closing(get_connection(db_path)) as conn, client_factory(raw_dir) as client:
        return WikidataCollector(conn, client).run_year(year)


def main(argv: list[str] | None = None) -> None:
    load_settings()
    parser = argparse.ArgumentParser(
        description="Backfill Wikidata film metadata and credits for one release year."
    )
    parser.add_argument("--db", type=Path, help="database file (default: $RT_DB_PATH)")
    parser.add_argument("--raw-dir", type=Path, help="raw response folder (default: $RT_RAW_DIR)")
    parser.add_argument("--year", type=int, required=True, choices=range(2015, 2027))
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    logging.Formatter.converter = time.gmtime
    logging.getLogger("httpx").setLevel(logging.WARNING)
    init_db(args.db)
    result = backfill_year(args.year, args.db, args.raw_dir)
    print(
        f"{result.year}: {result.films} films, {result.genres} new genres, "
        f"{result.people} people, {result.film_people} new film-person links"
    )


if __name__ == "__main__":
    main()
