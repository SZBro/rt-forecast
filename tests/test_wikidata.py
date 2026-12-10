import gzip
import json
import sqlite3
from contextlib import closing

import httpx
import pytest

from rt_forecast.collectors.wikidata import (
    ENDPOINT,
    MAX_GET_QUERY_LENGTH,
    USER_AGENT,
    WikidataClient,
    WikidataCollector,
    WikidataError,
    credits_query,
    films_query,
)
from rt_forecast.db.db import get_connection, init_db


def binding(**values):
    return {key: {"type": "literal", "value": value} for key, value in values.items()}


FILM = {
    **binding(
        movieLabel="Example Film",
        rtId="m/example_film",
        releaseDate="+2020-03-04T00:00:00Z",
        releasePrecision="11",
        genres="Drama|Comedy",
        distributors="Example Pictures",
        runtime="105",
        ratings="PG-13",
    ),
    "movie": {"type": "uri", "value": "http://www.wikidata.org/entity/Q100"},
}

DIRECTOR = {
    **binding(personLabel="A Director", role="director"),
    "movie": {"type": "uri", "value": "http://www.wikidata.org/entity/Q100"},
    "person": {"type": "uri", "value": "http://www.wikidata.org/entity/Q200"},
}

WRITER = {
    **binding(personLabel="A Writer", role="writer"),
    "movie": {"type": "uri", "value": "http://www.wikidata.org/entity/Q100"},
    "person": {"type": "uri", "value": "http://www.wikidata.org/entity/Q201"},
}


class FakeWikidata:
    def __init__(self):
        self.queries = []
        self.on_fetch = None

    def query(self, query):
        self.queries.append(query)
        return [FILM] if "?genreLabel" in query else [DIRECTOR, WRITER]


@pytest.fixture
def db(tmp_path):
    path = init_db(tmp_path / "rt.db")
    with closing(get_connection(path)) as conn:
        yield conn


def test_query_builders_filter_a_single_year_and_separate_credits():
    query = films_query(2020)
    assert "MIN(COALESCE(?englishMovieLabel, ?multilingualMovieLabel)) AS ?movieLabel" in query
    assert 'LANG(?englishMovieLabel) = "en"' in query
    assert 'LANG(?multilingualMovieLabel) = "mul"' in query
    assert "FILTER(BOUND(?englishMovieLabel) || BOUND(?multilingualMovieLabel))" in query
    assert "MIN(?rtIdValue) AS ?rtId" in query
    assert "ORDER BY ?movie" in query
    assert "MIN(YEAR(?candidateDate)) AS ?earliestYear" in query
    assert "MIN(?candidateDate) AS ?earliestDate" in query
    assert (
        "MIN(IF(?candidatePrecision>=11,?candidateDate,"
        in query.replace("\n", "").replace(" ", "")
    )
    assert "IF(YEAR(?earliestDayDate) = ?earliestYear, ?earliestDayDate, ?earliestDate)" in query
    assert "IF(YEAR(?earliestDayDate) = ?earliestYear, 11, 9)" in query
    assert "GROUP BY ?movie ?releaseDate ?releasePrecision" in query
    assert "GROUP BY ?movie ?movieLabel" not in query
    assert "FILTER NOT EXISTS" not in query
    assert query.index("MIN(YEAR(?candidateDate))") < query.index(
        "FILTER(YEAR(?releaseDate) = 2020)"
    )
    assert "FILTER(YEAR(?releaseDate) = 2020)" in query
    assert "pq:P291" not in query
    assert "wdt:P1258" in query
    assert "VALUES ?filmType { wd:Q11424 wd:Q202866 wd:Q20650540 wd:Q29168811 }" in query
    assert "?movie wdt:P31 ?filmType" in query
    assert "wdt:P31 wd:Q11424" not in query
    credits = credits_query(2020, ["Q100"])
    assert 'BIND("director" AS ?role)' in credits
    assert 'BIND("writer" AS ?role)' in credits
    assert "wdt:P57" in credits
    assert "wdt:P58" in credits
    assert "VALUES ?movie { wd:Q100 }" in credits


def test_query_builders_reject_years_outside_requested_range():
    with pytest.raises(ValueError, match="between 2015 and 2026"):
        films_query(2027)
    with pytest.raises(ValueError, match="QIDs"):
        credits_query(2020, ["not-a-qid"])


def test_collector_loads_films_genres_people_and_roles_idempotently(db):
    client = FakeWikidata()
    collector = WikidataCollector(db, client)

    first = collector.run_year(2020)
    second = collector.run_year(2020)

    film = db.execute(
        "SELECT title, release_year, release_date, wide_release_date, runtime_min, distributor, "
        "mpaa_rating, wikidata_qid, rt_slug FROM films"
    ).fetchone()
    assert tuple(film) == (
        "Example Film",
        2020,
        "2020-03-04",
        None,
        105,
        "Example Pictures",
        "PG-13",
        "Q100",
        "m/example_film",
    )
    assert [tuple(row) for row in db.execute("SELECT genre FROM film_genres ORDER BY genre")] == [
        ("Comedy",),
        ("Drama",),
    ]
    assert [
        tuple(row)
        for row in db.execute(
            "SELECT p.name, fp.role FROM film_people fp JOIN people p USING (person_id) "
            "ORDER BY fp.role"
        )
    ] == [("A Director", "director"), ("A Writer", "writer")]
    assert first.films == 1
    assert first.genres == 2
    assert first.people == 2
    assert first.film_people == 2
    assert second.films == 1
    assert second.genres == 0
    assert second.film_people == 0
    assert len(client.queries) == 4


def test_collector_keeps_earliest_date_when_query_returns_duplicate_film_rows(db, caplog):
    later_date = {
        **FILM,
        "releaseDate": {"type": "literal", "value": "+2015-05-22T00:00:00Z"},
        "releasePrecision": {"type": "literal", "value": "11"},
    }
    earlier_date = {
        **FILM,
        "releaseDate": {"type": "literal", "value": "+2015-05-13T00:00:00Z"},
        "releasePrecision": {"type": "literal", "value": "11"},
    }

    class DuplicateDateWikidata(FakeWikidata):
        def query(self, query):
            self.queries.append(query)
            return [later_date, earlier_date] if "?genreLabel" in query else []

    result = WikidataCollector(db, DuplicateDateWikidata()).run_year(2015)

    film = db.execute("SELECT release_date FROM films WHERE wikidata_qid = 'Q100'").fetchone()
    assert result.films == 1
    assert film["release_date"] == "2015-05-13"
    assert "duplicate Wikidata film row for Q100" in caplog.text


def test_year_precision_keeps_release_year_and_clears_fabricated_date(db):
    db.execute(
        """INSERT INTO films
               (title, release_year, release_date, wikidata_qid, rt_slug, created_at)
           VALUES ('Example Film', 2015, '2015-01-01', 'Q100', 'm/example_film',
                   '2026-12-02T00:00:00Z')"""
    )
    year_only_film = {
        **FILM,
        "releaseDate": {"type": "literal", "value": "+2015-01-01T00:00:00Z"},
        "releasePrecision": {"type": "literal", "value": "9"},
    }

    class YearOnlyWikidata(FakeWikidata):
        def query(self, query):
            self.queries.append(query)
            return [year_only_film] if "?genreLabel" in query else []

    WikidataCollector(db, YearOnlyWikidata()).run_year(2015)

    film = db.execute(
        "SELECT release_year, release_date FROM films WHERE wikidata_qid = 'Q100'"
    ).fetchone()
    assert tuple(film) == (2015, None)


def test_day_precision_date_wins_over_year_only_date_in_same_year(db, caplog):
    year_only_film = {
        **FILM,
        "releaseDate": {"type": "literal", "value": "+2015-01-01T00:00:00Z"},
        "releasePrecision": {"type": "literal", "value": "9"},
    }
    day_precision_film = {
        **FILM,
        "releaseDate": {"type": "literal", "value": "+2015-06-17T00:00:00Z"},
        "releasePrecision": {"type": "literal", "value": "11"},
    }

    class MixedPrecisionWikidata(FakeWikidata):
        def query(self, query):
            self.queries.append(query)
            if "?genreLabel" in query:
                assert "MIN(YEAR(?candidateDate)) AS ?earliestYear" in query
                assert "?candidatePrecision >= 11" in query
                return [year_only_film, day_precision_film]
            return []

    result = WikidataCollector(db, MixedPrecisionWikidata()).run_year(2015)

    film = db.execute(
        "SELECT release_year, release_date FROM films WHERE wikidata_qid = 'Q100'"
    ).fetchone()
    assert result.films == 1
    assert tuple(film) == (2015, "2015-06-17")
    assert "duplicate Wikidata film row for Q100" in caplog.text


def test_collector_matches_existing_film_by_rt_slug_and_preserves_kaggle_id(db):
    db.execute(
        """INSERT INTO films
               (title, release_year, wide_release_date, mpaa_rating, runtime_min, distributor,
                wikidata_qid, rt_slug, kaggle_id, created_at)
           VALUES ('Existing title', 2020, '2020-03-06', 'R', 99, 'Existing Distributor',
                   'Q100', 'm/old_random_id', 'kaggle-1', '2026-12-02T00:00:00Z')"""
    )
    collector = WikidataCollector(db, FakeWikidata())

    collector.run_year(2020)

    row = db.execute(
        "SELECT COUNT(*), MAX(kaggle_id), MAX(wikidata_qid), MAX(wide_release_date), "
        "MAX(title), MAX(release_year), MAX(rt_slug), MAX(mpaa_rating), MAX(runtime_min), "
        "MAX(distributor) FROM films"
    ).fetchone()
    assert tuple(row) == (
        1,
        "kaggle-1",
        "Q100",
        "2020-03-06",
        "Existing title",
        2020,
        "m/example_film",
        "R",
        99,
        "Existing Distributor",
    )


def test_collector_batches_credits_for_large_years(db):
    movie_bindings = []
    for qid_number in range(1000, 1101):
        movie_bindings.append(
            {
                **binding(
                    movieLabel=f"Film {qid_number}",
                    rtId=f"m/film_{qid_number}",
                    releaseDate="+2020-03-04T00:00:00Z",
                    releasePrecision="11",
                ),
                "movie": {
                    "type": "uri",
                    "value": f"http://www.wikidata.org/entity/Q{qid_number}",
                },
            }
        )

    class BatchedWikidata:
        def __init__(self):
            self.queries = []
            self.on_fetch = None

        def query(self, query):
            self.queries.append(query)
            if "?genreLabel" in query:
                return movie_bindings
            qids = query.split("VALUES ?movie {", 1)[1].split("}", 1)[0].split()
            return [
                {
                    **binding(personLabel="Shared Director", role="director"),
                    "movie": {
                        "type": "uri",
                        "value": f"http://www.wikidata.org/entity/{qid.removeprefix('wd:')}",
                    },
                    "person": {
                        "type": "uri",
                        "value": "http://www.wikidata.org/entity/Q2000",
                    },
                }
                for qid in qids
            ]

    client = BatchedWikidata()
    result = WikidataCollector(db, client).run_year(2020)

    assert result.films == 101
    assert result.people == 1
    assert result.film_people == 101
    credit_queries = client.queries[1:]
    assert len(credit_queries) == 2
    assert [query.count("wd:Q") for query in credit_queries] == [100, 1]


def test_collector_skips_conflicting_film_and_commits_valid_film(db, caplog):
    db.execute(
        """INSERT INTO films (title, wikidata_qid, rt_slug, created_at)
           VALUES ('Other film', 'Q999', 'm/some_other_film', '2026-12-02T00:00:00Z')"""
    )
    conflicting = {**FILM, "rtId": {"type": "literal", "value": "m/some_other_film"}}
    valid = {
        **FILM,
        "movieLabel": {"type": "literal", "value": "Valid film"},
        "rtId": {"type": "literal", "value": "m/valid_film"},
        "movie": {"type": "uri", "value": "http://www.wikidata.org/entity/Q101"},
    }

    class MixedWikidata(FakeWikidata):
        def query(self, query):
            self.queries.append(query)
            return [valid, conflicting] if "?genreLabel" in query else []

    result = WikidataCollector(db, MixedWikidata()).run_year(2020)

    assert result.films == 1
    assert result.skipped_conflicts == 1
    assert (
        db.execute("SELECT wikidata_qid FROM films WHERE rt_slug = 'm/valid_film'").fetchone()[0]
        == "Q101"
    )
    assert db.execute("SELECT count(*) FROM films WHERE wikidata_qid = 'Q100'").fetchone()[0] == 0
    assert "skipping Wikidata film Q100" in caplog.text


def test_collector_deterministically_skips_duplicate_rt_id_and_reruns(db):
    duplicate_b = {
        **FILM,
        "movieLabel": {"type": "literal", "value": "Film B"},
        "rtId": {"type": "literal", "value": "m/shared_rt_id"},
        "movie": {"type": "uri", "value": "http://www.wikidata.org/entity/Q101"},
    }
    duplicate_a = {
        **FILM,
        "movieLabel": {"type": "literal", "value": "Film A"},
        "rtId": {"type": "literal", "value": "m/shared_rt_id"},
        "movie": {"type": "uri", "value": "http://www.wikidata.org/entity/Q100"},
    }

    class DuplicateIdWikidata(FakeWikidata):
        def query(self, query):
            self.queries.append(query)
            return [duplicate_b, duplicate_a] if "?genreLabel" in query else []

    collector = WikidataCollector(db, DuplicateIdWikidata())
    first = collector.run_year(2020)
    second = collector.run_year(2020)

    assert first.films == second.films == 1
    assert first.skipped_conflicts == second.skipped_conflicts == 1
    assert (
        db.execute("SELECT wikidata_qid FROM films WHERE rt_slug = 'm/shared_rt_id'").fetchone()[0]
        == "Q100"
    )
    assert db.execute("SELECT count(*) FROM films").fetchone()[0] == 1


def test_credits_only_loads_qids_from_requested_year_without_films_query(db):
    db.executemany(
        """INSERT INTO films (title, release_year, wikidata_qid, rt_slug, created_at)
           VALUES (?, ?, ?, ?, ?)""",
        [
            ("2020 film", 2020, "Q100", "m/rt_2020", "2026-12-02T00:00:00Z"),
            ("2021 film", 2021, "Q101", "m/rt_2021", "2026-12-02T00:00:00Z"),
        ],
    )
    client = FakeWikidata()

    result = WikidataCollector(db, client).run_year(2020, credits_only=True)

    assert result.films == 1
    assert result.people == 2
    assert result.film_people == 2
    assert result.genres == 0
    assert len(client.queries) == 1
    assert "VALUES ?movie { wd:Q100 }" in client.queries[0]
    assert "Q101" not in client.queries[0]
    assert "?genreLabel" not in client.queries[0]


def test_client_sets_user_agent_and_archives_raw_response(tmp_path):
    saved = []

    def handler(request):
        assert request.url.path == httpx.URL(ENDPOINT).path
        assert request.url.host == httpx.URL(ENDPOINT).host
        assert request.url.params["query"] == "SELECT * WHERE {}"
        assert request.url.params["format"] == "json"
        assert request.headers["User-Agent"] == USER_AGENT
        return httpx.Response(
            200,
            json={"results": {"bindings": []}},
            request=request,
        )

    client = WikidataClient(
        tmp_path,
        transport=httpx.MockTransport(handler),
        on_fetch=saved.append,
        min_interval_s=0,
        sleep=lambda _: None,
    )
    try:
        assert client.query("SELECT * WHERE {}") == []
    finally:
        client.close()

    assert len(saved) == 1
    raw_path = tmp_path / saved[0].file_path
    with gzip.open(raw_path, "rt", encoding="utf-8") as response:
        assert json.load(response) == {"results": {"bindings": []}}


def test_client_posts_long_queries_and_saves_the_query_text(tmp_path):
    saved = []
    query = "x" * (MAX_GET_QUERY_LENGTH + 1)

    def handler(request):
        assert request.method == "POST"
        assert query.encode() in request.content
        return httpx.Response(200, json={"results": {"bindings": []}}, request=request)

    client = WikidataClient(
        tmp_path,
        transport=httpx.MockTransport(handler),
        on_fetch=saved.append,
        min_interval_s=0,
        sleep=lambda _: None,
    )
    try:
        assert client.query(query) == []
    finally:
        client.close()

    request_path = tmp_path / saved[0].file_path.replace("_response.json.gz", "_request.sparql")
    assert request_path.read_text(encoding="utf-8") == query


def test_client_uses_longer_backoff_for_rate_limits(tmp_path):
    sleeps = []
    requests = []

    def handler(request):
        requests.append(request)
        if len(requests) < 3:
            return httpx.Response(429, request=request)
        return httpx.Response(200, json={"results": {"bindings": []}}, request=request)

    client = WikidataClient(
        tmp_path,
        transport=httpx.MockTransport(handler),
        min_interval_s=0,
        max_retries=2,
        backoff_s=1,
        sleep=sleeps.append,
    )
    try:
        assert client.query("SELECT * WHERE {}") == []
    finally:
        client.close()

    assert sleeps == [30, 60]
    assert len(requests) == 3


def test_client_reports_http_errors_without_exposing_the_full_query_url(tmp_path):
    client = WikidataClient(
        tmp_path,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(400, text="bad query", request=request)
        ),
        min_interval_s=0,
        sleep=lambda _: None,
    )
    try:
        with pytest.raises(WikidataError, match="HTTP 400: bad query") as error:
            client.query("SELECT * WHERE {}")
    finally:
        client.close()

    assert error.value.status_code == 400
    assert "SELECT" not in str(error.value)


def test_init_db_migrates_release_date_column(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as old:
        old.executescript(
            """CREATE TABLE films (
                   film_id INTEGER PRIMARY KEY,
                   title TEXT NOT NULL,
                   release_year INTEGER,
                   wide_release_date TEXT,
                   mpaa_rating TEXT,
                   runtime_min INTEGER,
                   distributor TEXT,
                   wikidata_qid TEXT UNIQUE,
                   rt_slug TEXT UNIQUE,
                   kaggle_id TEXT UNIQUE,
                   created_at TEXT NOT NULL
               );"""
        )

    init_db(path)
    with closing(get_connection(path)) as migrated:
        columns = {row["name"] for row in migrated.execute("PRAGMA table_info(films)")}
    assert "release_date" in columns
