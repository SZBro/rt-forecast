import csv
import gzip
import hashlib

import pytest

from rt_forecast.collectors.kaggle import (
    _gzip_csv,
    import_kaggle_dataset,
    main,
    normalize_label,
)
from rt_forecast.db.db import get_connection, init_db


def write_movies(path):
    with path.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(
            dst,
            fieldnames=[
                "rotten_tomatoes_link",
                "movie_title",
                "original_release_date",
                "content_rating",
                "runtime",
                "production_company",
                "genres",
                "tomatometer_rating",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "rotten_tomatoes_link": "m/test-film",
                "movie_title": "Test Film",
                "original_release_date": "2020-05-01",
                "content_rating": "PG-13",
                "runtime": "100",
                "production_company": "Test Studios",
                "genres": "Drama, Mystery",
                "tomatometer_rating": "67",
            }
        )


def write_reviews(path):
    with path.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(
            dst,
            fieldnames=[
                "rotten_tomatoes_link",
                "critic_name",
                "top_critic",
                "publisher_name",
                "review_type",
                "review_score",
                "review_date",
                "review_content",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "rotten_tomatoes_link": "m/test-film",
                "critic_name": "Alice",
                "top_critic": "True",
                "publisher_name": "Example News",
                "review_type": "Fresh",
                "review_score": "4/5",
                "review_date": "2020-04-20",
                "review_content": "Good.",
            }
        )
        writer.writerow(
            {
                "rotten_tomatoes_link": "m/test-film",
                "critic_name": "Bob",
                "top_critic": "False",
                "publisher_name": "Example News",
                "review_type": "Fresh",
                "review_score": "B+",
                "review_date": "2020-04-21",
                "review_content": "Also good.",
            }
        )
        writer.writerow(
            {
                "rotten_tomatoes_link": "m/test-film",
                "critic_name": "Alice",
                "top_critic": "False",
                "publisher_name": "Example News",
                "review_type": "Rotten",
                "review_score": "2/5",
                "review_date": "2020-04-22",
                "review_content": "Not good.",
            }
        )


def write_empty_movies(path):
    with path.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow(
            [
                "rotten_tomatoes_link",
                "movie_title",
                "original_release_date",
                "content_rating",
                "runtime",
                "production_company",
                "genres",
                "tomatometer_rating",
            ]
        )


def test_normalize_label():
    assert normalize_label("Fresh") == "fresh"
    assert normalize_label(" unknown ") is None
    assert normalize_label("Rotten") == "rotten"


def test_gzip_csv_streams_and_returns_compressed_digest(tmp_path):
    source = tmp_path / "input.csv"
    raw_dir = tmp_path / "raw"
    source.write_bytes(b"header\nvalue\n")

    relative, digest, byte_size = _gzip_csv(source, raw_dir)
    compressed = (raw_dir / relative).read_bytes()

    assert gzip.decompress(compressed) == source.read_bytes()
    assert compressed[4:8] == b"\x00\x00\x00\x00"
    assert digest == hashlib.sha256(compressed).hexdigest()
    assert byte_size == len(compressed)


def test_kaggle_import_skips_duplicate_review_keys(tmp_path):
    movies_csv = tmp_path / "movies.csv"
    reviews_csv = tmp_path / "reviews.csv"
    db_path = tmp_path / "rt.db"
    raw_dir = tmp_path / "raw"
    write_movies(movies_csv)
    write_reviews(reviews_csv)

    result = import_kaggle_dataset(movies_csv, reviews_csv, db_path, raw_dir)
    raw_files = {
        path: (raw_dir / path).read_bytes()
        for path in ("kaggle/movies.csv.gz", "kaggle/reviews.csv.gz")
    }
    with get_connection(db_path) as conn:
        raw_hashes = {
            row["file_path"]: row["sha256"]
            for row in conn.execute("SELECT file_path, sha256 FROM raw_fetches")
        }

    rerun_result = import_kaggle_dataset(movies_csv, reviews_csv, db_path, raw_dir)

    assert result["csv_movies"] == 1
    assert result["csv_reviews"] == 3
    assert result["inserted_reviews"] == 2
    assert result["skipped_duplicate_reviews"] == 1
    assert result["kaggle_reviews"] == 2
    assert result["inserted_genres"] == 2
    assert rerun_result["db_movies"] == result["db_movies"]
    assert rerun_result["db_reviews"] == result["db_reviews"]
    assert rerun_result["kaggle_reviews"] == result["kaggle_reviews"]
    assert rerun_result["inserted_movies"] == 0
    assert rerun_result["inserted_reviews"] == 0

    assert {path: (raw_dir / path).read_bytes() for path in raw_files} == raw_files

    with get_connection(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM raw_fetches").fetchone()[0] == 2
        rerun_hashes = {
            row["file_path"]: row["sha256"]
            for row in conn.execute("SELECT file_path, sha256 FROM raw_fetches")
        }
        assert rerun_hashes == raw_hashes
        for path, digest in rerun_hashes.items():
            assert hashlib.sha256((raw_dir / path).read_bytes()).hexdigest() == digest
        film = conn.execute(
            "SELECT title, release_year, release_date, distributor, kaggle_id FROM films"
        ).fetchone()
        assert film["title"] == "Test Film"
        assert film["release_year"] == 2020
        assert film["release_date"] == "2020-05-01"
        assert film["distributor"] is None
        assert film["kaggle_id"] == "m/test-film"

        reviews = conn.execute(
            "SELECT rt_label, published_date, source, critic_name FROM reviews ORDER BY review_id"
        ).fetchall()
        assert [review["rt_label"] for review in reviews] == ["fresh", "fresh"]
        assert all(review["source"] == "kaggle" for review in reviews)
        assert all(review["published_date"] for review in reviews)
        assert [review["critic_name"] for review in reviews] == ["Alice", "Bob"]
        assert sum(review["critic_name"] == "Alice" for review in reviews) == 1

        fresh_count = conn.execute(
            "SELECT COUNT(*) FROM reviews WHERE rt_label = 'fresh'"
        ).fetchone()[0]
        fresh_percentage = round(100 * fresh_count / len(reviews))
        assert fresh_percentage == 100


@pytest.mark.parametrize(
    ("include_movie_row", "existing_release_date"),
    [(True, None), (True, "2019-10-10"), (False, None)],
)
def test_kaggle_import_reuses_existing_rt_slug_film(
    tmp_path, include_movie_row, existing_release_date
):
    movies_csv = tmp_path / "movies.csv"
    reviews_csv = tmp_path / "reviews.csv"
    db_path = tmp_path / "rt.db"
    raw_dir = tmp_path / "raw"
    if include_movie_row:
        write_movies(movies_csv)
    else:
        write_empty_movies(movies_csv)
    write_reviews(reviews_csv)

    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """INSERT INTO films (title, release_date, wide_release_date, rt_slug, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (
                "Wikidata Test Film",
                existing_release_date,
                "2020-05-02",
                "m/test-film",
                "2026-12-08T00:00:00Z",
            ),
        )

    result = import_kaggle_dataset(movies_csv, reviews_csv, db_path, raw_dir)

    assert result["inserted_movies"] == 0
    assert result["inserted_stub_movies"] == 0
    with get_connection(db_path) as conn:
        films = conn.execute(
            "SELECT title, release_date, wide_release_date, rt_slug, kaggle_id FROM films"
        ).fetchall()
        assert len(films) == 1
        assert films[0]["title"] == "Wikidata Test Film"
        assert films[0]["release_date"] == (
            existing_release_date or ("2020-05-01" if include_movie_row else None)
        )
        assert films[0]["wide_release_date"] == "2020-05-02"
        assert films[0]["rt_slug"] == "m/test-film"
        assert films[0]["kaggle_id"] == "m/test-film"
        assert (
            conn.execute("SELECT COUNT(*) FROM reviews WHERE source = 'kaggle'").fetchone()[0] == 2
        )


def test_main_reports_created_unknown_title_placeholders(tmp_path, monkeypatch, capsys):
    movies_csv = tmp_path / "movies.csv"
    reviews_csv = tmp_path / "reviews.csv"
    db_path = tmp_path / "rt.db"
    raw_dir = tmp_path / "raw"
    write_movies(movies_csv)
    write_reviews(reviews_csv)
    with reviews_csv.open("a", encoding="utf-8", newline="") as dst:
        csv.writer(dst).writerow(
            [
                "m/unknown-film",
                "Unknown Critic",
                "False",
                "Example News",
                "Fresh",
                "4/5",
                "2020-04-23",
                "Another review.",
            ]
        )
    monkeypatch.setattr(
        "sys.argv",
        [
            "rt-import-kaggle",
            "--movies",
            str(movies_csv),
            "--reviews",
            str(reviews_csv),
            "--db",
            str(db_path),
            "--raw-dir",
            str(raw_dir),
        ],
    )

    main()

    output = capsys.readouterr().out
    assert "Created 1 placeholder films with title 'Unknown Kaggle title'." in output
    assert "Skipped 1 duplicate reviews." in output
