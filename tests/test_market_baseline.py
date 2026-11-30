"""Tests for the market baseline. The database is temporary."""

from contextlib import closing

import pytest

from rt_forecast.db.db import get_connection, init_db
from rt_forecast.models.market_baseline import market_forecasts, price_at, summarize

NOW = "2026-11-29T00:00:00Z"
SETTLES = "2026-08-24T14:00:00Z"  # a dev Monday


@pytest.fixture
def conn(tmp_path):
    with closing(get_connection(init_db(tmp_path / "rt.db"))) as conn:
        conn.execute(
            "INSERT INTO raw_fetches (source, url, fetched_at, status_code, file_path, sha256, "
            "byte_size) VALUES ('kalshi', 'test', ?, 200, 'test.json.gz', 'x', 0)",
            (NOW,),
        )
        yield conn


def add_market(conn, ticker, threshold, result, settles_at=SETTLES):
    conn.execute(
        """
        INSERT INTO markets (ticker, event_ticker, series_ticker, threshold, strike_type,
                             close_at, settles_at, result, first_seen_at, updated_at)
        VALUES (?, ?, 'KXRT', ?, 'greater', ?, ?, ?, ?, ?)
        """,
        (ticker, ticker.rsplit("-", 1)[0], threshold, settles_at, settles_at, result, NOW, NOW),
    )


def add_candle(conn, ticker, ts, bid, ask, last=None):
    conn.execute(
        """
        INSERT INTO price_snapshots (ticker, ts, yes_bid, yes_ask, last_price, source, raw_fetch_id)
        VALUES (?, ?, ?, ?, ?, 'candlestick', 1)
        """,
        (ticker, ts, bid, ask, last),
    )


def test_price_at_never_uses_a_later_candle(conn):
    add_market(conn, "KXRT-A-60", 60, "yes")
    add_candle(conn, "KXRT-A-60", "2026-08-23T13:00:00Z", 0.40, 0.44)
    add_candle(conn, "KXRT-A-60", "2026-08-23T15:00:00Z", 0.90, 0.94)  # after as_of
    p, source, ts = price_at(conn, "KXRT-A-60", "2026-08-23T14:00:00Z")
    assert (p, source, ts) == (pytest.approx(0.42), "mid", "2026-08-23T13:00:00Z")


def test_candle_ending_exactly_at_as_of_counts(conn):
    # A candle's ts is the end of its hour, so at that moment its prices are known.
    add_market(conn, "KXRT-A-60", 60, "yes")
    add_candle(conn, "KXRT-A-60", "2026-08-23T14:00:00Z", 0.40, 0.44)
    assert price_at(conn, "KXRT-A-60", "2026-08-23T14:00:00Z")[2] == "2026-08-23T14:00:00Z"


def test_wide_spread_falls_back_to_last_trade(conn):
    add_market(conn, "KXRT-A-60", 60, "yes")
    add_candle(conn, "KXRT-A-60", "2026-08-23T13:00:00Z", 0.0, 1.0, last=0.83)  # empty book
    assert price_at(conn, "KXRT-A-60", "2026-08-23T14:00:00Z")[:2] == (0.83, "last")


def test_no_price_at_all_returns_none(conn):
    add_market(conn, "KXRT-A-60", 60, "yes")
    assert price_at(conn, "KXRT-A-60", "2026-08-23T14:00:00Z") is None
    add_candle(conn, "KXRT-A-60", "2026-08-23T13:00:00Z", 0.0, 1.0, last=None)
    assert price_at(conn, "KXRT-A-60", "2026-08-23T14:00:00Z") is None


def test_market_forecasts_24h_before(conn):
    add_market(conn, "KXRT-A-60", 60, "yes")
    add_market(conn, "KXRT-A-80", 80, "no")
    add_market(conn, "KXRT-A-90", 90, "no")  # added late: no candle 24h before
    add_market(conn, "KXRT-A-95", 95, None)  # unsettled: not scored
    add_candle(conn, "KXRT-A-60", "2026-08-23T10:00:00Z", 0.88, 0.92)
    add_candle(conn, "KXRT-A-80", "2026-08-23T14:00:00Z", 0.18, 0.22)
    add_candle(conn, "KXRT-A-80", "2026-08-24T12:00:00Z", 0.02, 0.04)  # after as_of
    add_candle(conn, "KXRT-A-90", "2026-08-24T09:00:00Z", 0.01, 0.03)  # after as_of

    forecasts, missing = market_forecasts(conn, ["KXRT-A"], hours_before=24)
    assert missing == 1
    by_ticker = {f.ticker: f for f in forecasts}
    assert set(by_ticker) == {"KXRT-A-60", "KXRT-A-80"}

    a60 = by_ticker["KXRT-A-60"]
    assert a60.as_of == "2026-08-23T14:00:00Z"
    assert (a60.p, a60.y, a60.age_hours) == (pytest.approx(0.90), 1, 4.0)
    a80 = by_ticker["KXRT-A-80"]
    assert (a80.p, a80.y, a80.age_hours) == (pytest.approx(0.20), 0, 0.0)


def test_never_reads_prices_after_trading_closes(conn):
    # Closed early: close_at before settles_at - 24h, so as_of moves back to close_at.
    conn.execute(
        """
        INSERT INTO markets (ticker, event_ticker, series_ticker, threshold, close_at,
                             settles_at, result, first_seen_at, updated_at)
        VALUES ('KXRT-B-50', 'KXRT-B', 'KXRT', 50, '2026-08-20T00:00:00Z', ?, 'yes', ?, ?)
        """,
        (SETTLES, NOW, NOW),
    )
    add_candle(conn, "KXRT-B-50", "2026-08-19T23:00:00Z", 0.60, 0.64)
    add_candle(conn, "KXRT-B-50", "2026-08-21T00:00:00Z", 0.0, 1.0, last=0.99)  # after close
    (forecast,), _ = market_forecasts(conn, ["KXRT-B"], hours_before=24)
    assert forecast.as_of == "2026-08-20T00:00:00Z"
    assert forecast.p == pytest.approx(0.62)


def test_summarize_counts_films_and_contested(conn):
    for film, p, y in [("KXRT-A", 0.97, 1), ("KXRT-A", 0.50, 0), ("KXRT-B", 0.02, 0)]:
        ticker = f"{film}-{int(p * 100)}"
        add_market(conn, ticker, 50, "yes" if y else "no")
        add_candle(conn, ticker, "2026-08-23T13:00:00Z", p, p)
    forecasts, missing = market_forecasts(conn, ["KXRT-A", "KXRT-B"], hours_before=24)
    s = summarize(forecasts, 24, missing)
    assert (s.n_markets, s.n_films, s.n_missing, s.n_contested) == (3, 2, 0, 1)
    assert s.brier_contested == pytest.approx(0.25)
    assert s.brier_ci[0] <= s.brier <= s.brier_ci[1]
