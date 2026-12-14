"""Tests for the simulated trader. The database is temporary; nothing talks to Kalshi."""

from contextlib import closing
from datetime import timedelta

import pytest

from rt_forecast.db.db import get_connection, init_db, to_utc_iso
from rt_forecast.trading.cli import main as cli_main
from rt_forecast.trading.rules import (
    Offer,
    Quote,
    TraderConfig,
    decide,
    edge_after_fees,
    kelly_fraction,
    size_order,
    trading_fee,
)
from rt_forecast.trading.sim import SimTrader, _parse

NOW = "2026-11-29T00:00:00Z"
SETTLES = "2026-08-24T14:00:00Z"  # a dev Monday
AS_OF = "2026-08-23T14:00:00Z"
BIG = TraderConfig(max_trade_dollars=1e9, max_market_dollars=1e9, max_total_dollars=1e9)


# --- fee ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("contracts", "price", "fee"),
    [
        (100, 0.50, 1.75),  # 0.07 * 100 * 0.25 = 1.75 exactly: no extra cent from float noise
        (100, 0.10, 0.63),  # 0.63 exactly
        (100, 0.90, 0.63),  # symmetric in P and 1 - P
        (1, 0.50, 0.02),  # 0.0175 rounds UP to 2 cents
        (1, 0.01, 0.01),  # tiny fees still cost a cent
        (10, 0.37, 0.17),  # 0.163 -> 0.17
        (0, 0.50, 0.0),
    ],
)
def test_fee_matches_kalshi_formula(contracts, price, fee):
    assert trading_fee(contracts, price) == pytest.approx(fee)


def test_edge_counts_the_fee():
    # p 0.60, ask 0.50, 1 contract: 0.10 - 0.02 fee
    assert edge_after_fees(0.60, 0.50, 1) == pytest.approx(0.08)


# --- Kelly and caps ------------------------------------------------------------


def test_kelly_fraction():
    assert kelly_fraction(0.60, 0.50) == pytest.approx(0.20)  # (0.6 - 0.5) / 0.5
    assert kelly_fraction(0.40, 0.50) == 0.0  # no edge, no bet
    assert kelly_fraction(0.90, 1.0) == 0.0


def test_quarter_kelly_size():
    offer = Offer("yes", 0.50, depth=10_000, win_prob=0.60)
    order = size_order(offer, cash=1000, market_room=1e9, total_room=1e9, cfg=BIG)
    unit = 0.50 + 0.07 * 0.25  # price + fee per contract
    expected_budget = 0.25 * (0.60 - unit) / (1 - unit) * 1000
    assert order.cost <= expected_budget + 1e-9
    assert order.contracts == pytest.approx(expected_budget / unit, abs=1)
    assert order.status == "filled"


@pytest.mark.parametrize(
    ("cfg_kwargs", "cap"),
    [
        ({"max_trade_dollars": 20}, 20),
        ({"max_market_dollars": 15}, 15),
        ({"max_total_dollars": 10}, 10),
    ],
)
def test_caps_limit_cost(cfg_kwargs, cap):
    cfg = TraderConfig(
        **{"max_trade_dollars": 1e9, "max_market_dollars": 1e9, "max_total_dollars": 1e9}
        | cfg_kwargs
    )
    quote = Quote("T", AS_OF, 0.48, 0.50, 10_000, 10_000)
    order, _ = decide(
        0.80, quote, cash=1000, market_room=cfg.max_market_dollars,
        total_room=cfg.max_total_dollars, cfg=cfg,
    )
    assert 0 < order.cost <= cap


def test_never_spends_more_cash_than_it_has():
    offer = Offer("yes", 0.50, depth=10_000, win_prob=0.99)
    order = size_order(offer, cash=3.0, market_room=1e9, total_room=1e9, cfg=BIG)
    assert order.cost <= 3.0


# --- decision ------------------------------------------------------------------


def test_no_trade_below_margin():
    quote = Quote("T", AS_OF, 0.48, 0.50, 100, 100)
    # edge 0.52 - 0.50 - fee 0.0175 = 0.0025, under the 0.03 margin
    assert decide(0.52, quote, 1000, 100, 500, TraderConfig()) == (None, "no_edge")
    # same on the NO side: 1 - 0.48 = 0.52 to buy NO
    assert decide(0.46, quote, 1000, 100, 500, TraderConfig()) == (None, "no_edge")


def test_buys_yes_at_the_ask_and_no_at_one_minus_bid():
    quote = Quote("T", AS_OF, 0.40, 0.45, 100, 100)
    yes, _ = decide(0.60, quote, 1000, 100, 500, TraderConfig())
    assert (yes.side, yes.price) == ("yes", 0.45)
    no, _ = decide(0.25, quote, 1000, 100, 500, TraderConfig())
    assert (no.side, no.price) == ("no", pytest.approx(0.60))


def test_empty_book_side_is_not_tradable():
    # ask 1.00 = nobody selling YES; bid 0 = nobody buying it
    quote = Quote("T", AS_OF, 0.0, 1.0, 0, 0)
    assert decide(0.99, quote, 1000, 100, 500, TraderConfig())[1] == "no_edge"


def test_fill_never_exceeds_book():
    quote = Quote("T", AS_OF, 0.40, 0.45, yes_bid_size=7.0, yes_ask_size=3.6)
    order, _ = decide(0.90, quote, 1000, 100, 500, TraderConfig())
    assert order.contracts == 3 and order.book_size == 3  # 3.6 rounds down
    assert order.status == "partial"


def test_unknown_depth_needs_an_assumption():
    quote = Quote("T", AS_OF, 0.40, 0.45)  # a candle: no sizes
    assert decide(0.90, quote, 1000, 100, 500, TraderConfig()) == (None, "no_depth")
    order, _ = decide(0.90, quote, 1000, 100, 500, TraderConfig(assumed_depth=5))
    assert order.contracts <= 5


def test_fee_rounding_can_make_tiny_trades_not_worth_it():
    # 1 contract at 0.50: fee 0.02 eats most of a 0.05 edge, leaving < 0.03 margin
    offer = Offer("yes", 0.50, depth=1, win_prob=0.55)
    assert size_order(offer, 1000, 100, 500, TraderConfig(margin=0.04)) is None


# --- SimTrader (database) ------------------------------------------------------


@pytest.fixture
def conn(tmp_path):
    with closing(get_connection(init_db(tmp_path / "rt.db"))) as conn:
        conn.execute(
            "INSERT INTO raw_fetches (source, url, fetched_at, status_code, file_path, sha256, "
            "byte_size) VALUES ('kalshi', 'test', ?, 200, 'test.json.gz', 'x', 0)",
            (NOW,),
        )
        yield conn


def add_market(conn, ticker, result=None, settled_at=None, close_at=SETTLES):
    conn.execute(
        """
        INSERT INTO markets (ticker, event_ticker, series_ticker, threshold, strike_type,
                             close_at, settles_at, result, settled_at, first_seen_at, updated_at)
        VALUES (?, ?, 'KXRT', 60, 'greater', ?, ?, ?, ?, ?, ?)
        """,
        (ticker, ticker.rsplit("-", 1)[0], close_at, SETTLES, result, settled_at, NOW, NOW),
    )


def add_snapshot(conn, ticker, ts, bid, ask, bid_size=None, ask_size=None, source="live"):
    conn.execute(
        """
        INSERT INTO price_snapshots (ticker, ts, yes_bid, yes_ask, yes_bid_size, yes_ask_size,
                                     last_price, source, raw_fetch_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
        """,
        (ticker, ts, bid, ask, bid_size, ask_size, ask, source),
    )


def trader(conn, cfg=None, run_id="run1"):
    return SimTrader(conn, cfg or TraderConfig(), run_id, "test-model")


def count(conn, table):
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_step_records_prediction_and_trade(conn):
    add_market(conn, "KXRT-A-60")
    add_snapshot(conn, "KXRT-A-60", "2026-08-23T13:50:00Z", 0.40, 0.45, 50, 50)
    res = trader(conn).step("KXRT-A-60", AS_OF, 0.70)
    assert res.outcome == "trade"
    row = conn.execute("SELECT * FROM trades").fetchone()
    assert (row["side"], row["fill_price"], row["placed_at"]) == ("yes", 0.45, AS_OF)
    assert row["contracts"] <= row["book_size"] == 50
    assert row["fee"] == trading_fee(row["contracts"], 0.45)
    pred = conn.execute("SELECT * FROM predictions").fetchone()
    assert (pred["prob_raw"], pred["market_yes_ask"]) == (0.70, 0.45)


def test_rerun_creates_no_duplicates(conn):
    add_market(conn, "KXRT-A-60")
    add_snapshot(conn, "KXRT-A-60", "2026-08-23T13:50:00Z", 0.40, 0.45, 50, 50)
    assert trader(conn).step("KXRT-A-60", AS_OF, 0.70).outcome == "trade"
    # A "restart": a new SimTrader object, same run and decision.
    assert trader(conn).step("KXRT-A-60", AS_OF, 0.70).outcome == "duplicate"
    assert count(conn, "trades") == 1 and count(conn, "predictions") == 1


def test_rerun_with_a_different_probability_is_refused(conn):
    add_market(conn, "KXRT-A-60")
    add_snapshot(conn, "KXRT-A-60", "2026-08-23T13:50:00Z", 0.40, 0.45, 50, 50)
    trader(conn).step("KXRT-A-60", AS_OF, 0.70)
    with pytest.raises(ValueError, match="new run_id"):
        trader(conn).step("KXRT-A-60", AS_OF, 0.75)


def test_stale_price_is_skipped(conn):
    add_market(conn, "KXRT-A-60")
    add_snapshot(conn, "KXRT-A-60", "2026-08-23T13:00:00Z", 0.40, 0.45, 50, 50)  # 60 min old
    assert trader(conn).step("KXRT-A-60", AS_OF, 0.90).outcome == "stale"
    assert count(conn, "trades") == 0
    fresh = TraderConfig(max_quote_age=timedelta(hours=2))
    assert trader(conn, fresh, "run2").step("KXRT-A-60", AS_OF, 0.90).outcome == "trade"


def test_never_reads_a_later_price(conn):
    add_market(conn, "KXRT-A-60")
    add_snapshot(conn, "KXRT-A-60", "2026-08-23T14:05:00Z", 0.40, 0.45, 50, 50)  # after as_of
    assert trader(conn).step("KXRT-A-60", AS_OF, 0.90).outcome == "no_quote"


def test_no_trade_after_close(conn):
    add_market(conn, "KXRT-A-60", close_at="2026-08-23T13:55:00Z")
    add_snapshot(conn, "KXRT-A-60", "2026-08-23T13:50:00Z", 0.40, 0.45, 50, 50)
    assert trader(conn).step("KXRT-A-60", AS_OF, 0.90).outcome == "closed"


def test_market_cap_holds_across_steps_and_restarts(conn):
    cfg = TraderConfig(max_trade_dollars=8, max_market_dollars=10)
    add_market(conn, "KXRT-A-60")
    times = ["2026-08-23T13:00:00Z", "2026-08-23T13:15:00Z", "2026-08-23T13:30:00Z"]
    for ts in times:
        add_snapshot(conn, "KXRT-A-60", ts, 0.40, 0.45, 1000, 1000)
    for ts in times:
        trader(conn, cfg).step("KXRT-A-60", ts, 0.90)  # new object each time = restart
    spent = conn.execute("SELECT SUM(contracts * fill_price + fee) FROM trades").fetchone()[0]
    assert 8 < spent <= 10


def test_settled_market_pays_back_into_cash(conn):
    cfg = TraderConfig(bankroll=100)
    add_market(conn, "KXRT-A-60", result="yes", settled_at="2026-08-23T13:20:00Z",
               close_at="2026-08-23T13:10:00Z")
    add_snapshot(conn, "KXRT-A-60", "2026-08-23T13:00:00Z", 0.40, 0.45, 10, 10)
    res = trader(conn, cfg).step("KXRT-A-60", "2026-08-23T13:05:00Z", 0.90)
    n, cost = res.order.contracts, res.order.cost
    before = trader(conn, cfg).positions("2026-08-23T13:10:00Z")
    after = trader(conn, cfg).positions("2026-08-23T13:30:00Z")
    assert before.cash == pytest.approx(100 - cost) and before.open_total == pytest.approx(cost)
    assert after.cash == pytest.approx(100 - cost + n) and after.open_total == 0


# --- CLI -----------------------------------------------------------------------


def test_cli_runs_on_dev_and_reruns_cleanly(conn, tmp_path, monkeypatch, capsys):
    add_market(conn, "KXRT-A-60", result="yes", settled_at=SETTLES)
    for h in range(1, 200):  # hourly candles for the week before settlement
        ts = to_utc_iso(_parse(SETTLES) - timedelta(hours=h))
        add_snapshot(conn, "KXRT-A-60", ts, 0.40, 0.45, source="candlestick")
    conn.commit()
    monkeypatch.setenv("RT_DB_PATH", str(tmp_path / "rt.db"))
    cli_main([])
    first = capsys.readouterr().out
    assert "trade 3," in first and "P&L" in first
    cli_main([])
    assert "trade 0, duplicate 3," in capsys.readouterr().out


def test_cli_migrates_an_older_database_first(conn, tmp_path, monkeypatch, capsys):
    """Chris's #59 review: a database from before calibrator_version must not break rt-sim-trade."""
    conn.execute("ALTER TABLE predictions DROP COLUMN calibrator_version")
    add_market(conn, "KXRT-A-60", result="yes", settled_at=SETTLES)
    for h in range(1, 200):
        ts = to_utc_iso(_parse(SETTLES) - timedelta(hours=h))
        add_snapshot(conn, "KXRT-A-60", ts, 0.40, 0.45, source="candlestick")
    conn.commit()
    monkeypatch.setenv("RT_DB_PATH", str(tmp_path / "rt.db"))
    cli_main([])
    assert "trade 3," in capsys.readouterr().out
