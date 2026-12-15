"""Tests for the dashboard's read-only queries (#42), on a small fixture database."""

import sqlite3
from contextlib import closing

import pytest

from rt_forecast.backtest import build_report
from rt_forecast.dashboard import queries as q
from rt_forecast.db.db import get_connection, init_db

NOW = "2026-11-29T00:00:00Z"

# event -> (title, settles_at, final score, thresholds). Splits: train / dev / test.
FILMS = {
    "KXRT-TR": ("Train Film Rotten Tomatoes score?", "2026-05-04T14:00:00Z", 70.0, (50,)),
    "KXRT-DV": ("Dev Film Rotten Tomatoes score?", "2026-08-24T14:00:00Z", 60.0, (50, 80)),
    "KXRT-TS": ("Test Film Rotten Tomatoes score?", "2026-10-19T14:00:00Z", 30.0, (50,)),
}
WEEK_BEFORE = "2026-08-17T14:00:00Z"  # 168h before the dev film settles
DAY_BEFORE = "2026-08-23T14:00:00Z"  # 24h before


def build(path):
    """Write the fixture with a normal connection, then close it: queries only read."""
    with closing(get_connection(init_db(path))) as conn, conn:
        for event, (title, settles, score, xs) in FILMS.items():
            for x in xs:
                conn.execute(
                    """
                    INSERT INTO markets (ticker, event_ticker, series_ticker, kalshi_title,
                        threshold, strike_type, close_at, settles_at, result, settlement_value,
                        settled_at, first_seen_at, updated_at)
                    VALUES (?, ?, 'KXRT', ?, ?, 'greater', ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (f"{event}-{x}", event, title, x, settles, settles,
                     "yes" if score > x else "no", score, settles, NOW, NOW),
                )  # fmt: skip
        candles = [
            ("KXRT-DV-50", "2026-08-17T13:00:00Z", 0.40, 0.50, None),  # mid 0.45
            ("KXRT-DV-50", "2026-08-23T13:00:00Z", 0.10, 0.90, 0.70),  # too wide: last 0.70
            ("KXRT-DV-80", "2026-08-17T13:00:00Z", 0.20, 0.30, None),  # mid 0.25
            ("KXRT-TS-50", "2026-10-12T13:00:00Z", 0.30, 0.40, None),
        ]
        conn.executemany(
            "INSERT INTO price_snapshots (ticker, ts, yes_bid, yes_ask, last_price, source) "
            "VALUES (?, ?, ?, ?, ?, 'candlestick')",
            candles,
        )
        preds = [
            ("KXRT-DV-50", WEEK_BEFORE, 0.6, 0.55),
            ("KXRT-DV-80", WEEK_BEFORE, 0.5, 0.40),
            ("KXRT-DV-50", DAY_BEFORE, 0.7, 0.65),
        ]
        for run_id, calibrated in (("bt-dev-raw", False), ("bt-dev-cal", True)):
            for ticker, as_of, raw, cal in preds:
                conn.execute(
                    """
                    INSERT INTO predictions (run_id, run_mode, ticker, as_of, model_version,
                        prob_raw, prob_calibrated, calibrator_version, created_at)
                    VALUES (?, 'backtest', ?, ?, 'prior-v1', ?, ?, ?, ?)
                    """,
                    (run_id, ticker, as_of, raw, cal if calibrated else None,
                     "cal-iso-v1-abc" if calibrated else None, NOW),
                )  # fmt: skip
        conn.execute(
            "INSERT INTO predictions (run_id, run_mode, ticker, as_of, model_version, prob_raw, "
            "created_at) VALUES ('bt-test-x', 'backtest', 'KXRT-TS-50', ?, 'prior-v1', 0.6, ?)",
            ("2026-10-12T14:00:00Z", NOW),
        )
        pid = dict(
            conn.execute(
                "SELECT ticker || '@' || run_id, id FROM predictions WHERE as_of != ?",
                (DAY_BEFORE,),
            ).fetchall()
        )
        trades = [
            # buy YES 10 @ 0.50, fee 0.10, settles YES: 10 - 5.00 - 0.10 = +4.90
            (pid["KXRT-DV-50@bt-dev-raw"], "KXRT-DV-50", "yes", 10, 0.50, 0.10, WEEK_BEFORE),
            # buy NO 5 @ 0.70, fee 0.05, settles NO: 5 - 3.50 - 0.05 = +1.45
            (pid["KXRT-DV-80@bt-dev-raw"], "KXRT-DV-80", "no", 5, 0.70, 0.05, WEEK_BEFORE),
            # buy YES 4 @ 0.40 on the test film, settles NO: -1.60 - 0.04
            (pid["KXRT-TS-50@bt-test-x"], "KXRT-TS-50", "yes", 4, 0.40, 0.04, NOW),
        ]
        for prediction_id, ticker, side, n, price, fee, placed in trades:
            conn.execute(
                """
                INSERT INTO trades (prediction_id, ticker, side, action, contracts, book_size,
                    limit_price, fill_price, fee, trade_key, status, placed_at, filled_at)
                VALUES (?, ?, ?, 'buy', ?, 25, ?, ?, ?, ?, 'filled', ?, ?)
                """,
                (prediction_id, ticker, side, n, price, price, fee,
                 f"{prediction_id}:{side}:buy", placed, placed),
            )  # fmt: skip
    return path


@pytest.fixture
def db(tmp_path):
    return build(tmp_path / "rt.db")


@pytest.fixture
def conn(db):
    with closing(q.connect_readonly(db)) as conn:
        yield conn


@pytest.fixture
def empty(tmp_path):
    path = init_db(tmp_path / "empty.db")
    with closing(q.connect_readonly(path)) as conn:
        yield conn


# --- Read-only connection -----------------------------------------------------------


def test_connection_cannot_write(conn):
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM markets")


def test_missing_database_is_not_created(tmp_path):
    with pytest.raises(FileNotFoundError):
        q.connect_readonly(tmp_path / "nope.db")
    assert not (tmp_path / "nope.db").exists()


def test_to_pacific_handles_daylight_saving():
    import pandas as pd

    out = q.to_pacific(pd.Series(["2026-08-24T14:00:00Z", "2026-11-30T15:00:00Z"]))
    assert [t.strftime("%H:%M %Z") for t in out] == ["07:00 PDT", "07:00 PST"]


# --- Test split stays hidden (rule 4) -----------------------------------------------------


def test_films_hide_test_split_unless_asked(conn):
    shown = q.films(conn)
    assert list(shown["event"]) == ["KXRT-DV", "KXRT-TR"]  # newest first
    assert dict(zip(shown["event"], shown["title"], strict=True)) == {
        "KXRT-DV": "Dev Film",
        "KXRT-TR": "Train Film",
    }
    assert "KXRT-TS" in set(q.films(conn, show_test=True)["event"])


def test_runs_touching_test_films_are_hidden(conn):
    assert set(q.runs(conn)["run_id"]) == {"bt-dev-raw", "bt-dev-cal"}
    assert "bt-test-x" in set(q.runs(conn, show_test=True)["run_id"])


def test_overview_counts_without_test_results(conn):
    o = q.overview(conn)
    assert o["markets"] == 4
    assert o["films"] == 3
    assert o["films_linked"] == 0
    assert o["splits"] == {"train": 1, "dev": 1, "test": 1, "live": 0, "unknown": 0}
    assert o["runs"] == 2  # the test run is not counted
    assert o["trades"] == 2


# --- Film view --------------------------------------------------------------------------


def test_price_uses_midpoint_or_last_when_spread_is_wide(conn):
    prices = q.price_history(conn, "KXRT-DV-50")
    assert list(prices["price"]) == pytest.approx([0.45, 0.70])


def test_film_predictions_and_trades(conn):
    preds = q.predictions_for(conn, "KXRT-DV-50", "bt-dev-cal")
    assert list(preds["prob_raw"]) == [0.6, 0.7]
    assert list(preds["prob_calibrated"]) == [0.55, 0.65]
    trades = q.trades_for(conn, "bt-dev-raw", "KXRT-DV-50")
    assert list(trades["pnl"]) == pytest.approx([4.90])
    assert q.trades_for(conn, "bt-dev-cal", "KXRT-DV-50").empty


def test_unsettled_trade_has_no_pnl(db):
    with closing(sqlite3.connect(db)) as w, w:
        w.execute("UPDATE markets SET result = NULL WHERE ticker = 'KXRT-DV-80'")
    with closing(q.connect_readonly(db)) as conn:
        trades = q.trades_for(conn, "bt-dev-raw")
        assert trades["pnl"].isna().sum() == 1
        assert q.running_pnl(conn, "bt-dev-raw")["cum_pnl"].tolist() == pytest.approx([4.90])
        s = q.backtest_summary(conn, "bt-dev-raw", with_ci=False)
        # Spent counts the open NO position too (5 x 0.70 + 0.05); the return uses settled spend.
        assert s["spent"] == pytest.approx(5.10 + 3.55)
        assert s["spent_open"] == pytest.approx(3.55)
        assert s["return_on_spent"] == pytest.approx(4.90 / 5.10)
        assert s["films"].set_index("event").loc["KXRT-DV", "spent"] == pytest.approx(8.65)


# --- Backtest view -----------------------------------------------------------------------


def test_running_pnl_matches_summary_and_report(conn):
    pnl = q.running_pnl(conn, "bt-dev-raw")
    assert pnl["cum_pnl"].tolist() == pytest.approx([4.90, 6.35])
    s = q.backtest_summary(conn, "bt-dev-raw")
    assert s["pnl"] == pytest.approx(6.35)
    assert s["trades"] == 2
    report = build_report(conn, "bt-dev-raw", 1, {})
    assert s["pnl"] == pytest.approx(report.pnl)
    assert s["spent"] == pytest.approx(report.spent) == pytest.approx(5.10 + 3.55)
    assert s["spent_open"] == 0


def test_brier_by_horizon(conn):
    b = q.backtest_summary(conn, "bt-dev-raw")["brier"].set_index("before")
    assert list(b.index) == ["168h", "24h", "all"]
    # ours: (0.6-1)^2, (0.5-0)^2, (0.7-1)^2; market: 0.45, 0.25, 0.70 (last, spread too wide)
    assert b.loc["all", "brier_ours"] == pytest.approx((0.16 + 0.25 + 0.09) / 3)
    assert b.loc["all", "brier_market"] == pytest.approx((0.3025 + 0.0625 + 0.09) / 3)
    assert b.loc["24h", "markets"] == 1
    # the calibrated run is scored on the calibrated probability (what the trader used)
    c = q.backtest_summary(conn, "bt-dev-cal", with_ci=False)["brier"].set_index("before")
    assert c.loc["all", "brier_ours"] == pytest.approx((0.45**2 + 0.40**2 + 0.35**2) / 3)


def test_calibration_labels():
    assert q.calibration_label([]) == "raw (no calibration)"
    assert q.calibration_label([], gated=True) == "raw (no calibration) + safety gate"
    assert q.calibration_label(["cal-iso-v1-abc"]) == "isotonic cal-iso-v1-abc (in-sample)"
    folds = ["cal-platt-v1-x-fwd5-abc123", "cal-platt-v1-x-fwd6-def456"]
    assert q.calibration_label(folds) == "Platt cal-platt-v1-x (forward in time, 2 folds)"
    old = ["cal-platt-v1-x-lofo-KXRT-A", "cal-platt-v1-x-lofo-KXRT-B"]
    assert q.calibration_label(old) == (
        "Platt cal-platt-v1-x (leave-one-film-out, 2 folds: uses later films)"
    )


# --- Calibration view -------------------------------------------------------------------


def test_reliability_has_calibrated_curve_only_when_calibrated(conn):
    raw = q.calibration_points(conn, "bt-dev-raw")
    assert len(raw) == 3
    assert set(q.reliability(raw)["forecast"]) == {"raw", "market"}
    cal = q.calibration_points(conn, "bt-dev-cal")
    rel = q.reliability(cal)
    assert set(rel["forecast"]) == {"raw", "calibrated", "market"}
    assert rel.groupby("forecast")["n"].sum().to_dict() == {"raw": 3, "calibrated": 3, "market": 3}
    assert set(q.brier_by_forecast(cal)["forecast"]) == {"raw", "calibrated", "market"}


# --- Empty database ------------------------------------------------------------------------


def test_everything_works_on_an_empty_database(empty):
    o = q.overview(empty)
    assert o["markets"] == 0 and o["films"] == 0 and o["runs"] == 0
    assert q.films(empty).empty
    assert q.runs(empty).empty
    assert q.thresholds(empty, "KXRT-X").empty
    assert q.price_history(empty, "KXRT-X-50").empty
    assert q.running_pnl(empty, "none").empty
    s = q.backtest_summary(empty, "none")
    assert s["pnl"] == 0 and s["brier"].empty and s["return_on_spent"] is None
    points = q.calibration_points(empty, "none")
    assert q.reliability(points).empty and q.brier_by_forecast(points).empty


# --- The Streamlit page itself ---------------------------------------------------------------


@pytest.mark.parametrize("which", ["fixture", "empty"])
def test_app_renders_without_errors(which, db, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from rt_forecast.dashboard import APP

    path = db if which == "fixture" else init_db(tmp_path / "blank.db")
    monkeypatch.setattr("sys.argv", ["app.py", "--db", str(path)])
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    assert "KXRT-TS" not in text and "Test Film" not in text
