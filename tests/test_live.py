"""Tests for the live prediction job (#41). Temporary database only."""

import json
from contextlib import closing
from datetime import timedelta

import pytest
from test_backtest import TRAIN, add_film, iso_shift

from rt_forecast import live
from rt_forecast.db.db import get_connection, init_db
from rt_forecast.forecasters import PriorOnly
from rt_forecast.trading.gate import BUCKETS, Bucket, Gate, GateRule
from rt_forecast.trading.rules import TraderConfig
from rt_forecast.trading.sim import SimTrader

FIRST_SEEN = "2026-10-01T00:00:00Z"
SETTLES = "2026-12-14T15:00:00Z"  # live film L1: 3-day point is Dec 11 15:00
POINT_3D = "2026-12-11T15:00:00Z"
NOW = "2026-12-11T15:10:00Z"  # 10 minutes after the 3-day point
CFG = TraderConfig()  # live defaults: 30-minute stale limit, real book sizes


def add_market(conn, ticker, event, settles_at, open_at, close_at=None, threshold=60):
    conn.execute(
        """
        INSERT INTO markets (ticker, event_ticker, series_ticker, threshold, strike_type,
                             open_at, close_at, settles_at, first_seen_at, updated_at)
        VALUES (?, ?, 'KXRT', ?, 'greater', ?, ?, ?, ?, ?)
        """,
        (
            ticker,
            event,
            threshold,
            open_at,
            close_at or settles_at,
            settles_at,
            FIRST_SEEN,
            FIRST_SEEN,
        ),
    )


def snap(conn, ticker, ts, bid=0.40, ask=0.50, size=100):
    conn.execute(
        "INSERT INTO price_snapshots (ticker, ts, yes_bid, yes_ask, yes_bid_size, yes_ask_size, "
        "source) VALUES (?, ?, ?, ?, ?, ?, 'live')",
        (ticker, ts, bid, ask, size, size),
    )


def make_db(path, fresh=True):
    conn = get_connection(init_db(path))
    with conn:
        for event, (settles, score) in TRAIN.items():  # the prior learns from these
            add_film(conn, event, settles, score)
        add_film(conn, "KXRT-D1", "2026-08-24T14:00:00Z", 70.0)  # a dev film: never live
        for x in (50, 80):
            add_market(conn, f"KXRT-L1-{x}", "KXRT-L1", SETTLES, "2026-11-01T00:00:00Z", None, x)
            # 5 minutes before the decision point when fresh; an hour before when stale.
            snap(conn, f"KXRT-L1-{x}", iso_shift(POINT_3D, minutes=-5 if fresh else -60))
        # A live film whose markets only open after NOW, and one that already closed.
        add_market(conn, "KXRT-L2-60", "KXRT-L2", SETTLES, "2026-12-12T00:00:00Z")
        add_market(
            conn, "KXRT-L3-60", "KXRT-L3", SETTLES, "2026-11-01T00:00:00Z", "2026-12-10T00:00:00Z"
        )
        snap(conn, "KXRT-L2-60", iso_shift(POINT_3D, minutes=-5))
        snap(conn, "KXRT-L3-60", iso_shift(POINT_3D, minutes=-5))
    return conn


@pytest.fixture
def conn(tmp_path):
    with closing(make_db(tmp_path / "rt.db")) as conn:
        yield conn


def forecaster():
    return PriorOnly(n_sims=2000)


def rows(conn, run_id):
    preds = conn.execute(
        "SELECT ticker, as_of, prob_raw, market_yes_bid, market_yes_ask, price_snapshot_id, "
        "gate_version, gate_reason, run_mode FROM predictions WHERE run_id = ? "
        "ORDER BY ticker, as_of",
        (run_id,),
    ).fetchall()
    trades = conn.execute(
        "SELECT t.ticker, t.side, t.contracts, t.fill_price, t.fee, t.placed_at FROM trades t "
        "JOIN predictions p ON p.id = t.prediction_id WHERE p.run_id = ? ORDER BY t.ticker",
        (run_id,),
    ).fetchall()
    return [tuple(r) for r in preds], [tuple(r) for r in trades]


def closed_gate():
    f = forecaster()
    return Gate(
        version="gate-v1-test",
        method="brier-vs-market-by-horizon",
        rule=GateRule(),
        buckets=tuple(Bucket(n, lo, hi, False, "no proven edge") for n, lo, hi in BUCKETS),
        model_version=f.version,
        calibrator_version=None,
        fit_run_id="bt-x",
        fit_split="dev",
        fit_films=["KXRT-D1"],
        n_fit=1,
        data_hash="x",
        built_at=FIRST_SEEN,
    )


# --- Which films and points --------------------------------------------------------


def test_only_live_open_films_are_used(conn):
    assert live.open_markets(conn, NOW) == ["KXRT-L1-50", "KXRT-L1-80"]
    r = live.run_once(conn, forecaster(), CFG, NOW)
    tickers = {t for t, *_ in rows(conn, r.run_id)[0]}
    assert tickers == {"KXRT-L1-50", "KXRT-L1-80"}


def test_only_due_points_within_max_late_are_decided(conn):
    r = live.run_once(conn, forecaster(), CFG, NOW)
    preds, _ = rows(conn, r.run_id)
    assert {as_of for _, as_of, *_ in preds} == {POINT_3D}  # the 24h point is in the future
    assert (r.due, r.missed) == (2, 2)  # the 7-day points were days ago: missed, not faked


# --- Restarts ---------------------------------------------------------------------------


def test_a_restart_never_duplicates_trades(conn):
    first = live.run_once(conn, forecaster(), CFG, NOW)
    preds, trades = rows(conn, first.run_id)
    assert first.trades == len(trades) > 0  # the prior disagrees with a 0.40/0.50 book
    again = live.run_once(conn, forecaster(), CFG, NOW)  # crash + restart
    later = live.run_once(conn, forecaster(), CFG, iso_shift(NOW, minutes=15))  # next tick
    assert again.run_id == later.run_id == first.run_id
    expected = {**first.outcomes, "duplicate": len(trades)}
    del expected["trade"]  # each traded point comes back as 'duplicate'; the rest repeat
    assert again.outcomes == later.outcomes == expected
    assert rows(conn, first.run_id) == (preds, trades)
    assert conn.execute("SELECT COUNT(*) FROM live_passes").fetchone()[0] == 3


def test_stale_prices_are_skipped(tmp_path):
    with closing(make_db(tmp_path / "stale.db", fresh=False)) as conn:
        r = live.run_once(conn, forecaster(), CFG, NOW)
        preds, trades = rows(conn, r.run_id)
    assert r.outcomes == {"stale": 2}
    assert trades == [] and len(preds) == 2  # still logged (rule 5), never traded


def test_a_late_pass_checks_quote_freshness_at_the_pass_time(tmp_path):
    # Chris's case on #65: the quote is 5 minutes older than the scheduled point,
    # fresh then. A pass 50 minutes late (inside max_late) must see it as 55
    # minutes old, over the 30-minute limit, and not trade on it.
    late = iso_shift(POINT_3D, minutes=50)
    with closing(make_db(tmp_path / "late.db")) as conn:
        r = live.run_once(conn, forecaster(), CFG, late)
        preds, trades = rows(conn, r.run_id)
    assert (r.due, r.missed) == (2, 2)  # still due: 50 minutes is within max_late
    assert r.outcomes == {"stale": 2} and trades == []
    assert {as_of for _, as_of, *_ in preds} == {POINT_3D}  # logged at the scheduled point


def test_trades_are_placed_at_the_pass_time_not_in_the_past(conn):
    r = live.run_once(conn, forecaster(), CFG, NOW)
    preds, trades = rows(conn, r.run_id)
    assert trades and all(t[5] == NOW for t in trades)  # placed when the pass ran
    assert {as_of for _, as_of, *_ in preds} == {POINT_3D}  # predictions keep the point


def test_a_decision_cannot_happen_before_its_point(conn):
    trader = SimTrader(conn, CFG, "live-x", forecaster().version, run_mode="live")
    with pytest.raises(ValueError, match="before as_of"):
        trader.step("KXRT-L1-50", POINT_3D, 0.5, decided_at=iso_shift(POINT_3D, minutes=-1))


# --- No look-ahead --------------------------------------------------------------------


def test_nothing_after_as_of_is_read(tmp_path):
    with closing(make_db(tmp_path / "plain.db")) as plain:
        r = live.run_once(plain, forecaster(), CFG, NOW)
        want = rows(plain, r.run_id)
    with closing(make_db(tmp_path / "future.db")) as fut:
        with fut:
            for x in (50, 80):
                t = f"KXRT-L1-{x}"
                # Wild prices after the decision point (some even before the pass ran) ...
                snap(fut, t, iso_shift(POINT_3D, minutes=1), 0.97, 0.99)
                snap(fut, t, iso_shift(NOW, hours=1), 0.01, 0.02)
                # ... and the answer itself.
                fut.execute(
                    "UPDATE markets SET result = 'yes', settlement_value = 99, settled_at = ? "
                    "WHERE ticker = ?",
                    (iso_shift(SETTLES, hours=2), t),
                )
            add_film(fut, "KXRT-T9", "2026-12-10T14:00:00Z", 0.0)  # a train-like film after
        r2 = live.run_once(fut, forecaster(), CFG, NOW)
        got = rows(fut, r2.run_id)
    assert got == want


# --- Versions and the gate --------------------------------------------------------------


def test_gate_blocks_live_trades_and_every_version_is_recorded(conn):
    gate = closed_gate()
    r = live.run_once(conn, forecaster(), CFG, NOW, gate=gate)
    preds, trades = rows(conn, r.run_id)
    assert r.outcomes == {"gated": 2} and trades == []
    assert all(p[6] == gate.version and "closed" in p[7] and p[8] == "live" for p in preds)
    (row,) = conn.execute(
        "SELECT run_id, model_version, calibrator_version, gate_version, due, trades, outcomes "
        "FROM live_passes"
    ).fetchall()
    assert tuple(row)[:6] == (r.run_id, forecaster().version, None, gate.version, 2, 0)
    assert json.loads(row[6]) == {"gated": 2}
    assert gate.version in r.run_id


def test_live_uses_the_same_step_as_the_backtest(conn, monkeypatch):
    calls = []
    real = live.forecast_and_trade

    def spy(*args, **kw):
        calls.append(args[2:4])
        return real(*args, **kw)

    monkeypatch.setattr(live, "forecast_and_trade", spy)
    live.run_once(conn, forecaster(), CFG, NOW)
    assert sorted(calls) == [("KXRT-L1-50", POINT_3D), ("KXRT-L1-80", POINT_3D)]


# --- CLI ------------------------------------------------------------------------------------


def test_cli_needs_a_gate_or_an_explicit_no_gate(tmp_path, monkeypatch, capsys):
    make_db(tmp_path / "rt.db").close()
    monkeypatch.setenv("RT_DB_PATH", str(tmp_path / "rt.db"))
    monkeypatch.delenv("RT_LIVE_GATE", raising=False)
    monkeypatch.setattr(live, "load_settings", lambda: None)  # ignore a real .env
    with pytest.raises(SystemExit):
        live.main_once(["--now", NOW])
    live.main_once(["--now", NOW, "--no-gate"])
    out = capsys.readouterr().out
    assert "2 decisions due" in out and "2 missed" in out
    with closing(get_connection(tmp_path / "rt.db")) as c:
        assert (
            c.execute("SELECT COUNT(*) FROM predictions WHERE run_mode = 'live'").fetchone()[0] == 2
        )


def test_max_late_is_configurable(conn):
    r = live.run_once(conn, forecaster(), CFG, NOW, max_late=timedelta(days=30))
    assert (r.due, r.missed) == (4, 0)
