"""Tests for the "no proven edge, no trade" gate. Temporary database only."""

from contextlib import closing
from dataclasses import replace

import pytest
from test_backtest import CFG, HOURS
from test_calibration import make_db, raw_run

from rt_forecast import backtest
from rt_forecast.backtest import Scored
from rt_forecast.calibration import fit_calibrator, load_fit_points
from rt_forecast.db.db import get_connection
from rt_forecast.forecasters import PriorOnly
from rt_forecast.splits import events_in
from rt_forecast.trading import gate as gate_mod
from rt_forecast.trading.gate import (
    GateRule,
    build_gate,
    check_compatible,
    load_gate,
    save_gate,
    score_bucket,
)
from rt_forecast.trading.sim import SimTrader

RUN = "bt-raw"
LOOSE = GateRule(min_films=1)  # the fixture has only four dev films


@pytest.fixture
def conn(tmp_path):
    with closing(make_db(tmp_path / "rt.db")) as conn:
        raw_run(conn, RUN)
        yield conn


def with_open(gate, *names):
    """The same gate with exactly these buckets open (to test the trading side)."""
    return replace(gate, buckets=tuple(replace(b, open=b.name in names) for b in gate.buckets))


def gated_run(conn, gate, run_id="bt-gated", calibrator_for=None):
    forecaster = PriorOnly(n_sims=2000)
    trader = SimTrader(conn, CFG, run_id, forecaster.version)
    points = backtest.timeline(conn, events_in(conn, "dev"), HOURS)
    return backtest.replay(conn, trader, forecaster, points, calibrator_for, gate)


def trades_of(conn, run_id):
    return conn.execute(
        "SELECT p.as_of, m.settles_at FROM trades t JOIN predictions p ON p.id = t.prediction_id "
        "JOIN markets m ON m.ticker = t.ticker WHERE p.run_id = ?",
        (run_id,),
    ).fetchall()


# --- The verdict ------------------------------------------------------------------


def _rows(n_films, ours_err, mkt_err, per_film=6):
    """Rows where every forecast misses by a fixed amount: Brier = err^2."""
    rows = []
    for f in range(n_films):
        for i in range(per_film):
            y = i % 2
            rows.append(
                Scored(f"F{f}", f"F{f}-{i}", "x", 24, abs(y - ours_err), abs(y - mkt_err), y)
            )
    return rows


def test_a_clearly_better_bucket_opens():
    b = score_bucket("24h", 0, 48, _rows(12, 0.1, 0.4), GateRule())
    assert b.open and b.diff < 0 and b.ci[1] < 0


def test_worse_than_market_stays_closed():
    b = score_bucket("24h", 0, 48, _rows(12, 0.4, 0.1), GateRule())
    assert not b.open and "not better" in b.reason


def test_too_few_films_stays_closed_even_if_better():
    b = score_bucket("24h", 0, 48, _rows(3, 0.1, 0.4), GateRule(min_films=10))
    assert not b.open and "only 3 films" in b.reason


def test_a_ci_that_includes_zero_stays_closed():
    # Better on half the films, worse on the other half: the mean gain is small and noisy.
    rows = _rows(6, 0.10, 0.31) + [
        replace(r, event=r.event + "b", ours=r.market, market=r.ours) for r in _rows(6, 0.1, 0.30)
    ]
    b = score_bucket("24h", 0, 48, rows, GateRule(min_improvement=0.0))
    assert not b.open and "CI includes zero" in b.reason


def test_an_empty_bucket_stays_closed():
    assert not score_bucket("168h", 120, 240, [], GateRule()).open


# --- Built from dev only, out of sample ----------------------------------------------


def test_gate_is_built_from_dev_films_only(conn):
    g = build_gate(conn, RUN, LOOSE)
    assert g.fit_split == "dev"
    assert g.fit_films == events_in(conn, "dev")
    assert g.model_version == PriorOnly(n_sims=2000).version and g.calibrator_version is None


def test_test_results_never_change_the_gate(conn):
    before = build_gate(conn, RUN, LOOSE)
    with conn:
        conn.execute(
            "UPDATE markets SET result = CASE result WHEN 'yes' THEN 'no' ELSE 'yes' END "
            "WHERE event_ticker IN (SELECT event_ticker FROM markets WHERE settles_at >= ?)",
            ("2026-10-13T00:00:00Z",),
        )
    after = build_gate(conn, RUN, LOOSE)
    assert (after.version, after.buckets) == (before.version, before.buckets)


def test_a_run_with_non_dev_predictions_is_refused(conn):
    forecaster = PriorOnly(n_sims=2000)
    SimTrader(conn, CFG, RUN, forecaster.version).step("KXRT-X1-50", "2026-10-18T14:00:00Z", 0.5)
    with pytest.raises(ValueError, match="non-dev"):
        build_gate(conn, RUN)


def test_an_in_sample_calibrated_run_is_refused(conn):
    model, points = load_fit_points(conn, RUN)
    cal = fit_calibrator(points, "isotonic", model, RUN)
    forecaster = PriorOnly(n_sims=2000)
    trader = SimTrader(conn, CFG, "bt-cal", forecaster.version)
    points = backtest.timeline(conn, events_in(conn, "dev"), HOURS)
    backtest.replay(conn, trader, forecaster, points, lambda _t, _a: cal)
    with pytest.raises(ValueError, match="in-sample"):
        build_gate(conn, "bt-cal")


def test_a_cross_validated_run_gives_a_gate_for_its_base_calibrator(conn):
    model, points = load_fit_points(conn, RUN)
    cal = fit_calibrator(points, "isotonic", model, RUN)
    forecaster = PriorOnly(n_sims=2000)
    trader = SimTrader(conn, CFG, "bt-cv", forecaster.version)
    tl = backtest.timeline(conn, events_in(conn, "dev"), HOURS)
    cv = backtest.forward_calibrators(conn, cal, min_films=1)
    backtest.replay(conn, trader, forecaster, tl, cv)
    g = build_gate(conn, "bt-cv", LOOSE)
    assert g.calibrator_version == cal.version
    fold = cv("KXRT-D4-50", "2026-09-14T14:00:00Z")
    check_compatible(g, forecaster.version, fold.version)  # a fold: fine
    check_compatible(g, forecaster.version, None, warmup=True)  # forward warm-up: fine
    with pytest.raises(ValueError, match="calibrator"):
        check_compatible(g, forecaster.version, None)
    # The same gate replays the forward run, raw warm-up included.
    gated = SimTrader(conn, CFG, "bt-cv-gated", forecaster.version)
    backtest.replay(conn, gated, forecaster, tl, cv, g)


def test_a_leave_one_film_out_run_is_refused(conn):
    """Its folds learned from films that settled later (#59 review)."""
    trader = SimTrader(conn, CFG, "bt-lofo", "prior-only-v1-test")
    trader.step("KXRT-D1-50", "2026-08-17T14:00:00Z", 0.6, 0.55, "cal-iso-v1-x-lofo-KXRT-D2")
    with pytest.raises(ValueError, match="settled later"):
        build_gate(conn, "bt-lofo")


def test_gate_must_match_the_model(conn):
    g = build_gate(conn, RUN, LOOSE)
    with pytest.raises(ValueError, match="measured"):
        gated_run_with = PriorOnly(n_final=50, n_sims=2000)
        trader = SimTrader(conn, CFG, "bt-other", gated_run_with.version)
        backtest.replay(
            conn,
            trader,
            gated_run_with,
            backtest.timeline(conn, events_in(conn, "dev"), HOURS),
            gate=g,
        )


def test_save_load_round_trip_and_no_overwrite(conn, tmp_path):
    g = build_gate(conn, RUN, LOOSE)
    save_gate(g, tmp_path / "gates")
    loaded = load_gate(g.version, tmp_path / "gates")
    assert loaded == g
    save_gate(g, tmp_path / "gates")  # identical: fine, file kept
    with pytest.raises(ValueError, match="refusing to overwrite"):
        save_gate(with_open(g, "24h", "72h", "168h"), tmp_path / "gates")


# --- Trading through it ---------------------------------------------------------------


def test_a_closed_bucket_makes_no_trade_but_every_forecast_is_logged(conn):
    g = with_open(build_gate(conn, RUN, LOOSE))  # every bucket closed
    outcomes = gated_run(conn, g)
    n_points = len(backtest.timeline(conn, events_in(conn, "dev"), HOURS))
    assert outcomes == {"gated": n_points}
    assert trades_of(conn, "bt-gated") == []
    rows = conn.execute(
        "SELECT gate_version, gate_reason FROM predictions WHERE run_id = 'bt-gated'"
    ).fetchall()
    assert len(rows) == n_points
    assert all(v == g.version and "closed" in reason for v, reason in rows)


def test_only_open_buckets_trade(conn):
    g = with_open(build_gate(conn, RUN, LOOSE), "24h")
    gated_run(conn, g)
    trades = trades_of(conn, "bt-gated")
    assert trades  # the ungated run trades at every horizon; this one only at 24h
    hours = {(gate_mod._parse(s) - gate_mod._parse(a)).total_seconds() / 3600 for a, s in trades}
    assert hours == {24}
    allowed = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE run_id = 'bt-gated' AND gate_reason IS NULL"
    ).fetchone()[0]
    assert allowed == len(backtest.timeline(conn, events_in(conn, "dev"), (24,)))


def test_a_horizon_without_dev_evidence_is_blocked(conn):
    g = with_open(build_gate(conn, RUN, LOOSE), "24h", "72h", "168h")
    d = g.check(conn, "KXRT-D1-50", "2026-08-10T14:00:00Z")  # 14 days out
    assert not d.allowed and "no dev evidence" in d.reason


def test_cli_end_to_end_gate_version_is_logged(tmp_path, monkeypatch, capsys):
    make_db(tmp_path / "rt.db").close()
    monkeypatch.setenv("RT_DB_PATH", str(tmp_path / "rt.db"))
    common = ["--report-dir", str(tmp_path / "reports"), "--hours", *map(str, HOURS)]
    backtest.main(common)
    raw_id = capsys.readouterr().out.split("Backtest ")[1].split()[0]
    gate_mod.main(
        ["--run-id", raw_id, "--gate-dir", str(tmp_path / "g"), "--report-dir", str(tmp_path)]
    )
    out = capsys.readouterr().out
    version = out.split("Gate ")[1].split()[0]
    assert "Open buckets: none" in out  # 4 films < 10: no proven edge
    backtest.main([*common, "--gate", version, "--gate-dir", str(tmp_path / "g")])
    out = capsys.readouterr().out
    assert f"Gate: {version}\n" in out and "Trades: 0" in out
    with closing(get_connection(tmp_path / "rt.db")) as c:
        runs = dict(
            c.execute(
                "SELECT run_id, COUNT(gate_version) FROM predictions GROUP BY run_id"
            ).fetchall()
        )
    assert runs[raw_id] == 0
    (gated_id,) = [r for r in runs if r != raw_id]
    assert version in gated_id and runs[gated_id] > 0
