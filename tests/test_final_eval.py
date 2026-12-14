"""Tests for the one-time test-set evaluation (#44). Temporary database only."""

import json
from contextlib import closing
from dataclasses import replace

import pytest
from test_backtest import add_film
from test_calibration import make_db, raw_run

from rt_forecast import final_eval
from rt_forecast.calibration import fit_calibrator, load_fit_points
from rt_forecast.db.db import get_connection
from rt_forecast.final_eval import AlreadyScored, Setup, plan, run_final
from rt_forecast.forecasters import PriorOnly, forecast_and_trade
from rt_forecast.splits import events_in
from rt_forecast.trading.gate import GateRule, build_gate
from rt_forecast.trading.sim import SimTrader

RAW = "bt-raw"
NOW = "2026-12-12T00:00:00Z"


@pytest.fixture
def conn(tmp_path):
    with closing(make_db(tmp_path / "rt.db")) as conn:
        raw_run(conn, RAW)  # the dev run the calibrator and gate are built from
        yield conn


def fast():
    return PriorOnly(n_sims=2000)  # the model raw_run used


def frozen(conn, calibrated=False, gated=True):
    cal = None
    if calibrated:
        version, points = load_fit_points(conn, RAW)
        cal = fit_calibrator(points, "isotonic", version, RAW)
    gate = build_gate(conn, RAW, GateRule(min_films=1)) if gated else None
    return Setup(forecaster=fast(), calibrator=cal, gate=gate)


def predictions_on_test(conn):
    events = events_in(conn, "test")
    marks = ",".join("?" * len(events))
    return conn.execute(
        f"SELECT p.run_id, p.ticker, p.as_of, p.prob_raw, p.prob_calibrated, p.gate_version "
        f"FROM predictions p JOIN markets m ON m.ticker = p.ticker "
        f"WHERE m.event_ticker IN ({marks}) ORDER BY 1, 2, 3",
        events,
    ).fetchall()


def all_rows(conn):
    preds = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    trades = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    return preds, trades


# --- Dry run -----------------------------------------------------------------------------


def test_the_dry_run_scores_nothing(conn, tmp_path):
    before = all_rows(conn)
    p = plan(conn, frozen(conn))
    assert (p.films, p.markets, p.points) == (1, 2, 6)  # one test film, 2 markets x 3 horizons
    assert p.touched_by == [] and len(p.run_ids) == 2  # gated run + declared ungated one
    assert all_rows(conn) == before
    assert not list(tmp_path.glob("**/test_*_manifest.json"))


# --- The one real run --------------------------------------------------------------------


def test_final_scores_only_the_test_films_with_the_frozen_setup(conn, tmp_path):
    setup = frozen(conn)
    reports = run_final(conn, setup, tmp_path / "reports", now=NOW)
    preds = predictions_on_test(conn)
    gated_id, ungated_id = setup.run_ids()
    assert {r[0] for r in preds} == {gated_id, ungated_id}
    assert len(preds) == 2 * 6
    # Nothing outside the test films was logged by these runs.
    (outside,) = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE run_id IN (?, ?)", (gated_id, ungated_id)
    ).fetchone()
    assert outside == len(preds)
    assert all(r[5] == setup.gate.version for r in preds if r[0] == gated_id)
    assert all(r[5] is None for r in preds if r[0] == ungated_id)
    assert [r.run_id for r in reports] == [gated_id, ungated_id]
    assert all(r.n_films == 1 and r.scored for r in reports)


def test_a_manifest_records_the_setup_before_scoring(conn, tmp_path):
    setup = frozen(conn, calibrated=True, gated=False)
    run_final(conn, setup, tmp_path, now=NOW)
    (path,) = tmp_path.glob("test_*_manifest.json")
    m = json.loads(path.read_text(encoding="utf-8"))
    assert m["run_ids"] == setup.run_ids()
    assert m["model_version"] == setup.forecaster.version
    assert m["calibrator_version"] == setup.calibrator.version and m["gate_version"] is None
    assert m["started_at"] == NOW and m["films"] == 1 and "commit" in m["git"]


def test_the_frozen_calibrator_is_applied_unchanged(conn, tmp_path):
    setup = frozen(conn, calibrated=True, gated=False)
    run_final(conn, setup, tmp_path, now=NOW)
    for _, _, _, raw, cal, _ in predictions_on_test(conn):
        assert cal == pytest.approx(setup.calibrator.apply(raw))  # no refit on test


# --- Once ---------------------------------------------------------------------------------


def test_a_second_different_run_is_refused(conn, tmp_path):
    run_final(conn, frozen(conn), tmp_path, now=NOW)
    before = all_rows(conn)
    other = frozen(conn, calibrated=True, gated=False)  # valid, but a different run
    assert plan(conn, other).touched_by  # the dry run already says so
    with pytest.raises(AlreadyScored, match="one test run"):
        run_final(conn, other, tmp_path, now=NOW)
    assert all_rows(conn) == before


def test_any_earlier_peek_at_the_test_films_blocks_the_run(conn, tmp_path):
    peek = SimTrader(conn, final_eval.FROZEN_CFG, "bt-peek", fast().version)
    forecast_and_trade(peek, fast(), "KXRT-X1-50", "2026-10-18T14:00:00Z")
    with pytest.raises(AlreadyScored, match="bt-peek"):
        run_final(conn, frozen(conn), tmp_path, now=NOW)


def test_the_same_run_can_resume_without_new_trades(conn, tmp_path):
    setup = frozen(conn, gated=False)
    run_final(conn, setup, tmp_path, now=NOW)
    before = all_rows(conn)
    (again,) = run_final(conn, setup, tmp_path, now="2026-12-12T01:00:00Z")  # after a crash
    assert all_rows(conn) == before
    assert again.outcomes.get("trade", 0) == 0
    (path,) = tmp_path.glob("test_*_manifest.json")
    assert json.loads(path.read_text(encoding="utf-8"))["started_at"] == NOW  # kept, not rewritten


def test_a_resume_is_refused_if_a_test_film_was_added(conn, tmp_path):
    setup = frozen(conn, gated=False)
    run_final(conn, setup, tmp_path, now=NOW)  # the first report has been seen
    with conn:
        add_film(conn, "KXRT-X2", "2026-10-19T14:00:00Z", 90.0)  # e.g. a later backfill
    assert "KXRT-X2" in events_in(conn, "test")
    before = all_rows(conn)
    with pytest.raises(AlreadyScored, match="test_set"):
        run_final(conn, setup, tmp_path, now="2026-12-12T01:00:00Z")
    assert all_rows(conn) == before  # the new film was never scored
    assert not [r for r in predictions_on_test(conn) if r[1].startswith("KXRT-X2")]


def test_a_resume_is_refused_if_a_decision_point_moved(conn, tmp_path):
    setup = frozen(conn, gated=False)
    run_final(conn, setup, tmp_path, now=NOW)
    with conn:  # a corrected close time moves that market's decision points
        conn.execute(
            "UPDATE markets SET close_at = '2026-10-17T00:00:00Z' WHERE ticker = 'KXRT-X1-50'"
        )
    with pytest.raises(AlreadyScored, match="test_set"):
        run_final(conn, setup, tmp_path, now="2026-12-12T01:00:00Z")


def test_a_resume_without_its_manifest_is_refused(conn, tmp_path):
    setup = frozen(conn, gated=False)
    run_final(conn, setup, tmp_path / "first", now=NOW)
    with pytest.raises(AlreadyScored, match="missing"):
        run_final(conn, setup, tmp_path / "elsewhere", now="2026-12-12T01:00:00Z")


def test_a_film_that_left_the_test_split_still_blocks_a_resume(conn, tmp_path, monkeypatch):
    setup = frozen(conn, gated=False)
    run_final(conn, setup, tmp_path / "first", now=NOW)
    # e.g. a corrected settlement date moves the only test film out of the split
    monkeypatch.setattr(final_eval, "events_in", lambda _conn, _split: [])
    with pytest.raises(AlreadyScored, match="missing"):
        run_final(conn, setup, tmp_path / "elsewhere", now="2026-12-12T01:00:00Z")


def test_the_manifest_freezes_the_exact_test_set(conn, tmp_path):
    setup = frozen(conn, gated=False)
    p = plan(conn, setup)
    run_final(conn, setup, tmp_path, now=NOW)
    (path,) = tmp_path.glob("test_*_manifest.json")
    ts = json.loads(path.read_text(encoding="utf-8"))["test_set"]
    assert ts["events"] == ["KXRT-X1"] and len(ts["decision_points"]) == p.points
    assert ts == final_eval.frozen_test_set(p.events, p.decisions)
    assert len(ts["sha256"]) == 64


# --- Only dev evidence for this exact model ------------------------------------------------


def test_a_calibrator_for_another_model_is_refused(conn):
    setup = frozen(conn, calibrated=True, gated=False)
    other = replace(setup.calibrator, model_version="prior-only-v1-n150-sd75")
    with pytest.raises(ValueError, match="was fit on"):
        plan(conn, replace(setup, calibrator=other))


def test_a_gate_for_another_setup_is_refused(conn):
    setup = frozen(conn)
    with pytest.raises(ValueError, match="measured"):
        plan(conn, replace(setup, forecaster=PriorOnly(n_sims=2000, n_final=300)))
    with pytest.raises(ValueError, match="calibrator"):
        plan(conn, replace(setup, calibrator=frozen(conn, calibrated=True).calibrator))


# --- CLI ------------------------------------------------------------------------------------


def test_cli_needs_both_choices_and_defaults_to_a_dry_run(tmp_path, monkeypatch, capsys):
    make_db(tmp_path / "rt.db").close()
    monkeypatch.setenv("RT_DB_PATH", str(tmp_path / "rt.db"))
    with pytest.raises(SystemExit):
        final_eval.main(["--no-gate"])  # calibrator choice missing
    final_eval.main(["--no-calibrator", "--no-gate", "--report-dir", str(tmp_path / "r")])
    out = capsys.readouterr().out
    assert "Dry run" in out and "untouched" in out
    with closing(get_connection(tmp_path / "rt.db")) as c:
        assert c.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0
