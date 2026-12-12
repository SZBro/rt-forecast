"""Tests for calibration (#37). Temporary database and folders only."""

from contextlib import closing

import numpy as np
import pytest
from test_backtest import CFG, HOURS, TEST, TRAIN, add_film

from rt_forecast import backtest
from rt_forecast.calibration import (
    CLIP_HI,
    CLIP_LO,
    FitPoint,
    apply_params,
    film_settled_at,
    fit_calibrator,
    fit_isotonic,
    fit_platt,
    forward_folds,
    load_calibrator,
    load_fit_points,
    lofo_folds,
    refit_on,
    save_calibrator,
)
from rt_forecast.calibration import main as calibrate_main
from rt_forecast.db.db import get_connection, init_db
from rt_forecast.forecasters import PriorOnly, forecast_and_trade
from rt_forecast.splits import events_in
from rt_forecast.trading.sim import SimTrader

# Four dev films on three Mondays, with scores either side of the thresholds (50, 80).
DEV = {
    "KXRT-D1": ("2026-08-24T14:00:00Z", 5.0),
    "KXRT-D2": ("2026-08-24T14:00:00Z", 98.0),
    "KXRT-D3": ("2026-09-07T14:00:00Z", 65.0),
    "KXRT-D4": ("2026-09-21T14:00:00Z", 85.0),
}
RUN = "bt-raw"


def make_db(path):
    conn = get_connection(init_db(path))
    with conn:
        for films in (TRAIN, DEV, TEST):
            for event, (settles, score) in films.items():
                add_film(conn, event, settles, score)
    return conn


def raw_run(conn, run_id=RUN):
    forecaster = PriorOnly(n_sims=2000)
    trader = SimTrader(conn, CFG, run_id, forecaster.version)
    points = backtest.timeline(conn, events_in(conn, "dev"), HOURS)
    backtest.replay(conn, trader, forecaster, points)
    return forecaster


@pytest.fixture
def conn(tmp_path):
    with closing(make_db(tmp_path / "rt.db")) as conn:
        yield conn


def random_points(n=400, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0, 1, n)
    y = (rng.uniform(0, 1, n) < 0.2 + 0.6 * p).astype(int)  # a real but too-confident signal
    return p, y


# --- The curve: monotone and clipped --------------------------------------------


@pytest.mark.parametrize("method,fit", [("isotonic", fit_isotonic), ("platt", fit_platt)])
def test_output_is_monotone_and_clipped(method, fit):
    p, y = random_points()
    grid = np.linspace(0, 1, 501)
    out = apply_params(method, fit(p, y), grid)
    assert np.all(np.diff(out) >= -1e-12)
    assert out.min() >= CLIP_LO and out.max() <= CLIP_HI


def test_clipping_holds_even_for_a_perfect_fit():
    p = np.array([0.0, 0.0, 1.0, 1.0])
    y = np.array([0, 0, 1, 1])
    for method, fit in (("isotonic", fit_isotonic), ("platt", fit_platt)):
        out = apply_params(method, fit(p, y), [0.0, 1.0])
        assert out.tolist() == [CLIP_LO, CLIP_HI]


def test_platt_never_turns_the_model_upside_down():
    p = np.linspace(0.05, 0.95, 200)
    y = (p < 0.5).astype(int)  # anti-correlated
    params = fit_platt(p, y)
    assert params["a"] == 0.0
    out = apply_params("platt", params, [0.1, 0.9])
    assert out[0] == pytest.approx(out[1]) == pytest.approx(0.5, abs=0.01)


# --- Fitting uses only dev; test is never read -----------------------------------


def test_fit_points_are_dev_only(conn):
    forecaster = raw_run(conn)
    version, points = load_fit_points(conn, RUN)
    assert version == forecaster.version
    assert {pt.event for pt in points} == set(DEV)
    cal = fit_calibrator(points, "isotonic", version, RUN)
    assert cal.fit_split == "dev" and cal.fit_films == sorted(DEV)


def test_test_results_never_change_the_fit(conn):
    raw_run(conn)
    _, before = load_fit_points(conn, RUN)
    with conn:  # flip every test result, and blank them
        conn.execute("UPDATE markets SET result = NULL WHERE event_ticker = 'KXRT-X1'")
    _, after = load_fit_points(conn, RUN)
    assert before == after


def test_a_run_with_non_dev_predictions_is_refused(conn):
    forecaster = raw_run(conn)
    trader = SimTrader(conn, CFG, RUN, forecaster.version)
    forecast_and_trade(trader, forecaster, "KXRT-X1-50", "2026-10-18T14:00:00Z")
    with pytest.raises(ValueError, match="non-dev"):
        load_fit_points(conn, RUN)


def test_a_calibrated_run_cannot_be_fit_on(conn):
    forecaster = raw_run(conn)
    _, points = load_fit_points(conn, RUN)
    cal = fit_calibrator(points, "platt", forecaster.version, RUN)
    trader = SimTrader(conn, CFG, "bt-cal", forecaster.version)
    for pt in backtest.timeline(conn, events_in(conn, "dev"), HOURS):
        forecast_and_trade(trader, forecaster, pt.ticker, pt.as_of, cal)
    with pytest.raises(ValueError, match="uncalibrated"):
        load_fit_points(conn, "bt-cal")


# --- Honest folds -------------------------------------------------------------------


def _pts(events_dates):
    return [FitPoint(e, f"{e}-50", d, 0.5, i % 2) for i, (e, d) in enumerate(events_dates)]


def test_lofo_never_trains_on_the_held_out_film():
    pts = _pts([("A", "1"), ("A", "1"), ("B", "2"), ("C", "3")])
    folds = lofo_folds(pts)
    assert len(folds) == 3
    for train, test in folds:
        held = {pts[i].event for i in test}
        assert len(held) == 1 and not held & {pts[i].event for i in train}


def test_forward_folds_only_learn_from_earlier_films():
    dates = {"A": "2026-08-24", "B": "2026-08-24", "C": "2026-09-07", "D": "2026-09-14"}
    pts = _pts([(e, d) for e, d in dates.items()])
    folds = forward_folds(pts, dates, min_films=2)
    assert len(folds) == 2  # C (from A, B) and D (from A, B, C)
    for train, test in folds:
        first_test = min(dates[pts[i].event] for i in test)
        assert all(dates[pts[i].event] < first_test for i in train)


# --- Frozen versions -------------------------------------------------------------------


def test_save_load_round_trip(conn, tmp_path):
    forecaster = raw_run(conn)
    _, points = load_fit_points(conn, RUN)
    cal = fit_calibrator(points, "isotonic", forecaster.version, RUN)
    path = save_calibrator(cal, tmp_path / "cal")
    assert path.name == f"{cal.version}.json"
    back = load_calibrator(cal.version, tmp_path / "cal")
    assert back == cal
    for p in (0.0, 0.1, 0.37, 0.5, 0.8, 1.0):
        assert back.apply(p) == cal.apply(p)


def test_same_data_same_version_and_no_overwrite(conn, tmp_path):
    forecaster = raw_run(conn)
    _, points = load_fit_points(conn, RUN)
    a = fit_calibrator(points, "isotonic", forecaster.version, RUN)
    b = fit_calibrator(points, "isotonic", forecaster.version, RUN)
    assert a.version == b.version
    assert a.version != fit_calibrator(points, "platt", forecaster.version, RUN).version
    assert a.version != fit_calibrator(points[1:], "isotonic", forecaster.version, RUN).version
    save_calibrator(a, tmp_path)
    tampered = type(a)(**{**a.__dict__, "params": {"x": [0.0, 1.0], "y": [0.5, 0.5]}})
    with pytest.raises(ValueError, match="refusing to overwrite"):
        save_calibrator(tampered, tmp_path)


def test_refit_on_fits_only_the_given_films(conn):
    forecaster = raw_run(conn)
    _, points = load_fit_points(conn, RUN)
    cal = fit_calibrator(points, "isotonic", forecaster.version, RUN)
    fold = refit_on(cal, points, {"KXRT-D1", "KXRT-D2"})
    assert fold.fit_films == ["KXRT-D1", "KXRT-D2"]
    assert fold.n_fit == sum(pt.event in {"KXRT-D1", "KXRT-D2"} for pt in points)
    assert fold.version.startswith(f"{cal.version}-fwd2-")
    with pytest.raises(ValueError, match="not the points"):
        refit_on(cal, points[1:], {"KXRT-D1"})


def test_forward_calibrators_never_learn_from_a_film_not_yet_settled(conn):
    """Chris's #59 review: every fold uses only films whose markets settled before as_of."""
    forecaster = raw_run(conn)
    _, points = load_fit_points(conn, RUN)
    cal = fit_calibrator(points, "isotonic", forecaster.version, RUN)
    settled = film_settled_at(conn, cal.fit_films)
    pick = backtest.forward_calibrators(conn, cal, min_films=1)
    seen = set()
    for pt in backtest.timeline(conn, events_in(conn, "dev"), HOURS):
        fold = pick(pt.ticker, pt.as_of)
        if fold is None:  # nothing settled yet: the first Monday's films trade raw
            assert not any(at < pt.as_of for at in settled.values())
            continue
        assert all(settled[e] < pt.as_of for e in fold.fit_films)
        assert pt.ticker.rsplit("-", 1)[0] not in fold.fit_films
        seen.add(tuple(fold.fit_films))
    assert seen == {("KXRT-D1", "KXRT-D2"), ("KXRT-D1", "KXRT-D2", "KXRT-D3")}
    # Too few settled films: raw, even late in the window.
    strict = backtest.forward_calibrators(conn, cal, min_films=4)
    assert strict("KXRT-D4-50", "2026-09-20T14:00:00Z") is None


def test_a_film_settling_late_is_not_known_until_it_settles(conn):
    """Settled_at, not the scheduled Monday, decides when a result can be used."""
    conn.execute(
        "UPDATE markets SET settled_at = '2026-09-10T00:00:00Z' WHERE event_ticker = 'KXRT-D3'"
    )
    forecaster = raw_run(conn)
    _, points = load_fit_points(conn, RUN)
    cal = fit_calibrator(points, "isotonic", forecaster.version, RUN)
    pick = backtest.forward_calibrators(conn, cal, min_films=1)
    assert pick("KXRT-D4-50", "2026-09-09T14:00:00Z").fit_films == ["KXRT-D1", "KXRT-D2"]
    assert "KXRT-D3" in pick("KXRT-D4-50", "2026-09-14T14:00:00Z").fit_films


# --- Logged and used by the trader (rules 5 and 6) ---------------------------------


def test_calibrated_step_logs_both_numbers_and_the_version(conn):
    forecaster = raw_run(conn)
    _, points = load_fit_points(conn, RUN)
    cal = fit_calibrator(points, "platt", forecaster.version, RUN)
    trader = SimTrader(conn, CFG, "bt-cal", forecaster.version)
    forecast_and_trade(trader, forecaster, "KXRT-D1-50", "2026-08-17T14:00:00Z", cal)
    raw, calibrated, version = conn.execute(
        "SELECT prob_raw, prob_calibrated, calibrator_version FROM predictions "
        "WHERE run_id = 'bt-cal'"
    ).fetchone()
    assert calibrated == pytest.approx(cal.apply(raw))
    assert version == cal.version


def test_the_trader_acts_on_the_calibrated_number(conn):
    """Market 0.40 / 0.50. Raw 0.9 would buy YES; calibrated 0.45 is inside the spread."""
    trader = SimTrader(conn, CFG, "bt-x", "m")
    raw = trader.step("KXRT-D1-50", "2026-08-17T14:00:00Z", 0.9)
    assert raw.outcome == "trade"
    trader2 = SimTrader(conn, CFG, "bt-y", "m")
    cal = trader2.step("KXRT-D1-50", "2026-08-17T14:00:00Z", 0.9, 0.45, "cal-test")
    assert cal.outcome == "no_edge"


def test_a_rerun_with_another_calibration_is_refused(conn):
    trader = SimTrader(conn, CFG, "bt-x", "m")
    trader.step("KXRT-D1-50", "2026-08-17T14:00:00Z", 0.9, 0.45, "cal-a")
    with pytest.raises(ValueError, match="new run_id"):
        trader.step("KXRT-D1-50", "2026-08-17T14:00:00Z", 0.9, 0.46, "cal-a")
    with pytest.raises(ValueError, match="new run_id"):
        trader.step("KXRT-D1-50", "2026-08-17T14:00:00Z", 0.9)


def test_calibrator_must_match_the_model(conn):
    forecaster = raw_run(conn)
    _, points = load_fit_points(conn, RUN)
    cal = fit_calibrator(points, "platt", "some-other-model", RUN)
    trader = SimTrader(conn, CFG, "bt-cal", forecaster.version)
    with pytest.raises(ValueError, match="was fit on"):
        forecast_and_trade(trader, forecaster, "KXRT-D1-50", "2026-08-17T14:00:00Z", cal)


# --- End to end: rt-backtest -> rt-calibrate -> rt-backtest --calibrator -------------


def test_cli_end_to_end(tmp_path, monkeypatch, capsys):
    make_db(tmp_path / "rt.db").close()
    monkeypatch.setenv("RT_DB_PATH", str(tmp_path / "rt.db"))
    common = ["--report-dir", str(tmp_path / "reports"), "--hours", *map(str, HOURS)]
    backtest.main(common)
    calibrate_main(
        ["--model-dir", str(tmp_path / "cal"), "--report-dir", str(tmp_path / "reports")]
    )
    out = capsys.readouterr().out
    version = out.split("Calibrator ")[1].split()[0]
    assert (tmp_path / "cal" / f"{version}.json").exists()
    assert list((tmp_path / "reports").glob("calibration_*.png"))
    assert "leave-one-film-out" in out

    with_cal = [*common, "--calibrator", version, "--model-dir", str(tmp_path / "cal")]
    backtest.main(with_cal)
    backtest.main([*with_cal, "--calibrator-cv", "--cv-min-films", "1"])
    out = capsys.readouterr().out
    assert f"Calibration: {version}\n" in out
    assert "2 forward-in-time folds" in out

    with closing(get_connection(tmp_path / "rt.db")) as c:
        rows = c.execute(
            "SELECT m.event_ticker, p.calibrator_version FROM predictions p "
            "JOIN markets m ON m.ticker = p.ticker WHERE p.calibrator_version LIKE '%-fwd%'"
        ).fetchall()
        runs = c.execute("SELECT COUNT(DISTINCT run_id) FROM predictions").fetchone()[0]
    assert {event for event, _ in rows} == {"KXRT-D3", "KXRT-D4"}  # D1, D2: nothing settled yet
    assert runs == 3  # raw, in-sample, cross-validated: never mixed in one run
