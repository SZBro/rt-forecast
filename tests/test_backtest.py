"""Tests for the backtest runner and the shared forecast step. Temporary database only."""

from contextlib import closing
from datetime import timedelta

import pytest

from rt_forecast.backtest import (
    Point,
    build_report,
    format_report,
    main,
    make_run_id,
    replay,
    timeline,
)
from rt_forecast.compare_forecast import compare_rows
from rt_forecast.db.db import get_connection, init_db, to_utc_iso
from rt_forecast.evaluation import brier_score
from rt_forecast.forecasters import PriorOnly, forecast_and_trade
from rt_forecast.splits import events_in
from rt_forecast.trading.rules import TraderConfig
from rt_forecast.trading.sim import SimTrader, _parse

NOW = "2026-11-29T00:00:00Z"
HOURS = (168, 72, 24)

# Train films settle before dev starts (2026-08-18); results post 2 hours late.
TRAIN = {
    "KXRT-T1": ("2026-05-04T14:00:00Z", 20.0),
    "KXRT-T2": ("2026-05-11T14:00:00Z", 45.0),
    "KXRT-T3": ("2026-05-18T14:00:00Z", 60.0),
    "KXRT-T4": ("2026-05-25T14:00:00Z", 75.0),
    "KXRT-T5": ("2026-06-01T14:00:00Z", 90.0),
    "KXRT-T6": ("2026-06-08T14:00:00Z", 95.0),
}
# Both dev films settle on the same Monday, so no dev result is public at any
# decision point: the replay's decisions can't legitimately depend on one.
DEV = {
    "KXRT-D1": ("2026-08-24T14:00:00Z", 5.0),
    "KXRT-D2": ("2026-08-24T14:00:00Z", 98.0),
}
TEST = {"KXRT-X1": ("2026-10-19T14:00:00Z", 3.0)}
THRESHOLDS = (50, 80)
CFG = TraderConfig(max_quote_age=timedelta(hours=6), assumed_depth=25)


def iso_shift(ts: str, **kw) -> str:
    return to_utc_iso(_parse(ts) + timedelta(**kw))


def add_film(conn, event, settles_at, score):
    for x in THRESHOLDS:
        ticker = f"{event}-{x}"
        conn.execute(
            """
            INSERT INTO markets (ticker, event_ticker, series_ticker, threshold, strike_type,
                                 close_at, settles_at, result, settlement_value, settled_at,
                                 first_seen_at, updated_at)
            VALUES (?, ?, 'KXRT', ?, 'greater', ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticker, event, x, settles_at, settles_at, "yes" if score > x else "no",
                score, iso_shift(settles_at, hours=2), NOW, NOW,
            ),
        )
        # A candle one hour before each horizon: fresh enough for the 6-hour stale check.
        for h in HOURS:
            conn.execute(
                "INSERT INTO price_snapshots (ticker, ts, yes_bid, yes_ask, source) "
                "VALUES (?, ?, 0.40, 0.50, 'candlestick')",
                (ticker, iso_shift(settles_at, hours=-h - 1)),
            )


def make_db(path):
    conn = get_connection(init_db(path))
    with conn:
        for films in (TRAIN, DEV, TEST):
            for event, (settles, score) in films.items():
                add_film(conn, event, settles, score)
    return conn


@pytest.fixture
def conn(tmp_path):
    with closing(make_db(tmp_path / "rt.db")) as conn:
        yield conn


FAST = {"n_sims": 2000}  # fewer simulations keep the tests quick


def run(conn, cfg=CFG, run_id="bt-test"):
    forecaster = PriorOnly(**FAST)
    trader = SimTrader(conn, cfg, run_id, forecaster.version)
    points = timeline(conn, events_in(conn, "dev"), HOURS)
    return replay(conn, trader, forecaster, points), points


def logged(conn, run_id="bt-test"):
    preds = conn.execute(
        "SELECT ticker, as_of, model_version, prob_raw, market_yes_bid, market_yes_ask "
        "FROM predictions WHERE run_id = ? ORDER BY ticker, as_of",
        (run_id,),
    ).fetchall()
    trades = conn.execute(
        "SELECT t.ticker, t.placed_at, t.side, t.contracts, t.fill_price, t.fee FROM trades t "
        "JOIN predictions p ON p.id = t.prediction_id WHERE p.run_id = ? "
        "ORDER BY t.ticker, t.placed_at",
        (run_id,),
    ).fetchall()
    return [tuple(r) for r in preds], [tuple(r) for r in trades]


# --- The prediction log (rule 5) -----------------------------------------------


def test_every_point_is_logged_with_version_and_market_price(conn):
    outcomes, points = run(conn)
    preds, trades = logged(conn)
    assert len(preds) == len(points) == len(DEV) * len(THRESHOLDS) * len(HOURS)
    assert sum(outcomes.values()) == len(points)
    for _ticker, _as_of, version, prob, bid, ask in preds:
        assert version == PriorOnly(**FAST).version
        assert 0 <= prob <= 1
        assert (bid, ask) == (0.40, 0.50)
    assert trades  # the prior disagrees with a 0.40/0.50 market, so it trades


def test_logged_price_is_never_from_after_as_of(conn):
    run(conn)
    bad = conn.execute(
        "SELECT COUNT(*) FROM predictions p JOIN price_snapshots s ON s.id = p.price_snapshot_id "
        "WHERE s.ts > p.as_of"
    ).fetchone()[0]
    assert bad == 0


# --- No look-ahead (rule 1) ----------------------------------------------------


def test_future_data_changes_no_decision(tmp_path):
    """Add everything a cheating replay could use; every logged number must stay the same."""
    with closing(make_db(tmp_path / "a.db")) as a:
        run(a)
        expected = logged(a)

    with closing(make_db(tmp_path / "b.db")) as b:
        with b:
            last = max(p.as_of for p in timeline(b, events_in(b, "dev"), HOURS))
            later = iso_shift(last, minutes=1)  # after EVERY decision point
            for (ticker,) in b.execute("SELECT ticker FROM markets").fetchall():
                # A wild price from either source, with book sizes.
                for source in ("candlestick", "live"):
                    b.execute(
                        "INSERT INTO price_snapshots (ticker, ts, yes_bid, yes_ask, "
                        "yes_bid_size, yes_ask_size, source) VALUES (?, ?, 0.97, 0.99, 5, 5, ?)",
                        (ticker, later, source),
                    )
            # Flip every dev result: decisions must not depend on the answer.
            b.execute(
                "UPDATE markets SET result = CASE result WHEN 'yes' THEN 'no' ELSE 'yes' END, "
                "settlement_value = 100 - settlement_value WHERE event_ticker LIKE 'KXRT-D%'"
            )
            # A train film whose result was only posted after every decision point.
            add_film(b, "KXRT-T7", "2026-08-10T14:00:00Z", 0.0)
            b.execute(
                "UPDATE markets SET settled_at = ? WHERE event_ticker = 'KXRT-T7'", (later,)
            )
        run(b)
        assert logged(b) == expected


def test_timeline_never_after_close(conn):
    with conn:
        conn.execute(
            "UPDATE markets SET close_at = '2026-08-22T00:00:00Z' WHERE ticker = 'KXRT-D1-50'"
        )
    points = timeline(conn, ["KXRT-D1"], HOURS)
    d1_50 = sorted(p.as_of for p in points if p.ticker == "KXRT-D1-50")
    assert d1_50 == ["2026-08-17T14:00:00Z", "2026-08-21T14:00:00Z", "2026-08-22T00:00:00Z"]
    assert points == sorted(points)  # time order, all films together


# --- Splits ----------------------------------------------------------------------


def test_never_touches_test_split(conn, tmp_path, monkeypatch):
    run(conn)
    n = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE ticker LIKE 'KXRT-X1%' OR ticker LIKE 'KXRT-T%'"
    ).fetchone()[0]
    assert n == 0
    with pytest.raises(SystemExit):
        main(["--split", "test"])


# --- Reruns (rule 3) -------------------------------------------------------------


def test_rerun_adds_nothing(conn):
    first, _ = run(conn)
    before = logged(conn)
    second, _ = run(conn)
    assert logged(conn) == before
    assert second["trade"] == 0
    assert second["duplicate"] == first["trade"]


def test_cli_rerun_same_run_id_same_report(tmp_path, monkeypatch, capsys):
    make_db(tmp_path / "rt.db").close()
    monkeypatch.setenv("RT_DB_PATH", str(tmp_path / "rt.db"))
    args = ["--report-dir", str(tmp_path / "reports"), "--hours", *map(str, HOURS)]
    main(args)
    first = capsys.readouterr().out
    main(args)
    second = capsys.readouterr().out
    with closing(get_connection(tmp_path / "rt.db")) as c:
        (runs,) = c.execute("SELECT COUNT(DISTINCT run_id) FROM predictions").fetchone()
    assert runs == 1
    # Same report apart from the decision counts (the rerun's trades come back 'duplicate').
    assert first.split("Decisions")[1].split("\n", 1)[1] == second.split("Decisions")[1].split(
        "\n", 1
    )[1]
    assert list((tmp_path / "reports").glob("backtest_*_films.csv"))


def test_run_id_changes_with_model_and_settings():
    a = make_run_id("dev", PriorOnly(), CFG, HOURS)
    assert a == make_run_id("dev", PriorOnly(), CFG, HOURS)
    assert a != make_run_id("dev", PriorOnly(n_final=300), CFG, HOURS)
    assert a != make_run_id("dev", PriorOnly(), TraderConfig(margin=0.05), HOURS)


@pytest.mark.parametrize(
    "setting", [{"n_sims": 2000}, {"seed": 1}, {"rounding": "floor"}, {"n_final_sd": 50}]
)
def test_every_setting_that_changes_the_number_changes_the_version(setting):
    # Rule 5: same version must mean same model, or a rerun reuses a run_id
    # and either fails on a probability conflict or silently keeps old numbers.
    assert PriorOnly(**setting).version != PriorOnly().version
    assert make_run_id("dev", PriorOnly(**setting), CFG, HOURS) != make_run_id(
        "dev", PriorOnly(), CFG, HOURS
    )


def test_unknown_rounding_rule_is_refused():
    with pytest.raises(ValueError, match="rounding"):
        PriorOnly(rounding="ceil")


@pytest.mark.parametrize("bad", [0, -24])
def test_non_positive_horizons_are_refused(conn, bad):
    # as_of at or after scheduled settlement is not a pre-settlement backtest.
    with pytest.raises(ValueError, match="positive"):
        timeline(conn, events_in(conn, "dev"), (24, bad))


@pytest.mark.parametrize("bad", ["0", "-24"])
def test_cli_refuses_non_positive_hours(tmp_path, monkeypatch, capsys, bad):
    make_db(tmp_path / "rt.db").close()
    monkeypatch.setenv("RT_DB_PATH", str(tmp_path / "rt.db"))
    with pytest.raises(SystemExit):
        main(["--report-dir", str(tmp_path / "reports"), "--hours", "24", bad])
    assert "positive" in capsys.readouterr().err
    with closing(get_connection(tmp_path / "rt.db")) as c:
        assert c.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0


def test_forecaster_version_must_match_logged_version(conn):
    trader = SimTrader(conn, CFG, "bt-x", "some-other-model")
    with pytest.raises(ValueError, match="model_version"):
        forecast_and_trade(trader, PriorOnly(), "KXRT-D1-50", "2026-08-17T14:00:00Z")


# --- Caps --------------------------------------------------------------------------


def test_caps_hold_across_the_whole_run(conn):
    cfg = TraderConfig(
        max_trade_dollars=4.0,
        max_market_dollars=6.0,
        max_total_dollars=15.0,
        max_quote_age=timedelta(hours=6),
        assumed_depth=25,
    )
    run(conn, cfg)
    _, trades = logged(conn)
    assert trades
    costs = [(ticker, placed, n * price + fee) for ticker, placed, _, n, price, fee in trades]
    assert all(c <= cfg.max_trade_dollars + 1e-9 for _, _, c in costs)
    for ticker in {t for t, _, _ in costs}:
        assert sum(c for t, _, c in costs if t == ticker) <= cfg.max_market_dollars + 1e-9
    # No dev market settles during the run, so everything bought stays open.
    for _, placed, _ in costs:
        assert sum(c for _, p, c in costs if p <= placed) <= cfg.max_total_dollars + 1e-9


# --- Report -------------------------------------------------------------------------


def test_report_pnl_and_brier_match_the_log(conn):
    outcomes, _ = run(conn)
    r = build_report(conn, "bt-test", 2, outcomes)
    _, trades = logged(conn)
    result = dict(conn.execute("SELECT ticker, result FROM markets").fetchall())
    pnl = sum(
        (n if result[t] == side else 0) - n * price - fee
        for t, _, side, n, price, fee in trades
    )
    assert r.trades == len(trades) == outcomes["trade"]
    assert r.pnl == pytest.approx(pnl)
    assert len(r.films) == 2 and sum(f.trades for f in r.films) == r.trades


def test_open_trades_count_as_spent_but_not_as_pnl(conn):
    outcomes, _ = run(conn)
    _, trades = logged(conn)
    open_ticker = trades[0][0]
    conn.execute("UPDATE markets SET result = NULL WHERE ticker = ?", (open_ticker,))
    r = build_report(conn, "bt-test", 2, outcomes)

    result = dict(conn.execute("SELECT ticker, result FROM markets").fetchall())
    spent = sum(n * price + fee for _, _, _, n, price, fee in trades)
    open_cost = sum(n * price + fee for t, _, _, n, price, fee in trades if t == open_ticker)
    pnl = sum(
        (n if result[t] == side else 0) - n * price - fee
        for t, _, side, n, price, fee in trades
        if t != open_ticker
    )
    assert open_cost > 0
    assert r.spent == pytest.approx(spent)  # open money was still spent
    assert r.open_cost == pytest.approx(open_cost)
    assert r.settled_spent == pytest.approx(spent - open_cost)
    assert r.pnl == pytest.approx(pnl)  # no win or loss booked for the open trade

    text = format_report(r, bankroll=1000.0)
    assert f"Spent ${spent:,.2f}" in text
    assert f"Open: ${open_cost:,.2f}" in text
    assert f"-> ${1000 + pnl - open_cost:,.2f} cash" in text
    # Our Brier is our logged probabilities against the results.
    assert brier_score([s.ours for s in r.scored], [s.y for s in r.scored]) == pytest.approx(
        sum((s.ours - s.y) ** 2 for s in r.scored) / len(r.scored)
    )


def test_same_numbers_as_compare_forecast(conn):
    """The backtest's 7-day rows are rt-compare-forecast's rows (same prior, seed, markets)."""
    run(conn)
    r = build_report(conn, "bt-test", 2, {})
    ours = sorted((s.ticker, s.as_of, s.ours, s.market) for s in r.scored if s.hours_before == 168)
    rows, _ = compare_rows(conn, "dev", 168, n_sims=2000)
    theirs = sorted((x.ticker, x.as_of, x.ours_p, x.market_p) for x in rows)
    assert ours == theirs


def test_point_is_ordered_by_time_first():
    assert Point("2026-01-01T00:00:00Z", "Z") < Point("2026-01-02T00:00:00Z", "A")
