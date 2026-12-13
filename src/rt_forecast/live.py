"""Live prediction job (#41): run a frozen model on every open film, log it, maybe sim-trade.

    uv run rt-predict-once --gate gate-v1-XXXX                     # one pass (cron / systemd)
    uv run rt-predict-once --gate gate-v1-XXXX --calibrator cal-iso-v1-XXXX
    uv run rt-predict-once --no-gate                               # explicitly ungated
    uv run rt-predict-once --gate gate-v1-XXXX --loop --interval 15

Versions can also come from the environment (.env): RT_LIVE_GATE, RT_LIVE_CALIBRATOR.
A gate is required unless --no-gate is passed: live never trades on an
unproven model by accident.

One pass at time `now`:

1. Open films: markets of films in the "live" split (splits.py; never train,
   dev or test) that are open at `now` by their contract terms
   (open_at <= now < close_at).
2. Decision points: the backtest's own timeline() (7d / 3d / 24h before
   scheduled settlement). A point is due once its as_of has passed. Live makes
   the SAME decisions the backtest evaluated, not a trade every 15 minutes.
3. Each due point goes through forecasters.forecast_and_trade() with the
   point's as_of: the same forecaster, calibrator, gate and SimTrader.step()
   as rt-backtest (rule 2). step() logs the prediction (rule 5), skips stale
   prices (older than max_quote_age at the pass time `now`, which can be up to
   max_late after as_of), and records at most one trade, placed at `now`.
4. A row in `live_passes` records the pass: model, calibrator and gate
   versions, what was decided, and the outcome counts.

Restarts: as_of is the scheduled decision point, not the clock, and the run_id
is built from the model, calibrator, gate and trader settings. So a pass that
runs again (a restart, the next timer tick, a crash halfway) finds the same
(run_id, ticker, as_of) already logged, and the trade_key already used: no
duplicate trades, and the caps are rebuilt from the database each step.

Late points: a point more than --max-late minutes old is skipped as 'missed'
(the job was down). Filling at a price from hours ago would not be a fill we
could have had.

Simulation only (rule 7): nothing is sent to Kalshi. This job reads only the
database the collector fills.

Hook for reviews (#38 classifier, #46 RSS): add a forecaster class to
FORECASTERS whose prob() reads classified reviews with first_seen_at <= as_of.
Nothing else here changes.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sqlite3
import sys
import time
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from rt_forecast.backtest import Point, make_run_id, timeline
from rt_forecast.calibration import Calibrator, default_calibrator_dir, load_calibrator
from rt_forecast.db.db import get_connection, init_db, load_settings, utc_now_iso
from rt_forecast.forecasters import Forecaster, PriorOnly, forecast_and_trade
from rt_forecast.models.market_baseline import HORIZONS_HOURS
from rt_forecast.splits import events_in
from rt_forecast.trading.gate import Gate, check_compatible, default_gate_dir, load_gate
from rt_forecast.trading.rules import TraderConfig
from rt_forecast.trading.sim import OUTCOMES, SimTrader, _parse

log = logging.getLogger("rt_forecast.live")

# Models the live job can run. Each is frozen by its version string.
# Next (#38 + #46): "reviews": a forecaster that adds classified RSS reviews seen by as_of.
FORECASTERS: dict[str, Callable[[], Forecaster]] = {"prior-only": PriorOnly}

DEFAULT_MAX_LATE_MIN = 60.0
DEFAULT_INTERVAL_MIN = 15


@dataclass
class PassResult:
    run_id: str
    now: str
    markets: int = 0  # open markets of live films
    due: int = 0  # decision points processed this pass
    missed: int = 0  # due points older than max_late: skipped
    outcomes: Counter[str] = field(default_factory=Counter)

    @property
    def trades(self) -> int:
        return self.outcomes.get("trade", 0)


def open_markets(conn: sqlite3.Connection, now: str) -> list[str]:
    """Tickers of live-split films that are open at `now` by their contract terms.

    open_at / close_at / settles_at are set when a market is listed, so this
    reads nothing that happened after `now`.
    """
    live = events_in(conn, "live")
    if not live:
        return []
    marks = ",".join("?" * len(live))
    rows = conn.execute(
        f"""
        SELECT ticker FROM markets
        WHERE event_ticker IN ({marks}) AND settles_at IS NOT NULL
          AND open_at IS NOT NULL AND open_at <= ?
          AND (close_at IS NULL OR close_at > ?)
        ORDER BY ticker
        """,
        (*live, now, now),
    ).fetchall()
    return [r[0] for r in rows]


def due_points(
    conn: sqlite3.Connection, tickers: list[str], now: str, hours, max_late: timedelta
) -> tuple[list[Point], int]:
    """The backtest's decision points for these markets that are due at `now`, and how many
    were missed (older than max_late)."""
    if not tickers:
        return [], 0
    marks = ",".join("?" * len(tickers))
    events = [
        r[0]
        for r in conn.execute(
            f"SELECT DISTINCT event_ticker FROM markets WHERE ticker IN ({marks})", tickers
        )
    ]
    wanted = set(tickers)
    due, missed = [], 0
    for pt in timeline(conn, events, tuple(hours)):
        if pt.ticker not in wanted or pt.as_of > now:
            continue
        if _parse(now) - _parse(pt.as_of) > max_late:
            missed += 1
        else:
            due.append(pt)
    return due, missed


def run_once(
    conn: sqlite3.Connection,
    forecaster: Forecaster,
    cfg: TraderConfig,
    now: str,
    calibrator: Calibrator | None = None,
    gate: Gate | None = None,
    hours=HORIZONS_HOURS,
    max_late: timedelta = timedelta(minutes=DEFAULT_MAX_LATE_MIN),
    run_id: str | None = None,
) -> PassResult:
    """One pass at `now`. Safe to repeat: a repeat adds no trade."""
    _parse(now)
    if gate is not None:
        check_compatible(gate, forecaster.version, calibrator.version if calibrator else None)
    run_id = run_id or live_run_id(forecaster, cfg, hours, calibrator, gate)
    trader = SimTrader(conn, cfg, run_id, forecaster.version, run_mode="live")
    tickers = open_markets(conn, now)
    points, missed = due_points(conn, tickers, now, hours, max_late)
    result = PassResult(run_id, now, markets=len(tickers), due=len(points), missed=missed)
    for pt in points:
        # Keyed on the scheduled point (no duplicates on restart), but the
        # quote must be fresh now, and a trade is placed now.
        step = forecast_and_trade(
            trader, forecaster, pt.ticker, pt.as_of, calibrator, gate, decided_at=now
        )
        result.outcomes[step.outcome] += 1
    record_pass(conn, result, forecaster, calibrator, gate)
    return result


def live_run_id(forecaster, cfg, hours, calibrator, gate) -> str:
    """Stable across passes and restarts: the same frozen setup is one run."""
    return make_run_id(
        "kxrt",
        forecaster,
        cfg,
        hours,
        calibrator.version if calibrator else None,
        gate.version if gate else None,
        prefix="live",
    )


def record_pass(conn, result: PassResult, forecaster, calibrator, gate) -> None:
    """One row per pass (insert only): which frozen versions ran and what they decided."""
    with conn:
        conn.execute(
            """
            INSERT INTO live_passes (run_id, as_of, model_version, calibrator_version,
                                     gate_version, markets, due, missed, trades, outcomes,
                                     finished_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.run_id,
                result.now,
                forecaster.version,
                calibrator.version if calibrator else None,
                gate.version if gate else None,
                result.markets,
                result.due,
                result.missed,
                result.trades,
                json.dumps(dict(sorted(result.outcomes.items()))),
                utc_now_iso(),
            ),
        )


def format_pass(r: PassResult) -> str:
    counts = ", ".join(f"{k} {r.outcomes[k]}" for k in OUTCOMES if r.outcomes.get(k))
    return (
        f"{r.now} {r.run_id}: {r.markets} open markets, {r.due} decisions due, "
        f"{r.missed} missed" + (f" ({counts})" if counts else "")
    )


# --- CLI ---------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Live prediction pass over every open KXRT film.")
    p.add_argument("--model", choices=sorted(FORECASTERS), default="prior-only")
    p.add_argument("--calibrator", default=os.environ.get("RT_LIVE_CALIBRATOR") or None)
    p.add_argument("--model-dir", type=Path, default=default_calibrator_dir())
    g = p.add_mutually_exclusive_group()
    g.add_argument("--gate", default=None, help="frozen gate version (default $RT_LIVE_GATE)")
    g.add_argument("--no-gate", action="store_true", help="trade without a gate (not advised)")
    p.add_argument("--gate-dir", type=Path, default=default_gate_dir())
    p.add_argument("--hours", type=int, nargs="+", default=list(HORIZONS_HOURS))
    p.add_argument("--max-age-minutes", type=float, default=30.0, help="stale after this")
    p.add_argument("--max-late", type=float, default=DEFAULT_MAX_LATE_MIN, help="minutes")
    p.add_argument("--bankroll", type=float, default=1000.0)
    p.add_argument("--margin", type=float, default=0.03)
    p.add_argument(
        "--now", help="pretend it is this UTC time (tests, or replays on a COPY of the database)"
    )
    p.add_argument("--loop", action="store_true", help="run a pass every --interval minutes")
    p.add_argument("--interval", type=int, default=DEFAULT_INTERVAL_MIN)
    return p


def _setup(argv):
    load_settings()  # before parsing, so $RT_LIVE_* from .env are defaults
    parser = _parser()
    args = parser.parse_args(argv)
    if not args.no_gate and not args.gate:
        args.gate = os.environ.get("RT_LIVE_GATE") or None
        if not args.gate:
            parser.error("pass --gate VERSION (or set RT_LIVE_GATE), or --no-gate explicitly")
    if args.loop and args.now:
        parser.error("--now is for a single pass")
    forecaster = FORECASTERS[args.model]()
    cal = load_calibrator(args.calibrator, args.model_dir) if args.calibrator else None
    gate = None if args.no_gate else load_gate(args.gate, args.gate_dir)
    if gate is not None:
        check_compatible(gate, forecaster.version, cal.version if cal else None)
    cfg = TraderConfig(
        bankroll=args.bankroll,
        margin=args.margin,
        max_quote_age=timedelta(minutes=args.max_age_minutes),
    )  # no assumed depth: live snapshots carry real order-book sizes
    return args, forecaster, cal, gate, cfg


def _one_pass(args, forecaster, cal, gate, cfg, now: str) -> PassResult:
    with closing(get_connection(init_db())) as conn:
        return run_once(
            conn,
            forecaster,
            cfg,
            now,
            cal,
            gate,
            tuple(args.hours),
            timedelta(minutes=args.max_late),
        )


def main_once(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args, forecaster, cal, gate, cfg = _setup(argv)
    if not args.loop:
        print(format_pass(_one_pass(args, forecaster, cal, gate, cfg, args.now or utc_now_iso())))
        return
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    log.info("a pass every %d minutes; Ctrl+C to stop", args.interval)
    try:
        while True:
            try:
                log.info(format_pass(_one_pass(args, forecaster, cal, gate, cfg, utc_now_iso())))
            except Exception:  # one bad pass must not stop the loop; the next one retries
                log.exception("pass failed")
            now = datetime.now(UTC)
            step = args.interval * 60
            time.sleep(step - (now.timestamp() % step) + 1)  # wake just after the boundary
    except KeyboardInterrupt:
        log.info("stopped")


if __name__ == "__main__":
    main_once()
