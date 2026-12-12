"""Final test-set evaluation (#44): the frozen setup, scored once on the test films.

    uv run rt-test-eval --no-calibrator --gate gate-v1-XXXX           # dry run: checks only
    uv run rt-test-eval --no-calibrator --gate gate-v1-XXXX --final   # the one real run

Rule 4: the test films are scored once, at the very end, and nothing is
changed after seeing the result. This module makes that hard to get wrong:

1. The setup is stated in full. The model is the frozen prior-only forecast,
   the trader settings are rt-backtest's defaults (nothing here can be tuned),
   and the calibrator and gate must each be named or explicitly refused
   (--no-calibrator / --no-gate), so nothing is frozen by accident.
2. A dry run comes first. Without --final it checks that the calibrator and
   gate were fit on dev for this exact model, counts the test films and
   decision points, and confirms nothing has touched the test markets yet. It
   reads market terms and the prediction log only: no test result, no price.
3. --final runs once. It refuses if any other run has logged a prediction on a
   test-film market. The same run can be resumed after a crash (the replay is
   idempotent: a repeat records 'duplicate', never a second trade).
4. Before anything is scored, a manifest records the setup, the exact test
   set (films, markets, decision points, with a SHA-256 fingerprint), the git
   commit and the time, next to the report. A resume must match the setup and
   the test set exactly, so data added after the first report was seen can
   never be scored. Predictions from this run without a manifest are refused.

Rule 2: the replay is rt-backtest's own timeline() + replay(), so every test
decision goes through forecast_and_trade(), the same step as dev and live.

With a gate, the same setup is also replayed WITHOUT the gate in the same
--final run. Both are declared here, before any result is seen, so the report
can show what the gate did on test without a second look at the test set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from rt_forecast.backtest import (
    HORIZONS_HOURS,
    Point,
    Report,
    build_report,
    format_report,
    make_run_id,
    replay,
    save_report,
    timeline,
)
from rt_forecast.calibration import (
    Calibrator,
    default_calibrator_dir,
    load_calibrator,
    reliability_lines,
)
from rt_forecast.db.db import get_connection, init_db, load_settings, to_utc_iso
from rt_forecast.forecasters import PriorOnly
from rt_forecast.splits import events_in
from rt_forecast.trading.gate import Gate, check_compatible, default_gate_dir, load_gate
from rt_forecast.trading.rules import TraderConfig
from rt_forecast.trading.sim import SimTrader

SPLIT = "test"
# rt-backtest's defaults, fixed: the test set must not see a setting tuned for it.
BANKROLL = 1000.0
FROZEN_CFG = TraderConfig(
    bankroll=BANKROLL, margin=0.03, max_quote_age=timedelta(hours=6), assumed_depth=25.0
)


class AlreadyScored(RuntimeError):
    """Another run already logged predictions on the test films: rule 4 says once."""


@dataclass(frozen=True)
class Setup:
    forecaster: PriorOnly
    calibrator: Calibrator | None
    gate: Gate | None
    cfg: TraderConfig = FROZEN_CFG
    hours: tuple[int, ...] = tuple(HORIZONS_HOURS)

    @property
    def calibrator_version(self) -> str | None:
        return self.calibrator.version if self.calibrator else None

    def run_id(self, gated: bool = True) -> str:
        gate = self.gate.version if (gated and self.gate) else None
        return make_run_id(
            SPLIT,
            self.forecaster,
            self.cfg,
            self.hours,
            self.calibrator_version,
            gate,
            prefix="final",
        )

    def run_ids(self) -> list[str]:
        """The primary run first; with a gate, the declared ungated comparison second."""
        return [self.run_id(gated=True)] + ([self.run_id(gated=False)] if self.gate else [])


def check_setup(setup: Setup) -> None:
    """The calibrator and gate must be dev-fit evidence about this exact model."""
    model = setup.forecaster.version
    cal = setup.calibrator
    if cal is not None:
        if cal.model_version != model:
            raise ValueError(
                f"calibrator {cal.version} was fit on {cal.model_version!r}, not {model!r}"
            )
        if cal.fit_split != "dev":
            raise ValueError(f"calibrator {cal.version} was fit on {cal.fit_split!r}, not dev")
    if setup.gate is not None:
        check_compatible(setup.gate, model, setup.calibrator_version)
        if setup.gate.fit_split != "dev":
            raise ValueError(f"gate {setup.gate.version} was built on {setup.gate.fit_split!r}")


def other_runs_on_test(conn, events: list[str], allowed: list[str]) -> list[str]:
    """Run ids, other than `allowed`, with a logged prediction on a test-film market."""
    if not events:
        return []
    marks = ",".join("?" * len(events))
    rows = conn.execute(
        f"""
        SELECT DISTINCT p.run_id FROM predictions p JOIN markets m ON m.ticker = p.ticker
        WHERE m.event_ticker IN ({marks}) ORDER BY 1
        """,
        events,
    ).fetchall()
    return [r[0] for r in rows if r[0] not in allowed]


def own_predictions(conn, events: list[str], run_ids: list[str]) -> bool:
    """Whether these run ids already logged a prediction on a test-film market."""
    if not events or not run_ids:
        return False
    ev, ids = ",".join("?" * len(events)), ",".join("?" * len(run_ids))
    row = conn.execute(
        f"""
        SELECT 1 FROM predictions p JOIN markets m ON m.ticker = p.ticker
        WHERE m.event_ticker IN ({ev}) AND p.run_id IN ({ids}) LIMIT 1
        """,
        [*events, *run_ids],
    ).fetchone()
    return row is not None


@dataclass(frozen=True)
class Plan:
    events: list[str]
    decisions: list[Point]  # the exact (as_of, ticker) points --final scores
    run_ids: list[str]
    touched_by: list[str]

    @property
    def films(self) -> int:
        return len(self.events)

    @property
    def markets(self) -> int:
        return len({pt.ticker for pt in self.decisions})

    @property
    def points(self) -> int:
        return len(self.decisions)


def frozen_test_set(events: list[str], decisions: list[Point]) -> dict:
    """The frozen test set, in full, plus a SHA-256 fingerprint of it."""
    record = {
        "events": sorted(events),
        "decision_points": [[pt.as_of, pt.ticker] for pt in sorted(decisions)],
    }
    blob = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"sha256": hashlib.sha256(blob).hexdigest(), **record}


def plan(conn, setup: Setup) -> Plan:
    """What --final would do. Reads market terms and the prediction log only."""
    check_setup(setup)
    events = events_in(conn, SPLIT)
    return Plan(
        events=events,
        decisions=timeline(conn, events, setup.hours),
        run_ids=setup.run_ids(),
        touched_by=other_runs_on_test(conn, events, setup.run_ids()),
    )


def git_state() -> dict:
    """Which code ran: the commit, and whether the working tree had changes."""

    def git(*args: str) -> str:
        try:
            out = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
            return out.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def manifest(setup: Setup, p: Plan, started_at: str) -> dict:
    cfg = {k: (str(v) if isinstance(v, timedelta) else v) for k, v in asdict(setup.cfg).items()}
    return {
        "task": "#44 final test-set evaluation",
        "split": SPLIT,
        "run_ids": p.run_ids,
        "model_version": setup.forecaster.version,
        "calibrator_version": setup.calibrator_version,
        "gate_version": setup.gate.version if setup.gate else None,
        "trader_config": cfg,
        "hours": list(setup.hours),
        "films": p.films,
        "markets": p.markets,
        "decision_points": p.points,
        "test_set": frozen_test_set(p.events, p.decisions),
        "git": git_state(),
        "started_at": started_at,
    }


# What a resume must match exactly. The commit and start time may differ (a crash fix).
FROZEN_KEYS = (
    "split",
    "run_ids",
    "model_version",
    "calibrator_version",
    "gate_version",
    "trader_config",
    "hours",
    "test_set",
)


def write_manifest(path: Path, data: dict) -> None:
    """Written once, before scoring (rule 3: never overwritten). A resume keeps the first.

    A resume is refused unless the setup and the test set are exactly the ones
    first recorded: otherwise a film or market added after the first report was
    seen would be scored, which is a second look at the test set.
    """
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("run_ids") != data["run_ids"]:
            raise AlreadyScored(f"{path} records a different run: {old.get('run_ids')}")
        changed = [k for k in FROZEN_KEYS if old.get(k) != data[k]]
        if changed:
            raise AlreadyScored(
                f"{path} was frozen with a different {', '.join(changed)}: "
                "rule 4 allows no change after the first run, so this resume is refused"
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run_final(conn, setup: Setup, report_dir: Path, now: str | None = None) -> list[Report]:
    """The one real run. Refuses if another run has touched the test films."""
    p = plan(conn, setup)
    if p.touched_by:
        raise AlreadyScored(
            "the test films already have predictions from "
            + ", ".join(p.touched_by)
            + ": rule 4 allows one test run, so this one is refused"
        )
    path = report_dir / f"test_{p.run_ids[0]}_manifest.json"
    if not path.exists() and own_predictions(conn, p.events, p.run_ids):
        raise AlreadyScored(
            f"this run already has test predictions but {path} is missing: "
            "the frozen test set cannot be checked, so the resume is refused"
        )
    started = now or to_utc_iso(datetime.now(UTC))
    write_manifest(path, manifest(setup, p, started))

    events, points = p.events, p.decisions  # exactly what the manifest froze
    cal = setup.calibrator
    calibrator_for = (lambda _ticker, _as_of: cal) if cal else None  # frozen: no refit on test
    reports = []
    for run_id in p.run_ids:
        gate = setup.gate if run_id == setup.run_id(gated=True) else None
        trader = SimTrader(conn, setup.cfg, run_id, setup.forecaster.version)
        outcomes = replay(conn, trader, setup.forecaster, points, calibrator_for, gate)
        reports.append(build_report(conn, run_id, len(events), outcomes))
    return reports


def format_test_report(r: Report, label: str) -> str:
    text = format_report(r, BANKROLL, split=SPLIT)
    lines = [f"=== {label} ===", text, "", "Reliability (test):"]
    if r.scored:
        y = [s.y for s in r.scored]
        lines += reliability_lines("ours", [s.ours for s in r.scored], y)
        lines += reliability_lines("market", [s.market for s in r.scored], y)
    else:
        lines.append("  nothing scored")
    return "\n".join(lines)


def format_plan(setup: Setup, p: Plan) -> str:
    lines = [
        "Frozen setup:",
        f"  model       {setup.forecaster.version}",
        f"  calibrator  {setup.calibrator_version or 'none'}",
        f"  gate        {setup.gate.version if setup.gate else 'none'}",
        f"  trader      {setup.cfg}",
        f"Test set: {p.films} films, {p.markets} markets, {p.points} decision points per run",
        "Runs: " + ", ".join(p.run_ids),
    ]
    if p.touched_by:
        lines.append("REFUSED: the test films already have predictions from:")
        lines += [f"  {run_id}" for run_id in p.touched_by]
    else:
        lines.append("The test films are untouched.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Score the frozen setup once on the test films (#44). Dry run unless --final."
    )
    cal_group = parser.add_mutually_exclusive_group(required=True)
    cal_group.add_argument("--calibrator", help="frozen calibrator version, fit on dev")
    cal_group.add_argument("--no-calibrator", action="store_true", help="use raw probabilities")
    gate_group = parser.add_mutually_exclusive_group(required=True)
    gate_group.add_argument("--gate", help="frozen gate version, built on dev")
    gate_group.add_argument("--no-gate", action="store_true", help="explicitly ungated")
    parser.add_argument("--final", action="store_true", help="the one real run (default: dry run)")
    parser.add_argument("--model-dir", type=Path, default=default_calibrator_dir())
    parser.add_argument("--gate-dir", type=Path, default=default_gate_dir())
    parser.add_argument("--report-dir", type=Path, default=Path("data/reports"))
    args = parser.parse_args(argv)

    setup = Setup(
        forecaster=PriorOnly(),
        calibrator=load_calibrator(args.calibrator, args.model_dir) if args.calibrator else None,
        gate=load_gate(args.gate, args.gate_dir) if args.gate else None,
    )
    load_settings()
    with closing(get_connection(init_db())) as conn:
        try:
            p = plan(conn, setup)
        except ValueError as e:  # a calibrator or gate that isn't evidence for this model
            parser.error(str(e))
        print(format_plan(setup, p))
        if not args.final:
            print("\nDry run: nothing was scored. Add --final for the one real run.")
            return
        try:
            reports = run_final(conn, setup, args.report_dir)
        except AlreadyScored as e:
            parser.exit(1, f"rt-test-eval: {e}\n")

    labels = ["frozen setup", "same setup without the gate (declared)"][: len(reports)]
    for r, label in zip(reports, labels, strict=True):
        text = format_test_report(r, label)
        print("\n" + text)
        txt, films = save_report(r, text, args.report_dir)
        print(f"\nSaved {txt} and {films}")


if __name__ == "__main__":
    main()
