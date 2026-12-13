"""The "no proven edge, no trade" gate: decides WHEN the trader may trade at all.

    uv run rt-gate --run-id bt-dev-...                # build and freeze a gate from a dev run
    uv run rt-backtest --gate gate-v1-XXXX            # backtest through it
    uv run rt-predict-once --gate gate-v1-XXXX        # live, through the same gate

The trading rule (rules.decide) trades whenever our probability differs from
the price by more than a margin. That assumes our probability is at least as
good as the price. The gate checks that assumption first, on evidence:

1. Take a dev backtest run whose numbers are out of sample: either raw (the
   forecaster was never fit on dev) or calibrated forward in time
   (rt-backtest --calibrator-cv: each decision's calibrator saw only films
   settled before it; the first few decisions, before enough films settled, are
   raw). An in-sample calibrated run is refused: its Brier flatters itself
   (0.032 in-sample gain vs 0.005 cross-validated in #37). So is an older
   leave-one-film-out run: its folds learned from films that settled later.
2. Split its scored predictions into horizon buckets by hours to scheduled
   settlement (the same 7d / 3d / 24h as the reports).
3. In each bucket, compare our Brier with the market's on the SAME rows, with a
   paired bootstrap that resamples whole films (a film's markets are nearly one
   bet, so rows are not independent).
4. A bucket opens only if ours beats the market by at least `min_improvement`,
   the upper end of the 90% CI is below zero (we are better even in the
   unlucky case), and at least `min_films` films back it. Otherwise it is
   closed, and so is any horizon the dev run never covered.

The result is frozen as data/models/gates/<version>.json (like a calibrator,
rule 6) with the rule, every bucket's numbers, the run it came from and the dev
film list. The backtest and the live job load it by version and pass it to
forecasters.forecast_and_trade() (rule 2). A blocked decision is still logged
in `predictions`, with gate_version and gate_reason (rule 5); it just never
reaches rules.decide().

Caveat: a gate chosen on dev and then backtested on dev is itself in-sample if
any bucket opens (we picked the buckets that looked good). The honest check of
an open bucket is the test split (#44). A gate that stays closed has no such
problem: sitting out cannot be overfit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from rt_forecast.db.db import get_connection, init_db, load_settings, utc_now_iso
from rt_forecast.evaluation import bootstrap_diff_ci, brier_score
from rt_forecast.splits import events_in

FIT_SPLIT = "dev"
FORMAT_VERSION = 1
METHOD = "brier-vs-market-by-horizon"

# Horizon buckets: hours from as_of to the market's SCHEDULED settlement
# (contract terms, known when it opens). [lo, hi). Centered on the backtest's
# 24h / 72h / 168h points; past 240h there is no dev evidence, so no bucket.
BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("24h", 0.0, 48.0),
    ("72h", 48.0, 120.0),
    ("168h", 120.0, 240.0),
)


@dataclass(frozen=True)
class GateRule:
    """What "proven edge" means. Stored in the gate, so a gate says how it was decided."""

    min_improvement: float = 0.01  # our Brier must be at least this much below the market's
    require_ci: bool = True  # and the 90% CI of (ours - market) must sit entirely below 0
    ci_level: float = 0.90
    min_films: int = 10  # fewer films than this is an anecdote, not evidence


@dataclass(frozen=True)
class Bucket:
    name: str
    lo_hours: float
    hi_hours: float
    open: bool
    reason: str
    n: int = 0
    films: int = 0
    brier_ours: float | None = None
    brier_market: float | None = None
    diff: float | None = None  # ours - market (negative = we are better)
    ci: tuple[float, float] | None = None


@dataclass(frozen=True)
class GateDecision:
    bucket: str | None
    allowed: bool
    reason: str | None  # None when allowed; otherwise why this decision may not trade


@dataclass(frozen=True)
class Gate:
    """A frozen gate. Load it by version; never edit one in place."""

    version: str
    method: str
    rule: GateRule
    buckets: tuple[Bucket, ...]
    model_version: str  # the forecaster it was measured on
    calibrator_version: str | None  # base calibrator (folds of it in the fit run), or None
    fit_run_id: str
    fit_split: str
    fit_films: list[str]
    n_fit: int
    data_hash: str
    built_at: str
    format_version: int = FORMAT_VERSION
    notes: dict = field(default_factory=dict)

    @property
    def open_buckets(self) -> list[str]:
        return [b.name for b in self.buckets if b.open]

    def check(self, conn: sqlite3.Connection, ticker: str, as_of: str) -> GateDecision:
        """May this market be traded at as_of? Reads only the market's scheduled settlement."""
        row = conn.execute("SELECT settles_at FROM markets WHERE ticker = ?", (ticker,)).fetchone()
        if row is None or row[0] is None:
            return GateDecision(None, False, f"{self.version}: no scheduled settlement")
        hours = (_parse(row[0]) - _parse(as_of)).total_seconds() / 3600
        b = self.bucket_for(hours)
        if b is None:
            return GateDecision(
                None, False, f"{self.version}: {hours:.0f}h before settlement has no dev evidence"
            )
        if b.open:
            return GateDecision(b.name, True, None)
        return GateDecision(b.name, False, f"{self.version}: {b.name} closed: {b.reason}")

    def bucket_for(self, hours: float) -> Bucket | None:
        for b in self.buckets:
            if b.lo_hours <= hours < b.hi_hours:
                return b
        return None


def _parse(ts: str) -> datetime:
    return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def base_calibrator(version: str | None) -> str | None:
    """'cal-iso-v1-X-fwd6-ab12cd' -> 'cal-iso-v1-X': a fold is the same recipe."""
    return re.sub(r"-(fwd\d+-[0-9a-f]+|lofo-.*)$", "", version) if version else None


# --- Building ---------------------------------------------------------------------


def _check_run(conn: sqlite3.Connection, run_id: str) -> tuple[str, str | None]:
    """The run's model and base calibrator; refuses anything that isn't dev and out of sample."""
    dev = events_in(conn, FIT_SPLIT)
    if not dev:
        raise ValueError("no dev films in the database")
    marks = ",".join("?" * len(dev))
    (outside,) = conn.execute(
        f"SELECT COUNT(*) FROM predictions p JOIN markets m ON m.ticker = p.ticker "
        f"WHERE p.run_id = ? AND m.event_ticker NOT IN ({marks})",
        (run_id, *dev),
    ).fetchone()
    if outside:
        raise ValueError(f"{run_id} has {outside} predictions on non-dev films: refusing")
    rows = conn.execute(
        "SELECT DISTINCT run_mode, model_version, calibrator_version, gate_version "
        "FROM predictions WHERE run_id = ?",
        (run_id,),
    ).fetchall()
    if not rows:
        raise ValueError(f"no predictions for run {run_id}")
    if {r[0] for r in rows} != {"backtest"}:
        raise ValueError(f"{run_id} is not a backtest run")
    if len({r[1] for r in rows}) != 1:
        raise ValueError(f"{run_id} mixes model versions")
    if any(r[3] is not None for r in rows):
        raise ValueError(f"{run_id} was itself gated: build from an ungated run")
    cals = {r[2] for r in rows}
    if cals == {None}:
        return rows[0][1], None
    folds = {c for c in cals if c is not None}  # None here = forward run's raw warm-up
    if any("-lofo-" in c for c in folds):
        raise ValueError(
            f"{run_id} used leave-one-film-out folds, which learned from films that "
            "settled later: rerun rt-backtest --calibrator-cv (forward in time)"
        )
    if any("-fwd" not in c for c in folds):
        raise ValueError(
            f"{run_id} is calibrated in-sample (its Brier flatters itself): "
            "build the gate from an rt-backtest --calibrator-cv run"
        )
    bases = {base_calibrator(c) for c in folds}
    if len(bases) != 1:
        raise ValueError(f"{run_id} mixes calibrators: {sorted(bases)}")
    return rows[0][1], bases.pop()


def score_bucket(name, lo, hi, rows, rule: GateRule) -> Bucket:
    """One bucket's numbers and verdict. rows: backtest.Scored for this bucket."""
    films = len({r.event for r in rows})
    if not rows:
        return Bucket(name, lo, hi, False, "no dev predictions at this horizon")
    ours = [r.ours for r in rows]
    mkt = [r.market for r in rows]
    y = [r.y for r in rows]
    b_ours, b_mkt = brier_score(ours, y), brier_score(mkt, y)
    diff = b_ours - b_mkt
    ci = bootstrap_diff_ci(brier_score, ours, mkt, y, [r.event for r in rows], level=rule.ci_level)
    stats = f"dev Brier ours {b_ours:.3f} vs market {b_mkt:.3f}, diff {diff:+.3f} " + (
        f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
    )
    if films < rule.min_films:
        verdict, ok = f"only {films} films (< {rule.min_films})", False
    elif diff > -rule.min_improvement:
        verdict, ok = "not better than the market by the margin", False
    elif rule.require_ci and ci[1] >= 0:
        verdict, ok = "CI includes zero", False
    else:
        verdict, ok = "proven edge", True
    return Bucket(
        name, lo, hi, ok, f"{stats}: {verdict}", len(rows), films, b_ours, b_mkt, diff, ci
    )


def build_gate(conn: sqlite3.Connection, run_id: str, rule: GateRule | None = None) -> Gate:
    """Measure one dev run per horizon bucket and decide which buckets may trade."""
    # Imported here: backtest imports this module to load gates.
    from rt_forecast.backtest import scored_predictions

    rule = rule or GateRule()
    model_version, calibrator_version = _check_run(conn, run_id)
    scored = scored_predictions(conn, run_id)  # dev rows with a result and a market price
    if not scored:
        raise ValueError(f"{run_id} has no scored dev predictions")
    buckets = tuple(
        score_bucket(name, lo, hi, [s for s in scored if lo <= s.hours_before < hi], rule)
        for name, lo, hi in BUCKETS
    )
    blob = json.dumps(
        sorted((s.ticker, s.as_of, round(s.ours, 9), round(s.market, 9), s.y) for s in scored)
    )
    dh = hashlib.sha256(blob.encode()).hexdigest()[:12]
    key = (METHOD, asdict(rule), BUCKETS, model_version, calibrator_version, run_id, dh)
    tag = hashlib.sha256(repr(key).encode()).hexdigest()[:8]
    return Gate(
        version=f"gate-v1-{tag}",
        method=METHOD,
        rule=rule,
        buckets=buckets,
        model_version=model_version,
        calibrator_version=calibrator_version,
        fit_run_id=run_id,
        fit_split=FIT_SPLIT,
        fit_films=sorted({s.event for s in scored}),
        n_fit=len(scored),
        data_hash=dh,
        built_at=utc_now_iso(),
    )


# --- Freezing ------------------------------------------------------------------------


def default_gate_dir() -> Path:
    return Path("data/models/gates")


def _to_json(gate: Gate) -> dict:
    data = asdict(gate)
    for b in data["buckets"]:
        b["ci"] = list(b["ci"]) if b["ci"] is not None else None
    return data


def save_gate(gate: Gate, directory: Path | None = None) -> Path:
    """Write <version>.json. An existing version is never overwritten (rule 3)."""
    directory = Path(directory or default_gate_dir())
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{gate.version}.json"
    if path.exists():
        old = load_gate(gate.version, directory)
        if (old.data_hash, old.buckets) != (gate.data_hash, gate.buckets):
            raise ValueError(f"{path} exists with different contents: refusing to overwrite")
        return path
    path.write_text(json.dumps(_to_json(gate), indent=2) + "\n", encoding="utf-8")
    return path


def load_gate(version: str, directory: Path | None = None) -> Gate:
    path = Path(directory or default_gate_dir()) / f"{version}.json"
    if not path.exists():
        raise FileNotFoundError(f"no gate {version} in {path.parent}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported format_version {data.get('format_version')}")
    data["rule"] = GateRule(**data["rule"])
    data["buckets"] = tuple(
        Bucket(**{**b, "ci": tuple(b["ci"]) if b["ci"] is not None else None})
        for b in data["buckets"]
    )
    gate = Gate(**data)
    if gate.version != version or gate.method != METHOD:
        raise ValueError(f"{path} does not hold gate {version}")
    return gate


def check_compatible(
    gate: Gate, model_version: str, calibrator_version: str | None, warmup: bool = False
) -> None:
    """A gate measured one model + calibrator; using it on another would be borrowed evidence.

    warmup (backtest only): a forward-in-time replay trades raw until enough
    films have settled, and the gate was measured on that same mix.
    """
    if gate.model_version != model_version:
        raise ValueError(
            f"gate {gate.version} measured {gate.model_version!r}, not {model_version!r}"
        )
    if warmup and calibrator_version is None:
        return
    if gate.calibrator_version != base_calibrator(calibrator_version):
        raise ValueError(
            f"gate {gate.version} measured calibrator {gate.calibrator_version!r}, "
            f"not {base_calibrator(calibrator_version)!r}"
        )


# --- Report / CLI ----------------------------------------------------------------------


def format_gate(gate: Gate) -> str:
    r = gate.rule
    lines = [
        f"Gate {gate.version} ({gate.method}), built {gate.built_at}",
        f"From run {gate.fit_run_id}: model {gate.model_version}, "
        f"calibrator {gate.calibrator_version or 'none'}",
        f"{gate.n_fit} scored predictions on {len(gate.fit_films)} {gate.fit_split} films",
        f"Rule: open only if Brier ours - market <= -{r.min_improvement}"
        + (f", {r.ci_level:.0%} film-level CI below 0" if r.require_ci else "")
        + f", at least {r.min_films} films",
        "",
        "  bucket  hours       rows films  ours   mkt    diff [CI]               verdict",
    ]
    for b in gate.buckets:
        span = f"[{b.lo_hours:g},{b.hi_hours:g})"
        if b.n:
            nums = (
                f"{b.n:5d} {b.films:5d}  {b.brier_ours:.3f}  {b.brier_market:.3f}  "
                f"{b.diff:+.3f} [{b.ci[0]:+.3f}, {b.ci[1]:+.3f}]"
            )
        else:
            nums = f"{0:5d} {0:5d}  {'-':>5}  {'-':>5}  {'-':>24}"
        lines.append(f"  {b.name:6s}  {span:10s} {nums}  {'OPEN' if b.open else 'closed'}")
    lines += ["", f"Open buckets: {', '.join(gate.open_buckets) or 'none (the trader sits out)'}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build and freeze a no-proven-edge gate.")
    parser.add_argument("--run-id", required=True, help="dev backtest run (raw or --calibrator-cv)")
    parser.add_argument("--min-improvement", type=float, default=GateRule.min_improvement)
    parser.add_argument("--min-films", type=int, default=GateRule.min_films)
    parser.add_argument("--no-ci", action="store_true", help="don't require the CI to exclude 0")
    parser.add_argument("--gate-dir", type=Path, default=default_gate_dir())
    parser.add_argument("--report-dir", type=Path, default=Path("data/reports"))
    args = parser.parse_args(argv)
    rule = GateRule(
        min_improvement=args.min_improvement, require_ci=not args.no_ci, min_films=args.min_films
    )
    load_settings()
    with closing(get_connection(init_db())) as conn:
        gate = build_gate(conn, args.run_id, rule)
    path = save_gate(gate, args.gate_dir)
    text = format_gate(gate) + f"\nSaved {path}"
    print(text)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / f"gate_{gate.version}.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
