"""Backtest runner: replay past markets through the live code path, then score the run.

    uv run rt-backtest                          # dev films, prior-only forecast
    uv run rt-backtest --assume-depth 10        # a thinner assumed order book
    uv run rt-backtest --n-final 300            # the forecast with another review count
    uv run rt-backtest --calibrator cal-iso-v1-XXXX           # through a frozen calibrator
    uv run rt-backtest --calibrator cal-iso-v1-XXXX --calibrator-cv
                                                # calibrated only on films settled by then (#37)
    uv run rt-backtest --gate gate-v1-XXXX      # trade only where dev proved an edge

Two halves, kept apart on purpose:

1. Replay (decisions). For every market of the dev films, at 7 days, 3 days and
   24 hours before its scheduled settlement (all films together, in time
   order), call forecasters.forecast_and_trade(): the same function a live job
   would call with as_of = now (rule 2). It logs a `predictions` row with the
   model version, as_of, our probability and the market's bid/ask (rule 5) and
   may record a simulated trade. Nothing in this half reads a market's result.
   Markets are not filtered on "has it settled" either: whether a market
   settled is itself future information.

2. Report (evaluation). Afterwards, read this run's predictions and trades
   back from the database, join the results, and score: P&L, trade count,
   Brier ours vs the market's price at the same as_of (market_baseline.price_at),
   overall, per horizon and per film. Only this half reads `result`.

Reruns: the run_id is built from the model version and the trader settings, so
running the same command again finds every prediction already logged and
every trade already recorded ('duplicate'), and adds nothing (rule 3). A
different model or setting gets a new run_id, so old runs are never touched.

Calibration (#37): with --calibrator, every raw probability goes through a
frozen calibrator (rt-calibrate) and the trader acts on the calibrated one.
That calibrator was fit on these same dev films, so its run is in-sample and
flatters itself. --calibrator-cv refits the same recipe, at each as_of, on only
the dev films whose markets had all settled before it (an expanding window in
time), so P&L and Brier are out of sample and no decision learns from a later
film (rule 1). Until --cv-min-films films have settled there is too little to
fit, and those decisions use the raw probability, as a live system without a
calibrator yet would. (Leave-one-film-out would train on films settling after
the decision: fine as a diagnostic in rt-calibrate, wrong for a replay.)

Gate: with --gate, a frozen "no proven edge, no trade" gate (rt-gate) blocks
decisions in horizon buckets where the model never beat the market on dev.
Blocked decisions are still logged (outcome 'gated', with the gate's reason).

The as_of points are the market baseline's (same horizons, never after
close_at), so the Brier scores here line up with rt-market-baseline and
rt-compare-forecast. Dev only: the test split is touched once, at the end.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sqlite3
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path

from rt_forecast.calibration import (
    Calibrator,
    default_calibrator_dir,
    film_settled_at,
    load_calibrator,
    load_fit_points,
    refit_on,
)
from rt_forecast.db.db import get_connection, init_db, load_settings, to_utc_iso
from rt_forecast.evaluation import bootstrap_diff_ci, brier_score
from rt_forecast.forecasters import Forecaster, PriorOnly, forecast_and_trade
from rt_forecast.models.base_rate_prior import DEFAULT_N_FINAL, DEFAULT_N_FINAL_SD
from rt_forecast.models.market_baseline import HORIZONS_HOURS, price_at
from rt_forecast.splits import events_in
from rt_forecast.trading.gate import Gate, default_gate_dir, load_gate
from rt_forecast.trading.rules import TraderConfig
from rt_forecast.trading.sim import OUTCOMES, SimTrader, _parse

ALLOWED_SPLITS = ("dev",)


# --- 1. Replay -----------------------------------------------------------------


@dataclass(frozen=True, order=True)
class Point:
    """One decision: a market at a moment. Sorts by as_of first (field order)."""

    as_of: str
    ticker: str


def timeline(conn: sqlite3.Connection, events: list[str], hours: tuple[int, ...]) -> list[Point]:
    """Every (as_of, market) to visit, in time order.

    as_of = scheduled settlement minus each horizon, but never after close_at
    (the market baseline's rule). Uses only contract terms (settles_at,
    close_at), which are known when the market opens.

    Every horizon must be positive: 0 or less would put as_of at or after
    scheduled settlement, and then it is no longer a pre-settlement backtest.
    """
    if any(h <= 0 for h in hours):
        raise ValueError(f"every horizon must be a positive number of hours, got {hours}")
    if not events:
        return []
    marks = ",".join("?" * len(events))
    rows = conn.execute(
        f"SELECT ticker, settles_at, close_at FROM markets "
        f"WHERE event_ticker IN ({marks}) AND settles_at IS NOT NULL",
        events,
    ).fetchall()
    points = set()
    for ticker, settles_at, close_at in rows:
        for h in hours:
            as_of = to_utc_iso(_parse(settles_at) - timedelta(hours=h))
            if close_at is not None:
                as_of = min(as_of, close_at)
            points.add(Point(as_of, ticker))
    return sorted(points)


# (ticker, as_of) -> the calibrator to apply then, or None for the raw probability
CalibratorFor = Callable[[str, str], Calibrator | None]


def replay(
    conn: sqlite3.Connection,
    trader: SimTrader,
    forecaster: Forecaster,
    points: list[Point],
    calibrator_for: CalibratorFor | None = None,
    gate: Gate | None = None,
) -> Counter[str]:
    """Run every point through the live step. Returns how often each outcome happened."""
    outcomes: Counter[str] = Counter()
    for pt in points:
        cal = calibrator_for(pt.ticker, pt.as_of) if calibrator_for else None
        warmup = calibrator_for is not None and cal is None  # forward CV: no fold yet
        result = forecast_and_trade(trader, forecaster, pt.ticker, pt.as_of, cal, gate, warmup)
        outcomes[result.outcome] += 1
    return outcomes


def forward_calibrators(
    conn: sqlite3.Connection, cal: Calibrator, min_films: int = 5
) -> CalibratorFor:
    """At each as_of, `cal`'s recipe refit on only the dev films settled before it.

    "Settled" is the real time the film's last market settled (film_settled_at),
    strictly before as_of, so the film being predicted is never in its own fit
    (it settles after its own decisions). Fewer than `min_films` known films:
    None, i.e. trade on the raw probability.
    """
    _, points = load_fit_points(conn, cal.fit_run_id)
    settled = film_settled_at(conn, cal.fit_films)
    folds: dict[frozenset[str], Calibrator] = {}  # one refit per set of known films

    def pick(_ticker: str, as_of: str) -> Calibrator | None:
        known = frozenset(e for e, at in settled.items() if at < as_of)
        if len(known) < min_films:
            return None
        if known not in folds:
            folds[known] = refit_on(cal, points, known)
        return folds[known]

    return pick


def make_run_id(
    split: str,
    forecaster: Forecaster,
    cfg: TraderConfig,
    hours,
    calibration: str | None = None,
    gate: str | None = None,
    prefix: str = "bt",
) -> str:
    """Same model + same settings -> same run_id, so a rerun adds nothing."""
    key = (split, forecaster.version, cfg, tuple(hours))
    if calibration:  # left out when None, so uncalibrated run_ids stay as they were
        key = (*key, calibration)
    if gate:  # likewise: ungated run_ids are unchanged
        key = (*key, "gate", gate)
    fingerprint = hashlib.sha256(repr(key).encode()).hexdigest()[:8]
    name = forecaster.version + (f"+{calibration}" if calibration else "")
    name += f"+{gate}" if gate else ""
    return f"{prefix}-{split}-{name}-{fingerprint}"


# --- 2. Report -----------------------------------------------------------------


@dataclass(frozen=True)
class Scored:
    """One logged prediction next to the market's price, for a settled market."""

    event: str
    ticker: str
    as_of: str
    hours_before: int  # scheduled settlement minus as_of
    ours: float
    market: float
    y: int


@dataclass
class FilmRow:
    event: str
    predictions: int = 0
    scored: int = 0
    trades: int = 0
    open_trades: int = 0  # market not settled (or voided): no P&L yet
    contracts: float = 0.0  # all trades, open or settled
    cost: float = 0.0  # all trades: money spent is spent, settled or not
    fees: float = 0.0  # all trades
    open_cost: float = 0.0  # cost + fees still tied up in open trades
    payout: float = 0.0
    pnl: float = 0.0  # realized: settled trades only
    brier_ours: float | None = None
    brier_market: float | None = None


@dataclass(frozen=True)
class Report:
    run_id: str
    model_version: str
    calibration: str  # 'none', one version, or how many LOFO folds
    n_films: int
    outcomes: dict[str, int]
    scored: list[Scored]
    films: list[FilmRow]
    gate: str = "none"  # the gate version, or 'none'

    @property
    def trades(self) -> int:
        return sum(f.trades for f in self.films)

    @property
    def pnl(self) -> float:
        return sum(f.pnl for f in self.films)

    @property
    def spent(self) -> float:
        """Cost + fees of every trade, including ones still open."""
        return sum(f.cost + f.fees for f in self.films)

    @property
    def open_cost(self) -> float:
        return sum(f.open_cost for f in self.films)

    @property
    def settled_spent(self) -> float:
        """What the realized P&L was earned on: the denominator for return."""
        return self.spent - self.open_cost


def scored_predictions(conn: sqlite3.Connection, run_id: str) -> list[Scored]:
    """This run's predictions on settled markets that had a market price at as_of.

    `ours` is the number the trader acted on: calibrated if there is one, else raw.
    """
    rows = conn.execute(
        """
        SELECT m.event_ticker, p.ticker, p.as_of, COALESCE(p.prob_calibrated, p.prob_raw),
               m.result, m.settles_at
        FROM predictions p JOIN markets m ON m.ticker = p.ticker
        WHERE p.run_id = ? AND m.result IS NOT NULL
        ORDER BY p.as_of, p.ticker
        """,
        (run_id,),
    ).fetchall()
    out = []
    for event, ticker, as_of, ours, result, settles_at in rows:
        price = price_at(conn, ticker, as_of)
        if price is None:
            continue  # the market had no price yet: no forecast to compare with
        hours = round((_parse(settles_at) - _parse(as_of)).total_seconds() / 3600)
        out.append(Scored(event, ticker, as_of, hours, ours, price[0], int(result == "yes")))
    return out


def film_rows(conn: sqlite3.Connection, run_id: str, scored: list[Scored]) -> list[FilmRow]:
    """Per-film predictions, trades, money and Brier for this run."""
    films: dict[str, FilmRow] = {}
    for (event, n) in conn.execute(
        """
        SELECT m.event_ticker, COUNT(*) FROM predictions p JOIN markets m ON m.ticker = p.ticker
        WHERE p.run_id = ? GROUP BY m.event_ticker
        """,
        (run_id,),
    ):
        films[event] = FilmRow(event, predictions=n)
    for event, side, contracts, price, fee, result in conn.execute(
        """
        SELECT m.event_ticker, t.side, t.contracts, t.fill_price, t.fee, m.result
        FROM trades t
        JOIN predictions p ON p.id = t.prediction_id
        JOIN markets m ON m.ticker = t.ticker
        WHERE p.run_id = ? AND t.status IN ('filled', 'partial')
        """,
        (run_id,),
    ):
        f = films[event]
        f.trades += 1
        f.contracts += contracts
        f.cost += contracts * price
        f.fees += fee
        if result is None:
            # Spent, but not won or lost yet: count the money, not a P&L.
            f.open_trades += 1
            f.open_cost += contracts * price + fee
            continue
        f.payout += contracts if result == side else 0.0
        f.pnl = f.payout - (f.cost + f.fees - f.open_cost)
    for f in films.values():
        mine = [s for s in scored if s.event == f.event]
        f.scored = len(mine)
        if mine:
            y = [s.y for s in mine]
            f.brier_ours = brier_score([s.ours for s in mine], y)
            f.brier_market = brier_score([s.market for s in mine], y)
    return sorted(films.values(), key=lambda f: f.event)


def build_report(
    conn: sqlite3.Connection, run_id: str, n_films: int, outcomes: Counter[str]
) -> Report:
    (version,) = conn.execute(
        "SELECT model_version FROM predictions WHERE run_id = ? LIMIT 1", (run_id,)
    ).fetchone() or ("?",)
    cals = [
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT calibrator_version FROM predictions "
            "WHERE run_id = ? AND calibrator_version IS NOT NULL ORDER BY 1",
            (run_id,),
        )
    ]
    if not cals:
        calibration = "none"
    elif len(cals) == 1:
        calibration = cals[0]
    else:
        (n_raw,) = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE run_id = ? AND calibrator_version IS NULL",
            (run_id,),
        ).fetchone()
        calibration = (
            f"{cals[0].split('-fwd')[0]}, {len(cals)} forward-in-time folds, "
            f"{n_raw} early predictions uncalibrated"
        )
    gates = [
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT gate_version FROM predictions "
            "WHERE run_id = ? AND gate_version IS NOT NULL ORDER BY 1",
            (run_id,),
        )
    ]
    scored = scored_predictions(conn, run_id)
    films = film_rows(conn, run_id, scored)
    gate = ", ".join(gates) or "none"
    return Report(run_id, version, calibration, n_films, dict(outcomes), scored, films, gate)


def _brier_line(label: str, rows: list[Scored]) -> str:
    if not rows:
        return f"{label:>8}  none"
    ours, mkt, y = [r.ours for r in rows], [r.market for r in rows], [r.y for r in rows]
    b_ours, b_mkt = brier_score(ours, y), brier_score(mkt, y)
    lo, hi = bootstrap_diff_ci(brier_score, ours, mkt, y, [r.event for r in rows])
    return (
        f"{label:>8}  {len(rows):7d} {len({r.event for r in rows}):5d}  "
        f"{b_ours:.3f}  {b_mkt:.3f}  {b_ours - b_mkt:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    )


def format_report(r: Report, bankroll: float, split: str = "dev") -> str:
    lines = [
        f"Backtest {r.run_id}",
        f"Model {r.model_version} on {r.n_films} {split} films",
        f"Calibration: {r.calibration}",
        f"Gate: {r.gate}",
        "Decisions: " + ", ".join(f"{k} {r.outcomes.get(k, 0)}" for k in OUTCOMES),
        "",
        "Brier (lower is better; diff = ours - market, 90% film-level bootstrap CI):",
        "  before  markets films  ours   mkt    diff [90% CI]",
    ]
    for h in sorted({s.hours_before for s in r.scored}, reverse=True):
        lines.append(_brier_line(f"{h}h", [s for s in r.scored if s.hours_before == h]))
    lines.append(_brier_line("all", r.scored))

    settled = r.trades - sum(f.open_trades for f in r.films)
    lines += ["", f"Trades: {r.trades} ({settled} settled, {r.trades - settled} still open)"]
    if r.spent:
        fees = sum(f.fees for f in r.films)
        payout = sum(f.payout for f in r.films)
        lines.append(f"Spent ${r.spent:,.2f} (fees ${fees:,.2f}), open trades included")
        if r.settled_spent:
            lines.append(
                f"Settled: ${r.settled_spent:,.2f} spent -> paid out ${payout:,.2f}; "
                f"P&L ${r.pnl:,.2f} ({r.pnl / r.settled_spent:+.1%} on settled spend)"
            )
        if r.open_cost:
            lines.append(f"Open: ${r.open_cost:,.2f} still in positions not yet settled")
        cash = bankroll + r.pnl - r.open_cost
        lines.append(
            f"Bankroll ${bankroll:,.2f} -> ${cash:,.2f} cash"
            + (f" + ${r.open_cost:,.2f} open at cost" if r.open_cost else "")
        )

    lines += ["", "Per film:", "  film                 preds trades     P&L   Brier ours  mkt"]
    for f in r.films:
        b = (
            f"{f.brier_ours:.3f}  {f.brier_market:.3f}"
            if f.brier_ours is not None
            else "  -      -"
        )
        lines.append(f"  {f.event:20s} {f.predictions:5d} {f.trades:6d} {f.pnl:8.2f}   {b}")
    return "\n".join(lines)


def save_report(r: Report, text: str, report_dir: Path) -> tuple[Path, Path]:
    """The printed summary and a per-film CSV, named after the run."""
    report_dir.mkdir(parents=True, exist_ok=True)
    txt = report_dir / f"backtest_{r.run_id}.txt"
    txt.write_text(text + "\n", encoding="utf-8")
    films = report_dir / f"backtest_{r.run_id}_films.csv"
    with films.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(r.films[0]))) if r.films else None
        if writer:
            writer.writeheader()
            writer.writerows(asdict(f) for f in r.films)
    return txt, films


# --- CLI -------------------------------------------------------------------------


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive number of hours, got {value}")
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Backtest a forecast through the sim trader.")
    parser.add_argument("--split", choices=ALLOWED_SPLITS, default="dev")
    parser.add_argument(
        "--hours",
        type=_positive_int,
        nargs="+",
        default=list(HORIZONS_HOURS),
        help="hours before scheduled settlement (each > 0)",
    )
    parser.add_argument("--n-final", type=float, default=DEFAULT_N_FINAL)
    parser.add_argument("--n-final-sd", type=float, default=DEFAULT_N_FINAL_SD)
    parser.add_argument("--assume-depth", type=float, default=25.0)
    parser.add_argument("--max-age-hours", type=float, default=6.0, help="stale after this")
    parser.add_argument("--bankroll", type=float, default=1000.0)
    parser.add_argument("--margin", type=float, default=0.03)
    parser.add_argument("--run-id", help="default: built from the model and settings")
    parser.add_argument("--report-dir", type=Path, default=Path("data/reports"))
    parser.add_argument("--calibrator", help="frozen calibrator version (rt-calibrate)")
    parser.add_argument(
        "--calibrator-cv",
        action="store_true",
        help="at each decision, refit the calibrator on only films settled by then",
    )
    parser.add_argument(
        "--cv-min-films",
        type=int,
        default=5,
        help="with --calibrator-cv: settled films needed before calibrating (else raw)",
    )
    parser.add_argument("--model-dir", type=Path, default=default_calibrator_dir())
    parser.add_argument("--gate", help="frozen no-proven-edge gate version (rt-gate)")
    parser.add_argument("--gate-dir", type=Path, default=default_gate_dir())
    args = parser.parse_args(argv)
    if args.calibrator_cv and not args.calibrator:
        parser.error("--calibrator-cv needs --calibrator")

    cfg = TraderConfig(
        bankroll=args.bankroll,
        margin=args.margin,
        max_quote_age=timedelta(hours=args.max_age_hours),
        assumed_depth=args.assume_depth,
    )
    forecaster = PriorOnly(n_final=args.n_final, n_final_sd=args.n_final_sd)
    cal = load_calibrator(args.calibrator, args.model_dir) if args.calibrator else None
    gate = load_gate(args.gate, args.gate_dir) if args.gate else None
    tag = cal and (cal.version + (f"-fwd{args.cv_min_films}" if args.calibrator_cv else ""))
    run_id = args.run_id or make_run_id(
        args.split, forecaster, cfg, args.hours, tag, gate and gate.version
    )

    load_settings()
    # init_db() adds any column newer code expects (e.g. calibrator_version) to an old database.
    with closing(get_connection(init_db())) as conn:
        events = events_in(conn, args.split)
        calibrator_for = None
        if cal and args.calibrator_cv:
            calibrator_for = forward_calibrators(conn, cal, args.cv_min_films)
        elif cal:
            calibrator_for = lambda _ticker, _as_of: cal  # noqa: E731
        trader = SimTrader(conn, cfg, run_id, forecaster.version, run_mode="backtest")
        points = timeline(conn, events, tuple(args.hours))
        outcomes = replay(conn, trader, forecaster, points, calibrator_for, gate)
        report = build_report(conn, run_id, len(events), outcomes)

    text = format_report(report, args.bankroll)
    print(text)
    txt, films = save_report(report, text, args.report_dir)
    print(f"\nSaved {txt} and {films}")


if __name__ == "__main__":
    main()
