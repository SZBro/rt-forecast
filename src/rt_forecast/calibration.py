"""Calibration (#37): fix a model's probabilities so that "70%" comes true about 70% of the time.

    uv run rt-calibrate                               # fit on the dev backtest run, isotonic
    uv run rt-calibrate --method platt                # the simpler two-number fit
    uv run rt-calibrate --run-id bt-dev-...           # pick the raw run to fit on

What it does:

1. Reads the predictions a raw (uncalibrated) backtest run logged on DEV films,
   with their results. Dev only: train is what the model learned from, and test
   is touched once, at the very end. Test rows are never even selected.
2. Scores three calibrators honestly, out of sample (see `cross_validate`):
   isotonic regression, Platt scaling, and a blend with the market price (the
   last one for reference only). Fitting and scoring on the same predictions
   would look better than it is, so every calibrated forecast below was made by
   a calibrator that never saw that film.
3. Fits the chosen method on all dev predictions and freezes it as a versioned
   JSON file (rule 6): `data/models/calibrators/<version>.json`, with the fit
   date, the raw run and model version it was fit on, and the dev film list.
4. Writes a reliability plot and table to `data/reports/`.

A calibrator only ever sees one number, our raw probability, and maps it
through a non-decreasing curve, then clips it into [CLIP_LO, CLIP_HI]. It can
fix "too sure" or "not sure enough"; it cannot add knowledge the model lacks.

Using it: `rt-backtest --calibrator <version>` applies a frozen calibrator,
and logs prob_raw, prob_calibrated and calibrator_version on every prediction
(rule 5). `--calibrator-cv` refits it, at each decision, on only the dev films
that had settled by then (rule 1), so the backtest's P&L and Brier are out of
sample and never use a later film's result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from rt_forecast.db.db import get_connection, init_db, load_settings, utc_now_iso
from rt_forecast.evaluation import (
    bootstrap_diff_ci,
    brier_score,
    calibration_table,
    log_loss,
    plot_calibration,
)
from rt_forecast.models.market_baseline import price_at
from rt_forecast.splits import events_in, film_dates

# Never say 0% or 100%. A clipped forecast keeps log loss finite, and the
# trader's Kelly sizing never treats a bet as certain. 2% / 98% is about the
# most a 20-film fit can justify.
CLIP_LO, CLIP_HI = 0.02, 0.98

METHODS = ("isotonic", "platt")
FIT_SPLIT = "dev"
FORMAT_VERSION = 1  # bump if the JSON layout changes


# --- Data ------------------------------------------------------------------------


@dataclass(frozen=True)
class FitPoint:
    """One logged raw prediction on a settled dev market."""

    event: str
    ticker: str
    as_of: str
    p: float  # the model's raw probability (predictions.prob_raw)
    y: int  # 1 if the market settled YES


def load_fit_points(conn: sqlite3.Connection, run_id: str) -> tuple[str, list[FitPoint]]:
    """The run's model version and its raw predictions on settled DEV markets.

    The query only selects rows of dev films, so no test result is ever read.
    A run that also predicted non-dev films is refused outright: it means
    something upstream mixed splits, and quietly dropping those rows would hide it.
    """
    dev = events_in(conn, FIT_SPLIT)
    if not dev:
        raise ValueError("no dev films in the database")
    marks = ",".join("?" * len(dev))
    (outside,) = conn.execute(
        f"""
        SELECT COUNT(*) FROM predictions p JOIN markets m ON m.ticker = p.ticker
        WHERE p.run_id = ? AND m.event_ticker NOT IN ({marks})
        """,
        (run_id, *dev),
    ).fetchone()
    if outside:
        raise ValueError(f"{run_id} has {outside} predictions on non-dev films: refusing to fit")
    versions = conn.execute(
        "SELECT DISTINCT model_version, calibrator_version FROM predictions WHERE run_id = ?",
        (run_id,),
    ).fetchall()
    if not versions:
        raise ValueError(f"no predictions for run {run_id}")
    if len(versions) > 1 or versions[0][1] is not None:
        raise ValueError(f"{run_id} is not one uncalibrated model: {[tuple(v) for v in versions]}")

    rows = conn.execute(
        f"""
        SELECT m.event_ticker, p.ticker, p.as_of, p.prob_raw, m.result
        FROM predictions p JOIN markets m ON m.ticker = p.ticker
        WHERE p.run_id = ? AND m.event_ticker IN ({marks}) AND m.result IS NOT NULL
        ORDER BY p.as_of, p.ticker
        """,
        (run_id, *dev),
    ).fetchall()
    points = [FitPoint(e, t, a, float(p), int(r == "yes")) for e, t, a, p, r in rows]
    return versions[0][0], points


def data_hash(points: list[FitPoint]) -> str:
    """Fingerprint of the exact rows a calibrator was fit on."""
    blob = json.dumps([asdict(pt) for pt in sorted(points, key=lambda x: (x.ticker, x.as_of))])
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


# --- Fitting (pure functions on arrays) -----------------------------------------


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_isotonic(p, y) -> dict:
    """The best non-decreasing step curve through (p, y): a curve, not a formula.

    Pool-adjacent-violators: sort by p, and wherever a higher p has a lower YES
    rate, average those groups together until the rates only go up. Flexible
    (any monotone shape), which is also its risk: with few films it can follow
    noise, and it is flat between knots, so many raw values map to one number.
    """
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    iso.fit(np.asarray(p, float), np.asarray(y, float))
    return {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}


def fit_platt(p, y) -> dict:
    """Two numbers: calibrated = sigmoid(a * logit(p) + b).

    a < 1 pulls forecasts toward the middle (the model was too sure), a > 1
    pushes them out; b shifts everything up or down. Much less flexible than
    isotonic, so much less able to chase noise. A negative a would turn the
    model upside down; if the fit wants that, the raw forecast carries no usable
    signal, so we keep a = 0 and only fit b (always say the base rate).
    """
    from sklearn.linear_model import LogisticRegression

    x = _logit(np.asarray(p, float)).reshape(-1, 1)
    y = np.asarray(y, int)
    if len(set(y.tolist())) < 2:  # all YES or all NO: only the base rate is knowable
        rate = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
        return {"a": 0.0, "b": math.log(rate / (1 - rate))}
    lr = LogisticRegression(C=1e6).fit(x, y)  # C large: essentially unregularized
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    if a < 0:
        rate = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
        a, b = 0.0, math.log(rate / (1 - rate))
    return {"a": a, "b": b}


FITTERS: dict[str, Callable] = {"isotonic": fit_isotonic, "platt": fit_platt}


def apply_params(method: str, params: dict, p) -> np.ndarray:
    """Map raw probabilities through a fitted curve, then clip."""
    p = np.asarray(p, float)
    if method == "isotonic":
        # Linear between knots, flat beyond the ends (same as sklearn's predict).
        out = np.interp(p, params["x"], params["y"])
    elif method == "platt":
        out = 1 / (1 + np.exp(-(params["a"] * _logit(p) + params["b"])))
    else:
        raise ValueError(f"unknown method {method!r}")
    return np.clip(out, CLIP_LO, CLIP_HI)


# --- The frozen calibrator --------------------------------------------------------


@dataclass(frozen=True)
class Calibrator:
    """A fitted, versioned calibrator. Load it by version; never edit one in place."""

    version: str
    method: str
    params: dict
    model_version: str  # the raw model it calibrates (predictions.model_version)
    fit_run_id: str  # the backtest run whose predictions it was fit on
    fit_split: str
    fit_films: list[str]
    n_fit: int
    data_hash: str
    fit_at: str
    clip: tuple[float, float] = (CLIP_LO, CLIP_HI)
    format_version: int = FORMAT_VERSION
    notes: dict = field(default_factory=dict)  # e.g. cross-validated scores at fit time

    def apply(self, p: float) -> float:
        return float(apply_params(self.method, self.params, [p])[0])


def fit_calibrator(
    points: list[FitPoint], method: str, model_version: str, run_id: str
) -> Calibrator:
    """Fit on all the given dev points. The version is a hash of what it was fit on."""
    if method not in FITTERS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if not points:
        raise ValueError("nothing to fit on")
    p = [pt.p for pt in points]
    y = [pt.y for pt in points]
    params = FITTERS[method](p, y)
    dh = data_hash(points)
    # Same method + same data -> same version; anything different -> a new one.
    tag = hashlib.sha256(repr((method, model_version, run_id, dh)).encode()).hexdigest()[:8]
    short = {"isotonic": "iso", "platt": "platt"}[method]
    return Calibrator(
        version=f"cal-{short}-v1-{tag}",
        method=method,
        params=params,
        model_version=model_version,
        fit_run_id=run_id,
        fit_split=FIT_SPLIT,
        fit_films=sorted({pt.event for pt in points}),
        n_fit=len(points),
        data_hash=dh,
        fit_at=utc_now_iso(),
    )


def default_calibrator_dir() -> Path:
    return Path("data/models/calibrators")


def save_calibrator(cal: Calibrator, directory: Path | None = None) -> Path:
    """Write <version>.json. A version that already exists is kept as it is (rule 3)."""
    directory = Path(directory or default_calibrator_dir())
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{cal.version}.json"
    if path.exists():
        old = load_calibrator(cal.version, directory)
        if (old.method, old.params, old.data_hash) != (cal.method, cal.params, cal.data_hash):
            raise ValueError(f"{path} exists with different contents: refusing to overwrite")
        return path  # identical refit: keep the original file and its fit date
    data = asdict(cal)
    data["clip"] = list(cal.clip)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def load_calibrator(version: str, directory: Path | None = None) -> Calibrator:
    """Load a frozen calibrator by version id."""
    path = Path(directory or default_calibrator_dir()) / f"{version}.json"
    if not path.exists():
        raise FileNotFoundError(f"no calibrator {version} in {path.parent}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported format_version {data.get('format_version')}")
    data["clip"] = tuple(data["clip"])
    cal = Calibrator(**data)
    if cal.version != version or cal.method not in METHODS:
        raise ValueError(f"{path} does not hold calibrator {version}")
    return cal


def film_settled_at(conn: sqlite3.Connection, events: list[str]) -> dict[str, str]:
    """When each film's results became known: the time its LAST market settled.

    The real settled_at, not the scheduled Monday: Kalshi sometimes settles days
    late, and a result nobody has seen yet can't be learned from. A film with an
    unsettled market is left out (its results aren't all known).
    """
    if not events:
        return {}
    marks = ",".join("?" * len(events))
    rows = conn.execute(
        f"""
        SELECT event_ticker, MAX(settled_at), COUNT(*) - COUNT(settled_at)
        FROM markets WHERE event_ticker IN ({marks}) GROUP BY event_ticker
        """,
        events,
    ).fetchall()
    return {event: at for event, at, unsettled in rows if at is not None and unsettled == 0}


def refit_on(cal: Calibrator, points: list[FitPoint], events: set[str]) -> Calibrator:
    """The same recipe as `cal`, fit only on these films' points (one backtest fold).

    Not frozen or saved: its version names the fold (film count + data hash),
    so the logged predictions show exactly which fit made them.
    """
    if data_hash(points) != cal.data_hash:
        raise ValueError(f"these are not the points {cal.version} was fit on")
    keep = [pt for pt in points if pt.event in events]
    if not keep:
        raise ValueError("no points for these films")
    films = sorted({pt.event for pt in keep})
    params = FITTERS[cal.method]([pt.p for pt in keep], [pt.y for pt in keep])
    dh = data_hash(keep)
    return Calibrator(
        **{
            **asdict(cal),
            "version": f"{cal.version}-fwd{len(films)}-{dh[:6]}",
            "params": params,
            "fit_films": films,
            "n_fit": len(keep),
            "data_hash": dh,
            "clip": cal.clip,
        }
    )


# --- Honest evaluation --------------------------------------------------------------


def lofo_folds(points: list[FitPoint]) -> list[tuple[list[int], list[int]]]:
    """Leave one film out: fit on 19 films, predict the 20th, for each film.

    By film, never by row: one film's markets and as_of points are nearly the
    same bet, so a row-level split would let the calibrator peek at the answer.
    """
    events = sorted({pt.event for pt in points})
    folds = []
    for e in events:
        test = [i for i, pt in enumerate(points) if pt.event == e]
        train = [i for i, pt in enumerate(points) if pt.event != e]
        folds.append((train, test))
    return folds


def forward_folds(
    points: list[FitPoint], dates: dict[str, str], min_films: int = 5
) -> list[tuple[list[int], list[int]]]:
    """Time-ordered: predict each settlement date's films from films that settled earlier.

    Stricter than leave-one-out (never learns from later films), at the cost of
    skipping the first few dev films, which have too little history.
    """
    by_date: dict[str, set[str]] = {}
    for pt in points:
        by_date.setdefault(dates[pt.event], set()).add(pt.event)
    folds = []
    for d in sorted(by_date):
        earlier = {e for dd, es in by_date.items() if dd < d for e in es}
        if len(earlier) < min_films:
            continue
        train = [i for i, pt in enumerate(points) if pt.event in earlier]
        test = [i for i, pt in enumerate(points) if pt.event in by_date[d]]
        folds.append((train, test))
    return folds


def _blend_fit_apply(p_tr, m_tr, y_tr, p_te, m_te) -> np.ndarray:
    """Reference only: logistic regression on [logit(ours), logit(market)]."""
    from sklearn.linear_model import LogisticRegression

    x_tr = np.column_stack([_logit(p_tr), _logit(m_tr)])
    x_te = np.column_stack([_logit(p_te), _logit(m_te)])
    lr = LogisticRegression(C=1e6).fit(x_tr, y_tr)
    return np.clip(lr.predict_proba(x_te)[:, 1], CLIP_LO, CLIP_HI)


def cross_validate(
    points: list[FitPoint], market: np.ndarray, folds: list[tuple[list[int], list[int]]]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Out-of-fold forecasts for each method. Returns (rows scored, {name: forecasts}).

    `market` holds the market's price at each point's as_of (NaN if none);
    rows without one are fit on but only scored where every method has a value.
    """
    p = np.array([pt.p for pt in points])
    y = np.array([pt.y for pt in points])
    out = {name: np.full(len(points), np.nan) for name in (*METHODS, "blend-market")}
    scored = np.zeros(len(points), bool)
    for train, test in folds:
        tr, te = np.array(train), np.array(test)
        for method in METHODS:
            params = FITTERS[method](p[tr], y[tr])
            out[method][te] = apply_params(method, params, p[te])
        has = ~np.isnan(market)
        tr_m, te_m = tr[has[tr]], te[has[te]]
        if len(te_m) and len(set(y[tr_m].tolist())) == 2:
            out["blend-market"][te_m] = _blend_fit_apply(
                p[tr_m], market[tr_m], y[tr_m], p[te_m], market[te_m]
            )
        scored[te] = True
    rows = np.flatnonzero(scored & ~np.isnan(market) & ~np.isnan(out["blend-market"]))
    return rows, out


@dataclass(frozen=True)
class Score:
    name: str
    n: int
    films: int
    brier: float
    logloss: float
    diff_vs_raw: float  # Brier minus raw's Brier on the same rows (negative = better)
    ci: tuple[float, float]  # 90% film-level paired bootstrap CI of that difference


def score_forecasts(
    points: list[FitPoint], rows: np.ndarray, forecasts: dict[str, np.ndarray]
) -> list[Score]:
    y = np.array([points[i].y for i in rows])
    films = [points[i].event for i in rows]
    raw = forecasts["raw"][rows]
    out = []
    for name, f in forecasts.items():
        f = f[rows]
        lo, hi = bootstrap_diff_ci(brier_score, f, raw, y, films)
        out.append(
            Score(
                name,
                len(rows),
                len(set(films)),
                brier_score(f, y),
                log_loss(f, y),
                brier_score(f, y) - brier_score(raw, y),
                (lo, hi),
            )
        )
    return out


# --- Report ---------------------------------------------------------------------------


def _score_lines(title: str, scores: list[Score]) -> list[str]:
    lines = [
        title,
        "  forecast        rows films  Brier  logloss  vs raw [90% CI]",
    ]
    for s in scores:
        lines.append(
            f"  {s.name:14s} {s.n:5d} {s.films:5d}  {s.brier:.3f}  {s.logloss:.3f}   "
            f"{s.diff_vs_raw:+.3f} [{s.ci[0]:+.3f}, {s.ci[1]:+.3f}]"
        )
    return lines


def reliability_lines(label: str, p, y, n_bins: int = 10) -> list[str]:
    lines = [f"  {label}", "    bin        n   forecast  came true"]
    for b in calibration_table(p, y, n_bins):
        lines.append(
            f"    {b.lo:.1f}-{b.hi:.1f} {b.n:5d}   {b.mean_forecast:.3f}     {b.frac_yes:.3f}"
        )
    return lines


def evaluate(
    conn: sqlite3.Connection, points: list[FitPoint]
) -> tuple[list[str], dict[str, tuple], dict]:
    """Cross-validated comparison. Returns report lines, plot series and a short summary."""
    prices = [price_at(conn, pt.ticker, pt.as_of) for pt in points]
    market = np.array([np.nan if pr is None else pr[0] for pr in prices])
    p = np.array([pt.p for pt in points])
    y = np.array([pt.y for pt in points])
    dates = film_dates(conn)
    lines: list[str] = []
    summary: dict = {}
    series: dict[str, tuple] = {}

    # In-sample: fit and score on the same rows. Shown only to show how much it flatters.
    insample = {"raw": p}
    for method in METHODS:
        insample[method] = apply_params(method, FITTERS[method](p, y), p)
    all_rows = np.flatnonzero(~np.isnan(market))
    in_scores = score_forecasts(points, all_rows, {**insample, "market": market})

    for scheme, folds in (
        ("leave-one-film-out", lofo_folds(points)),
        ("forward in time", forward_folds(points, dates)),
    ):
        rows, oof = cross_validate(points, market, folds)
        if not len(rows):
            lines += ["", f"{scheme}: not enough films"]
            continue
        forecasts = {"raw": p, **oof, "market": market}
        scores = score_forecasts(points, rows, forecasts)
        lines += [""] + _score_lines(f"Cross-validated, {scheme}:", scores)
        summary[scheme] = {s.name: round(s.brier, 4) for s in scores}
        if scheme == "leave-one-film-out":
            for name in ("raw", *METHODS, "market"):
                series[name if name != "raw" else "raw (uncalibrated)"] = (
                    forecasts[name][rows],
                    y[rows],
                )
            lines += ["", "Reliability (leave-one-film-out):"]
            for name in ("raw", *METHODS):
                lines += reliability_lines(name, forecasts[name][rows], y[rows])

    lines = (
        _score_lines("In-sample (fit and scored on the same rows: optimistic):", in_scores) + lines
    )
    return lines, series, summary


def find_raw_run(conn: sqlite3.Connection) -> str:
    runs = [
        r[0]
        for r in conn.execute(
            """
            SELECT run_id FROM predictions
            WHERE run_mode = 'backtest' AND run_id LIKE 'bt-dev-%'
            GROUP BY run_id HAVING COUNT(calibrator_version) = 0
            ORDER BY MAX(created_at) DESC
            """
        )
    ]
    if len(runs) != 1:
        raise SystemExit(f"found {len(runs)} uncalibrated dev backtest runs, pass --run-id: {runs}")
    return runs[0]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fit and freeze a calibrator on dev predictions.")
    parser.add_argument("--run-id", help="raw dev backtest run to fit on (default: the only one)")
    parser.add_argument("--method", choices=METHODS, default="isotonic")
    parser.add_argument("--model-dir", type=Path, default=default_calibrator_dir())
    parser.add_argument("--report-dir", type=Path, default=Path("data/reports"))
    args = parser.parse_args(argv)

    load_settings()
    with closing(get_connection(init_db())) as conn:
        run_id = args.run_id or find_raw_run(conn)
        model_version, points = load_fit_points(conn, run_id)
        lines, series, summary = evaluate(conn, points)

    cal = fit_calibrator(points, args.method, model_version, run_id)
    cal = Calibrator(**{**asdict(cal), "clip": cal.clip, "notes": {"cv_brier": summary}})
    path = save_calibrator(cal, args.model_dir)

    head = [
        f"Calibrator {cal.version} ({cal.method}), fit {cal.fit_at}",
        f"Fit on run {run_id} (model {model_version}): {cal.n_fit} predictions, "
        f"{len(cal.fit_films)} dev films",
        f"Clipped to [{CLIP_LO}, {CLIP_HI}]. Saved {path}",
        "",
    ]
    text = "\n".join(head + lines)
    print(text)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    txt = args.report_dir / f"calibration_{cal.version}.txt"
    txt.write_text(text + "\n", encoding="utf-8")
    png = plot_calibration(
        series,
        args.report_dir / f"calibration_{cal.version}.png",
        "Dev reliability, leave-one-film-out",
    )
    print(f"\nSaved {txt} and {png}")


if __name__ == "__main__":
    main()
