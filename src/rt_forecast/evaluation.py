"""Scores for probability forecasts. Every model and baseline is scored here.

Each forecast is a probability p that a market settles YES, and its outcome y
(1 = YES, 0 = NO). Lower is better for both scores:

    Brier score  mean((p - y)^2)            0 = perfect, 0.25 = always saying 50%
    Log loss     mean(-log(p) if y else -log(1 - p))
                 punishes confident mistakes much harder: p = 0.99 on a NO costs 4.6

Both are "proper" scoring rules: you get the best expected score by reporting
what you really believe, so they can't be gamed by shading probabilities.

Calibration asks a different question: when the forecast says 70%, does YES
happen about 70% of the time? calibration_table() groups forecasts into bins
and compares the average forecast with how often YES happened.

Forecasts on one film's thresholds are strongly linked (if the film scores 57,
every "above X" market resolves together), so 300 markets are not 300
independent tests. bootstrap_ci() therefore resamples whole films.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Keeps log loss finite if a forecast is exactly 0 or 1.
_EPS = 1e-6


def _as_arrays(p, y) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    if p.shape != y.shape or p.ndim != 1 or len(p) == 0:
        raise ValueError("p and y must be non-empty 1-D sequences of the same length")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("probabilities must be between 0 and 1")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("outcomes must be 0 or 1")
    return p, y


def brier_score(p, y) -> float:
    """Mean squared error between forecast and outcome."""
    p, y = _as_arrays(p, y)
    return float(np.mean((p - y) ** 2))


def log_loss(p, y) -> float:
    """Mean negative log-likelihood of the outcomes (natural log)."""
    p, y = _as_arrays(p, y)
    p = np.clip(p, _EPS, 1 - _EPS)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


@dataclass(frozen=True)
class CalibrationBin:
    lo: float  # bin covers lo <= p < hi (the last bin includes 1.0)
    hi: float
    n: int
    mean_forecast: float  # average p in the bin
    frac_yes: float  # how often YES actually happened


def calibration_table(p, y, n_bins: int = 10) -> list[CalibrationBin]:
    """Forecasts grouped into equal-width bins; empty bins are left out.

    A well-calibrated forecaster has mean_forecast close to frac_yes in every
    bin. With small samples, a few films can swing a bin, so read n too.
    """
    p, y = _as_arrays(p, y)
    # Bin b covers [b/n, (b+1)/n); p == 1.0 would be bin n, so clip it into the last bin.
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    bins = []
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            bins.append(
                CalibrationBin(
                    lo=b / n_bins,
                    hi=(b + 1) / n_bins,
                    n=int(mask.sum()),
                    mean_forecast=float(p[mask].mean()),
                    frac_yes=float(y[mask].mean()),
                )
            )
    return bins


def plot_calibration(series: dict[str, tuple], path, title: str, n_bins: int = 10) -> Path:
    """Save a reliability diagram: one line per forecaster, plus the perfect diagonal.

    `series` maps a label (e.g. "24h before") to (p, y). Each point is one bin of
    calibration_table(); its size shows how many forecasts are in the bin, since
    a bin with 2 forecasts can sit far from the diagonal by luck alone.
    Points above the diagonal: YES happened more often than forecast
    (underconfident); below: less often (overconfident).
    """
    # Figure, not pyplot: never opens a window, so it works on a server too.
    from matplotlib.figure import Figure

    fig = Figure(figsize=(6, 6), layout="constrained")
    ax = fig.add_subplot()
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="perfectly calibrated")
    for label, (p, y) in series.items():
        bins = calibration_table(p, y, n_bins)
        xs = [b.mean_forecast for b in bins]
        ys = [b.frac_yes for b in bins]
        line = ax.plot(xs, ys, marker="", linewidth=1.5, label=f"{label} (n={len(p)})")[0]
        sizes = [20 + 180 * b.n / max(b.n for b in bins) for b in bins]
        ax.scatter(xs, ys, s=sizes, color=line.get_color(), alpha=0.8, zorder=3)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", title=title)
    ax.set_xlabel("forecast probability (bin average)")
    ax.set_ylabel("fraction that settled YES")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize="small")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


def bootstrap_ci(
    metric, p, y, groups, n_resamples: int = 2000, level: float = 0.90, seed: int = 0
) -> tuple[float, float]:
    """Confidence interval for metric(p, y), resampling whole groups (films).

    Each resample draws films with replacement and keeps all of a drawn film's
    forecasts together, because forecasts within a film are not independent.
    A fixed seed makes the interval the same on every run.
    """
    p, y = _as_arrays(p, y)
    scores = [
        metric(p[rows], y[rows]) for rows in _film_resamples(groups, len(p), n_resamples, seed)
    ]
    return _interval(scores, level)


def bootstrap_diff_ci(
    metric, p_a, p_b, y, groups, n_resamples: int = 2000, level: float = 0.90, seed: int = 0
) -> tuple[float, float]:
    """Confidence interval for metric(p_a, y) - metric(p_b, y), resampling whole films.

    Paired: each resample scores both forecasters on the SAME drawn films. Hard
    films are hard for everyone, so pairing cancels that shared luck, and the
    interval for the difference is much narrower than two separate intervals
    would suggest. If the interval is entirely below 0, forecaster A is better.
    """
    p_a, y = _as_arrays(p_a, y)
    p_b, _ = _as_arrays(p_b, y)
    scores = [
        metric(p_a[rows], y[rows]) - metric(p_b[rows], y[rows])
        for rows in _film_resamples(groups, len(y), n_resamples, seed)
    ]
    return _interval(scores, level)


def _film_resamples(groups, n_forecasts: int, n_resamples: int, seed: int):
    """Yield n_resamples arrays of row indices, each built from films drawn with replacement."""
    groups = np.asarray(groups)
    if groups.shape != (n_forecasts,):
        raise ValueError("groups must have one entry per forecast")
    films = np.unique(groups)
    members = [np.flatnonzero(groups == f) for f in films]
    rng = np.random.default_rng(seed)
    for _ in range(n_resamples):
        drawn = rng.integers(0, len(films), size=len(films))
        yield np.concatenate([members[d] for d in drawn])


def _interval(scores, level: float) -> tuple[float, float]:
    tail = (1 - level) / 2
    lo, hi = np.quantile(np.asarray(scores), [tail, 1 - tail])
    return float(lo), float(hi)


def bootstrap_diff_ci(
    metric, p_a, p_b, y, groups, n_resamples: int = 2000, level: float = 0.90, seed: int = 0
) -> tuple[float, float]:
    """Film-level paired confidence interval for metric(p_a, y) - metric(p_b, y)."""
    p_a, y = _as_arrays(p_a, y)
    p_b, _ = _as_arrays(p_b, y)
    groups = np.asarray(groups)
    if groups.shape != p_a.shape:
        raise ValueError("groups must have one entry per forecast")
    films = np.unique(groups)
    members = [np.flatnonzero(groups == film) for film in films]
    rng = np.random.default_rng(seed)
    scores = np.empty(n_resamples)
    for i in range(n_resamples):
        drawn = rng.integers(0, len(films), size=len(films))
        rows = np.concatenate([members[d] for d in drawn])
        scores[i] = metric(p_a[rows], y[rows]) - metric(p_b[rows], y[rows])
    tail = (1 - level) / 2
    lo, hi = np.quantile(scores, [tail, 1 - tail])
    return float(lo), float(hi)
