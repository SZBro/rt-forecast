"""Fit the zero-review prior used by the prior-only forecast from task #29."""

from __future__ import annotations

import math
import sqlite3
from statistics import NormalDist

import numpy as np

from rt_forecast.models.updater import Prior
from rt_forecast.splits import events_in

DEFAULT_N_FINAL = 150.0
DEFAULT_N_FINAL_SD = 75.0
MIN_FILMS = 5


def train_final_scores(conn: sqlite3.Connection, as_of: str) -> list[tuple[str, float]]:
    """Train-film settlement scores posted by ``as_of``, one row per film."""
    train = events_in(conn, "train")
    if not train:
        return []
    marks = ",".join("?" * len(train))
    rows = conn.execute(
        f"""
        SELECT event_ticker, MAX(settlement_value)
        FROM markets
        WHERE event_ticker IN ({marks})
          AND settlement_value IS NOT NULL AND settled_at IS NOT NULL
        GROUP BY event_ticker
        HAVING MAX(settled_at) <= ?
        ORDER BY event_ticker
        """,
        [*train, as_of],
    ).fetchall()
    return [(event, float(score)) for event, score in rows]


def fit_base_rate_prior(
    scores: list[float],
    as_of: str,
    n_final: float = DEFAULT_N_FINAL,
    n_final_sd: float = DEFAULT_N_FINAL_SD,
) -> Prior:
    """Method-of-moments prior from past films' final scores (0 to 100)."""
    if len(scores) < MIN_FILMS:
        raise ValueError(f"need at least {MIN_FILMS} past films to fit a prior, got {len(scores)}")
    normalized = np.asarray(scores, dtype=float) / 100
    mean = float(normalized.mean())
    variance = float(normalized.var(ddof=1))
    if not 0 < mean < 1 or variance <= 0:
        raise ValueError(
            f"can't fit a prior to scores with mean {mean:.3f} and variance {variance:.4f}"
        )
    c = mean * (1 - mean) / variance
    if c <= 1:
        raise ValueError(f"scores are too spread out for a Beta prior (c = {c:.2f})")
    inverse_n = mean_inverse_n(n_final, n_final_sd)
    if c * inverse_n >= 1:
        raise ValueError(f"scores are too tightly bunched for n_final = {n_final} (c = {c:.1f})")
    strength = (c - 1) / (1 - c * inverse_n)
    return Prior(
        p=mean,
        strength=strength,
        n_final=n_final,
        n_final_sd=n_final_sd,
        as_of=as_of,
    )


def mean_inverse_n(n_final: float, n_final_sd: float, grid: int = 20_000) -> float:
    """E[1/N] for the updater's zero-review final-count distribution."""
    if n_final_sd == 0:
        return 1 / max(round(n_final), 1)
    sigma = math.sqrt(math.log(1 + (n_final_sd / n_final) ** 2))
    mu = math.log(n_final) - sigma**2 / 2
    normal = NormalDist()
    tail_start = normal.cdf((math.log(0.5) - mu) / sigma)
    total = 0.0
    for i in range(grid):
        u = tail_start + (1 - tail_start) * (i + 0.5) / grid
        n = max(round(math.exp(mu + sigma * normal.inv_cdf(u))), 1)
        total += 1 / n
    return total / grid


def base_rate_prior(
    conn: sqlite3.Connection,
    as_of: str,
    n_final: float = DEFAULT_N_FINAL,
    n_final_sd: float = DEFAULT_N_FINAL_SD,
) -> tuple[Prior, int]:
    """Return the #29 prior available at ``as_of`` and its training-film count."""
    scores = [score for _, score in train_final_scores(conn, as_of)]
    return fit_base_rate_prior(scores, as_of, n_final, n_final_sd), len(scores)
