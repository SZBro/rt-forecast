"""Beta-Binomial live updater: prior + reviews so far -> P(final Tomatometer > X).

The Tomatometer is the share of counted reviews that are Fresh. We treat each
review as a coin flip with an unknown chance q of landing Fresh.

1. Prior as pseudo-reviews. The prior model says "q is about p, and I'm as sure
   of that as if I'd already read `strength` reviews". That is a Beta
   distribution: q ~ Beta(alpha, beta) with alpha = p * strength (pseudo-Fresh)
   and beta = (1 - p) * strength (pseudo-Rotten).

2. Posterior. After F Fresh and R Rotten real reviews, the Beta is still a Beta
   (it is "conjugate" to coin flips): q ~ Beta(alpha + F, beta + R). Real
   reviews simply add to the pseudo-reviews; once F + R is much bigger than
   `strength`, the real reviews dominate.

3. Predictive. The final score depends on the M = N - (F + R) reviews still to
   come, where N is the review count at settlement. Given q, the Fresh count
   among them is Binomial(M, q); averaged over the Beta for q it is
   Beta-Binomial(M, alpha + F, beta + R). That spread is wider than a plain
   Binomial because we're also unsure of q itself.

4. Monte Carlo. Each simulation draws N, then q, then the remaining Fresh
   count K, and computes the rounded score from (F + K) / N. P(score > X) is
   the share of simulations above X. The same simulations are used for every
   threshold, so the probabilities can never cross (P(> 70) <= P(> 60) always).
   With fixed N an exact answer exists (exact_prob_above); Monte Carlo is the
   main path because uncertain N and drift correction break the neat formula.

Settlement outcome check (2026-12-08 database): all 1,566 settled contracts
with numeric settlement values agree with YES iff score > threshold; all 50
contracts where score equalled threshold settled NO. Scream 7's 15 contracts
are consistent with a score of 33–35: SCR-32 settled YES and SCR-35 settled NO.
Its exact score remains unknown (`settlement_value` stays NULL), so exclude it
from analyses requiring exact scores.

Kaggle rounding check: nearest, half up, matches all 17,389 films whose
nonzero Fresh/Rotten counts sum to tomatometer_count. The score is rounded
before comparing it strictly to a Kalshi threshold.

No look-ahead: every function takes as_of, and refuses a prior or counts that
were made after it. Deterministic: same inputs and seed, same answer.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

_UTC_ISO = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")

ROUNDING_RULES = ("floor", "nearest")

# Enough for a Monte Carlo standard error below 0.0036 on any probability.
DEFAULT_SIMS = 20_000

_STD_NORMAL = NormalDist()  # Normal(0, 1), for inverse-CDF sampling


@dataclass(frozen=True)
class Prior:
    """What we believe about a film before (or apart from) its reviews."""

    p: float  # chance a review is Fresh
    strength: float  # confidence, as a number of pseudo-reviews
    n_final: float  # expected review count at settlement
    n_final_sd: float  # uncertainty in that count; 0 = treat it as known
    as_of: str  # when the prior was made (UTC ISO)

    def __post_init__(self):
        if not 0 < self.p < 1:
            raise ValueError(f"p must be strictly between 0 and 1, got {self.p}")
        if self.strength <= 0:
            raise ValueError(f"strength must be positive, got {self.strength}")
        if self.n_final < 1 or self.n_final_sd < 0:
            raise ValueError("n_final must be >= 1 and n_final_sd >= 0")
        _check_ts(self.as_of)

    @property
    def alpha(self) -> float:
        return self.p * self.strength

    @property
    def beta(self) -> float:
        return (1 - self.p) * self.strength


@dataclass(frozen=True)
class ReviewCounts:
    """Fresh and Rotten reviews counted on Rotten Tomatoes up to as_of."""

    fresh: int
    rotten: int
    as_of: str  # the latest moment these counts include (UTC ISO)

    def __post_init__(self):
        if self.fresh < 0 or self.rotten < 0:
            raise ValueError("review counts can't be negative")
        _check_ts(self.as_of)

    @property
    def total(self) -> int:
        return self.fresh + self.rotten


# ---------------------------------------------------------------------------
# Drift correction hook (TODO: fit once real review data exists)
# ---------------------------------------------------------------------------
# Early reviews tend to be kinder than late ones, so a film's score usually
# drifts down after the embargo lifts. A drift correction takes the posterior
# Beta and returns the Beta to use for the reviews still to come, e.g. by
# shifting its mean down depending on how many reviews are in so far.
# Signature: (alpha_post, beta_post, n_so_far, as_of) -> (alpha, beta).
DriftCorrection = Callable[[float, float, int, str], tuple[float, float]]


def no_drift(alpha_post: float, beta_post: float, n_so_far: int, as_of: str) -> tuple[float, float]:
    """Default: assume the remaining reviews look like the ones so far."""
    return alpha_post, beta_post


# ---------------------------------------------------------------------------
# Rounding
# ---------------------------------------------------------------------------


def tomatometer(fresh, total, rule: str = "nearest") -> np.ndarray:
    """The whole-number score Rotten Tomatoes shows for fresh / total.

    Integer arithmetic only, so 29 of 100 can't become 28.999... and round down.

    floor    100 * fresh // total. Never shows 100 unless every review is Fresh
             (Paddington 2 went from 100% to 99% at 245 of 246 Fresh, which
             plain rounding would show as 100).
    nearest  round half up, but 100 / 0 only for unanimous films, which fits
             the same example.

    The default is nearest, half up, based on the Kaggle Fresh/Rotten counts
    and published Tomatometer scores.
    """
    fresh = np.asarray(fresh, dtype=np.int64)
    total = np.asarray(total, dtype=np.int64)
    if np.any(total < 1) or np.any(fresh < 0) or np.any(fresh > total):
        raise ValueError("need 0 <= fresh <= total and total >= 1")
    if rule == "floor":
        return (100 * fresh) // total
    if rule == "nearest":
        score = (200 * fresh + total) // (2 * total)
        score = np.where(fresh < total, np.minimum(score, 99), score)
        return np.where(fresh > 0, np.maximum(score, 1), score)
    raise ValueError(f"rounding rule must be one of {ROUNDING_RULES}, got {rule!r}")


# ---------------------------------------------------------------------------
# The updater
# ---------------------------------------------------------------------------


def posterior(prior: Prior, counts: ReviewCounts, as_of: str) -> tuple[float, float]:
    """Beta(alpha + F, beta + R): pseudo-reviews plus real reviews."""
    _check_no_lookahead(prior, counts, as_of)
    return prior.alpha + counts.fresh, prior.beta + counts.rotten


def simulate_scores(
    prior: Prior,
    counts: ReviewCounts,
    as_of: str,
    *,
    n_sims: int = DEFAULT_SIMS,
    seed: int = 0,
    rounding: str = "nearest",
    drift: DriftCorrection = no_drift,
) -> np.ndarray:
    """n_sims draws of the final (rounded) Tomatometer at settlement."""
    # 0 simulations would make every probability 0/0 = NaN downstream, and a
    # float like 2e4 hides a typo; better to fail loudly here.
    if isinstance(n_sims, bool) or not isinstance(n_sims, int | np.integer) or n_sims < 1:
        raise ValueError(f"n_sims must be a positive integer, got {n_sims!r}")
    a, b = posterior(prior, counts, as_of)
    a, b = drift(a, b, counts.total, as_of)
    rng = np.random.default_rng(seed)

    n_final = _draw_n_final(prior, counts.total, n_sims, rng)
    remaining = n_final - counts.total
    q = rng.beta(a, b, size=n_sims)  # this simulation's Fresh rate
    fresh_later = rng.binomial(remaining, q)  # Fresh among the remaining reviews
    return tomatometer(counts.fresh + fresh_later, n_final, rounding)


def prob_above(
    prior: Prior,
    counts: ReviewCounts,
    thresholds: Iterable[float],
    as_of: str,
    *,
    n_sims: int = DEFAULT_SIMS,
    seed: int = 0,
    rounding: str = "nearest",
    drift: DriftCorrection = no_drift,
) -> dict[float, float]:
    """P(final score > X) for each Kalshi threshold X (YES iff strictly above)."""
    scores = simulate_scores(
        prior, counts, as_of, n_sims=n_sims, seed=seed, rounding=rounding, drift=drift
    )
    return {float(x): float(np.mean(scores > x)) for x in thresholds}


def exact_prob_above(
    prior: Prior,
    counts: ReviewCounts,
    thresholds: Iterable[float],
    as_of: str,
    *,
    rounding: str = "nearest",
    drift: DriftCorrection = no_drift,
) -> dict[float, float]:
    """The same answer without simulation, when N is known (n_final_sd == 0).

    Sums the Beta-Binomial probability of every possible remaining Fresh count.
    Used to check the Monte Carlo, and handy for reasoning about simple cases.
    """
    if prior.n_final_sd != 0:
        raise ValueError("exact_prob_above needs a known review count (n_final_sd == 0)")
    a, b = posterior(prior, counts, as_of)
    a, b = drift(a, b, counts.total, as_of)
    n_final = max(round(prior.n_final), counts.total)
    m = n_final - counts.total
    k = np.arange(m + 1)
    pmf = np.array([_beta_binomial_pmf(int(i), m, a, b) for i in k])
    scores = tomatometer(counts.fresh + k, n_final, rounding)
    return {float(x): float(pmf[scores > x].sum()) for x in thresholds}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _draw_n_final(prior: Prior, n_so_far: int, n_sims: int, rng) -> np.ndarray:
    """Review count at settlement, one per simulation.

    Uncertain N: lognormal with the prior's mean and sd (counts are positive and
    right-skewed: a few big films get far more reviews), *conditioned on* N
    being more than the reviews already counted. Before settlement reviews keep
    arriving, so "N > n_so_far" is what we know; just raising low draws up to
    n_so_far (the old approach) piled most simulations onto "no more reviews"
    once the count passed the prior's mean, and made the forecast overconfident.
    Conditioning asks the right question instead: given 140 reviews are already
    in, how many will there be in total? Sampling: the continuous count X is
    drawn above n_so_far + 0.5 and rounded, so N >= n_so_far + 1 (and >= 1).

    Known N (n_final_sd == 0) means the caller asserts the final count, so it is
    used as given; if more reviews than that are already in, the count so far is
    taken as final. Live forecasts should use an uncertain N.
    """
    if prior.n_final_sd == 0:
        return np.full(n_sims, max(round(prior.n_final), n_so_far, 1), dtype=np.int64)
    sigma = math.sqrt(math.log(1 + (prior.n_final_sd / prior.n_final) ** 2))
    mu = math.log(prior.n_final) - sigma**2 / 2
    x = _lognormal_above(mu, sigma, n_so_far + 0.5, n_sims, rng)
    return np.maximum(np.rint(x).astype(np.int64), n_so_far + 1)


def _lognormal_above(mu: float, sigma: float, lower: float, size: int, rng) -> np.ndarray:
    """Lognormal(mu, sigma) draws conditioned on X > lower (inverse-CDF sampling).

    ln X is Normal(mu, sigma), so X > lower means Z = (ln X - mu) / sigma > z0.
    The chance of that is tail = P(Z > z0). Draw u uniformly in (0, tail] and
    take the Z whose upper-tail probability is u: Z = -Phi^-1(u). erfc keeps
    `tail` accurate even far out where 1 - Phi(z0) would round to 0. stdlib
    statistics.NormalDist supplies Phi^-1, so no scipy is needed.
    """
    z0 = (math.log(lower) - mu) / sigma
    tail = 0.5 * math.erfc(z0 / math.sqrt(2))
    if tail < 1e-300:  # lower is absurdly far out: every draw sits just above it
        return np.full(size, lower)
    u = tail * (1 - rng.random(size))  # in (0, tail]
    u = np.minimum(u, np.nextafter(1.0, 0.0))  # inv_cdf needs u < 1
    z = -np.array([_STD_NORMAL.inv_cdf(v) for v in u])
    return np.maximum(np.exp(mu + sigma * z), lower)


def _beta_binomial_pmf(k: int, m: int, a: float, b: float) -> float:
    """P(K = k) for K ~ Beta-Binomial(m, a, b) = C(m, k) B(k + a, m - k + b) / B(a, b)."""
    log_choose = math.lgamma(m + 1) - math.lgamma(k + 1) - math.lgamma(m - k + 1)
    return math.exp(log_choose + _log_beta(k + a, m - k + b) - _log_beta(a, b))


def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _check_ts(ts: str) -> None:
    if not isinstance(ts, str) or not _UTC_ISO.fullmatch(ts):
        raise ValueError(f"expected a UTC time like '2026-11-24T15:00:00Z', got {ts!r}")


def _check_no_lookahead(prior: Prior, counts: ReviewCounts, as_of: str) -> None:
    _check_ts(as_of)
    if prior.as_of > as_of:
        raise ValueError(f"look-ahead: prior made at {prior.as_of}, after as_of {as_of}")
    if counts.as_of > as_of:
        raise ValueError(f"look-ahead: review counts from {counts.as_of}, after as_of {as_of}")
