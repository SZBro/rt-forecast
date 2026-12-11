"""Tests for the Beta-Binomial updater, on made-up review counts with known answers."""

import numpy as np
import pytest

from rt_forecast.models.updater import (
    Prior,
    ReviewCounts,
    _draw_n_final,
    exact_prob_above,
    posterior,
    prob_above,
    simulate_scores,
    tomatometer,
)

T0 = "2026-11-20T00:00:00Z"  # prior made
T1 = "2026-11-24T15:00:00Z"  # counts / as_of
THRESHOLDS = list(range(0, 100, 5))


def prior(p=0.8, strength=20, n_final=150, n_final_sd=0, as_of=T0):
    return Prior(p, strength, n_final, n_final_sd, as_of)


def counts(fresh, rotten, as_of=T1):
    return ReviewCounts(fresh, rotten, as_of)


# --- rounding -----------------------------------------------------------------


@pytest.mark.parametrize(
    "fresh, total, floor, nearest",
    [
        (29, 100, 29, 29),  # 0.29 * 100 is 28.999... in floats
        (159, 200, 79, 80),  # 79.5: the rules differ
        (157, 200, 78, 79),  # 78.5
        (199, 200, 99, 99),  # 99.5: only unanimous films show 100
        (245, 246, 99, 99),  # Paddington 2
        (200, 200, 100, 100),
        (1, 300, 0, 1),  # 0.33: nearest shows 1 for any Fresh review
        (0, 50, 0, 0),
    ],
)
def test_tomatometer_rounding(fresh, total, floor, nearest):
    assert tomatometer(fresh, total, "floor") == floor
    assert tomatometer(fresh, total, "nearest") == nearest


def test_tomatometer_defaults_to_nearest():
    assert tomatometer(159, 200) == 80


def test_tomatometer_rejects_bad_input():
    with pytest.raises(ValueError):
        tomatometer(5, 0)
    with pytest.raises(ValueError):
        tomatometer(6, 5)
    with pytest.raises(ValueError):
        tomatometer(1, 2, "ceiling")


# --- prior and posterior --------------------------------------------------------


def test_prior_as_pseudo_reviews():
    pr = prior(p=0.8, strength=20)
    assert pr.alpha == pytest.approx(16)
    assert pr.beta == pytest.approx(4)
    assert posterior(pr, counts(40, 10), T1) == pytest.approx((56, 14))


@pytest.mark.parametrize("kwargs", [{"p": 0}, {"p": 1}, {"strength": 0}, {"n_final": 0}])
def test_prior_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        prior(**kwargs)


def test_rejects_look_ahead():
    with pytest.raises(ValueError, match="look-ahead"):
        prob_above(prior(as_of=T1), counts(5, 5, as_of=T0), [50], as_of=T0)
    with pytest.raises(ValueError, match="look-ahead"):
        prob_above(prior(), counts(5, 5, as_of=T1), [50], as_of=T0)
    with pytest.raises(ValueError):
        prob_above(prior(), counts(5, 5), [50], as_of="2026-11-24 15:00")


# --- known answers --------------------------------------------------------------


def test_n_reached_gives_certain_answer():
    # 150 Fresh of 200 and N = 200: the score is exactly 75, nothing left to come.
    pr = prior(n_final=200)
    probs = prob_above(pr, counts(150, 50), [74, 75, 76], T1)
    assert probs == {74.0: 1.0, 75.0: 0.0, 76.0: 0.0}
    assert exact_prob_above(pr, counts(150, 50), [74, 75], T1) == pytest.approx(
        {74.0: 1.0, 75.0: 0.0}
    )


def test_probability_helpers_default_to_nearest():
    pr = prior(n_final=200)
    observed = counts(159, 41)
    thresholds = [79, 79.5]
    expected = {79.0: 1.0, 79.5: 1.0}

    assert prob_above(pr, observed, thresholds, T1) == expected
    assert exact_prob_above(pr, observed, thresholds, T1) == pytest.approx(expected)


def test_more_reviews_than_expected_counts_as_final():
    # N can't be below the reviews already in: 90 Fresh of 120 is 75.
    probs = prob_above(prior(n_final=100), counts(90, 30), [74, 75], T1)
    assert probs == {74.0: 1.0, 75.0: 0.0}


def test_huge_prior_pins_the_score():
    # q is all but known to be 0.9; with 10,000 reviews the score is 89 or 90.
    pr = prior(p=0.9, strength=1e9, n_final=10_000)
    probs = prob_above(pr, counts(0, 0), [85, 88, 91, 95], T1)
    assert probs[85] == pytest.approx(1, abs=1e-3)
    assert probs[88] == pytest.approx(1, abs=1e-3)
    assert probs[91] == pytest.approx(0, abs=1e-3)
    assert probs[95] == pytest.approx(0, abs=1e-3)


def test_symmetric_case_is_a_coin_flip():
    # p = 0.5, 50 Fresh / 50 Rotten, N odd: "score > 49" means more than half
    # Fresh, which is exactly as likely as fewer than half.
    pr = prior(p=0.5, strength=10, n_final=301)
    c = counts(50, 50)
    assert exact_prob_above(pr, c, [49], T1, rounding="floor")[49] == pytest.approx(
        0.5, abs=1e-9
    )
    assert prob_above(pr, c, [49], T1, rounding="floor")[49] == pytest.approx(
        0.5, abs=0.015
    )


@pytest.mark.parametrize(
    "pr, c",
    [
        (prior(), counts(40, 10)),
        (prior(p=0.6, strength=5, n_final=80), counts(3, 2)),
        (prior(p=0.3, strength=50, n_final=250), counts(0, 0)),
    ],
)
def test_monte_carlo_matches_exact(pr, c):
    mc = prob_above(pr, c, THRESHOLDS, T1, n_sims=50_000, seed=1)
    exact = exact_prob_above(pr, c, THRESHOLDS, T1)
    for x in THRESHOLDS:
        assert mc[x] == pytest.approx(exact[x], abs=0.01)


# --- shape of the answer --------------------------------------------------------


def test_thresholds_are_monotonic():
    pr = prior(n_final_sd=40)
    probs = prob_above(pr, counts(30, 12), range(100), T1)
    values = list(probs.values())
    assert all(a >= b for a, b in zip(values, values[1:], strict=False))


@pytest.mark.parametrize("swap", [True, False])
def test_more_fresh_never_lowers_p(swap):
    # swap: a Rotten review becomes Fresh. Otherwise: one more Fresh review.
    pr = prior(n_final=120)
    previous = None
    for fresh in range(0, 41):
        c = counts(fresh, 40 - fresh) if swap else counts(fresh, 10)
        p = exact_prob_above(pr, c, THRESHOLDS, T1)
        if previous is not None:
            assert all(p[x] >= previous[x] - 1e-12 for x in THRESHOLDS)
        previous = p


def test_same_seed_same_answer():
    pr = prior(n_final_sd=30)
    a = prob_above(pr, counts(20, 5), THRESHOLDS, T1, seed=7)
    b = prob_above(pr, counts(20, 5), THRESHOLDS, T1, seed=7)
    c = prob_above(pr, counts(20, 5), THRESHOLDS, T1, seed=8)
    assert a == b
    assert a != c


# --- uncertain review count -----------------------------------------------------


def test_uncertain_n_has_the_right_mean_and_floor():
    rng = np.random.default_rng(0)
    n = _draw_n_final(prior(n_final=150, n_final_sd=50), 0, 100_000, rng)
    assert n.mean() == pytest.approx(150, rel=0.02)
    assert n.std() == pytest.approx(50, rel=0.05)
    n = _draw_n_final(prior(n_final=150, n_final_sd=50), 140, 100_000, rng)
    assert n.min() == 141  # at least one more review is always to come


def test_n_is_conditioned_not_clipped():
    # Truncated lognormal = plain lognormal draws with the ones <= 120 thrown
    # away (rejection sampling, slow but obviously right). Means should agree.
    pr = prior(n_final=100, n_final_sd=30)
    rng = np.random.default_rng(1)
    n = _draw_n_final(pr, 120, 100_000, rng)
    sigma = np.sqrt(np.log(1 + 0.3**2))
    plain = np.rint(rng.lognormal(np.log(100) - sigma**2 / 2, sigma, 2_000_000))
    kept = plain[plain > 120]
    assert n.mean() == pytest.approx(kept.mean(), rel=0.01)


def test_count_past_expected_n_still_leaves_reviews_to_come():
    # Review found in PR #28: once reviews passed n_final, clipping put most
    # simulations on "no more reviews", so P(> 73) went to 0.98 at 140 reviews.
    pr = prior(p=0.7, strength=20, n_final=100, n_final_sd=30)
    rng = np.random.default_rng(0)
    remaining = _draw_n_final(pr, 140, 20_000, rng) - 140
    assert remaining.min() >= 1
    assert remaining.mean() > 10
    p = prob_above(pr, counts(105, 35), [73], T1)[73]  # 75% Fresh, score 75 now
    assert 0.6 < p < 0.9


def test_far_tail_count_does_not_crash():
    n = _draw_n_final(prior(n_final=100, n_final_sd=10), 5_000, 1_000, np.random.default_rng(0))
    assert n.min() >= 5_001


def test_exact_needs_known_n():
    with pytest.raises(ValueError):
        exact_prob_above(prior(n_final_sd=10), counts(5, 5), [50], T1)


# --- drift hook -----------------------------------------------------------------


def test_drift_hook_is_used():
    seen = []

    def harsh_later_reviews(a, b, n_so_far, as_of):
        seen.append((a, b, n_so_far, as_of))
        return a, b * 10  # remaining reviews much more Rotten than early ones

    pr, c = prior(), counts(40, 10)
    plain = prob_above(pr, c, [70], T1)[70]
    drifted = prob_above(pr, c, [70], T1, drift=harsh_later_reviews)[70]
    assert seen == [(pytest.approx(56), pytest.approx(14), 50, T1)]
    assert drifted < plain


@pytest.mark.parametrize("n_sims", [0, -5, 2.5, 20_000.0, True, None])
def test_rejects_bad_n_sims(n_sims):
    # Chris's review on PR #28: n_sims=0 used to return NaN instead of raising.
    with pytest.raises(ValueError, match="n_sims"):
        prob_above(prior(), counts(5, 5), [50], T1, n_sims=n_sims)


def test_scores_stay_in_range():
    scores = simulate_scores(prior(n_final_sd=60), counts(3, 1), T1, n_sims=5_000)
    assert scores.min() >= 0 and scores.max() <= 100
