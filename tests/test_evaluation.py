"""Tests for the scoring functions, with answers small enough to check by hand."""

import math

import pytest

from rt_forecast.evaluation import (
    bootstrap_ci,
    bootstrap_diff_ci,
    brier_score,
    calibration_table,
    log_loss,
    plot_calibration,
)


def test_brier_by_hand():
    # (0.9 - 1)^2 = 0.01, (0.2 - 0)^2 = 0.04, (0.5 - 1)^2 = 0.25 -> mean 0.10
    assert brier_score([0.9, 0.2, 0.5], [1, 0, 1]) == pytest.approx(0.10)


def test_perfect_and_coin_flip_scores():
    assert brier_score([1.0, 0.0], [1, 0]) == 0
    assert brier_score([0.5, 0.5], [1, 0]) == pytest.approx(0.25)
    assert log_loss([0.5, 0.5], [1, 0]) == pytest.approx(math.log(2))


def test_log_loss_by_hand():
    expected = -(math.log(0.9) + math.log(0.8)) / 2
    assert log_loss([0.9, 0.2], [1, 0]) == pytest.approx(expected)


def test_log_loss_punishes_confident_mistakes_more_than_brier():
    # Same mistake (99% on a NO). Brier caps at 1; log loss keeps growing.
    assert brier_score([0.99], [0]) == pytest.approx(0.9801)
    assert log_loss([0.99], [0]) == pytest.approx(-math.log(0.01))


def test_log_loss_stays_finite_at_zero_and_one():
    assert math.isfinite(log_loss([1.0, 0.0], [0, 1]))


@pytest.mark.parametrize(
    ("p", "y"),
    [([], []), ([0.5], [1, 0]), ([1.2], [1]), ([-0.1], [0]), ([0.5], [2])],
)
def test_bad_inputs_are_rejected(p, y):
    with pytest.raises(ValueError):
        brier_score(p, y)


def test_calibration_table_groups_and_skips_empty_bins():
    p = [0.05, 0.08, 0.72, 0.78, 1.0]
    y = [0, 1, 1, 1, 1]
    bins = calibration_table(p, y, n_bins=10)
    assert [(b.lo, b.n) for b in bins] == [(0.0, 2), (0.7, 2), (0.9, 1)]  # 1.0 is in the last bin
    first = bins[0]
    assert first.mean_forecast == pytest.approx(0.065)
    assert first.frac_yes == pytest.approx(0.5)


def test_bootstrap_resamples_whole_films():
    # Film A's forecasts are all perfect, film B's all wrong. Drawing whole films,
    # every resample's Brier is 0, 0.5 or 1 (AA, AB or BB), never anything between.
    p = [1.0, 1.0, 1.0, 1.0]
    y = [1, 1, 0, 0]
    films = ["A", "A", "B", "B"]
    lo, hi = bootstrap_ci(brier_score, p, y, films, n_resamples=500)
    assert lo in (0.0, 0.5, 1.0) and hi in (0.0, 0.5, 1.0)
    assert lo < hi


def test_plot_calibration_writes_a_png(tmp_path):
    series = {"24h before": ([0.05, 0.08, 0.72, 0.78, 1.0], [0, 1, 1, 1, 1]), "7d": ([0.5], [1])}
    path = plot_calibration(series, tmp_path / "reports" / "cal.png", "test plot")
    assert path.exists()
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"  # the PNG file signature


def test_bootstrap_is_repeatable():
    p, y, films = [0.9, 0.2, 0.6, 0.4], [1, 0, 0, 1], ["A", "A", "B", "C"]
    assert bootstrap_ci(brier_score, p, y, films) == bootstrap_ci(brier_score, p, y, films)


def test_paired_bootstrap_difference_is_zero_for_identical_forecasts():
    p, y, films = [0.9, 0.2, 0.6, 0.4], [1, 0, 0, 1], ["A", "A", "B", "C"]
    assert bootstrap_diff_ci(brier_score, p, p, y, films) == (0.0, 0.0)
