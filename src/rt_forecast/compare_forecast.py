"""Our forecast vs Kalshi's price, on the same markets at the same moments.

    uv run rt-compare-forecast                  # dev films, default review count
    uv run rt-compare-forecast --plot           # also save a calibration plot
    uv run rt-compare-forecast --n-final 300    # a different review-count guess

Version 1 is the prior-only forecast: the base-rate prior (fit on train films'
final scores, models/base_rate_prior.py) fed through the updater with ZERO
reviews. It knows nothing about the film, so it should lose to the market;
this sets up the comparison that later models (with reviews) plug into.

How the comparison stays fair:
- Same markets, same moments. The market baseline decides which markets and
  which as_of (7 days, 3 days, 24 hours before scheduled settlement, never
  after trading closed). Our forecast is made at exactly that as_of, and a
  market the baseline skipped (no price yet) is skipped for us too.
- No look-ahead. The prior at as_of uses only train films whose results were
  posted by as_of. All train films settle before dev, so dev results are never
  used to forecast dev.
- With zero reviews, our forecast is the same at every horizon (only the set
  of train films could change, and after Aug 17 it doesn't). The market learns
  as reviews come in; we don't yet. That gap is what the review data will fill.
- Paired film-level bootstrap for "ours minus market": both forecasters are
  scored on the same resampled films, so the interval measures the difference
  itself, not two separate noisy scores.
- Dev only. Train would score the prior on the films it was fit on; test is
  scored once, at the very end; live has no results.
"""

from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
from dataclasses import dataclass

from rt_forecast.db.db import get_connection, load_settings
from rt_forecast.evaluation import (
    bootstrap_diff_ci,
    brier_score,
    calibration_table,
    log_loss,
    plot_calibration,
)
from rt_forecast.models.base_rate_prior import (
    DEFAULT_N_FINAL,
    DEFAULT_N_FINAL_SD,
    base_rate_prior,
)
from rt_forecast.models.market_baseline import CONTESTED, HORIZONS_HOURS, market_forecasts
from rt_forecast.models.updater import DEFAULT_SIMS, ReviewCounts, prob_above
from rt_forecast.splits import events_in

ALLOWED_SPLITS = ("dev",)
SENSITIVITY_N_FINAL = ((50, 25), (150, 75), (300, 150))  # (n_final, n_final_sd)


@dataclass(frozen=True)
class Row:
    event: str
    ticker: str
    threshold: float
    as_of: str
    market_p: float  # Kalshi's price at as_of (market_baseline)
    ours_p: float  # our P(final score > threshold) at as_of
    y: int  # 1 if the market settled YES
    n_train_films: int  # train films the prior was fit on at as_of


def compare_rows(
    conn: sqlite3.Connection,
    split: str,
    hours_before: int,
    *,
    n_final: float = DEFAULT_N_FINAL,
    n_final_sd: float = DEFAULT_N_FINAL_SD,
    n_sims: int = DEFAULT_SIMS,
    seed: int = 0,
) -> tuple[list[Row], int]:
    """Our forecast next to the market's for every priced market of the split's films.

    Returns the rows and how many markets had no market price (skipped for both).
    """
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"only {ALLOWED_SPLITS} can be compared here, not {split!r}")
    market, missing = market_forecasts(conn, events_in(conn, split), hours_before)

    rows = []
    cache: dict = {}  # same prior + same thresholds -> same simulations, so reuse them
    for f in market:
        prior, n_films = base_rate_prior(conn, f.as_of, n_final, n_final_sd)
        key = (prior.p, prior.strength, f.threshold)
        if key not in cache:
            no_reviews = ReviewCounts(fresh=0, rotten=0, as_of=f.as_of)
            cache[key] = prob_above(
                prior, no_reviews, [f.threshold], f.as_of, n_sims=n_sims, seed=seed
            )[float(f.threshold)]
        rows.append(Row(f.event, f.ticker, f.threshold, f.as_of, f.p, cache[key], f.y, n_films))
    return rows, missing


@dataclass(frozen=True)
class Scores:
    n_markets: int
    n_films: int
    brier_ours: float
    brier_market: float
    brier_diff_ci: tuple[float, float]  # ours minus market; below 0 = we're better
    log_loss_ours: float
    log_loss_market: float
    log_loss_diff_ci: tuple[float, float]


def score_rows(rows: list[Row]) -> Scores:
    """Both forecasters' scores on the same rows, with paired film-level bootstrap CIs."""
    ours = [r.ours_p for r in rows]
    mkt = [r.market_p for r in rows]
    y = [r.y for r in rows]
    films = [r.event for r in rows]
    return Scores(
        n_markets=len(rows),
        n_films=len(set(films)),
        brier_ours=brier_score(ours, y),
        brier_market=brier_score(mkt, y),
        brier_diff_ci=bootstrap_diff_ci(brier_score, ours, mkt, y, films),
        log_loss_ours=log_loss(ours, y),
        log_loss_market=log_loss(mkt, y),
        log_loss_diff_ci=bootstrap_diff_ci(log_loss, ours, mkt, y, films),
    )


def contested(rows: list[Row]) -> list[Row]:
    """Markets the market itself was unsure about (price strictly between 5% and 95%)."""
    lo, hi = CONTESTED
    return [r for r in rows if lo < r.market_p < hi]


def _fmt(s: Scores) -> str:
    diff = s.brier_ours - s.brier_market
    lo, hi = s.brier_diff_ci
    return (
        f"{s.n_markets:7d} {s.n_films:5d}  {s.brier_ours:.3f}  {s.brier_market:.3f}  "
        f"{diff:+.3f} [{lo:+.3f}, {hi:+.3f}]  {s.log_loss_ours:.3f}  {s.log_loss_market:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare our forecast with Kalshi's price.")
    parser.add_argument("--split", choices=ALLOWED_SPLITS, default="dev")
    parser.add_argument("--n-final", type=float, default=DEFAULT_N_FINAL)
    parser.add_argument("--n-final-sd", type=float, default=DEFAULT_N_FINAL_SD)
    parser.add_argument("--bins", type=int, default=10, help="calibration bins (default 10)")
    parser.add_argument(
        "--no-sensitivity", action="store_true", help="skip the review-count sensitivity check"
    )
    parser.add_argument(
        "--plot",
        nargs="?",
        const="",
        metavar="PATH",
        help="save a calibration plot (default: data/reports/forecast_vs_market_<split>.png)",
    )
    args = parser.parse_args()

    load_settings()
    with closing(get_connection()) as conn:
        n_events = len(events_in(conn, args.split))
        results = {
            h: compare_rows(conn, args.split, h, n_final=args.n_final, n_final_sd=args.n_final_sd)
            for h in HORIZONS_HOURS
        }
        sensitivity = []
        if not args.no_sensitivity:
            for n, sd in SENSITIVITY_N_FINAL:
                rows, _ = compare_rows(
                    conn, args.split, HORIZONS_HOURS[0], n_final=n, n_final_sd=sd
                )
                sensitivity.append((n, sd, rows))
        # The prior is refit at every as_of from the train films settled by then, so
        # it can differ between films and horizons. Show its range per horizon.
        prior_ranges = {}
        for h, (rows, _) in results.items():
            fits = (
                [
                    base_rate_prior(conn, as_of, args.n_final, args.n_final_sd)
                    for as_of in (min(r.as_of for r in rows), max(r.as_of for r in rows))
                ]
                if rows
                else []
            )
            prior_ranges[h] = fits

    print(f"Prior-only forecast vs Kalshi on {args.split}: {n_events} films")
    print(
        f"Prior refit at each as_of from train films settled by then; "
        f"review count {args.n_final:.0f} (sd {args.n_final_sd:.0f}); zero reviews used"
    )
    for h, fits in prior_ranges.items():
        if not fits:
            continue
        (first, n_first), (last, n_last) = fits
        print(
            f"  {h:4d}h: {n_first}-{n_last} train films, p = {first.p:.3f}-{last.p:.3f}, "
            f"strength = {first.strength:.2f}-{last.strength:.2f} pseudo-reviews"
        )
    print("Lower is better. diff = ours - market, with a 90% film-level bootstrap CI;")
    print("an interval entirely above 0 means the market is clearly better.\n")
    head = "before  markets films  Brier: ours  mkt   diff [90% CI]       log loss: ours  mkt"
    print(head)
    for h, (rows, _) in results.items():
        print(f"{h:4d}h  {_fmt(score_rows(rows))}")
    lo, hi = CONTESTED
    print(f"\nContested markets only (market price between {lo:.0%} and {hi:.0%}):")
    print(head)
    for h, (rows, _) in results.items():
        c = contested(rows)
        print(f"{h:4d}h  {_fmt(score_rows(c))}" if c else f"{h:4d}h  none")

    rows = results[HORIZONS_HOURS[0]][0]
    print(
        f"\nCalibration of our forecast at {HORIZONS_HOURS[0]}h "
        "(other horizons differ only through the refit prior above):"
    )
    print("forecast bin   markets  avg forecast  actually YES")
    for b in calibration_table([r.ours_p for r in rows], [r.y for r in rows], args.bins):
        print(f"{b.lo:.1f} - {b.hi:.1f}   {b.n:7d}  {b.mean_forecast:12.2f}  {b.frac_yes:12.2f}")

    if sensitivity:
        print(f"\nReview-count sensitivity (our Brier at {HORIZONS_HOURS[0]}h, all / contested):")
        for n, sd, srows in sensitivity:
            c = contested(srows)
            all_b = brier_score([r.ours_p for r in srows], [r.y for r in srows])
            c_b = brier_score([r.ours_p for r in c], [r.y for r in c]) if c else float("nan")
            print(f"  n_final {n:4d} (sd {sd:3d}):  {all_b:.4f} / {c_b:.4f}")

    if args.plot is not None:
        path = args.plot or f"data/reports/forecast_vs_market_{args.split}.png"
        series = {"ours (prior only)": ([r.ours_p for r in rows], [r.y for r in rows])}
        for h, (hrows, _) in results.items():
            series[f"market {h}h before"] = ([r.market_p for r in hrows], [r.y for r in hrows])
        title = f"Prior-only forecast vs Kalshi: {args.split} films ({n_events})"
        print(f"\nSaved calibration plot to {plot_calibration(series, path, title, args.bins)}")


if __name__ == "__main__":
    main()
