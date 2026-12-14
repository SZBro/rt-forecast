# Results (final report, #45)

*Draft of December 9, 2026; backtest numbers updated Dec 11; test-set results
added Dec 13. Sections 4 to 6 are from the 20 **dev** films. Section 7 is the
one-time run on the 17 **test** films, made once with a setup frozen before
any test result was seen. Every number is from an actual run on our local
database. Times in tables are hours before Kalshi's scheduled settlement.*

**In one paragraph.** Our prior-only forecast lost clearly to the Kalshi price
on both dev and test (test Brier 0.264 vs the market's 0.028). A trader that
acts on it anyway loses about a third of what it spends: −$523.75 on test.
Our "no proven edge, no trade" gate, built on dev before the test run, blocked
every one of the 852 test decisions, so the frozen system lost nothing. A
LightGBM prior trained on Kaggle data (#36) scored worse than the simple prior
on dev, so it was not adopted.

## 1. The question

Kalshi runs prediction markets on a film's final Rotten Tomatoes Tomatometer
score (series `KXRT`): "Will *Film X* score above 80?" Each market pays $1 if
the score the Monday after wide release (10:00 AM ET) is strictly above the
threshold. A market's price works like the crowd's probability.

**Can our own model give better probabilities than the market's price, and
would a careful trader have made money from the difference?** We answer with
honest backtests first, then a simulated trader on live prices. It is all
simulated: Kalshi is not available in our state, so we only read public market
data and never open an account or place an order.

## 2. Data, and its limits

| Source | What we use it for | Limits |
|---|---|---|
| Kalshi public market data (read-only) | Every KXRT market, hourly price candles, live order books every 15 minutes, and each market's result and final score (`settlement_value`) | 95 films settled between Jan 26 and Nov 23, 2026. Candles have no order-book sizes, so backtests have to assume a depth (25 contracts). |
| Wikidata (CC0) | Film metadata: release dates, people, genres | Coverage varies by film. |
| Kaggle Rotten Tomatoes dataset | Historical reviews, for training and replaying review timelines | Ends about 2020, so it doesn't cover any Kalshi film. |
| Critic RSS feeds | Live reviews, to be labeled by our own classifier (#38, #46) | Only two feeds (/Film and NPR) have terms that allow automated use. Most outlets ban bots or machine-learning use. NPR content may be classified but never used for training. |

What we chose **not** to use: we don't scrape Rotten Tomatoes. Its robots.txt
allows it, but its Terms of Use ban robots, scrapers and data mining, and the
terms win. So we never see the live Tomatometer. Final scores come from
Kalshi's own settlement, and live review counts will come from RSS plus our
classifier.

**Splits (by film and by time, never random).** Train is films settling
before Aug 18 (58 films), dev is Aug 18 to Oct 12 (20 films), and test is Oct 13
to Nov 23 (17 films). Anything later is "live". One module (`splits.py`) decides
this for every script.

## 3. Method

**No look-ahead.** Every forecast takes an `as_of` time and may only read data
from before it: the market's terms, prices at or before `as_of`, and training
films whose results had been *posted* by then. Tests check this by adding
wild prices after every decision point, and by flipping every dev result,
and confirming that no decision changes.

**One code path.** The backtest replays history through the same function the
live job calls (`forecast_and_trade`). It decides each market at 7 days,
3 days and 24 hours before scheduled settlement. The live job (#41) uses the
same decision points.

**The forecast in the backtest and live job.** The model currently used is a
*prior-only* forecast: a base rate learned from train films (average score
about 68%) put through our Beta-Binomial updater with zero reviews, with the
Tomatometer rounded to the nearest whole percent as Rotten Tomatoes does
(#33). Its logged version, `prior-only-v2-n150-sd75-nearest-sims20000-seed0`,
names every setting that changes the number. **It gives every film the same
forecast**: it knows the threshold but nothing about the film.

We also trained and evaluated a LightGBM prior on historical Kaggle films.
Because Kaggle ends around 2020 and has no Kalshi films in common, its
walk-forward scores are only a proxy. The KXRT dev transfer check below did
not beat either the market or the prior-only forecast. We decided not to
integrate this candidate into the live or backtest forecasting path. The
review classifier (#38) remains separate work.

**Calibration.** Isotonic and Platt calibrators fit on dev predictions only,
frozen as versioned files. Scored three ways: in-sample (fit and scored on the
same rows), leave-one-film-out, and forward in time. Leave-one-film-out is
only a diagnostic: to score an August film it trains on films that settled in
October, which a real trader couldn't know. The backtest therefore calibrates
**forward in time**: at each decision, the calibrator is refit on only the
films whose results were already in (real settlement time), and until 5 films
have settled the trader uses the raw probability.

**The simulated trader.** Buys YES at the ask or NO at 1 − bid, pays Kalshi's
taker fee (0.07 × C × P × (1 − P), rounded up to the cent), and trades only if
the edge after fees is at least 3 cents. Size is 1/4 Kelly, capped at $50 per
trade, $100 per market and $500 open in total, on a $1,000 simulated bankroll.
It never fills more than the book showed, skips stale prices, and can't
record a trade twice after a restart.

**The "no proven edge, no trade" gate (new).** Before trading, the trader
checks whether the model has *earned* the right to trade at this horizon. A
horizon bucket opens only if, on dev, the model's out-of-sample Brier beat
the market's on the same rows by at least 0.01, and the 90% film-level
confidence interval of the difference is entirely below zero, with at least
10 films. The gate is frozen as a versioned file. Blocked decisions are still
logged, with the reason.

**Scoring.** Brier score: mean squared error of the probability against what
happened (0 is perfect, 0.25 is always saying 50%). Every "ours vs market" is
on the same markets at the same moment. Confidence intervals come from a
paired bootstrap that resamples whole films, because one film's thresholds
are nearly the same bet.

## 4. Results (dev, 20 films)

### 4a. Prior-only forecast vs the market

| Before settlement | Markets | Our Brier | Market Brier | Ours − market [90% CI] |
|---|---|---|---|---|
| 7 days | 229 | 0.236 | 0.131 | +0.105 [+0.059, +0.149] |
| 3 days | 290 | 0.256 | 0.028 | +0.228 [+0.195, +0.261] |
| 24 hours | 303 | 0.268 | 0.013 | +0.254 [+0.224, +0.286] |
| All | 822 | 0.255 | 0.051 | +0.204 [+0.171, +0.236] |

The market wins at every horizon, and every interval is far from zero. The
gap grows toward settlement because the market sees reviews come in and we
don't. On "contested" markets (price between 5% and 95%) at 7 days, ours is
0.297 against the market's 0.204.

### 4b. Calibration: in-sample vs cross-validated

| Calibrator | In-sample Brier (gain vs raw) | Leave-one-film-out Brier (gain vs raw [90% CI]) | Forward in time, 14 films |
|---|---|---|---|
| Raw (none) | 0.255 | 0.255 | 0.253 |
| Isotonic | 0.222 (−0.033) | 0.250 (−0.005 [−0.019, +0.010]) | 0.261 (worse) |
| Platt | 0.236 (−0.019) | 0.252 (−0.003 [−0.018, +0.013]) | 0.265 (worse) |
| Market | 0.051 | 0.051 | 0.049 |

In-sample, isotonic looks like a solid gain. Scored on films it never saw, the
gain is about one-sixth as big and the interval includes zero. Forward in
time, the only scheme a trader could actually have used, it's slightly worse
than no calibration. A blend of our forecast with
the market price scores the same as the market alone (0.051), so our forecast
adds nothing to the price.

### 4c. Backtest P&L ($1,000 simulated bankroll, 909 decisions)

| Run | Trades | Money spent (incl. fees) | P&L | Return on money spent |
|---|---|---|---|---|
| Raw prior-only | 648 | $1,896.37 | −$672.37 | −35.5% |
| Isotonic, in-sample (flattering) | 634 | $1,580.10 | −$159.10 | −10.1% |
| Isotonic, forward in time (honest) | 620 | $1,721.57 | −$503.57 | −29.3% |
| Platt, in-sample (flattering) | 653 | $1,407.74 | −$312.74 | −22.2% |
| Platt, forward in time (honest) | 651 | $1,588.79 | −$546.79 | −34.4% |
| Raw + gate `gate-v1-31307a3a` | **0** | $0 | **$0** | n/a |
| Isotonic forward in time + gate `gate-v1-6c9f1918` | **0** | $0 | **$0** | n/a |

An earlier draft used leave-one-film-out folds here and showed −$278.54
(isotonic) and −$440.10 (Platt). Chris caught in review that those folds
learned from films settling later; the honest forward-in-time numbers are
about $225 and $105 worse. (Brier: isotonic 0.263, Platt 0.264, vs raw 0.255.)

Every ungated version loses money. Calibration loses less mainly because it
pulls forecasts toward the middle, so bets get smaller, not better. With the
gate, the trader sits out completely: none of the three horizon buckets comes
close to the rule (the model is worse than the market by 0.105 to 0.254 Brier,
not better by 0.01). The Platt forward-in-time gate (`gate-v1-8e041420`) is
closed everywhere too. All 909 forecasts are still logged, marked "gated".

### 4d. Live job

The live job (`rt-predict-once`, built to run every 15 minutes on the server,
not yet deployed) uses the same
forecast, calibrator, gate and trader. With the current gate it logs forecasts
and makes no trades. Run on Dec 9 against our local copy, it found 79 open
markets on 7 live films. No decision point was due yet, and 10 were marked
"missed" (one film's 7-day point had passed while the job wasn't running).

## 5. Lessons

1. **In-sample evaluation inflates gains.** Isotonic calibration's Brier gain
   was 0.032 in-sample and 0.005 leave-one-film-out. Its P&L was −$159
   in-sample, −$279 leave-one-film-out and −$504 forward in time. Look-ahead
   can hide in the validation scheme itself: leave-one-film-out never sees
   the film being scored, but it does see later films. Every backtest number
   we report is forward in time, and the others are shown only to make this
   point.
2. **A trader should abstain without a proven edge.** The trading rule
   assumes our probability is at least as good as the price. Without checking
   that, a confident but uninformed model makes hundreds of trades and loses
   about a third of what it spends. The gate turns "we have no edge" into
   "we don't trade". That's the honest result for this model, and it costs
   nothing.
3. **The market is strong close to settlement.** At 24 hours its Brier is
   0.013: by then reviews are out and the score is mostly known. Any edge is
   most likely early (7 days out), before or as the first reviews land.
4. **Calibration can't add knowledge.** A forecast that is the same for every
   film can be rescaled but can't tell films apart.
5. **A bigger model isn't automatically a better one (#36).** Chris trained a
   LightGBM prior on Kaggle Rotten Tomatoes data and compared controlled
   feature-family ablations on the walk-forward folds. Genre features improved
   the Kaggle proxy, while director/writer history contributed little because
   it covered only 6/10,951 and 16/10,951 films, respectively. On KXRT dev,
   the metadata-plus-genre candidate covered 19 of 20 films at each horizon
   and scored worse than the simple prior at every horizon, with the paired
   90% intervals entirely above zero. It was therefore not adopted and never
   touched the test set. Additionally, this model contained an unresolved
   genre mismatch, which slipped through testing until after we decided not
   to proceed with the model.
6. **The dev result held on test.** Everything above was decided on dev. The
   one test run (section 7) came out the same way: the market far ahead, the
   ungated trader losing about a third of its spend, the gate making no
   trades.

## 6. What it would take to beat the market

- **Film-level signal before reviews:** The Kaggle-trained LightGBM candidate
  did not transfer to KXRT dev, so we are not adopting it. The comparison below
  uses the same priced and linked contracts for all three forecasts, with
  LightGBM's Fresh-rate prediction and the prior-only model's train-only
  strength and review-count assumptions. No KXRT test outcomes enter model
  training, this comparison, or the decision not to adopt the candidate.

  | Hours before settlement | Markets (films) | LightGBM Brier | Market Brier | #29 prior Brier | LightGBM − market Brier (90% CI) | LightGBM − #29 Brier (90% CI) |
  |---:|---:|---:|---:|---:|---:|---:|
  | 168 | 213 (19/20) | 0.278 | 0.136 | 0.235 | +0.142 [+0.076, +0.203] | +0.042 [+0.007, +0.078] |
  | 72 | 274 (19/20) | 0.295 | 0.028 | 0.257 | +0.266 [+0.216, +0.316] | +0.038 [+0.003, +0.073] |
  | 24 | 287 (19/20) | 0.305 | 0.014 | 0.269 | +0.291 [+0.245, +0.337] | +0.036 [+0.002, +0.071] |

  Lower Brier is better; positive differences mean LightGBM is worse. Its
  log loss was 0.780 / 0.841 / 0.864 at 168 / 72 / 24 hours, versus 0.407 /
  0.096 / 0.051 for the market and 0.665 / 0.726 / 0.756 for the #29 prior.
  At each horizon 74 / 13 / 0 markets had no price and 16 markets had no
  linked film, respectively. Only 19 of 20 dev films were represented. These
  are small-sample dev results, not a held-out test result; the positive
  film-level intervals indicate worse Brier scores than both comparators on
  this cohort.
- **Reviews as they arrive** (#38, #46): classify RSS reviews and update the
  Beta-Binomial as they come in. With only two usable feeds, this sees a
  small sample of what Rotten Tomatoes counts, so the drift correction matters.
- **More films.** Twenty dev films give wide intervals. A real edge of about
  0.01 Brier would be hard to prove with this few. The gate's rule is
  deliberately strict for that reason.
- **Real order-book depth.** Backtests assume 25 contracts at the best price.
  The live collector records real sizes, which will show whether any edge
  survives the actual liquidity.

## 7. Test set (17 films, run once on Dec 13)

**Frozen setup (decided Dec 11, before any test result was seen).**

| Part | Frozen choice |
|---|---|
| Model | `prior-only-v2-n150-sd75-nearest-sims20000-seed0` |
| Calibrator | none |
| Gate | `gate-v1-31307a3a` (built on the raw dev run; closed in all three buckets; file SHA-256 `42181fd9af8b4f0c97bdf0622164a954289647fa30a0ce7c572843ddae8455a5`) |
| Trader | rt-backtest defaults: $1,000 bankroll, 3% margin, 1/4 Kelly, $50 / $100 / $500 caps, 6-hour stale limit, 25 contracts assumed depth |
| Declared comparison | the same setup without the gate, in the same run |

Why this setup: on dev, calibration made forward-in-time results worse
(Brier 0.263 isotonic and 0.264 Platt vs 0.255 raw), so the raw forecast is
the honest choice. The gate is the trading rule we would actually use. With
every bucket closed, we expected zero trades on test; the ungated comparison
shows what trading would have done instead. The LightGBM prior (#36) was not
ready in time to be frozen, and was later not adopted.

**The run.** `uv run rt-test-eval --no-calibrator --gate gate-v1-31307a3a
--final`, run once on Dec 13 at 20:23 UTC, on `main` at commit `6c330e8`
with a clean working tree. Before the run the dry run showed the test films
untouched and the gate file's hash matched the one above. The manifest
written before scoring records 17 films, 284 markets and 852 decision points
per run, with test-set fingerprint `c6cf342d…`.

**Forecast vs market (test).**

| Before settlement | Markets | Our Brier | Market Brier | Ours − market [90% CI] |
|---|---|---|---|---|
| 7 days | 221 | 0.263 | 0.066 | +0.196 [+0.145, +0.246] |
| 3 days | 280 | 0.264 | 0.018 | +0.247 [+0.199, +0.294] |
| 24 hours | 284 | 0.265 | 0.009 | +0.256 [+0.209, +0.302] |
| All | 785 | 0.264 | 0.028 | +0.236 [+0.188, +0.281] |

Same picture as dev (section 4a): the market wins at every horizon by a wide
margin, and the gap grows toward settlement. The market was even sharper on
test than on dev (0.028 vs 0.051 overall). Our forecasts were also badly
calibrated on test: markets we gave under 10% came true 56% of the time.
The test films scored a little higher on average than the train films our
base rate came from (final score 69.8 vs 67.6), but mostly a forecast that is
the same for every film can't pick out the films that score high.

**Trading (test, $1,000 simulated bankroll).**

| Run | Trades | Money spent (incl. fees) | P&L | Return on money spent |
|---|---|---|---|---|
| **Frozen setup: raw + gate `gate-v1-31307a3a`** | **0** (852 gated) | **$0** | **$0** | n/a |
| Declared comparison: same, no gate | 703 | $1,568.75 (fees $61.98) | −$523.75 | −33.4% |

Without the gate, the trader would have lost money on 14 of 17 films and
ended with $476.25 of its $1,000, close to dev's −35.5%. With the gate, which
was built only from dev evidence, it sat out every decision. **On films it
had never seen, the gate saved the simulated bankroll $523.75.** That is the
project's main result: we did not find an edge over the market, and the
system correctly refused to act as if it had one.

Report files (not in git): `data/reports/backtest_final-test-…49cdd58a.txt`
(gated), `…-3b152ad1.txt` (ungated), each with a per-film CSV, and the
manifest `test_final-test-…49cdd58a_manifest.json`.

## 8. Historical real-review replay

`uv run rt-replay-real-reviews` replays the dated Kaggle reviews through the
same Beta-Binomial updater, using nearest, half-up Tomatometer rounding from
#33. It does not scrape Rotten Tomatoes. The 2016-01-01 chronological split
fits the prior and drift offsets on 13,140 complete earlier-film timelines,
then evaluates on 2,473 later films. A timeline is included only when its
deduplicated, dated Fresh/Rotten rows reproduce Kaggle's final Fresh and Rotten
counts and score. Reviews published on the same calendar day are included
together because Kaggle provides no review times.

On the holdout, the first available publication-date snapshot is 3.05 points
above the final score on average (23.48-point MAE, 2,321 films); after 20
reviews the bias is 0.67 points (5.48-point MAE, 1,564 films). At 80 reviews,
the bias is effectively zero and MAE is 2.60 points (750 films). These
snapshots are date-grouped: the first snapshot can contain multiple reviews.
The measured early-to-final offset is smaller than a row-by-row replay would
suggest.

The correction is fitted on the earlier films and shifts the posterior Fresh
rate toward the average rate of later reviews. It did **not** improve on the
later holdout: at the first snapshot, future-review-rate MAE was 17.95 points
raw vs 18.01 corrected; expected-final-score MAE was 16.45 vs 16.50. The
correction remains an explicit updater hook for replay and plots, but is not
enabled in live forecasting until more representative data supports it.
Detailed results are in `data/reports/real-reviews/drift-metrics.csv`; the
three-film probability plot is
`data/reports/real-reviews/probabilities-over-time.png` (generated, not
committed).

## Suggested dashboard screenshots

1. **Overview tab, runs table**: raw, calibrated (in-sample and
   cross-validated) and gated runs side by side. One slide shows both lessons:
   in-sample looks better than cross-validated, and the gated run makes no
   trades.
2. **Film tab on one dev film** (e.g. KXRT-OTH, the biggest single-film loss in the raw run at −$148.13):
   the market price moving toward the result while our forecast stays flat,
   with the simulated trades marked. Shows why a forecast that is the same for
   every film loses.
3. **Calibration tab**: the reliability curve for raw, isotonic and market on
   the same rows. The market sits on the diagonal and ours doesn't.
