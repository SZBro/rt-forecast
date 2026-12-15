# rt-forecast

Predicting final Rotten Tomatoes Tomatometer scores and comparing them to Kalshi prediction-market prices.

> **Status:** finished for the class deadline (Dec 13, 2026). A 5-week "Moonshot" project (Nov 16 to Dec 13, 2026) by Skyler and Chris.

## The result, in short

- **We did not beat the market.** On 17 held-out test films, run once with a setup frozen beforehand, our forecast's Brier score was 0.264 against Kalshi's 0.028 (lower is better; the 90% interval of the gap is +0.19 to +0.28).
- **Trading on it anyway would have lost money.** Without the safety gate, the simulated trader would have made 703 trades and lost $523.75 (−33.4% of what it spent) on a $1,000 bankroll.
- **The safety gate caught it.** Our "no proven edge, no trade" gate, built from dev data only, blocked all 852 test decisions, so the frozen system lost nothing.
- **Honest evaluation was the hard part.** In-sample calibration looked like it cut dev losses by three quarters; done forward in time, as a real trader would have to, it cut them by only a quarter, mostly by making smaller bets. A bigger LightGBM model trained on older Kaggle data scored worse than the simple prior, so it wasn't adopted.

Full write-up with every table: [docs/results.md](docs/results.md). Change log: [LOG.md](LOG.md).

---

## What it does

Kalshi lists markets on a film's Rotten Tomatoes score, settled the Monday after wide release at 10:00 AM ET (for example, "Will *Film X* score above 60%?"). This project builds a pipeline that:

1. Predicts a film's score **before reviews exist**, from data about the film and the people who made it.
2. **Updates that prediction live** as critic reviews come in.
3. Labels new reviews Fresh or Rotten **before Rotten Tomatoes counts them**.
4. Compares the predicted odds to Kalshi's prices and **records simulated trades** when the gap is large enough. No real orders are ever placed.

The main goal is to show, with honest backtests, whether the model's probabilities beat the market's own odds.

## How it works

```
Data sources ──► Collectors + database ──► Models ──► Edge vs. Kalshi price ──► Simulated trader
(Kalshi, Wikidata,  (timestamped snapshots)  (prior,                              Backtest + dashboard
 reviews, RSS)                                classifier,
                                              live updater)
```

| Component | What it does |
|---|---|
| **Prior** | Built: a base rate from training films, run through the live updater with zero reviews (the "prior-only" forecast). Tried and not adopted: a LightGBM prior trained on Kaggle data (#36), which scored worse on dev. Point-in-time director, writer and genre track records exist as features. |
| **Review classifier** | Built: TF-IDF + logistic regression baseline (#38, PR #66). Not yet wired into the forecast. Planned: fine-tuned DistilBERT. |
| **Live updater** | Built: Beta-Binomial update of the prior with the reviews so far, plus Monte Carlo simulation of the remaining reviews, with Rotten Tomatoes' rounding. Outputs P(score above X) for each Kalshi threshold. |
| **Calibration** | Built: isotonic and Platt, fit on dev only and evaluated forward in time. Neither helped out of sample, so the final setup uses none. |
| **Safety gate** | Built: opens a horizon for trading only if the model beat the market there on dev, with a confidence interval below zero. Closed everywhere for our model. |
| **Edge + simulated trader** | Built: compares odds to the order book after Kalshi's fees, sizes with 1/4 Kelly inside hard caps, and logs simulated trades at real prices (buy at the ask, sell at the bid, never more than the order book showed). Nothing is sent to Kalshi. |
| **Dashboard** | Built: Streamlit app showing runs, per-film forecasts against prices, trades and calibration. |

## Design rules

- **No look-ahead:** every feature and model function takes an `as_of` time and only uses data from before it.
- **People track records:** director and writer features average one score per eligible prior film and report the film count. Settled Kalshi scores take precedence; for pre-2021 films without an available Kalshi score, the feature can use the Fresh fraction of Kaggle reviews published before `as_of`. The target and later releases are excluded; when either release date is missing, only a strictly earlier release year establishes order.
- **Same code for backtest and live:** the backtest replays history through the exact functions the live system runs.
- **Raw first:** every fetched response is saved before parsing, so data can be re-processed without fetching again.
- **Log everything:** every prediction is stored with its model version, time, probability and market price.
- **Frozen models live:** retraining happens offline; the live system loads a fixed model version.
- **Simulation only:** Kalshi is used as a read-only price source through its public market-data API. No account, no API keys, no real orders.

## Data sources

| Source | Used for |
|---|---|
| Kalshi API (public market data) | Markets, thresholds, settlement times, price history, order books |
| Wikidata (SPARQL, CC0) | Film metadata and links between people and films |
| Kaggle Rotten Tomatoes dataset | Historical critic reviews with labels (up to about 2020). Dataset: [`stefanoleone992/rotten-tomatoes-movies-and-critic-reviews-dataset`](https://www.kaggle.com/datasets/stefanoleone992/rotten-tomatoes-movies-and-critic-reviews-dataset). License shown by Kaggle: **CC0: Public Domain**. |
| Rotten Tomatoes pages | Recent reviews and live scores |
| Critic outlet RSS feeds | Full review text, often before Rotten Tomatoes adds it |

Kaggle's `production_company` field is not a distributor and is not used to populate `films.distributor`.
Kaggle's `original_release_date` fills `films.release_date` only when that field is empty; it does not change `films.wide_release_date`. Existing Wikidata release dates are preserved.

Data files are not committed to this repo. The collectors rebuild them.

## Tech stack

Python 3.11+ · SQLite · pandas · numpy/scipy · scikit-learn · LightGBM · SHAP · Hugging Face Transformers · httpx · feedparser · Streamlit · pytest · ruff

See the project's design doc for the full table of tools by task.

## Getting started

You need Git, Python 3.11+ and [uv](https://docs.astral.sh/uv/) (`pip install uv` works).

```bash
git clone https://github.com/SZBro/rt-forecast.git
cd rt-forecast
uv sync                 # creates .venv and installs the exact versions in uv.lock
cp .env.example .env    # then fill in your own values (never commit .env)
```

Check that everything works:

```bash
uv run pytest           # tests
uv run ruff check .     # lint
uv run ruff format .    # auto-format
```

Adding a package: `uv add <name>` (or `uv add --dev <name>` for dev tools), then commit both `pyproject.toml` and `uv.lock`. After pulling someone else's changes, run `uv sync` again.

Code lives in `src/rt_forecast/` (`collectors`, `db`, `features`, `models`); tests in `tests/`. Data is written to `data/` (not committed).

## Server

The collector, live predictions and nightly backup run on a small Linode server. How to set it up, update it, load the history and check it: [`docs/deploy.md`](docs/deploy.md).

## Kalshi Backfill

After `rt-backfill-kalshi`, run `uv run rt-kalshi-titles` to fetch event titles
and save the clean title with its event ticker in `kalshi_events`. A subtitle is
used only when it also appears in the event title; otherwise the collector
removes the Rotten Tomatoes score suffix from the event title. Repeated clean
titles are flagged as `duplicate_title` on every matching event, including
when only one event is selected for extraction.
Kalshi does not include release dates in event metadata, so `release_date` is
inferred as the Friday three days before the scheduled Monday settlement; the
method is recorded in the table, and unusual titles or settlement dates are
listed for review. Use `--event KXRT-RES` to process one event.

After importing film metadata, run `uv run rt-match-kalshi-films` to link each
KXRT event's markets to a `films` row. Matching normalizes punctuation,
diacritics, ampersands, parenthesized title years, and equivalent sequel
numbering, then requires an exact normalized title and a release year within
one year. A small normalized-title alias table handles known differences such
as `Star Wars: The Mandalorian and Grogu` versus Wikidata's
`The Mandalorian and Grogu`. It reports the matched count and lists unresolved
titles; ambiguous or differently numbered sequels are left unlinked for manual
review.

## Director, writer, and genre baselines

After matching KXRT films to Wikidata, run `uv run rt-director-genre-baseline`
to score director-, writer-, and genre-average priors on dev markets at 7 days,
3 days, and 24 hours before settlement. Each average uses only earlier films
whose Kalshi settlement was posted by that market's `as_of`. For pre-2021
films without a usable Kalshi score, the feature can use the Fresh fraction of
Kaggle reviews published before `as_of`. Kaggle scores are counted once per
film, only when its release year is before 2021; exact Kalshi scores take
precedence when both sources cover a film. Release dates are compared exactly
when both are available; if either is missing, a strictly earlier release year
is required and same-year order is left unknown. The average sets the prior's
Fresh probability; its strength and review-count assumptions match the
prior-only forecast from task #29. The report compares Brier score and log loss
with both Kalshi's price and that prior-only forecast on the same priced
markets, with paired film-level confidence intervals for Brier-score
differences. The report shows scoreable films against the full dev cohort.
Films without a linked record or eligible point-in-time history are reported
as skipped, not assigned a fallback average.

## LightGBM prior model

Run the chronological Kaggle evaluation after importing the dataset:

```bash
uv run rt-prior-model --folds 4 --min-train 1000
```

The model predicts the Fresh fraction `p` and review count `N` at settlement.
Targets use Kaggle reviews published before a settlement proxy derived from the
stored original release date; reviews published on the proxy settlement day are
excluded because Kaggle provides dates but not publication times. Kaggle does
not include wide-release dates, so this is a historical proxy rather than an
exact replay of Kalshi settlement timing.

The walk-forward folds are created in `splits.py` over Kaggle films, leaving the
KXRT test/live splits unchanged. Training features include release timing,
runtime, rating, distributor, genre indicators, and point-in-time prior-film
Fresh-rate/count histories by genre, director, and writer. The person histories
use linked `film_people` credits and therefore have limited coverage. The
global, genre, director, and writer historical priors are scored beside
LightGBM on the same eligible validation films. Since Kaggle films have no
Kalshi prices, these scores are not directly comparable to #35's market
Brier/log-loss results.

The report also compares metadata-only, metadata-plus-genre,
metadata-plus-people, and full-feature LightGBM variants on the same fold films
with identical weights and model settings. It prints per-fold errors and the
variants' mean error difference from the full model. This is a controlled
feature-family ablation, not hyperparameter tuning. The report also prints
weighted p errors, N errors, and fold-averaged full-model LightGBM gain
importance. Gain ranks features used by the fitted trees; it is not causal
evidence.

To check transfer to KXRT without using its held-out test split, run:

```bash
uv run rt-prior-model --transfer-dev
```

This fits the selected metadata-plus-genre Fresh-rate model on all usable
Kaggle examples and evaluates it only on priced KXRT dev markets. The predicted
Fresh rate uses the task #29 train-only Beta strength and review-count
assumptions, with zero observed reviews, so the comparison isolates `p`;
LightGBM's `N` prediction is not used. The report compares Brier score and log
loss with Kalshi and the task #29 prior on identical contracts and includes
film-level 90% confidence intervals. It does not evaluate or tune on the KXRT
test split.

## Review classifier baseline

Run `uv run rt-review-classifier` to train the Fresh/Rotten TF-IDF + logistic
regression baseline and evaluate its probability calibration on a historical
Kaggle holdout. Films released before 2016 train the model; films released in
2016 or later are dev. Training reviews must also be published before 2016, and
dev reviews on or after 2016; rows that cross the cutoff or lack a review date
are excluded. A film's reviews always stay together, and the saved artifact is
fitted only on the training films. The Kaggle historical dev cohort is separate
from the canonical 2026 Kalshi dev split, which has no labeled reviews in the
current dataset.

The report includes accuracy, Brier score, log loss, and a reliability table
for Fresh probabilities. The train-only model is saved to
`data/models/review_classifier.joblib`; `ReviewClassifier.load()` and
`predict_label()` provide the interface for labeling incoming RSS review text.
Use `--movies`, `--reviews`, `--dev-start`, and `--output` to override defaults.

## Replay real review timelines

Run `uv run rt-replay-real-reviews` to replay the dated Kaggle reviews through
the Beta-Binomial updater. It keeps only films where the deduplicated, dated
Fresh/Rotten reviews reproduce Kaggle's final review counts and score using
the verified nearest, half-up rounding rule (#33). The default chronological
split fits the prior and early-review drift correction on films released
before 2016, then reports drift and forecast errors on films released in 2016
or later. Rotten Tomatoes pages are never scraped.

The command writes `drift-metrics.csv` and a plot of raw and drift-corrected
`P(final score > 50/70/90)` for three holdout films to
`data/reports/real-reviews/`. Kaggle provides publication dates, not times, so
reviews on the same date enter the replay together at the end of that UTC day.
Use `--cutoff`, `--movies`, `--reviews`, `--output`, `--sims`, or `--films`
to change the split, inputs, output, simulation count, or plotted film slugs.

## Wikidata film metadata

Fetch one release year at a time (2015–2026) to keep SPARQL requests bounded:

```bash
uv run rt-backfill-wikidata --year 2015
uv run rt-backfill-wikidata --year 2015 --credits-only
```

Each run saves the raw SPARQL responses under `data/raw/wikidata/`, then loads
film metadata, genres, directors, and writers into SQLite. The command can be
rerun safely. Use `--credits-only` to retry credits for matching films already
in the database without repeating the film metadata query. Requests use the
current Wikidata Query Service endpoint and wait 30–60 seconds between retries
when rate-limited. The earliest release date anywhere in the world is selected
across all years before filtering for the requested year, with no country
preference. `release_year` is retained when Wikidata only gives year precision,
while `release_date` stays NULL unless the date is known to the day.
The film query includes items directly typed as film, animated film, anime
film, or animated feature film; it does not broaden to every film subclass.
If multiple Rotten Tomatoes IDs are linked to a film, the importer picks the
lexicographically smallest ID; identifier conflicts are logged and skipped
without blocking other films in the year.
`films.rt_slug` stores the complete Rotten Tomatoes route ID, including its
`m/` prefix (for example, `m/the_uncondemned`). Any Rotten Tomatoes scraper
should store and match this same format.
On re-import, existing non-null descriptive fields (title, MPAA rating, runtime,
and distributor) are preserved; Wikidata fills only missing values. The chosen
release year/date are refreshed on every import so precision corrections take
effect.

## No proven edge, no trade

The trader only trades in horizon buckets (7d / 3d / 24h before settlement)
where the model's out-of-sample dev Brier beat the market's on the same rows,
by at least 0.01 and with a 90% film-level CI below zero. The gate is built
from a dev backtest run and frozen as `data/models/gates/<version>.json`.

```bash
uv run rt-gate --run-id bt-dev-...                  # raw run, or an --calibrator-cv run
uv run rt-backtest --gate gate-v1-XXXX              # blocked decisions are logged as 'gated'
```

## Final test-set evaluation (run once)

The test films are scored once, with a setup frozen on dev. Both choices must be
stated, and the command is a dry run (checks only, no scoring) unless you add
`--final`. It refuses if any other run has already logged a prediction on a
test film, and writes a manifest (versions, git commit, time) before scoring.
With a gate, the same setup without the gate is replayed in the same run, for
comparison.

```bash
uv run rt-test-eval --no-calibrator --gate gate-v1-XXXX           # dry run
uv run rt-test-eval --no-calibrator --gate gate-v1-XXXX --final   # the one real run
```

## Live predictions

One pass decides every open film's markets at the backtest's own decision
points, through the same forecaster, calibrator, gate and simulated trader.
It writes `predictions`, simulated `trades` and one `live_passes` row. Reruns
never duplicate a trade. A gate is required unless you pass `--no-gate`.

```bash
uv run rt-predict-once --gate gate-v1-XXXX          # or set RT_LIVE_GATE in .env
uv run rt-predict-once --gate gate-v1-XXXX --loop   # a pass every 15 minutes
```

On the server, `deploy/systemd/rt-predict.{service,timer}` run it 5 minutes
after each collector pass.

## Dashboard

A Streamlit page with four views: an overview with the headline result, each
film's Kalshi price next to our forecast with simulated trades, a backtest run's
running P&L and Brier by horizon, and a reliability curve (raw vs calibrated).

```bash
uv run rt-dashboard                  # data/rt.db (or $RT_DB_PATH), opens at localhost:8501
uv run rt-dashboard --db other.db --port 8600
```

It opens the database read-only and shows times in Pacific. Test-split films
and runs stay hidden unless you pass `--show-test`, because the test set is
scored once, at the end.

## Demo video

[demo/rt-forecast-demo.mp4](demo/rt-forecast-demo.mp4) is a 93-second captioned tour, made entirely by
[demo/make_video.py](demo/make_video.py). It drives the real dashboard with Playwright, draws the other
scenes from [demo/cards.html](demo/cards.html), and reads every number from the database. ffmpeg burns in
the captions, and ffprobe checks that the length is between 60 and 120 seconds.

```bash
uv run --group demo python demo/make_video.py                  # needs Chrome, ffmpeg and the project database
uv run --group demo python demo/make_video.py --stills shots   # a few pictures per scene, to check changes
```

## Roadmap

Done by Dec 13: collectors, database, splits, live updater, simulated trader, backtest, calibration, safety gate, dashboard, live prediction job, deploy steps, and the one-time test-set evaluation. Rotten Tomatoes scraping was dropped on Dec 6 because its Terms of Use ban it; critic RSS feeds replaced it.

Next, if the project continues:

- Train a film-level prior on the Kalshi-era films themselves, since the Kaggle-trained one didn't transfer (#36).
- Feed RSS reviews through the classifier into the live updater (#39), and add DistilBERT (#43) and a Bluesky collector (#50).
- Run the live job on the server and see whether any edge survives real order-book depth.

## Team

| Name | Focus |
|---|---|
| Skyler | Infra, Kalshi data and the trading side: repo, database, Kalshi client and collector, server, splits, live updater, simulated trader, backtest, calibration, gate, dashboard, test evaluation |
| Chris | Film and review data and models: Kaggle import, Wikidata, title matching, settlement-score check, people and genre features, baselines, review classifier, LightGBM prior |

## Disclaimer

This is a student project for learning. It is not affiliated with or endorsed by Rotten Tomatoes or Kalshi, and nothing here is financial advice. All trading is simulated; the project never places orders or holds an account with Kalshi.
