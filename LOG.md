# Change log

Every change to the repo gets an entry here, newest first, in the same commit as the change.
Claude adds an entry for every change it makes; teammates add one for theirs.

Entry format:

```
## YYYY-MM-DD: Short title
- **What:** what changed, in a sentence or two.
- **Why:** the reason or decision behind it.
- **Files:** main files touched.
- **Where:** branch (task #N), commit if known. By: who (Claude = made with Claude Code).
```

---

## 2026-12-11: Train Kaggle LightGBM prior models
- **What:** Added `rt-prior-model`, which fits LightGBM models for Fresh rate (`p`) and review count (`N`) and evaluates them on four walk-forward Kaggle folds. The report compares global, genre, and director historical priors and ranks features by fold-averaged normalized gain. Kaggle chronology and Monday settlement proxies are defined in `splits.py`; the existing KXRT train/dev/test/live cutoffs are unchanged.
- **Why:** The available Kaggle reviews provide supervised `p`/`N` labels, while the current KXRT films have no linked review records. Kaggle has no wide-release date, so evaluation uses original release date as a documented settlement proxy and excludes settlement-day reviews whose publish time is unknown. The results are not directly comparable to #35's Kalshi-market scores.
- **Results:** 10,951 usable of 17,718 Kaggle films (16,562 have release dates). Mean fold p-weighted MSE was 0.0603 for LightGBM, 0.0672 for the genre prior, and 0.0720 for the global prior; N-MAE was 35.1, 38.3, and 41.4 reviews respectively. Top p-model gains were prior genre p (21.01%) and runtime (19.24%); top N-model gains were prior genre N (39.76%) and release year (31.24%). Linked director/writer history covered only 6/10,951 and 16/10,951 films, so the director comparison (six validation films in one fold) is descriptive only.
- **Files:** `src/rt_forecast/models/prior_model.py`, `src/rt_forecast/splits.py`, `tests/test_prior_model.py`, `pyproject.toml`, `uv.lock`, `README.md`, `LOG.md`; local ignored `data/rt.db` refreshed from the existing Kaggle CSVs (15,217 previously absent reviews inserted and missing release dates filled).
- **Where:** `model/v1` (#34/#35 feature and baseline follow-up). By: Claude, requested by Chris.

## 2026-12-10: Score director and genre priors on dev
- **What:** Added point-in-time `genre_average()` and `rt-director-genre-baseline`, which turns director/genre averages into zero-review updater priors and scores them against Kalshi and the task #29 prior on the same dev markets. Reports Brier/log loss and paired film-level Brier-difference intervals at 7d/3d/24h. Preserves `release_date` and legacy `original_release_date` when both exist, so the existing DB can initialize without losing conflicting values. Backfilled 2026 Wikidata metadata (541 films, 937 genres, 730 people, 964 credits) and matched 98/111 Kalshi films (19/20 dev).
- **Why:** Establish honest, no-look-ahead baselines for LightGBM. The requested strict KXRT-only outcome source leaves no eligible director-history forecast for the dev set; the genre prior scores on 16 films. Genre Brier (feature / market / #29) was 0.239 / 0.135 / 0.234 at 7d (180 markets), 0.252 / 0.028 / 0.260 at 3d (238 markets), and 0.256 / 0.014 / 0.270 at 24h (247 markets). The market beat the genre prior at each horizon; the genre prior was not significantly different from #29. Four dev films had no eligible genre average, and `It Ends` remains unmatched.
- **Files:** `src/rt_forecast/features/genres.py`, `src/rt_forecast/models/base_rate_prior.py`, `src/rt_forecast/models/director_genre_baseline.py`, `src/rt_forecast/evaluation.py`, `src/rt_forecast/db/db.py`, `tests/test_features.py`, `tests/test_director_genre_baseline.py`, `tests/test_evaluation.py`, `tests/test_db.py`, `pyproject.toml`, `README.md`, `LOG.md`; local ignored `data/rt.db` and `data/raw/wikidata/`.
- **Where:** `baselines/v1`. By: Claude, requested by Chris.

## 2026-12-09: Add director and writer track records
- **What:** Added director and writer track records with average settled score and eligible prior-film count. The shared query excludes the target and later releases and uses only scores settled by `as_of`; `director_average()` remains available for compatibility. Tests verify later releases do not leak into either role's earlier prediction.
- **Why:** Prior-model people features need point-in-time averages and sample counts without look-ahead.
- **Files:** `src/rt_forecast/features/people.py`, `tests/test_features.py`, `README.md`.
- **Where:** `people-stats/v1`. By: Claude, requested by Chris.

## 2026-12-09: Test director feature edge cases
- **What:** Added coverage that `director_average()` includes co-directors' history, ignores writer-role credits on either side of the match, and rejects malformed, non-UTC, invalid-calendar, and non-string `as_of` values.
- **Why:** These cases protect correct role matching, shared-director coverage, and the feature's point-in-time input contract.
- **Files:** `tests/test_features.py`.
- **Where:** `no-look-ahead/v1`. By: Claude, requested by Chris.

## 2026-12-09: Clarify director feature date precision
- **What:** Reworded `director_average()`'s docstring to explain that year-only Wikidata dates are stored as January 1 and can make release ordering approximate; retained the settlement-availability cutoff.
- **Why:** The feature uses stored dates directly and cannot verify Wikidata precision, while `settled_at <= as_of` still prevents using unavailable outcomes.
- **Files:** `src/rt_forecast/features/people.py`.
- **Where:** `no-look-ahead/v1`. By: Claude, requested by Chris.

## 2026-12-09: Clarify settlement-value feature cutoff
- **What:** Updated the `markets` schema comment to allow features to read `settlement_value` only when `settled_at <= as_of`; `result` remains evaluation-only.
- **Why:** Past-film settlement scores are valid point-in-time feature inputs once the settlement is available.
- **Files:** `src/rt_forecast/db/schema.sql`.
- **Where:** `no-look-ahead/v1`. By: Claude, requested by Chris.


## 2026-12-09: Settle score rounding and check KXRT outcomes
- **What:** Kaggle's Fresh/Rotten counts confirm nearest, half-up rounding: all 17,389 movies with positive counts summing to `tomatometer_count` match Kaggle's published score; floor matches 10,284. The updater now defaults to nearest and tests both the score helper and probability APIs. In the #33 report, all 1,581 finalized KXRT markets are consistent with YES iff score > threshold: 1,566 have numeric settlement values (including all 50 equality cases settling NO), and Scream 7's 15 markets verify a score range of 33–35 (SCR-32 YES, SCR-35 NO). Scream 7 remains excluded from analyses requiring an exact score; its `settlement_value` stays NULL. Kaggle has no unambiguous same-film rows for the current KXRT slate.
- **Why:** The prior floor default was provisional; Kaggle's internally consistent counts and scores decisively support nearest rounding. A range is sufficient to verify Scream 7's market outcomes but is not an exact score and must not be used as one.
- **Files:** `src/rt_forecast/models/updater.py`, `tests/test_updater.py`, `LOG.md`; analyzed local `data/rt.db` and Kaggle CSVs (not committed).
- **Where:** `score-check/v1`. By: Claude, requested by Chris.

## 2026-12-08: Match and clean Kalshi film titles
- **What:** Added `rt-match-kalshi-films`, which links KXRT markets to film rows using normalized exact titles and a one-year release-year window. It handles punctuation/colons, diacritics, ampersands, parenthesized title years, and equivalent sequel numbering while leaving ambiguous or outdated same-name titles unlinked; the command reports the match count and unresolved events. Current DB result: 0/111 matched; the catalog's latest release year is 2020. Title extraction now rejects subtitles absent from the event title, strips legacy Rotten Tomatoes score suffixes, flags repeated clean titles on all affected events, and reuses an existing initialized database on reruns. Refreshed KXRT-SEND/DUN/DUNE: SEND now uses `Send Help`; duplicate flags mark both Dune tickers and the duplicate Send Help events.
- **Why:** Kalshi, Wikidata, and Kaggle film records need a single reliable `film_id` join without accidentally assigning a current sequel to an older same-title film.
- **Files:** `src/rt_forecast/collectors/kalshi_film_match.py`, `src/rt_forecast/collectors/kalshi_titles.py`, `tests/test_kalshi_film_match.py`, `tests/test_kalshi_titles.py`, `pyproject.toml`, `README.md`, `LOG.md`; local ignored `data/rt.db`.
- **Where:** `kalshi-film-matching`. By: Claude, requested by Chris.

## 2026-12-08: Prefer day-precision dates within the earliest year
- **What:** The Wikidata query now finds each film's earliest release year from all date statements, then selects the earliest day-precision date within that year; if none exists, it retains the earliest imprecise date so the year is still imported without a fabricated full date. Added query and importer regression coverage for year-only and day-precision dates in the same year.
- **Why:** Year-only Wikidata dates are represented as January 1 and could incorrectly win a timestamp `MIN`, causing films with a real date in that same year to lose their `release_date`.
- **Files:** `src/rt_forecast/collectors/wikidata.py`, `tests/test_wikidata.py`.
- **Where:** `wikidata/v2`. By: Claude, requested by Chris.

## 2026-12-08: No-look-ahead director feature
- **What:** Added `director_average()` in `src/rt_forecast/features/people.py`. It averages settled Kalshi Tomatometer scores across a target film's directors' earlier films, includes only settlements available by `as_of`, and returns `None` when the target has no precise release date or eligible history. Added a regression test with duplicate markets, the target film, a later release, and an earlier film whose score settles after `as_of`. Existing split and market-baseline tests already cover walk-forward ordering and price cutoffs.
- **Why:** Point-in-time director history must not leak the target film's result, later releases, or outcomes unavailable at prediction time.
- **Files:** `src/rt_forecast/features/people.py`, `tests/test_features.py`.
- **Where:** `no-look-ahead/v1`. By: Claude, requested by Chris.

## 2026-12-08: Make Kaggle raw imports stable on rerun
- **What:** The Kaggle importer now writes deterministic gzip archives with a zero mtime and skips replacing an existing archive when its compressed SHA-256 is unchanged. It keeps the first review per film/critic/outlet, skips later duplicates, and reports the skipped count. It reuses films matched by either `kaggle_id` or `rt_slug` and fills `release_date` from Kaggle only when empty, leaving `wide_release_date` unchanged. The schema migration preserves both date fields. Rerun tests verify unchanged database counts, exactly two raw-fetch rows, and hashes matching the saved files. Ruff formatted the changed Python files.
- **Why:** Re-importing identical CSVs must not change saved raw data or create duplicate fetch records; repeated reviews should not inflate counts, and Kaggle imports must safely link existing Wikidata films without overwriting their release date or wide-release date.
- **Files:** `src/rt_forecast/collectors/kaggle.py`, `src/rt_forecast/db/schema.sql`, `src/rt_forecast/db/db.py`, `tests/test_kaggle.py`, `tests/test_db.py`, `README.md`, `LOG.md`.
- **Where:** `data/kaggle-import` (task #7). By: Claude, requested by Chris.

## 2026-12-07: Correct Kaggle film metadata fields
- **What:** The Kaggle importer no longer maps `production_company` into `films.distributor`; it stores `original_release_date` instead of `wide_release_date`. Added regression tests and clarified these field distinctions in the schema and README. The importer docstring notes Kaggle reviews get `first_seen_at` at import time and must be filtered by `published_date` for `as_of` queries. The raw CSV gzip/hash path streams data, the CLI reports newly created placeholder-title films, and the unnecessary `top_critic` exception handler was removed. Cleared 16,701 exact Kaggle production-company matches from the local database's `distributor` column (left 540 nonmatching values untouched), and migrated 16,546 dates from `wide_release_date` to `original_release_date`. Kept the separate Wikidata `release_date` and its values.
- **Why:** The planned prior-model feature needs actual distributors, Kaggle's original release date should not be mislabeled as a wide-release date, and historical review filters must avoid using import time as publication time. Streaming also avoids loading the large CSVs and compressed copies into memory.
- **Files:** `src/rt_forecast/collectors/kaggle.py`, `src/rt_forecast/db/db.py`, `src/rt_forecast/db/schema.sql`, `tests/test_kaggle.py`, `tests/test_db.py`, `README.md`, `LOG.md`; local ignored `data/rt.db`.
- **Where:** `data/kaggle-import` (task #7). By: Claude, requested by Chris.

## 2026-12-07: Kalshi event title extraction
- **What:** Added `rt-kalshi-titles` to fetch event-level Kalshi subtitles, store clean titles and event tickers in `kalshi_events`, infer Friday release dates from scheduled Monday settlements, and report title/date oddities for review. Raw event responses are saved and linked.
- **Why:** The contract-level backfill repeats market titles across thresholds and does not provide a clean event name. The event API provides the subtitle but no release date, so the date is explicitly marked as inferred and omitted when settlement is not Monday.
- **Files:** `src/rt_forecast/collectors/kalshi.py`, `src/rt_forecast/collectors/kalshi_titles.py`, `src/rt_forecast/db/schema.sql`, `tests/test_db.py`, `tests/test_kalshi_titles.py`, `pyproject.toml`, `README.md`.
- **Where:** `title-extraction/v1`. By: Claude, reviewed by Chris.

## 2026-12-07: Select one earliest Wikidata release date per film
- **What:** Replaces the release-date `FILTER NOT EXISTS` with a grouped `MIN` date query and selects the highest precision for that earliest date. Aggregates labels with English preferred and `mul` as fallback; the importer also deterministically keeps the earliest row and warns if the endpoint returns duplicate rows. Uses a distinct input variable for the precision aggregate, as required by WDQS.
- **Why:** `query-next.wikidata.org` returned multiple release-date rows despite the anti-join, allowing the last row processed to overwrite a film's earliest date and include later-year releases. The exact-English label filter also excluded Inside Out, whose Wikidata label is tagged `mul`; a live run exposed an aggregate alias collision that mocked tests had missed.
- **Files:** `src/rt_forecast/collectors/wikidata.py`, `tests/test_wikidata.py`.
- **Where:** `wikidata/v1`. By: Claude, requested by Chris.

## 2026-12-06: Prior-only forecast vs market (task #29)
- **What:** `src/rt_forecast/models/base_rate_prior.py` fits a base-rate prior (p and strength) from train films' final Tomatometer scores by method of moments, matched to the updater's own zero-review Beta-Binomial (`strength = N(c - 1)/(N - c)`, `c = m(1 - m)/v`). `src/rt_forecast/compare_forecast.py` and `uv run rt-compare-forecast [--n-final N] [--plot [PATH]]` feed it through the updater (`prob_above`, zero reviews) and score it next to Kalshi's price on the same markets at the same `as_of` (7d / 3d / 24h): Brier, log loss, calibration table, contested subset (price 5–95%), a review-count sensitivity check, and a plot at `data/reports/forecast_vs_market_dev.png`. `evaluation.py` gains `bootstrap_diff_ci()`, a paired film-level bootstrap for "ours minus market"; `bootstrap_ci()` now shares its resampling (same draws, same results). First result on 20 dev films (prior p = 0.676, strength 3.1 from 57 train films): Brier ours vs market 0.236 vs 0.131 at 7d (diff +0.105, 90% CI [+0.057, +0.151]), 0.256 vs 0.028 at 3d, 0.267 vs 0.013 at 24h; contested 0.296 vs 0.204 at 7d. The market wins clearly at every horizon, as expected for a forecast that knows nothing about the film.
- **Why:** The professor asked for a first forecast-vs-market comparison; with no review data merged yet, a prior-only forecast is the honest first version and sets up the pipeline later models plug into. Same markets and `as_of` as `market_baseline.py` (reused, not copied), so the two scores are directly comparable. The prior at each `as_of` uses only train films whose result was *posted* by then (`settled_at`), not merely scheduled: BRIN, END and NIM were scheduled Aug 17 14:00 UTC but posted ~16:25, after the 7-day `as_of` of the first dev films. Paired bootstrap because both forecasters face the same hard films, so pairing cancels that shared luck. Dev only: train would score the prior on its own films, and test is scored once at the end. Review count assumed 150 (sd 75) since there is no review data yet; changing it to 50 or 300 moves the 7d Brier by under 0.001, because with zero reviews the binomial noise (~4 points) is small next to the spread between films (~23 points). Our forecast is the same at every horizon (it never sees reviews); its Brier still rises from 7d to 24h because Kalshi adds thresholds near each film's likely score, which a base rate can't separate. Calibration shows the prior is too sure in both directions (e.g. forecasts of 0.17 came true 38% of the time).
- **Review fixes (Chris's comments on #30, Dec 10):** (1) The prior is refit at every `as_of`, so the report now prints its range per horizon instead of one prior. On dev, the 168h forecasts used 54-57 train films (p 0.671-0.676, strength 2.97-3.11); 72h and 24h always used 57. The calibration heading no longer says the forecast is the same at every horizon. (2) The method-of-moments fit now matches the updater's *random* review count: strength = (c - 1) / (1 - c E[1/N]), with E[1/N] from the same conditioned lognormal the updater samples (`mean_inverse_n()`, computed deterministically on a quantile grid). The old fixed-N formula overstated the score spread by about 2.5% at N = 40 ± 30; at our defaults (150 ± 75) the dev Brier moved by at most 0.001 (3d 0.257, 24h 0.268). New tests check the simulated spread matches the train films' spread and that E[1/N] > 1/E[N].
- **Files:** `src/rt_forecast/models/base_rate_prior.py`, `src/rt_forecast/compare_forecast.py`, `src/rt_forecast/evaluation.py`, `tests/test_compare_forecast.py`, `pyproject.toml`.
- **Where:** `compare/v1` (task #29), originally stacked on `updater/v1` (#28), retargeted to `main` after #28 merged. By: Claude, requested by Skyler.

## 2026-12-06: Critic RSS collector (task #46)
- **What:** `src/rt_forecast/collectors/rss.py` reads critic RSS feeds as our live review source (replacing the RT scraper, #8). Each pass sends a conditional GET (ETag / Last-Modified, so an unchanged feed returns 304 and nothing is stored), saves each 200 body gzipped to `data/raw/rss/` and logs it in `raw_fetches` before parsing, then inserts items into a new `rss_items` table (UNIQUE on URL, so reruns add nothing; `first_seen_at` = now UTC; headline, author, a summary capped at 500 characters, categories, `published_at`). Review-looking items are linked to KXRT events by title in a new insert-only table, `rss_item_events`; each pass also retries unmatched reviews, because Kalshi often lists a film after its first reviews. `rss_feed_state` keeps each feed's cache headers. `rt-collect-once` (the 15-minute systemd pass) now runs the Kalshi pass, then the feeds; `--no-rss` skips them. New command `uv run rt-collect-rss` runs the feeds once and prints counts and match rates per feed. Added dependency `feedparser`. First live run (local copy of the DB): /Film 20 items, 16 reviews, 9 matched; NPR 10 items, 8 reviews, 2 matched; the second run got a 304 from /Film and added 0 duplicates; full `rt-collect-once` was 142 snapshots in 28.7 s plus RSS in 3.5 s, exit 0.
- **Why:** Terms first: Skyler had every candidate publisher's terms read (2026-12-06). Guardian, NYT, Penske Media (Variety, THR, IndieWire, Deadline, Rolling Stone), Valnet (Collider, Screen Rant), IGN, NY Post, RogerEbert.com and LA Times forbid bots, storing content in a database, or machine-learning use; Slant and The Film Stage forbid copying without permission. Only **/Film** (Static Media: personal, non-commercial, link back) and **NPR** (content feeds explicitly allowed for personal, non-commercial use; no building or training ML on NPR content, so classify it but never train on it) are in `FEEDS`. Expect only a few film reviews a week. Article pages are never fetched. `rss_items` is separate from `reviews` because `reviews.film_id` is NOT NULL and `films` is still empty; unmatched items are kept for #32. Matches go to Kalshi `event_ticker` until #32 maps events to films. They live in their own insert-only table, because one NPR review covered two films and later matchers can add links without editing rows (rule 3). Matching is a whole-word, normalized title search in the headline and URL slug, limited to events closing within 60 days of the review; the longer title wins (Dune vs. Dune: Part Three), a leading "The/A/An" is optional, and one-word titles under 5 letters must be quoted or lead the headline. The headline's own leading article is ignored for that check too, so "The Ring Review" matches "The Ring" (fixed after Chris's review on #51; `_strip_article()` is shared by both sides). Only items that look like reviews are matched ("review" in the headline or URL, not tagged TV), so roundups don't match many films. RSS runs after Kalshi in its own try/except, so it can't delay or break a snapshot; a failed feed still makes the run exit non-zero, like a Kalshi error. Test feeds are made-up XML, so no publisher text is committed.
- **Files:** `src/rt_forecast/collectors/rss.py`, `src/rt_forecast/collectors/kalshi_live.py`, `src/rt_forecast/db/schema.sql`, `tests/test_rss.py`, `tests/fixtures/rss/*.xml`, `tests/test_db.py`, `pyproject.toml`, `uv.lock`.
- **Where:** `rss/v1` (task #46). Deploy follows #31's checklist (`uv sync` installs feedparser; `init_db` creates the new tables; no systemd change), then the 24-hour check alongside Kalshi snapshots. By: Claude, feeds approved by Skyler.
- **Next:** RSS gives only a few reviews a week, so issue #50 (Bluesky Critic Collector) plans a second source: critics' public Bluesky posts (in a probe, 25–56 critics posted about each recent wide release), plus a backfill of past KXRT films for backtesting.

## 2026-12-06: Simulated trader (task #23)
- **What:** New `src/rt_forecast/trading/` package. `rules.py` (pure functions): `trading_fee()` (Kalshi taker fee, rounded up to the cent), `edge_after_fees()`, `kelly_fraction()`, `size_order()` and `decide()`: buy YES at the ask or NO at 1 - bid, only if the edge after fees is at least `margin` (0.03), sized at 1/4 Kelly on cash, capped per trade ($50), per market ($100) and in total open cost ($500), and never more contracts than the book showed (`partial` when the book was smaller than wanted). `sim.py`: `SimTrader.step(ticker, as_of, prob)` reads the latest `price_snapshots` row with `ts <= as_of`, logs a `predictions` row, skips stale prices (default older than 30 min), closed markets and repeats, rebuilds cash and open positions from the run's earlier trades, and inserts one `trades` row. `uv run rt-sim-trade [--split dev|train] [--offset 0.10 | --constant 0.5] [--assume-depth 25] [--max-age-hours 6]` replays past candles with a placeholder probability (market price + offset) at 7 days, 3 days and 24 hours before settlement, then reports trades, fees and P&L on settled results. First dev run (20 films, $1,000 bankroll, depth assumed 25): p = price + 0.10 made 407 YES trades, fees $55.28, P&L -$362.59 (-15.1%); p = price - 0.10 made 410 NO trades, fees $60.44, P&L +$72.04 (+3.0%). A rerun records nothing new (407 `duplicate`). No schema change.
- **Why:** The fee formula is Kalshi's published taker fee, 0.07 × C × P × (1 − P) rounded up to the cent, with no settlement fee. `GET /series/KXRT` shows `fee_type` quadratic and `fee_multiplier` 1, so KXRT pays the standard rate. Simulated trades take the book, so they always pay the taker fee. Buying NO at 1 − bid is how Kalshi fills "sell YES at the bid". Positions are held to settlement (no exits in v1). Kelly sizing uses the price plus the fee per contract, then the real rounded fee is rechecked, because rounding up makes small orders cost more per contract. Restart safety comes from the existing UNIQUE keys: a prediction is unique on (run_id, ticker, as_of), `trade_key` = `<prediction_id>:<side>:buy`, and a rerun with a different probability for the same run is refused, not overwritten (rule 3). Caps are rebuilt from the database on every step, so they still hold after a restart. A market that settled before as_of pays back into cash; its result was public by then, so this isn't look-ahead. Hourly candles have no book sizes, so the backtest must assume a depth (`--assume-depth`). With no depth, the trader refuses to trade (`no_depth`). The live collector records real sizes. The placeholder has no skill, so the YES-side loss is expected: it shows what the spread plus fees cost. The NO-side gain on 20 films is noise until a real model is tested. The test split is refused. `step()` logs the prediction itself, so #40 and #41 should call `step()` rather than log predictions separately.
- **Files:** `src/rt_forecast/trading/{__init__,rules,sim,cli}.py`, `tests/test_trader.py`, `pyproject.toml`.
- **Where:** `trader/v1` (task #23), from `main` at `2a222ee`. By: Claude, requested by Skyler.

## 2026-12-06: GitHub Actions CI (task #31, CI half)
- **What:** `.github/workflows/ci.yml` runs `uv sync --frozen`, `uv run ruff check` and `uv run pytest` on every pull request and every push to `main` (ubuntu-latest, Python 3.11, `astral-sh/setup-uv@v10.4.2` with its cache; setup-uv publishes no `v10` shortcut tag, so the exact release is pinned). A newer push to the same PR cancels the older run.
- **Why:** Every change goes through a PR, so each one should show lint and test results before review. Checked first that the suite needs no network or real database: all 112 tests passed locally with sockets blocked and no `.env` or `data/` (HTTP is mocked, databases are in `tmp_path`), so nothing had to be skipped. `--frozen` installs what `uv.lock` pins, the same as the server. Read-only `contents` permission, no secrets. The server-deploy half of #31 is left for Skyler (needs his SSH key).
- **Files:** `.github/workflows/ci.yml`.
- **Where:** `ci/v1` (task #31). By: Claude, requested by Skyler.

## 2026-12-06: Drop Rotten Tomatoes scraping
- **What:** `CLAUDE.md` no longer lists scraped Rotten Tomatoes pages as a review source. Live reviews now come from critic outlet RSS feeds (new issue #46), labeled by our classifier (#38, now a Must), and final scores for Kalshi films come from Kalshi's `settlement_value`. The working-conventions line now says to check a site's Terms of Use as well as robots.txt, and never to scrape Rotten Tomatoes. Tasks #8 and #9 are marked dropped in the Week 1 table. On the board, #8 and #9 were closed as not planned; #33 and #39 now need #7 (Kaggle) instead of #8; #41 needs #38, #40 and #46.
- **Why:** robots.txt allows film and review pages, but the Rotten Tomatoes / Fandango Terms of Use (updated Jan 6 2026, Sections 2, 6 and 10) ban robots, scrapers, data mining and systematic retrieval into a database without written permission. The original goals stay the same; only the data source changes. The `scraper/v1` branch had no scraper code, so nothing was lost.
- **Files:** `CLAUDE.md`, `LOG.md`.
- **Where:** `docs/no-rt-scraping`. By: Claude, requested by Skyler.

## 2026-12-05: Preserve existing descriptive film metadata
- **What:** Makes film metadata merges consistently fill missing title, MPAA rating, runtime, and distributor fields without replacing existing non-null values. Release year/date remain refreshed from Wikidata so date and precision corrections are applied.
- **Why:** The upsert previously used conflicting precedence for runtime/distributor versus title/rating, while release-date refresh is required to clear fabricated precision dates.
- **Files:** `src/rt_forecast/collectors/wikidata.py`, `tests/test_wikidata.py`, `README.md`.
- **Where:** `wikidata/v1`. By: Claude, requested by Chris.

## 2026-12-05: Standardize Rotten Tomatoes ID format
- **What:** Documents and tests `films.rt_slug` as the complete Rotten Tomatoes route ID, including the `m/` prefix (for example, `m/the_uncondemned`). The Wikidata importer stores the P1258 value unchanged, and the future RT scraper must use the same format.
- **Why:** Matching Wikidata records to Rotten Tomatoes data requires both collectors to store the same identifier representation.
- **Files:** `src/rt_forecast/collectors/wikidata.py`, `src/rt_forecast/db/schema.sql`, `tests/test_wikidata.py`, `README.md`.
- **Where:** `wikidata/v1`. By: Claude, requested by Chris.

## 2026-12-05: Include animated and anime films in Wikidata query
- **What:** The film query now accepts direct types for film (`Q11424`), animated film (`Q202866`), anime film (`Q20650540`), and animated feature film (`Q29168811`) instead of requiring only `P31=film`. It remains an explicit type list rather than traversing all subclasses, avoiding broader TV-episode coverage.
- **Why:** The direct film-only filter excluded animated and anime movies with Rotten Tomatoes IDs.
- **Files:** `src/rt_forecast/collectors/wikidata.py`, `tests/test_wikidata.py`, `README.md`.
- **Where:** `wikidata/v1`. By: Claude, requested by Chris.

## 2026-12-05: Update Wikidata query service and retry credits
- **What:** Switches the Wikidata endpoint to `query-next.wikidata.org`, applies 30/60-second minimum backoff for 429 responses (while honoring a longer `Retry-After`), and adds `--credits-only` to retry director/writer imports from database films for the selected year.
- **Why:** The legacy query service timed out during credits requests; long retries had been consuming the rate-limit budget, and rerunning a year repeated the successful films query.
- **Files:** `src/rt_forecast/collectors/wikidata.py`, `tests/test_wikidata.py`, `README.md`.
- **Where:** `wikidata/v1`. By: Claude, requested by Chris.

## 2026-12-05: Handle conflicting Wikidata film identifiers
- **What:** Selects the lexicographically smallest Rotten Tomatoes ID, orders film results by QID, and logs/skips QID/RT ID conflicts per film instead of aborting the yearly import. A matching QID can replace a previously stored alternate RT ID when that ID is not claimed by another film. The command summary reports skipped conflicts.
- **Why:** Multiple RT IDs on a Wikidata item made `SAMPLE` vary between reruns, while shared IDs or legacy random selections could abort and discard an entire year.
- **Files:** `src/rt_forecast/collectors/wikidata.py`, `tests/test_wikidata.py`, `README.md`.
- **Where:** `wikidata/v1`. By: Claude, requested by Chris.

## 2026-12-05: Correct Wikidata release-date precision
- **What:** The film query reads date statement values and `wikibase:timePrecision`, selects the earliest release date worldwide across all years with no country preference, and filters by year only after choosing that date. Year-only and month-only dates keep `release_year` but store `release_date` as NULL; rerunning a year clears the old fabricated January 1 value.
- **Why:** The prior query used the earliest publication date only within the requested year and treated Wikidata's year-precision `January 1` placeholder as a real date.
- **Files:** `src/rt_forecast/collectors/wikidata.py`, `tests/test_wikidata.py`, `README.md`.
- **Where:** `wikidata/v1`. By: Claude, requested by Chris.

## 2026-12-03: Beta-Binomial live updater (task #20)
- **What:** `src/rt_forecast/models/updater.py` turns a prior (`Prior`: p = chance a review is Fresh, `strength` in pseudo-reviews, expected final review count `n_final` and its sd) plus Fresh/Rotten counts so far (`ReviewCounts`) into P(final Tomatometer > X) for every Kalshi threshold. `prob_above()` uses Monte Carlo (draw N, then the Fresh rate q from the posterior Beta(alpha + F, beta + R), then the remaining Fresh count from Binomial(N - F - R, q), then the rounded score). `exact_prob_above()` gives the exact Beta-Binomial answer when N is known; `tomatometer()` applies the rounding. A `DriftCorrection` hook (default `no_drift`) sits between the posterior and the remaining reviews, for the drift correction to be fitted once review data exists. Tests use made-up counts with known answers.
- **Why:** Settlement rule checked on all 1,655 backfilled markets: all `strike_type = 'greater'`, integer thresholds and scores, and all 48 markets whose score equalled the threshold settled NO, so YES iff rounded score > X. One set of simulations serves every threshold, so the probabilities can't cross. Monte Carlo is the main path because uncertain N and drift break the exact formula; the exact version checks it (agrees within 0.01 in tests). Uncertain N is lognormal (positive, right-skewed), *conditioned on* N > reviews so far (inverse-CDF sampling with stdlib `NormalDist`, no scipy). Fix from PR #28 review: the first version just raised low draws up to the count so far, so once reviews passed the prior's expected N most simulations assumed no more reviews were coming (91% at 140 reviews with n_final 100, sd 30; P(> 73) at 75% Fresh went 0.65 -> 0.98). Now every simulation has at least one more review (about 23 on average in that case) and P(> 73) is 0.80. "At least one more" because before settlement reviews keep arriving; at settlement the score is simply known. A known N (sd 0) is used as given, and the count so far is taken as final if it is already past it. Also from Chris's review: `simulate_scores()` (and so `prob_above()`) now raises unless `n_sims` is a positive integer; `n_sims=0` used to return NaN. Rounding uses integer arithmetic (no 28.999... bugs). `floor` is a provisional default (Paddington 2 showed 99% at 245/246, ruling out plain rounding); `nearest` with 100/0 only for unanimous films is also available, and the settlement-score check decides between them once `rt_snapshots` has data. Every function takes `as_of` and refuses a prior or counts made after it; results are fixed by `seed`. No new dependencies (numpy + `math.lgamma`, not scipy).
- **Files:** `src/rt_forecast/models/updater.py`, `tests/test_updater.py`.
- **Where:** `updater/v1` (task #20). By: Claude, design reviewed by Skyler.

## 2026-12-02: Merge duplicate Kaggle reviews
- **What:** Deduplicated the local critic-reviews CSV from 1,130,017 to 1,010,537 rows, removing 119,480 repeated rows. Matched nonblank reviews by film, critic, outlet, and case/whitespace-normalized text; blank-text rows were merged only when every column matched. Kept first-occurrence metadata on conflicts (9 groups had conflicting dates; one also had conflicting score and label), and retained the original compressed CSV unchanged under `data/raw/kaggle/`.
- **Why:** Repeated reviews would otherwise inflate counts and bias review-based analyses.
- **Files:** `data/kaggle-rotten-tomatoes/rotten_tomatoes_critic_reviews.csv` (local/ignored), `LOG.md`.
- **Where:** `data/kaggle-import` (task #7). By: Claude, requested by Chris.
- 
## 2026-12-02: Wikidata film metadata pull
- **What:** Added `rt-backfill-wikidata --year YYYY`, with a per-year film query and batched director/writer queries scoped to those film QIDs. It saves gzipped raw responses and their SPARQL text, uses a descriptive User-Agent and paced/retried requests, commits completed film/credit batches so runs can resume, and loads film metadata, genres, people, and role links into SQLite. Added `films.release_date` with an upgrade migration.
- **Why:** Collect Wikidata film metadata a year at a time without overloading WDQS or confusing a general release date with the project's wide-release date.
- **Files:** `src/rt_forecast/collectors/wikidata.py`, `src/rt_forecast/db/schema.sql`, `src/rt_forecast/db/db.py`, `tests/test_wikidata.py`, `pyproject.toml`, `README.md`.
- **Where:** `wikidata/v1`. By: Claude, requested by Chris.

## 2026-11-29: Evaluation and market baseline (task #19)
- **What:** `src/rt_forecast/evaluation.py`: Brier score, log loss, a calibration table, and a bootstrap confidence interval that resamples whole films. `src/rt_forecast/models/market_baseline.py` and `uv run rt-market-baseline [--split train|dev]` score Kalshi's own price as a forecast at 7 days, 3 days and 24 hours before each market's scheduled settlement. First result on the 20 dev films: Brier 0.131 at 7 days, 0.028 at 3 days, 0.013 at 24 hours (train's 58 films: 0.098 / 0.034 / 0.011). On "contested" markets (price between 5% and 95%), Brier is 0.204 / 0.137 / 0.111. `--plot [PATH]` saves a calibration plot (reliability diagram, one line per horizon, dot size = forecasts in the bin) to `data/reports/market_calibration_<split>.png` by default, via `plot_calibration()` in `evaluation.py`. Added `numpy` (it was only there through pandas) and `matplotlib` as direct dependencies. `splits.py` gains `walk_forward_folds(conn, n_folds=4, min_train=20)`: time-ordered rounds over train + dev films, each learning only from earlier films and checking the next block (on real data: 4 rounds of 13 to 16 films, Apr 20 to Oct 12); `film_dates()` is split out of `event_splits()` so both share one rule for a film's date.
- **Why:** Every model must beat the market's price at the same moment, or there is no edge. Walk-forward rounds handle the season effect raised in #18: one dev block is one season, so models are compared on several later blocks instead, never training on the future and never touching test. Blocks are cut between settlement dates, so films from the same Monday stay together. The market's own 7-day Brier already varies by round (0.082, 0.097, 0.115, 0.125), which shows why one block isn't enough. Brier and log loss are proper scoring rules, so they can't be gamed by shading probabilities. Films, not markets, are the unit for the confidence interval, because one film's threshold markets settle together. Price = bid/ask midpoint, or the last trade if the spread is over 0.20 (an empty book shows 0/1, whose 0.50 midpoint means "no quotes"). Only candles with `ts <= as_of` and never after `close_at` (no look-ahead); markets with no candle yet are skipped and counted, never filled in; each price's age is kept (44 of 303 dev prices were over 24 hours old at 24h). The "contested" scores matter because far-off thresholds priced at 1% or 99% make the overall score look better than the market really is where it counts. The test split is refused; it is scored once, at the end. The plot uses matplotlib's `Figure` rather than `pyplot`, so it never opens a window and also runs on the server; images go under `data/`, which is never committed.
- **Files:** `src/rt_forecast/evaluation.py`, `src/rt_forecast/models/market_baseline.py`, `src/rt_forecast/splits.py`, `tests/test_evaluation.py`, `tests/test_market_baseline.py`, `tests/test_splits.py`, `pyproject.toml`, `uv.lock`.
- **Where:** `eval/v1` (task #19), stacked on `splits/v1`. By: Claude, requested by Skyler.

## 2026-11-29: Train / dev / test splits (task #18)
- **What:** `src/rt_forecast/splits.py` puts every film in train, dev, test or live by its scheduled settlement date, using three fixed cutoffs: dev from `2026-08-18`, test from `2026-10-13`, live from `2026-11-24` (all UTC). `split_of(date)` handles one date, `event_splits(conn)` gives every KXRT film's group, `events_in(conn, split)` lists one group, and `uv run rt-splits` prints the counts. On the full backfill: 58 train / 20 dev / 17 test / 11 live.
- **Why:** By film, not market, because a film's threshold markets are nearly the same bet. By time, not at random, so nothing trains on the future. Fixed dates instead of percentages, so a film's group never changes and the test set stays frozen (later films are `live`). Cutoffs fall on Tuesdays because Kalshi settles several films each Monday. A film's date is the latest scheduled `settles_at` of its markets: live films have it too, and a late settlement (KXRT-MOT settled a week late) can't move a film. Voided films (KXRT-SEND, no result) are left out. Random mixing was considered for season effects (summer vs. awards season) and rejected as look-ahead; walk-forward validation inside train + dev (#19) handles that instead. Kaggle films go through `split_of()` with their would-be settlement date and are all train.
- **Files:** `src/rt_forecast/splits.py`, `tests/test_splits.py`, `pyproject.toml`.
- **Where:** `splits/v1` (task #18), stacked on `backfill/v1`. By: Claude, cutoffs chosen by Skyler.

## 2026-11-22: Saved queries and `rt-q` command
- **What:** `sql/queries/` holds named read-only queries: `passes` (snapshots per 15-minute pass), `films` (films with markets), `film` (one film's latest price at each threshold) and `market` (one market's price history). `deploy/bin/rt-q` runs them on the server, e.g. `rt-q passes`, `rt-q film dune`, `rt-q market KXRT-DUNE-80`; with no arguments it lists the queries.
- **Why:** Checking the collected data shouldn't mean retyping SQL. Queries are plain `.sql` files so anyone can read, edit or add one. `rt-q` opens the database with `-readonly` as user `rt` (so SQLite's side files stay owned by `rt`), and only lets ticker characters into the `:arg` parameter. `film` uses each market's own latest snapshot (a correlated subquery), because `ts` is the per-market fetch time, not a per-pass time.
- **Files:** `sql/queries/*.sql`, `deploy/bin/rt-q`.
- **Where:** `server/v1` (task #6), commit `f3c761f`. By: Claude, requested by Skyler.

## 2026-11-22: Server setup: secured Linode collecting every 15 min (task #6)
- **What:** Linode Nanode 1 GB (Ubuntu 24.04, Seattle, `172.238.60.143`, hostname `rt-forecast`; Linode backups and disk encryption on). Secured: user `skyler` (sudo, `adm`) with a new SSH key from Skyler's PC; SSH key-only with root login off; `ufw` denies all incoming except rate-limited SSH; unattended-upgrades installs security updates daily and reboots at 11:00 UTC when needed; verified after a reboot. Project runs as system user `rt`: code in `/opt/rt-forecast` (`uv sync --frozen --no-dev`), data in `/var/lib/rt-forecast` (`rt.db`, `raw/`) via `.env`. `rt-collect.timer` runs `rt-collect-once` at :00/:15/:30/:45 UTC; first manual pass on the server: 153 markets, 31 s, 0 errors. `rt-backup.timer` runs `rt-backup` daily at 10:40 UTC: `sqlite3 .backup` + `PRAGMA integrity_check` + gzip (14 days kept) and an rsync mirror of `raw/` into `/var/backups/rt-forecast`; first run OK (48 KB db, 1.3 MB raw).
- **Why:** Keys instead of passwords, no root login and a deny-by-default firewall close the usual ways in. Settings live in our own drop-in files: `00-` so sshd reads it before Linode's `50-cloud-init.conf` (first value wins), `52-` so apt reads it after `50unattended-upgrades` (last value wins). A timer running a one-shot pass (not a long-running loop) isolates crashes to one pass; `Persistent=true` catches up a pass missed during a reboot; `TimeoutStartSec` stops a hung pass from blocking the next. Units are sandboxed (`ProtectSystem=strict`) so they can only write their data folders. Code and data are kept apart so updating code can't touch data. The backup runs as `rt`, not root, so SQLite's `-wal`/`-shm` files never become root-owned and lock out the collector. Reboots (11:00 UTC) and backups (10:40 UTC) stay clear of Kalshi settlement (15:00 UTC Monday). Linode backups cover losing the server; our backups cover a bad write or deleted file.
- **Next:** Linode's Shutdown Watchdog (Lassie) is on, so automatic reboots power back up. First automatic timer pass at 23:30 UTC: 153 markets, 30.8 s, 0 errors. Still to do: add Chris (his own user + key) once he sends his `.pub`.
- **Files:** `deploy/ssh/00-hardening.conf`, `deploy/apt/52rt-forecast-autoreboot`, `deploy/systemd/rt-collect.{service,timer}`, `deploy/systemd/rt-backup.{service,timer}`, `deploy/backup/rt-backup.sh`.
- **Where:** `server/v1` (task #6), branched from `main` at `c43c400`, commit `641829c`. By: Claude, steps run by Skyler.

## 2026-11-22: Kalshi history backfill (task #4)
- **What:** `rt-backfill-kalshi` lists every KXRT market, both live and `/historical/` (1647 markets, 107 films, back to 2025-12-30), and upserts them into `markets` with result, settled time and the new **`settlement_value`** (the Tomatometer Kalshi settled on, parsed from `expiration_value`). It then loads hourly candlesticks into `price_snapshots` with `source = 'candlestick'`, each row linked to its gzipped raw response. `--event KXRT-RES` (repeatable) limits it to some films. `init_db` now adds columns missing from older databases (`MIGRATIONS` in `db.py`), so existing databases gain `settlement_value` on their next run. Candles with no trade now take `price.previous` as last price. Real run on 4 settled films (SEN, SCR, RES, HOWT) on 2026-11-22: 62 markets, 25,314 candles in ~15 s, 0 errors; a rerun fetched nothing; all 47 parsed scores agree with yes/no.
- **Why:** Backtests need past prices, and the Week 2 go/no-go check needs Kalshi's settled score per film. A candle's `ts` is the **end** of its hour, the first moment its close was knowable (no look-ahead). Kalshi sends no candle for quiet hours, so backtests take the latest row at or before `as_of` and never interpolate. Some candles end after `close_at` (asks jump to 1.00), so backtests must not trade after close. Hourly only, under the existing `'candlestick'` source: no table rebuild on the server, daily can be rebuilt from hourly, and 1-minute data is about 60x the requests. Requests are chunked to 4000 candles because Kalshi refuses over 5000. Resume: each market starts from its newest saved candle, a settled market whose candles reach its close is skipped, and inserts use `ON CONFLICT DO NOTHING`. `settlement_value` is NULL when Kalshi's text isn't a plain number (one film says "Above 32"). Like `result`, only evaluation code may read it.
- **Files:** `src/rt_forecast/collectors/kalshi_backfill.py` (new), `src/rt_forecast/collectors/kalshi.py`, `src/rt_forecast/collectors/kalshi_live.py`, `src/rt_forecast/db/schema.sql`, `src/rt_forecast/db/db.py`, `tests/test_kalshi_backfill.py`, `pyproject.toml`.
- **Where:** `backfill/v1` (task #4). By: Claude.

## 2026-11-20: Kaggle Rotten Tomatoes import (task #7)
- **What:** Added `rt-import-kaggle` to download-site-independent CSV import plumbing, gzip and record both Kaggle CSVs in `raw_fetches`, map movie and review fields into `films`, `film_genres`, and `reviews`, normalize dates and Fresh/Rotten labels, and preserve duplicate Kaggle review keys with a row-number disambiguator. Recorded the Kaggle license as **CC0: Public Domain**.
- **Why:** Historical labeled reviews are needed for baselines and backtests. The importer is rerunnable, source-tagged, and keeps raw gzipped copies under ignored `data/`.
- **Files:** `src/rt_forecast/collectors/kaggle.py`, `tests/test_kaggle.py`, `pyproject.toml`, `README.md`, `LOG.md`.
- **Where:** `data/kaggle-import` (task #7). By: Claude.

## 2026-11-17: Live collector v1 (task #5)
- **What:** `rt-collect-once` snapshots every open KXRT market: best bid/ask **and the contracts resting at each** (from the order book), plus last price, volume and open interest, into `price_snapshots`. Each response is recorded in `raw_fetches` and linked from its snapshot. `rt-collect-loop --interval N` (default 15) repeats a pass at wall-clock-aligned ticks until stopped. `rt-collect-gaps` finds missing snapshot intervals per ticker and prints them merged into outages (`--per-ticker` for the full list); exits 1 if any. Proven with a real 70-min run at a 5-min interval on 2026-11-17: 145 markets, ~30 s per pass, 0 errors; the gap check caught both the deliberate 20-min kill (4 passes missed) and an unplanned 11-min pause (laptop lid closed mid-pass; the pass resumed and finished cleanly). Schema: `price_snapshots` gains `yes_bid_size`/`yes_ask_size`; `volume`/`open_interest` are now REAL (Kalshi sends fractional contracts). New `RT_RAW_DIR` setting; commands now read `.env` (nothing did before).
- **Why:** Order-book depth can't be backfilled, so it has to be collected live before the Nov 30 films' embargoes lift. `ts` is the order-book fetch time (no look-ahead). Reruns are safe through `ON CONFLICT DO NOTHING` on (ticker, ts, source), which, unlike `INSERT OR IGNORE`, doesn't hide CHECK failures. A failing market is logged and skipped, and a pass stops after 5 failures in a row (Kalshi down). A plain loop instead of APScheduler: no extra dependency for a 20-line job. On the server (#6), a systemd timer running `rt-collect-once` is the simpler, crash-isolated option.
- **Files:** `src/rt_forecast/collectors/kalshi_live.py`, `src/rt_forecast/collectors/gaps.py`, `src/rt_forecast/db/schema.sql`, `src/rt_forecast/db/db.py`, `tests/test_kalshi_live.py`, `pyproject.toml`, `.env.example`.
- **Where:** `collector/v1` (task #5), stacked on `kalshi-client/v1`. By: Claude.

## 2026-11-17: Add this change log
- **What:** Added `LOG.md`, backfilled with everything so far, and a rule in `CLAUDE.md`: Claude updates the log automatically with every change (no prompting needed), in the same commit, and then tells the user in chat with a short list of the important items logged.
- **Why:** One place to see what changed and why, without reading every commit or PR, and without having to remember to ask for it.
- **Files:** `LOG.md`, `CLAUDE.md`.
- **Where:** `kalshi-client/v1`. By: Claude, requested by Skyler.

## 2026-11-17: Read-only Kalshi client (task #3)
- **What:** Client for Kalshi's public market-data API: `list_markets` (paginated), `get_market`, `get_candlesticks` (switches to `/historical/` for older markets) and `get_orderbook`. Every raw response is saved gzipped under `data/raw/kalshi/` before parsing. Requests are throttled to 5 per second and retried with backoff. New command `uv run rt-kalshi-markets` prints every open KXRT market (139 markets across 12 films on first run).
- **Why:** Collectors (#5) and the history backfill (#4) build on it. It's read-only with no keys, because the project is simulation only.
- **Files:** `src/rt_forecast/collectors/kalshi.py`, `tests/test_kalshi.py` (all HTTP mocked), `pyproject.toml`.
- **Where:** `kalshi-client/v1`, commit `b196f4d`. By: Claude.

## 2026-11-17: Database schema v1 (task #2)
- **What:** `schema.sql` with every v1 table (films, film_genres, people, film_people, markets, price_snapshots, reviews, rt_snapshots, raw_fetches) plus stubs for classifications, predictions and trades. Tables are STRICT, and every timestamp is checked to be UTC ISO (`YYYY-MM-DDTHH:MM:SSZ`). `db.py` provides `init_db()` and `get_connection()` (foreign keys on, WAL mode). `uv run rt-init-db` creates an empty `data/rt.db`. Added `RT_DB_PATH` to `.env.example` and the WAL side files to `.gitignore`.
- **Why:** Most other tasks write to the database. Strict types and timestamp checks catch bad data at insert time.
- **Files:** `src/rt_forecast/db/schema.sql`, `src/rt_forecast/db/db.py`, `tests/test_db.py`, `pyproject.toml`, `.gitignore`, `.env.example`.
- **Where:** `schema/v1`, commit `2be1fdc`. By: Claude.

## 2026-11-17: Policy change, simulation only
- **What:** Kalshi is now a read-only public data source: no account, no API keys, no real orders, no `LIVE_TRADING` switch. "Trades" are simulated rows in our database (buy at the ask, sell at the bid, Kalshi fees, never more than the order book showed). Removed the Kalshi key lines from `.env.example` and `cryptography` from the stack. The `trades` table has no paper/real mode and no Kalshi order id.
- **Why:** Kalshi isn't available in Skyler's state. The project's main question (do our probabilities beat the market's odds?) only needs market prices, not real trades.
- **Files:** `CLAUDE.md` (rule 7 rewritten), `README.md`, `.env.example`, `schema.sql`.
- **Where:** `schema/v1`, commit `2be1fdc`. By: Claude, decided by Skyler.

## 2026-11-16: Repo setup (task #1)
- **What:** uv project (`pyproject.toml` + `uv.lock`) with httpx, pandas and python-dotenv, and pytest + ruff as dev tools with their config. Package layout `src/rt_forecast/{collectors,db,features,models}`, a smoke test, and README Getting Started steps. The repo URL is fixed to `SZBro/rt-forecast`, and the team table is filled in. `CLAUDE.md` is committed.
- **Why:** uv's lock file gives both teammates identical package versions. One named package means `import rt_forecast` works the same in scripts, tests and on the server.
- **Files:** `pyproject.toml`, `uv.lock`, `src/rt_forecast/`, `tests/test_smoke.py`, `README.md`, `CLAUDE.md`.
- **Where:** `setup/repo`, commit `4927a57`. By: Claude.

## 2026-11-16: Project details
- **What:** README with project overview, `.gitignore` (secrets, data, models) and `.env.example`.
- **Why:** Starting point from the planning doc.
- **Files:** `README.md`, `.gitignore`, `.env.example`.
- **Where:** `main`, commit `2fec517`. By: Skyler.

## 2026-11-16: Initial commit
- **What:** Created the GitHub repo.
- **Where:** `main`, commit `2cfe4db`. By: Skyler.
