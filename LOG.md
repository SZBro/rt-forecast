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

## 2026-12-07: Select one earliest Wikidata release date per film
- **What:** Replaces the release-date `FILTER NOT EXISTS` with a grouped `MIN` date query and selects the highest precision for that earliest date. Aggregates labels with English preferred and `mul` as fallback; the importer also deterministically keeps the earliest row and warns if the endpoint returns duplicate rows. Uses a distinct input variable for the precision aggregate, as required by WDQS.
- **Why:** `query-next.wikidata.org` returned multiple release-date rows despite the anti-join, allowing the last row processed to overwrite a film's earliest date and include later-year releases. The exact-English label filter also excluded Inside Out, whose Wikidata label is tagged `mul`; a live run exposed an aggregate alias collision that mocked tests had missed.
- **Files:** `src/rt_forecast/collectors/wikidata.py`, `tests/test_wikidata.py`.
- **Where:** `wikidata/v1`. By: Claude, requested by Chris.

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

## 2026-11-22: Kalshi history backfill (task #4)
- **What:** `rt-backfill-kalshi` lists every KXRT market, both live and `/historical/` (1647 markets, 107 films, back to 2025-12-30), and upserts them into `markets` with result, settled time and the new **`settlement_value`** (the Tomatometer Kalshi settled on, parsed from `expiration_value`). It then loads hourly candlesticks into `price_snapshots` with `source = 'candlestick'`, each row linked to its gzipped raw response. `--event KXRT-RES` (repeatable) limits it to some films. `init_db` now adds columns missing from older databases (`MIGRATIONS` in `db.py`), so existing databases gain `settlement_value` on their next run. Candles with no trade now take `price.previous` as last price. Real run on 4 settled films (SEN, SCR, RES, HOWT) on 2026-11-22: 62 markets, 25,314 candles in ~15 s, 0 errors; a rerun fetched nothing; all 47 parsed scores agree with yes/no.
- **Why:** Backtests need past prices, and the Week 2 go/no-go check needs Kalshi's settled score per film. A candle's `ts` is the **end** of its hour, the first moment its close was knowable (no look-ahead). Kalshi sends no candle for quiet hours, so backtests take the latest row at or before `as_of` and never interpolate. Some candles end after `close_at` (asks jump to 1.00), so backtests must not trade after close. Hourly only, under the existing `'candlestick'` source: no table rebuild on the server, daily can be rebuilt from hourly, and 1-minute data is about 60x the requests. Requests are chunked to 4000 candles because Kalshi refuses over 5000. Resume: each market starts from its newest saved candle, a settled market whose candles reach its close is skipped, and inserts use `ON CONFLICT DO NOTHING`. `settlement_value` is NULL when Kalshi's text isn't a plain number (one film says "Above 32"). Like `result`, only evaluation code may read it.
- **Files:** `src/rt_forecast/collectors/kalshi_backfill.py` (new), `src/rt_forecast/collectors/kalshi.py`, `src/rt_forecast/collectors/kalshi_live.py`, `src/rt_forecast/db/schema.sql`, `src/rt_forecast/db/db.py`, `tests/test_kalshi_backfill.py`, `pyproject.toml`.
- **Where:** `backfill/v1` (task #4). By: Claude.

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
