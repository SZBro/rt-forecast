"""Read-only queries behind the Streamlit dashboard (#42).

The Streamlit file (app.py) only draws; everything it shows comes from here,
so the numbers can be tested on a small fixture database.

Rules this module keeps:
- Read only. connect_readonly() opens SQLite with `mode=ro`, so even a bug
  here cannot write to the database.
- Test films stay hidden. The test split is scored once, at the end (rule 4),
  so every function that lists films or runs leaves test films out unless
  `show_test=True` (the dashboard's --show-test flag).
- Times stay UTC (rule 9). Queries return UTC ISO text; to_pacific() converts
  a column for display only.
- Same numbers as the reports. Backtest P&L and Brier reuse
  backtest.scored_predictions() / film_rows(), the functions that write
  data/reports/backtest_*.txt, instead of recomputing them a second way.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from urllib.parse import quote

import pandas as pd

from rt_forecast.backtest import film_rows, scored_predictions
from rt_forecast.evaluation import bootstrap_diff_ci, brier_score, calibration_table
from rt_forecast.models.market_baseline import MAX_SPREAD, price_at
from rt_forecast.splits import split_of

DISPLAY_TZ = "America/Los_Angeles"
HIDDEN_SPLITS = ("test",)  # shown only with show_test=True


# --- Connection and display helpers -------------------------------------------------


def connect_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open the database read-only. Raises if the file does not exist (no empty db created).

    check_same_thread=False: Streamlit may rerun the script on another thread;
    that is safe here because nothing can write through this connection.
    """
    path = Path(db_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"no database at {path}")
    uri = f"file:{quote(path.as_posix(), safe='/:')}?mode=ro"
    return sqlite3.connect(uri, uri=True, check_same_thread=False)


def to_pacific(utc_iso: pd.Series) -> pd.Series:
    """UTC ISO text ('2026-11-24T15:00:00Z') -> Pacific timestamps, for display only."""
    return pd.to_datetime(utc_iso, utc=True).dt.tz_convert(DISPLAY_TZ)


def _visible(split: str, show_test: bool) -> bool:
    return show_test or split not in HIDDEN_SPLITS


# --- Films and splits ---------------------------------------------------------------


def film_title(kalshi_title: str | None, event: str) -> str:
    """'Send Help Rotten Tomatoes score?' -> 'Send Help'; falls back to the event ticker."""
    if not kalshi_title:
        return event
    return kalshi_title.removesuffix("?").removesuffix(" Rotten Tomatoes score").strip() or event


def films(conn: sqlite3.Connection, show_test: bool = False) -> pd.DataFrame:
    """One row per KXRT film (event): title, split, settlement time and final score.

    The split comes from the film's latest scheduled settlement, the same rule
    as splits.film_dates(). A film with no settlement date is 'unknown'.
    Voided films (no result) are listed too: their prices are still worth seeing.
    """
    rows = conn.execute(
        """
        SELECT m.event_ticker,
               COALESCE(e.clean_title, MAX(m.kalshi_title)) AS title,
               MAX(m.settles_at)        AS settles_at,
               MAX(m.settled_at)        AS settled_at,
               MAX(m.settlement_value)  AS settlement_value,
               COUNT(*)                 AS n_markets,
               COUNT(m.film_id)         AS n_linked
        FROM markets m LEFT JOIN kalshi_events e ON e.event_ticker = m.event_ticker
        GROUP BY m.event_ticker
        ORDER BY settles_at DESC, m.event_ticker
        """
    ).fetchall()
    out = []
    for event, title, settles_at, settled_at, value, n_markets, n_linked in rows:
        split = split_of(settles_at) if settles_at else "unknown"
        if not _visible(split, show_test):
            continue
        out.append(
            {
                "event": event,
                "title": film_title(title, event),
                "split": split,
                "settles_at": settles_at,
                "settled_at": settled_at,
                "settlement_value": value,
                "n_markets": n_markets,
                "linked": n_linked > 0,
            }
        )
    cols = ["event", "title", "split", "settles_at", "settled_at", "settlement_value",
            "n_markets", "linked"]  # fmt: skip
    return pd.DataFrame(out, columns=cols)


def overview(conn: sqlite3.Connection, show_test: bool = False) -> dict:
    """Header numbers: markets collected, films linked, films per split, runs and trades.

    Split counts always include 'test' (a count is not a result); everything
    else respects show_test.
    """
    all_films = films(conn, show_test=True)
    split_counts = all_films["split"].value_counts().to_dict() if len(all_films) else {}
    (n_markets,) = conn.execute("SELECT COUNT(*) FROM markets").fetchone()
    (n_snapshots, last_snapshot) = conn.execute(
        "SELECT COUNT(*), MAX(ts) FROM price_snapshots"
    ).fetchone()
    visible_runs = runs(conn, show_test)
    return {
        "markets": n_markets,
        "films": len(all_films),
        "films_linked": int(all_films["linked"].sum()) if len(all_films) else 0,
        "splits": {s: split_counts.get(s, 0) for s in ("train", "dev", "test", "live", "unknown")},
        "price_snapshots": n_snapshots,
        "last_snapshot": last_snapshot,
        "runs": len(visible_runs),
        "predictions": int(visible_runs["predictions"].sum()) if len(visible_runs) else 0,
        "trades": int(visible_runs["trades"].sum()) if len(visible_runs) else 0,
    }


# --- One film ------------------------------------------------------------------------


def strike_words(strike_type: str | None) -> str:
    """Kalshi's strike_type in words: 'greater' -> 'above' (YES needs strictly more)."""
    return {"greater": "above", "greater_or_equal": "at or above"}.get(strike_type or "", "above")


def thresholds(conn: sqlite3.Connection, event: str) -> pd.DataFrame:
    """The film's threshold markets, lowest threshold first."""
    return pd.read_sql_query(
        """
        SELECT ticker, threshold, strike_type, open_at, close_at, settles_at, settled_at,
               result, settlement_value
        FROM markets WHERE event_ticker = ? ORDER BY threshold
        """,
        conn,
        params=(event,),
    )


def price_history(conn: sqlite3.Connection, ticker: str) -> pd.DataFrame:
    """Every price snapshot for one market, oldest first, plus `price`.

    `price` follows market_baseline.price_at(): the bid/ask midpoint when the
    spread is at most MAX_SPREAD, else the last trade price, else empty. That
    is the number the backtest scores the market on.
    """
    df = pd.read_sql_query(
        """
        SELECT ts, yes_bid, yes_ask, last_price, source
        FROM price_snapshots WHERE ticker = ? ORDER BY ts
        """,
        conn,
        params=(ticker,),
    )
    mid = (df["yes_bid"] + df["yes_ask"]) / 2
    tight = (df["yes_ask"] - df["yes_bid"]) <= MAX_SPREAD
    df["price"] = mid.where(tight, df["last_price"])
    return df


def predictions_for(conn: sqlite3.Connection, ticker: str, run_id: str) -> pd.DataFrame:
    """One run's logged forecasts for one market: raw and (if any) calibrated."""
    return pd.read_sql_query(
        """
        SELECT id, as_of, model_version, prob_raw, prob_calibrated, calibrator_version,
               market_yes_bid, market_yes_ask
        FROM predictions WHERE run_id = ? AND ticker = ? ORDER BY as_of
        """,
        conn,
        params=(run_id, ticker),
    )


def trades_for(conn: sqlite3.Connection, run_id: str, ticker: str | None = None) -> pd.DataFrame:
    """One run's filled simulated trades (optionally one market), with P&L once settled.

    `pnl` is payout - cost - fee, and empty while the market is unsettled.
    `realized_at` is when Kalshi posted the result (settled_at), falling back
    to the scheduled time: the moment the trade's money comes back.
    """
    sql = """
        SELECT t.id, t.ticker, m.event_ticker, m.threshold, t.side, t.contracts, t.fill_price,
               t.fee, t.status, t.placed_at, m.result,
               COALESCE(m.settled_at, m.settles_at) AS realized_at
        FROM trades t
        JOIN predictions p ON p.id = t.prediction_id
        JOIN markets m ON m.ticker = t.ticker
        WHERE p.run_id = ? AND t.status IN ('filled', 'partial')
    """
    params: tuple = (run_id,)
    if ticker is not None:
        sql += " AND t.ticker = ?"
        params = (run_id, ticker)
    df = pd.read_sql_query(sql + " ORDER BY t.placed_at, t.id", conn, params=params)
    cost = df["contracts"] * df["fill_price"]
    payout = (df["result"] == df["side"]) * df["contracts"]
    df["pnl"] = (payout - cost - df["fee"]).where(df["result"].notna())
    return df


# --- Runs (backtests and live) ---------------------------------------------------------


def calibration_label(versions: list[str], gated: bool = False) -> str:
    """How a run was calibrated, in words: raw, one frozen calibrator, or cross-validated folds.

    Forward-in-time folds (-fwd) are the honest backtest (#59 review). Older
    leave-one-film-out runs (-lofo-) learned from films that settled later, so
    their label says so. A run that used the safety gate says that too: without
    it, a gated run and its ungated twin would show the same name.
    """
    if gated:
        return calibration_label(versions) + " + safety gate"
    if not versions:
        return "raw (no calibration)"
    method = "isotonic" if "-iso-" in versions[0] else "Platt" if "-platt-" in versions[0] else ""
    base = versions[0].split("-lofo-")[0].split("-fwd")[0]
    n = len(versions)
    if "-fwd" in versions[0]:
        return f"{method} {base} (forward in time, {n} folds)".strip()
    if "-lofo-" in versions[0]:
        return f"{method} {base} (leave-one-film-out, {n} folds: uses later films)".strip()
    return f"{method} {base} (in-sample)".strip()


def runs(conn: sqlite3.Connection, show_test: bool = False) -> pd.DataFrame:
    """Every prediction run: mode, model, calibration, size. Runs touching test films are hidden."""
    split_of_event = {f.event: f.split for f in films(conn, show_test=True).itertuples(index=False)}
    rows = conn.execute(
        """
        SELECT p.run_id, p.run_mode, MIN(p.model_version), COUNT(*),
               GROUP_CONCAT(DISTINCT m.event_ticker), MIN(p.as_of), MAX(p.as_of),
               GROUP_CONCAT(DISTINCT p.calibrator_version), COUNT(p.gate_version),
               (SELECT COUNT(*) FROM trades t JOIN predictions q ON q.id = t.prediction_id
                WHERE q.run_id = p.run_id AND t.status IN ('filled', 'partial'))
        FROM predictions p JOIN markets m ON m.ticker = p.ticker
        GROUP BY p.run_id ORDER BY MIN(p.created_at), p.run_id
        """
    ).fetchall()
    out = []
    for run_id, mode, model, n, events, first, last, cals, n_gated, n_trades in rows:
        events = events.split(",")
        splits = sorted({split_of_event.get(e, "unknown") for e in events})
        if not all(_visible(s, show_test) for s in splits):
            continue
        versions = sorted(cals.split(",")) if cals else []
        out.append(
            {
                "run_id": run_id,
                "mode": mode,
                "model": model,
                "calibration": calibration_label(versions, gated=n_gated > 0),
                "splits": ", ".join(splits),
                "films": len(events),
                "events": sorted(events),
                "predictions": n,
                "trades": n_trades,
                "first_as_of": first,
                "last_as_of": last,
            }
        )
    cols = ["run_id", "mode", "model", "calibration", "splits", "films", "events",
            "predictions", "trades", "first_as_of", "last_as_of"]  # fmt: skip
    return pd.DataFrame(out, columns=cols)


def running_pnl(conn: sqlite3.Connection, run_id: str) -> pd.DataFrame:
    """Cumulative P&L of a run's settled trades, in the order their results came in."""
    df = trades_for(conn, run_id)
    df = df[df["pnl"].notna()].sort_values(["realized_at", "id"]).reset_index(drop=True)
    df["cum_pnl"] = df["pnl"].cumsum()
    df["n_trades"] = range(1, len(df) + 1)
    return df


def backtest_summary(conn: sqlite3.Connection, run_id: str, with_ci: bool = True) -> dict:
    """Brier ours vs market per horizon, P&L and per-film rows, as in the backtest report.

    'ours' is the probability the trader acted on (calibrated if there was one).
    The CI is the report's paired film-level bootstrap for ours - market.
    """
    scored = scored_predictions(conn, run_id)
    per_film = film_rows(conn, run_id, scored)

    brier = []
    horizons = sorted({s.hours_before for s in scored}, reverse=True) + ["all"] if scored else []
    for h in horizons:
        rows = scored if h == "all" else [s for s in scored if s.hours_before == h]
        ours, mkt, y = [r.ours for r in rows], [r.market for r in rows], [r.y for r in rows]
        b_ours, b_mkt = brier_score(ours, y), brier_score(mkt, y)
        lo = hi = None
        if with_ci:
            lo, hi = bootstrap_diff_ci(brier_score, ours, mkt, y, [r.event for r in rows])
        brier.append(
            {
                "before": "all" if h == "all" else f"{h}h",
                "markets": len(rows),
                "films": len({r.event for r in rows}),
                "brier_ours": b_ours,
                "brier_market": b_mkt,
                "diff": b_ours - b_mkt,
                "ci_lo": lo,
                "ci_hi": hi,
            }
        )
    # Money spent comes from every filled trade, open positions included: film_rows()
    # only counts settled trades' cost, which would understate what was spent.
    trades = trades_for(conn, run_id)
    trades["spent"] = trades["contracts"] * trades["fill_price"] + trades["fee"]
    settled = trades["result"].notna()
    spent_by_film = trades.groupby("event_ticker")["spent"].sum()
    film_df = pd.DataFrame([vars(f) for f in per_film])
    if len(film_df):
        film_df["spent"] = film_df["event"].map(spent_by_film).fillna(0.0)
    spent_settled = float(trades.loc[settled, "spent"].sum())
    pnl = sum(f.pnl for f in per_film)
    return {
        "brier": pd.DataFrame(brier),
        "films": film_df,
        "trades": sum(f.trades for f in per_film),
        "open_trades": sum(f.open_trades for f in per_film),
        "fees": float(trades["fee"].sum()),
        "spent": float(trades["spent"].sum()),  # all filled trades, open ones included
        "spent_open": float(trades.loc[~settled, "spent"].sum()),
        "pnl": pnl,  # settled trades only: open ones have no result yet
        # P&L over the money behind it, so open positions don't dilute the return.
        "return_on_spent": pnl / spent_settled if spent_settled else None,
    }


# --- Calibration -------------------------------------------------------------------------


def calibration_points(conn: sqlite3.Connection, run_id: str) -> pd.DataFrame:
    """A run's settled predictions: raw, calibrated, market price at as_of, and outcome.

    Rows with no market price at as_of are dropped, like the backtest report,
    so the three forecasts are scored on exactly the same rows.
    """
    rows = conn.execute(
        """
        SELECT m.event_ticker, p.ticker, p.as_of, p.prob_raw, p.prob_calibrated, m.result
        FROM predictions p JOIN markets m ON m.ticker = p.ticker
        WHERE p.run_id = ? AND m.result IS NOT NULL
        ORDER BY p.as_of, p.ticker
        """,
        (run_id,),
    ).fetchall()
    out = []
    for event, ticker, as_of, raw, cal, result in rows:
        price = price_at(conn, ticker, as_of)
        if price is None:
            continue
        out.append(
            {
                "event": event,
                "ticker": ticker,
                "as_of": as_of,
                "raw": raw,
                "calibrated": cal,
                "market": price[0],
                "y": int(result == "yes"),
            }
        )
    cols = ["event", "ticker", "as_of", "raw", "calibrated", "market", "y"]
    return pd.DataFrame(out, columns=cols)


def reliability(points: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    """Reliability bins for each forecast column present (raw, calibrated, market).

    One row per (forecast, bin): average forecast, how often YES happened, n.
    The calibrated column is skipped when the run has no calibration.
    """
    out = []
    for name in ("raw", "calibrated", "market"):
        if name not in points or points[name].isna().any() or not len(points):
            continue
        for b in calibration_table(points[name], points["y"], n_bins):
            out.append(
                {
                    "forecast": name,
                    "mean_forecast": b.mean_forecast,
                    "frac_yes": b.frac_yes,
                    "n": b.n,
                }
            )
    return pd.DataFrame(out, columns=["forecast", "mean_forecast", "frac_yes", "n"])


def brier_by_forecast(points: pd.DataFrame) -> pd.DataFrame:
    """Brier score of each forecast column on the same rows (lower is better)."""
    out = []
    for name in ("raw", "calibrated", "market"):
        if name in points and len(points) and not points[name].isna().any():
            out.append({"forecast": name, "brier": brier_score(points[name], points["y"])})
    return pd.DataFrame(out, columns=["forecast", "brier"])
