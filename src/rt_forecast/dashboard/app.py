"""Streamlit page for the dashboard. Drawing only: every number comes from queries.py.

Run it with `uv run rt-dashboard` (see rt_forecast/dashboard/__init__.py).
Streamlit reruns this whole file on every click; st.cache_data keeps the
slower queries (backtest scoring) from running again each time.
"""

from __future__ import annotations

import sys
from contextlib import closing

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from rt_forecast.dashboard import parse_args
from rt_forecast.dashboard import queries as q
from rt_forecast.db.db import default_db_path, load_settings

# Fixed colors per series (never by rank), so "market" is the same blue everywhere.
MARKET, RAW, CALIBRATED = "#257de0", "#f47230", "#00b894"
INK, GRID = "#666666", "rgba(128,128,128,0.25)"
TIME_AXIS = "Time (Pacific)"

# --- Setup -----------------------------------------------------------------------------

args = parse_args(sys.argv[1:])  # what follows `--` in `streamlit run app.py -- ...`
load_settings()
DB = str(args.db or default_db_path())
SHOW_TEST = args.show_test

st.set_page_config(page_title="rt-forecast dashboard", layout="wide")


@st.cache_data(ttl=300, show_spinner="Reading the database...")
def _cached(db: str, name: str, *params):
    # db is part of the cache key, so two databases never share cached answers.
    with closing(q.connect_readonly(db)) as conn:
        return getattr(q, name)(conn, *params)


def query(name: str, *params):
    """Call queries.<name>(conn, *params) on a fresh read-only connection, cached for 5 min."""
    return _cached(DB, name, *params)


def style(fig: go.Figure, y_title: str, y_range=None, height: int = 420) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(title=y_title, gridcolor=GRID, range=y_range, zeroline=False)
    return fig


def money(x: float) -> str:
    return f"-${-x:,.2f}" if x < 0 else f"${x:,.2f}"


try:
    overview = query("overview", SHOW_TEST)
except Exception as exc:  # missing file, not a database, schema too old, ...
    st.error(f"Could not open {DB} read-only: {exc}")
    st.stop()

runs = query("runs", SHOW_TEST)

# --- Sidebar: one run, used by every view --------------------------------------------------

st.sidebar.title("rt-forecast")
st.sidebar.caption(f"Database (read-only): `{DB}`")
if SHOW_TEST:
    st.sidebar.warning("Test split visible (--show-test). The test set is scored once.")
else:
    st.sidebar.caption("Test-split films and runs are hidden.")

run_id = None
if len(runs):
    labels = dict(zip(runs["run_id"], runs["calibration"], strict=True))
    run_id = st.sidebar.radio(
        "Run (predictions + simulated trades)",
        list(labels),
        format_func=labels.get,
        help="Each backtest or live run logs its own predictions and trades.",
    )
    picked = runs.set_index("run_id").loc[run_id]
    st.sidebar.caption(
        f"{picked['mode']} · model `{picked['model']}` · {picked['films']} {picked['splits']} "
        f"films\n\n`{run_id}`"
    )
else:
    st.sidebar.info("No prediction runs yet (run `uv run rt-backtest`).")

tab_overview, tab_film, tab_backtest, tab_cal = st.tabs(
    ["Overview", "Film", "Backtest", "Calibration"]
)

# --- Overview ------------------------------------------------------------------------------

with tab_overview:
    st.header("Rotten Tomatoes forecasts vs Kalshi prices")
    st.caption("Simulation only: Kalshi is a read-only data source; no real orders exist.")
    s = overview["splits"]
    cols = st.columns(6)
    cols[0].metric("Markets collected", f"{overview['markets']:,}")
    cols[1].metric("Films (Kalshi events)", overview["films"])
    cols[2].metric("Films linked", overview["films_linked"], help="markets.film_id set")
    cols[3].metric("Dev films", s["dev"])
    cols[4].metric("Test films", s["test"], help="count only; results stay hidden")
    cols[5].metric("Live films", s["live"])
    st.caption(
        f"Train {s['train']} · dev {s['dev']} · test {s['test']} · live {s['live']}"
        + (f" · no date {s['unknown']}" if s["unknown"] else "")
        + f" · {overview['price_snapshots']:,} price snapshots"
    )

    if run_id is not None:
        summary = query("backtest_summary", run_id, False)
        brier = summary["brier"]
        if len(brier):
            total = brier[brier["before"] == "all"].iloc[0]
            st.subheader("Headline")
            st.markdown(
                f"On **{int(total['films'])} films**, the market's Brier score "
                f"(**{total['brier_market']:.3f}**) beats our forecast's "
                f"(**{total['brier_ours']:.3f}**, lower is better), and the simulated trader "
                f"made **{money(summary['pnl'])}** on **{summary['trades']}** trades "
                f"({runs.set_index('run_id').loc[run_id, 'calibration']})."
                if total["brier_market"] < total["brier_ours"]
                else f"On **{int(total['films'])} films**, our Brier score "
                f"(**{total['brier_ours']:.3f}**) beats the market's "
                f"(**{total['brier_market']:.3f}**); simulated P&L **{money(summary['pnl'])}** "
                f"on **{summary['trades']}** trades."
            )

        st.subheader("All runs")
        rows = []
        for r in runs.itertuples():
            sm = query("backtest_summary", r.run_id, False)
            b = sm["brier"]
            all_row = b[b["before"] == "all"].iloc[0] if len(b) else None
            rows.append(
                {
                    "calibration": r.calibration,
                    "mode": r.mode,
                    "films": r.films,
                    "trades": sm["trades"],
                    "P&L": sm["pnl"],
                    "return on spent": sm["return_on_spent"],
                    "Brier ours": None if all_row is None else all_row["brier_ours"],
                    "Brier market": None if all_row is None else all_row["brier_market"],
                }
            )
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            column_config={
                "P&L": st.column_config.NumberColumn(format="dollar"),
                "return on spent": st.column_config.NumberColumn(format="percent"),
                "Brier ours": st.column_config.NumberColumn(format="%.3f"),
                "Brier market": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        st.caption(
            "In-sample calibration is fit and scored on the same films, so it flatters itself; "
            "trust the leave-one-film-out rows."
        )

# --- Film ----------------------------------------------------------------------------------

with tab_film:
    films = query("films", SHOW_TEST)
    if not len(films):
        st.info("No Kalshi markets in the database yet (run the collector or backfill).")
    else:
        by_event = films.set_index("event")
        # Start on the first film the selected run forecast, so the chart has our line on it.
        in_run = runs.set_index("run_id").loc[run_id, "events"] if run_id else []
        first = next((i for i, e in enumerate(films["event"]) if e in in_run), 0)
        c1, c2 = st.columns([2, 1])
        event = c1.selectbox(
            "Film",
            films["event"],
            index=first,
            format_func=lambda e: f"{by_event.loc[e, 'title']} ({e}, {by_event.loc[e, 'split']})",
        )
        markets = query("thresholds", event)
        # Start on the first threshold the run traded, so the trade markers show.
        traded = set(query("trades_for", run_id)["ticker"]) if run_id else set()
        first = next((i for i, t in enumerate(markets["ticker"]) if t in traded), 0)
        ticker = c2.selectbox(
            "Threshold",
            markets["ticker"],
            index=first,
            format_func=lambda t: f"Above {markets.set_index('ticker').loc[t, 'threshold']:g}",
        )
        m = markets.set_index("ticker").loc[ticker]

        prices = query("price_history", ticker)
        preds = query("predictions_for", ticker, run_id) if run_id else pd.DataFrame()
        trades = query("trades_for", run_id, ticker) if run_id else pd.DataFrame()

        fig = go.Figure()
        if len(prices):
            fig.add_scatter(
                x=q.to_pacific(prices["ts"]), y=prices["price"], name="Kalshi price (YES)",
                line=dict(color=MARKET, width=2), connectgaps=False,
                hovertemplate="%{y:.2f}",
            )  # fmt: skip
        if len(preds):
            x = q.to_pacific(preds["as_of"])
            fig.add_scatter(
                x=x, y=preds["prob_raw"], name="Ours, raw", mode="lines+markers",
                line=dict(color=RAW, width=2), marker=dict(size=9), hovertemplate="%{y:.2f}",
            )  # fmt: skip
            if preds["prob_calibrated"].notna().any():
                fig.add_scatter(
                    x=x, y=preds["prob_calibrated"], name="Ours, calibrated",
                    mode="lines+markers", line=dict(color=CALIBRATED, width=2),
                    marker=dict(size=9, symbol="diamond"), hovertemplate="%{y:.2f}",
                )  # fmt: skip
        for side, symbol, label in (("yes", "triangle-up", "YES"), ("no", "triangle-down", "NO")):
            t = trades[trades["side"] == side] if len(trades) else trades
            if len(t):
                # Plot every trade on the YES price scale: a NO bought at 1 - bid sits at the bid.
                y = t["fill_price"] if side == "yes" else 1 - t["fill_price"]
                fig.add_scatter(
                    x=q.to_pacific(t["placed_at"]), y=y, mode="markers",
                    name=f"Sim trade: buy {label}",
                    marker=dict(symbol=symbol, size=13, color=INK,
                                line=dict(width=2, color="white")),
                    customdata=t[["contracts", "fill_price", "fee"]],
                    hovertemplate=(f"buy {label}: %{{customdata[0]}} @ %{{customdata[1]:.2f}}"
                                   " + fee $%{customdata[2]:.2f}"),
                )  # fmt: skip

        settled = m["settled_at"] or m["settles_at"]
        if settled:
            sx = q.to_pacific(pd.Series([settled])).iloc[0]
            fig.add_shape(
                type="line", x0=sx, x1=sx, y0=0, y1=1, yref="paper",
                line=dict(color=INK, dash="dash", width=1),
            )  # fmt: skip
            if m["result"] is not None and not pd.isna(m["result"]):
                score = m["settlement_value"]
                note = f"Settled {m['result'].upper()}" + (
                    f" · final score {score:g}" if pd.notna(score) else ""
                )
            else:
                note = "Scheduled settlement"
            fig.add_annotation(
                x=sx, y=1, yref="paper", text=note, showarrow=False, xanchor="right",
                yanchor="bottom", font=dict(color=INK),
            )  # fmt: skip
        style(fig, "Probability of YES", y_range=[0, 1])
        fig.update_xaxes(title=TIME_AXIS)
        st.plotly_chart(fig, use_container_width=True)

        result = m["result"] if pd.notna(m["result"]) else "not settled"
        st.caption(
            f"`{ticker}`: YES if the final Tomatometer is {q.strike_words(m['strike_type'])} "
            f"{m['threshold']:g}. Result: **{result}**. Kalshi price = bid/ask midpoint "
            f"(last trade when the spread is over {q.MAX_SPREAD:.0%}). "
            "Our forecasts are from the run picked in the sidebar."
        )
        if not len(preds):
            st.info("The selected run has no prediction for this market.")
        if len(trades):
            shown = trades.assign(placed_at=q.to_pacific(trades["placed_at"]))
            st.dataframe(
                shown[["placed_at", "side", "contracts", "fill_price", "fee", "result", "pnl"]],
                hide_index=True,
            )

# --- Backtest ------------------------------------------------------------------------------

with tab_backtest:
    if run_id is None:
        st.info("No runs to show.")
    else:
        summary = query("backtest_summary", run_id, True)
        info = runs.set_index("run_id").loc[run_id]
        st.subheader(f"{info['calibration']} · {info['films']} {info['splits']} films")
        c = st.columns(4)
        c[0].metric("Simulated trades", summary["trades"], help="filled or partial")
        c[1].metric("P&L", money(summary["pnl"]))
        c[2].metric("Spent (incl. fees)", money(summary["spent"]))
        r = summary["return_on_spent"]
        c[3].metric("Return on spent", "-" if r is None else f"{r:+.1%}")

        pnl = query("running_pnl", run_id)
        if len(pnl):
            fig = go.Figure()
            fig.add_scatter(
                x=q.to_pacific(pnl["realized_at"]), y=pnl["cum_pnl"], mode="lines",
                line=dict(color=MARKET, width=2, shape="hv"), name="Running P&L",
                customdata=pnl[["n_trades"]],
                hovertemplate="$%{y:,.2f} after %{customdata[0]} settled trades",
            )  # fmt: skip
            fig.add_hline(y=0, line=dict(color=INK, width=1))
            style(fig, "Cumulative P&L", height=340)
            fig.update_yaxes(tickformat="$,.0f")
            fig.update_xaxes(title=TIME_AXIS + ", when each result was posted")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No settled simulated trades in this run.")

        brier = summary["brier"]
        if len(brier):
            st.markdown("**Brier score by time before settlement** (lower is better)")
            fig = go.Figure()
            fig.add_bar(x=brier["before"], y=brier["brier_ours"], name="Ours",
                        marker_color=RAW, hovertemplate="%{y:.3f}")  # fmt: skip
            fig.add_bar(x=brier["before"], y=brier["brier_market"], name="Market",
                        marker_color=MARKET, hovertemplate="%{y:.3f}")  # fmt: skip
            style(fig, "Brier score", height=300)
            fig.update_layout(bargap=0.35, bargroupgap=0.08, hovermode="x")
            c1, c2 = st.columns([2, 3])
            c1.plotly_chart(fig, use_container_width=True)
            c2.dataframe(
                brier.drop(columns="films"),
                hide_index=True,
                column_config={
                    k: st.column_config.NumberColumn(format="%.3f")
                    for k in ("brier_ours", "brier_market", "diff", "ci_lo", "ci_hi")
                },
            )
            c2.caption("diff = ours - market; 90% CI from a paired film-level bootstrap.")

        per_film = summary["films"]
        if len(per_film):
            st.markdown("**Per film**")
            titles = query("films", SHOW_TEST).set_index("event")["title"]
            per_film = per_film.assign(title=per_film["event"].map(titles))
            st.dataframe(
                per_film[["title", "event", "predictions", "scored", "trades", "open_trades",
                          "cost", "fees", "pnl", "brier_ours", "brier_market"]],
                hide_index=True,
                column_config={
                    k: st.column_config.NumberColumn(format="%.2f") for k in ("cost", "fees", "pnl")
                }
                | {k: st.column_config.NumberColumn(format="%.3f")
                   for k in ("brier_ours", "brier_market")},
            )  # fmt: skip

# --- Calibration ---------------------------------------------------------------------------

with tab_cal:
    if run_id is None:
        st.info("No runs to show.")
    else:
        points = query("calibration_points", run_id)
        if not len(points):
            st.info("This run has no settled predictions with a market price yet.")
        else:
            n_bins = st.slider("Bins", 5, 20, 10)
            rel = q.reliability(points, n_bins)
            fig = go.Figure()
            fig.add_scatter(
                x=[0, 1], y=[0, 1], mode="lines", name="Perfectly calibrated",
                line=dict(color=INK, dash="dash", width=1), hoverinfo="skip",
            )  # fmt: skip
            colors = {"raw": RAW, "calibrated": CALIBRATED, "market": MARKET}
            names = {"raw": "Ours, raw", "calibrated": "Ours, calibrated", "market": "Kalshi price"}
            for name, g in rel.groupby("forecast", sort=False):
                fig.add_scatter(
                    x=g["mean_forecast"], y=g["frac_yes"], mode="lines+markers", name=names[name],
                    line=dict(color=colors[name], width=2),
                    marker=dict(size=8 + 16 * g["n"] / g["n"].max(), color=colors[name],
                                line=dict(width=2, color="white")),
                    customdata=g[["n"]],
                    hovertemplate="forecast %{x:.2f} → YES %{y:.0%} (n=%{customdata[0]})",
                )  # fmt: skip
            style(fig, "Fraction that settled YES", y_range=[0, 1], height=520)
            fig.update_xaxes(title="Forecast probability (bin average)", range=[0, 1])
            fig.update_layout(hovermode="closest")
            c1, c2 = st.columns([3, 2])
            c1.plotly_chart(fig, use_container_width=True)
            c2.markdown(f"**{runs.set_index('run_id').loc[run_id, 'calibration']}**")
            c2.dataframe(
                q.brier_by_forecast(points),
                hide_index=True,
                column_config={"brier": st.column_config.NumberColumn(format="%.3f")},
            )
            c2.caption(
                f"{len(points)} settled predictions on {points['event'].nunique()} films. "
                "Marker size = forecasts in the bin. Above the diagonal: YES happened more "
                "often than forecast. Pick a leave-one-film-out run in the sidebar for the "
                "honest (out-of-sample) calibrated curve."
            )
            c2.dataframe(rel, hide_index=True)
