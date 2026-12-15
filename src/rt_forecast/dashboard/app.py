"""Streamlit page for the dashboard. Drawing only: every number comes from queries.py.

Run it with `uv run rt-dashboard` (see rt_forecast/dashboard/__init__.py).
Streamlit reruns this whole file on every click; st.cache_data keeps the
slower queries (backtest scoring) from running again each time.

Colors: each series keeps one color everywhere (market blue, ours orange,
ours calibrated teal). Green and red mean only good and bad for us: money
made or lost, or our forecast better or worse than the market's. A sign or
an arrow always comes with them, so nothing depends on color alone.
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

MARKET, RAW, CALIBRATED = "#257de0", "#f47230", "#00b894"
GOOD, BAD = "#1f9d3a", "#e5484d"  # money made / lost; ours better / worse than market
NEUTRAL, GRID = "#8a8a8a", "rgba(128,128,128,0.25)"  # readable on light and dark themes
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
    return f"-${-x:,.2f}" if x < 0 else f"+${x:,.2f}" if x > 0 else "$0.00"


def colored(text: str, good: bool) -> str:
    """Markdown text in green (good for us) or red (bad for us)."""
    return f":{'green' if good else 'red'}[**{text}**]"


def good_bad(df: pd.DataFrame, higher_is_good=(), lower_is_good=(), formats=None):
    """A Styler that colors signed columns: green when good for us, red when bad.

    higher_is_good: e.g. P&L (positive = made money).
    lower_is_good:  e.g. "ours - market" Brier (positive = we were worse).
    """

    def paint(v, good_if_positive: bool) -> str:
        if pd.isna(v) or v == 0:
            return ""
        good = (v > 0) == good_if_positive
        return f"color: {GOOD if good else BAD}; font-weight: 600"

    styler = df.style
    if higher_is_good:
        styler = styler.map(lambda v: paint(v, True), subset=list(higher_is_good))
    if lower_is_good:
        styler = styler.map(lambda v: paint(v, False), subset=list(lower_is_good))
    return styler.format(formats or {}, na_rep="–")


def how_to_read(text: str) -> None:
    with st.expander("How to read this", icon=":material/help:"):
        st.markdown(text)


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
        help="Each backtest or live run logs its own predictions and trades. "
        "Raw = the model's own probability; calibrated = adjusted to match how often "
        "YES really happened on dev films.",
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
    how_to_read(
        """
Every Kalshi market asks one yes/no question, like *"Will Send Help's Tomatometer be
**above 60**?"*. A YES contract pays \\$1 if it happens. Its price (say \\$0.70) is the
market's **probability** that it happens (70%).

We make our own probability for the same question and compare the two:

- **Brier score** = the average of (probability − what happened)², where what happened is
  1 for YES and 0 for NO. **Lower is better.** 0 is perfect, and always saying 50% scores
  0.25. So 0.255 means our forecast is about as good as a coin flip, and the market's 0.051
  means it is very well informed.
- **P&L** = what the simulated trader would have made (green) or lost (red). It buys
  whenever our probability is enough above (or below) the market's price, pays Kalshi's
  fees, and holds until the result comes in.
- **Runs**: *raw* is the model's own probability. *Calibrated* runs adjust it to how often
  YES really happened. *In-sample* rows were tuned and scored on the same films, so they
  look better than they really are. Trust the *forward in time* rows: each decision is
  scored by a version tuned only on films whose results were already known then.

**The bottom line so far:** our first model only knows the threshold, not the film
(no reviews yet), while the market sees the reviews as they come in. So the market wins
easily, and trading against it loses money. That is the expected result for this
baseline. The pipeline is what matters: later models plug into it, with no look-ahead.
"""
    )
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
            ours, mkt = total["brier_ours"], total["brier_market"]
            we_win = ours < mkt
            pnl = summary["pnl"]
            st.subheader("Headline")
            st.markdown(
                f"On **{int(total['films'])} films**, "
                + (
                    f"our forecast beats the market: Brier {colored(f'{ours:.3f}', True)} "
                    f"vs {mkt:.3f} (lower is better). "
                    if we_win
                    else f"the market beats our forecast: Brier {mkt:.3f} vs our "
                    f"{colored(f'{ours:.3f}', False)} (lower is better). "
                )
                + f"The simulated trader **{'made' if pnl >= 0 else 'lost'}** "
                f"{colored(money(pnl), pnl >= 0)} on **{summary['trades']}** trades "
                f"({runs.set_index('run_id').loc[run_id, 'calibration']})."
            )

        st.subheader("All runs")
        rows = []
        for r in runs.itertuples():
            sm = query("backtest_summary", r.run_id, False)
            b = sm["brier"]
            all_row = b[b["before"] == "all"].iloc[0] if len(b) else None
            rows.append(
                {
                    "Run": r.calibration,
                    "Films": r.films,
                    "Trades": sm["trades"],
                    "P&L": sm["pnl"],
                    "Return on settled spend": sm["return_on_spent"],
                    "Brier ours": None if all_row is None else all_row["brier_ours"],
                    "Brier market": None if all_row is None else all_row["brier_market"],
                    "Ours − market": None if all_row is None else all_row["diff"],
                }
            )
        st.dataframe(
            good_bad(
                pd.DataFrame(rows),
                higher_is_good=("P&L", "Return on settled spend"),
                lower_is_good=("Ours − market",),
                formats={
                    "P&L": money,
                    "Return on settled spend": "{:+.1%}",
                    "Brier ours": "{:.3f}",
                    "Brier market": "{:.3f}",
                    "Ours − market": "{:+.3f}",
                },
            ),
            hide_index=True,
        )
        st.caption(
            "Green = good for us (money made, or our Brier lower than the market's); "
            "red = bad. In-sample calibration is tuned and scored on the same films, so it "
            "flatters itself; trust the forward-in-time rows."
        )

# --- Film ----------------------------------------------------------------------------------

with tab_film:
    how_to_read(
        """
One market at a time: *"Will this film's final Tomatometer be above the threshold?"*

- **Blue line**: the Kalshi price, which is the market's probability of YES over time.
  It moves as reviews come out and usually ends near 1 (YES) or 0 (NO) before settlement.
- **Orange dots**: our probability, made 7 days, 3 days and 24 hours before settlement.
  **Teal diamonds**: the same, after calibration (only in calibrated runs).
  Our current model sees no reviews, so its line stays flat while the market's moves.
- **Triangles**: simulated trades. **▲ = bought YES** (we thought YES was underpriced),
  **▼ = bought NO** (we thought it was overpriced). **Green = that trade made money,
  red = it lost**, gray = not settled yet. A NO is drawn at the YES price it implies.
- **Dashed line**: when Kalshi settled the market, with the result and the final score.

A good forecast is near **1 when the result was YES** and near **0 when it was NO**,
and gets there early. Hover over any point for exact numbers.
"""
    )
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
        if len(trades):
            # Shape = side, color = outcome. A NO bought at 1 - bid is drawn at the bid.
            outcome = trades["pnl"].map(
                lambda v: "open" if pd.isna(v) else "won" if v > 0 else "lost"
            )
            for name, color, label in (("won", GOOD, "Trade made money"),
                                       ("lost", BAD, "Trade lost money"),
                                       ("open", NEUTRAL, "Trade not settled")):  # fmt: skip
                t = trades[outcome == name]
                if not len(t):
                    continue
                is_yes = t["side"] == "yes"
                fig.add_scatter(
                    x=q.to_pacific(t["placed_at"]),
                    y=t["fill_price"].where(is_yes, 1 - t["fill_price"]),
                    mode="markers", name=label,
                    marker=dict(symbol=["triangle-up" if y else "triangle-down" for y in is_yes],
                                size=14, color=color, line=dict(width=1, color="white")),
                    # P&L as text, so an open trade says "unsettled" instead of $0.00.
                    customdata=t[["side", "contracts", "fill_price", "fee"]].assign(
                        pnl=t["pnl"].map(lambda v: "unsettled" if pd.isna(v) else money(v))
                    ),
                    hovertemplate=("buy %{customdata[0]}: %{customdata[1]} @ "
                                   "$%{customdata[2]:.2f} + fee $%{customdata[3]:.2f}"
                                   " → P&L %{customdata[4]}"),
                )  # fmt: skip

        settled = m["settled_at"] or m["settles_at"]
        if settled:
            sx = q.to_pacific(pd.Series([settled])).iloc[0]
            fig.add_shape(
                type="line", x0=sx, x1=sx, y0=0, y1=1, yref="paper",
                line=dict(color=NEUTRAL, dash="dash", width=1),
            )  # fmt: skip
            if m["result"] is not None and not pd.isna(m["result"]):
                score = m["settlement_value"]
                note = f"Settled {m['result'].upper()}" + (
                    f" · final score {score:g}" if pd.notna(score) else ""
                )
            else:
                note = "Scheduled settlement"
            fig.add_annotation(
                x=sx, y=1, yref="paper", text=f"<b>{note}</b>", showarrow=False,
                xanchor="right", yanchor="bottom",
            )  # fmt: skip
        style(fig, "Probability of YES", y_range=[0, 1])
        fig.update_xaxes(title=TIME_AXIS)
        st.plotly_chart(fig, use_container_width=True)

        if pd.notna(m["result"]):
            result = f":blue[**{m['result'].upper()}**]"
        else:
            result = "**not settled yet**"
        st.markdown(
            f"`{ticker}`: YES if the final Tomatometer is {q.strike_words(m['strike_type'])} "
            f"**{m['threshold']:g}**. Result: {result}"
            + (f" (final score **{m['settlement_value']:g}**)." if pd.notna(m["settlement_value"])
               else ".")
        )  # fmt: skip
        st.caption(
            f"Kalshi price = bid/ask midpoint (last trade when the spread is over "
            f"{q.MAX_SPREAD:.0%}). Our forecasts and trades are from the run picked in the sidebar."
        )
        if not len(preds):
            st.info("The selected run has no prediction for this market.")
        if len(trades):
            shown = pd.DataFrame(
                {
                    "Placed (Pacific)": q.to_pacific(trades["placed_at"]).dt.strftime(
                        "%b %d %I:%M %p"
                    ),
                    "Bought": trades["side"].str.upper(),
                    "Contracts": trades["contracts"],
                    "Price": trades["fill_price"],
                    "Fee": trades["fee"],
                    "Result": trades["result"].str.upper(),
                    "P&L": trades["pnl"],
                }
            )
            st.dataframe(
                good_bad(shown, higher_is_good=("P&L",),
                         formats={"Price": "${:.2f}", "Fee": "${:.2f}", "P&L": money}),
                hide_index=True,
            )  # fmt: skip

# --- Backtest ------------------------------------------------------------------------------

with tab_backtest:
    how_to_read(
        """
A **backtest** replays past dev films through the exact code a live run would use. At
7 days, 3 days and 24 hours before each settlement, it only uses what was known then.

- **P&L**: money made (green) or lost (red) on trades whose result is in. The arrow under
  it is that result as a share of the money those settled trades cost. **Spent** counts every
  trade, including open positions that haven't settled yet.
- **Running P&L**: steps up or down each Monday as Kalshi posts that week's results.
  A line that keeps stepping down means the trades keep losing money.
- **Brier by time before settlement**: lower is better. The market's bar shrinks toward
  settlement because reviews come out and the answer becomes clear. Ours stays the same
  because the model sees no reviews.
- **Ours − market**: positive (red) means our forecast was worse. The **90% range** comes
  from re-drawing whole films at random many times. If the whole range is above 0, the
  market is reliably better, not just lucky on a few films.
- **Per film**: the same numbers for each film, so you can see which films lost the most.
"""
    )
    if run_id is None:
        st.info("No runs to show.")
    else:
        summary = query("backtest_summary", run_id, True)
        info = runs.set_index("run_id").loc[run_id]
        st.subheader(f"{info['calibration']} · {info['films']} {info['splits']} films")
        c = st.columns([1, 1, 1, 1.5])  # the last one holds two numbers
        c[0].metric("Simulated trades", summary["trades"], help="filled or partial")
        r = summary["return_on_spent"]
        c[1].metric(
            "P&L",
            money(summary["pnl"]),
            delta=None if r is None else f"{r:+.1%} of settled spend",
        )
        c[2].metric(
            "Spent (incl. fees)",
            f"${summary['spent']:,.2f}",
            help="Every filled trade, open positions included"
            + (f" (${summary['spent_open']:,.2f} still open)." if summary["spent_open"] else "."),
        )
        brier = summary["brier"]
        if len(brier):
            total = brier[brier["before"] == "all"].iloc[0]
            c[3].metric(
                "Brier ours vs market",
                f"{total['brier_ours']:.3f} vs {total['brier_market']:.3f}",
                delta=f"{total['diff']:+.3f} (ours − market)",
                delta_color="inverse",  # a positive difference is bad for us: red
                help="Lower is better. Red arrow up = ours is worse than the market's.",
            )

        pnl = query("running_pnl", run_id)
        if len(pnl):
            final = pnl["cum_pnl"].iloc[-1]
            fig = go.Figure()
            fig.add_scatter(
                x=q.to_pacific(pnl["realized_at"]), y=pnl["cum_pnl"], mode="lines",
                line=dict(color=GOOD if final >= 0 else BAD, width=2.5, shape="hv"),
                name="Running P&L", customdata=pnl[["n_trades"]],
                hovertemplate="$%{y:,.2f} after %{customdata[0]} settled trades",
            )  # fmt: skip
            fig.add_hline(y=0, line=dict(color=NEUTRAL, width=1, dash="dot"))
            style(fig, "Cumulative P&L", height=340)
            fig.update_yaxes(tickformat="$,.0f")
            fig.update_xaxes(title=TIME_AXIS + ", when each result was posted")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No settled simulated trades in this run.")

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
            table = pd.DataFrame(
                {
                    "Before settlement": brier["before"],
                    "Markets": brier["markets"],
                    "Brier ours": brier["brier_ours"],
                    "Brier market": brier["brier_market"],
                    "Ours − market": brier["diff"],
                    "90% range": [
                        f"{lo:+.3f} to {hi:+.3f}"
                        for lo, hi in zip(brier["ci_lo"], brier["ci_hi"], strict=True)
                    ],
                }
            )
            c2.dataframe(
                good_bad(table, lower_is_good=("Ours − market",),
                         formats={"Brier ours": "{:.3f}", "Brier market": "{:.3f}",
                                  "Ours − market": "{:+.3f}"}),
                hide_index=True,
            )  # fmt: skip
            c2.caption(
                "Red = our forecast was worse than the market's. 90% range from re-drawing "
                "whole films (paired bootstrap): entirely above 0 = the market is reliably better."
            )

        per_film = summary["films"]
        if len(per_film):
            st.markdown("**Per film** (worst P&L first)")
            titles = query("films", SHOW_TEST).set_index("event")["title"]
            table = pd.DataFrame(
                {
                    "Film": per_film["event"].map(titles),
                    "Event": per_film["event"],
                    "Forecasts": per_film["predictions"],
                    "Trades": per_film["trades"],
                    "Spent": per_film["spent"],
                    "P&L": per_film["pnl"],
                    "Brier ours": per_film["brier_ours"],
                    "Brier market": per_film["brier_market"],
                    "Ours − market": per_film["brier_ours"] - per_film["brier_market"],
                }
            ).sort_values("P&L")
            st.dataframe(
                good_bad(table, higher_is_good=("P&L",), lower_is_good=("Ours − market",),
                         formats={"Spent": "${:,.2f}", "P&L": money, "Brier ours": "{:.3f}",
                                  "Brier market": "{:.3f}", "Ours − market": "{:+.3f}"}),
                hide_index=True,
            )  # fmt: skip

# --- Calibration ---------------------------------------------------------------------------

with tab_cal:
    how_to_read(
        """
**Calibration** asks: *when we say 70%, does YES happen about 70% of the time?*

Forecasts are grouped by probability (0–10%, 10–20%, ...). Each dot is one group:

- **Across**: the average probability we gave in that group.
- **Up**: how often those markets really settled YES.
- **Dot size**: how many forecasts are in the group (small dots are noisy).

Dots **on the dashed diagonal** = well calibrated. **Below** it = overconfident
(we said 70%, it happened 45%). **Above** it = underconfident.

The **blue (market)** dots sit close to the diagonal: Kalshi prices are well calibrated.
Ours wander around the middle, because the model doesn't know which film is which.
Calibration can move our dots toward the diagonal, but it can't add knowledge, so the
Brier score doesn't improve out of sample. For the honest curve, pick a
**forward in time** run in the sidebar. Its teal line jumps around because 20 films
is a small sample.
"""
    )
    if run_id is None:
        st.info("No runs to show.")
    else:
        points = query("calibration_points", run_id)
        if not len(points):
            st.info("This run has no settled predictions with a market price yet.")
        else:
            n_bins = st.slider("Groups (bins)", 5, 20, 10)
            rel = q.reliability(points, n_bins)
            fig = go.Figure()
            fig.add_scatter(
                x=[0, 1], y=[0, 1], mode="lines", name="Perfectly calibrated",
                line=dict(color=NEUTRAL, dash="dash", width=1), hoverinfo="skip",
            )  # fmt: skip
            colors = {"raw": RAW, "calibrated": CALIBRATED, "market": MARKET}
            names = {"raw": "Ours, raw", "calibrated": "Ours, calibrated", "market": "Kalshi price"}
            for name, g in rel.groupby("forecast", sort=False):
                fig.add_scatter(
                    x=g["mean_forecast"], y=g["frac_yes"], mode="lines+markers", name=names[name],
                    line=dict(color=colors[name], width=2),
                    marker=dict(size=8 + 16 * g["n"] / g["n"].max(), color=colors[name],
                                line=dict(width=1, color="white")),
                    customdata=g[["n"]],
                    hovertemplate="said %{x:.0%} → YES happened %{y:.0%} (n=%{customdata[0]})",
                )  # fmt: skip
            style(fig, "How often it settled YES", y_range=[0, 1], height=520)
            fig.update_xaxes(title="Forecast probability (group average)", range=[0, 1])
            fig.update_yaxes(tickformat=".0%")
            fig.update_xaxes(tickformat=".0%")
            fig.update_layout(hovermode="closest")
            c1, c2 = st.columns([3, 2])
            c1.plotly_chart(fig, use_container_width=True)
            c2.markdown(f"**{runs.set_index('run_id').loc[run_id, 'calibration']}**")
            scores = q.brier_by_forecast(points).rename(
                columns={"forecast": "Forecast", "brier": "Brier"}
            )
            market = scores.loc[scores["Forecast"] == "market", "Brier"]
            if len(market):
                scores["vs market"] = scores["Brier"] - market.iloc[0]
            c2.dataframe(
                good_bad(scores, lower_is_good=("vs market",) if len(market) else (),
                         formats={"Brier": "{:.3f}", "vs market": "{:+.3f}"}),
                hide_index=True,
            )  # fmt: skip
            c2.caption(
                f"{len(points)} settled forecasts on {points['event'].nunique()} films. "
                "Lower Brier is better; red = worse than the market."
            )
