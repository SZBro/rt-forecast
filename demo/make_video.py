"""Make the 60-120 second demo video, start to finish, from code.

    uv run --group demo python demo/make_video.py            # writes demo/rt-forecast-demo.mp4
    uv run --group demo python demo/make_video.py --stills   # one picture per scene, to check looks

Needs Google Chrome, ffmpeg and ffprobe installed, and the project database
(--db, $RT_DB_PATH or data/rt.db) with the one-time test run (#44) in it.

How it works:
1. Copies the database to a temporary folder and keeps only the two test-set
   runs there, so the dashboard shows just those. The real file is only read.
2. Starts the real Streamlit dashboard on that copy, and opens cards.html for
   the drawn scenes. Every number on screen is read from the database.
3. Sets up each frame, then takes a picture of it. Nothing is recorded in real
   time, so there are no loading spinners and the length is exact.
4. ffmpeg joins the frames and burns the captions into a strip below the
   picture. ffprobe then checks the length; outside 60-120 s is an error.
"""

# Captions read best on one line each.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from playwright.sync_api import Page, sync_playwright

from rt_forecast.dashboard import APP
from rt_forecast.dashboard import queries as q
from rt_forecast.db.db import default_db_path, load_settings

HERE = Path(__file__).parent
FPS = 30
VIEW = {"width": 1280, "height": 624}  # x1.5 = 1920x936; the caption strip fills the rest of 1080
SCALE = 1.5
MIN_S, MAX_S = 60, 120  # the assignment's limits
PORT = 8610

_MODEL = "final-test-prior-only-v2-n150-sd75-nearest-sims20000-seed0"
GATED = f"{_MODEL}+gate-v1-31307a3a-49cdd58a"
UNGATED = f"{_MODEL}-3b152ad1"
TICKER = "KXRT-HOWT-50"  # Kalshi and our model start close together here, then the price falls
CHART_DAYS = 14


@dataclass
class Scene:
    name: str
    seconds: float
    captions: list[tuple[float, str]]  # (start within the scene, text); lasts until the next one
    setup: Callable[[], None]
    frame: Callable[[float], None]


# --- Data ----------------------------------------------------------------------------------


def trimmed_copy(src: Path, dest: Path) -> None:
    """Copy the database and drop every run but the two test-set ones, in the copy only."""
    with closing(q.connect_readonly(src)) as a, closing(sqlite3.connect(dest)) as b:
        a.backup(b)
        keep = (GATED, UNGATED)
        b.execute(
            "DELETE FROM trades WHERE prediction_id IN "
            "(SELECT id FROM predictions WHERE run_id NOT IN (?, ?))",
            keep,
        )
        b.execute("DELETE FROM predictions WHERE run_id NOT IN (?, ?)", keep)
        found = b.execute("SELECT COUNT(DISTINCT run_id) FROM predictions").fetchone()[0]
        b.commit()
    if found != 2:
        raise SystemExit(f"{src} does not hold both test-set runs; run rt-test-eval first")


def seconds(ts: str) -> float:
    return pd.Timestamp(ts).timestamp()


def money(x: float) -> str:
    return f"−${-x:,.2f}" if x < 0 else f"${x:,.2f}"


def card_data(db: Path) -> dict:
    """Every number the drawn scenes show."""
    with closing(q.connect_readonly(db)) as conn:
        event, threshold, score, settles_at = conn.execute(
            "SELECT event_ticker, threshold, settlement_value, settles_at "
            "FROM markets WHERE ticker = ?",
            (TICKER,),
        ).fetchone()
        prices = q.price_history(conn, TICKER).dropna(subset=["price"])
        ours = q.predictions_for(conn, TICKER, UNGATED)
        totals = q.overview(conn, show_test=True)
        gated = q.backtest_summary(conn, GATED, with_ci=False)
        ungated = q.backtest_summary(conn, UNGATED, with_ci=False)
        film = q.films(conn, show_test=True).set_index("event").loc[event, "title"]
    t1 = seconds(settles_at)
    t0 = t1 - CHART_DAYS * 86400
    window = [(seconds(r.ts), float(r.price)) for r in prices.itertuples()]
    window = [(s, p) for s, p in window if t0 <= s <= t1]
    days = pd.date_range(
        pd.Timestamp(t0, unit="s", tz="UTC").ceil("D"), periods=CHART_DAYS // 3 + 1, freq="3D"
    )
    total = ungated["brier"].set_index("before").loc["all"]
    first = window[0][1]
    return {
        "film": film,
        "threshold": f"{threshold:g}?",
        "threshold_n": f"{threshold:g}",
        "score": f"{score:g}",
        "price": f"{first * 100:.0f}¢",
        "pct": f"{first:.0%}",
        "snapshots": f"{totals['price_snapshots']:,}",
        "markets": f"{totals['markets']:,}",
        "films": totals["films"],
        "n_films": int(total["films"]),
        "brier_ours": f"{total['brier_ours']:.3f}",
        "brier_market": f"{total['brier_market']:.3f}",
        "pnl_open": money(ungated["pnl"]),
        "pnl_gated": money(gated["pnl"]),
        "loss": f"${-ungated['pnl']:,.0f}",
        "trades": ungated["trades"],
        "blocked": int(gated["films"]["predictions"].sum()),
        "chart": {
            "prices": window,
            "ours": [(seconds(r.as_of), float(r.prob_raw)) for r in ours.itertuples()],
            "t0": t0,
            "t1": t1,
            "ticks": [(d.timestamp(), f"{d:%b} {d.day}") for d in days if d.timestamp() < t1],
            "settle_label": f"settled {pd.Timestamp(settles_at):%b %d}",
        },
    }


# --- Dashboard scenes ------------------------------------------------------------------------

CURSOR_JS = """() => {
  if (document.getElementById('demo-cursor')) return;
  const c = document.createElement('div');
  c.id = 'demo-cursor';
  c.style.cssText = 'position:fixed;left:0;top:0;z-index:2147483647;pointer-events:none';
  c.innerHTML = `<div id="demo-ring" style="position:absolute;left:-22px;top:-22px;width:44px;
    height:44px;border-radius:50%;border:4px solid #f47230;opacity:0"></div>
    <svg width="30" height="36" viewBox="0 0 20 24"><path d="M1 1v18l5-4 3 7 3-1-3-7h7z"
    fill="#fff" stroke="#111" stroke-width="1.4"/></svg>`;
  document.body.appendChild(c);
}"""


class Dashboard:
    """Drives the real app. Clicks wait for Streamlit to finish before the next frame."""

    def __init__(self, page: Page):
        self.page = page
        self.pos = (1235.0, 400.0)
        self.clicked: set[str] = set()

    def settle(self) -> None:
        self.page.wait_for_timeout(400)
        self.page.wait_for_function(
            "() => !document.querySelector('[data-testid=\"stStatusWidget\"]')"
            " && !document.querySelector('[data-stale=\"true\"]')",
            timeout=60_000,
        )
        self.page.wait_for_timeout(900)  # plotly draws just after Streamlit reports done
        self.page.mouse.move(VIEW["width"] - 8, VIEW["height"] - 8)  # no hover buttons on charts
        self.page.evaluate(CURSOR_JS)

    def pick_run(self, gated: bool) -> None:
        self.run_option(gated).click()
        self.settle()

    def run_option(self, gated: bool):
        radios = self.page.locator('[data-testid="stSidebar"] [data-testid="stRadio"] label')
        return (
            radios.filter(has_text="safety gate")
            if gated
            else radios.filter(has_text="raw", has_not_text="safety gate")
        )

    def tab(self, name: str):
        return self.page.get_by_role("tab", name=name)

    def choose(self, label: str, text: str) -> None:
        box = self.page.get_by_role("combobox", name=label)
        box.click()
        box.fill(text)
        self.page.get_by_role("option").first.click()
        self.settle()

    def scroll(self, y: float) -> None:
        self.page.evaluate(
            "y => document.querySelector('[data-testid=\"stMain\"]').scrollTo(0, y)", y
        )

    def cursor(self, x: float, y: float, ring: float = 0.0) -> None:
        """ring: 0 = none, then 0..1 as the click ripple grows and fades."""
        self.page.evaluate(
            """([x, y, r]) => {
              document.getElementById('demo-cursor').style.transform = `translate(${x}px,${y}px)`;
              const g = document.getElementById('demo-ring').style;
              g.opacity = r > 0 && r < 1 ? 1 - r : 0; g.transform = `scale(${0.4 + r})`;
            }""",
            [x, y, ring],
        )

    def move_and_click(self, t: float, start: float, target, key: str) -> None:
        """Glide to the target for 1 s from `start`, click once, then show a ripple."""
        box = target.bounding_box() if key not in self.clicked else None
        if box:
            self.goal = (box["x"] + min(box["width"] / 2, 90), box["y"] + box["height"] / 2)
        k = smooth((t - start) / 1.0)
        x = self.pos[0] + (self.goal[0] - self.pos[0]) * k
        y = self.pos[1] + (self.goal[1] - self.pos[1]) * k
        if k >= 1 and key not in self.clicked:
            self.clicked.add(key)
            target.click()
            self.settle()
        self.cursor(x, y, (t - start - 1.0) / 0.5)


def smooth(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def start_dashboard(folder: Path) -> subprocess.Popen:
    env = os.environ | {
        "STREAMLIT_SERVER_HEADLESS": "true",
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
        "STREAMLIT_CLIENT_TOOLBAR_MODE": "viewer",
        "STREAMLIT_SERVER_FILE_WATCHER_TYPE": "none",
        "STREAMLIT_THEME_BASE": "dark",  # and the same background as cards.html
        "STREAMLIT_THEME_BACKGROUND_COLOR": "#0e1117",
        "STREAMLIT_THEME_SECONDARY_BACKGROUND_COLOR": "#1a1f2a",
    }
    # Run from the temp folder with a bare file name: the app shows the path on screen.
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP), "--server.port", str(PORT),
           "--server.address", "127.0.0.1", "--", "--db", "rt.db", "--show-test"]  # fmt: skip
    proc = subprocess.Popen(
        cmd, cwd=folder, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    for _ in range(60):
        if proc.poll() is not None:
            raise SystemExit(f"the dashboard stopped at start-up (is port {PORT} in use?)")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/_stcore/health", timeout=1).close()
            return proc
        except OSError:
            time.sleep(0.5)
    proc.terminate()
    raise SystemExit("the dashboard did not start")


# --- The storyboard ----------------------------------------------------------------------------


def storyboard(cards: Page, app: Page, d: dict) -> list[tuple[Page, Scene]]:
    dash = Dashboard(app)

    def card(name: str, secs: float, captions: list[tuple[float, str]]) -> tuple[Page, Scene]:
        return cards, Scene(
            name, secs, captions,
            setup=lambda: cards.evaluate("n => show(n)", name),
            frame=lambda t: cards.evaluate("t => at(t)", t),
        )  # fmt: skip

    def film_setup() -> None:
        dash.settle()
        dash.pick_run(gated=False)
        dash.tab("Film").click()
        dash.choose("Film", d["film"])
        dash.choose("Threshold", f"Above {d['threshold_n']}")
        dash.scroll(120)

    def film_frame(t: float) -> None:
        dash.scroll(120 + 360 * smooth((t - 2.6) / 1.4) - 480 * smooth((t - 6.0) / 0.8))
        dash.cursor(*dash.pos)

    def backtest_frame(t: float) -> None:
        if t < 2.5:
            dash.move_and_click(t, 0.3, dash.tab("Backtest"), "backtest")
        else:
            dash.cursor(*dash.goal)
            dash.scroll(130 * smooth((t - 3.5) / 2.0))

    def gate_setup() -> None:
        dash.scroll(0)
        dash.pos = dash.goal

    def gate_frame(t: float) -> None:
        dash.move_and_click(t, 2.0, dash.run_option(gated=True), "gated")

    return [
        card("title", 6, [(0.3, "Our question: can our own forecast beat the crowd's odds on Rotten Tomatoes scores?")]),
        card("question", 12, [
            (0.2, "Kalshi runs markets on a film's score. Each price works like the crowd's probability."),
            (6.2, "To beat the market, our probability has to be more accurate than the price."),
        ]),
        card("pipeline", 11, [
            (0.2, "We built the whole pipeline: collect data, forecast, check the forecast, then simulate trades."),
            (6.0, "Backtests replay history using only what was known at each moment."),
        ]),
        card("chart", 14, [
            (0.2, "Two weeks out, Kalshi and our model nearly agree on this film."),
            (5.2, "In release week the price collapses. Our model sees no reviews, so it never moves."),
            (10.0, f"The film scored {d['score']}. The market was right, and we were wrong."),
        ]),
        (app, Scene("film", 7, [
            (0.1, "This is our dashboard with the same film. Triangles are simulated trades; red ones lost money."),
        ], film_setup, film_frame)),
        (app, Scene("backtest", 10, [
            (0.1, f"Across all {d['n_films']} test films, trading on our forecast makes {d['trades']} trades..."),
            (4.6, f"...and loses {d['loss']} of a simulated $1,000."),
        ], lambda: None, backtest_frame)),
        (app, Scene("gate", 12, [
            (0.1, "Our safety gate, frozen before this test, prevents that: no proven edge, no trading."),
            (4.6, f"Same films, same forecast, gate on: all {d['blocked']} decisions blocked, and $0 lost."),
        ], gate_setup, gate_frame)),
        card("result", 13, [
            (0.2, "We froze the setup first, then ran the test set exactly once. Kalshi was far more accurate."),
            (6.6, "The gate, built only from earlier films, kept the simulated money safe."),
        ]),
        card("close", 8, [
            (0.2, "Next: feed live critic reviews into the forecast, so it can learn like the market does."),
        ]),
    ]  # fmt: skip


# --- Captions and encoding ------------------------------------------------------------------------


def ass_time(s: float) -> str:
    return f"{int(s // 3600)}:{int(s % 3600 // 60):02d}:{s % 60:05.2f}"


def write_captions(scenes: list[Scene], path: Path) -> None:
    """One caption track for the whole video, centered in the strip under the picture."""
    head = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV
Style: Cap,Segoe UI,46,&H00FFFFFF,&H00000000,-1,1,0,0,5,110,110,0

[Events]
Format: Layer, Start, End, Style, Text
"""
    lines, offset = [], 0.0
    for s in scenes:
        for i, (start, text) in enumerate(s.captions):
            end = s.captions[i + 1][0] if i + 1 < len(s.captions) else s.seconds
            lines.append(
                f"Dialogue: 0,{ass_time(offset + start)},{ass_time(offset + end)},Cap,"
                f"{{\\pos(960,1008)}}{text}"
            )
        offset += s.seconds
    path.write_text(head + "\n".join(lines) + "\n", encoding="utf-8")


def encoder(folder: Path, out: Path) -> subprocess.Popen:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-c:v", "mjpeg",
           "-framerate", str(FPS), "-i", "-",
           "-vf", "pad=1920:1080:0:0:color=0x000000,ass=captions.ass,format=yuv420p",
           "-c:v", "libx264", "-preset", "slow", "-crf", "19", "-movflags", "+faststart",
           str(out.resolve())]  # fmt: skip
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, cwd=folder)


def video_seconds(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return float(out.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description="Make the demo video from code.")
    parser.add_argument("--db", type=Path, help="project database (default: $RT_DB_PATH)")
    parser.add_argument("--out", type=Path, default=HERE / "rt-forecast-demo.mp4")
    parser.add_argument("--stills", type=Path, metavar="FOLDER",
                        help="save a picture per caption into FOLDER instead of a video")  # fmt: skip
    args = parser.parse_args()
    load_settings()
    missing = [t for t in ("ffmpeg", "ffprobe") if not shutil.which(t)]
    if missing:
        raise SystemExit(f"not installed or not on PATH: {', '.join(missing)}")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        trimmed_copy(args.db or default_db_path(), folder / "rt.db")
        data = card_data(folder / "rt.db")
        server = start_dashboard(folder)
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(channel="chrome")
                view = browser.new_context(
                    viewport=VIEW, device_scale_factor=SCALE, color_scheme="dark"
                )
                cards, app = view.new_page(), view.new_page()
                cards.goto((HERE / "cards.html").resolve().as_uri())
                cards.evaluate("d => { window.DATA = d }", data)
                app.goto(f"http://127.0.0.1:{PORT}")
                app.get_by_role("tab", name="Film").wait_for(timeout=90_000)
                render(storyboard(cards, app, data), folder, args)
                browser.close()
        finally:
            server.terminate()
            server.wait()


def render(board: list[tuple[Page, Scene]], folder: Path, args: argparse.Namespace) -> None:
    scenes = [s for _, s in board]
    planned = sum(s.seconds for s in scenes)
    if not MIN_S <= planned <= MAX_S:
        raise SystemExit(f"the storyboard is {planned:g} s; it must be {MIN_S}-{MAX_S} s")
    write_captions(scenes, folder / "captions.ass")
    if args.stills:
        args.stills.mkdir(parents=True, exist_ok=True)
    enc = None if args.stills else encoder(folder, args.out)
    for page, s in board:
        print(f"{s.name}: {s.seconds:g} s", flush=True)
        page.bring_to_front()
        s.setup()
        marks = {round(c[0] * FPS) for c in s.captions[1:]} | {round(s.seconds * FPS) - 1}
        for i in range(round(s.seconds * FPS)):
            s.frame(i / FPS)
            if enc:
                enc.stdin.write(page.screenshot(type="jpeg", quality=95))
            elif i in marks:
                page.screenshot(path=args.stills / f"{s.name}-{i / FPS:04.1f}.png")
    if enc:
        enc.stdin.close()
        if enc.wait():
            raise SystemExit("ffmpeg failed")
        got = video_seconds(args.out)
        size = args.out.stat().st_size / 1e6
        print(f"{args.out}: {got:.1f} s, {size:.1f} MB")
        if not MIN_S <= got <= MAX_S:
            raise SystemExit(f"the video must be {MIN_S}-{MAX_S} s long")


if __name__ == "__main__":
    main()
