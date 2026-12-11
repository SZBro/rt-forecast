"""SimTrader: one decision at a time, recorded in SQLite. Simulation only (rule 7).

    trader = SimTrader(conn, TraderConfig(), run_id="...", model_version="...")
    result = trader.step("KXRT-DUNE-80", as_of="2026-11-29T15:00:00Z", prob=0.62)

step() is the one function the backtest and the live job both call (rule 2):

1. Read the latest price snapshot with ts <= as_of (no look-ahead, rule 1).
2. Log the prediction with its market price (rule 5), whatever happens next.
3. Skip if this prediction already has a trade (a restart repeating itself),
   if a "no proven edge" gate blocked it (trading/gate.py), if there is no
   price, if the market has closed, or if the price is older than
   max_quote_age (stale data).
4. Rebuild cash and open positions from this run's earlier trades in the
   database, so the caps still hold after a restart.
5. rules.decide(); if it says trade, insert one row into `trades`.

Idempotency: a prediction is UNIQUE on (run_id, ticker, as_of) and a trade's
trade_key is "<prediction_id>:<side>:buy" (UNIQUE), so running the same
decision twice can never record two trades.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime

from rt_forecast.db.db import utc_now_iso
from rt_forecast.trading.rules import Order, Quote, TraderConfig, decide

# What step() can return. 'trade' is the only one that writes a trade row.
OUTCOMES = (
    "trade",
    "duplicate",
    "gated",
    "no_quote",
    "closed",
    "stale",
    "no_edge",
    "no_depth",
    "too_small",
)


def _parse(ts: str) -> datetime:
    return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


@dataclass(frozen=True)
class StepResult:
    outcome: str
    prediction_id: int
    quote: Quote | None = None
    order: Order | None = None


@dataclass
class Positions:
    """This run's money at as_of, rebuilt from the trades table."""

    cash: float
    open_total: float = 0.0  # cost of trades in markets not yet settled
    open_by_ticker: dict[str, float] = field(default_factory=dict)


class SimTrader:
    def __init__(
        self,
        conn: sqlite3.Connection,
        cfg: TraderConfig,
        run_id: str,
        model_version: str,
        run_mode: str = "backtest",
        sources: tuple[str, ...] = ("live", "candlestick"),
    ):
        if run_mode not in ("backtest", "live"):
            raise ValueError(f"run_mode must be 'backtest' or 'live', got {run_mode!r}")
        self.conn = conn
        self.cfg = cfg
        self.run_id = run_id
        self.model_version = model_version
        self.run_mode = run_mode
        self.sources = sources

    def quote_at(self, ticker: str, as_of: str) -> Quote | None:
        """The latest snapshot at or before as_of. A live row wins a tie (it has book sizes)."""
        marks = ",".join("?" * len(self.sources))
        row = self.conn.execute(
            f"""
            SELECT id, ts, yes_bid, yes_ask, yes_bid_size, yes_ask_size, source
            FROM price_snapshots
            WHERE ticker = ? AND ts <= ? AND source IN ({marks})
            ORDER BY ts DESC, source = 'live' DESC
            LIMIT 1
            """,
            (ticker, as_of, *self.sources),
        ).fetchone()
        if row is None:
            return None
        sid, ts, bid, ask, bid_size, ask_size, source = tuple(row)
        return Quote(ticker, ts, bid, ask, bid_size, ask_size, sid, source)

    def positions(self, as_of: str) -> Positions:
        """Cash and open cost at as_of, from this run's trades placed by then.

        A market that settled by as_of pays out (its result was public then, so
        this is not look-ahead). Voided or unsettled markets stay open.
        """
        rows = self.conn.execute(
            """
            SELECT t.ticker, t.side, t.contracts, t.fill_price, t.fee, m.result, m.settled_at
            FROM trades t
            JOIN predictions p ON p.id = t.prediction_id
            JOIN markets m ON m.ticker = t.ticker
            WHERE p.run_id = ? AND t.placed_at <= ? AND t.status IN ('filled', 'partial')
            """,
            (self.run_id, as_of),
        ).fetchall()
        pos = Positions(cash=self.cfg.bankroll)
        for ticker, side, contracts, price, fee, result, settled_at in rows:
            cost = contracts * price + fee
            pos.cash -= cost
            if result is not None and settled_at is not None and settled_at <= as_of:
                pos.cash += contracts if result == side else 0.0
            else:
                pos.open_total += cost
                pos.open_by_ticker[ticker] = pos.open_by_ticker.get(ticker, 0.0) + cost
        return pos

    def _log_prediction(
        self,
        ticker: str,
        as_of: str,
        prob: float,
        quote: Quote | None,
        prob_calibrated: float | None = None,
        calibrator_version: str | None = None,
        gate_version: str | None = None,
        gate_reason: str | None = None,
    ) -> int:
        """Insert the prediction once; on a rerun, return the existing row's id."""
        self.conn.execute(
            """
            INSERT INTO predictions (run_id, run_mode, ticker, as_of, model_version, prob_raw,
                                     prob_calibrated, calibrator_version, gate_version, gate_reason,
                                     market_yes_bid, market_yes_ask, price_snapshot_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (run_id, ticker, as_of) DO NOTHING
            """,
            (
                self.run_id,
                self.run_mode,
                ticker,
                as_of,
                self.model_version,
                prob,
                prob_calibrated,
                calibrator_version,
                gate_version,
                gate_reason,
                quote.yes_bid if quote else None,
                quote.yes_ask if quote else None,
                quote.snapshot_id if quote else None,
                utc_now_iso(),
            ),
        )
        pid, old_prob, old_cal, old_cal_version, old_gate, old_reason = self.conn.execute(
            "SELECT id, prob_raw, prob_calibrated, calibrator_version, gate_version, gate_reason "
            "FROM predictions "
            "WHERE run_id = ? AND ticker = ? AND as_of = ?",
            (self.run_id, ticker, as_of),
        ).fetchone()
        same_cal = (old_cal is None and prob_calibrated is None) or (
            old_cal is not None
            and prob_calibrated is not None
            and abs(old_cal - prob_calibrated) <= 1e-12
        )
        same_gate = (old_gate, old_reason) == (gate_version, gate_reason)
        if (
            abs(old_prob - prob) > 1e-12
            or not same_cal
            or old_cal_version != calibrator_version
            or not same_gate
        ):
            # Never overwrite (rule 3): a run_id is one model, so a new number means a new run.
            raise ValueError(
                f"{self.run_id} already logged {ticker} at {as_of} with p={old_prob} "
                f"(calibrated {old_cal}, {old_cal_version}), not {prob} "
                f"(calibrated {prob_calibrated}, {calibrator_version}), or the gate differs "
                f"({old_gate} vs {gate_version}): use a new run_id"
            )
        return pid

    def step(
        self,
        ticker: str,
        as_of: str,
        prob: float,
        prob_calibrated: float | None = None,
        calibrator_version: str | None = None,
        gate_version: str | None = None,
        gate_reason: str | None = None,
        decided_at: str | None = None,
    ) -> StepResult:
        """Decide and record one simulated trade (or none). Safe to repeat.

        as_of is the scheduled decision point: the prediction, its logged quote
        and the duplicate check are keyed on it, so a restart never trades the
        same point twice. decided_at is when the decision really happens
        (default as_of; live passes can run late). The quote must still be
        fresh at decided_at, the market still open, and the trade is placed
        then, against the cash and caps as of then. Otherwise a pass 50 minutes
        late could treat a 50-minute-old quote as fresh and book a trade in the
        past (Chris, #65 review).

        With a calibrated probability, both numbers and the calibrator version
        are logged (rule 5) and the trade is decided on the calibrated one.
        With a gate, its version and (if it blocked) its reason are logged too;
        a blocked prediction is recorded but never reaches rules.decide().
        """
        _parse(as_of)  # rejects anything but the one UTC format
        decided_at = decided_at or as_of
        if _parse(decided_at) < _parse(as_of):
            raise ValueError(f"decided_at {decided_at} is before as_of {as_of}")
        if (prob_calibrated is None) != (calibrator_version is None):
            raise ValueError("prob_calibrated and calibrator_version come together")
        if gate_reason is not None and gate_version is None:
            raise ValueError("a gate_reason needs the gate_version that gave it")
        with self.conn:  # one transaction: prediction and trade land together or not at all
            quote = self.quote_at(ticker, as_of)
            pid = self._log_prediction(
                ticker,
                as_of,
                prob,
                quote,
                prob_calibrated,
                calibrator_version,
                gate_version,
                gate_reason,
            )
            if prob_calibrated is not None:
                prob = prob_calibrated  # the number we would act on

            done = self.conn.execute(
                "SELECT 1 FROM trades WHERE prediction_id = ?", (pid,)
            ).fetchone()
            if done:
                return StepResult("duplicate", pid, quote)
            if gate_reason is not None:
                return StepResult("gated", pid, quote)
            if quote is None:
                return StepResult("no_quote", pid)
            close_at = self.conn.execute(
                "SELECT close_at FROM markets WHERE ticker = ?", (ticker,)
            ).fetchone()[0]
            if close_at is not None and decided_at >= close_at:
                return StepResult("closed", pid, quote)
            if _parse(decided_at) - _parse(quote.ts) > self.cfg.max_quote_age:
                return StepResult("stale", pid, quote)

            pos = self.positions(decided_at)
            order, reason = decide(
                prob,
                quote,
                cash=pos.cash,
                market_room=self.cfg.max_market_dollars - pos.open_by_ticker.get(ticker, 0.0),
                total_room=self.cfg.max_total_dollars - pos.open_total,
                cfg=self.cfg,
            )
            if order is None:
                return StepResult(reason, pid, quote)

            self.conn.execute(
                """
                INSERT INTO trades (prediction_id, ticker, side, action, contracts, book_size,
                                    limit_price, fill_price, fee, trade_key, status,
                                    placed_at, filled_at)
                VALUES (?, ?, ?, 'buy', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (trade_key) DO NOTHING
                """,
                (
                    pid,
                    ticker,
                    order.side,
                    order.contracts,
                    order.book_size,
                    order.price,
                    order.price,
                    order.fee,
                    f"{pid}:{order.side}:buy",
                    order.status,
                    decided_at,
                    decided_at,
                ),
            )
            return StepResult("trade", pid, quote, order)
