"""Forecasters, and the one step the backtest and the live job both call (rule 2).

    forecaster = PriorOnly()
    result = forecast_and_trade(trader, forecaster, "KXRT-DUNE-80", "2026-11-29T15:00:00Z")

A forecaster turns (market, as_of) into our probability that the market settles
YES. It may read only what was known at as_of (rule 1): the market's threshold,
and anything with a timestamp at or before as_of. It never reads a market's
result, settlement value or prices after as_of.

forecast_and_trade() is deliberately tiny: forecast, then SimTrader.step(),
which logs the prediction with its market price (rule 5) and decides whether to
trade. The backtest loops over past as_of points and calls it; a live job would
call it with as_of = now. Because both go through this function, a backtest
result is a result for the code that would actually run live.

Adding a model later (reviews, LightGBM prior) means writing another class with
`version` and `prob()`, nothing else.
"""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING, Protocol

from rt_forecast.models.base_rate_prior import (
    DEFAULT_N_FINAL,
    DEFAULT_N_FINAL_SD,
    base_rate_prior,
)
from rt_forecast.models.updater import DEFAULT_SIMS, ROUNDING_RULES, ReviewCounts, prob_above
from rt_forecast.trading.gate import Gate, check_compatible
from rt_forecast.trading.sim import SimTrader, StepResult

if TYPE_CHECKING:
    from rt_forecast.calibration import Calibrator


class Forecaster(Protocol):
    version: str  # goes into predictions.model_version; a new number means a new version

    def prob(self, conn: sqlite3.Connection, ticker: str, as_of: str) -> float:
        """P(this market settles YES), using only data known at as_of."""
        ...


def market_threshold(conn: sqlite3.Connection, ticker: str) -> float:
    """The market's threshold: contract terms, known from the moment it opened."""
    row = conn.execute("SELECT threshold FROM markets WHERE ticker = ?", (ticker,)).fetchone()
    if row is None or row[0] is None:
        raise ValueError(f"no threshold for {ticker}")
    return float(row[0])


class PriorOnly:
    """The prior-only forecast from #29: base-rate prior through the updater, zero reviews.

    Same numbers as rt-compare-forecast (same prior, same seed, same simulation
    count). A fixed seed matters here too: a rerun must produce exactly the same
    probability, or SimTrader refuses it (a run_id never gets a second number).
    """

    def __init__(
        self,
        n_final: float = DEFAULT_N_FINAL,
        n_final_sd: float = DEFAULT_N_FINAL_SD,
        n_sims: int = DEFAULT_SIMS,
        seed: int = 0,
        rounding: str = "nearest",
    ):
        if rounding not in ROUNDING_RULES:
            raise ValueError(f"rounding must be one of {ROUNDING_RULES}, got {rounding!r}")
        self.n_final = n_final
        self.n_final_sd = n_final_sd
        self.n_sims = n_sims
        self.seed = seed
        self.rounding = rounding
        # Every setting that changes the number is in the version (rule 5): two
        # runs with different settings must never share a version or a run_id.
        # v2: rounding (#33 switched the default from floor to nearest),
        # simulation count and seed joined the name.
        self.version = (
            f"prior-only-v2-n{n_final:g}-sd{n_final_sd:g}-{rounding}-sims{n_sims}-seed{seed}"
        )
        self._cache: dict = {}  # same prior + same threshold -> same simulation

    def prob(self, conn: sqlite3.Connection, ticker: str, as_of: str) -> float:
        threshold = market_threshold(conn, ticker)
        prior, _ = base_rate_prior(conn, as_of, self.n_final, self.n_final_sd)
        key = (prior.p, prior.strength, threshold)
        if key not in self._cache:
            no_reviews = ReviewCounts(fresh=0, rotten=0, as_of=as_of)
            self._cache[key] = prob_above(
                prior,
                no_reviews,
                [threshold],
                as_of,
                n_sims=self.n_sims,
                seed=self.seed,
                rounding=self.rounding,
            )[threshold]
        return float(self._cache[key])


def forecast_and_trade(
    trader: SimTrader,
    forecaster: Forecaster,
    ticker: str,
    as_of: str,
    calibrator: Calibrator | None = None,
    gate: Gate | None = None,
    warmup: bool = False,
    decided_at: str | None = None,
) -> StepResult:
    """Forecast one market at as_of, log it, and maybe record a simulated trade.

    `decided_at` is when the decision actually runs (live: the pass time, which
    can be later than the scheduled as_of); see SimTrader.step. The backtest
    leaves it out, so it equals as_of.

    With a calibrator (#37), the raw probability goes through it and the trade
    is decided on the calibrated one; both are logged with the calibrator's
    version. The calibrator must have been fit on this forecaster's output.

    With a gate (trading/gate.py), a market whose horizon bucket has no proven
    edge on dev is logged with the gate's reason and never traded. The gate
    must have been measured on this forecaster and calibrator. `warmup` is for
    the backtest's forward-in-time replay only: no fold exists yet, so this
    decision is raw (see gate.check_compatible).
    """
    if trader.model_version != forecaster.version:
        # Rule 5: the logged model_version must be the model that made the number.
        raise ValueError(
            f"trader logs model_version {trader.model_version!r} "
            f"but the forecaster is {forecaster.version!r}"
        )
    if calibrator is not None and calibrator.model_version != forecaster.version:
        raise ValueError(
            f"calibrator {calibrator.version} was fit on {calibrator.model_version!r}, "
            f"not {forecaster.version!r}"
        )
    gate_version = gate_reason = None
    if gate is not None:
        cal_version = calibrator.version if calibrator else None
        check_compatible(gate, forecaster.version, cal_version, warmup)
        gate_version, gate_reason = gate.version, gate.check(trader.conn, ticker, as_of).reason

    p = forecaster.prob(trader.conn, ticker, as_of)
    p_cal = calibrator.apply(p) if calibrator is not None else None
    return trader.step(
        ticker,
        as_of,
        p,
        p_cal,
        calibrator.version if calibrator is not None else None,
        gate_version,
        gate_reason,
        decided_at=decided_at,
    )
