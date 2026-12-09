"""The trading rule as pure functions: no database, no clock, easy to test.

Given our probability p that a market settles YES and the order book at as_of:

1. Two things we could buy (we only ever take what is already in the book):
     YES at the yes ask        we win $1 if YES, with probability p
     NO  at 1 - yes bid        we win $1 if NO,  with probability 1 - p
   Buying NO at 1 - bid is how Kalshi fills a "sell YES at the bid", so this
   is "buy at the ask, sell at the bid". Positions are held to settlement.
2. Fee: Kalshi's taker fee (see trading_fee).
3. Edge per contract = win probability - price - fee per contract.
   Trade only if it is at least `margin` (safety margin for model error).
4. Size: 1/4 Kelly on our cash, then the per-trade, per-market and total caps,
   then never more than the book showed at that price.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timedelta

# Kalshi's taker fee, from the Kalshi fee schedule (https://kalshi.com/docs/kalshi-fee-schedule.pdf,
# summary at https://help.kalshi.com/trading/fees):
#     fee = round up to the next cent of  0.07 x C x P x (1 - P)
# C = contracts, P = price in dollars. Highest at P = 0.50 (1.75 cents per
# contract), lowest near 0 or 1. No fee at settlement. Kalshi scales the 0.07
# per series: GET /series/KXRT showed fee_type 'quadratic', fee_multiplier 1
# (checked 2026-12-06), so KXRT pays the standard rate. Resting (maker) orders
# can pay less, but a simulated trade always takes the book, so it pays taker.
FEE_RATE = 0.07


@dataclass(frozen=True)
class TraderConfig:
    bankroll: float = 1000.0  # simulated starting cash, dollars
    margin: float = 0.03  # minimum edge per contract after fees
    kelly_mult: float = 0.25  # 1/4 Kelly
    max_trade_dollars: float = 50.0  # one trade, fee included
    max_market_dollars: float = 100.0  # open cost in one market (all its trades)
    max_total_dollars: float = 500.0  # open cost across all markets
    max_quote_age: timedelta = timedelta(minutes=30)  # older prices are stale: no trade
    # Contracts assumed in the book when a snapshot has no sizes (hourly
    # candles). None = no sizes, no trade. Backtests on candles must choose one.
    assumed_depth: float | None = None
    fee_rate: float = FEE_RATE


@dataclass(frozen=True)
class Quote:
    """The order book's best prices at one moment (one price_snapshots row)."""

    ticker: str
    ts: str
    yes_bid: float | None
    yes_ask: float | None
    yes_bid_size: float | None = None  # contracts resting at yes_bid (None = unknown)
    yes_ask_size: float | None = None
    snapshot_id: int | None = None
    source: str = "live"


@dataclass(frozen=True)
class Offer:
    """One side we could buy right now."""

    side: str  # 'yes' or 'no'
    price: float  # what one contract costs, before the fee
    depth: float | None  # contracts available at that price (None = unknown)
    win_prob: float  # our chance this side pays $1


@dataclass(frozen=True)
class Order:
    side: str
    price: float  # fill price per contract
    contracts: int
    fee: float  # for the whole order
    edge: float  # expected profit per contract after the fee
    book_size: int  # contracts the book showed at that price
    wanted: int  # what Kelly and the caps asked for, before the book limit

    @property
    def cost(self) -> float:
        return self.contracts * self.price + self.fee

    @property
    def status(self) -> str:
        """'partial' when the book had fewer contracts than we wanted."""
        return "partial" if self.wanted > self.book_size else "filled"


def trading_fee(contracts: int, price: float, rate: float = FEE_RATE) -> float:
    """Kalshi's fee in dollars for one order, rounded UP to the next cent."""
    if contracts <= 0:
        return 0.0
    cents = rate * contracts * price * (1 - price) * 100
    # round() first so float noise (e.g. 175.00000000000003) doesn't add a cent.
    return math.ceil(round(cents, 9)) / 100


def edge_after_fees(win_prob: float, price: float, contracts: int, rate: float = FEE_RATE) -> float:
    """Expected profit per contract: win_prob x $1 - price - fee per contract."""
    return win_prob - price - trading_fee(contracts, price, rate) / contracts


def kelly_fraction(win_prob: float, cost: float) -> float:
    """Full-Kelly share of bankroll for a contract that costs `cost` and pays $1.

    Win: gain 1 - cost per contract. Lose: lose cost. Kelly's bet fraction for
    that payoff is (win_prob - cost) / (1 - cost); zero when there's no edge.
    """
    if not 0 < cost < 1:
        return 0.0
    return max(0.0, (win_prob - cost) / (1 - cost))


def offers(prob: float, quote: Quote) -> list[Offer]:
    """YES at the ask and NO at 1 - bid. An ask of 1 or bid of 0 means nobody's there."""
    if not 0 <= prob <= 1:
        raise ValueError(f"probability must be between 0 and 1, got {prob}")
    out = []
    if quote.yes_ask is not None and 0 < quote.yes_ask < 1:
        out.append(Offer("yes", quote.yes_ask, quote.yes_ask_size, prob))
    if quote.yes_bid is not None and 0 < quote.yes_bid < 1:
        out.append(Offer("no", round(1 - quote.yes_bid, 4), quote.yes_bid_size, 1 - prob))
    return out


def size_order(
    offer: Offer, cash: float, market_room: float, total_room: float, cfg: TraderConfig
) -> Order | None:
    """How many contracts to buy, or None. Never more than the book showed."""
    depth = offer.depth if offer.depth is not None else cfg.assumed_depth
    if depth is None:
        return None
    book = math.floor(depth)  # whole contracts only
    price = offer.price
    unit = price + cfg.fee_rate * price * (1 - price)  # cost per contract, fee before rounding
    kelly = cfg.kelly_mult * kelly_fraction(offer.win_prob, unit)
    budget = min(kelly * cash, cfg.max_trade_dollars, market_room, total_room, cash)
    if budget <= 0:
        return None
    wanted = int(budget // unit)
    n = min(wanted, book)
    # The fee rounds up per order, so check the real cost and edge, shrinking until both pass.
    while n > 0 and (
        n * price + trading_fee(n, price, cfg.fee_rate) > budget + 1e-9
        or edge_after_fees(offer.win_prob, price, n, cfg.fee_rate) < cfg.margin
    ):
        n -= 1
    if n == 0:
        return None
    return Order(
        side=offer.side,
        price=price,
        contracts=n,
        fee=trading_fee(n, price, cfg.fee_rate),
        edge=edge_after_fees(offer.win_prob, price, n, cfg.fee_rate),
        book_size=book,
        wanted=wanted,
    )


def decide(
    prob: float, quote: Quote, cash: float, market_room: float, total_room: float, cfg: TraderConfig
) -> tuple[Order | None, str]:
    """The order to place (or None) and why: 'trade', 'no_edge', 'no_depth' or 'too_small'.

    no_edge:   neither side clears the margin, even before the fee rounds up
    no_depth:  there is an edge but the snapshot has no book sizes
    too_small: there is an edge but Kelly, the caps or the fee leave 0 contracts
    """
    good = [
        o
        for o in offers(prob, quote)
        if o.win_prob - o.price - cfg.fee_rate * o.price * (1 - o.price) >= cfg.margin
    ]
    if not good:
        return None, "no_edge"
    # Both sides can't have an edge (that would need prob > ask and prob < bid),
    # but pick the bigger one anyway rather than rely on it.
    best = max(good, key=lambda o: o.win_prob - o.price)
    if best.depth is None and cfg.assumed_depth is None:
        return None, "no_depth"
    order = size_order(best, cash, market_room, total_room, cfg)
    return (order, "trade") if order else (None, "too_small")
