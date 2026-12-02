"""`Bidder`: the base class of every bidding method, what it sees, and two built-in bidders."""

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import override

from bidlab.clock import Time


@dataclass(frozen=True)
class Oracle:
    """What the simulator knows about an impression and a real bidder does not.

    A real bidder estimates the rates with a pCTR or pCVR model, and the
    market price from its past wins and losses. To test an estimate's error,
    add it in the bidder's own code.

    Parameters
    ----------
    ctr : float
        The chance the impression is clicked if it is won.
    cvr : float
        The chance a click converts.
    market_price : float
        The highest bid from outside the campaigns; a bid must be above it to
        win.

    Examples
    --------
    >>> import bidlab as bl
    >>> oracle = bl.Oracle(ctr=0.05, cvr=0.1, market_price=0.4)
    >>> round(oracle.ctr * oracle.cvr, 3), oracle.market_price
    (0.005, 0.4)
    """

    ctr: float
    cvr: float
    market_price: float


@dataclass(frozen=True)
class Request:
    """What a bidder sees before it bids.

    Parameters
    ----------
    floor : float
        The lowest bid that can win: the market's floor.
    value : float
        The campaign's value of one impression.
    requests_left : int, optional
        Requests left in the day, this one included. It resets when a new
        day starts.
    time : Time, optional
        When the request arrives: ``time.day``, ``time.hour`` and
        ``time.now_s``, the seconds since midnight.
    budget_left : float, optional
        The campaign's budget not yet spent; ``math.inf`` without a budget.
        A bid above it counts as no bid.
    oracle : Oracle, optional
        The impression's true event rates and market price. The default has
        no events and no market price.
    features : Mapping[str, str], optional
        The request's value of each market feature, such as
        ``{"device": "mobile"}``; empty without features.

    Examples
    --------
    >>> import bidlab as bl
    >>> oracle = bl.Oracle(ctr=0.05, cvr=0.1, market_price=0.4)
    >>> request = bl.Request(
    ...     floor=0.1, value=1.0, oracle=oracle, features={"device": "mobile"}
    ... )
    >>> request.oracle.ctr, request.budget_left, request.features["device"]
    (0.05, inf, 'mobile')
    """

    floor: float
    value: float
    requests_left: int = 1
    time: Time = Time(day=0, now_s=0.0)
    budget_left: float = math.inf
    oracle: Oracle = Oracle(ctr=0.0, cvr=0.0, market_price=0.0)
    features: Mapping[str, str] = MappingProxyType({})


@dataclass(frozen=True)
class Result:
    """What a bidder learns right after an auction.

    A loser never sees the winning price. A click or a conversion reaches
    the winner later, through `Bidder.on_click` and `Bidder.on_conversion`.

    Parameters
    ----------
    bid : float
        The bidder's own bid, after its campaign's ``min_bid`` and ``max_bid``.
    won : bool
        Whether the bid won.
    price : float
        The price the bidder paid; 0 when it lost.

    Examples
    --------
    >>> import bidlab as bl
    >>> result = bl.Result(bid=0.5, won=True, price=0.3)
    >>> result.price
    0.3
    """

    bid: float
    won: bool
    price: float


@dataclass(frozen=True)
class Event:
    """A click or a conversion of an impression the bidder won.

    Parameters
    ----------
    auction_time : Time
        When the auction ran; each request of a run has its own time, so it
        finds the bidder's own record of that win.
    time : Time
        When the event reached the bidder: the auction time plus the
        market's delay.

    Examples
    --------
    >>> import bidlab as bl
    >>> event = bl.Event(
    ...     auction_time=bl.Time(day=0, now_s=82_800.0), time=bl.Time(day=1, now_s=3600.0)
    ... )
    >>> event.time.day - event.auction_time.day
    1
    """

    auction_time: Time
    time: Time


class Bidder(ABC):
    """The base class of every bidding method.

    Subclass it and write `bid`. Write `update` to learn from each auction's
    result, and `on_click` and `on_conversion` to learn from its events. A
    bidder takes its own settings as constructor arguments; the value and
    the budget belong to its `Campaign`.

    Examples
    --------
    A bidder that bids the value until it has won ``wins`` auctions:

    >>> import math
    >>> import bidlab as bl
    >>> class UntilWins(bl.Bidder):
    ...     def __init__(self, wins):
    ...         self.wins_left = wins
    ...     def bid(self, request):
    ...         return request.value if self.wins_left > 0 else 0.0
    ...     def update(self, result):
    ...         self.wins_left -= result.won
    >>> market = bl.Market(market_price=0.0, floor=0.1)
    >>> campaign = bl.Campaign(UntilWins(wins=2), value=1.0, budget=math.inf)
    >>> log = bl.run(market, [campaign], "second", requests_per_day=4)
    >>> log.winner.tolist()
    [[0, 0, -1, -1]]
    """

    @abstractmethod
    def bid(self, request: Request) -> float:
        """Return the bid for one auction.

        Parameters
        ----------
        request : Request
            What the bidder sees before it bids.

        Returns
        -------
        float
            The bid: a finite number >= 0.
        """

    def update(self, result: Result) -> None:
        """Learn from one auction's result; by default, do nothing.

        Parameters
        ----------
        result : Result
            The bidder's own bid, whether it won, and the price it paid.
        """

    def on_click(self, event: Event) -> None:
        """Learn that a won impression was clicked; by default, do nothing.

        It runs when the market's ``click_delay`` has passed: before the
        first request at or after that time, or right after `update` when
        the delay is 0. A click due after the run's last request never
        arrives.

        Parameters
        ----------
        event : Event
            When the auction ran and when the click arrived.
        """

    def on_conversion(self, event: Event) -> None:
        """Learn that a click converted; by default, do nothing.

        It runs when the market's ``conversion_delay`` has passed since the
        click, never before `on_click` for that click, with the same rules.

        Parameters
        ----------
        event : Event
            When the auction ran and when the conversion arrived.
        """


class Truthful(Bidder):
    """Bid the value of an impression.

    Examples
    --------
    >>> import bidlab as bl
    >>> bl.Truthful().bid(bl.Request(floor=0.0, value=0.5))
    0.5
    """

    @override
    def bid(self, request: Request) -> float:
        return request.value


class Shade(Bidder):
    """Bid a fixed share of the value of an impression.

    In a first-price auction, a winner pays its own bid, so bidding below the
    value is the only way to keep a surplus.

    Parameters
    ----------
    factor : float
        The share of the value to bid, in [0, 1].

    Raises
    ------
    ValueError
        If ``factor`` is outside [0, 1].

    Examples
    --------
    >>> import bidlab as bl
    >>> bl.Shade(factor=0.8).bid(bl.Request(floor=0.0, value=0.5))
    0.4
    """

    def __init__(self, factor: float):
        # A negated check also catches NaN, which fails every comparison.
        if not 0 <= factor <= 1:
            raise ValueError(f"factor must be in [0, 1], got {factor}")

        self.factor = float(factor)

    @override
    def bid(self, request: Request) -> float:
        return request.value * self.factor
