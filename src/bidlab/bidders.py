"""`Bidder`: the base class of every bidding method, what it sees, and two built-in bidders."""

import contextlib
import math
import numbers
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, overload, override

import numpy as np
import numpy.typing as npt

from bidlab.checks import is_nonnegative
from bidlab.clock import Time
from bidlab.market import IMPRESSIONS_PER_MILLE

# Where each bidder's log calls go, by id(bidder); empty outside a run. Kept
# off the bidder, so a frozen dataclass bidder still runs.
_LOG_WRITERS: ContextVar[Mapping[int, Callable[[str, float], None]]] = ContextVar(
    "_LOG_WRITERS", default=MappingProxyType({})
)

Goal = Literal["cpm", "cpc", "cpa"]
"""What a campaign's ``value`` is worth: 1,000 impressions, a click or a conversion."""


# Not frozen: a campaign builds one per bid, and a frozen field costs about
# 70 ns to set. Each bidder gets its own, so a change cannot reach another.
@dataclass(slots=True)
class Oracle:
    """What the simulator knows about an impression and a real bidder does not.

    `Bidder.bid` gets it beside the `Request`, so a bidder that reads it is
    plainly using the truth. A real bidder estimates the rates with a pCTR or
    pCVR model, and the market price from its past wins and losses.

    Parameters
    ----------
    ctr : float
        The chance the impression is clicked if it is won.
    cvr : float
        The chance a click converts.
    market_price : float
        The highest bid from outside the campaigns, a CPM price; a bid must
        be above it to win.
    value : float
        The CPM value with these true rates: `cpm_value` of the campaign's
        goal and value. It is the truthful bid; a campaign computes it for a
        whole day at once.

    Examples
    --------
    >>> import bidlab as bl
    >>> oracle = bl.Oracle(ctr=0.05, cvr=0.1, market_price=0.4, value=100.0)
    >>> round(oracle.ctr * oracle.cvr, 3), oracle.value
    (0.005, 100.0)
    """

    ctr: float
    cvr: float
    market_price: float
    value: float


@overload
def cpm_value(goal: Goal, value: float, ctr: float, cvr: float) -> float: ...


@overload
def cpm_value(
    goal: Goal,
    value: float,
    ctr: npt.NDArray[np.float64],
    cvr: npt.NDArray[np.float64],
) -> float | npt.NDArray[np.float64]: ...


def cpm_value(
    goal: Goal,
    value: float,
    ctr: float | npt.NDArray[np.float64],
    cvr: float | npt.NDArray[np.float64],
) -> float | npt.NDArray[np.float64]:
    """Return what 1,000 impressions are worth, from a value per goal event.

    It is the truthful bid, since bids are CPM prices.

    Parameters
    ----------
    goal : {"cpm", "cpc", "cpa"}
        What ``value`` counts: 1,000 impressions, a click or a conversion.
    value : float
        The value of one goal event.
    ctr : float or numpy.ndarray
        The chance an impression is clicked: the true rate or an estimate.
    cvr : float or numpy.ndarray
        The chance a click converts.

    Returns
    -------
    float or numpy.ndarray
        ``value`` for ``"cpm"``, ``value × ctr × 1000`` for ``"cpc"`` and
        ``value × ctr × cvr × 1000`` for ``"cpa"``.

    Examples
    --------
    A target CPA of 10, where 1 impression in 200 converts, is worth a CPM
    of 50:

    >>> import bidlab as bl
    >>> round(bl.cpm_value("cpa", 10.0, ctr=0.05, cvr=0.1), 6)
    50.0
    >>> bl.cpm_value("cpm", 2.0, ctr=0.05, cvr=0.1)
    2.0
    """
    if goal == "cpm":
        return value

    if goal == "cpc":
        return value * ctr * IMPRESSIONS_PER_MILLE

    return value * ctr * cvr * IMPRESSIONS_PER_MILLE


# Not frozen: a frozen field costs about 70 ns to set, on every bid of every
# campaign. Each bidder gets its own, so a change cannot reach another.
@dataclass(slots=True)
class Request:
    """What a bidder sees before it bids.

    Parameters
    ----------
    floor : float
        The lowest bid that can win: the market's floor, a CPM price.
    goal : {"cpm", "cpc", "cpa"}, optional
        What the campaign's value counts: 1,000 impressions, a click or a
        conversion.
    requests_left : int, optional
        Requests left in the day, this one included. It resets when a new
        day starts.
    time : Time, optional
        When the request arrives: ``time.day``, ``time.hour`` and
        ``time.now_s``, the seconds since midnight.
    budget_left : float, optional
        The campaign's budget not yet spent; ``math.inf`` without a budget.
        A bid whose impression would cost more, bid / 1000, counts as no
        bid.
    features : Mapping[str, str], optional
        The request's value of each market feature, such as
        ``{"device": "mobile"}``; empty without features.

    Examples
    --------
    >>> import bidlab as bl
    >>> request = bl.Request(floor=0.1, goal="cpc", features={"device": "mobile"})
    >>> request.goal, request.budget_left, request.features["device"]
    ('cpc', inf, 'mobile')
    """

    floor: float
    goal: Goal = "cpm"
    requests_left: int = 1
    time: Time = Time(day=0, now_s=0.0)
    budget_left: float = math.inf
    features: Mapping[str, str] = MappingProxyType({})


# Not frozen, for the same reason as Request.
@dataclass(slots=True)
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
        The CPM price the bidder paid; 0 when it lost. The impression cost
        price / 1000.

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

    Subclass it and write `bid`, which turns a value into a bid, so bidders
    stack in a `Stack`. Write `update` to learn from each auction's result, and `on_click` and `on_conversion` to learn from its
    events. Call `log` in any of them to record a number of its own. A bidder
    takes its own settings as constructor arguments; the value and the
    budget belong to its `Campaign`.

    Examples
    --------
    A bidder that bids the true value until it has won ``wins`` auctions:

    >>> import math
    >>> import bidlab as bl
    >>> class UntilWins(bl.Bidder):
    ...     def __init__(self, wins):
    ...         self.wins_left = wins
    ...     def bid(self, value, request, oracle):
    ...         return oracle.value if self.wins_left > 0 else 0.0
    ...     def update(self, result):
    ...         self.wins_left -= result.won
    >>> market = bl.Market(market_price=0.0, floor=0.1)
    >>> campaign = bl.Campaign(UntilWins(wins=2), value=1.0, budget=math.inf)
    >>> log = bl.run(market, [campaign], "second", requests_per_day=4)
    >>> log.winner.tolist()
    [[0, 0, -1, -1]]
    """

    @abstractmethod
    def bid(self, value: float, request: Request, oracle: Oracle) -> float:
        """Return the bid for one auction, from the value so far.

        Parameters
        ----------
        value : float
            The value so far. The first bidder gets the campaign's value of
            one goal event, which for ``"cpc"`` or ``"cpa"`` is not yet a
            CPM: turn it into one with `cpm_value` and a rate estimate, or
            take ``oracle.value``. In a `Stack`, each later layer gets the
            bid the layer before it returned.
        request : Request
            What a real bidder sees before it bids.
        oracle : Oracle
            The truth only the simulator knows, such as the true rates and
            ``value``, the CPM value with them.

        Returns
        -------
        float
            The bid, a CPM price: a finite number >= 0.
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

    def log(self, name: str, value: float) -> None:
        """Record a number at the request being handled, such as a multiplier.

        `run` saves it in ``log.logged[name][day, request, campaign]``. A call
        in `on_click` or `on_conversion` records at the last request whose
        auction ran before the event arrived: with no delay, the auction it
        follows. The last value logged at a request wins; a request nobody
        logged at holds NaN. Outside a run it does nothing.

        Parameters
        ----------
        name : str
            The name to record under.
        value : float
            The number to record.

        Raises
        ------
        TypeError
            If ``name`` is not a str or ``value`` is not a real number.
        ValueError
            If the bidder is in more than one of the run's campaigns, since
            the log could not tell which one logged.

        Examples
        --------
        >>> import math
        >>> import bidlab as bl
        >>> class Counting(bl.Bidder):
        ...     def __init__(self):
        ...         self.wins = 0
        ...     def bid(self, value, request, oracle):
        ...         return oracle.value
        ...     def update(self, result):
        ...         self.wins += result.won
        ...         self.log("wins", self.wins)
        >>> market = bl.Market(market_price=0.5)
        >>> campaign = bl.Campaign(Counting(), value=1.0, budget=math.inf)
        >>> log = bl.run(market, [campaign], "second", requests_per_day=3)
        >>> log.logged["wins"].tolist()
        [[[1.0], [2.0], [3.0]]]
        """
        if not isinstance(name, str):
            raise TypeError(f"log name must be a str, got {name!r}")

        if not isinstance(value, numbers.Real):
            raise TypeError(f"log value must be a real number, got {value!r}")

        write = _LOG_WRITERS.get().get(id(self))
        if write is not None:
            write(name, float(value))


class Truthful(Bidder):
    """Bid the CPM value with the true rates: `Oracle.value`.

    It ignores the value it gets, so it can start a `Stack` whose later
    layers, such as `Shade` or `AdaptivePacing`, change the true value.

    Examples
    --------
    A CPA campaign worth 10 per conversion, on impressions that convert with
    chance 0.05 × 0.1, bids a CPM of 50:

    >>> import bidlab as bl
    >>> value = bl.cpm_value("cpa", 10.0, ctr=0.05, cvr=0.1)
    >>> oracle = bl.Oracle(ctr=0.05, cvr=0.1, market_price=0.0, value=value)
    >>> request = bl.Request(floor=0.0, goal="cpa")
    >>> round(bl.Truthful().bid(10.0, request, oracle), 6)
    50.0
    """

    @override
    def bid(self, value: float, request: Request, oracle: Oracle) -> float:
        return oracle.value


class Shade(Bidder):
    """Bid a fixed share of the value so far.

    In a first-price auction, a winner pays its own bid, so bidding below the
    value is the only way to keep a surplus. Alone, it shades the campaign's
    value, a CPM only for ``goal="cpm"``; ``Stack(Truthful(), Shade(0.8))``
    bids 80% of the true CPM value for any goal.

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
    >>> oracle = bl.Oracle(ctr=0.0, cvr=0.0, market_price=0.0, value=0.5)
    >>> bl.Shade(factor=0.8).bid(0.5, bl.Request(floor=0.0), oracle)
    0.4
    """

    def __init__(self, factor: float):
        # A negated check also catches NaN, which fails every comparison.
        if not 0 <= factor <= 1:
            raise ValueError(f"factor must be in [0, 1], got {factor}")

        self.factor = float(factor)

    @override
    def bid(self, value: float, request: Request, oracle: Oracle) -> float:
        return value * self.factor


class AdaptivePacing(Bidder):
    """Spread a budget over the day by pacing the value so far with a multiplier μ.

    Balseiro and Gur's adaptive pacing (Management Science, 2019), as stated
    in Gaitonde et al. (arXiv 2205.08674, Algorithm 1). It bids
    ``min(v / (1 + μ), budget left)``, where v is the value it gets: in
    ``Stack(Truthful(), AdaptivePacing())`` the true CPM value, and after a
    layer of your own, your own estimate. Alone, it paces the campaign's
    value, a CPM only for ``goal="cpm"``. After each auction, μ moves by gradient descent on the budget's dual:

    ``μ ← max(0, μ + step × (z / ρ − 1))``

    where z is what the auction cost and ρ is the day's budget / its
    requests, the spend per request that lasts the day. The paper's step ε
    is ``step / ρ`` here, so one ``step`` fits any budget size. μ starts at 0
    and carries over to the next day, and to the next run when the bidder is
    reused; it has no upper bound. It suits a second-price auction, where
    bidding the paced value is optimal.

    Parameters
    ----------
    step : float, optional
        How far μ moves per auction, > 0. Larger moves react faster and
        settle less.

    Attributes
    ----------
    multiplier : float
        The current μ.

    Raises
    ------
    ValueError
        If ``step`` is not a finite number > 0.

    Examples
    --------
    >>> import bidlab as bl
    >>> pacer = bl.AdaptivePacing(step=0.1)
    >>> paced = bl.Stack(bl.Truthful(), pacer)
    >>> oracle = bl.Oracle(ctr=0.0, cvr=0.0, market_price=0.0, value=2.0)
    >>> def request():
    ...     return bl.Request(floor=0.0, requests_left=100, budget_left=0.1)
    >>> paced.bid(2.0, request(), oracle)
    2.0
    >>> paced.update(bl.Result(bid=2.0, won=True, price=1.5))
    >>> round(pacer.multiplier, 6)
    0.05
    >>> round(paced.bid(2.0, request(), oracle), 6)
    1.904762
    """

    def __init__(self, step: float = 0.05):
        if not (is_nonnegative(step) and step > 0):
            raise ValueError(f"step must be a finite number > 0, got {step}")

        self.step = float(step)
        self.multiplier = 0.0
        self._requests_left = 0
        self._pace = math.inf

    @override
    def bid(self, value: float, request: Request, oracle: Oracle) -> float:
        # requests_left falls by 1 per request within a day, so a rise or a
        # repeat starts a new day, also in a new run that reuses the bidder.
        if request.requests_left >= self._requests_left:
            self._pace = request.budget_left / request.requests_left

        self._requests_left = request.requests_left
        paced = value / (1.0 + self.multiplier)
        return min(paced, request.budget_left * IMPRESSIONS_PER_MILLE)

    @override
    def update(self, result: Result) -> None:
        # No budget left to pace: the bid is already capped at 0.
        if self._pace == 0:
            return

        spent = result.price / IMPRESSIONS_PER_MILLE
        self.multiplier = max(
            0.0, self.multiplier + self.step * (spent / self._pace - 1)
        )


class Stack(Bidder):
    """Run bidders in order, each turning the value the one before it returned.

    Like ``torch.nn.Sequential``: the value flows through the layers, and the
    request and the oracle are the same for every layer. The first layer
    gets the campaign's value and usually turns it into a CPM, such as
    `Truthful` or a model of your own; later layers change it, such as
    `Shade` or `AdaptivePacing`. The last layer's return is the bid. Every
    layer gets every `update`, `on_click` and `on_conversion`, in order, and
    can call `log`.

    Parameters
    ----------
    *layers : Bidder
        The bidders, in the order they run.

    Attributes
    ----------
    layers : tuple of Bidder
        The layers.

    Raises
    ------
    ValueError
        If ``layers`` is empty.
    TypeError
        If a layer is not a `Bidder`.

    Examples
    --------
    >>> import math
    >>> import bidlab as bl
    >>> bidder = bl.Stack(bl.Truthful(), bl.Shade(factor=0.5))
    >>> market = bl.Market(market_price=0.3)
    >>> campaign = bl.Campaign(bidder, value=1.0, budget=math.inf)
    >>> log = bl.run(market, [campaign], "first", requests_per_day=2)
    >>> log.bids.tolist(), log.price.tolist()
    ([[[0.5], [0.5]]], [[0.5, 0.5]])
    """

    def __init__(self, *layers: Bidder):
        if not layers:
            raise ValueError("Stack needs at least one layer")

        for layer in layers:
            if not isinstance(layer, Bidder):
                raise TypeError(f"each layer must be a Bidder, got {layer!r}")

        self.layers = layers

    @override
    def bid(self, value: float, request: Request, oracle: Oracle) -> float:
        for layer in self.layers:
            value = layer.bid(value, request, oracle)

        return value

    @override
    def update(self, result: Result) -> None:
        for layer in self.layers:
            layer.update(result)

    @override
    def on_click(self, event: Event) -> None:
        for layer in self.layers:
            layer.on_click(event)

    @override
    def on_conversion(self, event: Event) -> None:
        for layer in self.layers:
            layer.on_conversion(event)


@contextlib.contextmanager
def log_writers(
    writers: Mapping[int, Callable[[str, float], None]],
) -> Generator[None]:
    """Send each bidder's `Bidder.log` calls to its writer, inside the block.

    `run` uses it; it is not part of the public API.

    Parameters
    ----------
    writers : Mapping of int to callable
        Each bidder's writer, keyed by ``id(bidder)``.
    """
    token = _LOG_WRITERS.set(writers)
    try:
        yield
    finally:
        _LOG_WRITERS.reset(token)
