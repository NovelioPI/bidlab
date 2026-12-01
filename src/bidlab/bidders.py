"""`Bidder`: the base class of every bidding method, and two built-in bidders."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import override

from bidlab.checks import is_nonnegative


@dataclass(frozen=True)
class Oracle:
    """The true event rates of one impression.

    A real bidder only estimates them, with a pCTR or pCVR model. To test a
    model's error, add it in the bidder's own code.

    Parameters
    ----------
    ctr : float
        The chance the impression is clicked if it is won.
    cvr : float
        The chance a click converts.

    Examples
    --------
    >>> import bidlab as bl
    >>> oracle = bl.Oracle(ctr=0.05, cvr=0.1)
    >>> round(oracle.ctr * oracle.cvr, 3)
    0.005
    """

    ctr: float
    cvr: float


@dataclass(frozen=True)
class Request:
    """What a bidder sees before it bids.

    Parameters
    ----------
    step : int
        The auction's index in the run, from 0.
    floor : float
        The lowest bid that can win: the market's floor.
    oracle : Oracle, optional
        The impression's true event rates, from the market.

    Examples
    --------
    >>> import bidlab as bl
    >>> request = bl.Request(step=0, floor=0.1, oracle=bl.Oracle(ctr=0.05, cvr=0.1))
    >>> request.oracle.ctr
    0.05
    """

    step: int
    floor: float
    oracle: Oracle = Oracle(ctr=0.0, cvr=0.0)


@dataclass(frozen=True)
class Result:
    """What a bidder learns after an auction.

    A loser never sees the winning price, and never clicks or converts.

    Parameters
    ----------
    step : int
        The auction's index in the run, from 0.
    bid : float
        The bidder's own bid.
    won : bool
        Whether the bid won.
    price : float
        The price the bidder paid; 0 when it lost.
    clicked : bool
        Whether the won impression was clicked.
    converted : bool
        Whether the click converted.

    Examples
    --------
    >>> import bidlab as bl
    >>> result = bl.Result(
    ...     step=0, bid=0.5, won=True, price=0.3, clicked=True, converted=False
    ... )
    >>> result.price
    0.3
    """

    step: int
    bid: float
    won: bool
    price: float
    clicked: bool
    converted: bool


class Bidder(ABC):
    """The base class of every bidding method.

    Subclass it and write `bid`. Write `update` to learn from each auction's
    result. A bidder takes its settings, such as its value per impression, as
    constructor arguments.

    Examples
    --------
    A bidder that bids its value until it has won ``wins`` auctions:

    >>> import bidlab as bl
    >>> class UntilWins(bl.Bidder):
    ...     def __init__(self, value, wins):
    ...         self.value = value
    ...         self.wins_left = wins
    ...     def bid(self, request):
    ...         return self.value if self.wins_left > 0 else 0.0
    ...     def update(self, result):
    ...         self.wins_left -= result.won
    >>> market = bl.Market(market_price=0.0, floor=0.1)
    >>> log = bl.run(market, [UntilWins(1.0, wins=2)], "first", steps=4)
    >>> log.winner.tolist()
    [0, 0, -1, -1]
    """

    def __init__(self, value: float) -> None:
        if not is_nonnegative(value):
            raise ValueError(f"value must be a finite number >= 0, got {value!r}")

        self.value = float(value)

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


class Truthful(Bidder):
    """Bid the value of an impression.

    Parameters
    ----------
    value : float
        The bidder's value of one impression, >= 0.

    Raises
    ------
    ValueError
        If ``value`` is not a finite number >= 0.

    Examples
    --------
    >>> import bidlab as bl
    >>> bl.Truthful(0.5).bid(bl.Request(step=0, floor=0.0))
    0.5
    """

    @override
    def bid(self, request: Request) -> float:
        return self.value


class Shade(Bidder):
    """Bid a fixed share of the value of an impression.

    In a first-price auction, a winner pays its own bid, so bidding below the
    value is the only way to keep a surplus.

    Parameters
    ----------
    value : float
        The bidder's value of one impression, >= 0.
    factor : float
        The share of ``value`` to bid, in [0, 1].

    Raises
    ------
    ValueError
        If ``value`` is not a finite number >= 0, or ``factor`` is outside
        [0, 1].

    Examples
    --------
    >>> import bidlab as bl
    >>> bl.Shade(0.5, factor=0.8).bid(bl.Request(step=0, floor=0.0))
    0.4
    """

    def __init__(self, value: float, factor: float):
        super().__init__(value)

        # A negated check also catches NaN, which fails every comparison.
        if not 0 <= factor <= 1:
            raise ValueError(f"factor must be in [0, 1], got {factor}")

        self.factor = float(factor)

    @override
    def bid(self, request: Request) -> float:
        return self.value * self.factor
