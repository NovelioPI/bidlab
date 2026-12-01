"""`Campaign`: a bidder with the value of an impression and a budget."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from bidlab.bidders import Bidder, Oracle, Request
from bidlab.checks import is_nonnegative
from bidlab.clock import Time
from bidlab.market import MarketDraws

# An auto budget is summed at once and spent one price at a time, so the two
# differ in the last digits; a bid this close to the budget left still fits.
_BUDGET_ROUNDING = 1e-9


@dataclass(eq=False)
class Campaign:
    """A bidder, the value of one impression to it, and its budget per day.

    The budget caps bids: a bid above the budget left counts as no bid, so a
    campaign never pays more than it has. `run` sets and spends
    the budget left of the campaigns it gets, so pass fresh ones to repeat a
    run.

    Parameters
    ----------
    bidder : Bidder
        The bidding method; `run` calls its ``bid`` and ``update``.
    value : float
        The value of one impression, >= 0. Each `Request` carries it.
    budget : float, optional
        The most the campaign can spend in one day, >= 0, or ``math.inf`` for
        no budget. None, the default, sizes it from the run's market draws:
        ``budget_fraction`` × `MarketDraws.cost` of ``value``.
    budget_fraction : float, optional
        The share of that cost to use when ``budget`` is None, >= 0.
    min_bid : float, optional
        The lowest bid that counts, >= 0; a lower bid counts as no bid, 0.
    max_bid : float, optional
        The highest bid, >= ``min_bid``; a higher bid counts as ``max_bid``.
        None, the default, means no highest bid.

    Attributes
    ----------
    budget_left : float
        What the campaign can still spend; `start` sets it, `charge` lowers it.

    Raises
    ------
    ValueError
        If ``value`` or ``budget_fraction`` is not a finite number >= 0,
        ``budget`` is neither None, ``math.inf`` nor a finite number >= 0,
        ``budget_fraction`` is not 1 with a set ``budget``, ``min_bid`` is
        not a finite number >= 0, or ``max_bid`` is neither None nor a finite
        number >= ``min_bid``.

    Examples
    --------
    >>> import numpy as np
    >>> import bidlab as bl
    >>> market = bl.Market(market_price=0.5, floor=0.1)
    >>> draws = market.draw(np.random.default_rng(0), requests_per_day=4)
    >>> half = bl.Campaign(bl.Truthful(), value=1.0, budget_fraction=0.5)
    >>> half.start(draws)
    >>> half.budget_left
    1.0
    """

    bidder: Bidder
    value: float
    budget: float | None = None
    budget_fraction: float = 1.0
    min_bid: float = 0.0
    max_bid: float | None = None
    budget_left: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        for name in ("value", "budget_fraction", "min_bid"):
            setting = getattr(self, name)
            if not is_nonnegative(setting):
                raise ValueError(
                    f"{name} must be a finite number >= 0, got {setting!r}"
                )

            setattr(self, name, float(setting))

        if self.max_bid is not None:
            if not is_nonnegative(self.max_bid) or self.max_bid < self.min_bid:
                raise ValueError(
                    "max_bid must be None or a finite number >= min_bid "
                    f"({self.min_bid}), got {self.max_bid!r}"
                )

            self.max_bid = float(self.max_bid)

        if self.budget is None:
            return

        if self.budget_fraction != 1:
            raise ValueError(
                "budget_fraction applies only to budget=None, "
                f"got budget={self.budget!r}"
            )

        if self.budget != math.inf and not is_nonnegative(self.budget):
            raise ValueError(
                f"budget must be None, math.inf or a finite number >= 0, "
                f"got {self.budget!r}"
            )

        self.budget = float(self.budget)

    def start(self, draws: MarketDraws, day: int = 0) -> None:
        """Set the budget left at the start of a day.

        Parameters
        ----------
        draws : MarketDraws
            The run's market draws, which size a None budget.
        day : int, optional
            The day that starts; a None budget is sized from its draws.
        """
        if self.budget is not None:
            self.budget_left = self.budget
        else:
            cost = float(draws.cost(self.value)[day])
            self.budget_left = self.budget_fraction * cost

    def bid(
        self,
        floor: float,
        oracle: Oracle,
        *,
        requests_left: int = 1,
        time: Time = Time(day=0, now_s=0.0),
        features: Mapping[str, str] = MappingProxyType({}),
    ) -> float:
        """Return the campaign's bid for one auction.

        Parameters
        ----------
        floor : float
            The market's floor for this auction.
        oracle : Oracle
            The impression's true event rates and market price.
        requests_left : int, optional
            Requests left in the day, this one included.
        time : Time, optional
            When the request arrives.
        features : Mapping[str, str], optional
            The request's value of each market feature.

        Returns
        -------
        float
            The bidder's bid, capped at ``max_bid``. It is 0, no bid, when it is
            below ``min_bid`` or ``floor``, or above the budget left.

        Raises
        ------
        ValueError
            If the bidder returns a negative or non-finite bid.

        Examples
        --------
        >>> import math
        >>> import numpy as np
        >>> import bidlab as bl
        >>> draws = bl.Market(market_price=0.0).draw(np.random.default_rng(0), 1)
        >>> campaign = bl.Campaign(
        ...     bl.Truthful(), value=0.5, budget=math.inf, max_bid=0.4
        ... )
        >>> campaign.start(draws)
        >>> oracle = bl.Oracle(ctr=0.0, cvr=0.0, market_price=0.0)
        >>> campaign.bid(floor=0.0, oracle=oracle)
        0.4
        """
        request = Request(
            floor,
            self.value,
            requests_left=requests_left,
            time=time,
            budget_left=self.budget_left,
            oracle=oracle,
            features=features,
        )
        bid = self.bidder.bid(request)
        if not is_nonnegative(bid):
            raise ValueError(f"a bid must be a finite number >= 0, got {bid!r}")

        if self.max_bid is not None:
            bid = min(bid, self.max_bid)

        if bid < max(self.min_bid, floor) or bid > self.budget_left * (
            1 + _BUDGET_ROUNDING
        ):
            return 0.0

        return bid

    def charge(self, price: float) -> None:
        """Lower the budget left by ``price``, to 0 at the least.

        Parameters
        ----------
        price : float
            What the campaign paid.
        """
        self.budget_left = max(self.budget_left - price, 0.0)
