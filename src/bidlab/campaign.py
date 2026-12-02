"""`Campaign`: a bidder with its goal, the value of a goal event, and a budget."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import get_args

import numpy as np
import numpy.typing as npt

from bidlab.bidders import Bidder, Goal, Oracle, Request, cpm_value
from bidlab.checks import is_nonnegative
from bidlab.clock import Time
from bidlab.market import IMPRESSIONS_PER_MILLE, MarketDraws

# An auto budget is summed at once and spent one price at a time, so the two
# differ in the last digits; a bid this close to the budget left still fits.
_BUDGET_ROUNDING = 1e-9


@dataclass(eq=False)
class Campaign:
    """A bidder, its goal, the value of one goal event, and its budget per day.

    The goal says what ``value`` counts, as in a DSP campaign: ``"cpm"``
    values 1,000 impressions, ``"cpc"`` a click and ``"cpa"`` a conversion.
    Bids and prices are CPM, as in OpenRTB, and a won impression costs its
    price / 1000. So the bidder turns the value into a CPM bid;
    `Oracle.value` does it with the true rates.

    The budget caps bids: a bid whose impression would cost more than the
    budget left, bid / 1000, counts as no bid, so a campaign never pays more
    than it has. `run` sets and spends
    the budget left of the campaigns it gets, so pass fresh ones to repeat a
    run.

    Parameters
    ----------
    bidder : Bidder
        The bidding method; `run` calls its ``bid`` and ``update``.
    value : float
        The value of one goal event, >= 0, such as a CPM of 5 or a target
        CPA. Each `Request` carries it.
    goal : {"cpm", "cpc", "cpa"}, optional
        What ``value`` counts: 1,000 impressions, the default, a click or a
        conversion.
    budget : float, optional
        The most the campaign can spend in one day, in currency, >= 0, or
        ``math.inf`` for no budget. None, the default, sizes it from the
        run's market draws: ``budget_fraction`` × `MarketDraws.cost` of each
        impression's CPM value with the true rates.
    budget_fraction : float, optional
        The share of that cost to use when ``budget`` is None, >= 0.
    min_bid : float, optional
        The lowest CPM bid that counts, >= 0; a lower bid counts as no bid, 0.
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
        If ``goal`` is not ``"cpm"``, ``"cpc"`` or ``"cpa"``, ``value`` or
        ``budget_fraction`` is not a finite number >= 0,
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
    0.001

    A campaign worth 2 per click:

    >>> clicks = bl.Campaign(bl.Truthful(), value=2.0, goal="cpc")
    """

    bidder: Bidder
    value: float
    goal: Goal = "cpm"
    budget: float | None = None
    budget_fraction: float = 1.0
    min_bid: float = 0.0
    max_bid: float | None = None
    budget_left: float = field(init=False, default=0.0)
    # The day's CPM value of each request with the true rates, set by start.
    _oracle_values: npt.NDArray[np.float64] = field(
        init=False, repr=False, default_factory=lambda: np.empty(0)
    )

    def __post_init__(self) -> None:
        if self.goal not in get_args(Goal):
            raise ValueError(f'goal must be "cpm", "cpc" or "cpa", got {self.goal!r}')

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
        """Set the budget left and each request's CPM value at the start of a day.

        Parameters
        ----------
        draws : MarketDraws
            The run's market draws, which set each request's `Oracle.value`
            and size a None budget.
        day : int, optional
            The day that starts.
        """
        # One array operation per day, so no bid computes its value.
        worth = cpm_value(self.goal, self.value, draws.ctr, draws.cvr)
        values = np.broadcast_to(np.asarray(worth, dtype=float), draws.ctr.shape)
        self._oracle_values = values[day]
        if self.budget is not None:
            self.budget_left = self.budget
        else:
            cost = float(draws.cost(values)[day])
            self.budget_left = self.budget_fraction * cost

    def bid(
        self,
        floor: float,
        *,
        ctr: float = 0.0,
        cvr: float = 0.0,
        market_price: float = 0.0,
        request: int = 0,
        time: Time = Time(day=0, now_s=0.0),
        features: Mapping[str, str] = MappingProxyType({}),
    ) -> float:
        """Return the campaign's bid for one auction.

        Parameters
        ----------
        floor : float
            The market's floor for this auction.
        ctr, cvr : float, optional
            The impression's true event rates, for the bidder's `Oracle`.
        market_price : float, optional
            The highest bid from outside the campaigns, for its `Oracle`.
        request : int, optional
            The request's index in the day that `start` began; it picks the
            request's CPM value and sets ``requests_left``.
        time : Time, optional
            When the request arrives.
        features : Mapping[str, str], optional
            The request's value of each market feature.

        Returns
        -------
        float
            The bidder's bid, capped at ``max_bid``. It is 0, no bid, when it is
            below ``min_bid`` or ``floor``, or when bid / 1000 is above the
            budget left.

        Raises
        ------
        ValueError
            If the bidder returns a negative or non-finite bid, or `start`
            has not set up a day with this request.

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
        >>> campaign.bid(floor=0.0)
        0.4
        """
        try:
            oracle_value = self._oracle_values.item(request)
        except IndexError:
            raise ValueError(
                f"request {request} is not in the day; call start(draws, day) first"
            ) from None

        bid = self.bidder.bid(
            self.value,
            Request(
                floor,
                self.goal,
                requests_left=len(self._oracle_values) - request,
                time=time,
                budget_left=self.budget_left,
                features=features,
            ),
            Oracle(ctr, cvr, market_price, oracle_value),
        )
        if not is_nonnegative(bid):
            raise ValueError(f"a bid must be a finite number >= 0, got {bid!r}")

        if self.max_bid is not None:
            bid = min(bid, self.max_bid)

        cost = bid / IMPRESSIONS_PER_MILLE
        if bid < max(self.min_bid, floor) or cost > self.budget_left * (
            1 + _BUDGET_ROUNDING
        ):
            return 0.0

        return bid

    def charge(self, price: float) -> None:
        """Spend one impression won at CPM ``price``: price / 1000, down to 0.

        Parameters
        ----------
        price : float
            The CPM price the campaign paid.
        """
        self.budget_left = max(self.budget_left - price / IMPRESSIONS_PER_MILLE, 0.0)
