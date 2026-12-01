"""`Market`: the price, floor and event rates of each auction."""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from bidlab.checks import is_nonnegative
from bidlab.patterns import Pattern, Source

# The highest value of each setting. The order sets each setting's stream, so
# a new setting goes last and moves no earlier draw.
_LIMITS = {"market_price": math.inf, "floor": math.inf, "ctr": 1.0, "cvr": 1.0}


@dataclass(frozen=True, eq=False)
class MarketDraws:
    """The market price, floor and event rates of every step in a run.

    Each array has shape ``(episodes, steps)``.

    Parameters
    ----------
    market_price : numpy.ndarray
        The highest bid from outside the bidders.
    floor : numpy.ndarray
        The publisher's floor.
    ctr : numpy.ndarray
        The chance a won impression is clicked.
    cvr : numpy.ndarray
        The chance a click converts.

    Examples
    --------
    >>> import numpy as np
    >>> import bidlab as bl
    >>> market = bl.Market(market_price=0.5)
    >>> draws = market.draw(np.random.default_rng(0), steps=2, episodes=2)
    >>> draws.market_price.tolist()
    [[0.5, 0.5], [0.5, 0.5]]
    """

    market_price: npt.NDArray[np.float64]
    floor: npt.NDArray[np.float64]
    ctr: npt.NDArray[np.float64]
    cvr: npt.NDArray[np.float64]

    def cost(self, value: float) -> npt.NDArray[np.float64]:
        """Return what winning every impression worth ``value`` costs, per episode.

        Alone against the market, a bid of ``value`` wins where it is at or
        above the floor and above the market price, and a second-price
        auction charges the higher of the two. It is what a truthful bidder
        spends in a second-price auction with no rivals and no budget.

        Parameters
        ----------
        value : float
            The value of one impression.

        Returns
        -------
        numpy.ndarray
            Shape ``(episodes,)``: each episode's sum of the price of every
            impression worth ``value``.

        Examples
        --------
        >>> import numpy as np
        >>> import bidlab as bl
        >>> market = bl.Market(market_price=0.5, floor=0.1)
        >>> draws = market.draw(np.random.default_rng(0), steps=4, episodes=2)
        >>> draws.cost(1.0).tolist(), draws.cost(0.5).tolist()
        ([2.0, 2.0], [0.0, 0.0])
        """
        worth = (value >= self.floor) & (value > self.market_price)
        price = np.maximum(self.market_price, self.floor)
        return np.where(worth, price, 0.0).sum(axis=-1)


@dataclass(frozen=True)
class Market:
    """The market price, the floor and the event rates of each auction.

    Each setting is a number, the same at every step, or a pattern from
    `bidlab.patterns`, drawn once per step. A drawn value below 0 counts as 0,
    and a drawn rate above 1 counts as 1.

    Parameters
    ----------
    market_price : float or Pattern
        The highest bid from outside the bidders; a bid must be above it to
        win. Use 0 for no outside bid.
    floor : float or Pattern, optional
        The publisher's floor; a bid must be at or above it to win.
    ctr : float or Pattern, optional
        The chance a won impression is clicked, in [0, 1]. The default, 0,
        means no clicks.
    cvr : float or Pattern, optional
        The chance a click converts, in [0, 1].

    Raises
    ------
    ValueError
        If a setting is neither a pattern nor a finite number >= 0, or a
        rate is above 1.

    Examples
    --------
    >>> import math
    >>> import numpy as np
    >>> import bidlab as bl
    >>> market = bl.Market(
    ...     market_price=bl.patterns.LogNormal(math.log(0.5), 0.3),
    ...     floor=0.1,
    ... )
    >>> draws = market.draw(np.random.default_rng(0), steps=3)
    >>> draws.floor.tolist()
    [[0.1, 0.1, 0.1]]
    >>> clicks = bl.Market(market_price=0.0, ctr=bl.patterns.Beta(1, 19))
    >>> round(float(clicks.draw(np.random.default_rng(0), steps=10_000).ctr.mean()), 2)
    0.05
    """

    market_price: Source
    floor: Source = 0.0
    ctr: Source = 0.0
    cvr: Source = 0.0

    def __post_init__(self) -> None:
        for name, limit in _LIMITS.items():
            value = getattr(self, name)
            if isinstance(value, Pattern):
                continue

            if not is_nonnegative(value) or value > limit:
                raise ValueError(
                    f"{name} must be a pattern or a finite number in [0, {limit:g}],"
                    f" got {value!r}"
                )

            object.__setattr__(self, name, float(value))

    def draw(
        self, rng: np.random.Generator, steps: int, episodes: int = 1
    ) -> MarketDraws:
        """Draw the market price, floor and event rates of every step in a run.

        Parameters
        ----------
        rng : numpy.random.Generator
            The run's market stream.
        steps : int
            Number of auctions in one episode.
        episodes : int, optional
            Number of episodes in the run.

        Returns
        -------
        MarketDraws
            One market price, floor, CTR and CVR per step of each episode.

        Raises
        ------
        ValueError
            If a pattern returns the wrong shape or a non-finite value.
        """
        # Each setting has its own stream, so drawing one moves no other.
        streams = rng.spawn(len(_LIMITS))
        # One call for the whole run, so episodes=1 draws as a run without them.
        count = episodes * steps
        drawn: dict[str, npt.NDArray[np.float64]] = {}
        for (name, limit), stream in zip(_LIMITS.items(), streams, strict=True):
            source = getattr(self, name)
            if not isinstance(source, Pattern):
                drawn[name] = np.full((episodes, steps), source)
                continue

            values = np.asarray(source.draw(stream, count), dtype=float)
            if values.shape != (count,) or not np.isfinite(values).all():
                raise ValueError(
                    f"{name} pattern must return {count} finite values, "
                    f"got shape {values.shape}"
                )

            drawn[name] = np.clip(values, 0.0, limit).reshape(episodes, steps)

        return MarketDraws(**drawn)
