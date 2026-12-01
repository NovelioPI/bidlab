"""`Market`: the price and floor each auction faces from outside the bidders."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from bidlab.checks import is_nonnegative
from bidlab.patterns import Pattern, Source


@dataclass(frozen=True, eq=False)
class MarketDraws:
    """The market price and floor of every step in a run.

    Parameters
    ----------
    market_price : numpy.ndarray
        Shape ``(steps,)``.
    floor : numpy.ndarray
        Shape ``(steps,)``.

    Examples
    --------
    >>> import numpy as np
    >>> import bidlab as bl
    >>> draws = bl.Market(market_price=0.5).draw(np.random.default_rng(0), steps=2)
    >>> draws.market_price.tolist(), draws.floor.tolist()
    ([0.5, 0.5], [0.0, 0.0])
    """

    market_price: npt.NDArray[np.float64]
    floor: npt.NDArray[np.float64]


@dataclass(frozen=True)
class Market:
    """The market price and the floor of each auction.

    Each setting is a number, the same at every step, or a pattern from
    `bidlab.patterns`, drawn once per step. A drawn value below 0 counts as 0.

    Parameters
    ----------
    market_price : float or Pattern
        The highest bid from outside the bidders; a bid must be above it to
        win. Use 0 for no outside bid.
    floor : float or Pattern, optional
        The publisher's floor; a bid must be at or above it to win.

    Raises
    ------
    ValueError
        If a setting is neither a pattern nor a finite number >= 0.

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
    [0.1, 0.1, 0.1]
    """

    market_price: Source
    floor: Source = 0.0

    def __post_init__(self) -> None:
        for name in ("market_price", "floor"):
            value = getattr(self, name)
            if isinstance(value, Pattern):
                continue

            if not is_nonnegative(value):
                raise ValueError(
                    f"{name} must be a pattern or a finite number >= 0, got {value!r}"
                )

            object.__setattr__(self, name, float(value))

    def draw(self, rng: np.random.Generator, steps: int) -> MarketDraws:
        """Draw the market price and floor of every step in a run.

        Parameters
        ----------
        rng : numpy.random.Generator
            The run's market stream.
        steps : int
            Number of auctions in the run.

        Returns
        -------
        MarketDraws
            One market price and one floor per step.

        Raises
        ------
        ValueError
            If a pattern returns the wrong shape or a non-finite value.
        """
        # Each setting has its own stream, so drawing the floor moves no price.
        price_rng, floor_rng = rng.spawn(2)
        settings = {
            "market_price": (self.market_price, price_rng),
            "floor": (self.floor, floor_rng),
        }
        drawn: dict[str, npt.NDArray[np.float64]] = {}
        for name, (source, stream) in settings.items():
            if not isinstance(source, Pattern):
                drawn[name] = np.full(steps, source)
                continue

            values = np.asarray(source.draw(stream, steps), dtype=float)
            if values.shape != (steps,) or not np.isfinite(values).all():
                raise ValueError(
                    f"{name} pattern must return {steps} finite values, "
                    f"got shape {values.shape}"
                )

            drawn[name] = np.maximum(values, 0.0)

        return MarketDraws(drawn["market_price"], drawn["floor"])
