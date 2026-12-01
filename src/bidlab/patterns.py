"""Patterns: how a market draws a value, such as a price or a floor.

Each pattern copies the numpy `numpy.random.Generator` method of the same
name and parameters, so ``bl.patterns.Beta(2, 30)`` draws as ``rng.beta(2, 30)``
does.

| Pattern | Draws |
|---|---|
| `Beta(a, b)` | A rate in (0, 1), with mean a / (a + b) |
| `LogNormal(mean, sigma)` | A positive price with a right tail; its median is exp(mean) |
| `Uniform(low, high)` | A value evenly in [low, high) |
| `Normal(loc, scale)` | A value around ``loc`` |

numpy checks each built-in pattern's parameters when it is built. A NaN or
infinite parameter passes that check; `bidlab.Market` rejects the NaN or
infinite values it then draws.

For a distribution of your own, subclass `Pattern` and write ``draw``.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import override

import numpy as np
import numpy.typing as npt

type Source = float | Pattern


class Pattern(ABC):
    """A distribution the market draws values from.

    Examples
    --------
    A pattern of your own, which draws a price of 0.1 or 0.5:

    >>> import numpy as np
    >>> import bidlab as bl
    >>> class TwoPrices(bl.patterns.Pattern):
    ...     def draw(self, rng, count):
    ...         return rng.choice([0.1, 0.5], size=count)
    >>> sorted(set(TwoPrices().draw(np.random.default_rng(0), 100).tolist()))
    [0.1, 0.5]
    """

    def __post_init__(self) -> None:
        # numpy checks the parameters even on an empty draw, which moves no stream.
        self.draw(np.random.default_rng(0), 0)

    @abstractmethod
    def draw(self, rng: np.random.Generator, count: int) -> npt.NDArray[np.float64]:
        """Return ``count`` independent values drawn from ``rng``.

        The market draws a whole run's values in one call, since one call per
        request is up to 300 times slower. Draw only from ``rng``, so runs repeat
        with their seed.

        Parameters
        ----------
        rng : numpy.random.Generator
            The market's stream for this value.
        count : int
            How many values to return.

        Returns
        -------
        numpy.ndarray
            Shape ``(count,)``.
        """


@dataclass(frozen=True)
class Beta(Pattern):
    """Draw as ``rng.beta(a, b)``: a rate in (0, 1) with mean a / (a + b).

    Parameters
    ----------
    a, b : float
        Shape parameters, both > 0. A larger a + b keeps draws closer to the
        mean.

    Raises
    ------
    ValueError
        From numpy, if ``a`` or ``b`` is <= 0.

    Examples
    --------
    >>> import numpy as np
    >>> import bidlab as bl
    >>> rates = bl.patterns.Beta(1, 19).draw(np.random.default_rng(0), 10_000)
    >>> round(float(rates.mean()), 2)
    0.05
    """

    a: float
    b: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "a", float(self.a))
        object.__setattr__(self, "b", float(self.b))
        super().__post_init__()

    @override
    def draw(self, rng: np.random.Generator, count: int) -> npt.NDArray[np.float64]:
        return np.asarray(rng.beta(self.a, self.b, size=count), dtype=float)


@dataclass(frozen=True)
class LogNormal(Pattern):
    """Draw as ``rng.lognormal(mean, sigma)``: a positive value with a right tail.

    ``mean`` and ``sigma`` belong to the value's logarithm, so the median is
    exp(mean): a median price of 0.2 is ``LogNormal(math.log(0.2), sigma)``.

    Parameters
    ----------
    mean : float, optional
        Mean of the logarithm.
    sigma : float, optional
        Standard deviation of the logarithm, >= 0; 0 draws a constant
        exp(mean).

    Raises
    ------
    ValueError
        From numpy, if ``sigma`` < 0.

    Examples
    --------
    >>> import math
    >>> import numpy as np
    >>> import bidlab as bl
    >>> price = bl.patterns.LogNormal(math.log(0.2), 0.35)
    >>> round(float(np.median(price.draw(np.random.default_rng(0), 10_000))), 2)
    0.2
    """

    mean: float = 0.0
    sigma: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "mean", float(self.mean))
        object.__setattr__(self, "sigma", float(self.sigma))
        super().__post_init__()

    @override
    def draw(self, rng: np.random.Generator, count: int) -> npt.NDArray[np.float64]:
        return np.asarray(rng.lognormal(self.mean, self.sigma, size=count), dtype=float)


@dataclass(frozen=True)
class Uniform(Pattern):
    """Draw as ``rng.uniform(low, high)``: a value evenly in [low, high).

    Parameters
    ----------
    low, high : float, optional
        The range, with ``low`` <= ``high``.

    Raises
    ------
    ValueError
        From numpy, if ``low`` > ``high``.

    Examples
    --------
    >>> import numpy as np
    >>> import bidlab as bl
    >>> floors = bl.patterns.Uniform(0, 0.1).draw(np.random.default_rng(0), 1000)
    >>> bool(((floors >= 0) & (floors < 0.1)).all())
    True
    """

    low: float = 0.0
    high: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "low", float(self.low))
        object.__setattr__(self, "high", float(self.high))
        super().__post_init__()

    @override
    def draw(self, rng: np.random.Generator, count: int) -> npt.NDArray[np.float64]:
        return np.asarray(rng.uniform(self.low, self.high, size=count), dtype=float)


@dataclass(frozen=True)
class Normal(Pattern):
    """Draw as ``rng.normal(loc, scale)``: a value around ``loc``.

    Parameters
    ----------
    loc : float, optional
        The mean.
    scale : float, optional
        The standard deviation, >= 0.

    Raises
    ------
    ValueError
        From numpy, if ``scale`` < 0.

    Examples
    --------
    >>> import numpy as np
    >>> import bidlab as bl
    >>> ages = bl.patterns.Normal(35, 10).draw(np.random.default_rng(0), 10_000)
    >>> round(float(ages.mean()))
    35
    """

    loc: float = 0.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "loc", float(self.loc))
        object.__setattr__(self, "scale", float(self.scale))
        super().__post_init__()

    @override
    def draw(self, rng: np.random.Generator, count: int) -> npt.NDArray[np.float64]:
        return np.asarray(rng.normal(self.loc, self.scale, size=count), dtype=float)
