"""`Market`: the price, floor and event rates of each auction, and `Lift`."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from bidlab.checks import is_nonnegative
from bidlab.features import FeatureCodes, Features
from bidlab.patterns import Pattern, Source

# The highest value of each setting. The order sets each setting's stream, so
# a new setting goes last and moves no earlier draw.
_LIMITS = {"market_price": math.inf, "floor": math.inf, "ctr": 1.0, "cvr": 1.0}


class Lift:
    """A market setting that a request's features scale.

    Each feature value given multiplies the base; a value not given leaves
    it as it is. The multipliers of different features stack.

    Parameters
    ----------
    base : float or Pattern
        The setting before any multiplier: a number or a pattern.
    **multipliers : Mapping[str, float]
        One feature per keyword: a dict of value → multiplier, each a finite
        number >= 0. The market's `Features` must have the feature and the
        values.

    Raises
    ------
    ValueError
        If a multiplier is not a finite number >= 0.

    Examples
    --------
    Mobile requests click 1.5 times as often:

    >>> import numpy as np
    >>> import bidlab as bl
    >>> market = bl.Market(
    ...     market_price=0.0,
    ...     ctr=bl.Lift(0.02, device={"mobile": 1.5}),
    ...     features=bl.Features(device={"mobile": 0.5, "desktop": 0.5}),
    ... )
    >>> draws = market.draw(np.random.default_rng(0), steps=1000)
    >>> sorted(set(draws.ctr.ravel().round(3).tolist()))
    [0.02, 0.03]
    """

    def __init__(self, base: Source, **multipliers: Mapping[str, float]) -> None:
        for name, by_value in multipliers.items():
            for value, multiplier in by_value.items():
                if not is_nonnegative(multiplier):
                    raise ValueError(
                        f"multiplier of {name}={value!r} must be a finite number "
                        f">= 0, got {multiplier!r}"
                    )

        self.base = base
        self.multipliers: Mapping[str, Mapping[str, float]] = MappingProxyType(
            {
                name: MappingProxyType(
                    {value: float(m) for value, m in by_value.items()}
                )
                for name, by_value in multipliers.items()
            }
        )

    def _check(self, name: str, features: Features | None) -> None:
        if features is None:
            raise ValueError(f"{name} is a Lift, so the market needs features")

        known = features.values
        for feature, by_value in self.multipliers.items():
            if feature not in known:
                raise ValueError(
                    f"{name} lifts feature {feature!r}, which features lacks"
                )

            unknown = set(by_value) - set(known[feature])
            if unknown:
                raise ValueError(
                    f"{name} lifts {feature} values {sorted(unknown)}, which are "
                    f"not in {known[feature]}"
                )


@dataclass(frozen=True, eq=False)
class MarketDraws:
    """The market price, floor, event rates and features of every step in a run.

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
    features : FeatureCodes
        Each feature's value per step, as a code; empty without `Features`.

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
    features: FeatureCodes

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
    `bidlab.patterns`, drawn once per step, or a `Lift` of either, which the
    request's features scale. A value below 0 counts as 0, and a rate above
    1 counts as 1.

    Parameters
    ----------
    market_price : float, Pattern or Lift
        The highest bid from outside the bidders; a bid must be above it to
        win. Use 0 for no outside bid.
    floor : float, Pattern or Lift, optional
        The publisher's floor; a bid must be at or above it to win.
    ctr : float, Pattern or Lift, optional
        The chance a won impression is clicked, in [0, 1]. The default, 0,
        means no clicks.
    cvr : float, Pattern or Lift, optional
        The chance a click converts, in [0, 1].
    features : Features, optional
        The features each request shows bidders. None, the default, means
        no features.

    Raises
    ------
    ValueError
        If a setting or its `Lift` base is neither a pattern nor a finite
        number >= 0, a rate is above 1, or a `Lift` names a feature or
        value that ``features`` does not have.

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

    market_price: Source | Lift
    floor: Source | Lift = 0.0
    ctr: Source | Lift = 0.0
    cvr: Source | Lift = 0.0
    features: Features | None = None

    def __post_init__(self) -> None:
        for name, limit in _LIMITS.items():
            setting = getattr(self, name)
            if isinstance(setting, Lift):
                setting._check(name, self.features)
                source = setting.base
            else:
                source = setting

            if isinstance(source, Pattern):
                continue

            if not is_nonnegative(source) or source > limit:
                raise ValueError(
                    f"{name} must be a pattern or a finite number in [0, {limit:g}],"
                    f" got {source!r}"
                )

            if not isinstance(setting, Lift):
                object.__setattr__(self, name, float(source))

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
            One market price, floor, CTR, CVR and value of each feature per
            step of each episode.

        Raises
        ------
        ValueError
            If a pattern returns the wrong shape or a non-finite value.
        """
        *streams, feature_stream = rng.spawn(len(_LIMITS) + 1)
        count = episodes * steps
        names = self.features.values if self.features else {}
        codes = self.features.draw(feature_stream, count) if self.features else {}
        drawn: dict[str, npt.NDArray[np.float64]] = {}
        for (name, limit), stream in zip(_LIMITS.items(), streams, strict=True):
            setting = getattr(self, name)
            source = setting.base if isinstance(setting, Lift) else setting
            if isinstance(source, Pattern):
                values = np.asarray(source.draw(stream, count), dtype=float)
                if values.shape != (count,) or not np.isfinite(values).all():
                    raise ValueError(
                        f"{name} pattern must return {count} finite values, "
                        f"got shape {values.shape}"
                    )
            else:
                values = np.full(count, source, dtype=float)

            if isinstance(setting, Lift):
                for feature, by_value in setting.multipliers.items():
                    lookup = [by_value.get(value, 1.0) for value in names[feature]]
                    values = values * np.array(lookup)[codes[feature]]

            drawn[name] = np.clip(values, 0.0, limit).reshape(episodes, steps)

        return MarketDraws(
            **drawn,
            features=FeatureCodes(
                {name: code.reshape(episodes, steps) for name, code in codes.items()},
                names,
            ),
        )
