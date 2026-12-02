"""`Market`: the price, floor, event rates and delays of each auction, and `Lift`."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from bidlab.checks import is_nonnegative
from bidlab.clock import SECONDS_PER_DAY, Time, request_times
from bidlab.features import FeatureCodes, Features
from bidlab.patterns import Pattern, Source

# Bids and prices are CPM, as in OpenRTB: one impression costs price / 1000.
IMPRESSIONS_PER_MILLE = 1000

# The highest value of each setting. The order sets each setting's stream, so
# a new setting goes last and moves no earlier draw.
_LIMITS = {
    "market_price": math.inf,
    "floor": math.inf,
    "ctr": 1.0,
    "cvr": 1.0,
    "click_delay": math.inf,
    "conversion_delay": math.inf,
}
_SETTINGS = (*_LIMITS, "features")
# The feature stream came after cvr's before the delays existed; it keeps that place.
_FEATURE_STREAM = 4
# Each finer hook, with the length of its period in seconds.
_FINER_HOOKS = {"on_hour": 3600, "on_minute": 60, "on_second": 1}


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
    >>> draws = market.draw(np.random.default_rng(0), requests_per_day=1000)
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

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Lift):
            return NotImplemented

        return self.base == other.base and self.multipliers == other.multipliers

    def __hash__(self) -> int:
        multipliers = {name: tuple(by.items()) for name, by in self.multipliers.items()}
        return hash((self.base, tuple(multipliers.items())))

    def __mul__(self, factor: float) -> "Lift":
        return Lift(self.base * factor, **self.multipliers)

    def __rmul__(self, factor: float) -> "Lift":
        return Lift(self.base * factor, **self.multipliers)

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


# init=False: the arguments take a number or an array, the fields always hold arrays.
@dataclass(frozen=True, eq=False, init=False)
class MarketDraws:
    """The time, market price, floor, event rates, delays and features of every request.

    Each array has shape ``(days, requests_per_day)``. `Market.draw` returns
    one; a market that replays logged requests builds its own. Each setting
    after ``market_price`` takes an array or one number for every request,
    and defaults as in `Market`.

    Parameters
    ----------
    time : array_like
        The second of the day at which the request arrives, in [0, 86400).
    market_price : array_like or float
        The highest bid from outside the bidders, a CPM price.
    floor : array_like or float, optional
        The publisher's floor, a CPM price.
    ctr : array_like or float, optional
        The chance a won impression is clicked.
    cvr : array_like or float, optional
        The chance a click converts.
    click_delay : array_like or float, optional
        Seconds from the auction until a click reaches the winner.
    conversion_delay : array_like or float, optional
        Seconds from the click until its conversion reaches the winner.
    features : FeatureCodes, optional
        Each feature's value per request, as a code; None, the default, means
        no features.

    Raises
    ------
    ValueError
        If an array's shape differs from ``time``'s or is not 2-D, a time is
        outside [0, 86400) or earlier than the request before it in its day,
        a price, floor or delay is negative or not finite, or a rate is
        outside [0, 1].

    Examples
    --------
    >>> import numpy as np
    >>> import bidlab as bl
    >>> market = bl.Market(market_price=0.5)
    >>> draws = market.draw(np.random.default_rng(0), requests_per_day=2, days=2)
    >>> draws.market_price.tolist(), draws.time.tolist()
    ([[0.5, 0.5], [0.5, 0.5]], [[0.0, 43200.0], [0.0, 43200.0]])

    Logged requests, with a CTR for all and the other settings left at 0:

    >>> logged = bl.MarketDraws(
    ...     time=[[3600.0, 7200.0]], market_price=[[0.4, 0.9]], ctr=0.02
    ... )
    >>> logged.ctr.tolist(), logged.floor.tolist()
    ([[0.02, 0.02]], [[0.0, 0.0]])
    """

    time: npt.NDArray[np.float64]
    market_price: npt.NDArray[np.float64]
    floor: npt.NDArray[np.float64]
    ctr: npt.NDArray[np.float64]
    cvr: npt.NDArray[np.float64]
    click_delay: npt.NDArray[np.float64]
    conversion_delay: npt.NDArray[np.float64]
    features: FeatureCodes

    def __init__(
        self,
        time: npt.ArrayLike,
        market_price: npt.ArrayLike,
        floor: npt.ArrayLike = 0.0,
        ctr: npt.ArrayLike = 0.0,
        cvr: npt.ArrayLike = 0.0,
        click_delay: npt.ArrayLike = 0.0,
        conversion_delay: npt.ArrayLike = 0.0,
        features: FeatureCodes | None = None,
    ) -> None:
        # Copies, so the caller's arrays stay writable and cannot change the draws.
        times = np.array(time, dtype=float)
        if times.ndim != 2:
            raise ValueError(
                f"time must have shape (days, requests_per_day), got {times.shape}"
            )

        if not ((times >= 0) & (times < SECONDS_PER_DAY)).all():
            raise ValueError(f"time must be in [0, {SECONDS_PER_DAY}) seconds")

        # The run delivers events by time, so a day's requests must be in order.
        if (np.diff(times, axis=1) < 0).any():
            raise ValueError("time must not decrease within a day")

        object.__setattr__(self, "time", times)
        settings = {
            "market_price": market_price,
            "floor": floor,
            "ctr": ctr,
            "cvr": cvr,
            "click_delay": click_delay,
            "conversion_delay": conversion_delay,
        }
        for name, limit in _LIMITS.items():
            array = np.array(settings[name], dtype=float)
            if array.ndim == 0:
                array = np.full(times.shape, array)

            if array.shape != times.shape:
                raise ValueError(
                    f"{name} has shape {array.shape}, but time has {times.shape}"
                )

            if not (np.isfinite(array) & (array >= 0) & (array <= limit)).all():
                bound = ">= 0" if limit == math.inf else f"in [0, {limit:g}]"
                raise ValueError(f"{name} must be finite and {bound}")

            object.__setattr__(self, name, array)

        codes = FeatureCodes({}, {}) if features is None else features
        for name, feature in codes.items():
            if feature.shape != times.shape:
                raise ValueError(
                    f"feature {name} has shape {feature.shape}, but time has "
                    f"{times.shape}"
                )

        object.__setattr__(self, "features", codes)

    def cost(self, value: float | npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return what winning every impression worth ``value`` costs, per day.

        Each won impression costs its CPM price / 1000.

        Alone against the market, a bid of ``value`` wins where it is at or
        above the floor and above the market price, and a second-price
        auction charges the higher of the two. It is what a truthful bidder
        spends in a second-price auction with no rivals and no budget.

        Parameters
        ----------
        value : float or numpy.ndarray
            The CPM value: one number, or one per request, of shape
            ``(days, requests_per_day)``.

        Returns
        -------
        numpy.ndarray
            Shape ``(days,)``: each day's sum of the price of every
            impression worth ``value``.

        Examples
        --------
        >>> import numpy as np
        >>> import bidlab as bl
        >>> market = bl.Market(market_price=0.5, floor=0.1)
        >>> draws = market.draw(np.random.default_rng(0), requests_per_day=4, days=2)
        >>> draws.cost(1.0).tolist(), draws.cost(0.5).tolist()
        ([0.002, 0.002], [0.0, 0.0])
        """
        worth = (value >= self.floor) & (value > self.market_price)
        price = np.maximum(self.market_price, self.floor)
        return np.where(worth, price, 0.0).sum(axis=-1) / IMPRESSIONS_PER_MILLE


@dataclass(eq=False)
class Market:
    """The market price, the floor, the event rates and their delays of each auction.

    Each setting is a number, the same for every request, or a pattern from
    `bidlab.patterns`, drawn once per request, or a `Lift` of either, which the
    request's features scale. A value below 0 counts as 0, and a rate above
    1 counts as 1.

    To change the settings over time, subclass it and write `on_day`,
    `on_hour`, `on_minute` or `on_second`. A hook's changes last only for its
    period: before each call, the settings go back to those of the period
    around it, such as the hour's for `on_minute`. Periods with equal
    settings are drawn together, so a hook that keeps its settings to a few
    shared objects stays fast even every second. The hooks run while the
    market is drawn, before the first auction, so they cannot see bids or
    wins.

    Parameters
    ----------
    market_price : float, Pattern or Lift
        The highest bid from outside the bidders, a CPM price, as every bid
        and price is; a bid must be above it to win. Use 0 for no outside bid.
    floor : float, Pattern or Lift, optional
        The publisher's floor, a CPM price; a bid must be at or above it to
        win.
    ctr : float, Pattern or Lift, optional
        The chance a won impression is clicked, in [0, 1]. The default, 0,
        means no clicks.
    cvr : float, Pattern or Lift, optional
        The chance a click converts, in [0, 1].
    click_delay : float, Pattern or Lift, optional
        Seconds from the auction until a click reaches the winner's
        `Bidder.on_click`. The default, 0, delivers it right after the
        auction.
    conversion_delay : float, Pattern or Lift, optional
        Seconds from the click until its conversion reaches the winner's
        `Bidder.on_conversion`. A pattern such as ``Exponential(6 * 3600)``
        gives each request its own delay.
    features : Features, optional
        The features each request shows bidders; its ``hour_bucket`` sets
        how requests spread over the day. None, the default, means no
        features and requests spread evenly.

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
    >>> draws = market.draw(np.random.default_rng(0), requests_per_day=3)
    >>> draws.floor.tolist()
    [[0.1, 0.1, 0.1]]
    >>> clicks = bl.Market(market_price=0.0, ctr=bl.patterns.Beta(1, 19))
    >>> draws = clicks.draw(np.random.default_rng(0), requests_per_day=10_000)
    >>> round(float(draws.ctr.mean()), 2)
    0.05

    A market whose price rises 1.5 times after 18:00, and doubles from the
    second day:

    >>> class Evening(bl.Market):
    ...     def on_day(self, day):
    ...         if day >= 1:
    ...             self.market_price *= 2
    ...     def on_hour(self, time):
    ...         if time.hour >= 18:
    ...             self.market_price *= 1.5
    >>> draws = Evening(market_price=0.4).draw(
    ...     np.random.default_rng(0), requests_per_day=4, days=2
    ... )
    >>> draws.market_price.round(2).tolist()
    [[0.4, 0.4, 0.4, 0.6], [0.8, 0.8, 0.8, 1.2]]
    """

    market_price: Source | Lift
    floor: Source | Lift = 0.0
    ctr: Source | Lift = 0.0
    cvr: Source | Lift = 0.0
    click_delay: Source | Lift = 0.0
    conversion_delay: Source | Lift = 0.0
    features: Features | None = None

    def __post_init__(self) -> None:
        self._check()

    def on_day(self, day: int) -> None:
        """Change the settings for one day; by default, do nothing.

        Assign ``market_price``, ``floor``, ``ctr``, ``cvr``, ``click_delay``,
        ``conversion_delay`` or ``features``. The changes last for this day
        only. New features must keep the constructor's feature names and
        values; their shares, ``hour_bucket`` shares included, may change.

        Parameters
        ----------
        day : int
            The day that starts, from 0.
        """

    def on_hour(self, time: Time) -> None:
        """Change the settings for one hour; by default, do nothing.

        It runs after `on_day`, for every hour of every day, and its changes
        last for this hour only. It may change feature shares but not the
        ``hour_bucket`` shares, which set the whole day's traffic.

        Parameters
        ----------
        time : Time
            The start of the hour: ``time.day`` and ``time.hour``.
        """

    def on_minute(self, time: Time) -> None:
        """Change the settings for one minute; by default, do nothing.

        It runs after `on_hour`, for every minute, with the same rules.

        Parameters
        ----------
        time : Time
            The start of the minute.
        """

    def on_second(self, time: Time) -> None:
        """Change the settings for one second; by default, do nothing.

        It runs after `on_minute`, for every second of every day: 86,400
        calls a day, with the same rules.

        Parameters
        ----------
        time : Time
            The start of the second.
        """

    def draw(
        self, rng: np.random.Generator, requests_per_day: int, days: int = 1
    ) -> MarketDraws:
        """Draw the time, market price, floor, event rates and delays of every request.

        `run` calls it once, before the first auction. To replay logged
        requests, override it in a subclass and return a `MarketDraws` of
        the logged values; ``rng`` can pick which rows to use.

        The hooks run first, for every period of the run. Then each set of
        equal settings draws its requests at once: from ``rng`` when the run
        has one set, as a market without hooks does, or else from its own
        child stream, in order of first use.

        Parameters
        ----------
        rng : numpy.random.Generator
            The run's market stream.
        requests_per_day : int
            Number of requests in one day.
        days : int, optional
            Number of days in the run.

        Returns
        -------
        MarketDraws
            One time, market price, floor, CTR, CVR, delay of each event and
            value of each feature per request of each day.

        Raises
        ------
        ValueError
            If a pattern returns the wrong shape or a non-finite value, or a
            hook sets an invalid setting, changes the feature names or
            values, or changes the ``hour_bucket`` shares after `on_day`.
        """
        shape = (days, requests_per_day)
        count = days * requests_per_day
        names = self.features.values if self.features else {}
        time, groups = self._run_hooks(requests_per_day, days)
        values = {name: np.empty(count) for name in _LIMITS}
        codes: dict[str, npt.NDArray[np.integer]] = {}
        # One set of settings draws from rng itself, as a market without hooks does.
        streams = [rng] if len(groups) == 1 else rng.spawn(len(groups))
        constructed = dict(zip(_SETTINGS, self._settings(), strict=True))
        try:
            for (settings, slices), stream in zip(groups.items(), streams, strict=True):
                positions = np.concatenate([np.arange(lo, hi) for lo, hi in slices])
                self._restore(dict(zip(_SETTINGS, settings, strict=True)))
                drawn, drawn_codes = self._draw_requests(stream, time[positions])
                for name, value in drawn.items():
                    values[name][positions] = value

                for name, code in drawn_codes.items():
                    codes.setdefault(name, np.empty(count, dtype=code.dtype))
                    codes[name][positions] = code
        finally:
            self._restore(constructed)

        return MarketDraws(
            time=time.reshape(shape),
            **{name: value.reshape(shape) for name, value in values.items()},
            features=FeatureCodes(
                {name: code.reshape(shape) for name, code in codes.items()}, names
            ),
        )

    def _check(self) -> None:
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
                setattr(self, name, float(source))

    def _times(self, requests_per_day: int) -> npt.NDArray[np.float64]:
        if self.features is None:
            return request_times(requests_per_day)

        return self.features.times(requests_per_day)

    def _settings(self) -> tuple[object, ...]:
        return tuple(getattr(self, name) for name in _SETTINGS)

    def _restore(self, settings: dict[str, object]) -> None:
        for name, setting in settings.items():
            setattr(self, name, setting)

    def _run_hooks(
        self, requests_per_day: int, days: int
    ) -> tuple[
        npt.NDArray[np.float64], dict[tuple[object, ...], list[tuple[int, int]]]
    ]:
        constructed = dict(zip(_SETTINGS, self._settings(), strict=True))
        names = self.features.values if self.features else {}
        finer = [
            (hook, length)
            for hook, length in _FINER_HOOKS.items()
            if getattr(type(self), hook) is not getattr(Market, hook)
        ]
        time = np.empty(days * requests_per_day)
        groups: dict[tuple[object, ...], list[tuple[int, int]]] = {}
        try:
            for day in range(days):
                self._restore(constructed)
                self.on_day(day)
                self._check_hook("on_day", names)
                day_times = self._times(requests_per_day)
                offset = day * requests_per_day
                time[offset : offset + requests_per_day] = day_times
                for settings, lo, hi in self._periods(day, day_times, finer, names):
                    groups.setdefault(settings, []).append((offset + lo, offset + hi))
        finally:
            self._restore(constructed)

        return time, groups

    def _periods(
        self,
        day: int,
        day_times: npt.NDArray[np.float64],
        finer: list[tuple[str, int]],
        names: Mapping[str, tuple[str, ...]],
    ) -> list[tuple[tuple[object, ...], int, int]]:
        day_settings = dict(zip(_SETTINGS, self._settings(), strict=True))
        length = finer[-1][1] if finer else SECONDS_PER_DAY
        starts = range(0, SECONDS_PER_DAY, length)
        edges = np.searchsorted(day_times, [*starts, SECONDS_PER_DAY]).tolist()
        around = {hook: day_settings for hook, _ in finer}
        periods = []
        for index, start in enumerate(starts):
            outer = day_settings
            for hook, hook_length in finer:
                if start % hook_length == 0:
                    self._restore(outer)
                    getattr(self, hook)(Time(day, float(start)))
                    self._check_hook(hook, names)
                    if self.features != day_settings["features"]:
                        self._check_traffic(hook, day_times)

                    around[hook] = dict(zip(_SETTINGS, self._settings(), strict=True))

                outer = around[hook]

            if edges[index] < edges[index + 1]:
                periods.append((tuple(outer.values()), edges[index], edges[index + 1]))

        return periods

    def _check_hook(self, hook: str, names: Mapping[str, tuple[str, ...]]) -> None:
        self._check()
        now = self.features.values if self.features else {}
        if now != names:
            raise ValueError(
                f"{hook} must keep the feature names and values {dict(names)}, "
                f"got {dict(now)}; give a new value share 0 from the start"
            )

    def _check_traffic(self, hook: str, day_times: npt.NDArray[np.float64]) -> None:
        if not np.array_equal(self._times(len(day_times)), day_times):
            raise ValueError(
                f"{hook} must not change the hour_bucket shares; change them in on_day"
            )

    def _draw_requests(
        self, rng: np.random.Generator, times: npt.NDArray[np.float64]
    ) -> tuple[dict[str, npt.NDArray[np.float64]], dict[str, npt.NDArray[np.integer]]]:
        count = len(times)
        streams = rng.spawn(len(_LIMITS) + 1)
        feature_stream = streams.pop(_FEATURE_STREAM)
        if self.features is None:
            names: Mapping[str, tuple[str, ...]] = {}
            codes = {}
        else:
            names = self.features.values
            codes = self.features.draw(feature_stream, times)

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

            drawn[name] = np.clip(values, 0.0, limit)

        return drawn, codes
