"""The clock: `Time`, a moment in a run, and when each request of a day arrives."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

SECONDS_PER_DAY = 86_400

_SECONDS_PER_HOUR = 3600
_SECONDS_PER_MINUTE = 60


@dataclass(frozen=True)
class Time:
    """A moment in a run: the day, and the second of that day.

    A run has no calendar date: its days count from 0.

    Parameters
    ----------
    day : int
        The day, from 0.
    now_s : float
        Seconds since midnight, in [0, 86400).

    Raises
    ------
    ValueError
        If ``day`` is not an int >= 0, or ``now_s`` is outside [0, 86400).

    Examples
    --------
    >>> import bidlab as bl
    >>> time = bl.Time(day=1, now_s=66_630.5)
    >>> time.hour, time.minute, time.second
    (18, 30, 30)
    """

    day: int
    now_s: float

    def __post_init__(self) -> None:
        if isinstance(self.day, bool) or not isinstance(self.day, int) or self.day < 0:
            raise ValueError(f"day must be an int >= 0, got {self.day!r}")

        # A negated check also catches NaN, which fails every comparison.
        if not 0 <= self.now_s < SECONDS_PER_DAY:
            raise ValueError(f"now_s must be in [0, 86400), got {self.now_s!r}")

        object.__setattr__(self, "now_s", float(self.now_s))

    @property
    def hour(self) -> int:
        """The hour of the day, from 0 to 23."""
        return int(self.now_s // _SECONDS_PER_HOUR)

    @property
    def minute(self) -> int:
        """The minute of the hour, from 0 to 59."""
        return int(self.now_s % _SECONDS_PER_HOUR // _SECONDS_PER_MINUTE)

    @property
    def second(self) -> int:
        """The whole second of the minute, from 0 to 59."""
        return int(self.now_s % _SECONDS_PER_MINUTE)


def request_times(
    requests_per_day: int, shares: Sequence[float] = (1.0,)
) -> npt.NDArray[np.float64]:
    """Return the second of the day at which each request arrives.

    The day splits into ``len(shares)`` equal buckets, and each bucket gets
    its share of the requests, spread evenly inside it. The times are the
    same every day, with no random draw.

    Parameters
    ----------
    requests_per_day : int
        Number of requests in one day, >= 1.
    shares : sequence of float, optional
        Each bucket's share of the requests: numbers >= 0 that sum to 1. The
        default, one bucket, spreads the requests evenly over the day.

    Returns
    -------
    numpy.ndarray
        Shape ``(requests_per_day,)``: increasing times in [0, 86400).

    Examples
    --------
    >>> from bidlab.clock import request_times
    >>> request_times(4).tolist()
    [0.0, 21600.0, 43200.0, 64800.0]
    >>> request_times(4, shares=[0.25, 0.75]).tolist()
    [0.0, 43200.0, 57600.0, 72000.0]
    """
    weights = np.asarray(shares, dtype=float) / np.sum(shares)
    width = SECONDS_PER_DAY / len(weights)
    # In request counts, so even traffic gives exact times: i * 86400 / n.
    starts = requests_per_day * np.concatenate(([0.0], np.cumsum(weights)))
    index = np.arange(requests_per_day, dtype=float)
    # side="right" never picks a bucket with share 0, whose start repeats.
    bucket = np.searchsorted(starts, index, side="right") - 1
    bucket = np.minimum(bucket, len(weights) - 1)
    within = (index - starts[bucket]) * width / (requests_per_day * weights[bucket])
    return bucket * width + within
