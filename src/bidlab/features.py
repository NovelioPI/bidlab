"""`Features`: what each request shows every bidder, and `FeatureCodes`, its record."""

from collections.abc import Iterator, Mapping, Sequence
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from bidlab.checks import is_nonnegative
from bidlab.clock import SECONDS_PER_DAY, request_times

# Shares are often typed as decimals, such as 0.7 and 0.3, whose float sum
# misses 1 in the last digits.
_SHARE_ROUNDING = 1e-9
_HOURS_PER_DAY = 24
_HOUR_BUCKET = "hour_bucket"

type Shares = Mapping[str, float] | int | Sequence[float]


class Features:
    """The category features of each request.

    Each feature has a fixed list of values, and each request gets one value
    of each feature, drawn by the values' shares. Every bidder sees the same
    values, in ``request.features``. A `Lift` makes a market setting depend
    on them.

    Parameters
    ----------
    hour_bucket : int or Sequence[float], optional
        A predefined feature that splits the day into equal buckets of hours,
        named such as ``"18-24"``: an int n for n buckets with equal shares,
        or a list of shares. Its shares set how each day's requests spread
        over the buckets, and its count must divide 24. A request's bucket
        comes from its time, not from a draw, and it comes last in
        ``values``. None, the default, means no hour buckets and requests
        spread evenly over the day.
    **shares : Mapping[str, float], int or Sequence[float]
        One feature per keyword, in one of three forms:

        - A dict of value → share, such as ``{"mobile": 0.7, "desktop": 0.3}``.
        - An int n: n values named ``<name>_1`` to ``<name>_n``, with equal
          shares.
        - A list of shares: values named as for an int.

    Attributes
    ----------
    values : Mapping[str, tuple[str, ...]]
        Each feature's values, in the order given.

    Raises
    ------
    ValueError
        If there is no feature, a count is < 1, a share is not a finite
        number >= 0, the shares do not sum to 1, two values are the same, or
        the number of hour buckets does not divide 24.
    TypeError
        If a feature has none of the three forms, or ``hour_bucket`` is a
        dict.

    Examples
    --------
    >>> import bidlab as bl
    >>> features = bl.Features(device={"mobile": 0.7, "desktop": 0.3}, zone=2)
    >>> features.values["zone"]
    ('zone_1', 'zone_2')
    >>> bl.Features(hour_bucket=[0.1, 0.2, 0.3, 0.4]).values["hour_bucket"]
    ('00-06', '06-12', '12-18', '18-24')
    """

    def __init__(
        self, *, hour_bucket: int | Sequence[float] | None = None, **shares: Shares
    ) -> None:
        if hour_bucket is None and not shares:
            raise ValueError("Features needs at least one feature")

        values: dict[str, tuple[str, ...]] = {}
        self._shares: dict[str, npt.NDArray[np.float64]] = {}
        for name, spec in shares.items():
            values[name], numbers = _parse(name, spec)
            self._shares[name] = np.array(numbers, dtype=float)

        self._hour_shares: npt.NDArray[np.float64] | None = None
        if hour_bucket is not None:
            if isinstance(hour_bucket, Mapping):
                raise TypeError("hour_bucket must be an int or a list of shares")

            _, numbers = _parse(_HOUR_BUCKET, hour_bucket)
            values[_HOUR_BUCKET] = _hour_names(len(numbers))
            self._hour_shares = np.array(numbers, dtype=float)

        self.values: Mapping[str, tuple[str, ...]] = MappingProxyType(values)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Features):
            return NotImplemented

        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def times(self, requests_per_day: int) -> npt.NDArray[np.float64]:
        """Return the second of the day at which each request arrives.

        Parameters
        ----------
        requests_per_day : int
            Number of requests in one day.

        Returns
        -------
        numpy.ndarray
            Shape ``(requests_per_day,)``: spread by the ``hour_bucket``
            shares, or evenly without ``hour_bucket``.

        Examples
        --------
        >>> import bidlab as bl
        >>> bl.Features(hour_bucket=[0.0, 1.0]).times(2).tolist()
        [43200.0, 64800.0]
        """
        if self._hour_shares is None:
            return request_times(requests_per_day)

        return request_times(requests_per_day, self._hour_shares.tolist())

    def draw(
        self, rng: np.random.Generator, times: npt.NDArray[np.float64]
    ) -> dict[str, npt.NDArray[np.integer]]:
        """Draw each request's value of each feature.

        Parameters
        ----------
        rng : numpy.random.Generator
            The feature stream.
        times : numpy.ndarray
            Each request's seconds since midnight, shape ``(count,)``; they
            set the ``hour_bucket`` codes.

        Returns
        -------
        dict of str to numpy.ndarray
            Each feature's values as codes of shape ``(count,)``: the index
            of the value in ``values[name]``.

        Examples
        --------
        >>> import numpy as np
        >>> import bidlab as bl
        >>> features = bl.Features(device={"mobile": 1.0, "desktop": 0.0}, hour_bucket=2)
        >>> codes = features.draw(np.random.default_rng(0), features.times(4))
        >>> codes["device"].tolist(), codes["hour_bucket"].tolist()
        ([0, 0, 0, 0], [0, 0, 1, 1])
        """
        # Each drawn feature has its own stream, so adding one moves no other.
        streams = rng.spawn(len(self._shares))
        codes: dict[str, npt.NDArray[np.integer]] = {}
        for (name, shares), stream in zip(self._shares.items(), streams, strict=True):
            drawn = stream.choice(len(shares), size=len(times), p=shares)
            codes[name] = _smallest(drawn, len(shares))

        if self._hour_shares is not None:
            count = len(self._hour_shares)
            bucket = np.minimum(times // (SECONDS_PER_DAY / count), count - 1)
            codes[_HOUR_BUCKET] = _smallest(bucket, count)

        return codes

    def _key(self) -> tuple[object, ...]:
        shares = {name: tuple(share.tolist()) for name, share in self._shares.items()}
        hours = None if self._hour_shares is None else tuple(self._hour_shares.tolist())
        return (tuple(self.values.items()), tuple(shares.items()), hours)


class FeatureCodes(Mapping[str, npt.NDArray[np.integer]]):
    """Each feature's value at every request, as a code: a mapping of name → array.

    ``codes["zone"]`` is an array of shape ``(days, requests_per_day)``; each
    entry is the index of the request's value among the feature's values. `decode`
    gives the value names, and `info` prints which code is which value.

    Parameters
    ----------
    codes : Mapping[str, numpy.ndarray]
        Each feature's codes.
    values : Mapping[str, tuple[str, ...]]
        Each feature's values, in code order.

    Raises
    ------
    ValueError
        If ``codes`` and ``values`` do not name the same features.

    Examples
    --------
    >>> import bidlab as bl
    >>> market = bl.Market(
    ...     market_price=0.0, features=bl.Features(device={"mobile": 1.0, "desktop": 0.0})
    ... )
    >>> log = bl.run(market, [bl.Campaign(bl.Truthful(), value=1.0)], "second", requests_per_day=2)
    >>> log.features["device"].tolist()
    [[0, 0]]
    >>> log.features.decode("device").tolist()
    [['mobile', 'mobile']]
    >>> dict(log.features.at(0, 1))
    {'device': 'mobile'}
    >>> log.features.info()
    feature  values
    device   0=mobile, 1=desktop
    >>> log.features
    FeatureCodes(['device'])
    """

    def __init__(
        self,
        codes: Mapping[str, npt.NDArray[np.integer]],
        values: Mapping[str, tuple[str, ...]],
    ) -> None:
        if set(codes) != set(values):
            raise ValueError(
                f"codes and values must name the same features, got {sorted(codes)} "
                f"and {sorted(values)}"
            )

        self._codes = dict(codes)
        self._values = dict(values)

    def __getitem__(self, name: str) -> npt.NDArray[np.integer]:
        return self._codes[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._codes)

    def __len__(self) -> int:
        return len(self._codes)

    def __repr__(self) -> str:
        return f"FeatureCodes({list(self._codes)})"

    def names(self, name: str) -> tuple[str, ...]:
        """Return a feature's value names in code order.

        Parameters
        ----------
        name : str
            The feature.

        Returns
        -------
        tuple of str
            Code ``i`` stands for the ``i``-th name.

        Examples
        --------
        >>> import numpy as np
        >>> from bidlab.features import FeatureCodes
        >>> codes = FeatureCodes({"zone": np.array([[1, 0]])}, {"zone": ("news", "video")})
        >>> codes.names("zone")
        ('news', 'video')
        """
        return self._values[name]

    def decode(self, name: str) -> npt.NDArray[np.str_]:
        """Return a feature's value names at every request.

        Parameters
        ----------
        name : str
            The feature.

        Returns
        -------
        numpy.ndarray
            The value names, in the shape of ``self[name]``.

        Examples
        --------
        >>> import numpy as np
        >>> from bidlab.features import FeatureCodes
        >>> codes = FeatureCodes({"zone": np.array([[1, 0]])}, {"zone": ("news", "video")})
        >>> codes.decode("zone").tolist()
        [['video', 'news']]
        """
        return np.array(self._values[name])[self._codes[name]]

    def at(self, day: int, request: int) -> Mapping[str, str]:
        """Return each feature's value name at one request.

        Parameters
        ----------
        day : int
            The day.
        request : int
            The request's index in that day.

        Returns
        -------
        Mapping[str, str]
            A read-only mapping of feature → value name, as a `Request` holds.

        Examples
        --------
        >>> import numpy as np
        >>> from bidlab.features import FeatureCodes
        >>> codes = FeatureCodes({"zone": np.array([[1, 0]])}, {"zone": ("news", "video")})
        >>> dict(codes.at(0, 0))
        {'zone': 'video'}
        """
        return MappingProxyType(
            {
                name: self._values[name][code[day, request]]
                for name, code in self._codes.items()
            }
        )

    def info(self) -> None:
        """Print each feature's codes and the values they stand for.

        Examples
        --------
        >>> import numpy as np
        >>> from bidlab.features import FeatureCodes
        >>> FeatureCodes({}, {}).info()
        no features
        """
        if not self._values:
            print("no features")
            return

        width = max(len("feature"), *(len(name) for name in self._values))
        print(f"{'feature':<{width}}  values")
        for name, values in self._values.items():
            codes = ", ".join(f"{code}={value}" for code, value in enumerate(values))
            print(f"{name:<{width}}  {codes}")


def _parse(name: str, spec: Shares) -> tuple[tuple[str, ...], list[float]]:
    if isinstance(spec, Mapping):
        names = tuple(str(value) for value in spec)
        numbers = list(spec.values())
    elif isinstance(spec, int) and not isinstance(spec, bool):
        if spec < 1:
            raise ValueError(f"feature {name!r}: count must be >= 1, got {spec}")

        names = tuple(f"{name}_{i}" for i in range(1, spec + 1))
        numbers = [1.0 / spec] * spec
    elif isinstance(spec, Sequence) and not isinstance(spec, str):
        names = tuple(f"{name}_{i}" for i in range(1, len(spec) + 1))
        numbers = list(spec)
    else:
        raise TypeError(
            f"feature {name!r} must be a dict of shares, an int or a list "
            f"of shares, got {type(spec).__name__}"
        )

    if not numbers or not all(is_nonnegative(share) for share in numbers):
        raise ValueError(
            f"feature {name!r}: shares must be finite numbers >= 0, got {numbers}"
        )

    if abs(sum(numbers) - 1.0) > _SHARE_ROUNDING:
        raise ValueError(f"feature {name!r}: shares must sum to 1, got {sum(numbers)}")

    if len(set(names)) != len(names):
        raise ValueError(f"feature {name!r}: values must differ, got {names}")

    return names, numbers


def _hour_names(count: int) -> tuple[str, ...]:
    if _HOURS_PER_DAY % count:
        divisors = [n for n in range(1, _HOURS_PER_DAY + 1) if _HOURS_PER_DAY % n == 0]
        raise ValueError(
            f"hour_bucket must have a count that divides 24, one of {divisors}, "
            f"got {count}"
        )

    width = _HOURS_PER_DAY // count
    return tuple(f"{i * width:02d}-{(i + 1) * width:02d}" for i in range(count))


def _smallest(codes: npt.NDArray[np.number], count: int) -> npt.NDArray[np.integer]:
    # A long run holds one code per request, so each takes the fewest bytes.
    return codes.astype(np.min_scalar_type(count - 1))
