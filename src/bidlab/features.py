"""`Features`: what each request shows every bidder, and `FeatureCodes`, its record."""

from collections.abc import Iterator, Mapping, Sequence
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from bidlab.checks import is_nonnegative

# Shares are often typed as decimals, such as 0.7 and 0.3, whose float sum
# misses 1 in the last digits.
_SHARE_ROUNDING = 1e-9

type Shares = Mapping[str, float] | int | Sequence[float]


class Features:
    """The category features of each request, drawn once per step.

    Each feature has a fixed list of values, and each request gets one value
    of each feature, drawn by the values' shares. Every bidder sees the same
    values, in ``request.features``. A `Lift` makes a market setting depend
    on them.

    Parameters
    ----------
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
        number >= 0, the shares do not sum to 1, or two values are the same.
    TypeError
        If a feature has none of the three forms.

    Examples
    --------
    >>> import bidlab as bl
    >>> features = bl.Features(device={"mobile": 0.7, "desktop": 0.3}, zone=2)
    >>> features.values["zone"]
    ('zone_1', 'zone_2')
    """

    def __init__(self, **shares: Shares) -> None:
        if not shares:
            raise ValueError("Features needs at least one feature")

        values: dict[str, tuple[str, ...]] = {}
        self._shares: dict[str, npt.NDArray[np.float64]] = {}
        for name, spec in shares.items():
            if isinstance(spec, Mapping):
                names = tuple(str(value) for value in spec)
                numbers = list(spec.values())
            elif isinstance(spec, int) and not isinstance(spec, bool):
                if spec < 1:
                    raise ValueError(
                        f"feature {name!r}: count must be >= 1, got {spec}"
                    )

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
                    f"feature {name!r}: shares must be finite numbers >= 0, "
                    f"got {numbers}"
                )

            if abs(sum(numbers) - 1.0) > _SHARE_ROUNDING:
                raise ValueError(
                    f"feature {name!r}: shares must sum to 1, got {sum(numbers)}"
                )

            if len(set(names)) != len(names):
                raise ValueError(f"feature {name!r}: values must differ, got {names}")

            values[name] = names
            self._shares[name] = np.array(numbers, dtype=float)

        self.values: Mapping[str, tuple[str, ...]] = MappingProxyType(values)

    def draw(
        self, rng: np.random.Generator, count: int
    ) -> dict[str, npt.NDArray[np.integer]]:
        """Draw ``count`` requests' values of each feature.

        Parameters
        ----------
        rng : numpy.random.Generator
            The run's feature stream.
        count : int
            Number of requests.

        Returns
        -------
        dict of str to numpy.ndarray
            Each feature's values as codes: the index of the value in
            ``values[name]``.

        Examples
        --------
        >>> import numpy as np
        >>> import bidlab as bl
        >>> features = bl.Features(device={"mobile": 1.0, "desktop": 0.0})
        >>> features.draw(np.random.default_rng(0), 3)["device"].tolist()
        [0, 0, 0]
        """
        # Each feature has its own stream, so adding one moves no other.
        streams = rng.spawn(len(self.values))
        codes: dict[str, npt.NDArray[np.integer]] = {}
        for (name, shares), stream in zip(self._shares.items(), streams, strict=True):
            # The smallest integer type, since a long run holds one code per step.
            dtype = np.min_scalar_type(len(shares) - 1)
            codes[name] = stream.choice(len(shares), size=count, p=shares).astype(dtype)

        return codes


class FeatureCodes(Mapping[str, npt.NDArray[np.integer]]):
    """Each feature's value at every step, as a code: a mapping of name → array.

    ``codes["zone"]`` is an array of shape ``(episodes, steps)``; each entry
    is the index of the step's value among the feature's values. `decode`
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
    >>> log = bl.run(market, [bl.Campaign(bl.Truthful(), value=1.0)], "second", steps=2)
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

    def decode(self, name: str) -> npt.NDArray[np.str_]:
        """Return a feature's value names at every step.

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

    def at(self, episode: int, step: int) -> Mapping[str, str]:
        """Return each feature's value name at one step.

        Parameters
        ----------
        episode : int
            The episode.
        step : int
            The step in that episode.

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
                name: self._values[name][code[episode, step]]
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
