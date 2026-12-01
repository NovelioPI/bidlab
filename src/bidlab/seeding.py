"""`set_seed`: seed the global random generators, and `run` with ``seed=None``."""

import random

import numpy as np

MAX_SEED = np.iinfo(np.uint32).max

# Kept so that `run(seed=None)` can reuse it without reading or moving np.random.
_global_seed: int | None = None


def set_seed(seed: int) -> None:
    """Seed Python's `random` module and numpy's global generator.

    It also sets the seed of every later `run` called with ``seed=None``,
    the default. Call it when your own bidder code draws from ``random`` or
    ``np.random``, so its draws also repeat. The generators are shared by the
    whole process, so a second run continues their streams; call this again
    before each run to start it from the same state.

    Parameters
    ----------
    seed : int
        The seed, in [0, 2**32 - 1].

    Raises
    ------
    TypeError
        If ``seed`` is not an int.
    ValueError
        If ``seed`` is outside [0, 2**32 - 1].

    Examples
    --------
    >>> import numpy as np
    >>> import bidlab as bl
    >>> bl.set_seed(0)
    >>> first = np.random.rand()
    >>> bl.set_seed(0)
    >>> np.random.rand() == first
    True
    >>> market = bl.Market(market_price=0.0)
    >>> campaign = bl.Campaign(bl.Truthful(), value=1.0)
    >>> bl.run(market, [campaign], "first", requests_per_day=1).seed
    0
    """
    global _global_seed
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")

    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be in [0, {MAX_SEED}], got {seed}")

    random.seed(seed)
    np.random.seed(seed)
    _global_seed = int(seed)


def get_seed(seed: int | None) -> int:
    """Return the seed a run uses.

    Parameters
    ----------
    seed : int or None
        The seed passed to `run`.

    Returns
    -------
    int
        ``seed`` when it is set; else the last `set_seed` seed; else
        fresh entropy from the operating system.
    """
    if seed is not None:
        return seed

    if _global_seed is not None:
        return _global_seed

    entropy = np.random.SeedSequence().entropy

    assert isinstance(entropy, int)
    return entropy
