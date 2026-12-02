"""Input checks shared by several modules."""

import math
import numbers
from typing import TypeGuard


def is_nonnegative(value: object) -> TypeGuard[float]:
    """Return whether ``value`` is a finite real number >= 0.

    A bool is not a number here, though Python counts it as an int.

    Parameters
    ----------
    value : object
        The input to check: a Python or numpy int or float passes.

    Returns
    -------
    bool
        True for a finite number >= 0; False for anything else.
    """
    if type(value) is float:
        return 0.0 <= value < math.inf

    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return False

    number = float(value)
    return math.isfinite(number) and number >= 0
