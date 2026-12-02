"""Single-slot auctions that pick a winner and a price from the bids."""

from collections.abc import Sequence
from typing import Literal

import numpy as np

NO_WINNER = -1
"""The winner index of an auction that no campaign won."""

type Auction = Literal["first", "second"]
"""``"first"``: the winner pays its bid. ``"second"``: it pays the next price."""


def pick_winner(
    auction: Auction,
    bids: Sequence[float],
    rng: np.random.Generator,
    *,
    floor: float,
    market_price: float,
) -> tuple[int, float]:
    """Pick the winner and the price it pays.

    The highest bid wins when it is at or above the floor and above the
    market price. Ties are broken at random. In a ``"first"`` auction the
    winner pays its bid; in a ``"second"`` auction it pays the highest of the
    next bid, the floor and the market price.

    Parameters
    ----------
    auction : {"first", "second"}
        Which price the winner pays.
    bids : Sequence[float]
        One bid per bidder.
    rng : numpy.random.Generator
        Breaks ties between equal highest bids.
    floor : float
        The lowest bid that can win.
    market_price : float
        The highest bid from outside the bidders; a bid must be above it to
        win.

    Returns
    -------
    winner : int
        Index of the winning bid, or -1 when no bid can win.
    price : float
        Price the winner pays; 0 when there is no winner.

    Examples
    --------
    >>> import numpy as np
    >>> from bidlab.auctions import pick_winner
    >>> bids = [0.5, 0.3]
    >>> pick_winner("first", bids, np.random.default_rng(0), floor=0.1, market_price=0.0)
    (0, 0.5)
    >>> pick_winner("second", bids, np.random.default_rng(0), floor=0.1, market_price=0.0)
    (0, 0.3)
    """
    top = max(bids)
    if top < floor or top <= market_price:
        return NO_WINNER, 0.0

    tied = [index for index, bid in enumerate(bids) if bid == top]
    winner = int(rng.choice(tied)) if len(tied) > 1 else tied[0]
    if auction == "first":
        return winner, float(top)

    second = sorted(bids)[-2] if len(bids) > 1 else floor
    return winner, float(max(second, floor, market_price))
