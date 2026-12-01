"""`run`: the auction loop, and `RunLog`, what it records."""

import copy
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from bidlab.auctions import NO_WINNER, Auction, pick_winner
from bidlab.bidders import Bidder, Request, Result
from bidlab.checks import is_nonnegative
from bidlab.market import Market
from bidlab.seeding import get_seed


@dataclass(frozen=True, eq=False)
class RunLog:
    """What a run recorded, one row per auction.

    The arrays are read-only.

    Parameters
    ----------
    seed : int
        The run's seed.
    bids : numpy.ndarray
        Shape ``(steps, bidders)``.
    winner : numpy.ndarray
        Shape ``(steps,)``: the winning bidder's index, or -1 when no bidder
        won.
    price : numpy.ndarray
        Shape ``(steps,)``: the price the winner paid; 0 without a winner.
    market_price : numpy.ndarray
        Shape ``(steps,)``.
    floor : numpy.ndarray
        Shape ``(steps,)``: the market's floor.

    Examples
    --------
    >>> import bidlab as bl
    >>> log = bl.run(
    ...     bl.Market(market_price=0.0), [bl.Truthful(1.0)], "second", steps=3
    ... )
    >>> log.bids.shape, log.price.tolist()
    ((3, 1), [0.0, 0.0, 0.0])
    """

    seed: int
    bids: npt.NDArray[np.float64]
    winner: npt.NDArray[np.int64]
    price: npt.NDArray[np.float64]
    market_price: npt.NDArray[np.float64]
    floor: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        for array in (
            self.bids,
            self.winner,
            self.price,
            self.market_price,
            self.floor,
        ):
            array.flags.writeable = False


def run(
    market: Market,
    bidders: Sequence[Bidder],
    auction: Auction,
    steps: int,
    seed: int | None = None,
) -> RunLog:
    """Run ``steps`` auctions between the bidders and the market.

    Each run works on a deep copy of the bidders, so the same objects can
    start several runs from scratch. It never draws from or reseeds the global
    ``random`` or ``np.random`` generators.

    Parameters
    ----------
    market : Market
        Draws each auction's market price and floor.
    bidders : sequence of Bidder
        The bidders; their order sets their index in the log.
    auction : {"first", "second"}
        Which price the winner pays: its own bid, or the highest of the next
        bid, the floor and the market price.
    steps : int
        Number of auctions, >= 1.
    seed : int, optional
        Fixes the market's draws and the tie breaks, so a run repeats with
        its seed. None, the default, takes the last `set_seed` seed,
        or fresh entropy when it was never called. `RunLog.seed` records the
        seed used, so any run can be repeated.

    Returns
    -------
    RunLog
        The bids, winners, prices and market draws of every auction.

    Raises
    ------
    ValueError
        If ``auction`` is not ``"first"`` or ``"second"``, ``bidders`` is
        empty, ``steps`` < 1, ``seed`` < 0, or a bidder
        returns a negative or non-finite bid.

    Examples
    --------
    >>> import bidlab as bl
    >>> log = bl.run(
    ...     bl.Market(market_price=0.0, floor=0.2),
    ...     [bl.Truthful(1.0), bl.Shade(1.0, factor=0.5)],
    ...     "second",
    ...     steps=2,
    ... )
    >>> log.winner.tolist(), log.price.tolist()
    ([0, 0], [0.5, 0.5])
    """
    if auction not in ("first", "second"):
        raise ValueError(f'auction must be "first" or "second", got {auction!r}')

    if not bidders:
        raise ValueError("bidders must not be empty")

    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    run_seed = get_seed(seed)
    market_seed, tie_seed = np.random.SeedSequence(run_seed).spawn(2)
    tie_rng = np.random.default_rng(tie_seed)
    draws = market.draw(np.random.default_rng(market_seed), steps)

    running = [copy.deepcopy(bidder) for bidder in bidders]
    bids = np.zeros((steps, len(running)))
    winner = np.full(steps, NO_WINNER)
    price = np.zeros(steps)

    for step in range(steps):
        floor = float(draws.floor[step])
        request = Request(step, floor)

        for index, bidder in enumerate(running):
            bid = bidder.bid(request)
            if not is_nonnegative(bid):
                raise ValueError(
                    f"bidder {index}'s bid must be a finite number >= 0, got {bid!r}"
                )

            bids[step, index] = bid

        winner[step], price[step] = pick_winner(
            auction,
            bids[step],
            tie_rng,
            floor=floor,
            market_price=float(draws.market_price[step]),
        )

        for index, bidder in enumerate(running):
            won = index == winner[step]
            paid = float(price[step]) if won else 0.0
            bidder.update(Result(step, float(bids[step, index]), bool(won), paid))

    return RunLog(run_seed, bids, winner, price, draws.market_price, draws.floor)
