"""`run`: the auction loop, and `RunLog`, what it records."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from bidlab.auctions import NO_WINNER, Auction, pick_winner
from bidlab.bidders import Oracle, Result
from bidlab.campaign import Campaign
from bidlab.features import FeatureCodes
from bidlab.market import Market
from bidlab.seeding import get_seed


@dataclass(frozen=True, eq=False)
class RunLog:
    """What a run recorded, one row per auction.

    The arrays are read-only. Each array without its own shape below has shape
    ``(episodes, steps)``.

    Parameters
    ----------
    seed : int
        The run's seed.
    budget : numpy.ndarray
        Shape ``(episodes, campaigns)``: each campaign's budget for each
        episode, with a None budget sized from that episode's draws.
    bids : numpy.ndarray
        Shape ``(episodes, steps, campaigns)``.
    winner : numpy.ndarray
        The winning campaign's index, or -1 when no campaign won.
    price : numpy.ndarray
        The price the winner paid; 0 without a winner.
    market_price : numpy.ndarray
        The highest bid from outside the campaigns.
    floor : numpy.ndarray
        The market's floor.
    ctr : numpy.ndarray
        The market's click rate.
    cvr : numpy.ndarray
        The market's conversion rate.
    clicked : numpy.ndarray
        Whether the winner's impression was clicked; False without a
        winner.
    converted : numpy.ndarray
        Whether that click converted.
    features : FeatureCodes
        Each feature's value per step, as a code: ``features["zone"]``.
        ``features.decode("zone")`` gives the value names, and
        ``features.info()`` prints which code is which value. Empty without
        features.

    Examples
    --------
    >>> import bidlab as bl
    >>> market = bl.Market(market_price=0.5, floor=0.1)
    >>> campaign = bl.Campaign(bl.Truthful(), value=1.0, budget=1.2)
    >>> log = bl.run(market, [campaign], "second", steps=4)
    >>> log.budget.tolist(), log.winner.tolist(), log.price.tolist()
    ([[1.2]], [[0, -1, -1, -1]], [[0.5, 0.0, 0.0, 0.0]])
    """

    seed: int
    budget: npt.NDArray[np.float64]
    bids: npt.NDArray[np.float64]
    winner: npt.NDArray[np.int64]
    price: npt.NDArray[np.float64]
    market_price: npt.NDArray[np.float64]
    floor: npt.NDArray[np.float64]
    ctr: npt.NDArray[np.float64]
    cvr: npt.NDArray[np.float64]
    clicked: npt.NDArray[np.bool_]
    converted: npt.NDArray[np.bool_]
    features: FeatureCodes

    def __post_init__(self) -> None:
        for array in (
            self.budget,
            self.bids,
            self.winner,
            self.price,
            self.market_price,
            self.floor,
            self.ctr,
            self.cvr,
            self.clicked,
            self.converted,
            *self.features.values(),
        ):
            array.flags.writeable = False


def run(
    market: Market,
    campaigns: Sequence[Campaign],
    auction: Auction,
    steps: int,
    episodes: int = 1,
    seed: int | None = None,
) -> RunLog:
    """Run ``episodes`` × ``steps`` auctions between the campaigns and the market.

    An episode is a day of ``steps`` auctions. The market is drawn for the
    whole run first. At the start of each episode, every campaign's budget
    left resets, and a campaign with ``budget=None`` is sized from that
    episode's draws. Bidders keep their state from one episode to the next.

    Each bid is capped at its campaign's ``max_bid``. A bid below its
    ``min_bid`` or the floor, or above its budget left, counts as 0, so no
    campaign spends more than its budget.

    A run changes the campaigns it gets: it sets and spends their budget left
    and calls their bidders' ``update``. Pass fresh campaigns, or deep copies,
    to repeat a run. It never draws from or reseeds the global ``random`` or
    ``np.random`` generators.

    Parameters
    ----------
    market : Market
        Draws each auction's market price, floor, event rates and features.
    campaigns : sequence of Campaign
        The campaigns; their order sets their index in the log.
    auction : {"first", "second"}
        Which price the winner pays: its own bid, or the highest of the next
        bid, the floor and the market price.
    steps : int
        Number of auctions in one episode, >= 1.
    episodes : int, optional
        Number of episodes, >= 1.
    seed : int, optional
        Fixes the market's draws, the tie breaks and the events, so a run
        repeats with its seed. None, the default, takes the last `set_seed` seed,
        or fresh entropy when it was never called. `RunLog.seed` records the
        seed used, so any run can be repeated.

    Returns
    -------
    RunLog
        The bids, winners, prices, events and market draws of every auction.

    Raises
    ------
    ValueError
        If ``auction`` is not ``"first"`` or ``"second"``, ``campaigns`` is
        empty, ``steps`` or ``episodes`` < 1, ``seed`` < 0, or a bidder
        returns a negative or non-finite bid.

    Examples
    --------
    >>> import math
    >>> import bidlab as bl
    >>> campaigns = [
    ...     bl.Campaign(bl.Truthful(), value=1.0, budget=math.inf),
    ...     bl.Campaign(bl.Shade(factor=0.5), value=1.0, budget=math.inf),
    ... ]
    >>> market = bl.Market(market_price=0.0, floor=0.2)
    >>> log = bl.run(market, campaigns, "second", steps=2)
    >>> log.winner.tolist(), log.price.tolist()
    ([[0, 0]], [[0.5, 0.5]])
    """
    if auction not in ("first", "second"):
        raise ValueError(f'auction must be "first" or "second", got {auction!r}')

    if not campaigns:
        raise ValueError("campaigns must not be empty")

    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    if episodes < 1:
        raise ValueError(f"episodes must be >= 1, got {episodes}")

    run_seed = get_seed(seed)
    market_seed, tie_seed, event_seed = np.random.SeedSequence(run_seed).spawn(3)
    tie_rng = np.random.default_rng(tie_seed)
    draws = market.draw(np.random.default_rng(market_seed), steps, episodes)
    # Drawn before any auction, so a seed gives the same event
    event_draw = np.random.default_rng(event_seed).random((2, episodes * steps))
    click_draw, conversion_draw = event_draw.reshape(2, episodes, steps)
    would_click = click_draw < draws.ctr
    would_convert = would_click & (conversion_draw < draws.cvr)

    budget = np.zeros((episodes, len(campaigns)))
    bids = np.zeros((episodes, steps, len(campaigns)))
    winner = np.full((episodes, steps), NO_WINNER)
    price = np.zeros((episodes, steps))

    for episode in range(episodes):
        for index, campaign in enumerate(campaigns):
            campaign.start(draws, episode)
            budget[episode, index] = campaign.budget_left

        for step in range(steps):
            floor = float(draws.floor[episode, step])
            market_price = float(draws.market_price[episode, step])
            ctr, cvr = draws.ctr[episode, step], draws.cvr[episode, step]
            oracle = Oracle(float(ctr), float(cvr), market_price)
            features = draws.features.at(episode, step)
            for index, campaign in enumerate(campaigns):
                bids[episode, step, index] = campaign.bid(
                    floor, oracle, steps_left=steps - step, features=features
                )

            won_by, paid = pick_winner(
                auction,
                bids[episode, step],
                tie_rng,
                floor=floor,
                market_price=market_price,
            )
            winner[episode, step], price[episode, step] = won_by, paid
            if won_by != NO_WINNER:
                campaigns[won_by].charge(paid)

            clicked = bool(would_click[episode, step])
            converted = bool(would_convert[episode, step])
            for index, campaign in enumerate(campaigns):
                won = index == won_by
                campaign.bidder.update(
                    Result(
                        step,
                        float(bids[episode, step, index]),
                        won,
                        paid if won else 0.0,
                        won and clicked,
                        won and converted,
                    )
                )

    has_winner = winner != NO_WINNER
    return RunLog(
        run_seed,
        budget,
        bids,
        winner,
        price,
        draws.market_price,
        draws.floor,
        draws.ctr,
        draws.cvr,
        has_winner & would_click,
        has_winner & would_convert,
        draws.features,
    )
