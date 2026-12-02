"""`metrics`: what each campaign won, spent and kept, per day."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from bidlab.bidders import cpm_value
from bidlab.market import IMPRESSIONS_PER_MILLE
from bidlab.simulator import RunLog


@dataclass(frozen=True, eq=False)
class Metrics:
    """Each campaign's results per day, from a `RunLog`.

    Every array is read-only, with shape ``(days, campaigns)``, such as
    ``metrics.surplus[day, campaign]``. ``metrics.surplus.sum(axis=0)`` gives
    each campaign's total over the run. Money is in currency, not CPM.

    Parameters
    ----------
    wins : numpy.ndarray
        Impressions won.
    clicks : numpy.ndarray
        Clicks on those impressions, counting a click due after the last
        request, as ``RunLog.clicked`` does.
    conversions : numpy.ndarray
        Conversions of those clicks, with the same rule.
    spend : numpy.ndarray
        The prices paid / 1000.
    value : numpy.ndarray
        The goal's events × the campaign's value: wins / 1000 for
        ``"cpm"``, clicks for ``"cpc"``, conversions for ``"cpa"``.
    surplus : numpy.ndarray
        ``value - spend``.
    expected_surplus : numpy.ndarray
        The CPM value of each won impression with the true rates, as in
        ``Request.oracle_value``, / 1000, minus ``spend``. It leaves out the
        luck of the click and conversion draws, so it varies less than
        ``surplus`` between seeds.

    Examples
    --------
    >>> import math
    >>> import bidlab as bl
    >>> market = bl.Market(market_price=500.0, ctr=0.5)
    >>> campaign = bl.Campaign(bl.Truthful(), value=2.0, goal="cpc", budget=math.inf)
    >>> log = bl.run(market, [campaign], "second", requests_per_day=10, seed=0)
    >>> metrics = bl.metrics(log)
    >>> metrics.wins.tolist(), metrics.spend.tolist()
    ([[10]], [[5.0]])
    >>> metrics.expected_surplus.tolist()
    [[5.0]]
    """

    wins: npt.NDArray[np.int64]
    clicks: npt.NDArray[np.int64]
    conversions: npt.NDArray[np.int64]
    spend: npt.NDArray[np.float64]
    value: npt.NDArray[np.float64]
    surplus: npt.NDArray[np.float64]
    expected_surplus: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        for array in (
            self.wins,
            self.clicks,
            self.conversions,
            self.spend,
            self.value,
            self.surplus,
            self.expected_surplus,
        ):
            array.flags.writeable = False


def metrics(log: RunLog) -> Metrics:
    """Count each campaign's wins, events, spend and surplus per day.

    Parameters
    ----------
    log : RunLog
        A run's log.

    Returns
    -------
    Metrics
        Arrays of shape ``(days, campaigns)``.

    Examples
    --------
    >>> import math
    >>> import bidlab as bl
    >>> market = bl.Market(market_price=0.5)
    >>> campaigns = [
    ...     bl.Campaign(bl.Truthful(), value=2.0, budget=math.inf),
    ...     bl.Campaign(bl.Shade(factor=0.1), value=2.0, budget=math.inf),
    ... ]
    >>> log = bl.run(market, campaigns, "second", requests_per_day=4, days=2)
    >>> metrics = bl.metrics(log)
    >>> metrics.wins.tolist()
    [[4, 0], [4, 0]]
    >>> metrics.surplus.sum(axis=0).tolist()
    [0.012, 0.0]
    """
    # Shape (days, requests, campaigns): whether each campaign won each request.
    won = log.winner[..., np.newaxis] == np.arange(len(log.goal))
    wins = won.sum(axis=1)
    clicks = (won & log.clicked[..., np.newaxis]).sum(axis=1)
    conversions = (won & log.converted[..., np.newaxis]).sum(axis=1)
    paid = np.where(won, log.price[..., np.newaxis], 0.0)
    spend = paid.sum(axis=1) / IMPRESSIONS_PER_MILLE

    events = {"cpm": wins / IMPRESSIONS_PER_MILLE, "cpc": clicks, "cpa": conversions}
    value = (
        np.stack(
            [events[goal][:, index] for index, goal in enumerate(log.goal)], axis=-1
        )
        * log.value
    )

    worth = np.stack(
        [
            np.broadcast_to(
                cpm_value(goal, each_value, log.ctr, log.cvr), log.ctr.shape
            )
            for goal, each_value in zip(log.goal, log.value.tolist(), strict=True)
        ],
        axis=-1,
    )
    expected = np.where(won, worth, 0.0).sum(axis=1) / IMPRESSIONS_PER_MILLE
    return Metrics(
        wins,
        clicks,
        conversions,
        spend,
        value,
        value - spend,
        expected - spend,
    )
