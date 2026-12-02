"""With half the market cost as its budget, does adaptive pacing come within 2% of the best fixed multiplier in hindsight on every seed?

A campaign worth 0.5 per click bids in a second-price auction, with
`budget_fraction=0.5`. The best fixed multiplier bids ``factor × value``,
capped at the budget left, with the factor that keeps the most surplus on
that seed, chosen after the run: no bidder could know it in advance.
``Stack(Truthful(), AdaptivePacing())`` paces the true value and learns its
multiplier during the run. Truthful bidding shows what happens without
pacing. Surplus is ``expected_surplus``.
"""

import math

import numpy as np

import bidlab as bl

CLICK_VALUE = 0.5
REQUESTS_PER_DAY = 5000
DAYS = 3
SEEDS = range(3)
FACTORS = np.round(np.arange(0.3, 1.001, 0.02), 2)
SECONDS_PER_HOUR = 3600

market = bl.Market(
    market_price=bl.patterns.LogNormal(math.log(10.0), 0.5),
    ctr=bl.patterns.Beta(2, 60),
)


class FixedMultiplier(bl.Bidder):
    def __init__(self, factor: float):
        self.factor = factor

    def bid(self, value: float, request: bl.Request, oracle: bl.Oracle) -> float:
        return min(oracle.value * self.factor, request.budget_left * 1000)


def run(bidder: bl.Bidder, seed: int) -> bl.RunLog:
    campaign = bl.Campaign(bidder, value=CLICK_VALUE, goal="cpc", budget_fraction=0.5)
    return bl.run(
        market,
        [campaign],
        "second",
        requests_per_day=REQUESTS_PER_DAY,
        days=DAYS,
        seed=seed,
    )


def surplus(log: bl.RunLog) -> float:
    return float(bl.metrics(log).expected_surplus.sum())


def last_win_hour(log: bl.RunLog) -> float:
    won = log.winner == 0
    return float(np.mean([log.time[day, won[day]].max() for day in range(DAYS)]))


shares = []
for seed in SEEDS:
    best = max(surplus(run(FixedMultiplier(factor), seed)) for factor in FACTORS)
    paced_log = run(bl.Stack(bl.Truthful(), bl.AdaptivePacing()), seed)
    truthful_log = run(bl.Truthful(), seed)
    paced = surplus(paced_log)
    shares.append(paced / best)
    print(
        f"seed {seed}: best fixed {best:.2f}, paced {paced:.2f} ({paced / best:.1%}), "
        f"truthful {surplus(truthful_log):.2f}; last win at hour "
        f"{last_win_hour(paced_log) / SECONDS_PER_HOUR:.1f} paced, "
        f"{last_win_hour(truthful_log) / SECONDS_PER_HOUR:.1f} truthful"
    )

answer = "yes" if min(shares) >= 0.98 else "no"
print(
    f"Answer: {answer}, adaptive pacing keeps {min(shares):.1%} to {max(shares):.1%} "
    "of the best fixed multiplier in hindsight."
)
