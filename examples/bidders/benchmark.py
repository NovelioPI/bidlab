"""Run alone on the same 20 seeds, does shading to 75% keep more surplus than shading to 80% on every seed?

To compare bidders without one outbidding the other, run each in its own
campaign, alone, with the same seeds. A run draws the market and the events
from its seed only, never from its campaigns, so both bidders see the same
requests, prices and rates on each seed. The totals change from seed to seed,
but the difference on each seed shows only the bidders.
"""

import math

import numpy as np

import bidlab as bl

VALUE = 1.0
SEEDS = range(20)

market = bl.Market(market_price=bl.patterns.LogNormal(math.log(0.7), 0.3))


def run_alone(factor: float, seed: int) -> bl.RunLog:
    campaign = bl.Campaign(bl.Shade(factor=factor), value=VALUE, budget=math.inf)
    return bl.run(market, [campaign], "first", requests_per_day=500, seed=seed)


def surplus(log: bl.RunLog) -> float:
    wins = log.winner == 0
    # Prices are CPM, so one impression's surplus is (value - price) / 1000.
    return float((VALUE - log.price[wins]).sum()) / 1000


low, high, same_market = [], [], True
for seed in SEEDS:
    low_log, high_log = run_alone(0.75, seed), run_alone(0.8, seed)
    same_market &= np.array_equal(low_log.market_price, high_log.market_price)
    low.append(surplus(low_log))
    high.append(surplus(high_log))

ahead = sum(a > b for a, b in zip(low, high, strict=True))
print(f"same market prices on every seed: {same_market}")
print(f"75% surplus per seed: {min(low):.4f} to {max(low):.4f}")
print(f"80% surplus per seed: {min(high):.4f} to {max(high):.4f}")
print(
    f"Answer: {'yes' if ahead == len(SEEDS) else 'no'}, shading to 75% keeps "
    f"more on {ahead} of {len(SEEDS)} seeds."
)
