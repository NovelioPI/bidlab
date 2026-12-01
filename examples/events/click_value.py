"""In a second-price auction, does bidding value × pCTR keep more surplus than bidding value × the average pCTR?

Both bidders value a click at 1. `ClickValue` bids 1 × each impression's
pCTR, read from ``request.oracle``. `AverageClick` bids 1 × the market's
average pCTR every time. Each bidder runs alone against the same market, with
the same seeds and no budget, so both face the same prices, rates and click
draws.
"""

import math

import bidlab as bl

CLICK_VALUE = 1.0
MEAN_CTR = 0.05
SEEDS = range(5)

market = bl.Market(
    market_price=bl.patterns.LogNormal(math.log(0.04), 0.5),
    ctr=bl.patterns.Beta(2, 38),
)


class ClickValue(bl.Bidder):
    def bid(self, request):
        return request.value * request.oracle.ctr


class AverageClick(bl.Bidder):
    def bid(self, request):
        return request.value * MEAN_CTR


def surplus(bidder: bl.Bidder) -> float:
    total = 0.0
    for seed in SEEDS:
        campaign = bl.Campaign(bidder, value=CLICK_VALUE, budget=math.inf)
        log = bl.run(market, [campaign], "second", requests_per_day=10_000, seed=seed)
        total += CLICK_VALUE * log.clicked.sum() - log.price.sum()

    return total / len(SEEDS)


per_impression = surplus(ClickValue())
average = surplus(AverageClick())
print(f"value × pCTR surplus per run:         {per_impression:.1f}")
print(f"value × average pCTR surplus per run: {average:.1f}")
print(
    f"Answer: {'yes' if per_impression > average else 'no'}, "
    f"bidding on each pCTR keeps {per_impression:.1f} against {average:.1f}."
)
