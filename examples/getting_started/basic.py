"""Does shading to 80% of the value earn more surplus than truthful bidding?

Each bidder runs alone, with no budget, in a first-price auction against the
same market prices, since both runs use seed 0.
"""

import math

import bidlab as bl

VALUE = 1.0

market = bl.Market(market_price=bl.patterns.LogNormal(math.log(0.7), 0.3))


def surplus(bidder: bl.Bidder) -> float:
    campaign = bl.Campaign(bidder, value=VALUE, budget=math.inf)
    log = bl.run(market, [campaign], "first", requests_per_day=1000, seed=0)
    wins = log.winner == 0
    # Prices are CPM, so one impression's surplus is (value - price) / 1000.
    return float((VALUE - log.price[wins]).sum()) / 1000


truthful = surplus(bl.Truthful())
shaded = surplus(bl.Shade(factor=0.8))
print(f"truthful surplus: {truthful:.4f}")
print(f"shaded surplus:   {shaded:.4f}")
print(
    f"Answer: {'yes' if shaded > truthful else 'no'}, "
    f"shading keeps {shaded:.4f} against {truthful:.4f} for truthful bidding."
)
