"""Does a bidder that learns from its results beat a fixed 80% shade?

The learner lowers its bid after a win and raises it after a loss. Each
bidder runs alone, with no budget, in a first-price auction against the
same market prices.
"""

import math

import bidlab as bl

VALUE = 1.0
STEP_SIZE = 0.01

market = bl.Market(market_price=bl.patterns.LogNormal(math.log(0.7), 0.3))


class Probe(bl.Bidder):
    def __init__(self, step_size: float):
        self.step_size = step_size
        self.factor = 1.0

    def bid(self, request: bl.Request) -> float:
        return request.value * self.factor

    def update(self, result: bl.Result) -> None:
        change = -self.step_size if result.won else self.step_size
        self.factor = min(1.0, max(0.0, self.factor + change))


def surplus(bidder: bl.Bidder) -> float:
    campaign = bl.Campaign(bidder, value=VALUE, budget=math.inf)
    log = bl.run(market, [campaign], "first", requests_per_day=5000, seed=0)
    wins = log.winner == 0
    # Prices are CPM, so one impression's surplus is (value - price) / 1000.
    return float((VALUE - log.price[wins]).sum()) / 1000


learned = surplus(Probe(STEP_SIZE))
fixed = surplus(bl.Shade(factor=0.8))
print(f"learning surplus: {learned:.4f}")
print(f"fixed surplus:    {fixed:.4f}")
print(
    f"Answer: {'yes' if learned > fixed else 'no'}, "
    f"the learner keeps {learned:.4f} against {fixed:.4f} for a fixed 80% shade."
)
