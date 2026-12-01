"""Does a bidder that learns from its results beat a fixed 80% shade?

The learner lowers its bid after a win and raises it after a loss. Each
bidder runs alone in a first-price auction against the same market prices.
"""

import math

import bidlab as bl

VALUE = 1.0
STEP_SIZE = 0.01

market = bl.Market(market_price=bl.patterns.LogNormal(math.log(0.7), 0.3))


class Probe(bl.Bidder):
    def __init__(self, value: float, step_size: float):
        self.value = value
        self.step_size = step_size
        self.factor = 1.0

    def bid(self, request: bl.Request) -> float:
        return self.value * self.factor

    def update(self, result: bl.Result) -> None:
        change = -self.step_size if result.won else self.step_size
        self.factor = min(1.0, max(0.0, self.factor + change))


def surplus(bidder: bl.Bidder) -> float:
    log = bl.run(market, [bidder], "first", steps=5000, seed=0)
    wins = log.winner == 0
    return float((VALUE - log.price[wins]).sum())


learned = surplus(Probe(VALUE, STEP_SIZE))
fixed = surplus(bl.Shade(VALUE, factor=0.8))
print(f"learning surplus: {learned:.1f}")
print(f"fixed surplus:    {fixed:.1f}")
print(
    f"Answer: {'yes' if learned > fixed else 'no'}, "
    f"the learner keeps {learned:.1f} against {fixed:.1f} for a fixed 80% shade."
)
