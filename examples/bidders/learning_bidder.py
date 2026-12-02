"""Does a bidder that learns from its results beat a fixed 80% shade?

The learner lowers its bid after a win and raises it after a loss, and
records its factor with ``self.log``. Each bidder runs alone, with no
budget, in a first-price auction against the same market prices.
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

    def bid(self, value: float, request: bl.Request, oracle: bl.Oracle) -> float:
        return value * self.factor

    def update(self, result: bl.Result) -> None:
        change = -self.step_size if result.won else self.step_size
        self.factor = min(1.0, max(0.0, self.factor + change))
        self.log("factor", self.factor)


def run_alone(bidder: bl.Bidder) -> bl.RunLog:
    campaign = bl.Campaign(bidder, value=VALUE, budget=math.inf)
    return bl.run(market, [campaign], "first", requests_per_day=5000, seed=0)


learner_log = run_alone(Probe(STEP_SIZE))
learned = float(bl.metrics(learner_log).surplus.sum())
fixed = float(bl.metrics(run_alone(bl.Shade(factor=0.8))).surplus.sum())
# One day and one campaign: the factor after each request.
factor = learner_log.logged["factor"][0, :, 0]
print(f"learner's factor over the last 1,000 requests: {factor[-1000:].mean():.3f}")
print(f"learning surplus: {learned:.4f}")
print(f"fixed surplus:    {fixed:.4f}")
print(
    f"Answer: {'yes' if learned > fixed else 'no'}, "
    f"the learner keeps {learned:.4f} against {fixed:.4f} for a fixed 80% shade."
)
