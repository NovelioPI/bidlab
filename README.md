# bidlab

[![PyPI](https://img.shields.io/pypi/v/bidlab)](https://pypi.org/project/bidlab/)
[![Python](https://img.shields.io/pypi/pyversions/bidlab)](https://pypi.org/project/bidlab/)
[![License](https://img.shields.io/pypi/l/bidlab)](https://github.com/NovelioPI/bidlab/blob/main/LICENSE)

Test ad bidding methods in simulated auctions before they spend real money.

You write a bidder. bidlab draws the market, runs first- or second-price auctions, hides what a real bidder could not see, and records every bid, winner and price.

## Install

```bash
pip install bidlab
```

bidlab needs Python 3.12 or later and numpy.

## Quickstart

```python
import math

import bidlab as bl

market = bl.Market(
    market_price=bl.patterns.LogNormal(math.log(0.7), 0.3),
    floor=0.1,
)
campaigns = [
    bl.Campaign(bl.Truthful(), value=1.0),
    bl.Campaign(bl.Shade(factor=0.8), value=1.0),
]
log = bl.run(market, campaigns, "first", requests_per_day=1000, seed=0)
print(bl.metrics(log).surplus.sum(axis=0), "surplus per campaign")
```

## Write a bidder

Subclass `bl.Bidder` and write `bid`, which returns a CPM bid. It gets the campaign's value, the `Request` a real bidder sees, and the `Oracle`. The `Oracle` holds what only the simulator knows. `update` learns from each auction, and `self.log` records a number, as in PyTorch Lightning.

```python
class Learner(bl.Bidder):
    def __init__(self, step=0.01):
        self.step = step
        self.factor = 1.0

    def bid(self, value, request, oracle):
        return value * self.factor

    def update(self, result):
        change = -self.step if result.won else self.step
        self.factor = min(1.0, max(0.0, self.factor + change))
        self.log("factor", self.factor)


log = bl.run(
    market, [bl.Campaign(Learner(), value=1.0)], "first", requests_per_day=1000
)
print(log.logged["factor"][0, -1, 0])
```

Bidders stack like `nn.Sequential`: `bl.Stack(bl.Truthful(), bl.AdaptivePacing())` paces the true value to the campaign's budget.

## Features

- **Markets**: market price, floor, click and conversion rates as numbers or distributions. Category features scale them, and hooks change them by the hour.
- **Replay**: override `Market.draw` to run on your own auction logs.
- **Campaigns**: CPM, CPC or CPA goals, daily budgets and bid limits; prices are CPM, as in OpenRTB.
- **Events**: clicks and conversions that arrive after a delay.
- **Bidders**: `Truthful`, `Shade` and `AdaptivePacing` as reference layers.
- **Results**: surplus, spend and wins per day and campaign, and any number a bidder logs. Save a run to a file and load it later.
- **Repeatable**: a seed fixes the market, the tie breaks and the events. Bidders run on one seed see the same traffic.

## Documentation

- [Guide](https://github.com/NovelioPI/bidlab/blob/main/docs/guide.md): how a run works, markets, campaigns, events, metrics and bidders.
- [Examples](https://github.com/NovelioPI/bidlab/tree/main/examples): scripts that each answer one question, such as whether adaptive pacing comes within 2% of the best fixed multiplier.
- API reference: every public class and function has a docstring with an example, such as `help(bl.run)`.
- [Changelog](https://github.com/NovelioPI/bidlab/blob/main/CHANGELOG.md).

## License

MIT
