# bidlab

A Python library for testing ad bidding methods in simulated auctions.

You write a bidder class. bidlab runs the auctions, hides what a real bidder could not see, and records every bid, winner and price.

## Install

```bash
pip install bidlab
```

bidlab needs Python 3.12 or later and numpy. To work on bidlab itself, run `uv sync` in a clone of this repo. Changes per release are in the [changelog](https://github.com/NovelioPI/bidlab/blob/main/CHANGELOG.md).

## Quickstart

```python
import math

import bidlab as bl

market = bl.Market(
    market_price=bl.patterns.LogNormal(math.log(0.7), 0.3),
    floor=0.1,
)
bidders = [bl.Truthful(1.0), bl.Shade(1.0, factor=0.8)]
log = bl.run(market, bidders, "first", steps=1000, seed=0)
print((log.winner == 0).sum(), "wins for the truthful bidder")
```

## How one step works

1. The market draws the step's market price, floor, click rate `ctr` and conversion rate `cvr`. Each is a number or a pattern from `bl.patterns`, such as `LogNormal` or `Beta`.
2. Each bidder's `bid` gets a `Request`: the step, the market's floor, and `oracle`, the true `ctr` and `cvr`. A real bidder only estimates them; add your model's error in the bidder.
3. The auction picks the winner and the price. A win needs a bid at or above the floor and above the market price. `"first"` charges the bid; `"second"` charges the highest of the next bid, the floor and the market price.
4. The winner's impression is clicked with chance `ctr`, and a click converts with chance `cvr`.
5. Each bidder's `update` gets its own `Result`: its bid, whether it won, the price it paid, and whether it got a click and a conversion. A loser never sees the winning price.

`run` works on a deep copy of the bidders, so one list can start many runs. The seed fixes the market's draws, the tie breaks and the events. Without one, a run takes the last `bl.set_seed` seed, or a fresh one; `log.seed` records it either way.

## Write a bidder

Subclass `bl.Bidder` and write `bid`. Write `update` to learn from each result. Keep settings, such as the value of an impression, as constructor arguments. If your bidder draws from `random` or `np.random`, call `bl.set_seed(seed)` before each run so its draws repeat.

```python
class FlatBid(bl.Bidder):
    def __init__(self, amount):
        self.amount = amount

    def bid(self, request):
        return max(self.amount, request.floor)


log = bl.run(market, [FlatBid(0.5)], "second", steps=100)
```

## Examples

Each script runs on its own, prints its results, and ends with the answer to its question.

| Script | Question |
|---|---|
| [getting_started/basic.py](https://github.com/NovelioPI/bidlab/blob/main/examples/getting_started/basic.py) | Does shading to 80% of the value earn more surplus than truthful bidding? |
| [events/click_value.py](https://github.com/NovelioPI/bidlab/blob/main/examples/events/click_value.py) | In a second-price auction, does bidding value × pCTR keep more surplus than bidding value × the average pCTR? |
| [bidders/learning_bidder.py](https://github.com/NovelioPI/bidlab/blob/main/examples/bidders/learning_bidder.py) | Does a bidder that learns from its results beat a fixed 80% shade? |
