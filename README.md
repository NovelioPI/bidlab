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
campaigns = [
    bl.Campaign(bl.Truthful(), value=1.0),
    bl.Campaign(bl.Shade(factor=0.8), value=1.0),
]
log = bl.run(market, campaigns, "first", steps=1000, seed=0)
print((log.winner == 0).sum(), "wins for the truthful campaign")
```

## How one step works

A run is `episodes` days of `steps` auctions each. Before the first step, the market draws every step's market price, floor, click rate `ctr`, conversion rate `cvr` and [features](#features). Each setting is a number or a pattern from `bl.patterns`, such as `LogNormal` or `Beta`.

Each day, every campaign's budget left resets. A campaign with `budget=None` gets `budget_fraction` × the cost of winning every impression worth its value that day. Bidders keep what they learned from one day to the next.

1. Each bidder's `bid` gets a `Request`: `steps_left` in the day, the floor, the request's `features`, its campaign's value and budget left, and `oracle`. The oracle holds the true `ctr`, `cvr` and market price; a real bidder only estimates them.
2. A bid above the campaign's `max_bid` counts as `max_bid`. A bid below its `min_bid` or the floor, or above its budget left, counts as 0.
3. The auction picks the winner and the price. A win needs a bid at or above the floor and above the market price. `"first"` charges the bid; `"second"` charges the highest of the next bid, the floor and the market price.
4. The winner's impression is clicked with chance `ctr`, and a click converts with chance `cvr`.
5. Each bidder's `update` gets its own `Result`: its bid, whether it won, the price it paid, and whether it got a click and a conversion. A loser never sees the winning price.

`run` changes the campaigns it gets (their budget left and their bidders' state), so build fresh campaigns, or deep-copy them, for each run. The seed fixes the market's draws, the tie breaks and the events. Without one, a run takes the last `bl.set_seed` seed, or a fresh one; `log.seed` records it either way. Each `RunLog` array has the episode as its first axis, such as `log.winner[episode, step]`.

## Campaigns

`bl.Campaign(bidder, value, budget=None, budget_fraction=1.0, min_bid=0.0, max_bid=None)` holds what a bidder works for. The value and the budget belong to the campaign, not the bidder.

| `budget` | Budget per episode |
|---|---|
| None, the default | `budget_fraction` × the cost of winning every impression worth `value`, from that episode's market draws |
| A number >= 0 | That number |
| `math.inf` | No budget |

The budget caps bids: a bid above the budget left counts as no bid.

## Features

`bl.Features` gives each request one value of each category feature, drawn by its shares. Every bidder sees them in `request.features`. A `bl.Lift` makes a market setting depend on them: each listed value multiplies the base, and the multipliers of different features stack.

```python
market = bl.Market(
    market_price=bl.Lift(0.5, zone={"video": 2.0}),
    ctr=bl.Lift(0.02, device={"mobile": 1.5}, zone={"video": 1.2}),
    features=bl.Features(
        device={"mobile": 0.7, "desktop": 0.3},
        zone={"news": 0.5, "games": 0.3, "video": 0.2},
    ),
)
log = bl.run(market, [bl.Campaign(bl.Truthful(), value=1.0)], "second", steps=100)
```

Here a mobile video request has a CTR of 0.02 × 1.5 × 1.2 = 0.036. `log.features["zone"]` holds each step's zone as a code, `log.features.decode("zone")` gives the zone names, and `log.features.info()` prints which code is which value.

## Write a bidder

Subclass `bl.Bidder` and write `bid`. Write `update` to learn from each result. Keep the bidder's own settings as constructor arguments, and read the value from `request.value`. If your bidder draws from `random` or `np.random`, call `bl.set_seed(seed)` before each run so its draws repeat.

```python
class FlatBid(bl.Bidder):
    def __init__(self, amount):
        self.amount = amount

    def bid(self, request):
        return max(self.amount, request.floor)


log = bl.run(market, [bl.Campaign(FlatBid(0.5), value=1.0)], "second", steps=100)
```

## Examples

Each script runs on its own, prints its results, and ends with the answer to its question.

| Script | Question |
|---|---|
| [getting_started/basic.py](https://github.com/NovelioPI/bidlab/blob/main/examples/getting_started/basic.py) | Does shading to 80% of the value earn more surplus than truthful bidding? |
| [events/click_value.py](https://github.com/NovelioPI/bidlab/blob/main/examples/events/click_value.py) | In a second-price auction, does bidding value × pCTR keep more surplus than bidding value × the average pCTR? |
| [features/zone_shade.py](https://github.com/NovelioPI/bidlab/blob/main/examples/features/zone_shade.py) | In a first-price auction, does a shade per zone keep more surplus than one shade for every zone? |
| [campaigns/budget.py](https://github.com/NovelioPI/bidlab/blob/main/examples/campaigns/budget.py) | With half the market cost as its budget, does shading to 50% win more impressions than truthful bidding? |
| [bidders/learning_bidder.py](https://github.com/NovelioPI/bidlab/blob/main/examples/bidders/learning_bidder.py) | Does a bidder that learns from its results beat a fixed 80% shade? |
