# bidlab guide

How a run works, and how to set up markets, campaigns and bidders. Every public class and function also has a docstring with an example: try `help(bl.run)`.

The code on this page runs in order, after these imports:

```python
import math

import numpy as np

import bidlab as bl
```

## How one request works

A run is `days` days of `requests_per_day` requests each, and each request is one auction. A DSP that gets 10 requests per second gets `requests_per_day=10 * 86_400`.

Before the first request, the market draws every request's time, market price, floor, click rate `ctr`, conversion rate `cvr`, [event delays](#late-clicks-and-conversions) and [features](#features). Each setting is a number or a pattern from `bl.patterns`, such as `LogNormal` or `Beta`. Requests spread evenly over the day, or by the [hour buckets](#hour-buckets).

Bids and prices are CPM, as in OpenRTB: a won impression costs its price / 1000, and budgets are in currency. Each day, every campaign's budget left resets. A campaign with `budget=None` gets `budget_fraction` × the cost of winning every impression worth its price that day, with the true rates. Bidders keep what they learned from one day to the next.

1. Each bidder's `bid(value, request, oracle)` gets its campaign's `value` and returns its CPM bid. The `Request` holds what a real bidder sees: its `time` as a `bl.Time` (`time.day`, `time.hour`, `time.now_s`, the seconds since midnight), `requests_left` in the day, the floor, the request's `features`, and its campaign's `goal` and budget left. The `Oracle` holds what only the simulator knows: the true `ctr`, `cvr` and market price, and `value`, the CPM value with those rates.
2. A bid above the campaign's `max_bid` counts as `max_bid`. A bid below its `min_bid` or the floor counts as 0, and so does a bid whose bid / 1000 is above the budget left.
3. The auction picks the winner and the price. A win needs a bid at or above the floor and above the market price. `"first"` charges the bid; `"second"` charges the highest of the next bid, the floor and the market price.
4. The winner's impression is clicked with chance `ctr`, and a click converts with chance `cvr`.
5. Each bidder's `update` gets its own `Result`: its bid, whether it won, and the price it paid. A loser never sees the winning price.
6. The winner's click and conversion reach its `on_click` and `on_conversion` once the market's delays pass; with no delay, right after `update`.

`run` changes the campaigns it gets (their budget left and their bidders' state), so build fresh campaigns, or deep-copy them, for each run. The seed fixes the market's draws, the tie breaks and the events. The campaigns never change the market's draws or the events, so to compare bidders without them competing, run each in its own campaign, alone, with the same seeds, as [bidders/benchmark.py](https://github.com/NovelioPI/bidlab/blob/main/examples/bidders/benchmark.py) does. Without one, a run takes the last `bl.set_seed` seed, or a fresh one; `log.seed` records it either way. `run(..., progress=True)` shows a tqdm progress bar of the requests; it is off by default, so a loop over seeds prints nothing. Each `RunLog` array has the day as its first axis, such as `log.winner[day, request]`, the winning campaign's index or `bl.NO_WINNER` (-1), and `log.time` holds each request's second of the day.

## Campaigns

`bl.Campaign(bidder, value, goal="cpm", budget=None, budget_fraction=1.0, min_bid=0.0, max_bid=None)` holds what a bidder works for. The value and the budget belong to the campaign, not the bidder.

The goal says what `value` counts, as in a DSP campaign. The exchange still charges per impression, so a bidder turns the value into a CPM bid.

| `goal` | `value` is worth | CPM value |
|---|---|---|
| `"cpm"`, the default | 1,000 impressions | `value` |
| `"cpc"` | One click | `value × ctr × 1000` |
| `"cpa"` | One conversion, such as a target CPA | `value × ctr × cvr × 1000` |

A campaign worth 10 per conversion, on impressions that convert with chance 0.05 × 0.1, bids a CPM of 50, or 0.05 per impression. `oracle.value` gives the CPM value with the true rates, and `bl.Truthful` bids it. A bidder with its own rate estimates calls `bl.cpm_value(request.goal, value, ctr, cvr)` on the value `bid` gets.

| `budget` | Budget per day |
|---|---|
| None, the default | `budget_fraction` × the cost of winning every impression worth its price, from that day's market draws and true rates |
| A number >= 0 | That number, in currency |
| `math.inf` | No budget |

The budget caps bids: a bid whose impression would cost more than the budget left counts as no bid.

`bl.Goal` and `bl.Auction` are the types of the goal and of `run`'s auction, `"first"` or `"second"`, for your own annotations.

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
log = bl.run(
    market, [bl.Campaign(bl.Truthful(), value=1.0)], "second", requests_per_day=100
)
```

Here a mobile video request has a CTR of 0.02 × 1.5 × 1.2 = 0.036. `log.features["zone"]` holds each request's zone as a code, `log.features.decode("zone")` gives the zone names, and `log.features.info()` prints which code is which value.

### Hour buckets

`hour_bucket`, a predefined feature of `bl.Features` that defaults to None, splits the day into equal buckets of hours. Its shares set how the day's requests spread over them. Its count must divide 24. A request's bucket comes from its time, not from a draw, and it works with `Lift` like any other feature.

```python
market = bl.Market(
    market_price=bl.Lift(0.5, hour_bucket={"18-24": 1.5}),
    features=bl.Features(hour_bucket=[0.1, 0.2, 0.3, 0.4]),
)
log = bl.run(
    market, [bl.Campaign(bl.Truthful(), value=1.0)], "second", requests_per_day=1000
)
log.features.info()
```

Here 40% of the requests arrive between 18:00 and 24:00, at 1.5 times the market price. Every day has the same request times.

## Custom markets

To change the market over time, subclass `bl.Market` and write `on_day(day)`, `on_hour(time)`, `on_minute(time)` or `on_second(time)`. Each `time` is a `bl.Time` at the start of the period. A hook can assign `market_price`, `floor`, `ctr`, `cvr`, `click_delay`, `conversion_delay` or `features`, and `pattern * 1.5` scales a pattern.

```python
class Weekly(bl.Market):
    def on_day(self, day):
        if day >= 1:
            self.cvr = bl.patterns.Beta(2, 18)

    def on_hour(self, time):
        if time.hour >= 18:
            self.market_price *= 1.5


market = Weekly(market_price=bl.patterns.LogNormal(-0.7, 0.3), cvr=0.05)
log = bl.run(
    market,
    [bl.Campaign(bl.Truthful(), value=1.0)],
    "second",
    requests_per_day=2400,
    days=3,
)
```

| Rule | Why |
|---|---|
| A hook's changes last for its period only. | Before each call, the settings go back to those of the period around it: the constructor's for `on_day`, the day's for `on_hour`, and so on. So `*= 1.5` never compounds. |
| Periods with equal settings draw together. | `on_second` runs 86,400 times a day, but a market with two states draws only twice. A week at 10 requests per second takes about 5 s to draw with `on_second`. |
| New `features` keep the same names and values; only shares change. | `log.features` keeps one code per value for the whole run. Declare a later value with share 0 from the start. |
| `hour_bucket` shares change only in `on_day`. | They set the whole day's traffic. |
| A market whose hooks never change anything draws as a plain market. | One set of settings draws from the run's stream, as a market without hooks does. |
| Hooks run before the first auction. | The market is drawn up front, so a hook cannot see bids or wins. |

### Replay logged requests

To test a bidder on your own traffic, override `draw` and return a `bl.MarketDraws` of logged values, one row per request. `run` calls `draw` once, before the first auction, with the run's random stream, so `rng` can sample which rows to use. Each array has shape `(days, requests_per_day)`, and each day's times must be in order. A setting you leave out defaults as in `Market`, and a number sets it for every request.

```python
import numpy as np


class Logged(bl.Market):
    def __init__(self, prices):
        super().__init__(market_price=0.0)  # unused: draw returns the log
        self.prices = np.asarray(prices, dtype=float)

    def draw(self, rng, requests_per_day, days=1):
        prices = self.prices[: days * requests_per_day].reshape(days, requests_per_day)
        times = np.linspace(0, 86_400, requests_per_day, endpoint=False)
        return bl.MarketDraws(
            time=np.broadcast_to(times, prices.shape), market_price=prices
        )


log = bl.run(
    Logged([0.3, 0.8, 0.5, 1.2]),
    [bl.Campaign(bl.Truthful(), value=1.0, budget=math.inf)],
    "second",
    requests_per_day=2,
    days=2,
)
print(log.price)  # [[0.3 0.8] [0.5 0. ]]
```

To replay features, pass `features=bl.FeatureCodes(codes, values)`: `codes` maps each feature to an integer array of shape `(days, requests_per_day)`, and `values` maps it to its value names, so code 0 is the first name. [markets/replay.py](https://github.com/NovelioPI/bidlab/blob/main/examples/markets/replay.py) reads a CSV log with features and pCTR, samples each day to one request count, and tunes a shade on it.

## Late clicks and conversions

`Market(click_delay=0.0, conversion_delay=0.0)` sets how many seconds a click takes to reach the winner after the auction, and a conversion after its click. Each is a number, a pattern or a `Lift`, drawn per request, so conversions can arrive hours or days late. `bl.patterns.Exponential(scale)` is the usual model, with mean `scale`; `LogNormal` gives a longer tail, and `Triangular(left, mode, right)` a bounded one.

```python
class CountEvents(bl.Bidder):
    def __init__(self):
        self.clicks = self.conversions = 0

    def bid(self, value, request, oracle):
        return oracle.value

    def on_click(self, event):
        self.clicks += 1

    def on_conversion(self, event):
        self.conversions += 1


market = bl.Market(
    market_price=10.0,
    ctr=0.1,
    cvr=0.2,
    conversion_delay=bl.patterns.Exponential(6 * 3600),
)
log = bl.run(
    market,
    [bl.Campaign(CountEvents(), value=1.0, goal="cpc")],
    "second",
    requests_per_day=1000,
    days=2,
)
```

Each `bl.Event` holds `auction_time` and `time`, both `bl.Time`. Every request of a run has its own time, so `auction_time` finds the bidder's own record of that win. An event reaches the bidder before the first request at or after its time, so events arrive in time order across days. One due after the last request never arrives, though `log.clicked` and `log.converted` still count it; `log.click_delay` and `log.conversion_delay` record each request's delays.

## Metrics

`bl.metrics(log)` counts what each campaign won, spent and kept. Each field is a read-only array of shape `(days, campaigns)`, in currency or counts.

```python
metrics = bl.metrics(log)
print(metrics.surplus.sum(axis=0))
```

| Field | Meaning |
|---|---|
| `wins`, `clicks`, `conversions` | Impressions won, and their clicks and conversions |
| `spend` | The prices paid / 1000 |
| `value` | The goal's events × `value`: wins / 1000 for `"cpm"`, clicks for `"cpc"`, conversions for `"cpa"` |
| `surplus` | `value − spend` |
| `expected_surplus` | The true-rate CPM value of each won impression / 1000, minus `spend` |

`expected_surplus` leaves out the luck of the click and conversion draws. With rare conversions, it shows a gap between two bidders in fewer seeds than `surplus`. A click or conversion due after the last request still counts, as in `log.clicked`. `log.value` and `log.goal` record each campaign's value and goal.

### Save and load a run

`log.save(path)` writes the whole log to one compressed `.npz` file. `bl.RunLog.load(path)` reads it back with every field, the features and the logged values.

```python
log.save("run.npz")
log = bl.RunLog.load("run.npz")
print(bl.metrics(log).surplus.sum(axis=0))
```

The file holds plain arrays and no pickled objects, so loading one never runs code. `save` writes to `path` as given and adds no suffix.

## Built-in bidders

The built-ins are layers you stack, like `torch.nn` modules in `nn.Sequential`. `bl.Stack(*layers)` passes the value through them in order: each layer's `bid` gets the value the layer before it returned, and the last one's return is the bid. The request and the oracle are the same for every layer. They are reference baselines for your own bidders: each example checks one against a known answer.

| Bidder | Returns | Use |
|---|---|---|
| `bl.Truthful()` | `oracle.value`, the true CPM value | A first layer; alone, second price with no budget |
| `bl.Shade(factor)` | `factor` × the value it gets | A fixed shade in first price |
| `bl.AdaptivePacing(step=0.05)` | The value it gets / (1 + μ), capped at the budget left; μ rises when spend runs ahead of the day's pace | A budget in second price: Balseiro and Gur's adaptive pacing |

```python
paced = bl.Stack(bl.Truthful(), bl.AdaptivePacing())
shaded = bl.Stack(bl.Truthful(), bl.Shade(factor=0.8))
```

The first layer gets the campaign's value per goal event. For `goal="cpm"` that is already a CPM, so `bl.Shade(0.8)` alone works. For `"cpc"` or `"cpa"`, start with a layer that turns it into a CPM: `Truthful`, or your own model with `bl.cpm_value(request.goal, value, pctr, pcvr)`. Every layer gets every `update`, `on_click` and `on_conversion`, and can call `self.log`.

`Stack(Truthful(), AdaptivePacing())` keeps 99.4% to 99.9% of the best fixed multiplier chosen in hindsight, in [bidders/pacing.py](https://github.com/NovelioPI/bidlab/blob/main/examples/bidders/pacing.py). `paced.layers[1].multiplier` holds its current μ.

## Write a bidder

Subclass `bl.Bidder` and write `bid(self, value, request, oracle)`: return the bid, a CPM price. A bidder that does not need the oracle ignores it. Write `update` to learn from each result, and `on_click` and `on_conversion` to learn from the events. Call `self.log(name, value)` in any of them to record a number, as in PyTorch Lightning. Keep the bidder's own settings as constructor arguments. Read the true CPM value from `oracle.value`, or compute one with `bl.cpm_value` and your own rate estimates; reading the oracle is what a real bidder cannot do. If your bidder draws from `random` or `np.random`, call `bl.set_seed(seed)` before each run so its draws repeat.

```python
class FlatBid(bl.Bidder):
    def __init__(self, amount):
        self.amount = amount

    def bid(self, value, request, oracle):
        return max(self.amount, request.floor)


log = bl.run(
    market, [bl.Campaign(FlatBid(0.5), value=1.0)], "second", requests_per_day=100
)
```

### Log from a bidder

`self.log(name, value)` saves a number at the request being handled, in `log.logged[name]`. Each name has shape `(days, requests_per_day, campaigns)`, like `log.bids`.

```python
class WinRate(bl.Bidder):
    def __init__(self, factor):
        self.factor = factor
        self.bids = self.wins = 0

    def bid(self, value, request, oracle):
        return value * self.factor

    def update(self, result):
        self.bids += 1
        self.wins += result.won
        self.log("win_rate", self.wins / self.bids)


market = bl.Market(market_price=bl.patterns.LogNormal(math.log(0.7), 0.3))
log = bl.run(
    market,
    [bl.Campaign(WinRate(0.8), value=1.0)],
    "first",
    requests_per_day=1000,
    seed=0,
)
print(log.logged["win_rate"][0, ::200, 0])
```

| Rule | Why |
|---|---|
| A request nobody logged at holds NaN, and the last value logged at a request wins. | NaN keeps "not logged" apart from 0. |
| `on_click` and `on_conversion` log at the last request whose auction ran before the event arrived. | With no delay, that is the auction the event follows. |
| Outside a run, `self.log` does nothing. | A bidder can be called by hand. |
| A bidder in two campaigns of one run cannot log. | The log could not tell which campaign logged. |

Each logged name takes as much memory as `log.bids`: a week at 10 requests per second is about 48 MB per name and campaign.

## Examples

Each script runs on its own, prints its results, and ends with the answer to its question.

| Script | Question |
|---|---|
| [getting_started/basic.py](https://github.com/NovelioPI/bidlab/blob/main/examples/getting_started/basic.py) | Does shading to 80% of the value earn more surplus than truthful bidding? |
| [events/click_value.py](https://github.com/NovelioPI/bidlab/blob/main/examples/events/click_value.py) | In a second-price auction, does bidding value × pCTR keep more surplus than bidding value × the average pCTR? |
| [events/late_conversions.py](https://github.com/NovelioPI/bidlab/blob/main/examples/events/late_conversions.py) | When conversions arrive about 12 hours late, does counting only clicks a day old keep more surplus than counting every click? |
| [features/zone_shade.py](https://github.com/NovelioPI/bidlab/blob/main/examples/features/zone_shade.py) | In a first-price auction, does a shade per zone keep more surplus than one shade for every zone? |
| [markets/evening_market.py](https://github.com/NovelioPI/bidlab/blob/main/examples/markets/evening_market.py) | In a first-price auction, when the market price rises 1.5 times after 18:00, does a separate evening shade keep more surplus than one shade all day? |
| [markets/replay.py](https://github.com/NovelioPI/bidlab/blob/main/examples/markets/replay.py) | On a week of logged traffic, does a shade tuned on the first four days beat a fixed 80% shade on the last three? |
| [campaigns/budget.py](https://github.com/NovelioPI/bidlab/blob/main/examples/campaigns/budget.py) | With half the market cost as its budget, does shading to 50% win more impressions than truthful bidding? |
| [bidders/benchmark.py](https://github.com/NovelioPI/bidlab/blob/main/examples/bidders/benchmark.py) | Run alone on the same 20 seeds, does shading to 75% keep more surplus than shading to 80% on every seed? |
| [bidders/pacing.py](https://github.com/NovelioPI/bidlab/blob/main/examples/bidders/pacing.py) | With half the market cost as its budget, does adaptive pacing come within 2% of the best fixed multiplier in hindsight on every seed? |
| [bidders/learning_bidder.py](https://github.com/NovelioPI/bidlab/blob/main/examples/bidders/learning_bidder.py) | Does a bidder that learns from its results beat a fixed 80% shade? |
