# Changelog

This file lists the changes in each bidlab release, newest first.

bidlab follows [semantic versioning](https://semver.org/). Before 1.0, a minor version may break the API; each break is listed under **Breaking**.

## 0.7.1 (2026-12-02)

### Added

- `RunLog.save(path)` writes a log to one compressed `.npz` file, and `RunLog.load(path)` reads it back. The file holds no pickled objects, so loading it runs no code.
- `FeatureCodes.names(feature)` returns a feature's value names in code order.
- `run(..., progress=True)` shows a tqdm progress bar of the requests run. It is off by default. tqdm is now a dependency.

## 0.7.0 (2026-12-02)

### Breaking

- bidlab is rewritten from a small core. `run(market, campaigns, auction, requests_per_day, days=1, seed=None)` runs one list of campaigns and returns a `RunLog` of budgets, bids, winners, prices, market draws and events.
- `Market(market_price, floor=0.0, ctr=0.0, cvr=0.0, click_delay=0.0, conversion_delay=0.0, features=None)` draws the market price, floor, event rates, event delays and features. Segments, number features, per-campaign rates, `BySegment`, `custom` and `ReplayMarket` are removed (override `Market.draw` to replay a log); `bl.markets.Features` is now `bl.Features`, with category features only.
- `Bidder.bid(value, request, oracle)` returns the bid from the value so far, so bidders stack in `bl.Stack`. `update(result)` learns from each auction. `Truthful()`, `Shade(factor)` and `AdaptivePacing(step)` are the built-in bidders, and `Stack(*layers)` chains them for this signature. `Truthful` replaces `OracleValue`.
- `Campaign(bidder, value, goal="cpm", budget=None, budget_fraction=1.0)` holds the value and the budget. `name`, `base_value` and `event` are removed; `goal` replaces `event`.
- Bids and prices are CPM, as in OpenRTB, and budgets are currency: see [Goals and CPM prices](#goals-and-cpm-prices).
- Removed: `SimConfig`, the old `Event` (`bl.Event` is now a click or conversion), `Linear`, `PidPacing`, the bandit bidders, `Feedback` with its report `interval` and `report_delay` (click and conversion delays are now market settings), `competing=False` (run each campaign alone with the same seed: the campaigns never change the draws), `self.log` with a dict, name prefixes and `log_state`, callbacks, progress bars, profiling, the old metric functions (`bl.metrics` replaces them), `Results`, seed lists and `workers`.
- `bl.patterns` keeps `Beta`, `LogNormal`, `Uniform` and `Normal`; the lowercase aliases and `MultivariateNormal` are removed.
- numpy is the only dependency; the `pandas` extra is removed.
- `run` takes the auction as `"first"` or `"second"`. `FirstPrice`, `SecondPrice` and `reserve` are removed; the market's `floor` is the lowest bid that can win.

### Events

- `Market(ctr=..., cvr=...)` sets the chance a won impression is clicked, and the chance a click converts: a number in [0, 1] or a pattern, such as `Beta`.
- `bl.Oracle(ctr, cvr, market_price, value)` holds what only the simulator knows: the step's true rates, market price and true CPM value. `bid` gets it beside the `Request`, not inside it. The winner learns of its events through `Bidder.on_click` and `Bidder.on_conversion`; a loser gets none.
- `RunLog` records `ctr`, `cvr`, `clicked` and `converted`. Events come from their own stream, drawn for every step before the auctions, so a seed gives the same click draws whichever bidder wins.

### Budgets

- `run` draws the whole market first. A campaign with `budget=None` gets `budget_fraction` × `MarketDraws.cost`: the cost of winning every impression worth its price, alone against the market. `budget=math.inf` means no budget.
- The budget caps spend: a bid above the budget left counts as no bid. `bid` gets the campaign's `value`, and `Request` shows `budget_left`; `RunLog.budget` records each campaign's budget.
- `Campaign(min_bid=0.0, max_bid=None)` limits each bid: a bid below `min_bid` counts as 0, and a bid above `max_bid` counts as `max_bid`.

### Days and the clock

- `run(market, campaigns, auction, requests_per_day, days=1, seed=None)` runs `days` days of `requests_per_day` requests, one auction each. Each day, every campaign's budget left resets, and a `budget=None` budget is sized from that day's draws. Bidders keep their state between days.
- `Request` shows `requests_left`, the requests left in the day with this one included, and `time`, a `bl.Time(day, now_s)`, where `now_s` is the seconds since midnight, with `hour`, `minute` and `second`. A run has no calendar date: days count from 0. `Result` has no step index.
- Requests spread evenly over the day. `Features(hour_bucket=[0.1, 0.2, 0.3, 0.4])` splits the day into equal buckets of hours, whose shares set the traffic; the count must divide 24. A request's bucket comes from its time, so `Lift(0.5, hour_bucket={"18-24": 1.5})` sets prices by hour.
- `RunLog` arrays have shape `(days, requests_per_day)`, `bids` has `(days, requests_per_day, campaigns)` and `budget` has `(days, campaigns)`, even with one day. `RunLog.time` and `MarketDraws.time` hold each request's time. `Market.draw(rng, requests_per_day, days=1)` draws the whole run, and `MarketDraws.cost` returns one cost per day.

### Features

- `Market(features=bl.Features(device={"mobile": 0.7, "desktop": 0.3}, zone=3))` gives each request one value of each category feature, drawn by its shares from its own stream.
- `bl.Lift(base, **multipliers)` makes a market setting depend on the features: `ctr=bl.Lift(0.02, device={"mobile": 1.5})`. Each listed value multiplies the base, and the multipliers of different features stack.
- `Request.features` shows every bidder the request's values, such as `{"device": "mobile"}`. `RunLog.features` records each step's value as a code: `log.features["zone"]` is an array of codes, `log.features.decode("zone")` gives the value names, `log.features.at(day, request)` gives one request's values, and `log.features.info()` prints which code is which value.

### Custom markets

- Subclass `Market` and write `on_day(day)`, `on_hour(time)`, `on_minute(time)` or `on_second(time)` to change `market_price`, `floor`, `ctr`, `cvr` or `features` over time. Each hook's changes last for its period only. Feature shares and, in `on_day`, `hour_bucket` shares may change; feature names and values may not.
- The hooks run first; then each set of equal settings draws its requests at once, from its own stream in order of first use. A market whose hooks change nothing draws as a plain market. `Lift` and `Features` compare by value, so equal settings built inside a hook draw together.
- `Market` is mutable, so hooks can assign its settings; they are checked after each hook.
- `pattern * number` returns `bl.patterns.Scaled`, and `Lift * number` scales its base, so `self.market_price *= 1.5` works for a number, a pattern or a `Lift`.
- To replay logged requests, a subclass overrides `Market.draw` and returns a `MarketDraws` of the logged values. Only `time` and `market_price` are required; the other settings default as in `Market`, and a number sets one for every request. `bl.FeatureCodes` is exported to build its features.
- `MarketDraws` checks its arrays: one 2-D shape, times in [0, 86400) and in order within a day, finite prices, floors and delays >= 0, and rates in [0, 1]. `run` raises when `draw` returns a shape other than `(days, requests_per_day)`.

### Late clicks and conversions

- `Market(click_delay=0.0, conversion_delay=0.0)` sets the seconds from the auction until a click reaches the winner, and from the click until its conversion does: a number, a pattern or a `Lift`, drawn per request and open to the hooks.
- `Result` holds `bid`, `won` and `price` only. `Bidder.on_click(event)` and `Bidder.on_conversion(event)` get a `bl.Event(auction_time, time)` once the delay passes: before the first request at or after `time`, or right after `update` when the delay is 0. Events arrive in time order across days; one due after the last request never arrives.
- `bl.patterns.Exponential(scale)` draws as `rng.exponential(scale)`: a wait with mean `scale`, the usual model of a conversion delay. `bl.patterns.Triangular(left, mode, right)` draws as `rng.triangular`: a value in [left, right], most likely at `mode`.
- `RunLog` and `MarketDraws` record `click_delay` and `conversion_delay`. `log.clicked` and `log.converted` count every event, delivered or not.

### Goals and CPM prices

- Bids, `market_price`, `floor`, `min_bid`, `max_bid`, `log.price` and `Result.price` are CPM, as in OpenRTB: a won impression costs its price / 1000. Budgets, `RunLog.budget`, `Request.budget_left` and `MarketDraws.cost` are currency, so a budget buys 1000 times more impressions than in 0.6.0. A bid counts as no bid when bid / 1000 is above the budget left.
- `Campaign(goal="cpm")` sets what `value` counts, as in a DSP campaign: `"cpm"` values 1,000 impressions, `"cpc"` a click and `"cpa"` a conversion, such as a target CPA.
- `Request.goal` tells the bidder what the campaign's value counts, and `Oracle.value` is the CPM value with the true rates: `value`, `value × ctr × 1000` or `value × ctr × cvr × 1000`. `bl.cpm_value(goal, value, ctr, cvr)` does the same with a bidder's own estimates.
- `Truthful` bids `oracle.value`, and `Shade(factor)` bids `factor` times the value it gets: alone, the campaign's value, a CPM for `goal="cpm"`; in `Stack(Truthful(), Shade(0.8))`, 80% of the true CPM value. A `budget=None` budget sums each request's true CPM value, and `MarketDraws.cost` takes one value per request.

### Metrics

- `bl.metrics(log)` returns `Metrics`: each campaign's `wins`, `clicks`, `conversions`, `spend`, `value`, `surplus` and `expected_surplus` per day, as read-only arrays of shape `(days, campaigns)`. Money is in currency.
- `value` counts the campaign's goal events: wins / 1000 for `"cpm"`, clicks for `"cpc"` and conversions for `"cpa"`. `expected_surplus` uses the true rates in place of the click and conversion draws.
- `RunLog.value` and `RunLog.goal` record each campaign's value and goal, so a log holds what a win was worth.
- `self.log(name, value)` in any bidder hook records a number at the request being handled. `RunLog.logged[name]` has shape `(days, requests_per_day, campaigns)`, with NaN where nothing was logged. An event hook logs at the last auction before the event arrived. Outside a run it does nothing; a bidder in two campaigns of one run raises `ValueError` when it logs.

### Bidders

- `bl.Stack(*layers)` runs bidders in order, like `nn.Sequential`: the value flows through the layers, each `bid` getting what the one before it returned, while the request and the oracle stay the same. The first layer gets the campaign's value per goal event. Every layer gets every `update`, `on_click` and `on_conversion` and can call `self.log`.
- `bl.AdaptivePacing(step=0.05)` is Balseiro and Gur's adaptive pacing: it bids the value it gets / (1 + μ), capped at the budget left, and moves μ after each auction by `step × (spend / pace − 1)`, where the pace is the day's budget / its requests. μ carries over between days. `examples/bidders/pacing.py` checks it against the best fixed multiplier in hindsight.

### Added

- `bl.set_seed(seed)` seeds `random` and numpy's global generator, for bidder code that draws from them. `run` never draws from them.
- `run(seed=None)`, the default, takes the last `set_seed` seed, or fresh entropy when there is none. `RunLog.seed` records the seed used.
- `Request`, `Oracle` and `Result` are `slots=True` dataclasses, not frozen: each bidder gets its own, and a frozen field costs about 70 ns per bid. `Time` and `Event` are frozen, so `Time` can key a dict.
- `Campaign.bid` before `start` raises ValueError that says to call `start` first.

## 0.6.0 (2026-11-24)

### Markets

- `bl.markets.ReplayMarket(table, ...)` replays a log: row i of a polars or pandas DataFrame, or a dict of arrays, is the draw of step i. Arguments name the columns for rates (one shared, or one per campaign), market price, floor, segment, features and time. `SimConfig` raises when the rows are not `episodes × steps`.
- `price_low`, `price_high` and `price_distribution` fill unknown market prices, as in a first-price log: each run draws them from the distribution, cut to each row's bounds.
- `MarketDraw(time=...)` sets a step's time in seconds from the episode start. The `time`, `time_left` and `hour_of_day` inputs, `BidResult.time` and feedback delivery follow it. Runs without it are unchanged, bit for bit.

## 0.5.0 (2026-11-23)

### Breaking

- `run_many` is removed: `run` takes the seed. `run(config, seed=[0, 1, 2])`, or any other iterable of ints, returns the `Results` that `run_many(config, seeds=[0, 1, 2])` did, with the same `workers`, `callbacks`, `progress_bar` and `profiler` arguments. `seed=[42]` also returns `Results`.
- `SimConfig.seed` is removed: pass `run(config, seed=7)`. The seed defaults to 0, and `RunLog.seed` records it. A `RunLog` built by hand needs `seed`.
- `run` takes `callbacks`, `progress_bar` and `profiler` as keywords only.
- Callback hooks are renamed: `on_run_many_start(config, seeds)` is `on_seeds_start(config, seeds)` and `on_run_many_end(results)` is `on_seeds_end(results)`. `on_run_start(config)` is `on_run_start(config, seed)`, so a callback sees the seed during a run.
- Every `Campaign` setting after `bidder` is keyword-only: `Campaign(name, bidder, budget=..., base_value=...)`. A positional budget would now swap with the value, so it raises `TypeError`.
- `Campaign.budget` defaults to None, which sizes the budget from the market. Set `budget` to keep a fixed budget.
- A `RunLog` built by hand needs `budgets`.
- Seed-list results and their CSV files have a new `budget` column.
- Seed-list results have nine new columns after `regret`, so `revenue` and `welfare` move right in a CSV. Code that reads columns by name is not affected.

### Added

- `run(config, seed)` raises `TypeError` for a seed that is neither an int nor an iterable of ints (a bool counts as neither), and `ValueError` for an empty seed list or for `workers > 1` with an int seed.
- `Callback.on_seed_progress(seed, episode, step)` reports each seed's progress in a seed list, about 20 times per episode and at its last step, in the main process, also with `workers > 1`.
- `ProgressBar` labels a run's bar `seed 42 episode 1/3`. For a seed list it shows a `seeds` line and one line per running seed, at most `workers` of them.

### Campaigns

- `Campaign(budget=None)` sizes each budget from the market: the mean cost per episode of every request worth its cost to the campaign, which is what a truthful bidder spends with no limit. The run replays its own market draws once to find it, so no random draw changes.
- `Campaign(budget_fraction=f)` scales the budget, set or sized, for budget sweeps.
- `RunLog.budgets`, `EpisodeReport.budget` and the `budget` metric hold the budget each campaign got; `budget_used` and `regret` use it.

### Metrics

- New campaign metrics in `campaign_metrics` and seed-list results: `win_rate`, `expected_surplus`, `budget_out`, `cvr` and `cost_per_expected_event`.
- `lost_budget`, `lost_floor`, `lost_market` and `lost_rival` count why each request was lost. `docs/metrics.md` gives the order of the rules.
- `budget_out` is the share of the episode before the budget first blocked a win. Seed-list results average it over the episodes that ran out.
- `segment_metrics` and `results.segment_rows` have `expected_surplus`.

### Profiling

- `run(config, profiler=True)` times every hook of every bidder node and samples memory into `RunLog.profile`, a `bl.Profile`. `Profile.summary()` prints a table of total and self time per hook, slowest first, then wall time, steps per second, simulator time and memory.
- `run(config, seed=[...], profiler=True)` gives one `Profile` per seed in `Results.profile`, in seed order.
- `Profile.save_csv(path)` and `Results.save_profile_csv(path)` write the rows with their seed and run totals to a CSV file, with exact times.
- Profiles change no array and take no part in `RunLog` `==` or `Results.equals`. Without `profiler=True`, runs keep their speed and every bit.
- `psutil` is a new runtime dependency, used to read memory on every OS.

## 0.4.0 (2026-11-23)

### Breaking

- `RunLog.winner` is removed. `RunLog.won`, `price`, `clicked` and `converted` now have shape (episodes, steps, campaigns); `price` is 0 where a campaign lost. Replace `log.winner == i` with `log.won[..., i]`.

### Simulation

- `SimConfig(competing=False)` runs each campaign alone against the market price, on one shared market draw, to compare bidders on the same traffic. Every draw then needs a market price; platform `revenue` and `welfare` are NaN, and `regret` replays without other campaigns' bids.

## 0.3.1 (2026-11-23)

### Callbacks

- `run` and `run_many` show a `bl.ProgressBar` by default; pass `progress_bar=False` to hide it. `run_many` shows only its seed bar.

## 0.3.0 (2026-11-23)

### Markets

- `bl.Market` is the market base class; `bl.markets.Market` still works.

### Callbacks

- `bl.ProgressBar()` shows a tqdm progress bar: the current episode's steps in `run`, seeds in `run_many`. bidlab now depends on `tqdm`.
- `Callback.on_step_end(episode, step)` runs in `run` after each step's auction.
- `Callback.on_run_many_start(config, seeds)` and `Callback.on_run_many_end(results)` run before the first seed and after the last in `run_many`.

### Results

- `print(results)`, or `results` in a notebook, shows the summary table instead of the raw rows.

### Bidders

- A bidder prints as its constructor call, such as `Stack(OracleValue(), PidPacing(kp=5.0))`, also inside `SimConfig` and `RunLog`. It reads each argument from the attribute of the same name; without one, it prints as before.
- `UcbMultiplier` keeps `min_multiplier`, `max_multiplier` and `multiplier_step` as attributes.

## 0.2.0 (2026-11-23)

### Simulation

- `SimConfig(feedback=bl.Feedback(interval=, report_delay=, conversion_delay=))` delays what a bidder learns, in seconds. The defaults are 0, so runs without it keep every number.
- Under a `report_delay`, the `budget_left` input counts only the spend in delivered results; the bid cap still uses the true budget.
- Feedback still pending after an episode's last auction is delivered before `on_episode_end`.

### Bidders

- `Bidder.update_conversions(conversions)` receives late conversions as `bl.Conversion(time, realized_value)` under a `conversion_delay`; `BidResult.converted` is then False.
- `UcbMultiplier` adds late conversion value to its arm reward.

## 0.1.0 (2026-11-22)

The first release on PyPI.

### Simulation

- `bl.run(config)` runs one simulation and returns a read-only `RunLog`.
- `bl.run_many(config, seeds, workers=...)` runs one simulation per seed, in parallel if asked, and returns `Results` tables per campaign and per segment.
- Runs repeat bit for bit for a seed. Adding a campaign leaves the other campaigns' draws unchanged.
- `bl.Callback` hooks read a run as it goes, without changing it.

### Bidders

- Subclass `bl.Bidder`. Its `forward` names the inputs it needs, such as `budget_left`, `time_left`, `floor` or `features`.
- `bl.Stack` passes each bidder's output to the next as `value`, such as `bl.Stack(bl.OracleValue(), bl.PidPacing())`.
- A bidder can hold child bidders; each gets its own random stream and hooks.
- `self.log(name, value)` saves any number per step or episode into `RunLog.logged` and `Results.logged`.
- Built-in bidders: `OracleValue`, `Linear`, `PidPacing` and `UcbMultiplier`.

### Campaigns and auctions

- `bl.Campaign` holds a budget, a base value, the event it pays for (`impression`, `click` or `conversion`), an optional CPA target and target segments.
- `bl.FirstPrice` and `bl.SecondPrice` take a reserve price.

### Markets

- `LogisticMarket(ctr=, cvr=)` sets click and conversion rates directly, or through logit biases.
- Public features: bidders see the first `public_features` numbers of each step's feature vector.
- Outside competition: a market price and a floor per auction, which can follow each campaign's value.
- `Segmented` splits traffic into segments with their own rates or lifts.
- `IndependentValues` draws each probability from any scipy distribution.
- Subclass `bl.markets.Market` to write your own.

### Metrics

- Per campaign: spend, wins, clicks, conversions, surplus, budget used, CTR, CPC, CPA, CPA violation, CPA score and regret.
- Per platform: revenue and welfare. Per segment: spend, wins, clicks, conversions and surplus.
