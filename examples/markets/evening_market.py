"""In a first-price auction, when the market price rises 1.5 times after 18:00, does a separate evening shade keep more surplus than one shade all day?

`Evening` is a custom market: its ``on_hour`` hook raises the price for the
hours from 18:00, and the change lasts for that hour only. `TimeShade` reads
the hour from ``request.time``. One shade is tuned for all hours first, then
the evening shade with the day shade kept, both on seeds 0 to 4 and from 50%
to 100% in steps of 5%. Both bidders then run on seeds 5 to 9, alone, with no
budget.
"""

import math

import numpy as np

import bidlab as bl

VALUE = 1.0
EVENING = 18
REQUESTS_PER_DAY = 4800
TUNE_SEEDS = range(5)
TEST_SEEDS = range(5, 10)
FACTORS = [round(0.5 + 0.05 * i, 2) for i in range(11)]


class Evening(bl.Market):
    def on_hour(self, time):
        if time.hour >= EVENING:
            self.market_price *= 1.5


market = Evening(market_price=bl.patterns.LogNormal(math.log(0.5), 0.3))


class TimeShade(bl.Bidder):
    def __init__(self, day: float, evening: float):
        self.day = day
        self.evening = evening

    def bid(self, request):
        factor = self.evening if request.time.hour >= EVENING else self.day
        return request.value * factor


def surplus(day: float, evening: float, seeds: range) -> float:
    total = 0.0
    for seed in seeds:
        campaign = bl.Campaign(TimeShade(day, evening), value=VALUE, budget=math.inf)
        log = bl.run(
            market, [campaign], "first", requests_per_day=REQUESTS_PER_DAY, seed=seed
        )
        # Prices are CPM, so one impression's surplus is (value - price) / 1000.
        total += float(np.where(log.winner == 0, VALUE - log.price, 0.0).sum()) / 1000

    return total / len(seeds)


one_shade = max(FACTORS, key=lambda factor: surplus(factor, factor, TUNE_SEEDS))
evening_shade = max(FACTORS, key=lambda factor: surplus(one_shade, factor, TUNE_SEEDS))

single = surplus(one_shade, one_shade, TEST_SEEDS)
split = surplus(one_shade, evening_shade, TEST_SEEDS)
print(f"one shade {one_shade:.0%}: surplus per run {single:.4f}")
print(f"day {one_shade:.0%}, evening {evening_shade:.0%}: surplus per run {split:.4f}")
print(
    f"Answer: {'yes' if split > single else 'no'}, an evening shade keeps "
    f"{split:.4f} against {single:.4f} for one shade."
)
