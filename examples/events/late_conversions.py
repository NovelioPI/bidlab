"""When conversions arrive about 12 hours late, does counting only clicks a day old keep more surplus than counting every click?

Both campaigns have ``goal="cpa"`` with a value of 10 per conversion, and
bid 10 × pCTR × their own CVR estimate: conversions seen / clicks counted,
starting from 1 conversion in 20 clicks. `ConversionRate(mature_after=0)` counts every click at once, so
its recent clicks have had no time to convert. `ConversionRate(mature_after=DAY)`
counts a click, and its conversion, only once the click is a day old. Each
bidder runs alone against the same market, with the same seeds and no
budget.
"""

import math
from collections import deque

import bidlab as bl

CONVERSION_VALUE = 10.0
TRUE_CVR = 0.1
DAY = 86_400.0
SEEDS = range(3)

market = bl.Market(
    market_price=bl.patterns.LogNormal(math.log(40.0), 0.5),
    ctr=bl.patterns.Beta(2, 38),
    cvr=TRUE_CVR,
    conversion_delay=bl.patterns.LogNormal(math.log(12 * 3600), 0.5),
)


def seconds(time: bl.Time) -> float:
    return time.day * DAY + time.now_s


class ConversionRate(bl.Bidder):
    def __init__(self, mature_after: float):
        self.mature_after = mature_after
        self.clicks = 20
        self.conversions = 1
        # Clicks not yet counted: (click time, auction time), oldest first.
        self.young: deque[tuple[float, float]] = deque()
        # Whether each young click has converted, by auction time.
        self.converted: dict[float, bool] = {}

    @property
    def cvr(self) -> float:
        return self.conversions / self.clicks

    def bid(self, request: bl.Request) -> float:
        now = seconds(request.time)
        while self.young and self.young[0][0] <= now - self.mature_after:
            _, auction = self.young.popleft()
            self.clicks += 1
            self.conversions += self.converted.pop(auction)

        return bl.cpm_value(request.goal, request.value, request.oracle.ctr, self.cvr)

    def on_click(self, event: bl.Event) -> None:
        auction = seconds(event.auction_time)
        self.young.append((seconds(event.time), auction))
        self.converted[auction] = False

    def on_conversion(self, event: bl.Event) -> None:
        auction = seconds(event.auction_time)
        if auction in self.converted:
            self.converted[auction] = True
        else:
            self.conversions += 1


def surplus(mature_after: float) -> tuple[float, float]:
    total, cvr = 0.0, 0.0
    for seed in SEEDS:
        bidder = ConversionRate(mature_after)
        campaign = bl.Campaign(
            bidder, value=CONVERSION_VALUE, goal="cpa", budget=math.inf
        )
        log = bl.run(
            market, [campaign], "second", requests_per_day=10_000, days=5, seed=seed
        )
        # Prices are CPM, so the impressions cost price / 1000 each.
        total += CONVERSION_VALUE * log.converted.sum() - log.price.sum() / 1000
        cvr += bidder.cvr

    return total / len(SEEDS), cvr / len(SEEDS)


every_click, every_cvr = surplus(mature_after=0.0)
day_old, day_old_cvr = surplus(mature_after=DAY)
print(f"true CVR: {TRUE_CVR}")
print(f"every click:  surplus {every_click:.1f}, final CVR estimate {every_cvr:.3f}")
print(f"day-old only: surplus {day_old:.1f}, final CVR estimate {day_old_cvr:.3f}")
print(
    f"Answer: {'yes' if day_old > every_click else 'no'}, "
    f"counting day-old clicks keeps {day_old:.1f} against {every_click:.1f}."
)
