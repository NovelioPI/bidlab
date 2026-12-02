"""In a first-price auction, does a shade per zone keep more surplus than one shade for every zone?

Video's market price is 1.6 times the other zones', so the best shade differs
by zone. Each bidder's shades are the best on seeds 0 to 4, picked from 50%
to 100% in steps of 5%; both then run on seeds 5 to 9, alone, with no budget.
Both are `ZoneShade` bidders, which read the zone from ``request.features``;
one of them has the same shade for every zone.
"""

import math

import numpy as np

import bidlab as bl

VALUE = 1.0
REQUESTS_PER_DAY = 5000
TUNE_SEEDS = range(5)
TEST_SEEDS = range(5, 10)
FACTORS = [round(0.5 + 0.05 * i, 2) for i in range(11)]

market = bl.Market(
    market_price=bl.Lift(
        bl.patterns.LogNormal(math.log(0.5), 0.3), zone={"video": 1.6}
    ),
    features=bl.Features(zone={"news": 0.5, "games": 0.3, "video": 0.2}),
)
ZONES = ("news", "games", "video")


class ZoneShade(bl.Bidder):
    def __init__(self, factors):
        self.factors = factors

    def bid(self, value, request, oracle):
        return value * self.factors[request.features["zone"]]


def surplus_by_zone(factors: dict[str, float], seeds: range) -> dict[str, float]:
    total = dict.fromkeys(ZONES, 0.0)
    for seed in seeds:
        campaign = bl.Campaign(ZoneShade(factors), value=VALUE, budget=math.inf)
        log = bl.run(
            market, [campaign], "first", requests_per_day=REQUESTS_PER_DAY, seed=seed
        )
        zone = log.features.decode("zone")
        # Prices are CPM, so one impression's surplus is (value - price) / 1000.
        kept = np.where(log.winner == 0, VALUE - log.price, 0.0) / 1000
        for name in ZONES:
            total[name] += float(kept[zone == name].sum())

    return {name: kept / len(seeds) for name, kept in total.items()}


def same_shade(factor: float) -> dict[str, float]:
    return dict.fromkeys(ZONES, factor)


tuning = {factor: surplus_by_zone(same_shade(factor), TUNE_SEEDS) for factor in FACTORS}
one_shade = max(FACTORS, key=lambda factor: sum(tuning[factor].values()))
per_zone = {
    name: max(FACTORS, key=lambda factor: tuning[factor][name]) for name in ZONES
}

single = sum(surplus_by_zone(same_shade(one_shade), TEST_SEEDS).values())
zoned = sum(surplus_by_zone(per_zone, TEST_SEEDS).values())
print(f"one shade {one_shade:.0%}: surplus per run {single:.4f}")
print(f"shade per zone {per_zone}: surplus per run {zoned:.4f}")
print(
    f"Answer: {'yes' if zoned > single else 'no'}, a shade per zone keeps "
    f"{zoned:.4f} against {single:.4f} for one shade."
)
