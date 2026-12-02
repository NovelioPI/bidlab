"""With half the market cost as its budget, does shading to 50% win more impressions than truthful bidding?

``budget_fraction=0.5`` sets each budget to half of what winning every
impression worth the value would cost, so the budget is equally tight in any
market. In a second-price auction, the truthful bidder wins every impression
worth its price until its budget runs out. The shaded bidder wins only the
cheaper impressions, so the same budget lasts longer.
"""

import math

import bidlab as bl

VALUE = 1.0
REQUESTS_PER_DAY = 5000
SECONDS_PER_HOUR = 3600

market = bl.Market(market_price=bl.patterns.LogNormal(math.log(0.5), 0.4))

wins = {}
for name, bidder in [("truthful", bl.Truthful()), ("shaded", bl.Shade(factor=0.5))]:
    campaign = bl.Campaign(bidder, value=VALUE, budget_fraction=0.5)
    log = bl.run(
        market, [campaign], "second", requests_per_day=REQUESTS_PER_DAY, seed=0
    )
    # One day: its row of the log.
    won = log.winner[0] == 0
    wins[name] = int(won.sum())
    last = log.time[0, won].max() / SECONDS_PER_HOUR
    # Prices are CPM, so each win spends price / 1000 of the budget.
    spend = log.price.sum() / 1000
    print(
        f"{name:>8}: {wins[name]} wins, spend {spend:.4f} of "
        f"{log.budget[0, 0]:.4f}, last win at hour {last:.1f}"
    )

answer = "yes" if wins["shaded"] > wins["truthful"] else "no"
print(
    f"Answer: {answer}, shading to 50% wins {wins['shaded']} impressions "
    f"against {wins['truthful']} for truthful bidding."
)
