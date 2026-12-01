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
STEPS = 5000

market = bl.Market(market_price=bl.patterns.LogNormal(math.log(0.5), 0.4))

wins = {}
for name, bidder in [("truthful", bl.Truthful()), ("shaded", bl.Shade(factor=0.5))]:
    campaign = bl.Campaign(bidder, value=VALUE, budget_fraction=0.5)
    log = bl.run(market, [campaign], "second", steps=STEPS, seed=0)
    # One episode: its row of the log.
    won = log.winner[0] == 0
    wins[name] = int(won.sum())
    last = int(won.nonzero()[0].max())
    print(
        f"{name:>8}: {wins[name]} wins, spend {log.price.sum():.1f} of "
        f"{log.budget[0, 0]:.1f}, last win at step {last}"
    )

answer = "yes" if wins["shaded"] > wins["truthful"] else "no"
print(
    f"Answer: {answer}, shading to 50% wins {wins['shaded']} impressions "
    f"against {wins['truthful']} for truthful bidding."
)
