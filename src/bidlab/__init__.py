"""bidlab: a bidder-side ad auction simulator.

Build a `Market`, a list of `Campaign` objects and an auction, then call `run`.
"""

from bidlab import patterns
from bidlab.auctions import NO_WINNER, Auction
from bidlab.bidders import (
    AdaptivePacing,
    Bidder,
    Event,
    Goal,
    Oracle,
    Request,
    Result,
    Shade,
    Stack,
    Truthful,
    cpm_value,
)
from bidlab.campaign import Campaign
from bidlab.clock import Time
from bidlab.features import FeatureCodes, Features
from bidlab.market import Lift, Market, MarketDraws
from bidlab.metrics import Metrics, metrics
from bidlab.seeding import set_seed
from bidlab.simulator import RunLog, run

__all__ = [
    "NO_WINNER",
    "AdaptivePacing",
    "Auction",
    "Bidder",
    "Campaign",
    "Event",
    "FeatureCodes",
    "Features",
    "Goal",
    "Lift",
    "Market",
    "MarketDraws",
    "Metrics",
    "Oracle",
    "Request",
    "Result",
    "RunLog",
    "Shade",
    "Stack",
    "Time",
    "Truthful",
    "cpm_value",
    "metrics",
    "patterns",
    "run",
    "set_seed",
]
