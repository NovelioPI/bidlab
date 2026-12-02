"""On a week of logged traffic, does a shade tuned on the first four days beat a fixed 80% shade on the last three?

``data/auction_log.csv.gz`` is a synthetic log shaped like a DSP's: one row
per bid request, with its time, zone, device, floor, price to beat and the
pCTR model's prediction. `Replay` overrides `Market.draw` to return the
logged rows in place of drawn ones, and its pCTR stands in for the true
click rate. Each run samples 300 of a day's rows with the run's seed, so
every day has the same request count. A campaign worth 0.4 per click bids a
shade of value × pCTR in a first-price auction. Surplus is
``expected_surplus``, so the luck of the click draws does not decide it.
"""

import csv
import datetime as dt
import gzip
import math
from pathlib import Path

import numpy as np

import bidlab as bl

LOG = Path(__file__).parent.parent / "data" / "auction_log.csv.gz"
CLICK_VALUE = 0.4
REQUESTS_PER_DAY = 300
TUNE_DAYS, TEST_DAYS = range(4), range(4, 7)
FACTORS = [round(0.4 + 0.05 * step, 2) for step in range(13)]
SEEDS = range(5)
SECONDS_PER_DAY = 86_400


def read_log(path: Path) -> dict[str, np.ndarray]:
    with gzip.open(path, "rt", newline="") as file:
        rows = list(csv.DictReader(file))

    stamps = [dt.datetime.fromisoformat(row["timestamp"]) for row in rows]
    first = stamps[0].date()
    columns = {
        "day": np.array([(stamp.date() - first).days for stamp in stamps]),
        "second": np.array(
            [stamp.hour * 3600 + stamp.minute * 60 + stamp.second for stamp in stamps],
            dtype=float,
        ),
    }
    for name in ("floor", "market_price", "pctr"):
        columns[name] = np.array([float(row[name]) for row in rows])

    for name in ("zone", "device"):
        columns[name] = np.array([row[name] for row in rows])

    return columns


class Replay(bl.Market):
    def __init__(self, log: dict[str, np.ndarray], days: range):
        # Every request comes from the log, so the drawn settings go unused.
        super().__init__(market_price=0.0)
        self.log = log
        self.days = days

    def draw(
        self, rng: np.random.Generator, requests_per_day: int, days: int = 1
    ) -> bl.MarketDraws:
        rows = []
        for day in self.days[:days]:
            (in_day,) = np.nonzero(self.log["day"] == day)
            # The log is in time order, so sorted row numbers keep the day in order.
            rows.append(np.sort(rng.choice(in_day, requests_per_day, replace=False)))

        picked = np.array(rows)
        names = {name: tuple(np.unique(self.log[name])) for name in ("zone", "device")}
        codes = {
            name: np.searchsorted(values, self.log[name][picked])
            for name, values in names.items()
        }
        return bl.MarketDraws(
            time=self.log["second"][picked],
            market_price=self.log["market_price"][picked],
            floor=self.log["floor"][picked],
            ctr=self.log["pctr"][picked],
            features=bl.FeatureCodes(codes, names),
        )


def surplus(log: dict[str, np.ndarray], days: range, factor: float) -> float:
    total = 0.0
    for seed in SEEDS:
        campaign = bl.Campaign(
            bl.Stack(bl.Truthful(), bl.Shade(factor=factor)),
            value=CLICK_VALUE,
            goal="cpc",
            budget=math.inf,
        )
        run_log = bl.run(
            Replay(log, days),
            [campaign],
            "first",
            requests_per_day=REQUESTS_PER_DAY,
            days=len(days),
            seed=seed,
        )
        total += float(bl.metrics(run_log).expected_surplus.sum())

    return total / len(SEEDS)


log = read_log(LOG)
print(f"log: {len(log['day'])} requests over {log['day'].max() + 1} days")
tuned = max(FACTORS, key=lambda factor: surplus(log, TUNE_DAYS, factor))
tuned_surplus = surplus(log, TEST_DAYS, tuned)
fixed_surplus = surplus(log, TEST_DAYS, 0.8)
print(f"shade tuned on days 0-3: {tuned:.0%}")
print(f"days 4-6, tuned shade: expected surplus {tuned_surplus:.4f}")
print(f"days 4-6, 80% shade:   expected surplus {fixed_surplus:.4f}")
print(
    f"Answer: {'yes' if tuned_surplus > fixed_surplus else 'no'}, the tuned "
    f"{tuned:.0%} shade keeps {tuned_surplus:.4f} against {fixed_surplus:.4f}."
)
