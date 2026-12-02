"""`run`: the auction loop, and `RunLog`, what it records."""

import heapq
import itertools
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import cast

import numpy as np
import numpy.typing as npt
from tqdm import tqdm

from bidlab.auctions import NO_WINNER, Auction, pick_winner
from bidlab.bidders import Bidder, Event, Goal, Result, Stack, log_writers
from bidlab.campaign import Campaign
from bidlab.clock import SECONDS_PER_DAY, Time
from bidlab.features import FeatureCodes
from bidlab.market import Market
from bidlab.seeding import get_seed

# What RunLog.save writes: each array under its field name, the others by prefix.
_FILE_FORMAT = "bidlab.RunLog/1"
_ARRAY_FIELDS = (
    "value",
    "budget",
    "bids",
    "winner",
    "price",
    "time",
    "market_price",
    "floor",
    "ctr",
    "cvr",
    "click_delay",
    "conversion_delay",
    "clicked",
    "converted",
)
_REQUIRED_KEYS = {"format", "seed", "goal", *_ARRAY_FIELDS}
_FEATURES = "features/"
_FEATURE_NAMES = "feature_names/"
_LOGGED = "logged/"
# Requests per progress bar update; one update per request would slow the loop.
_PROGRESS_STEP = 1000


@dataclass(frozen=True, eq=False)
class RunLog:
    """What a run recorded, one row per request.

    The arrays are read-only. Each array without its own shape below has shape
    ``(days, requests_per_day)``, such as ``log.winner[day, request]``.

    Parameters
    ----------
    seed : int
        The run's seed.
    value : numpy.ndarray
        Shape ``(campaigns,)``: each campaign's value of one goal event.
    goal : tuple of str
        Each campaign's goal: ``"cpm"``, ``"cpc"`` or ``"cpa"``.
    budget : numpy.ndarray
        Shape ``(days, campaigns)``: each campaign's budget for each day, in
        currency, with a None budget sized from that day's draws.
    bids : numpy.ndarray
        Shape ``(days, requests_per_day, campaigns)``.
    winner : numpy.ndarray
        The winning campaign's index, or -1 when no campaign won.
    price : numpy.ndarray
        The CPM price the winner paid; 0 without a winner. The impression
        cost price / 1000.
    time : numpy.ndarray
        The second of the day at which the request arrived.
    market_price : numpy.ndarray
        The highest bid from outside the campaigns, a CPM price.
    floor : numpy.ndarray
        The market's floor.
    ctr : numpy.ndarray
        The market's click rate.
    cvr : numpy.ndarray
        The market's conversion rate.
    click_delay : numpy.ndarray
        The market's seconds from the auction until a click reaches the
        winner.
    conversion_delay : numpy.ndarray
        The market's seconds from the click until its conversion reaches the
        winner.
    clicked : numpy.ndarray
        Whether the winner's impression was clicked; False without a
        winner. A click due after the last request is still True here,
        though it never reached the bidder.
    converted : numpy.ndarray
        Whether that click converted, with the same rule.
    features : FeatureCodes
        Each feature's value per request, as a code: ``features["zone"]``.
        ``features.decode("zone")`` gives the value names, and
        ``features.info()`` prints which code is which value. Empty without
        features.
    logged : Mapping of str to numpy.ndarray
        What bidders recorded with `Bidder.log`, by name, each of shape
        ``(days, requests_per_day, campaigns)``: ``log.logged["lambda"]``.
        NaN where a campaign's bidder logged nothing at that request. Each
        name takes as much memory as ``bids``.

    Examples
    --------
    >>> import bidlab as bl
    >>> market = bl.Market(market_price=0.5, floor=0.1)
    >>> campaign = bl.Campaign(bl.Truthful(), value=1.0, budget=0.0012)
    >>> log = bl.run(market, [campaign], "second", requests_per_day=4)
    >>> log.budget.tolist(), log.winner.tolist(), log.price.tolist()
    ([[0.0012]], [[0, -1, -1, -1]], [[0.5, 0.0, 0.0, 0.0]])
    >>> log.time.tolist()
    [[0.0, 21600.0, 43200.0, 64800.0]]
    """

    seed: int
    value: npt.NDArray[np.float64]
    goal: tuple[Goal, ...]
    budget: npt.NDArray[np.float64]
    bids: npt.NDArray[np.float64]
    winner: npt.NDArray[np.int64]
    price: npt.NDArray[np.float64]
    time: npt.NDArray[np.float64]
    market_price: npt.NDArray[np.float64]
    floor: npt.NDArray[np.float64]
    ctr: npt.NDArray[np.float64]
    cvr: npt.NDArray[np.float64]
    click_delay: npt.NDArray[np.float64]
    conversion_delay: npt.NDArray[np.float64]
    clicked: npt.NDArray[np.bool_]
    converted: npt.NDArray[np.bool_]
    features: FeatureCodes
    logged: Mapping[str, npt.NDArray[np.float64]]

    def __post_init__(self) -> None:
        for array in (
            self.value,
            self.budget,
            self.bids,
            self.winner,
            self.price,
            self.time,
            self.market_price,
            self.floor,
            self.ctr,
            self.cvr,
            self.click_delay,
            self.conversion_delay,
            self.clicked,
            self.converted,
            *self.features.values(),
            *self.logged.values(),
        ):
            array.flags.writeable = False

    def save(self, path: str | Path) -> None:
        """Write the log to one compressed numpy file.

        The file is a ``.npz`` archive of plain arrays, with no pickled
        objects, so `RunLog.load` reads it without running code from it. It
        is written at ``path`` as given; no suffix is added.

        Parameters
        ----------
        path : str or pathlib.Path
            The file to write.

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> import bidlab as bl
        >>> market = bl.Market(market_price=0.5)
        >>> log = bl.run(market, [bl.Campaign(bl.Truthful(), value=1.0)], "second", 4, seed=7)
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     log.save(Path(folder) / "run.npz")
        ...     loaded = bl.RunLog.load(Path(folder) / "run.npz")
        >>> loaded.seed, loaded.price.tolist() == log.price.tolist()
        (7, True)
        """
        arrays = {name: getattr(self, name) for name in _ARRAY_FIELDS}
        arrays["format"] = np.array(_FILE_FORMAT)
        # A seed from fresh entropy has 128 bits, more than an int64 holds.
        arrays["seed"] = np.array(str(self.seed))
        arrays["goal"] = np.array(self.goal, dtype=str)
        for name in self.features:
            arrays[f"{_FEATURES}{name}"] = self.features[name]
            arrays[f"{_FEATURE_NAMES}{name}"] = np.array(
                self.features.names(name), dtype=str
            )

        for name, array in self.logged.items():
            arrays[f"{_LOGGED}{name}"] = array

        with Path(path).open("wb") as file:
            np.savez_compressed(file, allow_pickle=False, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "RunLog":
        """Read a log that `RunLog.save` wrote.

        Parameters
        ----------
        path : str or pathlib.Path
            The file to read.

        Returns
        -------
        RunLog
            The same log, with read-only arrays.

        Raises
        ------
        ValueError
            If the file is not a log that `RunLog.save` wrote.

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> import bidlab as bl
        >>> market = bl.Market(market_price=0.5)
        >>> log = bl.run(market, [bl.Campaign(bl.Truthful(), value=1.0)], "second", 4, seed=7)
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     log.save(Path(folder) / "run.npz")
        ...     bl.RunLog.load(Path(folder) / "run.npz").time.tolist()
        [[0.0, 21600.0, 43200.0, 64800.0]]
        """
        loaded = np.load(path, allow_pickle=False)
        arrays = {}
        # A .npy file loads as one array, with nothing to close.
        if isinstance(loaded, np.lib.npyio.NpzFile):
            with loaded as archive:
                arrays = {key: archive[key] for key in archive.files}

        if arrays.get("format") != _FILE_FORMAT or not _REQUIRED_KEYS <= arrays.keys():
            raise ValueError(f"{path} is not a RunLog file written by RunLog.save")

        # The format check above stands for the dtype checks: save wrote these.
        codes = cast(
            dict[str, npt.NDArray[np.integer]], _with_prefix(arrays, _FEATURES)
        )
        logged = cast(dict[str, npt.NDArray[np.float64]], _with_prefix(arrays, _LOGGED))
        names = _with_prefix(arrays, _FEATURE_NAMES)
        return cls(
            seed=int(arrays["seed"]),
            goal=cast(tuple[Goal, ...], tuple(str(goal) for goal in arrays["goal"])),
            features=FeatureCodes(
                codes, {name: tuple(map(str, names[name])) for name in names}
            ),
            logged=MappingProxyType(logged),
            **{name: arrays[name] for name in _ARRAY_FIELDS},
        )


def run(
    market: Market,
    campaigns: Sequence[Campaign],
    auction: Auction,
    requests_per_day: int,
    days: int = 1,
    seed: int | None = None,
    progress: bool = False,
) -> RunLog:
    """Run ``days`` × ``requests_per_day`` auctions between the campaigns and the market.

    Each request is one auction. The market is drawn for the whole run
    first, with each request's time of day: spread evenly over the day, or by
    the ``hour_bucket`` shares of the market's features. At the start of each
    day, every campaign's budget left resets, and a campaign with
    ``budget=None`` is sized from that day's draws. Bidders keep their state
    from one day to the next.

    Bids and prices are CPM, as in OpenRTB: the winner spends price / 1000
    of its budget. Each bid is capped at its campaign's ``max_bid``. A bid
    below its ``min_bid`` or the floor, or whose bid / 1000 is above its
    budget left, counts as 0, so no campaign spends more than its budget.

    After each auction, every bidder's ``update`` gets its `Result`. A
    bidder's `Bidder.log` calls go to ``RunLog.logged`` during the run. The
    winner's click and conversion reach its ``on_click`` and
    ``on_conversion`` once the market's delays pass: before the first
    request at or after that time, or right after ``update`` when the delay
    is 0. Events arrive in order of their time, across days; one due after
    the last request never arrives.

    A run changes the campaigns it gets: it sets and spends their budget left
    and calls their bidders' ``update``. Pass fresh campaigns, or deep copies,
    to repeat a run. It never draws from or reseeds the global ``random`` or
    ``np.random`` generators.

    Parameters
    ----------
    market : Market
        Draws each request's time, market price, floor, event rates, event
        delays and features.
    campaigns : sequence of Campaign
        The campaigns; their order sets their index in the log.
    auction : {"first", "second"}
        Which price the winner pays: its own bid, or the highest of the next
        bid, the floor and the market price.
    requests_per_day : int
        Number of requests, and auctions, in one day, >= 1. A DSP that gets 10
        requests per second gets ``10 * 86_400``.
    days : int, optional
        Number of days, >= 1.
    seed : int, optional
        Fixes the market's draws, the tie breaks and the events, so a run
        repeats with its seed. None, the default, takes the last `set_seed` seed,
        or fresh entropy when it was never called. `RunLog.seed` records the
        seed used, so any run can be repeated. The campaigns never change
        the market's draws or the events, so runs of different campaigns
        with one seed see the same requests.
    progress : bool, optional
        Show a tqdm progress bar of the requests run so far. Off by default, so
        a loop over many runs prints nothing.

    Returns
    -------
    RunLog
        The bids, winners, prices, events and market draws of every request.

    Raises
    ------
    ValueError
        If ``auction`` is not ``"first"`` or ``"second"``, ``campaigns`` is
        empty, ``requests_per_day`` or ``days`` < 1, ``seed`` < 0, the
        market's ``draw`` returns the wrong shape, or a bidder
        returns a negative or non-finite bid, or a bidder in two campaigns
        calls ``log``.

    Examples
    --------
    >>> import math
    >>> import bidlab as bl
    >>> campaigns = [
    ...     bl.Campaign(bl.Truthful(), value=1.0, budget=math.inf),
    ...     bl.Campaign(bl.Shade(factor=0.5), value=1.0, budget=math.inf),
    ... ]
    >>> market = bl.Market(market_price=0.0, floor=0.2)
    >>> log = bl.run(market, campaigns, "second", requests_per_day=2)
    >>> log.winner.tolist(), log.price.tolist()
    ([[0, 0]], [[0.5, 0.5]])
    """
    if auction not in ("first", "second"):
        raise ValueError(f'auction must be "first" or "second", got {auction!r}')

    if not campaigns:
        raise ValueError("campaigns must not be empty")

    if requests_per_day < 1:
        raise ValueError(f"requests_per_day must be >= 1, got {requests_per_day}")

    if days < 1:
        raise ValueError(f"days must be >= 1, got {days}")

    run_seed = get_seed(seed)
    market_seed, tie_seed, event_seed = np.random.SeedSequence(run_seed).spawn(3)
    tie_rng = np.random.default_rng(tie_seed)
    draws = market.draw(np.random.default_rng(market_seed), requests_per_day, days)
    if draws.time.shape != (days, requests_per_day):
        raise ValueError(
            f"market.draw returned shape {draws.time.shape}, but the run needs "
            f"(days, requests_per_day) = {(days, requests_per_day)}"
        )

    # Drawn before any auction, so a seed gives the same events whoever wins.
    event_draw = np.random.default_rng(event_seed).random((2, days * requests_per_day))
    click_draw, conversion_draw = event_draw.reshape(2, days, requests_per_day)
    would_click = click_draw < draws.ctr
    would_convert = would_click & (conversion_draw < draws.cvr)
    # Seconds since the run started; inf marks an event that never happens.
    start = np.arange(days)[:, np.newaxis] * SECONDS_PER_DAY + draws.time
    click_due = np.where(would_click, start + draws.click_delay, math.inf)
    conversion_due = np.where(
        would_convert, click_due + draws.conversion_delay, math.inf
    )

    budget = np.zeros((days, len(campaigns)))
    bids = np.zeros((days, requests_per_day, len(campaigns)))
    winner = np.full((days, requests_per_day), NO_WINNER)
    price = np.zeros((days, requests_per_day))

    events = _Events()
    logged = _Logged((days, requests_per_day, len(campaigns)))
    with (
        log_writers(_writers(logged, campaigns)),
        tqdm(
            total=days * requests_per_day,
            unit="request",
            unit_scale=True,
            disable=not progress,
        ) as bar,
    ):
        for day in range(days):
            for index, campaign in enumerate(campaigns):
                campaign.start(draws, day)
                budget[day, index] = campaign.budget_left

            for request in range(requests_per_day):
                # item() returns a Python float, faster than float() on an element.
                floor = draws.floor.item(day, request)
                market_price = draws.market_price.item(day, request)
                ctr, cvr = draws.ctr.item(day, request), draws.cvr.item(day, request)
                time = Time(day, draws.time.item(day, request))
                now = start.item(day, request)
                events.deliver(now)
                # Set after deliver, so an event logs at the auction it follows.
                logged.day, logged.request = day, request
                features = draws.features.at(day, request)
                offers = [
                    campaign.bid(
                        floor,
                        ctr=ctr,
                        cvr=cvr,
                        market_price=market_price,
                        request=request,
                        time=time,
                        features=features,
                    )
                    for campaign in campaigns
                ]
                bids[day, request] = offers
                won_by, paid = pick_winner(
                    auction,
                    offers,
                    tie_rng,
                    floor=floor,
                    market_price=market_price,
                )
                winner[day, request], price[day, request] = won_by, paid
                if won_by != NO_WINNER:
                    campaigns[won_by].charge(paid)
                    events.post(
                        campaigns[won_by].bidder,
                        time,
                        click_due.item(day, request),
                        conversion_due.item(day, request),
                    )

                for index, (campaign, offer) in enumerate(
                    zip(campaigns, offers, strict=True)
                ):
                    won = index == won_by
                    campaign.bidder.update(Result(offer, won, paid if won else 0.0))

                if request % _PROGRESS_STEP == _PROGRESS_STEP - 1:
                    bar.update(_PROGRESS_STEP)

            bar.update(requests_per_day % _PROGRESS_STEP)

        # Events of the last auction with no delay; the loop delivers each other one
        # before the next bids, which is right after the updates it follows.
        events.deliver(start.item(-1, -1))

    has_winner = winner != NO_WINNER
    return RunLog(
        run_seed,
        np.array([campaign.value for campaign in campaigns]),
        tuple(campaign.goal for campaign in campaigns),
        budget,
        bids,
        winner,
        price,
        draws.time,
        draws.market_price,
        draws.floor,
        draws.ctr,
        draws.cvr,
        draws.click_delay,
        draws.conversion_delay,
        has_winner & would_click,
        has_winner & would_convert,
        draws.features,
        MappingProxyType(logged.arrays),
    )


def _with_prefix(
    arrays: Mapping[str, npt.NDArray[np.generic]], prefix: str
) -> dict[str, npt.NDArray[np.generic]]:
    return {
        key.removeprefix(prefix): array
        for key, array in arrays.items()
        if key.startswith(prefix)
    }


class _Events:
    def __init__(self) -> None:
        # (due, order, hook, auction time): the order keeps equal due times as posted.
        self._pending: list[tuple[float, int, Callable[[Event], None], Time]] = []
        self._order = itertools.count()

    def post(
        self,
        bidder: Bidder,
        auction_time: Time,
        click_due: float,
        conversion_due: float,
    ) -> None:
        # Most wins have no click, so they return before any heap work.
        if click_due == math.inf:
            return

        heapq.heappush(
            self._pending, (click_due, next(self._order), bidder.on_click, auction_time)
        )
        if conversion_due != math.inf:
            heapq.heappush(
                self._pending,
                (conversion_due, next(self._order), bidder.on_conversion, auction_time),
            )

    def deliver(self, now: float) -> None:
        while self._pending and self._pending[0][0] <= now:
            due, _, hook, auction_time = heapq.heappop(self._pending)
            day, now_s = divmod(due, SECONDS_PER_DAY)
            hook(Event(auction_time, Time(int(day), now_s)))


class _Logged:
    def __init__(self, shape: tuple[int, int, int]) -> None:
        self.arrays: dict[str, npt.NDArray[np.float64]] = {}
        self.day = 0
        self.request = 0
        self._shape = shape

    def writer(self, campaign: int) -> Callable[[str, float], None]:
        def write(name: str, value: float) -> None:
            array = self.arrays.get(name)
            if array is None:
                array = self.arrays[name] = np.full(self._shape, math.nan)

            array[self.day, self.request, campaign] = value

        return write


def _writers(
    logged: _Logged, campaigns: Sequence[Campaign]
) -> dict[int, Callable[[str, float], None]]:
    indexes: dict[int, set[int]] = {}
    for index, campaign in enumerate(campaigns):
        for bidder in _layers(campaign.bidder):
            indexes.setdefault(id(bidder), set()).add(index)

    return {
        bidder: logged.writer(min(shared))
        if len(shared) == 1
        else _refuse_shared(sorted(shared))
        for bidder, shared in indexes.items()
    }


def _layers(bidder: Bidder) -> Iterator[Bidder]:
    # Every layer of a Stack, nested ones too, logs to its campaign.
    yield bidder
    if isinstance(bidder, Stack):
        for layer in bidder.layers:
            yield from _layers(layer)


def _refuse_shared(campaigns: list[int]) -> Callable[[str, float], None]:
    def write(name: str, value: float) -> None:
        raise ValueError(
            f"cannot log {name!r}: one bidder is in campaigns {campaigns}, so the "
            "log cannot tell which campaign logged; give each campaign its own bidder"
        )

    return write
