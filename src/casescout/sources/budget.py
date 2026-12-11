"""Persisted sliding-window API budget (ARCHITECTURE §10.2).

Design notes
------------
* State lives in its own SQLite file (default ``data/api_budget.sqlite3``, mode 0600), *not* in the
  HTTP cache file, so clearing the cache can never reset the rate-limit accounting. ``sources`` may
  not import ``store`` (§3), so this module owns the ``api_budget`` table; Step 5 can point it at
  the metadata DB by passing that path (the DDL is ``CREATE TABLE IF NOT EXISTS``).
* One row per admitted charge (``bucket``, ``ts``, ``cost``). A window's usage is the summed cost of
  rows newer than ``now - window``. A reservation (one or more charges) is a single
  ``BEGIN IMMEDIATE`` transaction, so ingest and the API process cannot oversubscribe and a
  two-bucket reservation is all-or-nothing.
* ``cl_api`` bucket: 5/min, 50/hour, 125/day. Ingest priority sees a day limit of
  ``per_day - query_reserve``. ``cl_citation_lookup`` bucket: 60/min counted in citations. Callers
  derive the charges from the operation (the gateway does); this module only validates them
  (positive integer cost, cost not above the window limit, positive limits).
* ``govinfo_api`` bucket: api.govinfo.gov calls (search, package/granule summaries, ``/htm``) count
  against an hourly ceiling (default 1000; api.data.gov allows up to 36000). ``govinfo_www`` bucket:
  the keyless link-service and content hops on www.govinfo.gov are not metered upstream, so this is
  only a polite per-minute ceiling (default 60). Neither bucket has a day window or ingest reserve.
* Server cooldowns (429 ``Retry-After`` / ``wait_until``) are persisted per bucket in
  ``api_cooldown`` so every process honors them.
* Ingest waits on the minute/hour windows but stops (``BudgetExhausted``) on the day window.
  Query priority waits only within its ``WaitDeadline`` (default ``query_max_wait`` = 15 s total)
  and otherwise raises immediately.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from casescout.sources.errors import BudgetExhausted
from casescout.sources.fsutil import connect_private, finish_private

logger = logging.getLogger("casescout.sources.budget")

CL_API = "cl_api"
CL_LOOKUP = "cl_citation_lookup"
GOVINFO_API = "govinfo_api"  # api.govinfo.gov (api.data.gov key): hourly ceiling
GOVINFO_WWW = "govinfo_www"  # www.govinfo.gov link/content: unmetered upstream, kept polite

_DAY = 86400.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS api_budget (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    bucket TEXT NOT NULL,
    ts REAL NOT NULL,
    cost INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS api_budget_bucket_ts ON api_budget (bucket, ts);
CREATE TABLE IF NOT EXISTS api_cooldown (
    bucket TEXT PRIMARY KEY,
    until REAL NOT NULL
);
"""


class Priority(StrEnum):
    INGEST = "ingest"
    QUERY = "query"


@dataclass(frozen=True, slots=True)
class BudgetLimits:
    per_minute: int = 5
    per_hour: int = 50
    per_day: int = 125
    query_reserve: int = 25
    lookup_per_minute: int = 60
    query_max_wait: float = 15.0
    ingest_max_cooldown_wait: float = 900.0
    govinfo_per_hour: int = 1000
    govinfo_www_per_minute: int = 60

    def __post_init__(self) -> None:
        for name in (
            "per_minute",
            "per_hour",
            "per_day",
            "lookup_per_minute",
            "govinfo_per_hour",
            "govinfo_www_per_minute",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if not 0 <= self.query_reserve < self.per_day:
            raise ValueError("query_reserve must be >= 0 and below per_day (ingest needs >= 1)")
        if self.query_max_wait < 0 or self.ingest_max_cooldown_wait < 0:
            raise ValueError("wait limits must be >= 0")


@dataclass(frozen=True, slots=True)
class Charge:
    bucket: str
    cost: int


Reservation = tuple[int, ...]


class WaitDeadline:
    """One wait allowance for a whole logical call (budget waits, backoff, Retry-After sleeps)."""

    def __init__(
        self,
        max_wait: float,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._monotonic = monotonic
        self._sleep = sleep
        self._end = monotonic() + max_wait

    @property
    def remaining(self) -> float:
        return max(0.0, self._end - self._monotonic())

    def sleep(self, seconds: float) -> None:
        if seconds > self.remaining + 1e-9:
            raise BudgetExhausted("wait deadline exceeded", retry_after=seconds, window="deadline")
        self._sleep(seconds)


class ApiBudget:
    def __init__(
        self,
        path: Path | str,
        limits: BudgetLimits | None = None,
        *,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._path = Path(path)
        self.limits = limits or BudgetLimits()
        self._clock = clock
        self._sleep = sleep
        self._monotonic = monotonic
        with closing(connect_private(self._path)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)
        finish_private(self._path)

    def new_deadline(self) -> WaitDeadline:
        return WaitDeadline(
            self.limits.query_max_wait, monotonic=self._monotonic, sleep=self._sleep
        )

    def _windows(self, bucket: str, priority: Priority) -> list[tuple[str, float, int]]:
        lim = self.limits
        if bucket == CL_LOOKUP:
            return [("minute", 60.0, lim.lookup_per_minute)]
        if bucket == GOVINFO_API:
            return [("hour", 3600.0, lim.govinfo_per_hour)]
        if bucket == GOVINFO_WWW:
            return [("minute", 60.0, lim.govinfo_www_per_minute)]
        if bucket == CL_API:
            day = lim.per_day - (lim.query_reserve if priority is Priority.INGEST else 0)
            return [
                ("minute", 60.0, lim.per_minute),
                ("hour", 3600.0, lim.per_hour),
                ("day", _DAY, day),
            ]
        raise ValueError(f"unknown budget bucket: {bucket!r}")

    # -- reservation -------------------------------------------------------------------------

    def _try_reserve(
        self, charges: Sequence[Charge], priority: Priority
    ) -> tuple[Reservation, None] | tuple[None, tuple[str, float]]:
        plan = [(c, self._windows(c.bucket, priority)) for c in charges]
        for charge, windows in plan:
            for name, _, limit in windows:
                if limit < 1 or charge.cost > limit:
                    raise BudgetExhausted(
                        f"request cost {charge.cost} exceeds the {name} limit for {charge.bucket}",
                        window=name,
                    )
        with closing(connect_private(self._path)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                now = self._clock()
                conn.execute("DELETE FROM api_budget WHERE ts <= ?", (now - _DAY,))
                blocked: tuple[str, float] | None = None

                def consider(name: str, wait: float) -> None:
                    nonlocal blocked
                    # Binding window = the longest wait; an ingest day-stop always wins.
                    if (
                        blocked is None
                        or wait > blocked[1]
                        or (name == "day" and priority is Priority.INGEST)
                    ):
                        blocked = (name, wait)

                for charge, windows in plan:
                    row = conn.execute(
                        "SELECT until FROM api_cooldown WHERE bucket = ?", (charge.bucket,)
                    ).fetchone()
                    if row is not None and row[0] > now:
                        consider("cooldown", row[0] - now)
                    rows = conn.execute(
                        "SELECT ts, cost FROM api_budget WHERE bucket = ? ORDER BY ts",
                        (charge.bucket,),
                    ).fetchall()
                    for name, span, limit in windows:
                        live = [(ts, c) for ts, c in rows if ts > now - span]
                        excess = sum(c for _, c in live) + charge.cost - limit
                        if excess <= 0:
                            continue
                        acc = 0
                        wait = span
                        for ts, c in live:
                            acc += c
                            if acc >= excess:
                                wait = ts + span - now
                                break
                        consider(name, wait)
                ids: list[int] = []
                if blocked is None:
                    for charge, _ in plan:
                        cur = conn.execute(
                            "INSERT INTO api_budget (bucket, ts, cost) VALUES (?,?,?)",
                            (charge.bucket, now, charge.cost),
                        )
                        assert cur.lastrowid is not None
                        ids.append(cur.lastrowid)
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        finish_private(self._path)
        return (tuple(ids), None) if blocked is None else (None, blocked)

    def acquire(
        self,
        charges: Sequence[Charge],
        priority: Priority | str = Priority.QUERY,
        deadline: WaitDeadline | None = None,
    ) -> Reservation:
        """Atomically reserve every charge, waiting if the priority allows.

        Raises ``BudgetExhausted``. ``ValueError`` for empty charges or a non-positive cost.
        """
        priority = Priority(priority)
        if not charges:
            raise ValueError("at least one charge is required")
        for c in charges:
            if isinstance(c.cost, bool) or not isinstance(c.cost, int) or c.cost < 1:
                raise ValueError("charge cost must be a positive integer")
        if priority is Priority.QUERY and deadline is None:
            deadline = self.new_deadline()
        while True:
            reservation, blocked = self._try_reserve(charges, priority)
            if reservation is not None:
                return reservation
            assert blocked is not None
            window, wait = blocked
            until = datetime.fromtimestamp(self._clock() + wait, UTC)
            hard_stop = priority is Priority.INGEST and (
                window == "day"
                or (window == "cooldown" and wait > self.limits.ingest_max_cooldown_wait)
            )
            too_long = priority is Priority.QUERY and (
                deadline is None or wait > deadline.remaining
            )
            if hard_stop or too_long:
                raise BudgetExhausted(
                    f"API budget exhausted ({window} window)",
                    retry_after=wait,
                    wait_until=until,
                    window=window,
                )
            logger.info("budget: waiting %.1fs on %s window", wait, window)
            if deadline is not None and priority is Priority.QUERY:
                deadline.sleep(wait)
            else:
                self._sleep(wait)

    def release(self, reservation: Reservation) -> None:
        """Return a reservation that was never used (e.g. the cache filled while we waited)."""
        if not reservation:
            return
        marks = ",".join("?" for _ in reservation)
        with closing(connect_private(self._path)) as conn:
            conn.execute(f"DELETE FROM api_budget WHERE id IN ({marks})", reservation)

    def set_cooldown(self, bucket: str, until: float) -> None:
        """Persist a server-imposed wait so every process honors it (keeps the later instant)."""
        with closing(connect_private(self._path)) as conn:
            conn.execute(
                "INSERT INTO api_cooldown (bucket, until) VALUES (?, ?)"
                " ON CONFLICT(bucket) DO UPDATE SET until = MAX(until, excluded.until)",
                (bucket, until),
            )

    def remaining(
        self, bucket: str = CL_API, priority: Priority | str = Priority.QUERY
    ) -> dict[str, int]:
        """Units left per window (for ``/health``)."""
        windows = self._windows(bucket, Priority(priority))
        with closing(connect_private(self._path)) as conn:
            now = self._clock()
            out: dict[str, int] = {}
            for name, span, limit in windows:
                used = conn.execute(
                    "SELECT COALESCE(SUM(cost), 0) FROM api_budget WHERE bucket = ? AND ts > ?",
                    (bucket, now - span),
                ).fetchone()[0]
                out[name] = max(0, limit - used)
            return out


__all__ = [
    "CL_API",
    "CL_LOOKUP",
    "GOVINFO_API",
    "GOVINFO_WWW",
    "ApiBudget",
    "BudgetLimits",
    "Charge",
    "Priority",
    "Reservation",
    "WaitDeadline",
]
