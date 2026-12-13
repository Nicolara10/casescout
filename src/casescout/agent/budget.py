"""Per-request budget ledger (ARCHITECTURE §7).

Defaults: ``max_iterations=3``; LLM 40 calls, 250k input and 20k output tokens; CourtListener 10
calls; Citation Lookup 2 calls; 120 s wall clock.

Exhausting a budget never raises to the user. The ledger refuses the charge/reservation, remembers
which resource ran out (``exhausted``), and the agent stops further work of that kind and assembles
an answer with a fixed template notice for each exhausted resource (``notice_codes``).

Thread-safety and the LLM reserve rule. Stance classification runs up to 4 calls concurrently.
``reserve_llm`` is called BEFORE each call is dispatched and holds the call, the estimated input
tokens and the WORST-CASE output tokens (``max_tokens``) against the caps. ``settle`` replaces the
hold with the actual usage. Because every in-flight call holds its worst case, the sum of settled
usage and in-flight holds can never exceed a cap, so concurrent work cannot overshoot it. The clock
is injectable (monotonic seconds) for tests.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from casescout.domain import NoticeCode, UsageSummary


class Resource(StrEnum):
    ITERATIONS = "iterations"
    LLM_CALLS = "llm_calls"
    LLM_INPUT_TOKENS = "llm_input_tokens"
    LLM_OUTPUT_TOKENS = "llm_output_tokens"
    COURTLISTENER_CALLS = "courtlistener_calls"
    CITATION_LOOKUP_CALLS = "citation_lookup_calls"
    WALL_CLOCK = "wall_clock"


# Which template notice each exhausted resource produces. ``ITERATIONS`` is reported by the agent
# (only when the quality checks were still failing), not by the ledger.
RESOURCE_NOTICES: Final[dict[Resource, NoticeCode]] = {
    Resource.LLM_CALLS: NoticeCode.BUDGET_LLM_CALLS,
    Resource.LLM_INPUT_TOKENS: NoticeCode.BUDGET_LLM_TOKENS,
    Resource.LLM_OUTPUT_TOKENS: NoticeCode.BUDGET_LLM_TOKENS,
    Resource.COURTLISTENER_CALLS: NoticeCode.BUDGET_COURTLISTENER,
    Resource.CITATION_LOOKUP_CALLS: NoticeCode.BUDGET_CITATION_LOOKUP,
    Resource.WALL_CLOCK: NoticeCode.BUDGET_TIME,
}


@dataclass(frozen=True, slots=True)
class BudgetLimits:
    max_iterations: int = 3
    llm_calls: int = 40
    llm_input_tokens: int = 250_000
    llm_output_tokens: int = 20_000
    courtlistener_calls: int = 10
    citation_lookup_calls: int = 2
    wall_clock_seconds: float = 120.0

    def __post_init__(self) -> None:
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        for name in (
            "llm_calls",
            "llm_input_tokens",
            "llm_output_tokens",
            "courtlistener_calls",
            "citation_lookup_calls",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")
        if self.wall_clock_seconds <= 0:
            raise ValueError("wall_clock_seconds must be positive")


class LLMReservation:
    """A hold on one LLM call. Settle it once (``settle``) or give it back (``release``)."""

    def __init__(
        self, ledger: BudgetLedger, input_tokens: int, output_tokens: int, *, calls: int = 1
    ) -> None:
        self._ledger = ledger
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.calls = calls
        self._done = False

    def ensure_input(self, tokens: int) -> bool:
        """Grow the held input estimate to ``tokens`` if the cap allows (False = it does not)."""
        if tokens <= self.input_tokens:
            return True
        if self._done:
            return False
        return self._ledger._grow(self, tokens)

    def settle(self, input_tokens: int | None = None, output_tokens: int | None = None) -> None:
        """Replace the hold with actual usage (``None`` = charge the hold in full)."""
        if self._done:
            return
        self._done = True
        self._ledger._settle(self, input_tokens, output_tokens)

    def release(self) -> None:
        """The call was never made: give the whole hold back."""
        if self._done:
            return
        self._done = True
        self._ledger._settle(self, 0, 0, calls=0)


class BudgetLedger:
    def __init__(
        self,
        limits: BudgetLimits | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limits = limits or BudgetLimits()
        self._clock = clock
        self._started = clock()
        self._lock = threading.RLock()  # re-entrant: ``_mark`` takes it from inside locked sections
        self._llm_calls = 0
        self._in_tokens = 0
        self._out_tokens = 0
        self._held_calls = 0
        self._held_in = 0
        self._held_out = 0
        self._cl_calls = 0
        self._lookup_calls = 0
        self._exhausted: dict[Resource, None] = {}  # insertion-ordered set

    # -- clock ------------------------------------------------------------------------------

    def elapsed(self) -> float:
        return max(0.0, self._clock() - self._started)

    def expired(self) -> bool:
        """True once the wall-clock budget is spent (and remembered as exhausted)."""
        if self.elapsed() >= self.limits.wall_clock_seconds:
            self._mark(Resource.WALL_CLOCK)
            return True
        return False

    # -- LLM --------------------------------------------------------------------------------

    def reserve_llm(self, input_tokens: int, max_output_tokens: int) -> LLMReservation | None:
        """Hold one call + ``input_tokens`` (estimate) + ``max_output_tokens`` (worst case), or
        ``None`` if any LLM cap (or the clock) would be exceeded. Never raises."""
        if self.expired():
            return None
        in_tokens, out_tokens = max(0, input_tokens), max(0, max_output_tokens)
        with self._lock:
            if self._llm_calls + self._held_calls + 1 > self.limits.llm_calls:
                self._mark(Resource.LLM_CALLS)
                return None
            if self._in_tokens + self._held_in + in_tokens > self.limits.llm_input_tokens:
                self._mark(Resource.LLM_INPUT_TOKENS)
                return None
            if self._out_tokens + self._held_out + out_tokens > self.limits.llm_output_tokens:
                self._mark(Resource.LLM_OUTPUT_TOKENS)
                return None
            self._held_calls += 1
            self._held_in += in_tokens
            self._held_out += out_tokens
        return LLMReservation(self, in_tokens, out_tokens)

    def _grow(self, reservation: LLMReservation, tokens: int) -> bool:
        extra = tokens - reservation.input_tokens
        with self._lock:
            if self._in_tokens + self._held_in + extra > self.limits.llm_input_tokens:
                self._mark(Resource.LLM_INPUT_TOKENS)
                return False
            self._held_in += extra
            reservation.input_tokens = tokens
        return True

    def _settle(
        self,
        reservation: LLMReservation,
        input_tokens: int | None,
        output_tokens: int | None,
        *,
        calls: int = 1,
    ) -> None:
        used_in = reservation.input_tokens if input_tokens is None else max(0, input_tokens)
        used_out = reservation.output_tokens if output_tokens is None else max(0, output_tokens)
        with self._lock:
            self._held_calls -= reservation.calls
            self._held_in -= reservation.input_tokens
            self._held_out -= reservation.output_tokens
            self._llm_calls += calls
            self._in_tokens += used_in
            self._out_tokens += used_out
            # Actual usage may exceed the estimate; the next reservation then fails normally.
            if self._in_tokens >= self.limits.llm_input_tokens > 0 and used_in > 0:
                self._mark(Resource.LLM_INPUT_TOKENS)
            if self._out_tokens >= self.limits.llm_output_tokens > 0 and used_out > 0:
                self._mark(Resource.LLM_OUTPUT_TOKENS)

    # -- CourtListener / Citation Lookup -----------------------------------------------------

    def charge_courtlistener(self, n: int = 1) -> bool:
        """Spend ``n`` CourtListener calls; False (and exhausted) if that would pass the cap."""
        return self._charge("_cl_calls", n, self.limits.courtlistener_calls, "COURTLISTENER_CALLS")

    def charge_lookup(self, n: int = 1) -> bool:
        return self._charge(
            "_lookup_calls", n, self.limits.citation_lookup_calls, "CITATION_LOOKUP_CALLS"
        )

    def _charge(self, attr: str, n: int, cap: int, resource: str) -> bool:
        if self.expired():
            return False
        with self._lock:
            if getattr(self, attr) + n > cap:
                self._mark(Resource[resource])
                return False
            setattr(self, attr, getattr(self, attr) + n)
        return True

    def courtlistener_remaining(self) -> int:
        with self._lock:
            return max(0, self.limits.courtlistener_calls - self._cl_calls)

    def lookup_remaining(self) -> int:
        with self._lock:
            return max(0, self.limits.citation_lookup_calls - self._lookup_calls)

    # -- reporting --------------------------------------------------------------------------

    def _mark(self, resource: Resource) -> None:
        with self._lock:  # called from worker threads (``expired`` via the metered provider)
            self._exhausted.setdefault(resource)

    @property
    def exhausted(self) -> tuple[Resource, ...]:
        with self._lock:
            return tuple(self._exhausted)

    def is_exhausted(self, resource: Resource) -> bool:
        with self._lock:
            return resource in self._exhausted

    def notice_codes(self) -> list[NoticeCode]:
        """One template notice code per distinct exhausted resource kind, in the order hit."""
        codes: list[NoticeCode] = []
        for resource in self.exhausted:
            code = RESOURCE_NOTICES.get(resource)
            if code is not None and code not in codes:
                codes.append(code)
        return codes

    def usage(self) -> UsageSummary:
        with self._lock:
            return UsageSummary(
                llm_calls=self._llm_calls,
                input_tokens=self._in_tokens,
                output_tokens=self._out_tokens,
                remote_requests=self._cl_calls + self._lookup_calls,
                elapsed_seconds=self.elapsed(),
            )

    def snapshot(self) -> dict[str, int | float]:
        """Numbers only (for the trace)."""
        with self._lock:
            return {
                "llm_calls": self._llm_calls,
                "input_tokens": self._in_tokens,
                "output_tokens": self._out_tokens,
                "held_calls": self._held_calls,
                "courtlistener_calls": self._cl_calls,
                "citation_lookup_calls": self._lookup_calls,
                "elapsed_seconds": round(self.elapsed(), 3),
            }
