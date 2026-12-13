"""``MeteredProvider``: every LLM call goes through the per-request ``BudgetLedger``.

``IssueExtractor`` and ``StanceClassifier`` return domain objects, not ``LLMResult``, so token usage
is only visible at the provider boundary. This wrapper sits there: it RESERVES the call and its
worst-case tokens before the network call (refusing with ``LLMBudgetExceeded`` when a cap would be
passed) and SETTLES the real usage afterwards. A classify task may be handed a reservation that the
dispatcher already made before the task was queued (reserve-before-dispatch); any further call the
classifier makes in the same task (its single re-ask) reserves for itself.

Every ``complete_structured`` invocation is ONE call on the ledger and is settled with its real
token usage, including a failed one that reports it (``LLMError.input_tokens``). That is exact only
when the provider makes one request per invocation, so the composition root builds the agent's
provider with ``max_retries=0`` (the classifier does its own value-free re-ask; each re-ask is its
own metered invocation).

The wrapper is per request and per task, so it carries no cross-request state.
"""

from __future__ import annotations

from casescout.agent.budget import BudgetLedger, LLMReservation
from casescout.llm.base import LLMError, LLMProvider, LLMResult, T


class LLMBudgetExceeded(LLMError):
    """A per-request LLM cap (calls, tokens, or time) would be passed; the call was NOT made."""


def estimate_tokens(*texts: str) -> int:
    """A deliberately high token estimate (3 characters per token) for reservations."""
    return sum(len(t) for t in texts) // 3 + 1


class MeteredProvider:
    def __init__(
        self,
        inner: LLMProvider,
        ledger: BudgetLedger,
        first: LLMReservation | None = None,
    ) -> None:
        self._inner = inner
        self._ledger = ledger
        self._first = first
        self.calls_made = 0  # provider calls actually attempted through this wrapper

    def complete_structured(
        self, system: str, user: str, schema: type[T], *, max_tokens: int
    ) -> LLMResult[T]:
        needed = estimate_tokens(system, user)
        reservation = self._first
        self._first = None
        if reservation is not None and (
            reservation.output_tokens < max_tokens or not reservation.ensure_input(needed)
        ):
            reservation.release()
            reservation = None
            raise LLMBudgetExceeded("pre-reserved hold does not cover this call")
        if reservation is None:
            reservation = self._ledger.reserve_llm(needed, max_tokens)
        if reservation is None:
            raise LLMBudgetExceeded("per-request LLM budget exhausted")
        self.calls_made += 1
        try:
            result = self._inner.complete_structured(system, user, schema, max_tokens=max_tokens)
        except LLMError as exc:
            if exc.input_tokens is not None and exc.output_tokens is not None:
                reservation.settle(exc.input_tokens, exc.output_tokens)  # the real spend
            else:
                reservation.settle()  # cost unknown: charge the hold in full
            raise
        except BaseException:
            reservation.settle()
            raise
        reservation.settle(result.input_tokens, result.output_tokens)
        return result

    def finish(self) -> None:
        """Give back a pre-reserved hold that was never used (no call was made)."""
        if self._first is not None:
            self._first.release()
            self._first = None
