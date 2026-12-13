"""Scripted provider for tests and offline demos. No network, no key.

It runs the same ``schema.model_validate`` path as a real provider, with the same retry rule (one
re-ask, then ``LLMOutputError``), so validation and retry behaviour are exercised without a model.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from casescout.llm.base import LLMError, LLMOutputError, LLMResult, T

Output = dict[str, Any] | BaseModel
Responder = Callable[[str, str, type[BaseModel]], Output]


@dataclass(frozen=True)
class FakeCall:
    """One attempt sent to the provider (a retry is a second ``FakeCall``)."""

    system: str
    user: str
    schema: type[BaseModel]
    max_tokens: int
    attempt: int  # 0 = first try, 1 = the retry

    @property
    def sent_text(self) -> str:
        return f"{self.system}\n{self.user}"


class FakeProvider:
    """Serve canned outputs from a queue, or compute them with ``responder``.

    ``outputs`` items are dicts or model instances (dumped to JSON-mode dicts, then validated against
    the requested schema, so a wrong-shaped model instance fails exactly like a bad LLM reply).
    Each attempt consumes one item; running out raises ``LLMError``.
    """

    def __init__(
        self,
        outputs: Iterable[Output] = (),
        *,
        responder: Responder | None = None,
        max_retries: int = 1,
        model: str = "fake-model",
    ) -> None:
        self._queue: list[Output] = list(outputs)
        self._responder = responder
        self._max_retries = max_retries
        self.model = model
        self.calls: list[FakeCall] = []

    @classmethod
    def always(cls, output: Output, **kwargs: Any) -> FakeProvider:
        """Return the same output for every attempt (e.g. a persistently invalid or malicious one)."""
        return cls(responder=lambda _s, _u, _t: output, **kwargs)

    def enqueue(self, *outputs: Output) -> None:
        self._queue.extend(outputs)

    # -- assertion helpers ------------------------------------------------------------------------
    @property
    def last_call(self) -> FakeCall:
        assert self.calls, "FakeProvider was never called"
        return self.calls[-1]

    def assert_sent(
        self, *, contains: Iterable[str] = (), not_contains: Iterable[str] = ()
    ) -> None:
        text = self.last_call.sent_text
        for needle in contains:
            assert needle in text, f"expected {needle!r} in the text sent to the provider"
        for needle in not_contains:
            assert needle not in text, f"unexpected {needle!r} in the text sent to the provider"

    # -- provider ---------------------------------------------------------------------------------
    def _next(self, system: str, user: str, schema: type[BaseModel]) -> Output:
        if self._responder is not None:
            return self._responder(system, user, schema)
        if not self._queue:
            raise LLMError("FakeProvider script exhausted")
        return self._queue.pop(0)

    def complete_structured(
        self, system: str, user: str, schema: type[T], *, max_tokens: int
    ) -> LLMResult[T]:
        input_tokens = output_tokens = 0
        error: ValidationError | None = None
        for attempt in range(self._max_retries + 1):
            self.calls.append(FakeCall(system, user, schema, max_tokens, attempt))
            raw = self._next(system, user, schema)
            payload = raw.model_dump(mode="json") if isinstance(raw, BaseModel) else raw
            input_tokens += max(1, (len(system) + len(user)) // 4)
            output_tokens += max(1, len(repr(payload)) // 4)
            try:
                value = schema.model_validate(payload)
            except ValidationError as exc:
                error = exc
                continue
            return LLMResult(value, input_tokens, output_tokens, self.model)
        assert error is not None
        raise LLMOutputError(
            f"output failed {schema.__name__} validation after {self._max_retries + 1} attempts "
            f"({error.error_count()} errors)",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
