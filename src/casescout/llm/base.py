"""Provider-agnostic structured LLM calls (ARCHITECTURE §3, §9).

A provider turns ``(system, user, schema)`` into a *validated* instance of ``schema``. Callers never
see raw model text: the only channel is the pydantic schema, so what an LLM can say is exactly what
the schema allows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """The provider call failed (missing key, transport/API error, no usable response)."""


class LLMOutputError(LLMError):
    """The model's output failed schema validation, even after the allowed retry."""


@dataclass(frozen=True)
class LLMResult(Generic[T]):
    """A validated structured output plus usage (summed over any retry)."""

    value: T
    input_tokens: int
    output_tokens: int
    model: str


@runtime_checkable
class LLMProvider(Protocol):
    def complete_structured(
        self, system: str, user: str, schema: type[T], *, max_tokens: int
    ) -> LLMResult[T]:
        """Return a ``schema`` instance. Raise ``LLMOutputError`` if validation fails after one
        retry, ``LLMError`` for any other failure."""
        ...
