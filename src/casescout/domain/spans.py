"""Character spans and verified source spans (ARCHITECTURE §8.3)."""

from __future__ import annotations

from typing import Self

from pydantic import Field, model_validator

from casescout.domain.base import FrozenDomainModel, PositiveId


class Span(FrozenDomainModel):
    """Half-open character range ``[char_start, char_end)`` into an opinion's normalized text.

    Carries no text of its own, so there is no length invariant to check beyond ordering.
    """

    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.char_start > self.char_end:
            raise ValueError("char_start must be <= char_end")
        return self


class SourceSpan(FrozenDomainModel):
    """A passage of an opinion, addressed by cluster, opinion, and character offsets.

    As a schema this is a plain model. By convention it is constructed ONLY after
    ``analysis.quotes.verify_span`` has confirmed that ``text`` is a contiguous substring of an
    attributable writing of that opinion (§8.3); that convention is enforced in Step 10, not here.
    """

    cluster_id: PositiveId
    opinion_id: PositiveId
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.start > self.end:
            raise ValueError("start must be <= end")
        # ``text`` is a verbatim substring of the (normalized) opinion text at [start, end).
        if len(self.text) != self.end - self.start:
            raise ValueError("len(text) must equal end - start")
        return self
