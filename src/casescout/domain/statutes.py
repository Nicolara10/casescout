"""Statutes shown to the user (ARCHITECTURE §11, §8.7)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from casescout.domain.base import DomainModel
from casescout.domain.enums import CourtSystem
from casescout.domain.spans import SourceSpan


class FederalStatute(DomainModel):
    """A U.S. Code section whose text govinfo returned."""

    kind: Literal["federal"] = "federal"
    title: int = Field(ge=1, le=54)
    section: str = Field(min_length=1)
    heading: str
    text: str
    source_url: str
    retrieved_at: datetime


class CitedStatuteRef(DomainModel):
    """A statute cited in an attributable writing; its text was NOT retrieved.

    ``jurisdiction`` is ``CourtSystem`` (FEDERAL | FLORIDA), derived from the parsed citation.
    """

    kind: Literal["cited_ref"] = "cited_ref"
    jurisdiction: CourtSystem
    citation_text: str = Field(min_length=1)
    source: SourceSpan
    text_retrieved: Literal[False] = False


# Discriminated by ``kind`` (an explicit tag, so parsing is unambiguous).
Statute = Annotated[FederalStatute | CitedStatuteRef, Field(discriminator="kind")]


_STATUTE_ADAPTER: TypeAdapter[FederalStatute | CitedStatuteRef] = TypeAdapter(Statute)


def revalidate_statute(
    statute: FederalStatute | CitedStatuteRef,
) -> FederalStatute | CitedStatuteRef:
    """Re-validate ``statute`` against the BASE union types (never ``type(statute)``), so a
    subclass carrying extra fields, or a ``model_construct``-ed instance, cannot pass as itself.
    Raises ``ValueError`` (pydantic's ``ValidationError``) if it is not a valid statute."""
    return _STATUTE_ADAPTER.validate_python(statute.model_dump())
