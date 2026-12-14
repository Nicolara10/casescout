"""Statutes shown to the user (ARCHITECTURE §11, §8.7)."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Literal, Protocol

from pydantic import Field, TypeAdapter

from casescout.domain.base import DomainModel
from casescout.domain.enums import CourtSystem
from casescout.domain.spans import SourceSpan


class StatuteParser(StrEnum):
    """Which validated parser produced a statute's text (parser provenance, Step 18a / audit H4).

    The verifier trusts a ``FederalStatute`` only if it carries a CURRENT member: a govinfo host
    plus non-empty text is no longer enough. Bump the member (and the verifier's expected value)
    whenever the parser's acceptance rules change, so older stored text is re-fetched, not trusted:
    a stored row carrying a value that is no longer a member reads as ABSENT, and the next
    ``python -m casescout.ingest statutes`` run fetches it again (v3 follows v2: hidden-class and
    standalone-disposition checks, so a corpus preloaded under v2 needs one re-preload).
    """

    GOVINFO_USC_HTML_V3 = "govinfo-usc-html-v3"


CURRENT_STATUTE_PARSER = StatuteParser.GOVINFO_USC_HTML_V3


class ParsedSection(Protocol):
    """The fields of a parsed govinfo section that a ``FederalStatute`` is built from."""

    title: int
    section: str
    heading: str
    text: str
    source_url: str
    retrieved_at: datetime
    edition_year: int
    current_through: date | None
    parser: str | None


class FederalStatute(DomainModel):
    """A U.S. Code section whose text govinfo returned.

    Currency (Step 18a): ``edition_year`` is the published edition and ``current_through`` the date
    that edition reflects enacted law to (govinfo's own marker). Either may be ``None`` when govinfo
    did not say; the response says so explicitly rather than implying the text is current.
    """

    kind: Literal["federal"] = "federal"
    title: int = Field(ge=1, le=54)
    section: str = Field(min_length=1)
    heading: str
    text: str
    source_url: str
    retrieved_at: datetime
    edition_year: int | None = Field(None, ge=1900, le=2200)
    current_through: date | None = None
    parser: StatuteParser | None = None  # None = unknown provenance: the verifier drops it

    @property
    def currency_known(self) -> bool:
        return self.current_through is not None

    @classmethod
    def from_section(cls, got: ParsedSection) -> FederalStatute:
        """From a parsed govinfo section (``sources.models.UscSection``, taken structurally since
        ``domain`` must not import ``sources``). An unrecognised provenance string becomes
        ``None``, which the verifier drops."""
        try:
            parser = StatuteParser(got.parser) if got.parser else None
        except ValueError:
            parser = None
        return cls(
            title=got.title,
            section=got.section,
            heading=got.heading,
            text=got.text,
            source_url=got.source_url,
            retrieved_at=got.retrieved_at,
            edition_year=got.edition_year,
            current_through=got.current_through,
            parser=parser,
        )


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
