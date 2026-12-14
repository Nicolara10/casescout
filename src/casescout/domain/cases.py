"""Cases, citations, opinions, and chunks (ARCHITECTURE §4)."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Annotated, Any, Final, Self

from pydantic import Field, computed_field, field_validator, model_validator

from casescout.domain.attribution import (
    ATTRIBUTION_VERSION,
    AttributionOutcome,
    WritingBasis,
    WritingRole,
    writing_role,
)
from casescout.domain.base import DomainModel, FlDistrict, PositiveId
from casescout.domain.citations import CitationKey
from casescout.domain.enums import CitationStatus, PrecedentialStatus
from casescout.domain.spans import Span

# One place that knows how a cluster id becomes a public CourtListener URL. The slug is optional;
# CourtListener redirects ``/opinion/<cluster_id>/`` to the canonical slugged page.
COURTLISTENER_CLUSTER_URL: Final = "https://www.courtlistener.com/opinion/{cluster_id}/"


def cluster_url(cluster_id: int) -> str:
    return COURTLISTENER_CLUSTER_URL.format(cluster_id=int(cluster_id))


class Citation(CitationKey):
    """A reporter citation plus its verification state.

    Subclasses :class:`CitationKey` so the digit/reporter validation is shared (and a ``Citation``
    can be handed to anything that accepts a key). Frozen, like the key.
    """

    cluster_id: PositiveId | None = None
    status: CitationStatus = CitationStatus.UNCHECKED

    @property
    def key(self) -> CitationKey:
        """The bare ``volume reporter page`` key (safe for Citation Lookup payloads)."""
        return CitationKey(volume=self.volume, reporter=self.reporter, page=self.page)


class Case(DomainModel):
    """Cluster-level case metadata. Every field is store-derived (StoreText), never LLM text.

    ``url`` is derived from ``cluster_id`` and is included in dumps so they round-trip. On validate
    it may be omitted or equal to the derived value; any other value is rejected. Unknown fields
    are rejected too, so a typo such as ``fl_distict`` can never silently become ``None``.
    """

    cluster_id: PositiveId
    case_name: str
    citations: list[Citation] = Field(default_factory=list)
    court_id: str = Field(pattern=r"^[a-z0-9]{2,20}$")
    date_filed: date
    precedential_status: PrecedentialStatus
    cite_count: int = Field(ge=0)
    fl_district: FlDistrict | None = None
    opinion_ids: list[PositiveId] = Field(default_factory=list)
    fetched_at: datetime

    @model_validator(mode="before")
    @classmethod
    def _accept_only_derived_url(cls, data: Any) -> Any:
        if isinstance(data, dict) and "url" in data:
            data = dict(data)
            url = data.pop("url")
            try:
                expected = cluster_url(data.get("cluster_id"))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return data  # invalid cluster_id: field validation reports it
            if url != expected:
                raise ValueError("url is derived from cluster_id and cannot be set")
        return data

    @computed_field
    @property
    def url(self) -> str:
        return cluster_url(self.cluster_id)


# CourtListener opinion type code, e.g. "010combined", "020lead"; "unrecognized" is the fallback
# for unknown codes. Kept as a validated string: the typed enum lives with the API DTOs.
OpinionTypeCode = Annotated[str, Field(pattern=r"^([0-9]{3}[a-z]+|unrecognized)$")]


class Opinion(DomainModel):
    """One writing (a sub-opinion record) of a cluster, with text normalized as in §8.3.

    ``attributable_spans`` is the STORED attribution result. Do not read it directly: go through
    ``domain.attribution.eligible_spans``, which also enforces the version and the confidence tier
    (architecture test). ``attribution_version`` defaults to the current version for an Opinion
    built in code; the store passes the persisted value, so a legacy row reads as 0 (stale).
    """

    opinion_id: PositiveId
    cluster_id: PositiveId
    type: OpinionTypeCode
    text: str
    attributable_spans: list[Span] = Field(default_factory=list)
    attribution_version: int = Field(default=ATTRIBUTION_VERSION, ge=0)
    writing_basis: WritingBasis | None = None
    attribution_outcome: AttributionOutcome | None = None
    author_id: int | None = Field(default=None, ge=1)
    per_curiam: bool | None = None

    @model_validator(mode="before")
    @classmethod
    def _default_basis_from_type(cls, data: Any) -> Any:
        """An Opinion built with spans but no tier gets the tier its type implies: only a court
        type (lead/unanimous) or a plurality (shown only labelled, Step 18d) is source-typed.
        Anything else stays tier-less, so it is never shown."""
        if (
            isinstance(data, dict)
            and "writing_basis" not in data  # the store always passes it (None included)
            and data.get("attributable_spans")
        ):
            role = writing_role(str(data.get("type", "")))
            if role in (WritingRole.COURT, WritingRole.PLURALITY):
                data = {**data, "writing_basis": WritingBasis.TYPED_BY_SOURCE}
        return data

    @model_validator(mode="after")
    def _spans_within_text(self) -> Self:
        for span in self.attributable_spans:
            if span.char_end > len(self.text):
                raise ValueError("attributable span extends past the opinion text")
        return self


_CHUNK_ID = re.compile(r"[0-9]+:[0-9]+")


class Chunk(DomainModel):
    """A retrievable slice of an opinion. ``chunk_id`` is ``"{opinion_id}:{n}"``."""

    chunk_id: str
    opinion_id: PositiveId
    cluster_id: PositiveId
    text: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    attributable: bool

    @field_validator("chunk_id")
    @classmethod
    def _chunk_id_format(cls, value: str) -> str:
        if not _CHUNK_ID.fullmatch(value):
            raise ValueError('chunk_id must look like "{opinion_id}:{n}"')
        return value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.chunk_id.split(":", 1)[0] != str(self.opinion_id):
            raise ValueError("chunk_id prefix must equal opinion_id")
        if self.char_start > self.char_end:
            raise ValueError("char_start must be <= char_end")
        # ``text`` is the opinion text sliced at [char_start, char_end).
        if len(self.text) != self.char_end - self.char_start:
            raise ValueError("len(text) must equal char_end - char_start")
        return self
