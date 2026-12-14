"""Pydantic DTOs for CourtListener REST v4 responses (extra fields ignored).

These are transport shapes. Domain models arrive in Step 4. Field names follow the documented v4
shapes; anything the API adds later is ignored rather than breaking ingest.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from casescout.domain.citations import CitationKey


class _DTO(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class OpinionType(StrEnum):
    """CourtListener opinion ``type`` codes. ``015unamimous`` is misspelled upstream."""

    COMBINED = "010combined"
    UNANIMOUS = "015unamimous"
    LEAD = "020lead"
    PLURALITY = "025plurality"
    CONCURRENCE = "030concurrence"
    CONCURRENCE_IN_PART = "035concurrenceinpart"
    DISSENT = "040dissent"
    ADDENDUM = "050addendum"
    REMITTITUR = "060remittitur"
    REHEARING = "070rehearing"
    ON_THE_MERITS = "080onthemerits"
    ON_MOTION_TO_STRIKE = "090onmotiontostrike"
    TRIAL_COURT = "100trialcourt"
    UNRECOGNIZED = "unrecognized"  # a code we do not know; never attributable (§8.3)


# Search (Elasticsearch) hits label opinions with slugs, not the detail-endpoint codes. Source of
# truth: ``o_type_index_map`` in freelawproject/courtlistener ``cl/search/constants.py``.
SEARCH_TYPE_SLUGS: dict[str, OpinionType] = {
    "combined-opinion": OpinionType.COMBINED,
    "unanimous-opinion": OpinionType.UNANIMOUS,
    "lead-opinion": OpinionType.LEAD,
    "plurality-opinion": OpinionType.PLURALITY,
    "concurrence-opinion": OpinionType.CONCURRENCE,
    "in-part-opinion": OpinionType.CONCURRENCE_IN_PART,
    "dissent": OpinionType.DISSENT,
    "addendum": OpinionType.ADDENDUM,
    "remittitur": OpinionType.REMITTITUR,
    "rehearing": OpinionType.REHEARING,
    "on-the-merits": OpinionType.ON_THE_MERITS,
    "on-motion-to-strike": OpinionType.ON_MOTION_TO_STRIKE,
    "trial-court-document": OpinionType.TRIAL_COURT,
}


def _coerce_opinion_type(value: Any) -> Any:
    """Detail-endpoint ``type`` codes (``020lead``)."""
    if value is None or isinstance(value, OpinionType):
        return value
    try:
        return OpinionType(value)
    except ValueError:
        return OpinionType.UNRECOGNIZED


def _coerce_search_type(value: Any) -> Any:
    """Search-hit ``type`` slugs (``lead-opinion``); detail codes are tolerated too."""
    if isinstance(value, str) and value in SEARCH_TYPE_SLUGS:
        return SEARCH_TYPE_SLUGS[value]
    return _coerce_opinion_type(value)


def _to_date(value: Any) -> Any:
    """Accept ``YYYY-MM-DD`` or a full ISO timestamp; keep the date part."""
    if isinstance(value, str) and len(value) > 10:
        return value[:10]
    if isinstance(value, datetime):
        return value.date()
    return value


def _id_from_url(value: Any) -> int | None:
    """``https://…/opinions/123/`` -> 123. Plain ints pass through."""
    if value is None or value == "":
        return None
    if isinstance(value, int):
        return value
    match = re.search(r"/(\d+)/?(?:\?.*)?$", str(value))
    return int(match.group(1)) if match else None


OpinionTypeField = Annotated[OpinionType | None, BeforeValidator(_coerce_opinion_type)]
SearchTypeField = Annotated[OpinionType | None, BeforeValidator(_coerce_search_type)]
DateField = Annotated[date | None, BeforeValidator(_to_date)]


class Page(_DTO):
    """Cursor-paginated envelope shared by search and the database endpoints."""

    count: int | str | None = None
    next: str | None = None
    previous: str | None = None


class SearchOpinion(_DTO):
    id: int
    type: SearchTypeField = None
    author_id: int | None = None
    per_curiam: bool | None = None
    cites: list[int] = Field(default_factory=list)
    snippet: str | None = None
    download_url: str | None = None


class SearchHit(_DTO):
    cluster_id: int
    case_name: str | None = Field(None, alias="caseName")
    case_name_full: str | None = Field(None, alias="caseNameFull")
    court_id: str | None = None
    court: str | None = None
    date_filed: DateField = Field(None, alias="dateFiled")
    docket_number: str | None = Field(None, alias="docketNumber")
    docket_id: int | None = None
    citation: list[str] = Field(default_factory=list)
    cite_count: int | None = Field(None, alias="citeCount")
    cites: list[int] = Field(default_factory=list)
    status: str | None = None
    absolute_url: str | None = None
    sibling_ids: list[int] = Field(default_factory=list)
    opinions: list[SearchOpinion] = Field(default_factory=list)


class SearchPage(Page):
    results: list[SearchHit]  # required: a body without it is not a page


class ClusterCitation(_DTO):
    volume: int | str | None = None
    reporter: str | None = None
    page: str | None = None
    type: int | None = None


class Cluster(_DTO):
    id: int
    absolute_url: str | None = None
    case_name: str | None = None
    case_name_short: str | None = None
    case_name_full: str | None = None
    date_filed: DateField = None
    docket_id: int | None = None
    citations: list[ClusterCitation] = Field(default_factory=list)
    judges: str | None = None
    precedential_status: str | None = None
    citation_count: int | None = None
    sub_opinions: list[str] = Field(default_factory=list)  # opinion URLs

    @property
    def sub_opinion_ids(self) -> list[int]:
        ids = (_id_from_url(u) for u in self.sub_opinions)
        return [i for i in ids if i is not None]

    @property
    def sub_opinions_all_parsed(self) -> bool:
        """True only if EVERY listed sub-opinion URL yielded an id. ``sub_opinion_ids`` silently
        drops an unparseable URL, so its length alone must never be read as a complete count."""
        return all(_id_from_url(u) is not None for u in self.sub_opinions)


class Opinion(_DTO):
    id: int
    cluster_id: int | None = None
    cluster: str | None = None  # cluster URL
    type: OpinionTypeField = None
    author_id: int | None = None
    per_curiam: bool | None = None
    download_url: str | None = None
    html_with_citations: str | None = None
    plain_text: str | None = None
    html: str | None = None
    date_modified: datetime | None = None

    def model_post_init(self, _context: Any) -> None:
        if self.cluster_id is None:
            self.cluster_id = _id_from_url(self.cluster)


class OpinionsPage(Page):
    results: list[Opinion]  # required: a body without it is not a page


class ClusterPage(Page):
    results: list[Cluster]  # required: a body without it is not a page


class OpinionCitedEdge(_DTO):
    """One ``opinions-cited`` row. Both ends arrive as opinion URLs (or IDs)."""

    id: int | None = None
    citing_opinion: str | int | None = None
    cited_opinion: str | int | None = None
    depth: int | None = None

    @property
    def citing_opinion_id(self) -> int | None:
        return _id_from_url(self.citing_opinion)

    @property
    def cited_opinion_id(self) -> int | None:
        return _id_from_url(self.cited_opinion)


class OpinionsCitedPage(Page):
    results: list[OpinionCitedEdge]  # required: a body without it is not a page


class LookupOutcome(StrEnum):
    FOUND = "found"  # 200: exactly one cluster
    AMBIGUOUS = "ambiguous"  # 300: several clusters
    INVALID = "invalid"  # 400: not a valid reporter citation
    NOT_FOUND = "not_found"  # 404: valid citation, no match
    UNCHECKED = "unchecked"  # 429 (throttled) or any unrecognized status


_LOOKUP_STATUS = {
    200: LookupOutcome.FOUND,
    300: LookupOutcome.AMBIGUOUS,
    400: LookupOutcome.INVALID,
    404: LookupOutcome.NOT_FOUND,
    429: LookupOutcome.UNCHECKED,
}


class CitationLookupResult(_DTO):
    citation: str = ""
    normalized_citations: list[str] = Field(default_factory=list)
    status: int
    error_message: str = ""
    clusters: list[Cluster] = Field(default_factory=list)

    @property
    def outcome(self) -> LookupOutcome:
        return _LOOKUP_STATUS.get(self.status, LookupOutcome.UNCHECKED)

    @property
    def is_definitive(self) -> bool:
        """Whether the recognized status agrees with the returned cluster set."""
        count = len({cluster.id for cluster in self.clusters})
        if count != len(self.clusters):
            return False
        match self.outcome:
            case LookupOutcome.FOUND:
                return count == 1
            case LookupOutcome.AMBIGUOUS:
                return count > 1
            case LookupOutcome.INVALID | LookupOutcome.NOT_FOUND:
                return count == 0
            case _:
                return False


class CitationLookupResponse(_DTO):
    """Merged result of one ``citation_lookup`` call (possibly several HTTP requests)."""

    results: list[CitationLookupResult] = Field(default_factory=list)
    # Submitted keys with no definitive answer: missing, throttled, unknown, or inconsistent.
    unchecked_keys: list[CitationKey] = Field(default_factory=list)
    # Only when the server (``wait_until``/``wait_util``, ``Retry-After``) or our budget said when.
    rate_limited_until: datetime | None = None

    @property
    def complete(self) -> bool:
        return not self.unchecked_keys


class UscSection(_DTO):
    """One section of the United States Code as published by govinfo (federal, Step 3).

    ``text`` is the statutory body only (plain text, one line per paragraph/heading); the Law
    Revision Counsel's editorial notes live in ``notes``. Currency: ``edition_year`` is the
    published edition, ``current_through`` is the date through which that edition reflects enacted
    law (the ``currentthrough`` marker govinfo embeds), and ``last_modified`` is the server's
    ``Last-Modified`` for the document. ``current_through`` is ``None`` when govinfo did not say.
    ``text`` is empty only when ``disposition`` is set (a repealed/omitted section).
    """

    title: int
    section: str
    heading: str
    text: str
    # "repealed", "omitted", ... when the section is published as a heading only; else None.
    disposition: str | None = None
    source_credit: str | None = None
    notes: str | None = None
    edition_year: int
    current_through: date | None = None
    last_modified: datetime | None = None
    source_url: str
    retrieved_at: datetime  # when the body was fetched (the cache entry's time on a cache hit)
    # Which parser accepted the document. Set ONLY by ``parse_usc_section``; ``None`` means the
    # object did not come through the validated parser (a hand-built or foreign value).
    parser: str | None = None

    @property
    def citation(self) -> str:
        return f"{self.title} U.S.C. § {self.section}"
