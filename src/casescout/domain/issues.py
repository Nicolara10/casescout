"""The user's legal issue, internal and returned forms (ARCHITECTURE §4, §8.1)."""

from __future__ import annotations

from datetime import date
from typing import Final, Self

from pydantic import Field, model_validator

from casescout.domain.base import DomainModel, FlDistrict, FrozenDomainModel, TermIdField
from casescout.domain.enums import CourtLevel, CourtSystem, LawType, UserSide

USER_INPUT_MAX_CHARS: Final = 4000


class Forum(FrozenDomainModel):
    system: CourtSystem
    level: CourtLevel
    fl_district: FlDistrict | None = None
    # CourtListener court id of a federal district court, e.g. "flsd".
    federal_district: str | None = Field(default=None, pattern=r"^[a-z0-9]{2,16}$")

    @model_validator(mode="after")
    def _district_matches_system(self) -> Self:
        if self.federal_district is not None and self.system is not CourtSystem.FEDERAL:
            raise ValueError("federal_district requires system FEDERAL")
        if self.fl_district is not None and self.system is not CourtSystem.FLORIDA:
            raise ValueError("fl_district requires system FLORIDA")
        return self


class Issue(DomainModel):
    """Internal, planner-derived issue. May carry LLM-derived strings (queries, hints); it is
    never returned to the user. See :class:`IssueSummary` for the returned form.

    OUTBOUND CONTRACT: ``local_queries`` and ``statute_hints`` are LLM-authored free text for LOCAL
    use only. They must never be sent, as text, to any remote API (CourtListener, govinfo): remote
    queries are rendered from vocabulary ``TermId``s only (``RemoteQuery.from_terms``). Pinned by
    ``tests/test_outbound_confidentiality.py``.
    """

    law_type: LawType
    forum: Forum
    user_side: UserSide
    area_terms: list[TermIdField] = Field(default_factory=list)
    local_queries: list[str] = Field(default_factory=list)
    date_range: tuple[date, date] | None = None
    statute_hints: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _date_range_ordered(self) -> Self:
        if self.date_range is not None and self.date_range[0] > self.date_range[1]:
            raise ValueError("date_range start must be <= end")
        return self


class IssueSummary(DomainModel):
    """Returned form of :class:`Issue`: enums, vocabulary ids, and the user's own words only.

    Deliberately has NO LLM-authored free-text field (§8.1); ``user_input_echo`` is the user's
    own input (UserEcho provenance).
    """

    law_type: LawType
    forum: Forum
    user_side: UserSide
    area_terms: list[TermIdField] = Field(default_factory=list)
    user_input_echo: str = Field(max_length=USER_INPUT_MAX_CHARS)  # §9 cap
