"""The user's legal issue, internal and returned forms (ARCHITECTURE §4, §8.1)."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Final, Literal, Self

from pydantic import Field, model_validator

from casescout.domain.base import DomainModel, FlDistrict, FrozenDomainModel, TermIdField
from casescout.domain.courts import get_courts
from casescout.domain.enums import (
    CourtLevel,
    CourtSystem,
    ForumProvenance,
    LawType,
    UserSide,
)

USER_INPUT_MAX_CHARS: Final = 4000


class Forum(FrozenDomainModel):
    system: CourtSystem
    level: CourtLevel
    fl_district: FlDistrict | None = None
    # CourtListener court id of a federal district court, e.g. "flsd".
    federal_district: str | None = Field(default=None, pattern=r"^[a-z0-9]{2,16}$")
    # The federal appellate court the forum sits under. Only a USER-selected forum carries it (the
    # model never names a circuit), and only ``ca11`` is in scope. Without it a federal APPELLATE
    # forum is UNSPECIFIED: it is never assumed to be the Eleventh Circuit (Step 18b, audit H5).
    federal_circuit: Literal["ca11"] | None = None

    @model_validator(mode="after")
    def _district_matches_system(self) -> Self:
        if self.federal_district is not None and self.system is not CourtSystem.FEDERAL:
            raise ValueError("federal_district requires system FEDERAL")
        if self.federal_circuit is not None and (
            self.system is not CourtSystem.FEDERAL or self.level is not CourtLevel.APPELLATE
        ):
            raise ValueError("federal_circuit requires a FEDERAL APPELLATE forum")
        if self.fl_district is not None and self.system is not CourtSystem.FLORIDA:
            raise ValueError("fl_district requires system FLORIDA")
        return self


class ForumChoice(StrEnum):
    """The courts a user may select as their forum: the in-scope courts only (§1), nothing else.

    SCOTUS is deliberately NOT a choice: it is only ever a CASE's court, never the user's forum.

    ``None`` (not selected) is the absence of a choice, never a member, and there is no "other"
    member: a user in an unlisted court simply does not select one, and then no forum-dependent
    binding status is stated. A FLORIDA TRIAL court is offered by the district court of appeal
    that reviews it (``FL_TRIAL_DCA_n``).

    ATTORNEY QUESTION (b), for the Florida-practitioner review, NOT decided here: should a trial
    court be offered by DCA district (as now), or by judicial circuit / county mapped to a district?
    The mapping changed with the 2023 creation of the 6th DCA, so a county-based list needs a dated
    table. Until answered, the 6th-district options are labelled with the 2023 caveat in the UI.
    """

    FED_CA11 = "FED_CA11"
    FED_FLND = "FED_FLND"
    FED_FLMD = "FED_FLMD"
    FED_FLSD = "FED_FLSD"
    FL_SUPREME = "FL_SUPREME"
    FL_DCA_1 = "FL_DCA_1"
    FL_DCA_2 = "FL_DCA_2"
    FL_DCA_3 = "FL_DCA_3"
    FL_DCA_4 = "FL_DCA_4"
    FL_DCA_5 = "FL_DCA_5"
    FL_DCA_6 = "FL_DCA_6"
    FL_TRIAL_DCA_1 = "FL_TRIAL_DCA_1"
    FL_TRIAL_DCA_2 = "FL_TRIAL_DCA_2"
    FL_TRIAL_DCA_3 = "FL_TRIAL_DCA_3"
    FL_TRIAL_DCA_4 = "FL_TRIAL_DCA_4"
    FL_TRIAL_DCA_5 = "FL_TRIAL_DCA_5"
    FL_TRIAL_DCA_6 = "FL_TRIAL_DCA_6"


# The roster court id each choice rests on (``courts.toml``); checked by tests, so a choice can
# never name a court CaseScout does not handle.
FORUM_CHOICE_COURTS: Final[dict[ForumChoice, str]] = {
    ForumChoice.FED_CA11: "ca11",
    ForumChoice.FED_FLND: "flnd",
    ForumChoice.FED_FLMD: "flmd",
    ForumChoice.FED_FLSD: "flsd",
    ForumChoice.FL_SUPREME: "fla",
    **{ForumChoice(f"FL_DCA_{n}"): "fladistctapp" for n in range(1, 7)},
    # A Florida trial court is not itself in the registry; its decisions are not indexed, so the
    # choice rests on the appellate court above it.
    **{ForumChoice(f"FL_TRIAL_DCA_{n}"): "fladistctapp" for n in range(1, 7)},
}


def forum_from_choice(choice: ForumChoice) -> Forum:
    """The ``Forum`` a user's selection means. Pure; raises ``ValueError`` if the choice names a
    court outside the registry."""
    court_id = FORUM_CHOICE_COURTS[choice]
    if court_id not in get_courts():
        raise ValueError("forum choice names a court outside the registry")
    name = choice.value
    if name.startswith("FL_TRIAL_DCA_"):
        return Forum(system=CourtSystem.FLORIDA, level=CourtLevel.TRIAL, fl_district=int(name[-1]))
    if name.startswith("FL_DCA_"):
        return Forum(
            system=CourtSystem.FLORIDA, level=CourtLevel.APPELLATE, fl_district=int(name[-1])
        )
    if choice is ForumChoice.FL_SUPREME:
        return Forum(system=CourtSystem.FLORIDA, level=CourtLevel.SUPREME)
    if choice is ForumChoice.FED_CA11:
        return Forum(system=CourtSystem.FEDERAL, level=CourtLevel.APPELLATE, federal_circuit="ca11")
    return Forum(system=CourtSystem.FEDERAL, level=CourtLevel.TRIAL, federal_district=court_id)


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
    # Fail closed: a forum is only USER_SELECTED when the planner set it from the user's own choice.
    forum_provenance: ForumProvenance = ForumProvenance.MODEL_INFERRED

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
    forum_provenance: ForumProvenance = ForumProvenance.MODEL_INFERRED
    user_input_echo: str = Field(max_length=USER_INPUT_MAX_CHARS)  # §9 cap
