"""Classification, ranking, and the final response (ARCHITECTURE §4, §8, §12)."""

from __future__ import annotations

from datetime import datetime
from typing import Final, Literal

from pydantic import Field

from casescout.domain.base import DomainModel, PositiveId, TemplateText, UnitFloat
from casescout.domain.cases import Case
from casescout.domain.enums import (
    BasisCode,
    BindingStatus,
    ConditionCode,
    GoodLawStatus,
    ScoreComponent,
    Stance,
)
from casescout.domain.issues import IssueSummary
from casescout.domain.spans import SourceSpan
from casescout.domain.statutes import Statute

DISCLAIMER: Final = (
    "CaseScout is a research aid and does not provide legal advice. Verify every authority "
    "before relying on it."
)

REQUEST_ID_PATTERN: Final = r"^req_[0-9a-f]{32}$"

# §12.3: attached to every good-law signal; the type admits no other text.
GOOD_LAW_CAUTION: Final = "Heuristic; not a citator. Verify with Shepard's/KeyCite."


class StanceResult(DomainModel):
    """Internal classifier output. ``rationale`` is LLM free text: INTERNAL ONLY (trace and
    evals); it must never be copied into a :class:`ResearchResponse` (§8.1)."""

    cluster_id: PositiveId
    stance: Stance
    relevance: UnitFloat
    passage: SourceSpan | None = None
    rationale: str
    confidence: UnitFloat


class BindingAssessment(DomainModel):
    status: BindingStatus
    basis: BasisCode
    conditions: list[ConditionCode] = Field(default_factory=list)


class GoodLawSignal(DomainModel):
    status: GoodLawStatus
    evidence: list[SourceSpan] = Field(default_factory=list)
    method: Literal["heuristic-v1"] = "heuristic-v1"
    caution: Literal[GOOD_LAW_CAUTION] = GOOD_LAW_CAUTION  # type: ignore[valid-type]  # fixed text


class RankedCase(DomainModel):
    # ``stance`` must agree with the list that holds this case: enforced by ``analysis.verify.decide``.
    case: Case
    stance: Stance
    passage: SourceSpan
    binding: BindingAssessment
    good_law: GoodLawSignal
    score: float = Field(ge=0.0)  # ranking only, not a statement of law (§12.1)
    score_breakdown: dict[ScoreComponent, float] = Field(default_factory=dict)
    explanation: TemplateText


class VerificationSummary(DomainModel):
    """Counts from the pure verifier (§8.4). Numbers only, so no free text can ride along."""

    citations_checked: int = Field(default=0, ge=0)
    citations_verified: int = Field(default=0, ge=0)
    quotes_verified: int = Field(default=0, ge=0)
    items_dropped: int = Field(default=0, ge=0)
    hallucination_events: int = Field(default=0, ge=0)


class UsageSummary(DomainModel):
    """Resource usage for the request (numbers only)."""

    llm_calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    remote_requests: int = Field(default=0, ge=0)
    elapsed_seconds: float = Field(default=0.0, ge=0.0)


class ResearchResponse(DomainModel):
    # Server-generated only (``req_`` + 32 hex digits); never derived from user input.
    request_id: str = Field(pattern=REQUEST_ID_PATTERN)
    issue: IssueSummary
    supporting: list[RankedCase] = Field(default_factory=list)
    opposing: list[RankedCase] = Field(default_factory=list)
    # Store metadata only: no stance, no passage (§8.3 step 3).
    unclassified_candidates: list[Case] = Field(default_factory=list)
    statutes: list[Statute] = Field(default_factory=list)
    notices: list[TemplateText] = Field(default_factory=list)
    verification: VerificationSummary = Field(default_factory=VerificationSummary)
    usage: UsageSummary = Field(default_factory=UsageSummary)
    corpus_as_of: datetime | None = None
    disclaimer: Literal[DISCLAIMER] = DISCLAIMER  # type: ignore[valid-type]  # fixed text
