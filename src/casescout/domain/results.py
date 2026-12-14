"""Classification, ranking, and the final response (ARCHITECTURE §4, §8, §12)."""

from __future__ import annotations

from datetime import datetime
from typing import Final, Literal, Self

from pydantic import Field, model_validator

from casescout.domain.attribution import WritingBasis, WritingRole
from casescout.domain.base import DomainModel, PositiveId, TemplateText, UnitFloat
from casescout.domain.cases import Case
from casescout.domain.enums import (
    BasisCode,
    BindingStatus,
    ConditionCode,
    FramingCue,
    GoodLawStatus,
    NestedKind,
    NestedPart,
    NestedStatus,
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
    # Derived by code from the STORED opinion (never from the model): which writing the passage is
    # from and the framing cues around it. The reranker reads them; the verifier recomputes both.
    writing_role: WritingRole = WritingRole.COURT
    framing: list[FramingCue] = Field(default_factory=list)


class BindingAssessment(DomainModel):
    status: BindingStatus
    basis: BasisCode
    conditions: list[ConditionCode] = Field(default_factory=list)


def plurality_binding(binding: BindingAssessment) -> BindingAssessment:
    """A binding assessment for an excerpt from a PLURALITY opinion (Step 18d, audit H3).

    A plurality is not a majority holding, so nothing about it may SAY it binds. After the forum
    gate (18b) has run, the whole assessment becomes UNDETERMINED / ``PLURALITY_OPINION`` with NO
    conditions, whatever status, basis or conditions it carried: a condition such as "Binds absent
    an inter-district conflict" is itself a binding claim, and an assessment that is already
    UNDETERMINED under another basis (or PERSUASIVE) can carry one. The single exception is
    ``FORUM_NOT_CONFIRMED`` (no court selected), which already states no binding effect and is
    kept as is. The excerpt itself always carries the plurality label."""
    if binding.basis is BasisCode.FORUM_NOT_CONFIRMED and not binding.conditions:
        return binding
    return BindingAssessment(
        status=BindingStatus.UNDETERMINED, basis=BasisCode.PLURALITY_OPINION, conditions=[]
    )


class GoodLawSignal(DomainModel):
    status: GoodLawStatus
    evidence: list[SourceSpan] = Field(default_factory=list)
    method: Literal["heuristic-v1"] = "heuristic-v1"
    caution: Literal[GOOD_LAW_CAUTION] = GOOD_LAW_CAUTION  # type: ignore[valid-type]  # fixed text


class NestedAuthority(DomainModel):
    """A case name or citation that appears INSIDE a verified excerpt (Step 18d, audit H3).

    It is the court's own text, so it is never a fabricated-authority event, but it is NOT verified
    authority either: ``IN_CORPUS`` means only that exactly one stored case has that citation;
    everything else is ``NOT_CHECKED`` and is marked so in the UI. Offsets only, no text: the
    mention is ``text[start:end]`` of the part named by ``part`` (the excerpt, or the greyed context
    before/after it). Offsets count Unicode CODE POINTS (Python string indices); the page converts
    to its own units, so a character outside the Basic Multilingual Plane cannot shift them."""

    part: NestedPart = NestedPart.EXCERPT
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    kind: NestedKind
    status: NestedStatus
    cluster_id: PositiveId | None = None  # only for IN_CORPUS (the UI links by this id)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.start >= self.end:
            raise ValueError("start must be < end")
        if (self.status is NestedStatus.IN_CORPUS) != (self.cluster_id is not None):
            raise ValueError("only an IN_CORPUS nested authority carries a cluster_id")
        return self


class VerifiedExcerpt(DomainModel):
    """The PROVABLE part of a shown case (Step 18d, audit H3): exact court-authored text.

    Code proves one thing: ``span.text`` occurs word for word in the stored writing named by
    ``role`` (the court's opinion or a plurality's). It does NOT prove the court adopted the
    proposition. ``context_before``/``context_after`` are adjacent stored text, shown greyed and
    not part of the verified claim; ``framing`` are deterministic flags that the excerpt may be an
    argument the court rejected or only assumed; ``nested`` are citations inside the excerpt.
    Everything is rebuilt from the stored opinion by ``analysis.verify.decide``, never trusted from
    a draft. ``label`` is fixed template text (``domain.templates.excerpt_label``)."""

    span: SourceSpan
    role: WritingRole = WritingRole.COURT  # COURT or PLURALITY (a plurality is always LABELLED)
    writing_basis: WritingBasis = WritingBasis.TYPED_BY_SOURCE
    context_before: SourceSpan | None = None
    context_after: SourceSpan | None = None
    framing: list[FramingCue] = Field(default_factory=list)
    nested: list[NestedAuthority] = Field(default_factory=list)
    label: TemplateText

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if self.role not in (WritingRole.COURT, WritingRole.PLURALITY):
            raise ValueError("an excerpt is shown only from the court's opinion or a plurality")
        before, after = self.context_before, self.context_after
        for ctx, contiguous in (
            (before, before is not None and before.end == self.span.start),
            (after, after is not None and after.start == self.span.end),
        ):
            if ctx is not None and not (
                contiguous
                and ctx.cluster_id == self.span.cluster_id
                and ctx.opinion_id == self.span.opinion_id
            ):
                raise ValueError("context must be contiguous with the excerpt in the same opinion")
        texts = {
            NestedPart.BEFORE: before.text if before is not None else "",
            NestedPart.EXCERPT: self.span.text,
            NestedPart.AFTER: after.text if after is not None else "",
        }
        if any(n.end > len(texts[n.part]) for n in self.nested):
            raise ValueError("a nested authority must lie inside the text it indexes")
        return self


class ModelAssessment(DomainModel):
    """The NOT-provable part of a shown case (Step 18d, audit H3): the model's opinion of which
    side the excerpt favors and how relevant it is. ``note`` is a fixed template fragment that
    says so; ``method`` is the constant label the UI shows next to it."""

    stance: Stance
    relevance: UnitFloat
    note: TemplateText
    method: Literal["model-assessed"] = "model-assessed"


class RankedCase(DomainModel):
    """One shown case: store metadata, a VERIFIED EXCERPT (provable), a MODEL ASSESSMENT (not
    provable), and the binding / good-law notes. Nothing here is model prose (§8.1)."""

    # ``assessment.stance`` must agree with the list that holds this case: enforced by
    # ``analysis.verify.decide``.
    case: Case
    excerpt: VerifiedExcerpt
    assessment: ModelAssessment
    binding: BindingAssessment
    good_law: GoodLawSignal
    score: float = Field(ge=0.0)  # ranking only, not a statement of law (§12.1)
    score_breakdown: dict[ScoreComponent, float] = Field(default_factory=dict)
    # Binding + basis + conditions + the good-law heuristic, as fixed fragments (no stance words).
    authority_note: TemplateText

    @property
    def stance(self) -> Stance:
        return self.assessment.stance

    @property
    def passage(self) -> SourceSpan:
        return self.excerpt.span


class VerificationSummary(DomainModel):
    """Counts from the pure verifier (§8.4). Numbers only, so no free text can ride along."""

    citations_checked: int = Field(default=0, ge=0)
    citations_verified: int = Field(default=0, ge=0)
    # Source spans whose TEXT re-verified against the stored court writing (excerpts, good-law
    # evidence, statute sources). This proves the text is the court's, NOT that the court adopted
    # it, and nested citations inside an excerpt are never counted here.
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
