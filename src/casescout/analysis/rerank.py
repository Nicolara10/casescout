"""Authority-aware reranker (ARCHITECTURE §12.1). Pure: domain, ``binding`` and ``authority`` only.

``score = relevance × authority_weight × caution × (1 + 0.05·log1p(cite_count))`` with
``relevance = 0.7·classifier_relevance + 0.3·normalized_RRF``. The score is for ORDERING ONLY; it is
not a statement of law or of how likely a case is to be good law (§12.1).

* ``caution`` is 1.0 / 0.85 / 0.5 for ``NO_NEGATIVE_SIGNAL_FOUND`` / ``UNKNOWN`` /
  ``POSSIBLE_NEGATIVE_TREATMENT``. Flagged cases are demoted, never hidden.
* ``authority_weight`` comes from :mod:`casescout.analysis.authority`; the binding status shown to
  the user comes from :mod:`casescout.analysis.binding`. Both are computed here from the same
  ``assess`` result, so a ``RankedCase`` can never show a status that disagrees with its weight.
* Supporting vs opposing: ``rerank`` ranks whatever list it is given and reads ``stance`` only to
  copy it onto the result. The agent (Step 13) splits candidates by ``Stance`` and calls
  ``rerank`` once per list, so each list is ordered independently.
* Review tags. ASSUMPTION R1: relevance is 0.7·classifier + 0.3·RRF and caution is 1.0/0.85/0.5
  (§12.1 ranking heuristics, not law). ASSUMPTION R2: a candidate without a verified passage is not
  rankable (the agent routes it to ``unclassified_candidates``). PRACTITIONER-REVIEW R3: the
  BASIS/CONDITION/STATUS template WORDING below is a plain-language rendering of the §12.2 codes
  and must be checked with them; it never says "good law".
* ``RankedCase.explanation`` is built ONLY from the fixed template fragments below, selected by
  enum values. No case name, passage, rationale or other free text can enter it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from casescout.analysis.authority import authority_weight
from casescout.analysis.binding import assess
from casescout.domain import (
    BasisCode,
    BindingAssessment,
    BindingStatus,
    Case,
    ConditionCode,
    GoodLawSignal,
    GoodLawStatus,
    Issue,
    RankedCase,
    ScoreComponent,
    Stance,
    StanceResult,
    TemplateText,
)

CLASSIFIER_WEIGHT: Final = 0.7
RRF_WEIGHT: Final = 0.3
CITE_BOOST_COEFFICIENT: Final = 0.05
CAUTION: Final[dict[GoodLawStatus, float]] = {
    GoodLawStatus.NO_NEGATIVE_SIGNAL_FOUND: 1.0,
    GoodLawStatus.UNKNOWN: 0.85,
    GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT: 0.5,
}


@dataclass(frozen=True, slots=True)
class RerankCandidate:
    """One classified candidate: store metadata, classifier output, good-law signal, retrieval score.

    ``rrf`` is the retrieval RRF score ALREADY normalized to ``[0, 1]`` (see :func:`normalize_rrf`).
    ``stance.passage`` must be the verified span (candidates without one are not rankable).
    """

    case: Case
    stance: StanceResult
    good_law: GoodLawSignal
    rrf: float

    def __post_init__(self) -> None:
        if self.stance.cluster_id != self.case.cluster_id:
            raise ValueError("stance.cluster_id must equal case.cluster_id")
        if self.stance.passage is None:
            raise ValueError("a rankable candidate needs a verified passage")
        if not 0.0 <= self.rrf <= 1.0:
            raise ValueError("rrf must be normalized to [0, 1]")


def normalize_rrf(scores: list[float]) -> list[float]:
    """Scale raw RRF scores into ``[0, 1]`` by dividing by the largest (order-preserving)."""
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("RRF scores must be finite")
    if any(score < 0.0 for score in scores):
        raise ValueError("RRF scores must be non-negative")
    top = max(scores, default=0.0)
    if top <= 0.0:
        return [0.0 for _ in scores]
    return [score / top for score in scores]


def rerank(candidates: list[RerankCandidate], issue: Issue) -> list[RankedCase]:
    """Score and order ``candidates`` for ``issue``, best first. Pure and deterministic.

    Ties on score break by higher ``cite_count``, then lower ``cluster_id``.
    """
    ranked = [_rank_one(candidate, issue) for candidate in candidates]
    ranked.sort(key=lambda r: (-r.score, -r.case.cite_count, r.case.cluster_id))
    return ranked


def _rank_one(candidate: RerankCandidate, issue: Issue) -> RankedCase:
    case, stance, good_law = candidate.case, candidate.stance, candidate.good_law
    passage = stance.passage
    assert passage is not None  # guaranteed by RerankCandidate
    binding = assess(case, issue)
    relevance = CLASSIFIER_WEIGHT * stance.relevance + RRF_WEIGHT * candidate.rrf
    authority = authority_weight(case, issue, binding)
    caution = CAUTION[good_law.status]
    cite_boost = 1.0 + CITE_BOOST_COEFFICIENT * math.log1p(case.cite_count)
    return RankedCase(
        case=case,
        stance=stance.stance,
        passage=passage,
        binding=binding,
        good_law=good_law,
        score=relevance * authority * caution * cite_boost,
        score_breakdown={
            ScoreComponent.RELEVANCE: relevance,
            ScoreComponent.AUTHORITY: authority,
            ScoreComponent.CAUTION: caution,
            ScoreComponent.CITE_BOOST: cite_boost,
            ScoreComponent.RRF: candidate.rrf,
        },
        explanation=explain(stance.stance, binding, good_law.status),
    )


# -- explanation: fixed templates only ----------------------------------------------------------

STANCE_TEMPLATES: Final[dict[Stance, str]] = {
    Stance.SUPPORTS_USER: "The cited passage supports your position.",
    Stance.SUPPORTS_OPPONENT: "The cited passage supports the opposing position.",
    Stance.NEUTRAL: "The cited passage is relevant but does not clearly favor either side.",
}
STATUS_TEMPLATES: Final[dict[BindingStatus, str]] = {
    BindingStatus.BINDING: "Binding authority in your forum.",
    BindingStatus.PRESUMPTIVELY_FOLLOWED: "Presumptively followed in your forum.",
    BindingStatus.PERSUASIVE: "Persuasive authority only in your forum.",
    BindingStatus.UNDETERMINED: "Binding effect in your forum could not be determined.",
}
BASIS_TEMPLATES: Final[dict[BasisCode, str]] = {
    BasisCode.SAME_SYSTEM_SUPREME_COURT: "Basis: decision of the highest court of the forum's own system.",
    BasisCode.OWN_DISTRICT_DCA: "Basis: decision of the forum's own district court of appeal.",
    BasisCode.OTHER_OR_UNKNOWN_DISTRICT_DCA: (
        "Basis: decision of another or unidentified district court of appeal."
    ),
    BasisCode.SISTER_DCA: "Basis: decision of a sister district court of appeal.",
    BasisCode.SCOTUS_FEDERAL_QUESTION: "Basis: U.S. Supreme Court decision on a federal question.",
    BasisCode.CIRCUIT_PRIOR_PANEL: "Basis: published decision of the controlling federal circuit.",
    BasisCode.ERIE_STATE_AUTHORITY: "Basis: state authority applied by a federal court on state law.",
    BasisCode.NOT_BINDING_COURT: "Basis: this court's decisions do not bind your forum.",
    BasisCode.NON_PRECEDENTIAL: "Basis: non-precedential decision.",
    BasisCode.INSUFFICIENT_INPUT: "Basis: forum, district, or law type not sufficiently identified.",
}
CONDITION_TEMPLATES: Final[dict[ConditionCode, str]] = {
    ConditionCode.SUBJECT_TO_SCOTUS: "Subject to controlling U.S. Supreme Court authority.",
    ConditionCode.INTER_DISTRICT_CONFLICT_UNCHECKED: (
        "Binds absent an inter-district conflict; conflicts were not checked."
    ),
    ConditionCode.ABSENT_INTERVENING_STATE_AUTHORITY: (
        "Binding absent intervening Florida authority."
    ),
    ConditionCode.ABSENT_CONTRARY_STATE_HIGH_COURT_INDICATION: (
        "Followed unless there is persuasive indication the Florida Supreme Court would decide "
        "otherwise."
    ),
}
GOOD_LAW_TEMPLATES: Final[dict[GoodLawStatus, str]] = {
    GoodLawStatus.NO_NEGATIVE_SIGNAL_FOUND: "No negative treatment signal was found by the heuristic check.",
    GoodLawStatus.UNKNOWN: "Negative treatment was not checked or could not be resolved.",
    GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT: (
        "Possible negative treatment was detected; verify before relying on it."
    ),
}


def explain(stance: Stance, binding: BindingAssessment, good_law: GoodLawStatus) -> TemplateText:
    """Join fixed template fragments chosen by enum value (no free text, no interpolation)."""
    parts = [
        STANCE_TEMPLATES[stance],
        STATUS_TEMPLATES[binding.status],
        BASIS_TEMPLATES[binding.basis],
        *(CONDITION_TEMPLATES[c] for c in binding.conditions),
        GOOD_LAW_TEMPLATES[good_law],
    ]
    return " ".join(parts)
