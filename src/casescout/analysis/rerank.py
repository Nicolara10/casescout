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
* ``RankedCase.authority_note`` and ``assessment.note`` are built ONLY from the fixed template
  fragments in ``domain.templates``, selected by enum values. No case name, passage, rationale or
  other free text can enter them.
* ``framing`` (Step 18d, decision D5): an excerpt flagged by ``analysis.framing`` (it may be an
  argument the court rejected or only assumed) is multiplied by ``FRAMING_CAUTION``: a ranking
  penalty, NEVER a drop. The draft excerpt built here has no context or nested authorities; the
  verifier rebuilds the real one from the stored opinion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from casescout.analysis.authority import authority_weight
from casescout.analysis.binding import assess
from casescout.domain import (
    Case,
    GoodLawSignal,
    GoodLawStatus,
    Issue,
    ModelAssessment,
    RankedCase,
    ScoreComponent,
    StanceResult,
    VerifiedExcerpt,
    WritingRole,
)
from casescout.domain.results import plurality_binding
from casescout.domain.templates import assessment_note, authority_note, excerpt_label

CLASSIFIER_WEIGHT: Final = 0.7
RRF_WEIGHT: Final = 0.3
CITE_BOOST_COEFFICIENT: Final = 0.05
CAUTION: Final[dict[GoodLawStatus, float]] = {
    GoodLawStatus.NO_NEGATIVE_SIGNAL_FOUND: 1.0,
    GoodLawStatus.UNKNOWN: 0.85,
    GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT: 0.5,
}
# Step 18d (D5): a framing-flagged excerpt (it may describe an argument the court rejected or only
# assumed) ranks lower but is NEVER dropped. One factor however many cue classes matched.
FRAMING_CAUTION: Final = 0.8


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
    if stance.writing_role is WritingRole.PLURALITY:
        binding = plurality_binding(binding)  # a plurality is never ranked or shown as binding
    relevance = CLASSIFIER_WEIGHT * stance.relevance + RRF_WEIGHT * candidate.rrf
    authority = authority_weight(case, issue, binding)
    caution = CAUTION[good_law.status]
    framing = FRAMING_CAUTION if stance.framing else 1.0
    cite_boost = 1.0 + CITE_BOOST_COEFFICIENT * math.log1p(case.cite_count)
    excerpt = VerifiedExcerpt(
        span=passage,
        role=stance.writing_role,
        framing=list(stance.framing),
        label=excerpt_label(
            plurality=stance.writing_role is WritingRole.PLURALITY,
            framing=stance.framing,
            has_nested=False,
        ),
    )
    return RankedCase(
        case=case,
        excerpt=excerpt,
        assessment=ModelAssessment(
            stance=stance.stance,
            relevance=stance.relevance,
            note=assessment_note(stance.stance),
        ),
        binding=binding,
        good_law=good_law,
        score=relevance * authority * caution * framing * cite_boost,
        score_breakdown={
            ScoreComponent.RELEVANCE: relevance,
            ScoreComponent.AUTHORITY: authority,
            ScoreComponent.CAUTION: caution,
            ScoreComponent.FRAMING: framing,
            ScoreComponent.CITE_BOOST: cite_boost,
            ScoreComponent.RRF: candidate.rrf,
        },
        authority_note=authority_note(binding, good_law.status),
    )
