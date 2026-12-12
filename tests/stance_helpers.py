"""Shared fixtures for the quote verifier and stance classifier tests (no network)."""

from __future__ import annotations

from casescout.domain import Chunk, Issue, Opinion
from casescout.domain.enums import CourtLevel, CourtSystem, LawType, UserSide
from casescout.domain.issues import Forum
from casescout.domain.normalize import normalize_opinion_text
from casescout.domain.spans import Span
from ingest_helpers import make_case, make_chunk, make_opinion

MAJ_P1 = (
    "We hold that an officer who uses deadly force against an unarmed and compliant suspect "
    "is not entitled to qualified immunity on this record."
)
MAJ_P2 = (
    "The right was clearly established by our earlier decisions, which gave fair warning "
    "that such force is unconstitutional."
)
DISSENT_P = (
    "I respectfully dissent because the majority wrongly denies the officer qualified "
    "immunity despite the absence of any controlling precedent."
)
TEXT = normalize_opinion_text(f"{MAJ_P1}\n\n{MAJ_P2}\n\nSMITH, J., dissenting.\n\n{DISSENT_P}")
COURT_END = TEXT.index("SMITH, J., dissenting.")  # court's writing ends where the dissent begins


def build(opinion_id: int = 10, cluster_id: int = 1, *, spans=None, type_: str = "010combined"):
    """One opinion with two chunks: the court's writing (attributable) and a dissent."""
    spans = [Span(char_start=0, char_end=COURT_END)] if spans is None else spans
    opinion = make_opinion(opinion_id, cluster_id, TEXT, type_, spans)
    split = COURT_END
    c0 = make_chunk(opinion_id, cluster_id, 0, TEXT[:split], 0)
    c1 = make_chunk(opinion_id, cluster_id, 1, TEXT[split:], split)
    c1 = c1.model_copy(update={"attributable": False})
    return opinion, [c0, c1]


def issue(**over) -> Issue:
    data = {
        "law_type": LawType.FEDERAL,
        "forum": Forum(system=CourtSystem.FEDERAL, level=CourtLevel.APPELLATE),
        "user_side": UserSide.PLAINTIFF,
        "area_terms": ["qualified_immunity"],
        "local_queries": ["SECRET LLM QUERY about excessive force"],
        "statute_hints": ["SECRET HINT 42 U.S.C. 1983"],
    }
    data.update(over)
    return Issue(**data)


def case(cluster_id: int = 1):
    return make_case(cluster_id)


__all__ = [
    "COURT_END",
    "DISSENT_P",
    "MAJ_P1",
    "MAJ_P2",
    "TEXT",
    "Chunk",
    "Opinion",
    "build",
    "case",
    "issue",
]
