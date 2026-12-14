"""Fake store, fake Citation Lookup, and a small verified corpus for the Step 12 tests (no network)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from casescout.analysis.issues import to_issue_summary
from casescout.analysis.quotes import verify_span
from casescout.analysis.rerank import RerankCandidate, rerank
from casescout.analysis.verify import Draft, DraftCandidate
from casescout.domain import (
    Case,
    CitationKey,
    GoodLawSignal,
    GoodLawStatus,
    IssueSummary,
    Opinion,
    RankedCase,
    SourceSpan,
    Stance,
    StanceResult,
)
from casescout.domain.normalize import normalize_opinion_text
from casescout.ingest.attribution import attributable_spans
from casescout.sources.models import CitationLookupResponse, CitationLookupResult, Cluster
from ingest_helpers import make_case, make_chunk, make_opinion, verified
from stance_helpers import issue

# Court-authored paragraphs (>= 40 chars each) and separate writings.
MAJ_A = (
    "We hold that an officer who uses deadly force against an unarmed and compliant suspect "
    "is not entitled to qualified immunity on this record."
)
MAJ_A2 = (
    "The right was clearly established by our earlier decisions, which gave fair warning "
    "that such force is unconstitutional."
)
DISSENT_A = (
    "I respectfully dissent because the majority wrongly denies the officer qualified "
    "immunity despite the absence of any controlling precedent."
)
MAJ_B = (
    "A contract that lacks consideration is unenforceable, and the promise relied upon here "
    "was illusory because either party could withdraw at will."
)
STATUTE_P = (
    "The plaintiff sued under 42 U.S.C. § 1983 and the court also considered "
    "Fla. Stat. § 768.28 on sovereign immunity in reaching this result."
)

# A: combined opinion with positive boundaries at both ends (PER CURIAM start, dissent marker).
TEXT_A = normalize_opinion_text(
    f"PER CURIAM.\n\n{MAJ_A}\n\n{MAJ_A2}\n\n{STATUTE_P}\n\nSMITH, J., dissenting.\n\n{DISSENT_A}"
)
# B: lead opinion (whole writing attributable).
TEXT_B = normalize_opinion_text(MAJ_B)
# C: combined opinion with NO boundary evidence at all (no start marker, no dissent marker).
TEXT_C = normalize_opinion_text(f"{MAJ_A}\n\n{MAJ_A2}")
# D: combined, court start but NO separate-writing end marker.
TEXT_D = normalize_opinion_text(f"PER CURIAM.\n\n{MAJ_A}\n\n{MAJ_A2}")
# E: combined, dissent marker FIRST (no court start before it).
TEXT_E = normalize_opinion_text(f"SMITH, J., dissenting.\n\n{DISSENT_A}\n\nPER CURIAM.\n\n{MAJ_A}")

USER_TEXT = "My client was hurt; I represent the plaintiff in federal court."
SECRET = "LLM-RATIONALE-SECRET-42"
FETCHED_NAME = "Alpha v. Beta"


def opinion_with_spans(opinion_id: int, cluster_id: int, text: str, type_: str) -> Opinion:
    return make_opinion(opinion_id, cluster_id, text, type_, attributable_spans(type_, text))


@dataclass
class FakeStore:
    """The slice of MetadataStore ``gather`` reads, with call counters."""

    cases: dict[int, Case] = field(default_factory=dict)
    opinions: dict[int, Opinion] = field(default_factory=dict)
    calls: list[tuple[str, object]] = field(default_factory=list)

    def get_case(self, cluster_id: int) -> Case | None:
        self.calls.append(("get_case", cluster_id))
        return self.cases.get(cluster_id)

    def get_opinion(self, opinion_id: int) -> Opinion | None:
        self.calls.append(("get_opinion", opinion_id))
        return self.opinions.get(opinion_id)

    def citation_clusters(self, volume: str, reporter: str, page: str) -> list[int]:
        self.calls.append(("citation_clusters", (volume, reporter, page)))
        return sorted(
            {
                c.cluster_id
                for c in self.cases.values()
                for cite in c.citations
                if (cite.volume, cite.reporter, cite.page) == (volume, reporter, page)
            }
        )[:2]

    def cluster_by_citation(self, volume: str, reporter: str, page: str) -> int | None:
        self.calls.append(("cluster_by_citation", (volume, reporter, page)))
        hits = self.citation_clusters(volume, reporter, page)
        return hits[0] if len(hits) == 1 else None


class FakeLookup:
    """Scripted Citation Lookup. ``answers``: key -> (status, [cluster ids]); unscripted keys are
    left out of ``results`` and listed as unchecked. ``raises`` simulates a transport failure."""

    def __init__(self, answers=None, *, unchecked=(), raises: Exception | None = None) -> None:
        self.answers = dict(answers or {})
        self.unchecked = list(unchecked)
        self.raises = raises
        self.calls: list[list[CitationKey]] = []

    def citation_lookup(self, keys: Sequence[CitationKey]) -> CitationLookupResponse:
        self.calls.append(list(keys))
        if self.raises is not None:
            raise self.raises
        results = []
        unchecked = list(self.unchecked)
        for key in keys:
            if key not in self.answers:
                unchecked.append(key)
                continue
            status, clusters = self.answers[key]
            results.append(
                CitationLookupResult(
                    citation=str(key),
                    normalized_citations=[str(key)],
                    status=status,
                    clusters=[Cluster(id=i) for i in clusters],
                )
            )
        return CitationLookupResponse(results=results, unchecked_keys=unchecked)


def key(volume: str = "999", reporter: str = "F.3d", page: str = "1234") -> CitationKey:
    return CitationKey(volume=volume, reporter=reporter, page=page)


@dataclass
class World:
    store: FakeStore
    case_a: Case
    case_b: Case
    opinion_a: Opinion
    opinion_b: Opinion

    def span(self, which: str, quote: str, cluster_id: int | None = None) -> SourceSpan:
        """A span built by the REAL Step 10 verifier; fails the test if the quote is rejected."""
        opinion, case = (
            (self.opinion_a, self.case_a) if which == "a" else (self.opinion_b, self.case_b)
        )
        cid = cluster_id or case.cluster_id
        chunk = make_chunk(opinion.opinion_id, opinion.cluster_id, 0, opinion.text, 0)
        got = verify_span(cid, chunk, opinion, quote)
        assert got is not None, "fixture quote must verify"
        return got


def world() -> World:
    """Cluster 1 (A): combined opinion 10. Cluster 2 (B): lead opinion 20."""
    case_a = make_case(
        1,
        name=FETCHED_NAME,
        opinion_ids=[10],
        citations=[verified("100", "F.3d", "200", 1)],
    )
    case_b = make_case(
        2, name="Gamma v. Delta", opinion_ids=[20], citations=[verified("5", "U.S.", "7", 2)]
    )
    opinion_a = opinion_with_spans(10, 1, TEXT_A, "020lead")
    opinion_b = opinion_with_spans(20, 2, TEXT_B, "020lead")
    store = FakeStore(cases={1: case_a, 2: case_b}, opinions={10: opinion_a, 20: opinion_b})
    return World(store, case_a, case_b, opinion_a, opinion_b)


NO_SIGNAL = GoodLawSignal(status=GoodLawStatus.NO_NEGATIVE_SIGNAL_FOUND)


def ranked(case: Case, passage: SourceSpan, *, rationale: str = SECRET) -> RankedCase:
    """A RankedCase built by the real reranker (so explanation is genuine template text)."""
    stance = StanceResult(
        cluster_id=case.cluster_id,
        stance=Stance.SUPPORTS_USER,
        relevance=0.8,
        passage=passage,
        rationale=rationale,
        confidence=0.9,
    )
    [rc] = rerank([RerankCandidate(case, stance, NO_SIGNAL, 0.5)], issue())
    return rc


def rc_copy(rc: RankedCase, **update) -> RankedCase:
    """``rc.model_copy(update=...)`` with the pre-18d shortcuts ``passage=`` (the excerpt's span)
    and ``stance=`` (the model assessment's stance, with its fixed note) translated."""
    from casescout.domain.templates import assessment_note

    if "passage" in update:
        span = update.pop("passage")
        update["excerpt"] = rc.excerpt.model_copy(update={"span": span})
    if "stance" in update:
        stance = update.pop("stance")
        update["assessment"] = rc.assessment.model_copy(
            update={"stance": stance, "note": assessment_note(stance)}
        )
    return rc.model_copy(update=update)


def summary() -> IssueSummary:
    return to_issue_summary(issue(), USER_TEXT)


def draft(**kwargs) -> Draft:
    kwargs.setdefault("issue", summary())
    return Draft(**kwargs)


def candidate(**kwargs) -> DraftCandidate:
    return DraftCandidate(**kwargs)
