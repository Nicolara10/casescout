"""Corpus builder and the shared §6.1 contract used by the CI and ``ml`` retrieval tests."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from casescout.domain import CourtLevel, CourtSystem, Forum, Issue, LawType, UserSide
from casescout.retrieval import HybridRetriever, SearchFilters
from casescout.store import chunk_metadata
from ingest_helpers import make_case, make_chunk, make_opinion

QUERY = "police officer qualified immunity excessive force during an arrest"


@dataclass(frozen=True)
class Doc:
    cluster_id: int
    court_id: str
    filed: date
    texts: tuple[str, ...]


# Cluster ids double as the contract's vocabulary.
RELEVANT_CA11 = 1  # in scope for a federal issue
RELEVANT_CA5_OLD = 2  # ca5, filed before the 1981-10-01 cutoff: in scope
NEAREST_STATE = 3  # nearest chunk by meaning, but a Florida court (out of a federal scope)
CA5_AFTER_CUTOFF = 4  # ca5, filed after the cutoff, semantically close
UNRELATED = 5
FL_DCA = 6  # in scope for a Florida issue

CORPUS: tuple[Doc, ...] = (
    Doc(
        RELEVANT_CA11,
        "ca11",
        date(2005, 6, 1),
        (
            "A police officer is entitled to qualified immunity from an excessive force claim "
            "unless the right was clearly established at the time of the arrest.",
        ),
    ),
    Doc(
        RELEVANT_CA5_OLD,
        "ca5",
        date(1975, 3, 4),
        (
            "The officer used excessive force during the arrest; qualified immunity protects "
            "a police officer who acted in good faith.",
        ),
    ),
    Doc(
        NEAREST_STATE,
        "fla",
        date(2008, 9, 9),
        (
            "Police officer qualified immunity excessive force during an arrest: the officer "
            "is immune from the excessive force claim.",
        ),
    ),
    Doc(
        CA5_AFTER_CUTOFF,
        "ca5",
        date(1990, 1, 2),
        (
            "Qualified immunity bars the excessive force claim against the police officer "
            "who made the arrest.",
        ),
    ),
    Doc(
        UNRELATED,
        "ca11",
        date(2001, 2, 3),
        ("The commercial lease required the tenant to pay rent on the first day of each month.",),
    ),
    Doc(
        FL_DCA,
        "fladistctapp",
        date(2003, 5, 6),
        ("Sovereign immunity does not bar the arrest-related excessive force claim in Florida.",),
    ),
)


def load(store, vectors, embedder, docs=CORPUS) -> None:
    """Write every doc to the metadata store and the vector store (as ingest would)."""
    for doc in docs:
        opinion_id = doc.cluster_id * 10
        case = make_case(
            doc.cluster_id,
            court_id=doc.court_id,
            date_filed=doc.filed,
            name=f"Case {doc.cluster_id}",
            opinion_ids=[opinion_id],
        )
        opinion = make_opinion(opinion_id, doc.cluster_id, " ".join(doc.texts))
        chunks = [make_chunk(opinion_id, doc.cluster_id, n, t) for n, t in enumerate(doc.texts)]
        store.upsert_case(case)
        store.upsert_opinion(opinion)
        store.upsert_chunks(opinion_id, chunks)
        vectors.add(
            [c.chunk_id for c in chunks],
            embedder.embed_documents([c.text for c in chunks]),
            [chunk_metadata(case, opinion, c) for c in chunks],
            [c.text for c in chunks],
        )


def issue(law: LawType, system: CourtSystem, **kwargs) -> Issue:
    level = CourtLevel.APPELLATE
    return Issue(
        law_type=law,
        forum=Forum(system=system, level=level),
        user_side=UserSide.PLAINTIFF,
        **kwargs,
    )


def assert_contract(store, vectors, embedder) -> None:
    """§6.1: the nearest-but-excluded chunk and the post-cutoff ca5 chunk never come back."""
    load(store, vectors, embedder)
    retriever = HybridRetriever(store, vectors, embedder, strict=True)
    federal = SearchFilters.from_issue(issue(LawType.FEDERAL, CourtSystem.FEDERAL))

    # Non-vacuity: unfiltered, both excluded chunks ARE among the nearest to the query.
    unfiltered = [h.id for h in vectors.query(embedder.embed_query(QUERY), 4)]
    assert f"{NEAREST_STATE * 10}:0" in unfiltered
    assert f"{CA5_AFTER_CUTOFF * 10}:0" in unfiltered

    result = retriever.search([QUERY], federal, k=10)
    clusters = set(result.cluster_ids)
    assert NEAREST_STATE not in clusters  # out of jurisdiction
    assert CA5_AFTER_CUTOFF not in clusters  # ca5 filed on/after 1981-10-01
    assert {RELEVANT_CA11, RELEVANT_CA5_OLD} <= clusters  # in-scope relevant cases present
    assert FL_DCA not in clusters
    assert result.audit.excluded == ()  # the legs themselves never returned a violator
    assert result.audit.filters["courts"] == sorted(federal.court_ids)
    assert "fla" not in result.audit.filters["courts"]
    assert result.audit.leg_hits["semantic"] > 0 and result.audit.leg_hits["lexical"] > 0

    # And the mirror image: a Florida issue never sees any federal chunk, however near.
    florida = SearchFilters.from_issue(issue(LawType.FLORIDA, CourtSystem.FLORIDA))
    fl_clusters = set(retriever.search([QUERY], florida, k=10).cluster_ids)
    assert NEAREST_STATE in fl_clusters and FL_DCA in fl_clusters
    assert not fl_clusters & {RELEVANT_CA11, RELEVANT_CA5_OLD, CA5_AFTER_CUTOFF, UNRELATED}
