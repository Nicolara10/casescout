"""``analysis.evidence.gather``: the impure half (fake store, fake lookup; one real MetadataStore)."""

from __future__ import annotations

import pytest

from casescout.analysis.evidence import gather
from casescout.analysis.verify import decide
from casescout.domain import CitationStatus
from casescout.store import MetadataStore
from ingest_helpers import make_case, verified
from verify_helpers import (
    MAJ_A,
    FakeLookup,
    candidate,
    draft,
    key,
    opinion_with_spans,
    ranked,
    world,
)


def test_gather_records_stored_and_unstored_clusters():
    w = world()
    d = draft(unclassified=[candidate(cluster_id=1), candidate(cluster_id=4242)])
    ev = gather(d, w.store)
    assert ev.cases[1] == w.case_a
    assert ev.cases[4242] is None  # looked up, not stored
    assert ev.citations == {} and ev.lookup_ran is False


def test_gather_reads_the_cluster_and_opinion_behind_every_span():
    w = world()
    rc = ranked(w.case_a, w.span("a", MAJ_A))
    ev = gather(draft(supporting=[rc]), w.store)
    assert set(ev.cases) == {1}
    assert ev.opinions == {10: w.opinion_a}


def test_one_batched_lookup_for_every_unresolved_key_and_none_for_local_ones():
    w = world()
    local = key("100", "F.3d", "200")  # cluster 1 in our own table
    a, b = key("1", "F.3d", "2"), key("3", "F.3d", "4")
    lookup = FakeLookup({a: (200, [2]), b: (404, [])})
    d = draft(unclassified=[candidate(citation=k) for k in (local, a, b, a)])  # a repeated
    ev = gather(d, w.store, lookup)
    assert lookup.calls == [[a, b]]  # ONE call; deduplicated; the local key is not sent
    assert ev.lookup_ran is True
    assert ev.citations[local].status is CitationStatus.VERIFIED_LOCAL
    assert ev.citations[local].cluster_id == 1
    assert (
        ev.citations[a].status is CitationStatus.VERIFIED_LOOKUP and ev.citations[a].cluster_id == 2
    )
    assert ev.citations[b].status is CitationStatus.NOT_FOUND and ev.citations[b].cluster_id is None
    assert 2 in ev.cases  # the confirmed cluster's store text is fetched too


def test_lookup_defaults_to_off_and_leaves_citations_unchecked():
    w = world()
    ref = key("1", "F.3d", "2")
    ev = gather(draft(unclassified=[candidate(citation=ref)]), w.store)  # lookup=None
    assert ev.citations[ref].status is CitationStatus.UNCHECKED
    assert ev.lookup_ran is False


@pytest.mark.parametrize(
    ("answer", "status"),
    [
        ((200, [2]), CitationStatus.VERIFIED_LOOKUP),
        ((300, [2, 3]), CitationStatus.AMBIGUOUS),
        ((404, []), CitationStatus.NOT_FOUND),
        ((400, []), CitationStatus.NOT_FOUND),  # a well-formed key the server calls invalid
        ((429, []), CitationStatus.UNCHECKED),
        ((200, [2, 3]), CitationStatus.UNCHECKED),  # "200" must resolve to exactly one cluster
        ((200, []), CitationStatus.UNCHECKED),
        ((503, []), CitationStatus.UNCHECKED),
    ],
)
def test_status_mapping_matches_section_8_2(answer, status):
    w = world()
    ref = key("1", "F.3d", "2")
    ev = gather(draft(unclassified=[candidate(citation=ref)]), w.store, FakeLookup({ref: answer}))
    assert ev.citations[ref].status is status
    assert ev.citations[ref].confirmed is (status is CitationStatus.VERIFIED_LOOKUP)


def test_unanswered_and_unchecked_keys_stay_unchecked():
    w = world()
    a, b = key("1", "F.3d", "2"), key("3", "F.3d", "4")
    lookup = FakeLookup({}, unchecked=[a])  # a throttled; b not answered at all
    ev = gather(draft(unclassified=[candidate(citation=a), candidate(citation=b)]), w.store, lookup)
    assert {r.status for r in ev.citations.values()} == {CitationStatus.UNCHECKED}


def test_a_failing_lookup_never_raises_and_confirms_nothing():
    w = world()
    ref = key("1", "F.3d", "2")
    ev = gather(
        draft(unclassified=[candidate(citation=ref)]),
        w.store,
        FakeLookup(raises=TimeoutError("slow")),
    )
    assert ev.citations[ref].status is CitationStatus.UNCHECKED


def test_gather_only_reads_it_never_writes():
    w = world()
    d = draft(
        supporting=[ranked(w.case_a, w.span("a", MAJ_A))],
        unclassified=[candidate(citation=key("5", "U.S.", "7"))],
    )
    gather(d, w.store)
    assert {name for name, _ in w.store.calls} <= {
        "get_case",
        "get_opinion",
        "cluster_by_citation",
        "citation_clusters",
    }


def test_gather_works_against_the_real_metadata_store(tmp_path):
    case = make_case(7, opinion_ids=[70], citations=[verified("50", "F.3d", "60", 7)])
    opinion = opinion_with_spans(70, 7, "A short opinion text.", "020lead")
    with MetadataStore(tmp_path / "m.sqlite3") as store:
        store.upsert_case(case)
        store.upsert_opinion(opinion)
        d = draft(
            unclassified=[
                candidate(cluster_id=7),
                candidate(cluster_id=8),
                candidate(citation=key("50", "F.3d", "60")),
            ]
        )
        ev = gather(d, store)
        verdict, report = decide(d, ev)
        assert ev.cases[7] == store.get_case(7)
    assert ev.cases[8] is None
    assert [c.cluster_id for c in verdict.unclassified_candidates] == [7]
    assert len(verdict.unclassified_candidates) == 1  # the citation points at the same case: dup
    assert report.summary.hallucination_events == 1  # cluster 8 is dangling
