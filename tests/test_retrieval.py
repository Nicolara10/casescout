"""Hybrid retriever: hard filters, RRF, aggregation, remote gate, post-filter assert (§6, §15)."""

from __future__ import annotations

import logging
from datetime import date

import pytest

from casescout.domain import CourtLevel, CourtSystem, LawType, get_courts
from casescout.retrieval import (
    FakeRemoteSearch,
    FilterViolation,
    HybridRetriever,
    RankedList,
    RemoteHit,
    SearchFilters,
    aggregate,
    date_int,
    rrf,
)
from casescout.sources.errors import BudgetExhausted
from casescout.store import HashingEmbedder, InMemoryVectorStore, MetadataStore, VectorHit
from retrieval_helpers import (
    CA5_AFTER_CUTOFF,
    NEAREST_STATE,
    QUERY,
    RELEVANT_CA5_OLD,
    RELEVANT_CA11,
    UNRELATED,
    Doc,
    assert_contract,
    issue,
    load,
)

FEDERAL = LawType.FEDERAL
FLORIDA = LawType.FLORIDA


@pytest.fixture
def store(tmp_path):
    with MetadataStore(tmp_path / "casescout.sqlite3") as s:
        yield s


@pytest.fixture
def embedder():
    return HashingEmbedder()


@pytest.fixture
def vectors():
    return InMemoryVectorStore()


@pytest.fixture
def loaded(store, vectors, embedder):
    load(store, vectors, embedder)
    return store, vectors, embedder


def retriever(loaded, **kwargs) -> HybridRetriever:
    store, vectors, embedder = loaded
    kwargs.setdefault("strict", True)
    return HybridRetriever(store, vectors, embedder, **kwargs)


FED = SearchFilters.from_issue(issue(FEDERAL, CourtSystem.FEDERAL))
FLA = SearchFilters.from_issue(issue(FLORIDA, CourtSystem.FLORIDA))

# -- SearchFilters ------------------------------------------------------------------------


def test_court_sets_by_law_type_and_forum():
    fed = {"scotus", "ca11", "ca5", "flnd", "flmd", "flsd"}
    fl = {"fla", "fladistctapp"}
    assert SearchFilters.from_issue(issue(FEDERAL, CourtSystem.FEDERAL)).court_ids == fed
    assert SearchFilters.from_issue(issue(FEDERAL, CourtSystem.FLORIDA)).court_ids == fed
    assert SearchFilters.from_issue(issue(FLORIDA, CourtSystem.FLORIDA)).court_ids == fl
    # Erie: a federal forum applying Florida law also needs the federal courts.
    assert SearchFilters.from_issue(issue(FLORIDA, CourtSystem.FEDERAL)).court_ids == fl | fed
    assert SearchFilters.from_issue(issue(LawType.MIXED, CourtSystem.FLORIDA)).court_ids == fl | fed
    unknown = SearchFilters.from_issue(issue(LawType.UNKNOWN, CourtSystem.FLORIDA))
    assert unknown.court_ids == set(get_courts())


def test_court_set_is_always_inside_the_allowlist():
    for law in LawType:
        for system in CourtSystem:
            assert SearchFilters.from_issue(issue(law, system)).court_ids <= set(get_courts())
    with pytest.raises(ValueError, match="allowlist"):
        SearchFilters.of(courts=["ca9"])
    with pytest.raises(ValueError, match="allowlist"):
        SearchFilters(frozenset({"ca9"}))


def test_levels_and_systems_narrow_the_court_set():
    sup = SearchFilters.of(levels=[CourtLevel.SUPREME])
    assert sup.court_ids == {"scotus", "fla"}
    fed_trial = SearchFilters.of(systems=[CourtSystem.FEDERAL], levels=[CourtLevel.TRIAL])
    assert fed_trial.court_ids == {"flnd", "flmd", "flsd"}
    derived = SearchFilters.from_issue(
        issue(LawType.UNKNOWN, CourtSystem.FEDERAL), levels=[CourtLevel.SUPREME]
    )
    assert derived.court_ids == {"scotus", "fla"}


def test_issue_date_range_becomes_an_inclusive_int_range():
    f = SearchFilters.from_issue(
        issue(FLORIDA, CourtSystem.FLORIDA, date_range=(date(1990, 1, 1), date(1999, 12, 31)))
    )
    assert (f.date_from, f.date_to) == (19900101, 19991231)
    assert f.to_where() == {
        "court_id": {"$in": ["fla", "fladistctapp"]},
        "date_filed": {"$gte": 19900101, "$lte": 19991231},
    }
    assert date_int(date(2001, 2, 3)) == 20010203
    with pytest.raises(ValueError, match="date_from"):
        SearchFilters(frozenset({"fla"}), 20000101, 19990101)


def test_ca5_is_a_separate_cutoff_subquery():
    clauses = FED.where_clauses()
    assert len(clauses) == 2
    main, ca5 = clauses
    assert "ca5" not in main["court_id"]["$in"] and "date_filed" not in main
    assert ca5 == {"court_id": "ca5", "date_filed": {"$lt": 19811001}}
    with pytest.raises(ValueError, match="where_clauses"):
        FED.to_where()
    ranged = SearchFilters.of(
        courts=["ca5", "ca11"], date_range=(date(1970, 1, 1), date(2000, 1, 1))
    )
    assert ranged.where_clauses()[1]["date_filed"] == {
        "$gte": 19700101,
        "$lte": 20000101,
        "$lt": 19811001,
    }
    # A range wholly after the cutoff leaves no ca5 sub-query at all.
    late = SearchFilters.of(courts=["ca5", "ca11"], date_range=(date(1990, 1, 1), date(2000, 1, 1)))
    assert [c["court_id"] for c in late.where_clauses()] == [{"$in": ["ca11"]}]
    assert SearchFilters.of(courts=[]).where_clauses() == ()
    assert SearchFilters.of(
        courts=["ca5"], date_range=(date(1990, 1, 1), date(1991, 1, 1))
    ).is_empty


def _meta(court="ca11", filed=20010203, **extra):
    return {"court_id": court, "date_filed": filed, **extra}


def test_permits_enforces_courts_dates_and_cutoff():
    assert FED.permits(_meta("ca11"))
    assert not FED.permits(_meta("fla"))
    assert FED.permits(_meta("ca5", 19811001 - 1))
    assert not FED.permits(_meta("ca5", 19811001))
    assert not FED.permits(_meta("ca5", 19900102))
    ranged = SearchFilters.of(courts=["ca11"], date_range=(date(2000, 1, 1), date(2002, 1, 1)))
    assert ranged.permits(_meta(filed=20000101)) and ranged.permits(_meta(filed=20020101))
    assert not ranged.permits(_meta(filed=19991231))
    assert not ranged.permits(_meta(filed=20020102))
    # Nothing is permitted by default: missing or mistyped fields are violations.
    assert not FED.permits({"date_filed": 20010101})
    assert not FED.permits({"court_id": "ca11"})
    assert not FED.permits({"court_id": "ca11", "date_filed": "20010101"})
    assert not FED.permits({"court_id": "ca11", "date_filed": True})


def test_filters_are_immutable():
    with pytest.raises(AttributeError):
        FED.court_ids = frozenset()  # type: ignore[misc]


# -- §6.1 contract --------------------------------------------------------------------------


def test_contract_nearest_excluded_and_post_cutoff_ca5_are_absent(store, vectors, embedder):
    assert_contract(store, vectors, embedder)


def test_ca5_before_the_cutoff_is_retrievable_and_after_is_not(loaded):
    result = retriever(loaded).search([QUERY], SearchFilters.of(courts=["ca5"]), k=10)
    assert result.cluster_ids == [RELEVANT_CA5_OLD]


# -- filters are applied in BOTH legs -------------------------------------------------------


def test_both_legs_receive_and_obey_the_filters(loaded, monkeypatch):
    store, vectors, embedder = loaded
    seen: dict[str, list] = {"semantic": [], "lexical": []}
    real_query, real_search = vectors.query, store.search_chunks

    def spy_query(vector, k, where=None):
        hits = real_query(vector, k, where)
        seen["semantic"].append((where, hits))
        return hits

    def spy_search(query, **kwargs):
        hits = real_search(query, **kwargs)
        seen["lexical"].append((kwargs.get("where"), hits))
        return hits

    monkeypatch.setattr(vectors, "query", spy_query)
    monkeypatch.setattr(store, "search_chunks", spy_search)
    result = retriever(loaded).search([QUERY], FED, k=10)
    assert result.cluster_ids

    expected = list(FED.where_clauses())
    for leg in ("semantic", "lexical"):
        assert [w for w, _ in seen[leg]] == expected
        hits = [h for _, hs in seen[leg] for h in hs]
        assert hits
        clusters = {h.metadata["cluster_id"] if leg == "semantic" else h.cluster_id for h in hits}
        assert NEAREST_STATE not in clusters and CA5_AFTER_CUTOFF not in clusters
        assert clusters <= {RELEVANT_CA11, RELEVANT_CA5_OLD, UNRELATED}


def test_date_range_excludes_out_of_range_in_both_legs(loaded):
    docs_in_2005 = SearchFilters.of(date_range=(date(2005, 1, 1), date(2005, 12, 31)))
    result = retriever(loaded).search([QUERY], docs_in_2005, k=10)
    assert result.cluster_ids == [RELEVANT_CA11]
    for chunk in result.chunk_ids:
        assert chunk.startswith(f"{RELEVANT_CA11 * 10}:")
    # Lexical leg alone, then semantic leg alone, with the same where.
    store, vectors, embedder = loaded
    where = docs_in_2005.to_where()
    assert {h.cluster_id for h in store.search_chunks(QUERY, where=where)} == {RELEVANT_CA11}
    vec = embedder.embed_query(QUERY)
    assert {h.metadata["cluster_id"] for h in vectors.query(vec, 10, where)} == {RELEVANT_CA11}


def test_an_unknown_filter_field_raises_in_both_legs(loaded):
    store, vectors, embedder = loaded
    with pytest.raises(ValueError, match="unknown filter field"):
        vectors.query(embedder.embed_query(QUERY), 5, where={"jurisdiction": "FEDERAL"})
    with pytest.raises(ValueError, match="unknown filter field"):
        store.search_chunks(QUERY, where={"jurisdiction": "FEDERAL"})


def test_empty_scope_returns_nothing_and_touches_no_leg(loaded, monkeypatch):
    store, vectors, embedder = loaded

    def boom(*a, **k):
        raise AssertionError("a leg ran with an empty scope")

    monkeypatch.setattr(vectors, "query", boom)
    monkeypatch.setattr(store, "search_chunks", boom)
    r = retriever(loaded)
    assert r.search([QUERY], SearchFilters.of(courts=[]), k=5).cases == ()
    assert r.search([QUERY], FED, k=0).cases == ()
    assert r.search(["", "  "], FED, k=5).cases == ()


# -- RRF + aggregation ----------------------------------------------------------------------


def test_chunk_found_by_both_legs_outranks_single_leg_at_equal_rank():
    fused = rrf(
        [
            RankedList("semantic", ["a", "b"]),
            RankedList("lexical", ["c", "a"]),
        ]
    )
    # a: 1/61 + 1/62 (both legs); b/c: one leg at rank 2 / rank 1.
    assert [f.chunk_id for f in fused][0] == "a"
    by_id = {f.chunk_id: f for f in fused}
    assert by_id["a"].matched_by == "multiple"
    assert by_id["b"].matched_by == "semantic" and by_id["c"].matched_by == "lexical"
    assert by_id["a"].score == pytest.approx(1 / 61 + 1 / 62)
    equal = rrf([RankedList("semantic", ["x"]), RankedList("lexical", ["y", "x"])])
    assert equal[0].chunk_id == "x"  # rank 1 + rank 2 beats a lone rank 1


def test_rrf_across_multiple_queries_and_k():
    fused = rrf(
        [
            RankedList("semantic", ["a", "b"]),  # query 1
            RankedList("semantic", ["b", "c"]),  # query 2
        ],
        k=60,
    )
    assert [f.chunk_id for f in fused][0] == "b"
    assert fused[0].matched_by == "semantic"  # two queries, one leg: still just semantic
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert rrf([RankedList("lexical", ["a"])], k=1)[0].score == pytest.approx(0.5)
    with pytest.raises(ValueError):
        rrf([], k=0)
    # Duplicates inside one list count once.
    assert rrf([RankedList("lexical", ["a", "a"])])[0].score == pytest.approx(1 / 61)


def test_aggregate_dedups_by_case_and_caps_chunks():
    fused = rrf([RankedList("semantic", ["1:0", "1:1", "1:2", "1:3", "2:0"])])
    cluster_of = {"1:0": 1, "1:1": 1, "1:2": 1, "1:3": 1, "2:0": 2}
    cases = aggregate(fused, cluster_of)
    assert [c.cluster_id for c in cases] == [1, 2]
    assert [c.chunk_id for c in cases[0].chunks] == ["1:0", "1:1", "1:2"]  # best first, <=3
    scores = [c.score for c in cases[0].chunks]
    assert cases[0].score == pytest.approx(scores[0] + 0.5 * scores[1] + 0.25 * scores[2])
    assert aggregate(fused, cluster_of, limit=1)[0].cluster_id == 1
    assert [c.chunk_id for c in aggregate(fused, cluster_of, max_chunks=1)[0].chunks] == ["1:0"]
    with pytest.raises(ValueError):
        aggregate(fused, cluster_of, max_chunks=4)


def test_retriever_returns_one_hit_per_case_with_at_most_three_chunks(store, vectors, embedder):
    many = tuple(f"officer qualified immunity excessive force passage number {n}" for n in range(5))
    load(
        store,
        vectors,
        embedder,
        [
            Doc(7, "ca11", date(2005, 1, 1), many),
            Doc(8, "ca11", date(2006, 1, 1), ("qualified immunity officer",)),
        ],
    )
    result = retriever((store, vectors, embedder)).search([QUERY], FED, k=10)
    assert result.cluster_ids == sorted(set(result.cluster_ids), key=result.cluster_ids.index)
    big = next(c for c in result.cases if c.cluster_id == 7)
    assert len(big.chunks) == 3
    assert result.cases == tuple(sorted(result.cases, key=lambda c: -c.score))  # best first
    top = big.best_chunk
    stored = store.get_chunk(top.chunk_id)
    assert (top.char_start, top.char_end) == (stored.char_start, stored.char_end)
    assert not hasattr(top, "text")  # references only: raw, ungated text does not leave retrieval
    assert big.case.cluster_id == 7


def test_multi_query_fusion_dedups_queries_and_beats_single_query(loaded):
    r = retriever(loaded)
    both = r.search([QUERY, "commercial lease tenant rent", QUERY, "  "], FED, k=10)
    assert both.queries == (QUERY, "commercial lease tenant rent")
    assert UNRELATED in both.cluster_ids and RELEVANT_CA11 in both.cluster_ids
    single = r.search([QUERY], FED, k=10)
    assert both.audit.leg_hits["semantic"] > single.audit.leg_hits["semantic"]
    # Top-k truncates cases.
    assert len(r.search([QUERY], FED, k=1).cases) == 1


# -- matched_by -----------------------------------------------------------------------------


class StubVectors:
    store_id = "stub"

    def __init__(self, hits):
        self.hits = hits
        self.calls = 0

    def query(self, vector, k, where=None):
        self.calls += 1
        return list(self.hits)


def _vhit(chunk_id, **meta):
    base = {"court_id": "ca11", "date_filed": 20050601}
    base.update(meta)
    return VectorHit(chunk_id, 0.9, base)


def test_matched_by_semantic_lexical_and_multiple(store, embedder):
    docs = [
        Doc(11, "ca11", date(2005, 1, 1), ("zebra",)),  # lexical only
        Doc(12, "ca11", date(2005, 1, 1), ("giraffe",)),  # semantic only (stubbed)
        Doc(13, "ca11", date(2005, 1, 1), ("zebra giraffe",)),  # both
    ]
    load(store, InMemoryVectorStore(), embedder, docs)
    stub = StubVectors([_vhit("120:0"), _vhit("130:0")])
    result = HybridRetriever(store, stub, embedder, strict=True).search(["zebra"], FED, k=10)
    by_case = {c.cluster_id: c for c in result.cases}
    assert by_case[11].matched_by == "lexical"
    assert by_case[12].matched_by == "semantic"
    assert by_case[13].matched_by == "multiple"
    assert by_case[13].chunks[0].matched_by == "multiple"
    assert result.cluster_ids[0] == 13  # both legs beat either alone


# -- remote gate ----------------------------------------------------------------------------


def test_remote_leg_is_absent_when_gated_off(loaded):
    r = retriever(loaded)  # remote=None is the default
    assert r._remote is None
    result = r.search([QUERY], FED, k=10, terms=["qualified_immunity"])
    assert result.audit.remote_enabled is False
    assert result.audit.leg_hits["remote"] == 0
    assert all(ch.matched_by != "remote" for c in result.cases for ch in c.chunks)
    # The same call WITH a remote does call it, so the zero above is not vacuous.
    fake = FakeRemoteSearch(hits=[])
    retriever(loaded, remote=fake).search([QUERY], FED, k=10, terms=["qualified_immunity"])
    assert len(fake.calls) == 1


def test_remote_gate_off_makes_zero_remote_calls_even_with_a_remote_object_unused(loaded):
    fake = FakeRemoteSearch(hits=[RemoteHit(RELEVANT_CA11)])
    retriever(loaded).search([QUERY], FED, k=10, terms=["qualified_immunity"])
    assert fake.calls == []


def test_remote_hits_are_mapped_to_local_chunks_and_marked_remote(loaded):
    # UNRELATED is only reachable through the remote leg here.
    fake = FakeRemoteSearch(hits=[RemoteHit(UNRELATED, snippet="commercial lease")])
    r = retriever(loaded, remote=fake)
    result = r.search(["qualified immunity"], SearchFilters.of(courts=["ca11"]), k=10, terms=["x"])
    hit = next(c for c in result.cases if c.cluster_id == UNRELATED)
    assert hit.chunks[0].chunk_id == f"{UNRELATED * 10}:0"
    assert hit.matched_by in {"remote", "multiple"}
    assert result.audit.remote_enabled and result.audit.leg_hits["remote"] == 1


def test_remote_hits_are_refiltered_through_the_same_hard_filters(loaded):
    fake = FakeRemoteSearch(
        hits=[
            RemoteHit(NEAREST_STATE),  # out of jurisdiction
            RemoteHit(CA5_AFTER_CUTOFF),  # ca5 after the cutoff
            RemoteHit(999_999),  # not in our store
            RemoteHit(RELEVANT_CA11),
        ]
    )
    # strict=True must NOT raise: the remote is untrusted and expected to misbehave.
    result = retriever(loaded, remote=fake).search([QUERY], FED, k=10, terms=["x"])
    assert NEAREST_STATE not in result.cluster_ids
    assert CA5_AFTER_CUTOFF not in result.cluster_ids
    assert RELEVANT_CA11 in result.cluster_ids
    assert result.audit.excluded_by_remote_refilter == 2
    assert result.audit.unresolved == 1
    assert result.audit.excluded_by_assert == 0
    assert result.audit.leg_hits["remote"] == 1


def test_remote_only_ever_receives_vocabulary_terms_never_query_text(loaded):
    fake = FakeRemoteSearch()
    retriever(loaded, remote=fake).search(["secret client text"], FED, k=3, terms=["t1", "t2"])
    assert fake.calls == [(("t1", "t2"), FED)]
    none = FakeRemoteSearch()
    retriever(loaded, remote=none).search(["secret client text"], FED, k=3)  # no terms: no call
    assert none.calls == []


def test_remote_source_errors_degrade_to_local_results(loaded):
    class Broken:
        def search(self, terms, filters):
            raise BudgetExhausted("out of budget")

    result = retriever(loaded, remote=Broken()).search([QUERY], FED, k=10, terms=["x"])
    assert result.cluster_ids  # local legs still answered
    assert result.audit.remote_error == "BudgetExhausted"


# -- post-filter assert ---------------------------------------------------------------------


def test_assert_raises_in_strict_mode_when_a_leg_returns_a_violating_hit(loaded):
    store, _vectors, embedder = loaded
    stub = StubVectors([_vhit(f"{NEAREST_STATE * 10}:0", court_id="fla")])  # Florida chunk
    r = HybridRetriever(store, stub, embedder, strict=True)
    with pytest.raises(FilterViolation) as err:
        r.search([QUERY], FED, k=5)
    assert err.value.violations[0].chunk_id == f"{NEAREST_STATE * 10}:0"
    assert "not in scope" in err.value.violations[0].reason


def test_assert_drops_logs_and_counts_in_production_mode(loaded, caplog):
    store, _vectors, embedder = loaded
    stub = StubVectors([_vhit(f"{NEAREST_STATE * 10}:0"), _vhit(f"{RELEVANT_CA11 * 10}:0")])
    r = HybridRetriever(store, stub, embedder)  # strict defaults to False
    with caplog.at_level(logging.ERROR, logger="casescout.retrieval.retriever"):
        result = r.search([QUERY], FED, k=5)
    assert NEAREST_STATE not in result.cluster_ids
    assert RELEVANT_CA11 in result.cluster_ids
    assert result.audit.excluded_by_assert == 1
    assert result.audit.excluded[0].chunk_id == f"{NEAREST_STATE * 10}:0"
    assert any("violates the hard filters" in rec.message for rec in caplog.records)
    assert QUERY not in caplog.text  # no query or passage text in logs


def test_assert_catches_post_cutoff_ca5_even_if_a_leg_returns_it(loaded):
    store, _vectors, embedder = loaded
    stub = StubVectors([_vhit(f"{CA5_AFTER_CUTOFF * 10}:0", court_id="ca5", date_filed=19750101)])
    # The vector store LIES about the date; the store-derived metadata (1990) still convicts it.
    result = HybridRetriever(store, stub, embedder).search([QUERY], FED, k=5)
    assert CA5_AFTER_CUTOFF not in result.cluster_ids
    assert result.audit.excluded_by_assert == 1


def test_assert_catches_a_vector_store_that_reports_violating_metadata(loaded):
    store, _vectors, embedder = loaded
    # The chunk is fine in the store, but the vector leg reports out-of-range metadata.
    stub = StubVectors([_vhit(f"{RELEVANT_CA11 * 10}:0", date_filed=19700101)])
    ranged = SearchFilters.of(courts=["ca11"], date_range=(date(2000, 1, 1), date(2010, 1, 1)))
    with pytest.raises(FilterViolation, match="vector metadata"):
        HybridRetriever(store, stub, embedder, strict=True).search(["zzz"], ranged, k=5)


def test_stale_vectors_without_a_store_row_are_dropped_not_returned(loaded):
    store, _vectors, embedder = loaded
    stub = StubVectors([_vhit("424242:0")])
    result = HybridRetriever(store, stub, embedder, strict=True).search(["zzz"], FED, k=5)
    assert result.cases == () and result.audit.unresolved == 1


def test_a_clean_run_has_nothing_excluded(loaded):
    result = retriever(loaded).search([QUERY], FED, k=10)
    assert result.audit.excluded == () and result.audit.excluded_by_assert == 0
    assert result.audit.remote_enabled is False
    assert result.audit.filters["cutoffs"] == {"ca5": 19811001}
