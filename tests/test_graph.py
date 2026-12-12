from __future__ import annotations

import time

import pytest

from casescout.graph import (
    SOURCE_INBOUND,
    SOURCE_LOCAL,
    CitationGraph,
    build_inbound_edges,
    build_local_edges,
    extract_citation_keys,
    extract_cited_clusters,
)
from casescout.sources import BudgetExhausted, SourceError
from casescout.sources.models import OpinionCitedEdge
from casescout.store import ClusterEdge, Edge, MetadataStore
from graph_helpers import seed_corpus
from ingest_helpers import make_case, make_opinion, verified


@pytest.fixture
def store(tmp_path):
    with MetadataStore(tmp_path / "m.sqlite3") as s:
        seed_corpus(s)
        yield s


# -- extraction --------------------------------------------------------------------------------


def test_extract_normalizes_reporters_to_the_stored_spelling():
    text = (
        "A, 200 So.2d 300 (1970); B, 100 S.Ct. 5; C, 90 L.Ed.2d 1; D, 5 F. App'x 7; "
        "E, 10 F.Supp.2d 20; F, 347 U.S. 483, 495; Id. at 5; supra note 3."
    )
    assert extract_citation_keys(text) == {
        ("200", "So. 2d", "300"),
        ("100", "S. Ct.", "5"),
        ("90", "L. Ed. 2d", "1"),
        ("5", "F. App'x", "7"),
        ("10", "F. Supp. 2d", "20"),
        ("347", "U.S.", "483"),
    }


def test_extract_cited_clusters_resolves_held_cases_and_drops_the_rest(store):
    opinion = store.get_opinion(10)
    # cites 2 (So.2d) and 3 (U.S.); its own 100 F.3d 200 and the unknown 999 F.3d 1 are dropped.
    assert extract_cited_clusters(store, opinion) == {2, 3}
    assert extract_cited_clusters(store, store.get_opinion(20)) == {1, 3}
    assert extract_cited_clusters(store, store.get_opinion(30)) == set()


def test_self_citation_across_writings_of_one_case_is_excluded(store):
    sibling = make_opinion(42, 1, "See 100 F.3d 200 and 5 U.S. 7.")
    assert extract_cited_clusters(store, sibling) == {3}


def test_extract_ignores_text_without_citations(store):
    assert extract_cited_clusters(store, make_opinion(50, 1, "No citations here.")) == set()
    assert extract_cited_clusters(store, make_opinion(51, 1, "")) == set()


def _best_time(fn, runs=3):
    best = float("inf")
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


HOSTILE = [
    "Q" * 300_000,
    "\n\n" * 100_000,
    "v. " * 60_000,
    "1 F.3d " * 40_000,
    "(" * 100_000 + "1 U.S. 1",
    ("12 " + "So. " * 50) * 3000,
]


def test_hostile_inputs_stay_bounded():
    # Generous anti-hang ceiling only; the real guarantee is the scaling test below.
    for doc in HOSTILE:
        t0 = time.perf_counter()
        extract_citation_keys(doc)
        assert time.perf_counter() - t0 < 60.0


def test_extraction_scales_sub_quadratically():
    # 4x input must cost well under 16x (quadratic): assert < 8x on the min of a few runs.
    def doc(n: int) -> str:
        return "See Foo v. Bar, 100 F.3d 200, 205 (11th Cir. 1999); v. v. v. " * n

    extract_citation_keys(doc(10))  # warm eyecite's lazy tables
    small, big = doc(300), doc(1200)
    t_small = max(_best_time(lambda: extract_citation_keys(small)), 0.005)
    t_big = _best_time(lambda: extract_citation_keys(big))
    assert t_big / t_small < 8


def test_text_is_capped_before_parsing():
    from casescout.graph.extract import MAX_TEXT_CHARS

    text = "x" * MAX_TEXT_CHARS + " 100 F.3d 200"  # the citation sits past the cap
    assert extract_citation_keys(text) == set()


# -- build_local_edges -------------------------------------------------------------------------


def _cluster_edges(store):
    return [(e.citing_cluster_id, e.cited_cluster_id) for e in store.iter_edges()]


def test_build_local_edges_end_to_end_and_idempotent(store):
    report = build_local_edges(store)
    assert report.opinions_scanned == 5
    assert report.opinions_with_edges == 3  # opinions 10, 20, 41
    assert (report.edges_found, report.edges_added, report.edges_removed) == (5, 5, 0)
    assert _cluster_edges(store) == [(1, 2), (1, 3), (2, 1), (2, 3), (4, 1)]
    rows = store._conn.execute("SELECT DISTINCT source, depth FROM edges").fetchall()
    assert [(r["source"], r["depth"]) for r in rows] == [(SOURCE_LOCAL, None)]

    again = build_local_edges(store)
    assert (again.edges_found, again.edges_added, again.edges_removed) == (5, 0, 0)
    assert store.count_edges() == 5


def test_rebuild_drops_edges_the_text_no_longer_supports(store):
    build_local_edges(store)
    store.upsert_opinion(make_opinion(10, 1, "Now it only cites 5 U.S. 7."))
    report = build_local_edges(store)
    assert report.edges_removed == 1
    assert _cluster_edges(store) == [(1, 3), (2, 1), (2, 3), (4, 1)]


def test_cited_case_with_no_mapped_opinion_is_counted_not_stored(store):
    store.upsert_case(make_case(7, citations=[verified("1", "U.S.", "1", 7)]))  # no opinions
    store.upsert_opinion(make_opinion(71, 1, "Cites 1 U.S. 1."))
    report = build_local_edges(store)
    assert report.unmapped_cited == 1


# -- build_inbound_edges -----------------------------------------------------------------------


class FakeClient:
    def __init__(self, edges_by_cited, *, fail_after=None, error_for=None):
        self.edges_by_cited = edges_by_cited
        self.fail_after = fail_after
        self.error_for = error_for or set()
        self.calls: list[dict] = []

    def opinions_cited(self, *, citing_opinion=None, cited_opinion=None, max_pages=10):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise BudgetExhausted("day budget used up", window="day")
        self.calls.append({"cited": cited_opinion, "max_pages": max_pages})
        if cited_opinion in self.error_for:
            raise SourceError("boom")
        for citing, depth in self.edges_by_cited.get(cited_opinion, []):
            yield OpinionCitedEdge(
                citing_opinion=(
                    f"https://www.courtlistener.com/api/rest/v4/opinions/{citing}/"
                    if citing
                    else None
                ),
                cited_opinion=cited_opinion,
                depth=depth,
            )


def test_inbound_edges_map_to_held_clusters(store):
    client = FakeClient({30: [(10, 2), (20, 5), (9999, 1), (None, 1)]})
    report = build_inbound_edges(store, client, anchors=[3], cap=10)
    assert report.edges_found == 2 and report.edges_added == 2
    assert report.api_calls == 1 and not report.budget_exhausted
    assert client.calls == [{"cited": 30, "max_pages": 1}]
    assert _cluster_edges(store) == [(1, 3), (2, 3)]
    rows = store._conn.execute("SELECT depth, source FROM edges ORDER BY 1").fetchall()
    assert [(r["depth"], r["source"]) for r in rows] == [(2, SOURCE_INBOUND), (5, SOURCE_INBOUND)]
    # a re-run adds nothing
    assert build_inbound_edges(store, client, anchors=[3], cap=10).edges_added == 0


def test_inbound_cap_is_respected(store):
    client = FakeClient({})
    report = build_inbound_edges(store, client, anchors=[1, 2, 3, 4], cap=2)
    assert len(client.calls) == 2
    assert report.cap_reached and report.api_calls == 2


def test_inbound_budget_exhaustion_returns_a_partial_report(store):
    client = FakeClient({10: [(20, 1)], 20: [(10, 1)]}, fail_after=1)
    report = build_inbound_edges(store, client, anchors=[1, 2], cap=10)
    assert report.budget_exhausted
    assert report.edges_added == 1
    assert _cluster_edges(store) == [(2, 1)]


def test_inbound_source_error_is_recorded_and_the_run_continues(store):
    client = FakeClient({20: [(10, 1)]}, error_for={10})
    report = build_inbound_edges(store, client, anchors=[1, 2], cap=10)
    assert len(report.errors) == 1 and "opinion 10" in report.errors[0]
    assert _cluster_edges(store) == [(1, 2)]


def test_inbound_cap_must_be_positive(store):
    with pytest.raises(ValueError):
        build_inbound_edges(store, FakeClient({}), anchors=[1], cap=0)


# -- CitationGraph -----------------------------------------------------------------------------


def test_citation_graph_from_store(store, tmp_path):
    build_local_edges(store)
    graph = CitationGraph.from_store(store)
    assert graph.nodes() == [1, 2, 3, 4]
    assert sorted(graph.digraph.edges) == [(1, 2), (1, 3), (2, 1), (2, 3), (4, 1)]
    assert graph.cites(1) == [2, 3]
    assert graph.cited_by(1) == [2, 4]
    assert graph.cited_by(3) == [1, 2]
    assert (graph.in_degree(3), graph.out_degree(1), graph.in_degree(4)) == (2, 2, 0)
    assert 1 in graph and 99 not in graph and len(graph) == 4 and graph.edge_count == 5
    assert graph.cites(99) == [] and graph.cited_by(99) == [] and graph.in_degree(99) == 0
    assert list(tmp_path.glob("*.pickle")) == [] and list(tmp_path.glob("*.pkl")) == []


def test_graph_excludes_self_loops_and_non_held_clusters(store):
    store.map_opinion(900, 500)  # cluster 500 is not a stored case
    store.add_edges(
        [
            Edge(10, 900),  # to a non-held cluster
            Edge(900, 10),  # from a non-held cluster
            Edge(40, 41),  # self-loop between two writings of cluster 4
            Edge(10, 20),
        ]
    )
    graph = CitationGraph.from_store(store)
    assert 500 not in graph
    assert sorted(graph.digraph.edges) == [(1, 2)]
    assert graph.cites(4) == []
    # the store keeps the best-effort cluster view; only the graph restricts it to held cases
    assert ClusterEdge(1, 500) in list(store.iter_edges())


def test_graph_is_rebuilt_from_the_store_each_time(store):
    assert CitationGraph.from_store(store).edge_count == 0
    build_local_edges(store)
    assert CitationGraph.from_store(store).edge_count == 5


# -- imports -----------------------------------------------------------------------------------


def test_graph_import_is_light():
    import subprocess
    import sys

    code = (
        "import sys, casescout.graph;"
        "bad = {m for m in ('chromadb','sentence_transformers','torch','numpy','transformers')"
        " if m in sys.modules};"
        "assert not bad, bad;"
        "assert 'eyecite' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_eyecite_is_importable():
    import eyecite

    assert eyecite.get_citations("347 U.S. 483")


def test_windowing_keeps_citations_that_straddle_window_boundaries():
    from casescout.graph.extract import WINDOW_CHARS

    filler = "word " * (WINDOW_CHARS // 5 - 3)  # puts the citation right at the first cut
    text = filler + "see 100 F.3d 200 here. " + filler + "and 5 U.S. 7."
    assert extract_citation_keys(text) == {("100", "F.3d", "200"), ("5", "U.S.", "7")}


def test_a_citation_to_a_page_shared_by_two_held_cases_makes_no_edge(store):
    # Cluster 8 duplicates cluster 2's reporter citation: "200 So. 2d 300" is now ambiguous.
    store.upsert_case(
        make_case(8, opinion_ids=[80], citations=[verified("200", "So. 2d", "300", 8)])
    )
    store.upsert_opinion(make_opinion(80, 8, "A duplicate record."))
    assert extract_cited_clusters(store, store.get_opinion(10)) == {3}  # no guess at 2 or 8
    build_local_edges(store)
    assert _cluster_edges(store) == [(1, 3), (2, 1), (2, 3), (4, 1)]
    assert store.in_edges(2) == [] and store.in_edges(8) == []


def test_paid_edge_keeps_source_and_depth_after_a_local_rerun(store):
    build_inbound_edges(store, FakeClient({20: [(10, 4)]}), anchors=[2], cap=5)
    build_local_edges(store)  # opinion 10 also cites cluster 2 in its text
    row = store._conn.execute(
        "SELECT depth, source FROM edges WHERE citing_opinion_id = 10 AND cited_opinion_id = 20"
    ).fetchone()
    assert (row["depth"], row["source"]) == (4, SOURCE_INBOUND)
    build_local_edges(store)  # and a second time: still not pruned or downgraded
    row = store._conn.execute(
        "SELECT depth, source FROM edges WHERE citing_opinion_id = 10 AND cited_opinion_id = 20"
    ).fetchone()
    assert (row["depth"], row["source"]) == (4, SOURCE_INBOUND)


def test_budget_exhaustion_mid_opinion_counts_the_pages_already_fetched(store):
    class Partial:
        def opinions_cited(self, *, citing_opinion=None, cited_opinion=None, max_pages=10):
            for _ in range(20):  # one full page, then the budget runs out fetching the next
                yield OpinionCitedEdge(citing_opinion=10, cited_opinion=cited_opinion, depth=1)
            raise BudgetExhausted("day budget used up", window="day")

    report = build_inbound_edges(store, Partial(), anchors=[2], cap=10, max_pages_per_opinion=3)
    assert report.budget_exhausted
    assert report.api_calls == 1 and report.edges_added == 1


def test_anchor_without_mapped_opinions_is_reported(store):
    store.upsert_case(make_case(9, citations=[]))  # held, but no opinions mapped
    client = FakeClient({})
    report = build_inbound_edges(store, client, anchors=[9, 99, 3], cap=5)
    assert report.skipped_anchors == [9, 99]
    assert client.calls == [{"cited": 30, "max_pages": 1}]
    assert "2 anchor(s) skipped" in report.summary()


# -- window boundaries -------------------------------------------------------------------------


def test_windows_prefer_a_paragraph_break_near_the_limit():
    from casescout.graph.extract import PARAGRAPH_SLACK, WINDOW_CHARS, _windows

    cut = WINDOW_CHARS - PARAGRAPH_SLACK // 2
    text = "w " * (cut // 2) + "\n" + "w " * WINDOW_CHARS
    first = next(iter(_windows(text)))
    assert first.endswith("\n") and len(first) == cut + 1


@pytest.mark.parametrize("space", ["\t", "\r", "\xa0", "\u2003"])
def test_windows_break_at_any_whitespace_not_mid_token(space):
    from casescout.graph.extract import WINDOW_CHARS, _windows

    text = ("token" + space) * (WINDOW_CHARS // 3)
    pieces = list(_windows(text))
    assert len(pieces) > 1
    assert all(p.endswith(space) for p in pieces[:-1])
    assert all(p.startswith("token") for p in pieces)
