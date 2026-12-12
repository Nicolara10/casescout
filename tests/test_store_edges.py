from __future__ import annotations

import pytest

from casescout.domain import Citation, CitationStatus
from casescout.store import ClusterEdge, Edge, MetadataStore
from ingest_helpers import make_case, verified


@pytest.fixture
def store(tmp_path):
    with MetadataStore(tmp_path / "m.sqlite3") as s:
        for cid in (1, 2, 3):
            s.upsert_case(make_case(cid, opinion_ids=[cid * 10, cid * 10 + 1]))
        yield s


def _rows(store):
    return store._conn.execute("SELECT * FROM edges ORDER BY 1, 2").fetchall()


def test_add_edges_is_idempotent_and_fills_cluster_ids(store):
    assert store.add_edges([Edge(10, 20, source="eyecite-local")]) == 1
    assert store.add_edges([Edge(10, 20, source="eyecite-local")]) == 0
    (row,) = _rows(store)
    assert (row["citing_cluster_id"], row["cited_cluster_id"]) == (1, 2)
    assert (row["depth"], row["source"]) == (None, "eyecite-local")
    assert store.count_edges() == 1


def test_unknown_opinions_stay_null_until_resolved(store):
    store.add_edges([Edge(10, 900), Edge(901, 20)])
    assert [(r["citing_cluster_id"], r["cited_cluster_id"]) for r in _rows(store)] == [
        (1, None),
        (None, 2),
    ]
    assert list(store.iter_edges()) == []  # unresolved ends are not cluster edges yet
    store.map_opinion(900, 3)
    store.map_opinion(901, 3)
    assert store.resolve_edge_clusters() == 2
    assert store.resolve_edge_clusters() == 0
    assert list(store.iter_edges()) == [ClusterEdge(1, 3), ClusterEdge(3, 2)]


def test_paid_row_upgrades_depth_and_source_but_local_does_not_downgrade(store):
    store.add_edges([Edge(10, 20, source="eyecite-local")])
    store.add_edges([Edge(10, 20, depth=3, source="opinions-cited")])
    store.add_edges([Edge(10, 20, source="eyecite-local")])
    (row,) = _rows(store)
    assert (row["depth"], row["source"]) == (3, "opinions-cited")


def test_cluster_queries_collapse_opinions_and_drop_self_loops(store):
    store.add_edges(
        [
            Edge(10, 20),  # 1 -> 2
            Edge(11, 21),  # 1 -> 2 again via other writings: collapses
            Edge(11, 30),  # 1 -> 3
            Edge(20, 10),  # 2 -> 1
            Edge(10, 11),  # 1 -> 1 self-loop (two writings of one case)
            Edge(30, 30),
        ]
    )
    assert store.out_edges(1) == [ClusterEdge(1, 2), ClusterEdge(1, 3)]
    assert store.in_edges(2) == [ClusterEdge(1, 2)]
    assert store.in_edges(1) == [ClusterEdge(2, 1)]
    assert store.in_degree(2) == 1 and store.in_degree(3) == 1 and store.in_degree(1) == 1
    assert store.out_edges(3) == [] and store.in_degree(999) == 0
    assert list(store.iter_edges()) == [ClusterEdge(1, 2), ClusterEdge(1, 3), ClusterEdge(2, 1)]


def test_opinion_map_beats_a_stale_stored_cluster_id(store):
    store.add_edges([Edge(10, 20)])
    store.map_opinion(20, 3)  # the opinion moved cluster after the edge was stored
    assert list(store.iter_edges()) == [ClusterEdge(1, 3)]


def test_prune_edges_only_touches_one_opinion_and_source(store):
    store.add_edges([Edge(10, 20, source="a"), Edge(10, 30, source="a"), Edge(10, 21, source="b")])
    store.add_edges([Edge(11, 20, source="a")])
    assert store.prune_edges(10, "a", [20]) == 1
    assert [(r[0], r[1]) for r in _rows(store)] == [(10, 20), (10, 21), (11, 20)]
    assert store.prune_edges(10, "a", []) == 1


def test_cluster_by_citation_reverse_lookup(tmp_path):
    with MetadataStore(tmp_path / "c.sqlite3") as s:
        s.upsert_case(make_case(1, citations=[verified("347", "U.S.", "483", 1)]))
        s.upsert_case(
            make_case(
                2,
                citations=[
                    Citation(
                        volume="45", reporter="So. 2d", page="100", status=CitationStatus.UNCHECKED
                    )
                ],
            )
        )
        assert s.cluster_by_citation("347", "U.S.", "483") == 1
        assert s.cluster_by_citation("45", "So. 2d", "100") == 2
        assert s.cluster_by_citation("45", "So.2d", "100") == 2  # space-insensitive fallback
        assert s.cluster_by_citation("45", "So. 2d", "101") is None
        assert s.cluster_by_citation("347", "F.3d", "483") is None
        assert s.cluster_ids() == [1, 2]


def test_cluster_by_citation_is_none_when_several_held_cases_share_the_page(tmp_path):
    with MetadataStore(tmp_path / "c.sqlite3") as s:
        shared = ("1", "F.3d", "2")
        s.upsert_case(make_case(5, citations=[verified(*shared, 5)]))
        assert s.cluster_by_citation(*shared) == 5
        s.upsert_case(make_case(3, citations=[verified(*shared, 3)]))  # e.g. a table affirmance
        assert s.cluster_by_citation(*shared) is None  # ambiguous: no guess
        # ambiguity is also detected through the space-insensitive fallback
        s.upsert_case(make_case(6, citations=[verified("9", "So. 2d", "9", 6)]))
        s.upsert_case(make_case(7, citations=[verified("9", "So. 2d", "9", 7)]))
        assert s.cluster_by_citation("9", "So.2d", "9") is None


def test_opinion_map_beats_a_stale_stored_citing_cluster(store):
    store.add_edges([Edge(10, 20)])
    store.map_opinion(10, 3)
    assert list(store.iter_edges()) == [ClusterEdge(3, 2)]


def test_opinion_helpers(store):
    assert store.opinion_ids_for_cluster(2) == [20, 21]
    assert store.primary_opinion_id(2) == 20
    assert store.primary_opinion_id(99) is None
