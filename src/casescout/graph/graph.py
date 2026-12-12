"""``CitationGraph``: a NetworkX view of the stored citation edges (ARCHITECTURE §5).

SQLite ``edges`` is the source of truth; this graph is rebuilt from it every time (no pickles).
Nodes are CLUSTER IDs (a cluster is the case, §2.2) for the cases in the store. An edge
``a -> b`` means case ``a`` cites case ``b``. Opinion-level rows are collapsed to clusters via
``opinion_map``; self-loops and edges to or from cases we do not hold are dropped, so every
degree here is a *local* authority signal. Expansion and good-law checks arrive in Step 8.
"""

from __future__ import annotations

from collections.abc import Iterator

import networkx as nx

from casescout.store import MetadataStore


class CitationGraph:
    def __init__(self, graph: nx.DiGraph | None = None) -> None:
        self._g: nx.DiGraph = graph if graph is not None else nx.DiGraph()

    @classmethod
    def from_store(cls, store: MetadataStore) -> CitationGraph:
        graph: nx.DiGraph = nx.DiGraph()
        graph.add_nodes_from(store.cluster_ids())
        for edge in store.iter_edges():  # already cluster-level, de-duplicated, loop-free
            if edge.citing_cluster_id in graph and edge.cited_cluster_id in graph:
                graph.add_edge(edge.citing_cluster_id, edge.cited_cluster_id)
        return cls(graph)

    # -- queries ---------------------------------------------------------------------------

    @property
    def digraph(self) -> nx.DiGraph:
        """The underlying graph (read-only by convention; Step 8 builds on it)."""
        return self._g

    def __contains__(self, cluster_id: object) -> bool:
        return cluster_id in self._g

    def __len__(self) -> int:
        return self._g.number_of_nodes()

    def nodes(self) -> list[int]:
        return sorted(self._g.nodes)

    def edges(self) -> Iterator[tuple[int, int]]:
        """``(citing, cited)`` cluster pairs, sorted."""
        yield from sorted(self._g.edges)

    @property
    def edge_count(self) -> int:
        return self._g.number_of_edges()

    def cites(self, cluster_id: int) -> list[int]:
        """Cases this case cites (that we hold), sorted. Empty for an unknown cluster."""
        return sorted(self._g.successors(cluster_id)) if cluster_id in self._g else []

    def cited_by(self, cluster_id: int) -> list[int]:
        """Cases we hold that cite this case, sorted. Empty for an unknown cluster."""
        return sorted(self._g.predecessors(cluster_id)) if cluster_id in self._g else []

    def in_degree(self, cluster_id: int) -> int:
        """How many held cases cite this one: the local authority signal."""
        return int(self._g.in_degree(cluster_id)) if cluster_id in self._g else 0

    def out_degree(self, cluster_id: int) -> int:
        return int(self._g.out_degree(cluster_id)) if cluster_id in self._g else 0
