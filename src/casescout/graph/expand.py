"""Graph expansion: from seed cases to their leading authorities (ARCHITECTURE §12, agent loop).

Method. Edges in ``CitationGraph`` run ``citing -> cited``. We run **personalized PageRank**
(damping 0.85; a small pure-Python power iteration over the networkx DiGraph) with the restart distribution spread evenly over the seed clusters, so
rank flows from the seeds along the cites edges and pools on the cases the seeds (directly and
transitively) lean on: the leading authorities. Only cases *reachable from a seed* are candidates,
because those are the authorities the seeds "point toward"; unreachable cases carry no rank.

Fallback. If PageRank cannot be used (no seed is in the graph, the power iteration fails to
converge, or the scores are not finite/positive), candidates are ranked by **local in-degree**
(how many held cases cite them) instead. The result is still limited to cases reachable from the
seeds, so a seed with no outgoing edges yields no authorities (never an arbitrary global list).

Filter compliance. Every returned cluster is looked up in the store and must satisfy
``SearchFilters.permits`` (any ``FilterPredicate``) (in-scope court, date range, the ca5 pre-1981 cutoff) on the same
``court_id`` / ``date_filed`` metadata the retrieval legs use. A cluster with no stored case, or
one the filters reject, is skipped *before* the cap, so the cap applies to compliant cases only.

Ordering is deterministic: score descending, ties broken by ascending cluster id. Seeds are never
returned. Binding status and score reranking are Step 11, not here.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any, Protocol

import networkx as nx

from casescout.graph.graph import CitationGraph
from casescout.store import MetadataStore


class FilterPredicate(Protocol):
    """What ``expand`` needs from ``retrieval.SearchFilters`` (structural: ``graph`` may not import
    ``retrieval``, §3). ``permits`` takes the ``court_id`` / ``date_filed`` (YYYYMMDD int) metadata.
    """

    def permits(self, metadata: Mapping[str, Any]) -> bool: ...


DAMPING = 0.85
MAX_ITERATIONS = 200
TOLERANCE = 1.0e-10  # total (L1) change per iteration
DEFAULT_K = 10


def expand(
    graph: CitationGraph,
    store: MetadataStore,
    seeds: Iterable[int],
    filters: FilterPredicate,
    k: int = DEFAULT_K,
) -> list[int]:
    """Up to ``k`` filter-compliant leading-authority cluster ids for ``seeds`` (best first)."""
    if k <= 0:
        return []
    all_seeds = set(seeds)  # a generator is consumed once: materialize before use
    seed_set = {s for s in all_seeds if s in graph}
    digraph = graph.digraph
    reachable: set[int] = set()
    for seed in seed_set:
        reachable |= nx.descendants(digraph, seed)
    candidates = reachable - all_seeds
    if not candidates:
        return []

    # Rank mass only ever reaches seeds and their descendants, so iterating that subgraph gives the
    # same scores as the whole graph at a fraction of the cost.
    scores = _personalized_pagerank(digraph.subgraph(reachable | seed_set), seed_set)
    if scores is None:
        scores = {c: float(graph.in_degree(c)) for c in candidates}
    ranked = sorted(candidates, key=lambda c: (-scores.get(c, 0.0), c))

    out: list[int] = []
    for cluster_id in ranked:
        if _permitted(store, filters, cluster_id):
            out.append(cluster_id)
            if len(out) >= k:
                break
    return out


class PageRankDidNotConverge(RuntimeError):
    """Power iteration hit the iteration cap (the caller falls back to in-degree)."""


def _personalized_pagerank(digraph: nx.DiGraph, seeds: set[int]) -> dict[int, float] | None:
    """PageRank restarted at ``seeds``; ``None`` when degenerate (the caller falls back).

    A dependency-free power iteration (``nx.pagerank`` needs numpy/scipy, which are ML-extra
    dependencies this package must not import). Rank held by a case that cites nothing (dangling)
    restarts at the seeds, like the teleport step.
    """
    if not seeds or digraph.number_of_edges() == 0:
        return None
    try:
        return _power_iteration(digraph, seeds)
    except PageRankDidNotConverge:
        return None


def _power_iteration(digraph: nx.DiGraph, seeds: set[int]) -> dict[int, float]:
    restart = {n: (1.0 / len(seeds) if n in seeds else 0.0) for n in digraph}
    rank = dict(restart)
    out_degree = {n: digraph.out_degree(n) for n in digraph}
    for _ in range(MAX_ITERATIONS):
        dangling = sum(rank[n] for n in digraph if out_degree[n] == 0)
        nxt = {n: (1.0 - DAMPING + DAMPING * dangling) * restart[n] for n in digraph}
        for node, deg in out_degree.items():
            if deg:
                share = DAMPING * rank[node] / deg
                for succ in digraph.successors(node):
                    nxt[succ] += share
        delta = sum(abs(nxt[n] - rank[n]) for n in digraph)
        rank = nxt
        if delta < TOLERANCE:
            if not all(math.isfinite(v) for v in rank.values()) or sum(rank.values()) <= 0:
                raise PageRankDidNotConverge("degenerate scores")
            return rank
    raise PageRankDidNotConverge(f"no convergence in {MAX_ITERATIONS} iterations")


def _permitted(store: MetadataStore, filters: FilterPredicate, cluster_id: int) -> bool:
    case = store.get_case(cluster_id)
    if case is None:
        return False
    d = case.date_filed
    return filters.permits(
        {"court_id": case.court_id, "date_filed": d.year * 10000 + d.month * 100 + d.day}
    )
