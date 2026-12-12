"""Build citation edges into the store (ARCHITECTURE §2.1, §5).

* ``build_local_edges``: FREE. Parses every stored opinion with eyecite and persists edges to the
  cases we hold (``source="eyecite-local"``). Idempotent; a re-run adds nothing and drops edges the
  text no longer supports.
* ``build_inbound_edges``: PAID, explicit. For anchor cases asks CourtListener ``opinions-cited``
  who cites them, keeps the citers we hold (``source="opinions-cited"``). Budget-aware.

Neither runs automatically; the composition root (``__main__``) or a caller decides.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Protocol

from casescout.graph.extract import extract_cited_clusters
from casescout.sources import BudgetExhausted, SourceError
from casescout.sources.models import OpinionCitedEdge
from casescout.store import Edge, MetadataStore

logger = logging.getLogger("casescout.graph.builder")

SOURCE_LOCAL = "eyecite-local"
SOURCE_INBOUND = "opinions-cited"
PAGE_SIZE = 20  # opinions-cited rows per API page


class OpinionsCitedSource(Protocol):
    """The slice of ``CourtListenerClient`` that inbound enrichment needs."""

    def opinions_cited(
        self,
        *,
        citing_opinion: int | None = None,
        cited_opinion: int | None = None,
        max_pages: int = 10,
    ) -> Iterator[OpinionCitedEdge]: ...


@dataclass(slots=True)
class EdgeBuildReport:
    opinions_scanned: int = 0
    opinions_with_edges: int = 0
    edges_found: int = 0  # cluster→cluster edges extracted / returned this run
    edges_added: int = 0  # of those, new opinion-level rows
    edges_removed: int = 0  # stale local rows dropped
    unmapped_cited: int = 0  # cited cluster has no mapped opinion ID, so no row can be stored
    api_calls: int = 0  # estimated pages requested (inbound only)
    skipped_anchors: list[int] = field(default_factory=list)  # anchors with no mapped opinions
    budget_exhausted: bool = False
    cap_reached: bool = False
    errors: list[str] = field(default_factory=list)

    def summary(self) -> str:
        text = (
            f"scanned {self.opinions_scanned} opinion(s); {self.opinions_with_edges} with edges; "
            f"{self.edges_found} edge(s) found, {self.edges_added} new, "
            f"{self.edges_removed} stale removed"
        )
        if self.unmapped_cited:
            text += f"; {self.unmapped_cited} skipped (cited case has no opinion mapped)"
        if self.skipped_anchors:
            text += f"; {len(self.skipped_anchors)} anchor(s) skipped (no opinions mapped)"
        if self.api_calls:
            text += f"; ~{self.api_calls} API call(s)"
        return text


def build_local_edges(store: MetadataStore) -> EdgeBuildReport:
    """Extract edges among stored cases from opinion text. No network, idempotent, resumable."""
    report = EdgeBuildReport()
    for opinion_id in store.opinion_ids():
        opinion = store.get_opinion(opinion_id)
        if opinion is None:  # deleted while we iterated
            continue
        report.opinions_scanned += 1
        cited_clusters = extract_cited_clusters(store, opinion)
        edges: list[Edge] = []
        for cluster_id in sorted(cited_clusters):
            target = store.primary_opinion_id(cluster_id)
            if target is None:
                report.unmapped_cited += 1
                continue
            edges.append(Edge(opinion_id, target, depth=None, source=SOURCE_LOCAL))
        with store.transaction():
            report.edges_removed += store.prune_edges(
                opinion_id, SOURCE_LOCAL, (e.cited_opinion_id for e in edges)
            )
            report.edges_added += store.add_edges(edges)
        if edges:
            report.opinions_with_edges += 1
            report.edges_found += len(edges)
    return report


def build_inbound_edges(
    store: MetadataStore,
    client: OpinionsCitedSource,
    *,
    anchors: Iterable[int],
    cap: int,
    max_pages_per_opinion: int = 1,
) -> EdgeBuildReport:
    """Paid enrichment: who cites each anchor case's opinions, restricted to cases we hold.

    ``cap`` bounds the total API pages requested (one page = up to 20 edges; the count is an
    estimate from the rows returned). A ``BudgetExhausted`` stops the run with a partial report.
    Citers that are not in our corpus are dropped (the local graph only holds stored cases).
    """
    if cap < 1:
        raise ValueError("cap must be at least 1")
    report = EdgeBuildReport()
    for cluster_id in anchors:
        opinion_ids = store.opinion_ids_for_cluster(cluster_id)
        if not opinion_ids:
            report.skipped_anchors.append(cluster_id)
            continue
        for cited_opinion in opinion_ids:
            remaining = cap - report.api_calls
            if remaining <= 0:
                report.cap_reached = True
                return report
            report.opinions_scanned += 1
            found: list[Edge] = []
            returned = 0
            try:
                for row in client.opinions_cited(
                    cited_opinion=cited_opinion,
                    max_pages=max(1, min(max_pages_per_opinion, remaining)),
                ):
                    returned += 1
                    citing = row.citing_opinion_id
                    if citing is None or store.cluster_for_opinion(citing) is None:
                        continue  # citer not in our corpus
                    found.append(Edge(citing, cited_opinion, row.depth, SOURCE_INBOUND))
            except BudgetExhausted:
                report.budget_exhausted = True
                report.api_calls += -(-returned // PAGE_SIZE)  # pages already fetched
                _save(store, found, report)
                return report
            except SourceError as exc:
                report.errors.append(f"opinion {cited_opinion}: {exc}")
                logger.warning("opinions-cited failed for %s: %s", cited_opinion, exc)
            report.api_calls += max(1, -(-returned // PAGE_SIZE))
            _save(store, found, report)
    return report


def _save(store: MetadataStore, edges: list[Edge], report: EdgeBuildReport) -> None:
    if not edges:
        return
    report.opinions_with_edges += 1
    report.edges_found += len(edges)
    report.edges_added += store.add_edges(edges)
