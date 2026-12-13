"""Fetch ONE cluster by id and store it like an ingested case (Step 13).

The agent finds, through Citation Lookup, a case that the corpus does not hold. To list it (store
metadata only, §8.2) it must be a real stored case: this does what the ingest pipeline does for one
cluster (``/clusters/`` + ``/opinions/`` -> text -> attribution -> chunks -> embeddings -> store),
using the same helpers. It runs at query time, so every CourtListener request is gated by a
``charge`` callback the caller ties to its per-request budget.

COURT. A ``/clusters/`` record does not say which court decided the case, and the allowlisted routes
(§10.1) cannot look it up (that needs the docket). The caller therefore supplies ``court_resolver``;
it returns the CourtListener court id or ``None``. With ``None`` the cluster is NOT stored (fail
closed: a case whose court is unknown cannot be checked against the scope filters or ranked).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Protocol

from casescout.domain import Case, Opinion
from casescout.ingest.attribution import attributable_spans
from casescout.ingest.chunking import chunk_opinion
from casescout.ingest.mapping import case_from_cluster, scope_problem
from casescout.ingest.pipeline import EMBED_BATCH, MAX_OPINIONS_PER_CLUSTER
from casescout.ingest.text import html_to_text
from casescout.sources.errors import NotFound
from casescout.sources.models import Cluster
from casescout.sources.models import Opinion as OpinionDTO
from casescout.store import Embedder, MetadataStore, VectorStore, chunk_metadata

log = logging.getLogger("casescout.ingest")

CourtResolver = Callable[[Cluster], str | None]


class ClusterSource(Protocol):
    """The slice of ``CourtListenerClient`` used here (tests pass a fake)."""

    def get_cluster(self, cluster_id: int) -> Cluster: ...

    def get_opinion(self, opinion_id: int) -> OpinionDTO: ...


def fetch_and_store_cluster(
    client: ClusterSource,
    store: MetadataStore,
    embedder: Embedder,
    vectors: VectorStore,
    cluster_id: int,
    *,
    court_resolver: CourtResolver,
    charge: Callable[[], bool],
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Case | None:
    """The stored ``Case``, or ``None`` (budget spent, not found, court unknown/out of scope, no
    usable text). Source errors other than ``NotFound`` propagate to the caller."""
    if not charge():
        return None
    try:
        cluster = client.get_cluster(cluster_id)
    except NotFound:
        return None
    court_id = court_resolver(cluster)
    if court_id is None or scope_problem(court_id, cluster.date_filed):
        return None
    opinions: list[Opinion] = []
    for opinion_id in list(dict.fromkeys(cluster.sub_opinion_ids))[:MAX_OPINIONS_PER_CLUSTER]:
        if not charge():
            break  # budget spent: keep the writings fetched so far
        try:
            dto = client.get_opinion(opinion_id)
        except NotFound:
            continue
        if dto.cluster_id is not None and dto.cluster_id != cluster.id:
            raise ValueError(f"opinion {opinion_id} belongs to cluster {dto.cluster_id}")
        text = html_to_text(dto.html_with_citations or "")
        if not text:
            continue
        type_code = dto.type.value if dto.type is not None else "unrecognized"
        opinions.append(
            Opinion(
                opinion_id=opinion_id,
                cluster_id=cluster.id,
                type=type_code,
                text=text,
                attributable_spans=attributable_spans(type_code, text),
            )
        )
    if not opinions:
        return None
    try:
        case = case_from_cluster(
            cluster,
            court_id=court_id,
            opinion_ids=[o.opinion_id for o in opinions],
            fetched_at=clock(),
        )
    except ValueError as exc:
        log.info("cluster %s not stored: %s", cluster_id, exc)
        return None
    chunks_by_opinion = [
        chunk_opinion(o.opinion_id, o.cluster_id, o.text, o.attributable_spans) for o in opinions
    ]
    flat = [(o, c) for o, chunks in zip(opinions, chunks_by_opinion, strict=True) for c in chunks]
    vectors_out: list[list[float]] = []
    for start in range(0, len(flat), EMBED_BATCH):
        batch = [c.text for _o, c in flat[start : start + EMBED_BATCH]]
        embedded = embedder.embed_documents(batch)
        if len(embedded) != len(batch):
            raise RuntimeError("embedder returned the wrong number of vectors")
        vectors_out.extend(embedded)
    with store.transaction():
        store.upsert_case(case)
        for opinion, chunks in zip(opinions, chunks_by_opinion, strict=True):
            store.upsert_opinion(opinion)
            store.upsert_chunks(opinion.opinion_id, chunks)
        store.prune_opinions(case.cluster_id, [o.opinion_id for o in opinions])
    vectors.delete_cluster(case.cluster_id)
    if flat:
        vectors.add(
            ids=[c.chunk_id for _o, c in flat],
            vectors=vectors_out,
            metadatas=[chunk_metadata(case, o, c) for o, c in flat],
            documents=[c.text for _o, c in flat],
        )
    return case
