"""The ingest pipeline: seed -> search -> queue -> fetch -> normalize -> attribute -> chunk ->
embed -> store (ARCHITECTURE §2, §2.1). Offline, budgeted, and resumable.

Resumability: every cluster a search returns is written to ``ingest_queue`` (with its search hit
as payload) before any opinion is fetched. A run first drains work left over from earlier runs
(pending, retryable errors, clusters done under a different embedder), so an interrupted run
continues without new searches. A cluster is marked ``done`` only after its rows are committed
and its vectors written; if anything fails before that, the next run redoes it from the HTTP cache
(upserts and ``VectorStore.delete_cluster`` make the redo idempotent).

Budget: the client carries the ``ApiBudget`` at INGEST priority. ``BudgetExhausted`` stops the run
gracefully with a partial ``IngestReport``; nothing from the interrupted cluster is stored.

This module does not import ``casescout.config`` (only ``ingest.__main__`` does).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Final, Protocol

from casescout.domain import ATTRIBUTION_VERSION, Completeness, Opinion
from casescout.ingest.attribution import Writing, attribute_writings
from casescout.ingest.chunking import chunk_opinion
from casescout.ingest.mapping import caption_district, case_from_hit, scope_problem
from casescout.ingest.seeds import QueryPlan, Seed, plan_queries
from casescout.ingest.text import html_to_text
from casescout.sources import (
    BudgetExhausted,
    IngestCapability,
    InvalidTokenError,
    MissingTokenError,
    NotFound,
    RemoteQuery,
    SourceError,
)
from casescout.sources.models import Opinion as OpinionDTO
from casescout.sources.models import SearchHit, SearchPage
from casescout.store import (
    Embedder,
    MetadataStore,
    VectorStore,
    chunk_metadata,
)
from casescout.store.metadata import QueueItem

logger = logging.getLogger("casescout.ingest")

MAX_OPINIONS_PER_CLUSTER: Final = 10
MAX_REPORTED_ERRORS: Final = 50
EMBED_BATCH: Final = 64


class CourtListenerLike(Protocol):
    """The slice of ``CourtListenerClient`` that ingest uses (tests pass a fake)."""

    def search_pages(self, q: RemoteQuery, *, max_pages: int = 1) -> Iterator[SearchPage]: ...

    def get_opinion(self, opinion_id: int) -> OpinionDTO: ...


@dataclass
class IngestReport:
    queries: int = 0  # search queries started
    enqueued: int = 0  # new clusters added to the queue
    clusters: int = 0  # clusters fully ingested this run
    opinions: int = 0
    chunks: int = 0
    embedded: int = 0  # chunk vectors written
    skipped: int = 0  # clusters/hits out of scope or without usable text
    resumed: int = 0  # clusters finished this run that were queued by an earlier run
    budget_exhausted: bool = False
    limit_reached: bool = False
    errors: list[str] = field(default_factory=list)

    def error(self, message: str) -> None:
        logger.warning("ingest: %s", message)
        if len(self.errors) < MAX_REPORTED_ERRORS:
            self.errors.append(message)

    def summary(self) -> str:
        parts = [
            f"queries={self.queries}",
            f"enqueued={self.enqueued}",
            f"clusters={self.clusters}",
            f"opinions={self.opinions}",
            f"chunks={self.chunks}",
            f"embedded={self.embedded}",
            f"skipped={self.skipped}",
            f"errors={len(self.errors)}",
            f"budget_exhausted={self.budget_exhausted}",
        ]
        return " ".join(parts)


class _Stop(Exception):
    """Internal: unwind the run (budget exhausted or limit reached)."""


class _Ingestor:
    def __init__(
        self,
        client: CourtListenerLike,
        store: MetadataStore,
        embedder: Embedder,
        vectors: VectorStore,
        capability: IngestCapability,
        limit: int | None,
        clock: Callable[[], datetime],
        reembed: bool = False,
    ) -> None:
        self.reembed = reembed
        self.client = client
        self.store = store
        self.embedder = embedder
        self.vectors = vectors
        self.capability = capability
        self.limit = limit
        self.clock = clock
        self.report = IngestReport()
        # Done means "ingested for this model INTO this vector store". A process-local in-memory
        # store has a fresh id each time, so its runs never make a later chroma run skip clusters.
        self.marker = f"{embedder.model_name}@{vectors.store_id}"
        self._attempted: set[int] = set()
        self._new: set[int] = set()  # queued by this run (the rest is resumed work)
        self._out_of_scope: set[int] = set()  # clusters counted as skipped at search time

    # -- run loop --------------------------------------------------------------------------

    def run(self, seeds: Sequence[Seed]) -> IngestReport:
        if self.reembed:
            cleared = self.store.clear_done(self.marker)
            logger.info("reembed: %d cluster(s) queued again for %s", cleared, self.marker)
        try:
            self._drain()  # leftovers from earlier runs first: no new API calls needed
            for seed in seeds:
                for plan in plan_queries(seed):
                    self._search(plan)
                    self._drain()
        except _Stop:
            pass
        return self.report

    def _search(self, plan: QueryPlan) -> None:
        query = RemoteQuery.from_operator_seed(
            self.capability,
            plan.seed.query,
            plan.courts,
            (None, plan.filed_before),
        )
        self.report.queries += 1
        try:
            for page in self.client.search_pages(query, max_pages=plan.seed.max_pages):
                for hit in page.results:
                    self._enqueue(hit, plan.seed.key)
        except BudgetExhausted as exc:
            self._budget_stop(exc)
        except (MissingTokenError, InvalidTokenError):
            raise  # a configuration error, not something to skip past
        except SourceError as exc:
            self.report.error(f"search failed for seed {plan.seed.key!r}: {exc}")

    def _enqueue(self, hit: SearchHit, seed_key: str) -> None:
        problem = scope_problem(hit.court_id, hit.date_filed)
        if problem:
            if hit.cluster_id not in self._out_of_scope:
                self._out_of_scope.add(hit.cluster_id)
                self.report.skipped += 1
                logger.info("skip cluster %s: %s", hit.cluster_id, problem)
            return
        payload = hit.model_dump_json(by_alias=True)
        if self.store.enqueue(hit.cluster_id, payload, seed_key):
            self.report.enqueued += 1
            self._new.add(hit.cluster_id)

    def _drain(self) -> None:
        while True:
            todo = [
                item
                for item in self.store.claimable(self.marker)
                if item.cluster_id not in self._attempted
            ]
            if not todo:
                return
            for item in todo:
                if self.limit is not None and self.report.clusters >= self.limit:
                    self.report.limit_reached = True
                    raise _Stop
                self._attempted.add(item.cluster_id)
                self._process(item)

    def _budget_stop(self, exc: BudgetExhausted) -> None:
        self.report.budget_exhausted = True
        logger.info("ingest budget exhausted (%s); stopping with a partial report", exc)
        raise _Stop

    # -- one cluster -----------------------------------------------------------------------

    def _process(self, item: QueueItem) -> None:
        cluster_id = item.cluster_id
        try:
            hit = SearchHit.model_validate_json(item.payload)
            outcome = self._ingest_cluster(hit)
        except BudgetExhausted as exc:
            self._budget_stop(exc)  # leaves the row pending; nothing was stored for it
            return
        except (MissingTokenError, InvalidTokenError):
            raise
        except Exception as exc:  # one bad cluster must not sink the run
            self.store.mark_error(cluster_id, f"{type(exc).__name__}: {exc}")
            self.report.error(f"cluster {cluster_id}: {type(exc).__name__}: {exc}")
            return
        if isinstance(outcome, str):  # a reason to skip permanently
            self.store.mark_skipped(cluster_id, outcome)
            self.report.skipped += 1
            return
        self.store.mark_done(cluster_id, self.marker)
        self.report.clusters += 1
        self.report.opinions += outcome[0]
        self.report.chunks += outcome[1]
        self.report.embedded += outcome[1]
        if cluster_id not in self._new:
            self.report.resumed += 1

    def _ingest_cluster(self, hit: SearchHit) -> str | tuple[int, int]:
        """Returns a skip reason, or ``(opinions stored, chunks stored)``."""
        problem = scope_problem(hit.court_id, hit.date_filed)
        if problem:
            return problem
        listed = list(dict.fromkeys([o.id for o in hit.opinions] + list(hit.sibling_ids)))
        opinion_ids = listed[:MAX_OPINIONS_PER_CLUSTER]
        if not opinion_ids:
            return "cluster lists no opinions"
        if not (hit.case_name or hit.case_name_full or "").strip():
            return "cluster has no case name"
        fetched: list[tuple[int, OpinionDTO, str]] = []
        for opinion_id in opinion_ids:
            try:
                dto = self.client.get_opinion(opinion_id)
            except NotFound:
                logger.info("opinion %s not found; skipping that writing", opinion_id)
                continue
            if dto.cluster_id is not None and dto.cluster_id != hit.cluster_id:
                raise ValueError(f"opinion {opinion_id} belongs to cluster {dto.cluster_id}")
            text = html_to_text(dto.html_with_citations or "")
            if not text:
                logger.info("opinion %s has no text; skipping that writing", opinion_id)
                continue
            fetched.append((opinion_id, dto, text))
        if not fetched:
            return "no opinion text available"
        # H2: every writing is stored as its OWN typed record. An untyped combined record is only
        # ever a sole, completely stored one (a missing sibling could be the hidden dissent).
        # The search hit lists writings (opinions + siblings), but that is NOT a canonical manifest
        # of the cluster, so completeness is UNKNOWN here (fail closed); only a manifest from the
        # real cluster endpoint could prove it (deferred to the first live ingest).
        attributed = attribute_writings(
            [
                Writing(oid, dto.type.value if dto.type is not None else "unrecognized", text)
                for oid, dto, text in fetched
            ],
            completeness=Completeness.UNKNOWN,
        )
        opinions: list[Opinion] = []
        for opinion_id, dto, text in fetched:
            result = attributed[opinion_id]
            opinions.append(
                Opinion(
                    opinion_id=opinion_id,
                    cluster_id=hit.cluster_id,
                    type=dto.type.value if dto.type is not None else "unrecognized",
                    text=text,
                    attributable_spans=result.spans,
                    attribution_version=ATTRIBUTION_VERSION,
                    writing_basis=result.basis,
                    attribution_outcome=result.outcome,
                    author_id=dto.author_id or None,
                    per_curiam=dto.per_curiam,
                )
            )

        case = case_from_hit(
            hit,
            opinion_ids=opinion_ids,
            fetched_at=self.clock(),
            fl_district=caption_district(hit.court_id or "", [o.text for o in opinions]),
        )
        chunks_by_opinion = [
            chunk_opinion(o.opinion_id, o.cluster_id, o.text, o.attributable_spans)
            for o in opinions
        ]
        flat = [
            (o, c) for o, chunks in zip(opinions, chunks_by_opinion, strict=True) for c in chunks
        ]
        vectors: list[list[float]] = []
        for start in range(0, len(flat), EMBED_BATCH):
            batch = [c.text for _o, c in flat[start : start + EMBED_BATCH]]
            embedded = self.embedder.embed_documents(batch)
            if len(embedded) != len(batch):
                raise RuntimeError("embedder returned the wrong number of vectors")
            vectors.extend(embedded)

        with self.store.transaction():
            self.store.upsert_case(case)
            for opinion, chunks in zip(opinions, chunks_by_opinion, strict=True):
                self.store.upsert_opinion(opinion)
                self.store.upsert_chunks(opinion.opinion_id, chunks)
            # Writings that are gone this time (not found, empty, past the cap, renumbered) must
            # not linger as stale opinions/chunks that FTS can find but the vector store cannot.
            self.store.prune_opinions(hit.cluster_id, [o.opinion_id for o in opinions])
        self.vectors.delete_cluster(hit.cluster_id)  # idempotent re-ingest: no stale vectors
        if flat:
            self.vectors.add(
                ids=[c.chunk_id for _o, c in flat],
                vectors=vectors,
                metadatas=[chunk_metadata(case, o, c) for o, c in flat],
                documents=[c.text for _o, c in flat],
            )
        return len(opinions), len(flat)


def run_ingest(
    seeds: Sequence[Seed],
    *,
    client: CourtListenerLike,
    store: MetadataStore,
    embedder: Embedder,
    vectors: VectorStore,
    capability: IngestCapability,
    limit: int | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    reembed: bool = False,
) -> IngestReport:
    """Ingest the clusters the seeds' searches return. See the module docstring.

    ``limit`` caps the clusters fully ingested in this run (queued work remains for the next run).
    ``reembed`` forgets the done-markers for this model and vector store first, so every queued
    cluster is ingested again (e.g. after wiping the vector store).
    ``capability`` proves the caller is the ingest composition root (operator seed text, H7).
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    return _Ingestor(client, store, embedder, vectors, capability, limit, clock, reembed).run(seeds)
