"""``HybridRetriever``: semantic + lexical (+ optional remote) retrieval with hard filters (§6.1).

Flow per ``search``::

    for each query string:  semantic = vectors.query(embed(q), n, where=clause)  (per sub-query)
                            lexical  = store.search_chunks(q, limit=n, where=clause)
    remote (only if provided, only from vocabulary terms) -> map to local chunks -> RE-FILTER
    RRF over every list -> verify every fused chunk against the filters (post-filter assert)
    -> aggregate per case (<=3 chunks) -> top-k cases

Filters run inside each leg before ranking/truncation. The assert afterwards is a second, independent
check built from the metadata store (the source of truth) and, for the semantic leg, from the
metadata the vector store reported.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from casescout.domain import Case, Chunk, Opinion, TermId
from casescout.retrieval.filters import SearchFilters
from casescout.retrieval.fusion import (
    MAX_CHUNKS_PER_CASE,
    RRF_K,
    FusedChunk,
    RankedList,
    aggregate,
    rrf,
)
from casescout.retrieval.models import (
    CaseHit,
    ChunkRef,
    ExcludedHit,
    FilterAudit,
    FilterViolation,
    Leg,
    RetrievalResult,
)
from casescout.retrieval.remote import RemoteSearch
from casescout.sources.errors import SourceError
from casescout.store import Embedder, MetadataStore, VectorStore, chunk_metadata

log = logging.getLogger(__name__)

PER_LEG_LIMIT = 60
_SNIPPET_KEY_CHARS = 40


class HybridRetriever:
    """``strict=True`` (tests): a post-filter violation raises ``FilterViolation``.
    ``strict=False`` (production default): the hit is dropped, logged, and counted in the audit.
    """

    def __init__(
        self,
        store: MetadataStore,
        vectors: VectorStore,
        embedder: Embedder,
        remote: RemoteSearch | None = None,
        *,
        strict: bool = False,
        per_leg: int = PER_LEG_LIMIT,
        rrf_k: int = RRF_K,
        max_chunks_per_case: int = MAX_CHUNKS_PER_CASE,
    ) -> None:
        if per_leg < 1:
            raise ValueError("per_leg must be >= 1")
        self._store = store
        self._vectors = vectors
        self._embedder = embedder
        self._remote = remote
        self._strict = strict
        self._per_leg = per_leg
        self._rrf_k = rrf_k
        self._max_chunks = max_chunks_per_case

    # -- public -------------------------------------------------------------------------

    def search(
        self,
        queries: Sequence[str],
        filters: SearchFilters,
        k: int,
        *,
        terms: Sequence[TermId] = (),
    ) -> RetrievalResult:
        """Top-``k`` cases for ``queries`` within ``filters``, best first.

        ``terms`` are curated vocabulary ids for the remote leg; they are ignored (and no remote
        call is made) when the retriever was built with ``remote=None``.
        """
        used = tuple(dict.fromkeys(q.strip() for q in queries if q and q.strip()))
        clauses = filters.where_clauses()
        leg_hits: dict[str, int] = {"semantic": 0, "lexical": 0, "remote": 0}
        excluded: list[ExcludedHit] = []
        remote_error: str | None = None

        def result(cases: Sequence[CaseHit] = ()) -> RetrievalResult:
            audit = FilterAudit(
                filters=filters.describe(),
                leg_hits=dict(leg_hits),
                excluded=tuple(excluded),
                remote_enabled=self._remote is not None,
                remote_error=remote_error,
            )
            return RetrievalResult(tuple(cases), audit, used)

        if k < 1 or not clauses:
            return result()

        lists: list[RankedList] = []
        reported: dict[str, Mapping[str, Any]] = {}  # metadata the vector store claimed
        for query in used:
            vector = self._embedder.embed_query(query)
            semantic: list[tuple[float, str]] = []
            lexical: list[tuple[float, str]] = []
            for clause in clauses:
                for vhit in self._vectors.query(vector, self._per_leg, where=clause):
                    semantic.append((vhit.score, vhit.id))
                    reported[vhit.id] = vhit.metadata
                for fhit in self._store.search_chunks(query, limit=self._per_leg, where=clause):
                    lexical.append((fhit.score, fhit.chunk_id))
            for leg, scored in (("semantic", semantic), ("lexical", lexical)):
                ids = self._merge(scored)
                leg_hits[leg] += len(ids)
                if ids:
                    lists.append(RankedList(leg, ids))  # type: ignore[arg-type]

        if self._remote is not None and terms:
            remote_ids, remote_error = self._remote_leg(terms, filters, excluded)
            leg_hits["remote"] += len(remote_ids)
            if remote_ids:
                lists.append(RankedList("remote", remote_ids))

        fused = rrf(lists, self._rrf_k)
        verified, hydrated = self._verify(fused, filters, reported, excluded)
        cluster_of = {cid: chunk.cluster_id for cid, (chunk, _case) in hydrated.items()}
        cases = [
            self._to_case_hit(agg, hydrated)
            for agg in aggregate(verified, cluster_of, max_chunks=self._max_chunks, limit=k)
        ]
        return result(cases)

    # -- legs ---------------------------------------------------------------------------

    def _merge(self, scored: Sequence[tuple[float, str]]) -> list[str]:
        """Union of the sub-query results, best first, deduplicated, capped at ``per_leg``."""
        best: dict[str, float] = {}
        for score, chunk_id in scored:
            if chunk_id not in best or score > best[chunk_id]:
                best[chunk_id] = score
        ordered = sorted(best.items(), key=lambda item: (-item[1], item[0]))
        return [chunk_id for chunk_id, _ in ordered[: self._per_leg]]

    def _remote_leg(
        self, terms: Sequence[TermId], filters: SearchFilters, excluded: list[ExcludedHit]
    ) -> tuple[list[str], str | None]:
        """Map remote hits to local chunks and re-filter them; the remote is never trusted."""
        assert self._remote is not None
        try:
            hits = list(self._remote.search(tuple(terms), filters))[: self._per_leg]
        except SourceError as exc:  # budget/outage: retrieval degrades to the local legs
            log.warning("remote search failed: %s", type(exc).__name__)
            return [], type(exc).__name__
        ids: list[str] = []
        for hit in hits:
            case = self._store.get_case(hit.cluster_id)
            chunk = self._pick_chunk(hit.cluster_id, hit.opinion_id, hit.snippet)
            if case is None or chunk is None:
                excluded.append(
                    ExcludedHit(
                        f"cluster:{hit.cluster_id}",
                        "unresolved",
                        "not in the local store",
                        "remote",
                    )
                )
                continue
            opinion = self._store.get_opinion(chunk.opinion_id)
            if opinion is None:
                excluded.append(
                    ExcludedHit(chunk.chunk_id, "unresolved", "opinion not in store", "remote")
                )
                continue
            reason = filters.violation(chunk_metadata(case, opinion, chunk))
            if reason is not None:
                excluded.append(ExcludedHit(chunk.chunk_id, "remote_refilter", reason, "remote"))
                continue
            if chunk.chunk_id not in ids:
                ids.append(chunk.chunk_id)
        return ids, None

    def _pick_chunk(
        self, cluster_id: int, opinion_id: int | None, snippet: str | None
    ) -> Chunk | None:
        chunks = [
            c
            for c in self._store.iter_chunks(cluster_id=cluster_id)
            if opinion_id is None or c.opinion_id == opinion_id
        ]
        if not chunks:
            return None
        if snippet:
            key = " ".join(snippet.split())[:_SNIPPET_KEY_CHARS].lower()
            for chunk in chunks:
                if key and key in " ".join(chunk.text.split()).lower():
                    return chunk
        return chunks[0]

    # -- post-filter assert ---------------------------------------------------------------

    def _verify(
        self,
        fused: Sequence[FusedChunk],
        filters: SearchFilters,
        reported: Mapping[str, Mapping[str, Any]],
        excluded: list[ExcludedHit],
    ) -> tuple[list[FusedChunk], dict[str, tuple[Chunk, Case]]]:
        """Re-check every fused chunk against ``filters`` using store-derived metadata AND what
        the vector leg reported. Raises in strict mode, otherwise drops, logs and records."""
        kept: list[FusedChunk] = []
        hydrated: dict[str, tuple[Chunk, Case]] = {}
        cases: dict[int, Case | None] = {}
        opinions: dict[int, Opinion | None] = {}
        violations: list[ExcludedHit] = []
        for fc in fused:
            leg = "+".join(sorted(fc.legs))
            chunk = self._store.get_chunk(fc.chunk_id)
            if chunk is None:
                excluded.append(ExcludedHit(fc.chunk_id, "unresolved", "chunk not in store", leg))
                continue
            if chunk.cluster_id not in cases:
                cases[chunk.cluster_id] = self._store.get_case(chunk.cluster_id)
            if chunk.opinion_id not in opinions:
                opinions[chunk.opinion_id] = self._store.get_opinion(chunk.opinion_id)
            case, opinion = cases[chunk.cluster_id], opinions[chunk.opinion_id]
            if case is None or opinion is None:
                excluded.append(ExcludedHit(fc.chunk_id, "unresolved", "case/opinion missing", leg))
                continue
            reason = filters.violation(chunk_metadata(case, opinion, chunk))
            if reason is None and fc.chunk_id in reported:
                reason = filters.violation(reported[fc.chunk_id])
                if reason is not None:
                    reason = f"vector metadata: {reason}"
            if reason is not None:
                violations.append(ExcludedHit(fc.chunk_id, "assert", reason, leg))
                continue
            kept.append(fc)
            hydrated[fc.chunk_id] = (chunk, case)
        if violations:
            if self._strict:
                raise FilterViolation(tuple(violations))
            for v in violations:
                log.error(
                    "dropping hit that violates the hard filters: %s (%s)", v.chunk_id, v.reason
                )
            excluded.extend(violations)
        return kept, hydrated

    # -- output -------------------------------------------------------------------------

    @staticmethod
    def _to_case_hit(agg: Any, hydrated: Mapping[str, tuple[Chunk, Case]]) -> CaseHit:
        refs: list[ChunkRef] = []
        for fc in agg.chunks:
            chunk, _ = hydrated[fc.chunk_id]
            refs.append(
                ChunkRef(
                    chunk_id=chunk.chunk_id,
                    opinion_id=chunk.opinion_id,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                    text=chunk.text,
                    score=fc.score,
                    matched_by=fc.matched_by,
                )
            )
        case = hydrated[agg.chunks[0].chunk_id][1]
        return CaseHit(agg.cluster_id, case, agg.score, tuple(refs), agg.matched_by)


__all__ = ["PER_LEG_LIMIT", "HybridRetriever", "Leg"]
