"""Reciprocal-rank fusion and per-case aggregation (pure functions, ARCHITECTURE §6.1).

Fusion happens at CHUNK level: every ranked list (one per leg per query string) contributes
``1 / (rrf_k + rank)`` (rank is 1-based) to each chunk it contains. A chunk found by several
lists, e.g. by both the semantic and the lexical leg, therefore outranks one found by a single
list at the same rank. Raw leg scores (cosine, -bm25) are never compared with each other.

Aggregation then groups fused chunks by case (``cluster_id``):

    case score = s1 + 0.5 * s2 + 0.25 * s3     (chunk scores best first, at most 3 kept)

The best chunk dominates, extra supporting chunks add geometrically less, so a long opinion with
many mediocre chunks cannot beat a case with one excellent passage by sheer volume. Ties break on
the lower ``cluster_id`` / ``chunk_id`` so output is deterministic.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from casescout.retrieval.models import Leg, MatchedBy

RRF_K = 60
MAX_CHUNKS_PER_CASE = 3
_TAIL_WEIGHTS = (1.0, 0.5, 0.25)


@dataclass(frozen=True, slots=True)
class RankedList:
    """One ranked list of chunk ids (best first) from one leg for one query string."""

    leg: Leg
    chunk_ids: Sequence[str]


@dataclass(frozen=True, slots=True)
class FusedChunk:
    chunk_id: str
    score: float
    legs: frozenset[Leg]

    @property
    def matched_by(self) -> MatchedBy:
        return matched_by(self.legs)


@dataclass(frozen=True, slots=True)
class AggregatedCase:
    cluster_id: int
    score: float
    chunks: tuple[FusedChunk, ...]

    @property
    def matched_by(self) -> MatchedBy:
        return matched_by(frozenset().union(*(c.legs for c in self.chunks)))


def matched_by(legs: frozenset[Leg]) -> MatchedBy:
    if len(legs) == 1:
        return next(iter(legs))
    return "multiple"


def rrf(lists: Sequence[RankedList], k: int = RRF_K) -> list[FusedChunk]:
    """Fuse ranked lists into one best-first list of chunks."""
    if k < 1:
        raise ValueError("rrf k must be >= 1")
    scores: dict[str, float] = {}
    legs: dict[str, set[Leg]] = {}
    for ranked in lists:
        seen: set[str] = set()
        for rank, chunk_id in enumerate(ranked.chunk_ids, start=1):
            if chunk_id in seen:  # a list contributes once per chunk
                continue
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            legs.setdefault(chunk_id, set()).add(ranked.leg)
    fused = [FusedChunk(cid, scores[cid], frozenset(legs[cid])) for cid in scores]
    fused.sort(key=lambda c: (-c.score, c.chunk_id))
    return fused


def case_score(chunk_scores: Sequence[float]) -> float:
    return sum(w * s for w, s in zip(_TAIL_WEIGHTS, chunk_scores, strict=False))


def aggregate(
    fused: Sequence[FusedChunk],
    cluster_of: Mapping[str, int],
    *,
    max_chunks: int = MAX_CHUNKS_PER_CASE,
    limit: int | None = None,
) -> list[AggregatedCase]:
    """Group best-first ``fused`` chunks by case; keep ``max_chunks`` per case; best case first.

    Chunks absent from ``cluster_of`` are skipped. ``fused`` must already be best-first.
    """
    if not 1 <= max_chunks <= len(_TAIL_WEIGHTS):
        raise ValueError(f"max_chunks must be between 1 and {len(_TAIL_WEIGHTS)}")
    groups: dict[int, list[FusedChunk]] = {}
    for chunk in fused:
        cluster = cluster_of.get(chunk.chunk_id)
        if cluster is None:
            continue
        group = groups.setdefault(cluster, [])
        if len(group) < max_chunks:
            group.append(chunk)
    cases = [
        AggregatedCase(cluster, case_score([c.score for c in chunks]), tuple(chunks))
        for cluster, chunks in groups.items()
    ]
    cases.sort(key=lambda c: (-c.score, c.cluster_id))
    return cases if limit is None else cases[: max(limit, 0)]
