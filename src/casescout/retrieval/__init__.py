"""Hybrid retrieval with hard filters (ARCHITECTURE §3, §6).

Imports only ``casescout.store``, ``casescout.sources`` and ``casescout.domain``.
"""

from casescout.retrieval.filters import SearchFilters, date_int
from casescout.retrieval.fusion import (
    MAX_CHUNKS_PER_CASE,
    RRF_K,
    AggregatedCase,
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
    MatchedBy,
    RetrievalResult,
)
from casescout.retrieval.remote import FakeRemoteSearch, RemoteHit, RemoteSearch
from casescout.retrieval.retriever import PER_LEG_LIMIT, HybridRetriever

__all__ = [
    "MAX_CHUNKS_PER_CASE",
    "PER_LEG_LIMIT",
    "RRF_K",
    "AggregatedCase",
    "CaseHit",
    "ChunkRef",
    "ExcludedHit",
    "FakeRemoteSearch",
    "FilterAudit",
    "FilterViolation",
    "FusedChunk",
    "HybridRetriever",
    "MatchedBy",
    "RankedList",
    "RemoteHit",
    "RemoteSearch",
    "RetrievalResult",
    "SearchFilters",
    "aggregate",
    "date_int",
    "rrf",
]
