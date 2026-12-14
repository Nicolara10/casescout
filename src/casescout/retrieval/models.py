"""Retrieval-internal result types (not the user-facing ``ResearchResponse``)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from casescout.domain import Case

MatchedBy = Literal["semantic", "lexical", "remote", "multiple"]
Leg = Literal["semantic", "lexical", "remote"]


class FilterViolation(RuntimeError):
    """A final hit failed the hard filters (strict mode). Never raised for untrusted remote hits:
    those are expected to be dropped by the re-filter."""

    def __init__(self, violations: tuple[ExcludedHit, ...]) -> None:
        self.violations = violations
        detail = "; ".join(f"{v.chunk_id}: {v.reason}" for v in violations[:5])
        super().__init__(f"{len(violations)} hit(s) violate the hard filters: {detail}")


@dataclass(frozen=True, slots=True)
class ExcludedHit:
    """A hit removed after ranking. ``stage`` is ``"assert"``, ``"remote_refilter"`` or
    ``"unresolved"`` (chunk/case/opinion missing from the store)."""

    chunk_id: str
    stage: str
    reason: str
    leg: str = ""


@dataclass(frozen=True, slots=True)
class ChunkRef:
    """A retrieved chunk by REFERENCE only: id and offsets, never the passage text. Retrieval hits
    are not gated by attribution, so raw text must not leave this package through them; read the
    text from the store by ``chunk_id`` (and show only what ``eligible_spans`` allows)."""

    chunk_id: str
    opinion_id: int
    char_start: int
    char_end: int
    score: float  # fused RRF score of this chunk
    matched_by: MatchedBy


@dataclass(frozen=True, slots=True)
class CaseHit:
    cluster_id: int
    case: Case
    score: float  # fused case score (see fusion.case_score)
    chunks: tuple[ChunkRef, ...]  # best first, at most ``max_chunks_per_case``
    matched_by: MatchedBy  # union over the kept chunks

    @property
    def best_chunk(self) -> ChunkRef:
        """The best-ranked chunk's reference (no text; see :class:`ChunkRef`)."""
        return self.chunks[0]


@dataclass(frozen=True, slots=True)
class FilterAudit:
    """What was applied and what it did.

    ``filters`` is ``SearchFilters.describe()``. ``leg_hits`` counts hits each leg returned
    *after* the in-leg filters (summed over queries and sub-queries): pre-ranking exclusion is
    proven by the legs never returning out-of-scope chunks, so ``excluded`` should be empty on a
    healthy system; non-empty means a leg or the remote violated the contract and was caught.
    """

    filters: Mapping[str, Any]
    leg_hits: Mapping[str, int]
    excluded: tuple[ExcludedHit, ...] = ()
    remote_enabled: bool = False
    remote_error: str | None = None

    @property
    def excluded_by_assert(self) -> int:
        return sum(1 for e in self.excluded if e.stage == "assert")

    @property
    def excluded_by_remote_refilter(self) -> int:
        return sum(1 for e in self.excluded if e.stage == "remote_refilter")

    @property
    def unresolved(self) -> int:
        return sum(1 for e in self.excluded if e.stage == "unresolved")


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    cases: tuple[CaseHit, ...]
    audit: FilterAudit
    queries: tuple[str, ...] = field(default=())

    @property
    def cluster_ids(self) -> list[int]:
        return [c.cluster_id for c in self.cases]

    @property
    def chunk_ids(self) -> list[str]:
        return [ch.chunk_id for c in self.cases for ch in c.chunks]
