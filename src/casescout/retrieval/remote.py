"""The optional remote leg (ARCHITECTURE §6.2, H7). OFF by default: ``HybridRetriever(remote=None)``.

The retriever never hands free text to a remote: the protocol takes curated vocabulary
``TermId``s only (the composition-root adapter renders them via ``RemoteQuery.from_terms``), so
neither user text nor LLM-authored query strings can leave through this seam. Whatever a remote
returns is untrusted: hits are mapped to LOCAL cases/chunks only (a cluster we do not store is
dropped, since nothing could be cited or quoted from it) and re-filtered through the SAME hard
filters as the local legs before they can reach fusion.

The real ``CourtListenerClient`` adapter is built in the composition root (Steps 13-14); retrieval
ships only this protocol, the mapping seam, and ``FakeRemoteSearch`` for tests.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from casescout.domain import TermId
from casescout.retrieval.filters import SearchFilters


@dataclass(frozen=True, slots=True)
class RemoteHit:
    """A remote result, reduced to what we trust enough to look up locally."""

    cluster_id: int
    opinion_id: int | None = None
    snippet: str | None = None  # used only to pick the best local chunk of the cluster


@runtime_checkable
class RemoteSearch(Protocol):
    def search(self, terms: Sequence[TermId], filters: SearchFilters) -> Sequence[RemoteHit]:
        """Best-first hits. ``filters`` is advisory (a courtesy to narrow the remote query);
        the retriever re-filters everything returned."""


@dataclass(slots=True)
class FakeRemoteSearch:
    """Test double: returns canned hits and records every call."""

    hits: Sequence[RemoteHit] = ()
    calls: list[tuple[tuple[TermId, ...], SearchFilters]] = field(default_factory=list)

    def search(self, terms: Sequence[TermId], filters: SearchFilters) -> Sequence[RemoteHit]:
        self.calls.append((tuple(terms), filters))
        return list(self.hits)
