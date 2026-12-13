"""The seams the agent needs that the existing components do not already define.

Everything else the agent calls (retriever, graph, checker, store) is used through its real type.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from casescout.domain import Case


class CaseFetcher(Protocol):
    """Fetch a CourtListener cluster the agent only knows by id (confirmed by Citation Lookup) and
    STORE it as a normal corpus case (text, attribution, chunks, vectors), so it can be listed with
    store metadata. Built in the composition root (it needs ingest's mapping code, which the agent
    may not import).

    ``charge`` must be called before EVERY CourtListener request the fetcher makes; when it returns
    False the fetcher stops and returns ``None`` (the per-request CourtListener budget is spent).
    Returns the stored ``Case``, or ``None`` if the case could not be fetched, is out of scope, or
    has no usable text."""

    def fetch_and_store(self, cluster_id: int, charge: Callable[[], bool]) -> Case | None: ...
