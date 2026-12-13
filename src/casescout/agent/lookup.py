"""Candidate citations for Citation Lookup: reporter citations in the court's own writings that
point at cases we do NOT hold (§8.2). Keys are built only from stored opinion text, never from user
input or planner strings (H7), and only digits plus a curated reporter abbreviation can become a
``CitationKey``."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable
from typing import Final

from pydantic import ValidationError

from casescout.domain import CitationKey
from casescout.graph import extract_citation_keys
from casescout.store import MetadataStore

MAX_LOOKUP_KEYS: Final = 3


def unstored_citation_keys(
    store: MetadataStore,
    texts: Iterable[str],
    *,
    exclude: Collection[CitationKey] = (),
    limit: int = MAX_LOOKUP_KEYS,
) -> list[CitationKey]:
    """Up to ``limit`` well-formed keys not resolvable in the store, most frequently cited first."""
    counts: Counter[CitationKey] = Counter()
    for text in texts:
        for volume, reporter, page in extract_citation_keys(text):
            if store.cluster_by_citation(volume, reporter, page) is not None:
                continue
            try:
                key = CitationKey(volume=volume, reporter=reporter, page=page)
            except (ValidationError, ValueError):
                continue  # not a reporter/format we send to Citation Lookup
            if key not in exclude:
                counts[key] += 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
    return [key for key, _n in ranked[:limit]]
