"""Impure evidence gatherer (ARCHITECTURE §8.4): the only place the verifier's facts are read.

``gather(draft, store, lookup=None) -> VerificationEvidence`` does the I/O ``analysis.verify.decide``
must not:

* every cluster the draft mentions (ranked cases, candidates, and the cluster behind every source
  span) is read from the store (``get_case``); a cluster that is not stored is recorded as ``None``;
* every opinion a source span points into is read (``get_opinion``) so the verifier can re-check
  ownership, exact text and attributable writing;
* every reporter citation that introduces a case (``DraftCandidate.citation``) is resolved: first
  against our own store (free), then, if ``lookup`` is given, with ONE batched Citation Lookup call
  for all of the remainder. ``lookup`` is ``None`` by default (no network, no budget): an unstored
  citation is then simply ``UNCHECKED`` and its case is dropped.

Fail closed: a lookup that raises, or a key the response does not answer definitively, is
``UNCHECKED``; a 200 counts as confirmed only when it resolves to exactly ONE cluster; 300 is
``AMBIGUOUS``; 404 and 400 (a ``CitationKey`` is well-formed by construction, so a 400 means "not
a real citation") are ``NOT_FOUND``; 429 and anything unrecognized are ``UNCHECKED``.

The evidence types themselves live in ``analysis.verify`` (re-exported here) because the pure
verifier must be able to import them without importing the store or the sources.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from casescout.analysis.excerpt import nested_keys, nested_texts
from casescout.analysis.verify import (
    CitationResolution,
    Draft,
    VerificationEvidence,
)
from casescout.domain import (
    DEFAULT_POLICY,
    AttributionPolicy,
    Case,
    CitationKey,
    CitationStatus,
    CitedStatuteRef,
    Opinion,
    SourceSpan,
)
from casescout.sources.models import CitationLookupResponse, LookupOutcome

_log = logging.getLogger(__name__)


class EvidenceStore(Protocol):
    """The slice of ``MetadataStore`` that ``gather`` reads (so tests can pass a fake)."""

    def get_case(self, cluster_id: int) -> Case | None: ...

    def get_opinion(self, opinion_id: int) -> Opinion | None: ...

    def cluster_by_citation(self, volume: str, reporter: str, page: str) -> int | None: ...

    def citation_clusters(self, volume: str, reporter: str, page: str) -> list[int]: ...


class CitationLookup(Protocol):
    """The slice of ``CourtListenerClient`` that ``gather`` calls (at most once per ``gather``)."""

    def citation_lookup(self, keys: Sequence[CitationKey]) -> CitationLookupResponse: ...


def gather(
    draft: Draft,
    store: EvidenceStore,
    lookup: CitationLookup | None = None,
    policy: AttributionPolicy = DEFAULT_POLICY,
    nested: NestedResolution | None = None,
) -> VerificationEvidence:
    """Collect everything ``decide`` needs about ``draft``. Reads only; one lookup call at most."""
    keys = list(dict.fromkeys(c.citation for c in draft.unclassified if c.citation is not None))
    citations, lookup_ran = _resolve_citations(keys, store, lookup)

    cluster_ids: set[int] = {rc.case.cluster_id for rc in (*draft.supporting, *draft.opposing)}
    cluster_ids.update(c.cluster_id for c in draft.unclassified if c.cluster_id is not None)
    cluster_ids.update(r.cluster_id for r in citations.values() if r.cluster_id is not None)
    spans = list(_spans(draft))
    cluster_ids.update(span.cluster_id for span in spans)

    # Nested citations are resolved from the LOCAL store only. A caller that fetches cases between
    # drafting and gathering passes the resolution taken BEFORE any fetch (``nested``), so a case
    # fetched during this request can never turn a displayed citation into a link.
    resolution = nested if nested is not None else resolve_nested(draft, store, policy)
    return VerificationEvidence(
        cases={cid: store.get_case(cid) for cid in sorted(cluster_ids)},
        opinions={oid: store.get_opinion(oid) for oid in sorted({s.opinion_id for s in spans})},
        citations=citations,
        lookup_ran=lookup_ran,
        nested_clusters=resolution.clusters,
        nested_ambiguous=resolution.ambiguous,
    )


@dataclass(frozen=True, slots=True)
class NestedResolution:
    """Local-store answers for the citations shown inside the draft's excerpts (and their context):
    ``clusters`` maps a key to the ONE stored cluster holding it, ``ambiguous`` lists keys that
    several stored clusters share. A key in neither is not in the corpus."""

    clusters: dict[str, int] = field(default_factory=dict)
    ambiguous: list[str] = field(default_factory=list)


def resolve_nested(
    draft: Draft, store: EvidenceStore, policy: AttributionPolicy = DEFAULT_POLICY
) -> NestedResolution:
    """Citations INSIDE the shown excerpts and their displayed context, resolved against the LOCAL
    store only (Step 18d, audit H3): no Citation Lookup, no budget, no network. A citation not found
    is simply "not checked" in the response; an ambiguous one is kept apart from a miss."""
    clusters: dict[str, int] = {}
    ambiguous: set[str] = set()
    seen: set[str] = set()
    for rc in (*draft.supporting, *draft.opposing):
        opinion = store.get_opinion(rc.passage.opinion_id)
        if opinion is None:
            continue
        for text in nested_texts(opinion, rc.passage, policy).values():
            for key in nested_keys(text):
                if key in seen:
                    continue
                seen.add(key)
                volume, reporter, page = key.split("|", 2)
                matches = store.citation_clusters(volume, reporter, page)
                if len(matches) == 1:
                    clusters[key] = matches[0]
                elif len(matches) > 1:
                    ambiguous.add(key)
    return NestedResolution(clusters, sorted(ambiguous))


def _spans(draft: Draft) -> Iterable[SourceSpan]:
    for rc in (*draft.supporting, *draft.opposing):
        yield rc.passage
        yield from rc.good_law.evidence
    for statute in draft.statutes:
        if isinstance(statute, CitedStatuteRef):
            yield statute.source


def _resolve_citations(
    keys: list[CitationKey], store: EvidenceStore, lookup: CitationLookup | None
) -> tuple[dict[CitationKey, CitationResolution], bool]:
    """Resolutions for ``keys`` and whether the (single) lookup call was made."""
    resolved: dict[CitationKey, CitationResolution] = {}
    remaining: list[CitationKey] = []
    for key in keys:
        cluster_id = store.cluster_by_citation(key.volume, key.reporter, key.page)
        if cluster_id is not None:
            resolved[key] = CitationResolution(
                key=key, status=CitationStatus.VERIFIED_LOCAL, cluster_id=cluster_id
            )
        else:
            remaining.append(key)
    if not remaining:
        return resolved, False
    if lookup is None:
        resolved.update({k: _resolution(k, CitationStatus.UNCHECKED) for k in remaining})
        return resolved, False
    try:
        response = lookup.citation_lookup(remaining)
    except Exception:  # noqa: BLE001 - fail closed: any lookup failure leaves the keys unconfirmed
        _log.warning("citation lookup failed; treating %d citations as unchecked", len(remaining))
        response = None
    for key in remaining:
        resolved[key] = _classify(key, response)
    return resolved, True


def _resolution(
    key: CitationKey, status: CitationStatus, cluster_id: int | None = None
) -> CitationResolution:
    return CitationResolution(key=key, status=status, cluster_id=cluster_id)


def _norm(citation: str) -> str:
    return " ".join(citation.split()).casefold()


def _classify(key: CitationKey, response: CitationLookupResponse | None) -> CitationResolution:
    if response is None or key in response.unchecked_keys:
        return _resolution(key, CitationStatus.UNCHECKED)
    matches = [r for r in response.results if _norm(r.citation) == _norm(str(key))]
    if len(matches) != 1:  # unanswered, or answered twice (ambiguous mapping): not confirmed
        return _resolution(key, CitationStatus.UNCHECKED)
    result = matches[0]
    clusters = {cluster.id for cluster in result.clusters}
    match result.outcome:
        case LookupOutcome.FOUND:
            # 200 confirms only when the answer is exactly one cluster.
            if len(clusters) == 1 and len(result.clusters) == 1 and next(iter(clusters)) > 0:
                return _resolution(key, CitationStatus.VERIFIED_LOOKUP, next(iter(clusters)))
            return _resolution(key, CitationStatus.UNCHECKED)
        case LookupOutcome.AMBIGUOUS:
            return _resolution(key, CitationStatus.AMBIGUOUS)
        case LookupOutcome.NOT_FOUND | LookupOutcome.INVALID:
            return _resolution(key, CitationStatus.NOT_FOUND)
        case _:
            return _resolution(key, CitationStatus.UNCHECKED)


__all__ = [
    "CitationLookup",
    "CitationResolution",
    "EvidenceStore",
    "NestedResolution",
    "VerificationEvidence",
    "gather",
    "resolve_nested",
]
