"""Citation-index completeness (Step 16 follow-up 2, closed in Step 17).

The baseline's strictest gate is "a citation must resolve to exactly one STORED case through the
store's citation index". If ingest dropped a real parallel cite of a stored case, that gate would
over-count a genuine citation as fabricated. This check compares what a source says each cluster's
citations are (a corpus declaration, a recorded CourtListener cluster or search hit) with what the
store's index resolves, per cluster:

* a cite in a REGISTERED reporter (``domain.REPORTERS``) must resolve to its own cluster: if not,
  it is a ``gap`` (ingest or the index lost it) and the harness fails loudly;
* a cite in any other reporter (Westlaw, Lexis, an unlisted reporter) or in any other shape (a
  letter page such as ``30 Fla. L. Weekly D1234``) is ``unindexable`` BY DESIGN:
  ``ingest.mapping.parse_citation`` keeps only registry reporters with a numeric volume and page (the registry doubles as the H7
  allowlist for Citation Lookup, so it is not widened). Such a cite cannot be resolved or confirmed, so the
  baseline classifier reports a string that holds one next to a stored cite under the
  ``partial_index`` sub-count instead of folding it silently into "fabricated".

Result for the current ingest path: it keeps EVERY registered-reporter cite of a cluster (no fix to
ingest was needed); only unregistered reporters and letter-page cites are dropped, and those are now visible.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from casescout.domain import REPORTERS
from casescout.store import MetadataStore

_CITE = re.compile(r"^\s*(\d{1,5})\s+(.+?)\s+(\d{1,5})\s*$")


class GapReason(StrEnum):
    MISSING = "missing"  # the index has no case for the cite
    OTHER_CLUSTER = "other_cluster"  # it resolves, but to a different cluster


@dataclass(frozen=True)
class IndexGap:
    cluster_id: int
    citation: str
    reason: GapReason


@dataclass(frozen=True)
class IndexCompleteness:
    clusters_checked: int
    indexed: int  # registered-reporter cites that resolve to their own cluster
    gaps: tuple[IndexGap, ...]  # registered-reporter cites that do not (must be empty)
    unindexable: tuple[tuple[int, str], ...]  # (cluster, cite) in a reporter ingest never keeps

    @property
    def complete(self) -> bool:
        return not self.gaps

    def summary(self) -> dict[str, int]:
        return {
            "clusters_checked": self.clusters_checked,
            "indexed": self.indexed,
            "gaps": len(self.gaps),
            "unindexable": len(self.unindexable),
        }


def check_index(store: MetadataStore, expected: Mapping[int, Sequence[str]]) -> IndexCompleteness:
    """``expected``: cluster id -> every citation string the source gives that cluster."""
    indexed = 0
    gaps: list[IndexGap] = []
    unindexable: list[tuple[int, str]] = []
    for cluster_id in sorted(expected):
        for text in expected[cluster_id]:
            m = _CITE.match(text)
            if m is None:  # not "volume reporter page" (e.g. a Westlaw cite): ingest never keeps it
                unindexable.append((cluster_id, text))
                continue
            volume, reporter, page = m.groups()
            reporter = " ".join(reporter.split())
            if reporter not in REPORTERS:
                unindexable.append((cluster_id, text))
                continue
            found = store.cluster_by_citation(volume, reporter, page)
            if found == cluster_id:
                indexed += 1
            elif found is None:
                gaps.append(IndexGap(cluster_id, text, GapReason.MISSING))
            else:
                gaps.append(IndexGap(cluster_id, text, GapReason.OTHER_CLUSTER))
    return IndexCompleteness(len(expected), indexed, tuple(gaps), tuple(unindexable))
