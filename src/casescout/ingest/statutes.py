"""Offline statute preload (INGEST; Step 18a): store the federal statute text the corpus cites.

Local-only sources mode (the default) forbids any source request while answering a question, so
query-time statute resolution reads ``statutes`` from the local store instead of calling govinfo.
This step fills that table. It is an INGEST-time operation like ``python -m casescout.ingest``
itself: operator-driven, network-using (govinfo, INGEST priority), and derived from the corpus,
never from a matter.

    python -m casescout.ingest statutes --limit 200

Which statutes: every ``(title, section)`` U.S. Code citation inside an ATTRIBUTABLE writing of a
stored opinion (the same text and grammar ``agent.statutes`` uses at query time), most-cited
first, skipping any section already stored by the current parser. Idempotent and resumable; a
section govinfo does not have, or whose document the validated parser rejects, is reported and
left out (the next run tries it again). Only text that came through ``parse_usc_section`` (so it
carries the current parser provenance) is stored.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Final, Protocol

from casescout.domain import (
    CURRENT_STATUTE_PARSER,
    DEFAULT_POLICY,
    AttributionPolicy,
    FederalStatute,
    eligible_spans,
)
from casescout.domain.usc import StatuteKey, count_usc
from casescout.sources import SourceError
from casescout.sources.models import UscSection
from casescout.store import MetadataStore

logger = logging.getLogger("casescout.ingest")

DEFAULT_LIMIT: Final = 200


class StatuteFetcher(Protocol):
    def get_usc_section(
        self, title: int, section: str, *, include_notes: bool = True
    ) -> UscSection | None: ...


@dataclass
class StatutePreloadReport:
    wanted: int = 0  # distinct statutes the corpus cites
    already: int = 0  # already stored by the current parser
    stored: int = 0
    absent: int = 0  # govinfo has no such section (or it is repealed/omitted: no text)
    rejected: int = 0  # fetched, but not stored (parser provenance missing or no text)
    errors: list[str] = field(default_factory=list)
    limit_reached: bool = False

    def summary(self) -> str:
        return (
            f"{self.wanted} statute(s) cited in the corpus: {self.already} already stored, "
            f"{self.stored} stored now, {self.absent} not available, {self.rejected} rejected, "
            f"{len(self.errors)} error(s)"
        )


def corpus_statute_counts(
    store: MetadataStore, policy: AttributionPolicy = DEFAULT_POLICY
) -> Counter[StatuteKey]:
    """``Counter[(title, section)]`` over the attributable writings of every stored opinion."""

    def texts() -> Iterator[str]:
        for opinion_id in store.opinion_ids():
            opinion = store.get_opinion(opinion_id)
            if opinion is None:
                continue
            for span in eligible_spans(opinion, policy):
                yield opinion.text[span.char_start : span.char_end]

    return count_usc(texts())


def run_statute_preload(
    store: MetadataStore,
    source: StatuteFetcher,
    *,
    limit: int | None = DEFAULT_LIMIT,
    policy: AttributionPolicy = DEFAULT_POLICY,
) -> StatutePreloadReport:
    report = StatutePreloadReport()
    counts = corpus_statute_counts(store, policy)
    ranked: list[StatuteKey] = [
        key for key, _n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    report.wanted = len(ranked)
    have = store.statute_keys()
    fetched = 0
    for title, section in ranked:
        if (title, section) in have:
            report.already += 1
            continue
        if limit is not None and fetched >= limit:
            report.limit_reached = True
            break
        fetched += 1
        try:
            got = source.get_usc_section(title, section)
        except (SourceError, ValueError) as exc:
            report.errors.append(f"{title} U.S.C. § {section}: {type(exc).__name__}")
            continue
        if got is None or not got.text.strip():
            report.absent += 1
            continue
        statute = FederalStatute.from_section(got)
        if statute.parser is not CURRENT_STATUTE_PARSER:
            report.rejected += 1
            logger.warning(
                "statute %s U.S.C. %s lacks parser provenance; not stored", title, section
            )
            continue
        store.upsert_statute(statute)
        report.stored += 1
    return report
