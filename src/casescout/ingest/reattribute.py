"""``python -m casescout.ingest reattribute``: recompute stored attribution. NO network.

The attribution rules are versioned (``domain.attribution.ATTRIBUTION_VERSION``). When the rules
change, stored opinions must be re-derived from their
UNCHANGED text; until then every opinion at an older version yields no attributable text (the
single read gate fails closed), so nothing stale is ever shown. For each cluster this command:

1. recomputes each stored writing's spans, confidence tier, outcome and version, with the same
   cluster context ingest uses (typed siblings; completeness);
2. sets ``chunks.attributable`` (chunk text and offsets do not depend on the spans, so FTS rows
   and embeddings are untouched: there is no re-embedding) and, if a vector store is supplied, the
   vector metadata ``attributable`` flag (advisory: reads are gated by ``eligible_spans``);
3. deletes the stance-cache rows of every cluster whose attribution changed.

Completeness is NEVER inferred offline: ``Case.opinion_ids`` is not a canonical manifest, so every
cluster is treated as UNKNOWN and an untyped combined record stays metadata-only (it is never
authority anyway). Only a re-ingest, which sees the real cluster listing, can prove completeness.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from casescout.domain import ATTRIBUTION_VERSION, Completeness, Opinion
from casescout.ingest.attribution import Writing, attribute_writings
from casescout.store import MetadataStore, VectorStore

logger = logging.getLogger("casescout.ingest")


@dataclass
class ReattributeReport:
    clusters: int = 0
    opinions: int = 0
    changed: int = 0  # opinions whose spans, tier, outcome or version changed
    chunks_updated: int = 0
    stance_cache_cleared: int = 0
    outcomes: Counter[str] = field(default_factory=Counter)

    def summary(self) -> str:
        outcomes = " ".join(f"{k}={v}" for k, v in sorted(self.outcomes.items()))
        return (
            f"clusters={self.clusters} opinions={self.opinions} changed={self.changed} "
            f"chunks_updated={self.chunks_updated} "
            f"stance_cache_cleared={self.stance_cache_cleared} version={ATTRIBUTION_VERSION}"
            + (f" outcomes: {outcomes}" if outcomes else "")
        )


def _chunk_flag(start: int, end: int, opinion: Opinion) -> bool:
    return any(s.char_start <= start and end <= s.char_end for s in opinion.attributable_spans)


def reattribute_cluster(
    store: MetadataStore,
    cluster_id: int,
    *,
    report: ReattributeReport,
    flags_out: dict[str, bool],
) -> bool:
    """Recompute one cluster; returns whether anything changed."""
    stored = store.get_opinions_for_cluster(cluster_id)
    if not stored:
        return False
    results = attribute_writings(
        [Writing(o.opinion_id, o.type, o.text) for o in stored],
        completeness=Completeness.UNKNOWN,
    )
    changed = False
    for opinion in stored:
        result = results[opinion.opinion_id]
        updated = opinion.model_copy(
            update={
                "attributable_spans": result.spans,
                "writing_basis": result.basis,
                "attribution_outcome": result.outcome,
                "attribution_version": ATTRIBUTION_VERSION,
            }
        )
        report.opinions += 1
        report.outcomes[result.outcome.value] += 1
        if store.update_attribution(updated):
            report.changed += 1
            changed = True
        for chunk in store.iter_chunks(opinion_id=opinion.opinion_id):
            flags_out[chunk.chunk_id] = _chunk_flag(chunk.char_start, chunk.char_end, updated)
    return changed


def run_reattribute(
    store: MetadataStore,
    vectors: VectorStore | None = None,
    *,
    cluster_ids: Iterable[int] | None = None,
) -> ReattributeReport:
    """Recompute attribution for every stored cluster (or ``cluster_ids``). Offline."""
    report = ReattributeReport()
    targets = sorted(set(cluster_ids)) if cluster_ids is not None else store.cluster_ids()
    changed_clusters: list[int] = []
    all_flags: dict[str, bool] = {}
    with store.transaction():
        for cluster_id in targets:
            flags: dict[str, bool] = {}
            report.clusters += 1
            if reattribute_cluster(
                store,
                cluster_id,
                report=report,
                flags_out=flags,
            ):
                changed_clusters.append(cluster_id)
            all_flags.update(flags)
        report.chunks_updated = store.set_chunk_flags(all_flags)
        # Cached stance results may carry a passage from text that is no longer attributable. The
        # cache key (fingerprint) and the re-verify-on-read already prevent use; clearing removes
        # the rows too, so nothing stale lingers.
        report.stance_cache_cleared = store.clear_stance_cache(changed_clusters)
    if vectors is not None and all_flags:
        vectors.update_attributable(all_flags)
    logger.info("reattribute: %s", report.summary())
    return report
