"""Good-law evidence confinement (Step 12 follow-up 4; Step 18c, audit H2).

A good-law evidence window is a target mention and a treatment phrase within +-250 characters, so it
can straddle the end of the court's own writing (into a dissent) or cross between writings. Such a
window is REJECTED (dropped), never midpoint-clamped: clamping could keep one anchor, lose the other
and still leave a "possible negative treatment" warning, which is exactly the cross-boundary
inference H2 forbids. A window is kept only if it lies entirely inside ONE attributable span (and
within the verifier's length cap); a signal left with no evidence degrades to UNKNOWN exactly as the
verifier would do.
"""

from __future__ import annotations

from casescout.analysis.verify import MAX_EVIDENCE_CHARS
from casescout.domain import (
    DEFAULT_POLICY,
    AttributionPolicy,
    GoodLawSignal,
    GoodLawStatus,
    SourceSpan,
    eligible_spans,
)
from casescout.store import MetadataStore


def confine_signal(
    signal: GoodLawSignal, store: MetadataStore, policy: AttributionPolicy = DEFAULT_POLICY
) -> GoodLawSignal:
    kept: list[SourceSpan] = []
    for span in signal.evidence:
        clamped = _clamp(span, store, policy)
        if clamped is not None and clamped not in kept:
            kept.append(clamped)
    status = signal.status
    if status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT and not kept:
        status = GoodLawStatus.UNKNOWN
    return signal.model_copy(update={"evidence": kept, "status": status})


def _clamp(span: SourceSpan, store: MetadataStore, policy: AttributionPolicy) -> SourceSpan | None:
    opinion = store.get_opinion(span.opinion_id)
    if (
        opinion is None
        or opinion.cluster_id != span.cluster_id
        or opinion.text[span.start : span.end] != span.text
        or not span.text.strip()
        or len(span.text) > MAX_EVIDENCE_CHARS
    ):
        return None
    for attributable in eligible_spans(opinion, policy):
        if attributable.char_start <= span.start and span.end <= attributable.char_end:
            return span  # wholly inside one court span: both anchors survive
    return None  # crosses a boundary, or lies outside the court's writing: dropped, not clamped
