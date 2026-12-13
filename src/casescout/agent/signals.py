"""Good-law evidence clamping (Step 12 follow-up 4).

A good-law evidence window is ±250 characters around a treatment phrase, so it can straddle the end
of the court's own writing (into a dissent). ``analysis.verify`` then degrades the signal to UNKNOWN,
which hides a real caution. Before verification the agent CLAMPS each window to the attributable
span that contains its midpoint (and to the verifier's length cap). A window whose midpoint is not
inside the court's writing is dropped (it is a separate writing's treatment, which does not count);
a signal left with no evidence degrades to UNKNOWN exactly as the verifier would do.
"""

from __future__ import annotations

from casescout.analysis.verify import MAX_EVIDENCE_CHARS
from casescout.domain import GoodLawSignal, GoodLawStatus, SourceSpan
from casescout.store import MetadataStore


def clamp_signal(signal: GoodLawSignal, store: MetadataStore) -> GoodLawSignal:
    kept: list[SourceSpan] = []
    for span in signal.evidence:
        clamped = _clamp(span, store)
        if clamped is not None and clamped not in kept:
            kept.append(clamped)
    status = signal.status
    if status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT and not kept:
        status = GoodLawStatus.UNKNOWN
    return signal.model_copy(update={"evidence": kept, "status": status})


def _clamp(span: SourceSpan, store: MetadataStore) -> SourceSpan | None:
    opinion = store.get_opinion(span.opinion_id)
    if (
        opinion is None
        or opinion.cluster_id != span.cluster_id
        or opinion.text[span.start : span.end] != span.text
    ):
        return None
    middle = (span.start + span.end) // 2
    for attributable in opinion.attributable_spans:
        if not attributable.char_start <= middle < attributable.char_end:
            continue
        start = max(span.start, attributable.char_start)
        end = min(span.end, attributable.char_end, start + MAX_EVIDENCE_CHARS)
        text = opinion.text[start:end]
        if start < end and text.strip():
            return SourceSpan(
                cluster_id=span.cluster_id,
                opinion_id=span.opinion_id,
                start=start,
                end=end,
                text=text,
            )
    return None
