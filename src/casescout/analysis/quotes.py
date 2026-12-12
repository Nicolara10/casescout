"""Anti-fabrication quote verifier (ARCHITECTURE §8.3). Pure: domain objects in, ``SourceSpan`` out.

A quote the model returns becomes a :class:`SourceSpan` only if ALL of these hold; any failure
returns ``None`` (the caller re-asks once, then drops the case):

0. **Ownership.** The chunk belongs to ``opinion``, and both belong to the LABEL's ``cluster_id``.
   A valid passage from case B can never attach to case A.
1. **Exact match.** After the SAME normalization ingest applied to the stored text
   (``domain.normalize.normalize_opinion_text``), the quote is a contiguous substring of
   ``opinion.text``, 40-600 characters, with no ellipsis (``…`` or ``...``).
2. **Attributable writing.** The matched range lies fully inside ONE of
   ``opinion.attributable_spans`` (court-authored text only; dissents/concurrences have none).

The returned span's ``text`` is the stored substring itself, never the model's string.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Final

from casescout.domain.cases import Chunk, Opinion
from casescout.domain.normalize import normalize_opinion_text
from casescout.domain.spans import SourceSpan

MIN_QUOTE_CHARS: Final = 40
MAX_QUOTE_CHARS: Final = 600
# Conservative by design: any ellipsis in the quote is rejected, so a sentence that contains a
# literal "..." (or "…") in the STORED text can never be quoted. A spaced ". . ." is not rejected
# explicitly, but it is harmless: it must still match the stored text contiguously and exactly.
_ELLIPSES: Final = ("…", "...")


def _occurrences(text: str, needle: str) -> Iterator[int]:
    start = text.find(needle)
    while start != -1:
        yield start
        start = text.find(needle, start + 1)


def verify_span(cluster_id: int, chunk: Chunk, opinion: Opinion, quote: str) -> SourceSpan | None:
    """Return the verified :class:`SourceSpan`, or ``None`` if ``quote`` is not a real, attributable,
    exact quote of ``opinion`` for the case ``cluster_id`` (see module docstring)."""
    # 0. ownership
    if chunk.opinion_id != opinion.opinion_id:
        return None
    if opinion.cluster_id != cluster_id or chunk.cluster_id != cluster_id:
        return None

    # 1. exact match, after the shared normalization
    if any(e in quote for e in _ELLIPSES):  # before normalization: NFKC turns "…" into "..."
        return None
    needle = normalize_opinion_text(quote)
    if not MIN_QUOTE_CHARS <= len(needle) <= MAX_QUOTE_CHARS:
        return None
    if any(e in needle for e in _ELLIPSES):
        return None
    text = opinion.text
    hits = list(_occurrences(text, needle))
    if not hits:
        return None
    # Prefer an occurrence inside the referenced chunk (the passage the model was pointed at). The
    # named chunk is a preference, NOT a requirement: a real quote from an attributable writing
    # elsewhere in the same (owned) opinion is valid per §8.3.
    hits.sort(key=lambda s: not (chunk.char_start <= s and s + len(needle) <= chunk.char_end))

    # 2. attributable writing: fully inside one attributable span
    for start in hits:
        end = start + len(needle)
        if any(s.char_start <= start and end <= s.char_end for s in opinion.attributable_spans):
            return SourceSpan(
                cluster_id=cluster_id,
                opinion_id=opinion.opinion_id,
                start=start,
                end=end,
                text=text[start:end],
            )
    return None
