"""Attributable writings (ARCHITECTURE §8.3 step 2): which text is "the opinion of the court".

This underpins the quote verifier (Step 10) and the rule that a dissent is never presented as the
court's holding. The default is **nothing attributable**; text becomes attributable only on
positive evidence.

| CourtListener type                          | Attributable                                |
| ------------------------------------------- | ------------------------------------------- |
| ``020lead``, ``015unamimous``               | the whole writing                           |
| ``010combined``                             | only text between a detected court-writing  |
|                                             | start and the first detected separate-      |
|                                             | writing marker (both required)              |
| anything else (concurrence, dissent,        | none                                        |
| plurality, addendum, unknown, ...)          |                                             |

Per-curiam opinions arrive as lead/unanimous (whole) or combined (marker rule: a ``PER CURIAM.``
start still needs a following separate-writing marker). CourtListener's ``per_curiam`` flag is not
used on its own: it says who wrote a writing, not where the court's writing stops.

Markers are matched against the *head* of each paragraph only (``HEAD_CHARS``), after a cheap
substring pre-check, with bounded quantifiers and no nested unbounded repetition, so hostile or
truncated input cannot cause catastrophic backtracking: work is linear in the text length.

Known limit (R5): a separate writing introduced in a form these patterns do not recognize is not
detected, so text after it up to the next detected marker is wrongly attributable. The markers are
tuned for SCOTUS, 11th/5th Circuit, and Florida styles and should be extended from fixtures.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Final

from casescout.domain import Span

WHOLE_WRITING_TYPES: Final = frozenset({"020lead", "015unamimous"})
COMBINED_TYPE: Final = "010combined"
HEAD_CHARS: Final = 300  # only the first characters of a paragraph can be a marker

_TITLE = (
    r"(?:C\.\s?J\.|J\.|JJ\.|(?:Chief |Circuit |District |Senior |Associate |Presiding )*"
    r"(?:Judges?|Justices?|JUDGES?|JUSTICES?|CIRCUIT JUDGE|CHIEF JUDGE|CHIEF JUSTICE))"
)
_NAME = r"[A-Z][A-Za-z.'\- ]{0,80}?"
_ADVERB = r"(?:(?:specially|partially|partly|separately|respectfully)\s+)?"
# "concurring specially.", "dissenting with opinion:", "concurring only"; bounded and optional.
_SUFFIX = r"(?:\s+(?:specially|separately|only|with(?:\s+an)?\s+opinion))?"
_IN_PART = (
    r"(?:\s+in\s+(?:part|(?:the\s+)?judgment|(?:the\s+)?result)(?:\s+only)?"
    r"(?:\s+and\s+(?:concurring|dissenting)(?:\s+in\s+(?:part|the\s+judgment))?)?)?"
)
# Case-insensitive: Florida and 11th Cir. print "Dissenting:" / "DISSENTING:" as well.
_KEYWORD = rf"(?i:{_ADVERB}(?:concurring|dissenting){_SUFFIX}{_IN_PART}{_SUFFIX})"
_END = r"\s*(?:[.:;,—-]|$)"

# A separate writing's introduction: "BELL, J., dissenting.", "JUSTICE SCALIA, with whom JUSTICE
# THOMAS joins, dissenting.", "ANDERSON, Circuit Judge, concurring in part and dissenting in part:"
_SEPARATE_BY_JUDGE = re.compile(rf"{_NAME},?\s+{_TITLE}[A-Za-z.,'\- ]{{0,120}}?\b{_KEYWORD}{_END}")
_SEPARATE_BY_JUSTICE = re.compile(
    rf"(?:CHIEF JUSTICE|Chief Justice|JUSTICE|Justice|JUDGE|Judge)\s+{_NAME}"
    rf"[A-Za-z.,'\- ]{{0,120}}?\b{_KEYWORD}{_END}"
)
_SEPARATE_HEADING = re.compile(
    r"(?:(?:PARTIAL |SPECIALLY |SEPARATE )?(?:DISSENTING|CONCURRING)(?: OPINION)?|DISSENT|CONCURRENCE)\b"
)

# The court's own writing begins: "PER CURIAM.", "OPINION OF THE COURT", "X, J., delivered the
# opinion of the Court", or a bare author line ("TJOFLAT, Circuit Judge:", "WELLS, J.").
_START_PER_CURIAM = re.compile(r"(?:PER CURIAM|Per Curiam)\s*[.:]")
_START_HEADING = re.compile(r"OPINION OF THE (?:SUPREME )?COURT\s*[.:]?\s*$")
_START_DELIVERED = re.compile(
    r"[A-Z][A-Za-z.,'\- ]{0,120}?\bdelivered the opinion of the (?i:court)\b"
)
_START_AUTHOR = re.compile(rf"[A-Z][A-Z.'\- ]{{1,60}},\s+{_TITLE}\s*[.:]?(?:\s+(?=[A-Z])|\s*$)")


def _paragraphs(text: str) -> Iterator[tuple[int, str]]:
    """``(start offset, text)`` of each blank-line-separated paragraph of normalized text."""
    pos = 0
    for part in text.split("\n\n"):
        yield pos, part
        pos += len(part) + 2


def _is_separate_writing(head: str) -> bool:
    low = head.lower()
    if "concurr" not in low and "dissent" not in low:
        return False
    return bool(
        _SEPARATE_BY_JUDGE.match(head)
        or _SEPARATE_BY_JUSTICE.match(head)
        or _SEPARATE_HEADING.match(head)
    )


def _is_court_start(head: str) -> bool:
    # A paragraph that also reads as a separate-writing intro (e.g. a syllabus line naming who
    # delivered the opinion and who concurred) is never a start; the scan treats it as an end.
    if _is_separate_writing(head):
        return False
    return bool(
        _START_PER_CURIAM.match(head)
        or _START_HEADING.match(head)
        or _START_DELIVERED.match(head)
        or _START_AUTHOR.match(head)
    )


def first_separate_writing(text: str) -> int | None:
    """Offset of the first paragraph that introduces a separate writing, or ``None``."""
    for offset, paragraph in _paragraphs(text):
        if _is_separate_writing(paragraph[:HEAD_CHARS]):
            return offset
    return None


def combined_court_span(text: str) -> Span | None:
    """Court-writing span of a combined opinion, or ``None`` without positive evidence at both ends.

    The span runs from the last court-writing start marker that precedes the first separate-writing
    marker, up to that separate-writing marker. A separate-writing marker with no court start
    before it (including a dissent that comes first) is ambiguous and yields ``None``.
    """
    starts: list[int] = []
    first_end: int | None = None
    for offset, paragraph in _paragraphs(text):
        head = paragraph[:HEAD_CHARS]
        if _is_separate_writing(head):
            first_end = offset
            break
        if _is_court_start(head):
            starts.append(offset)
    if first_end is None or not starts:
        return None
    start = starts[-1]
    if not text[start:first_end].strip():
        return None
    return Span(char_start=start, char_end=len(text[:first_end].rstrip()))


def attributable_spans(opinion_type: str, text: str) -> list[Span]:
    """Spans of ``text`` (normalized) that are the court's own writing. Empty means none."""
    if not text.strip():
        return []
    if opinion_type in WHOLE_WRITING_TYPES:
        # Defense in depth: a mistyped opinion may bundle a dissent under a majority type code,
        # so cut at the first detected separate writing (this can only shrink the span).
        end = first_separate_writing(text)
        if end is None:
            return [Span(char_start=0, char_end=len(text))]
        body_end = len(text[:end].rstrip())
        return [Span(char_start=0, char_end=body_end)] if body_end else []
    if opinion_type == COMBINED_TYPE:
        span = combined_court_span(text)
        return [span] if span else []
    return []
