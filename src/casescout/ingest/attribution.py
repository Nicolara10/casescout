"""Attributable writings (ARCHITECTURE §8.3 step 2; Step 18c, audit H2): which text is "the
opinion of the court", and with what confidence.

The default is **nothing attributable**; text becomes attributable only on positive evidence, and
a court opinion is NEVER sliced out of a blob on a guess.

Per-writing records (the design). CourtListener files each writing of a cluster as its own
sub-opinion record with a ``type``. Ingest stores every record and classifies it by TYPE:

| type                                  | outcome                                                  |
| ------------------------------------- | -------------------------------------------------------- |
| ``020lead``, ``015unamimous``          | court authority: the record's COURT BODY, i.e. with any  |
|                                       | leading reporter syllabus/headnote removed, cut at the   |
|                                       | first separate-writing marker anywhere in it             |
| ``025plurality``                      | like a court writing (same body/syllabus/cut rules); it  |
|                                       | is DISPLAYED only LABELLED a plurality (Step 18d)        |
| ``030concurrence``, ``040dissent``,   | NOT authority (kept, labelled, never shown as the        |
| ``035concurrenceinpart``              | holding); a concurrence-in-part is ambiguous             |
| ``010combined`` / unknown             | NEVER authority, under any setting (see below)           |
| anything else (addendum, ...)         | NOT authority                                            |

``010combined`` means "cannot be identified as one type, or contains more than one". It is never
read as "majority only", and no span is ever cut out of it: where its separate writing begins
cannot be proven (a dissent introduced in a form the cue grammar misses would be certified as the
court's text). Such a record is metadata-only; its outcome records WHY (typed siblings exist, or
the cluster's completeness is unproven, or it is simply untyped).

Syllabus. A reporter's syllabus or headnote is "not part of the opinion of the court". A typed
record that begins with one (a leading ``Syllabus``/``Headnotes`` heading, or the "constitutes no
part of the opinion of the Court" notice, within the first three paragraphs) has it removed: the
court body starts at the first positively recognized court-start paragraph after it ("PER
CURIAM.", "OPINION OF THE COURT", "X, J., delivered the opinion of the Court", "TJOFLAT, Circuit
Judge:"; a roster line such as "..., in which ... joined" is not a start). If the record is
syllabus-only, or no body start can be located, it is metadata-only (fail closed).

The whole-text scan (the H2 fix). A separate-writing cue is "BELL, J., dissenting.", "JUSTICE
SCALIA, with whom JUSTICE THOMAS joins, dissenting.", "ANDERSON, Circuit Judge, concurring in part
and dissenting in part:" or an upper-case "DISSENTING OPINION" heading, at a paragraph head OR
anywhere inside a paragraph. The cue may end in any punctuation (``. : ; , -`` and the dashes that
text normalization turns into ``-``) or a paragraph break; a citation parenthetical "(Scalia, J.,
dissenting)" ends in ``)`` and a narrative "the dissent argues" has no judge/title grammar, so
neither is a cue. A cue is found by scanning bounded windows around each ``dissent``/``concurr``
keyword; EVERY quantifier in the patterns is bounded, so hostile input cannot cause quadratic or
catastrophic work (tested at ~90k characters).

Known limit (R5): a separate writing introduced in a form these patterns do not recognize is not
detected inside a typed court record. That can only matter when the source bundled a dissent under
a court type; combined records never depend on it.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Final

from casescout.domain import Span
from casescout.domain.attribution import (
    AttributionOutcome,
    Completeness,
    WritingBasis,
    WritingRole,
    is_typed,
    writing_role,
)

HEAD_CHARS: Final = 300  # only the first characters of a paragraph can be a head marker
_WINDOW_BACK: Final = 420  # context scanned before a dissent/concurr keyword (name + title)
_WINDOW_FWD: Final = 60  # and after it (suffix, end punctuation)

_TITLE = (
    r"(?:C\.\s?J\.|J\.|JJ\.|(?:Chief |Circuit |District |Senior |Associate |Presiding ){0,4}"
    r"(?:Judges?|Justices?|JUDGES?|JUSTICES?|CIRCUIT JUDGE|CHIEF JUDGE|CHIEF JUSTICE))"
)
# A judge's name: up to five capitalised tokens or initials, single-spaced. Never lowercase prose
# ("We hold that ... Smith"), a sentence end ("CURIAM."), or a paragraph break, so a cue found at a
# paragraph head or inside one starts where the name really starts.
_NAME_TOKEN = r"(?:St\.|Jr\.|Sr\.|[A-Z]\.|[A-Z][A-Za-z'\-]{0,40})"  # bounded: no quadratic rescans
_NAME = rf"{_NAME_TOKEN}(?: {_NAME_TOKEN}){{0,4}}"
_ADVERB = r"(?:(?:specially|partially|partly|separately|respectfully)\s{1,8})?"
# "concurring specially.", "dissenting with opinion:", "concurring only"; bounded and optional.
_SUFFIX = r"(?:\s{1,8}(?:specially|separately|only|with(?:\s{1,8}an)?\s{1,8}opinion))?"
_IN_PART = (
    r"(?:\s{1,8}in\s{1,8}(?:part|(?:the\s{1,8})?judgment|(?:the\s{1,8})?result)(?:\s{1,8}only)?"
    r"(?:\s{1,8}and\s{1,8}(?:concurring|dissenting)(?:\s{1,8}in\s{1,8}(?:part|the\s{1,8}judgment))?)?)?"
)
# Case-insensitive: Florida and 11th Cir. print "Dissenting:" / "DISSENTING:" as well.
_KEYWORD = rf"(?i:{_ADVERB}(?:concurring|dissenting){_SUFFIX}{_IN_PART}{_SUFFIX})"
_END = r"(?:\s{0,8}(?:[.:;,—–-]|$)|\s{1,8}(?=[A-Z]))"

# A separate writing's introduction AT A PARAGRAPH HEAD.
_SEPARATE_BY_JUDGE = re.compile(
    rf"{_NAME},?\s{{1,8}}{_TITLE}[A-Za-z.,'\- ]{{0,120}}?\b{_KEYWORD}{_END}"
)
_SEPARATE_BY_JUSTICE = re.compile(
    rf"(?:CHIEF JUSTICE|Chief Justice|JUSTICE|Justice|JUDGE|Judge)\s{{1,8}}{_NAME}"
    rf"[A-Za-z.,'\- ]{{0,120}}?\b{_KEYWORD}{_END}"
)
_SEPARATE_HEADING = re.compile(
    r"(?:(?:PARTIAL |SPECIALLY |SEPARATE )?(?:DISSENTING|CONCURRING)(?: OPINION)?|DISSENT|CONCURRENCE)\b"
)

# The same introductions found INSIDE a paragraph (e.g. after a folded ``<br>``). Stricter on
# purpose: a short run of capitalised name tokens (so the previous sentence is not swallowed) and a
# terminator that reads as an introduction, never a comma ("Justice Scalia, dissenting, argued").
_NAME_I = _NAME
# After normalization an em/en dash is "-"; accept every dash form, every punctuation mark, or the
# end of the paragraph.
_END_I = r"(?:[ \t]{0,8}[.:;,\-—–]|[ \t]{0,8}\n\n|[ \t]{1,8}(?=[A-Z]))"
_INTERIOR_JUDGE = re.compile(
    rf"{_NAME_I},?\s{{1,8}}{_TITLE}[A-Za-z,'\- ]{{0,120}}?\b{_KEYWORD}{_END_I}"
)
_INTERIOR_JUSTICE = re.compile(
    rf"(?:CHIEF JUSTICE|Chief Justice|JUSTICE|Justice|JUDGE|Judge)\s{{1,8}}{_NAME_I}"
    rf"[A-Za-z,'\- ]{{0,120}}?\b{_KEYWORD}{_END_I}"
)
# Upper-case headings only (case-SENSITIVE: "concurring opinion" in prose is not a heading), on a
# word boundary anywhere in a paragraph (a folded break may leave no punctuation before it).
_INTERIOR_HEADING = re.compile(
    r"(?<![A-Za-z'])(?P<h>(?:(?:PARTIAL |SPECIALLY |SEPARATE )?(?:DISSENTING|CONCURRING)"
    r"(?: OPINION)?|DISSENT|CONCURRENCE)\b)"
)
_KEYWORDS = re.compile(r"dissent|concurr", re.IGNORECASE)

# The court's own writing begins: "PER CURIAM.", "OPINION OF THE COURT", "X, J., delivered the
# opinion of the Court", or a bare author line ("TJOFLAT, Circuit Judge:", "WELLS, J.").
_START_PER_CURIAM = re.compile(r"(?:PER CURIAM|Per Curiam)\s{0,8}[.:]")
_START_HEADING = re.compile(r"(?i:OPINION OF THE (?:SUPREME )?COURT)\s{0,8}[.:]?\s{0,8}$")
_START_DELIVERED = re.compile(
    r"[A-Z][A-Za-z.,'\- ]{0,120}?\bdelivered the opinion of the (?i:court)\b"
)
_START_AUTHOR = re.compile(
    rf"[A-Z][A-Z.'\- ]{{1,60}},\s{{1,8}}{_TITLE}\s{{0,8}}[.:]?(?:\s{{1,8}}(?=[A-Z])|\s{{0,8}}$)"
)


@dataclass(frozen=True, slots=True)
class Cue:
    """A detected separate-writing introduction: where it starts, and whether it starts a
    paragraph (clean boundary) or sits inside one (unclear boundary)."""

    offset: int
    at_head: bool


@dataclass(frozen=True, slots=True)
class Attribution:
    """The result for ONE stored record."""

    spans: list[Span]
    basis: WritingBasis | None
    outcome: AttributionOutcome


@dataclass(frozen=True, slots=True)
class Writing:
    """One fetched sub-opinion record, as the attribution step sees it."""

    opinion_id: int
    type: str
    text: str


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


def _head_cue(text: str) -> int | None:
    for offset, paragraph in _paragraphs(text):
        if _is_separate_writing(paragraph[:HEAD_CHARS]):
            return offset
    return None


def _interior_cue(text: str) -> int | None:
    """Offset of the earliest cue anywhere in ``text`` (windows around each keyword hit)."""
    n = len(text)
    best: int | None = None
    windows: list[tuple[int, int]] = []
    for m in _KEYWORDS.finditer(text):
        start, end = max(0, m.start() - _WINDOW_BACK), min(n, m.end() + _WINDOW_FWD)
        if windows and start <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(windows[-1][1], end))
        else:
            windows.append((start, end))
    for lo, hi in windows:
        found: list[int] = []
        for pattern in (_INTERIOR_JUDGE, _INTERIOR_JUSTICE):
            m = pattern.search(text, lo, hi)
            if m:
                found.append(m.start())
        m = _INTERIOR_HEADING.search(text, lo, hi)
        if m:
            found.append(m.start("h"))
        if found:
            best = min(found)
            break
    return best


def find_separate_writing(text: str) -> Cue | None:
    """The EARLIEST separate-writing cue anywhere in ``text`` (not just at paragraph heads)."""
    head = _head_cue(text)
    interior = _interior_cue(text)
    if head is None and interior is None:
        return None
    if interior is None or (head is not None and head <= interior):
        assert head is not None
        return Cue(head, True)
    return Cue(interior, False)


def first_separate_writing(text: str) -> int | None:
    """Offset of the first separate-writing cue (head or interior), or ``None``."""
    cue = find_separate_writing(text)
    return cue.offset if cue else None


# -- syllabus / headnote ------------------------------------------------------------------------

_SYLLABUS_HEAD = re.compile(r"(?:SYLLABUS|Syllabus|HEADNOTES?|Headnotes?|SYNOPSIS|Synopsis)\b")
_SYLLABUS_NOTICE = re.compile(
    r"no part of the opinion of the court|prepared by the reporter of decisions"
    r"|a syllabus \(headnote\)",
    re.IGNORECASE,
)
# A syllabus names who wrote and who joined ("..., delivered the opinion of the Court, in which ...
# joined"); that roster line is editorial, not the start of the court's writing.
_ROSTER = re.compile(r"\b(?:in which|joined|joins|filed)\b", re.IGNORECASE)
_SYLLABUS_WITHIN_PARAGRAPHS: Final = 3


def _syllabus_anchor(text: str) -> int | None:
    """Offset of a reporter syllabus/headnote near the start of ``text``, else ``None``."""
    seen = 0
    for offset, paragraph in _paragraphs(text):
        if not paragraph.strip():
            continue
        seen += 1
        if seen > _SYLLABUS_WITHIN_PARAGRAPHS:
            return None
        if _SYLLABUS_HEAD.match(paragraph) or _SYLLABUS_NOTICE.search(paragraph[:600]):
            return offset
    return None


def _body_start(text: str, anchor: int) -> int | None:
    """Offset of the first positively recognized court-start paragraph after the syllabus."""
    for offset, paragraph in _paragraphs(text):
        if offset <= anchor:
            continue
        head = paragraph[:HEAD_CHARS]
        if _is_court_start(head) and not _ROSTER.search(head):
            return offset
    return None


# -- the result for one record / one cluster ---------------------------------------------------


def attribute_record(type_code: str, text: str) -> Attribution:
    """Per-record attribution from the record's TYPE and text (no cluster context).

    Only a court-typed record (lead/unanimous) or a plurality (shown only labelled, Step 18d) can
    yield a span, and never beyond its court body:
    leading syllabus removed, cut at the first separate-writing cue found anywhere.
    """
    if not text.strip():
        return Attribution([], None, AttributionOutcome.EMPTY)
    role = writing_role(type_code)
    if role in (WritingRole.COURT, WritingRole.PLURALITY):
        base = 0
        anchor = _syllabus_anchor(text)
        if anchor is not None:
            start = _body_start(text, anchor)
            if start is None:
                return Attribution([], None, AttributionOutcome.SYLLABUS_NO_BODY)
            base = start
        cue = find_separate_writing(text[base:])
        end = len(text) if cue is None else base + len(text[base : base + cue.offset].rstrip())
        if end <= base:
            return Attribution([], None, AttributionOutcome.EMPTY)
        if anchor is not None:
            outcome = AttributionOutcome.TYPED_SYLLABUS_STRIPPED
        else:
            outcome = (
                AttributionOutcome.TYPED_WHOLE
                if cue is None
                else AttributionOutcome.TYPED_TRUNCATED
            )
        return Attribution(
            [Span(char_start=base, char_end=end)], WritingBasis.TYPED_BY_SOURCE, outcome
        )
    if role is WritingRole.COMBINED:
        return Attribution([], None, AttributionOutcome.COMBINED_NOT_AUTHORITY)
    return Attribution([], None, AttributionOutcome.NOT_AUTHORITY)


def attributable_spans(opinion_type: str, text: str) -> list[Span]:
    """Spans of ``text`` (normalized) that are the court's own writing, for ONE record."""
    return attribute_record(opinion_type, text).spans


def attribute_writings(
    writings: Sequence[Writing], *, completeness: Completeness = Completeness.UNKNOWN
) -> dict[int, Attribution]:
    """Attribution of every stored record of ONE cluster, with cluster context.

    A combined record is metadata-only whatever the context; the context only decides the reason
    recorded: typed siblings exist, or ``completeness`` is not PROVEN (the default is UNKNOWN: it
    is proven only by a canonical cluster manifest listing every sub-opinion, all of them stored).
    """
    out: dict[int, Attribution] = {}
    for w in writings:
        if writing_role(w.type) is WritingRole.COMBINED and w.text.strip():
            if any(o.opinion_id != w.opinion_id and is_typed(o.type) for o in writings):
                out[w.opinion_id] = Attribution(
                    [], None, AttributionOutcome.COMBINED_TYPED_SIBLINGS
                )
            elif completeness is not Completeness.PROVEN or len(writings) > 1:
                out[w.opinion_id] = Attribution(
                    [], None, AttributionOutcome.COMBINED_COMPLETENESS_UNKNOWN
                )
            else:
                out[w.opinion_id] = attribute_record(w.type, w.text)
            continue
        out[w.opinion_id] = attribute_record(w.type, w.text)
    return out


__all__ = [
    "Attribution",
    "Cue",
    "Writing",
    "attributable_spans",
    "attribute_record",
    "attribute_writings",
    "find_separate_writing",
    "first_separate_writing",
]
