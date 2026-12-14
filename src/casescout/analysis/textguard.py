"""Free-text guard (ARCHITECTURE §8.5). Pure: stdlib, ``domain`` and ``eyecite`` (lazy) only.

``scan(text, known_names)`` flags the three ways free text can smuggle in invented authority:

1. ``CITATION``: any reporter case citation eyecite finds (full ``100 F.3d 200`` or short
   ``100 F.3d at 205``). Statute and ``Id.`` cites are not case authority and are not flagged.
2. ``CASE_NAME``: ``X v. Y``, ``In re X``, ``Ex parte X`` (``State v. X`` is an ``X v. Y``) whose name
   does not EXACTLY match one of ``known_names`` (the candidates' stored names) after
   normalization (NFKC, case-folded, straight quotes, collapsed whitespace, ``vs.`` = ``v.``). A
   known name may be followed by more text (``Smith v. Jones, Inc.``), and a leading Bluebook
   signal (``See``, ``Cf.``, ``Under the``...) is not part of the name; nothing else is forgiven,
   so ``Bob Smith v. Jones`` is flagged when only ``Smith v. Jones`` is known.
3. ``QUOTE``: ANY double quotation mark, straight or curly (``"``, ``“``, ``”``, ``„``, ``«``, ``»``).
   Matching marks are flagged as one span from the opening to the closing mark so ``redact``
   removes the quoted words too; an unmatched mark (or a pair further apart than
   ``MAX_QUOTE_SPAN``) is flagged on its own. Single quotes are apostrophes and are not flagged.

``UNSCANNED``: text beyond ``MAX_TEXT_CHARS`` is never parsed, so it is flagged as a whole (fail
closed: a guard that silently ignores the tail would pass anything placed there).

``redact`` replaces every flagged span (overlaps merged) with a placeholder. The guard flags; it
never decides what is true, and it cannot see an invented case written in a way none of the
patterns describe (no ``v.``, no reporter cite, no quotation marks): the closed-world verifier,
not this guard, is what keeps such a case out of a ``ResearchResponse``. This guard is for the
baseline comparison (§14) and DEBUG surfaces.

Bounded on hostile input: text is capped, eyecite runs over bounded overlapping windows cut at
whitespace (it is super-linear on one huge string), and every regex quantifier is bounded.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from casescout.domain.loglock import silence_eyecite_logs

# Anti-DoS cap on the text parsed (same as ``graph.extract``); the rest is flagged UNSCANNED.
MAX_TEXT_CHARS: Final = 1_000_000
WINDOW_CHARS: Final = 20_000
OVERLAP_CHARS: Final = 300
PARAGRAPH_SLACK: Final = 2_000
MAX_QUOTE_SPAN: Final = 3_000
DEFAULT_PLACEHOLDER: Final = "[redacted]"

_WHITESPACE = re.compile(r"\s")
_QUOTE_MARKS: Final = '"“”„‟«»'
_QUOTE_RE = re.compile(f"[{_QUOTE_MARKS}]")

# One party-name token: a capitalized word (letters, digits, and the punctuation names carry).
_WORD = r"[A-Z][A-Za-z0-9'’&.\-]{0,40}"
_CONNECTOR = r"(?:of|the|and|for|de|del|la|ex|rel\.|&)"
# 1-8 tokens, a lowercase connector allowed between two capitalized words. Every repetition begins
# with a mandatory space and the word classes are disjoint, so there is no ambiguous backtracking.
# A party never runs on into the next caption (``In re X and In re Y``).
_NEXT_CAPTION = r"(?!(?:In|Ex)[ ]+(?:re|parte)\b)"
_PARTY = rf"{_WORD}(?:[ ]+(?:{_CONNECTOR}[ ]+)?{_NEXT_CAPTION}{_WORD}){{0,7}}"
_V_NAME = re.compile(
    rf"(?<![A-Za-z0-9'’])(?P<left>{_PARTY})[ ]+(?P<v>vs?\.?)[ ]+(?P<right>{_PARTY})"
)
_PREFIX_NAME = re.compile(
    rf"(?<![A-Za-z0-9'’])(?P<left>(?:[Ii]n[ ]+re|[Ee]x[ ]+parte)[ ]+{_PARTY})"
)
_TOKEN = re.compile(r"\S+")
_ABBREVIATIONS = frozenset(
    [
        "inc",
        "corp",
        "co",
        "ltd",
        "llc",
        "llp",
        "lp",
        "jr",
        "sr",
        "no",
        "nos",
        "assn",
        "assoc",
        "dept",
        "bros",
        "ins",
        "mfg",
        "natl",
        "intl",
        "st",
        "dr",
        "mr",
        "mrs",
        "ms",
        "mt",
        "ft",
        "bd",
        "comm'n",
        "comm",
        "cty",
        "ctr",
        "univ",
        "fed",
        "fla",
        "ala",
        "ga",
        "miss",
        "tenn",
    ]
)
_SIGNAL_WORD = re.compile(r"([A-Za-z.,']{1,12})[ ]+")
# Leading words that introduce a citation and are not part of the case name.
_SIGNALS = frozenset(
    [
        "see",
        "also",
        "cf",
        "cf.",
        "accord",
        "but",
        "compare",
        "contra",
        "under",
        "per",
        "in",
        "the",
        "and",
        "as",
        "citing",
        "e.g.",
        "e.g",
        "i.e.",
        "see,",
        "also,",
        "however,",
        "thus,",
        "hence,",
        "so,",
        "then,",
        "if,",
        "when,",
        "where,",
        "because",
    ]
)


class FlagKind(StrEnum):
    CITATION = "CITATION"
    CASE_NAME = "CASE_NAME"
    QUOTE = "QUOTE"
    UNSCANNED = "UNSCANNED"


@dataclass(frozen=True, slots=True)
class TextFlag:
    """One flagged span: ``text == original[start:end]``."""

    kind: FlagKind
    start: int
    end: int
    text: str


def normalize_name(name: str) -> str:
    """Comparison form of a case name (see module docstring)."""
    text = unicodedata.normalize("NFKC", name).casefold()
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"\bvs\.?(?=\s)", "v.", text)
    text = re.sub(r"\bv(?=\s)", "v.", text)
    return " ".join(text.split()).rstrip(" ,;:.")


def scan(text: str, known_names: Iterable[str]) -> list[TextFlag]:
    """Every flagged span in ``text``, sorted by position."""
    known = _known(known_names)
    body = text[:MAX_TEXT_CHARS]
    flags: list[TextFlag] = []
    flags.extend(_citation_flags(body))
    flags.extend(_name_flags(body, known))
    flags.extend(_quote_flags(body))
    if len(text) > MAX_TEXT_CHARS:
        flags.append(_flag(FlagKind.UNSCANNED, text, MAX_TEXT_CHARS, len(text)))
    flags.sort(key=lambda f: (f.start, f.end, f.kind))
    return flags


def redact(text: str, known_names: Iterable[str], *, placeholder: str = DEFAULT_PLACEHOLDER) -> str:
    """``text`` with every flagged span (overlaps and touching spans merged) replaced."""
    out: list[str] = []
    cursor = 0
    for start, end in _merge((f.start, f.end) for f in scan(text, known_names)):
        out.append(text[cursor:start])
        out.append(placeholder)
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def _merge(spans: Iterable[tuple[int, int]]) -> Iterator[tuple[int, int]]:
    current: tuple[int, int] | None = None
    for start, end in sorted(spans):
        if current is not None and start <= current[1]:
            current = (current[0], max(current[1], end))
            continue
        if current is not None:
            yield current
        current = (start, end)
    if current is not None:
        yield current


def _flag(kind: FlagKind, text: str, start: int, end: int) -> TextFlag:
    return TextFlag(kind=kind, start=start, end=end, text=text[start:end])


# -- citations (eyecite) --------------------------------------------------------------------------


def _citation_flags(text: str) -> list[TextFlag]:
    from eyecite import get_citations  # lazy: eyecite loads its reporter database on import
    from eyecite.models import FullCaseCitation, ShortCaseCitation

    silence_eyecite_logs()  # it would log matched (model-written) text at WARNING

    spans: set[tuple[int, int]] = set()
    for offset, window in _windows(text):
        for cite in get_citations(window):
            if isinstance(cite, FullCaseCitation | ShortCaseCitation):
                start, end = cite.span()
                spans.add((offset + start, offset + end))
    return [_flag(FlagKind.CITATION, text, s, e) for s, e in sorted(spans)]


def _windows(text: str) -> Iterator[tuple[int, str]]:
    """``(offset, piece)`` of at most ``WINDOW_CHARS``, cut at a paragraph break within
    ``PARAGRAPH_SLACK`` of the limit, else at whitespace, else hard. Consecutive windows overlap
    by ``OVERLAP_CHARS`` and start on a token boundary, so a citation straddling a cut appears
    whole in the next window (duplicate spans collapse). Pieces are never blank (eyecite raises
    on empty input). Total work is linear in ``len(text)``."""
    start, end = 0, len(text)
    while start < end:
        stop = min(start + WINDOW_CHARS, end)
        if stop < end:
            cut = text.rfind("\n", max(start, stop - PARAGRAPH_SLACK), stop)
            if cut <= start:
                cut = _last_space(text, start, stop)
            if cut > start:
                stop = cut + 1
        piece = text[start:stop]
        if piece.strip():
            yield start, piece
        if stop >= end:
            break
        back = max(stop - OVERLAP_CHARS, start + 1)
        boundary = _WHITESPACE.search(text, back, stop)
        start = boundary.start() + 1 if boundary else stop


def _last_space(text: str, start: int, stop: int) -> int:
    for i in range(stop - 1, start - 1, -1):
        if text[i].isspace():
            return i
    return -1


# -- case names -----------------------------------------------------------------------------------


# TODO(post-12, §14 baseline precision): normalize whitespace in the text with an offset map so a
# case name broken across lines/odd spacing is compared exactly; today such a name is flagged.
# Documented gap: single-quoted quotations (``'like this'``) are not flagged: a single quote is
# also the apostrophe, so flagging it would flag ordinary prose. Double quotes only.
def _known(names: Iterable[str]) -> list[re.Pattern[str]]:
    """One compiled pattern per stored name; a name matches in the text exactly (tokens in order,
    any whitespace between them, ``v``/``v.``/``vs.`` interchangeable, straight/curly apostrophes)
    and must start at a word boundary."""
    patterns: list[re.Pattern[str]] = []
    for name in dict.fromkeys(normalize_name(n) for n in names if isinstance(n, str)):
        tokens = name.split()
        if not tokens:
            continue
        parts = []
        for token in tokens:
            if token in {"v", "v.", "vs", "vs."}:
                parts.append(r"vs?\.?")
            else:
                parts.append(re.escape(token).replace("'", "['’]"))
        patterns.append(
            re.compile(r"(?<![A-Za-z0-9])" + r"\s+".join(parts) + r"(?![A-Za-z0-9])", re.IGNORECASE)
        )
    return patterns


def _name_flags(text: str, known: list[re.Pattern[str]]) -> list[TextFlag]:
    # start -> furthest end of a known name beginning there
    occurrences: dict[int, int] = {}
    for pattern in known:
        for m in pattern.finditer(text):
            occurrences[m.start()] = max(occurrences.get(m.start(), 0), m.end())
    flags: list[TextFlag] = []
    # ``A v. B v. C`` and ``In re X and In re Y``: resume inside the previous match so a name that
    # overlaps the end of the last one is still seen (each position is scanned a bounded number of
    # times, so the loop stays linear).
    pos = 0
    while (match := _V_NAME.search(text, pos)) is not None:
        start = _after_sentence_end(text, match.start("left"), match.end("left"))
        start = _after_signals(text, start, match.end("left"))
        end = _before_sentence_end(text, match.start("right"), match.end("right"))
        if not _is_known(text, occurrences, start, end):
            flags.append(_flag(FlagKind.CASE_NAME, text, start, end))
        pos = match.start("right")
    pos = 0
    while (match := _PREFIX_NAME.search(text, pos)) is not None:
        end = _before_sentence_end(text, match.start("left"), match.end("left"))
        if not _is_known(text, occurrences, match.start("left"), end):
            flags.append(_flag(FlagKind.CASE_NAME, text, match.start("left"), end))
        pos = match.start("left") + 1
    return flags


def _is_known(text: str, occurrences: dict[int, int], start: int, end: int) -> bool:
    """The name at ``text[start:end]`` is a known name: one begins exactly there and covers all of
    it. Extra name words after it (``Smith v. Jones Fabricated Co.``, ``Jonesville``) make it a
    different caption; only a possessive (``Jones's``) may follow."""
    known_end = occurrences.get(start)
    if known_end is None:
        return False
    return end <= known_end or text[known_end:end] in {"'s", "’s"}


def _ends_sentence(token: str) -> bool:
    """A word ending in a period that is not a name abbreviation (``Inc.``, ``N.A.``, ``Jr.``)."""
    if not token.endswith("."):
        return False
    stem = token[:-1]
    return "." not in stem and stem.casefold() not in _ABBREVIATIONS


def _after_sentence_end(text: str, start: int, end: int) -> int:
    """Start of the name after the last sentence boundary inside ``text[start:end]``."""
    cut = start
    for match in _TOKEN.finditer(text, start, end):
        if match.end() < end and _ends_sentence(match.group()):
            cut = match.end()
    while cut < end and text[cut] == " ":
        cut += 1
    return cut


def _before_sentence_end(text: str, start: int, end: int) -> int:
    """End of the name: at the first sentence-ending word (its period is not part of the name)."""
    for match in _TOKEN.finditer(text, start, end):
        if _ends_sentence(match.group()):
            return match.end() - 1
    return end


def _after_signals(text: str, start: int, end: int) -> int:
    """Index where the case name proper begins: skips leading signal words (``See``, ``Under the``)
    but never the whole left party."""
    position = start
    while True:
        match = _SIGNAL_WORD.match(text, position, end)
        if match is None or match.group(1).casefold() not in _SIGNALS or match.end() >= end:
            return position
        position = match.end()


# -- quotation marks ------------------------------------------------------------------------------


def _quote_flags(text: str) -> list[TextFlag]:
    marks = [m.start() for m in _QUOTE_RE.finditer(text)]
    flags: list[TextFlag] = []
    i = 0
    while i < len(marks):
        if i + 1 < len(marks) and marks[i + 1] - marks[i] <= MAX_QUOTE_SPAN:
            flags.append(_flag(FlagKind.QUOTE, text, marks[i], marks[i + 1] + 1))
            i += 2
        else:
            flags.append(_flag(FlagKind.QUOTE, text, marks[i], marks[i] + 1))
            i += 1
    return flags


__all__ = [
    "DEFAULT_PLACEHOLDER",
    "MAX_TEXT_CHARS",
    "FlagKind",
    "TextFlag",
    "normalize_name",
    "redact",
    "scan",
]
