"""Free citation extraction: find reporter citations in opinion text and resolve them locally.

Uses ``eyecite`` (imported lazily) to find full case citations (``347 U.S. 483``), normalizes each
to ``(volume, reporter, page)`` and looks it up in the store's own-citation index. Only citations
that resolve to a case we *hold* produce an edge, so the local graph contains edges among stored
cases only (ARCHITECTURE §2.1: outbound edges are free).

Reporter normalization: eyecite is asked for the canonical edition ``short_name`` (``S.Ct.`` ->
``S. Ct.``, ``So.2d`` -> ``So. 2d``), the spelling CourtListener stores; an ambiguous reporter
(``B.R.`` can name two editions) is tried under each edition. The store lookup also ignores
spaces in the reporter as a fallback. A citation eyecite rewrites to a spelling we do not store
(e.g. ``Fla. L. Weekly S`` -> ``Fla. L. Weekly Supp.``) simply fails to resolve and is dropped.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from casescout.domain import Opinion
from casescout.domain.loglock import silence_eyecite_logs
from casescout.store import MetadataStore

# Anti-DoS cap on the text handed to the parser (a real opinion is well under 1M characters).
MAX_TEXT_CHARS = 1_000_000
# eyecite spends ~3 ms per citation and slows super-linearly on one huge string, so the text is
# parsed in windows cut at paragraph/space boundaries; total work is then linear in the input.
WINDOW_CHARS = 20_000
OVERLAP_CHARS = 300
PARAGRAPH_SLACK = 2_000
_WHITESPACE = re.compile(r"\s")

CitationTuple = tuple[str, str, str]


def extract_citation_keys(text: str) -> set[CitationTuple]:
    """Normalized ``(volume, reporter, page)`` of every full case citation in ``text``."""
    return set().union(*extract_citation_groups(text))


def extract_citation_groups(text: str) -> list[frozenset[CitationTuple]]:
    """One group per full case citation in ``text``, in order and de-duplicated. A group holds the
    citation's alternative normalized keys (eyecite may read one reporter spelling as several
    editions): the citation is real if ANY of its keys is. Lets a caller tell "every citation in
    this string resolves" from "some citation in it does"."""
    from eyecite import get_citations  # lazy: eyecite loads its reporter database on import
    from eyecite.models import FullCaseCitation

    silence_eyecite_logs()  # it would log matched (possibly model-written) text at WARNING

    groups: list[frozenset[CitationTuple]] = []
    for window in _windows(text[:MAX_TEXT_CHARS]):
        for cite in get_citations(window):
            keys: set[CitationTuple] = set()
            _add_keys(keys, cite, FullCaseCitation)
            group = frozenset(keys)
            if group and group not in groups:
                groups.append(group)
    return groups


# What may sit BESIDE a recognized reporter cite in a citation field without being unaccounted-for
# text. The residue between (and around) the cites must be: separators, "and"/"see"/"also", AT MOST
# ONE pin cite ("305", "at 305", "305-07") and at most one short court/year parenthetical
# ("(11th Cir. 2005)") per gap, in that order. Anything else is unconsumed material, so
# "100 F.3d 301, 999 999" and "100 F.3d 301, 12, 2024" are NOT fully consumed.
_PIN = r"(?:at )?\d{1,5}(?!\d)(?: ?[-\u2013] ?\d{1,5}(?!\d))?"
_PAREN = re.compile(r"\([A-Za-z0-9.' ]{1,30}\)")
_CONNECTIVE = r"(?:and|see|also)(?![A-Za-z])"
_SEPARATORS = re.compile(r"[\s,;]+")
# After separators are collapsed to one space: connectives, at most one pin, connectives. Each part
# starts with a distinct character class and is bounded, so matching is linear in the gap.
_WORDS = re.compile(rf"(?:{_CONNECTIVE} ?)*(?:{_PIN})?(?: ?{_CONNECTIVE})*", re.IGNORECASE)


def _benign(residue: str) -> bool:
    """``residue`` (one gap of a citation field) is only separators, connectives, at most one pin
    cite and at most one court/year parenthetical."""
    parens = _PAREN.findall(residue)
    if len(parens) > 1:
        return False
    rest = _PAREN.sub(" ", residue)
    collapsed = _SEPARATORS.sub(" ", rest).strip()
    return _WORDS.fullmatch(collapsed) is not None


@dataclass(frozen=True)
class CitationCover:
    """The reporter cites found in a (short) citation FIELD and whether the field is ENTIRELY
    accounted for. ``fully_consumed`` is False when any material remains beside the recognized
    full case citations: an unrecognized reporter ("999 F.9th 999"), prose, a short/``id.``/statute
    cite or any other unsupported form. A caller verifying a model-written citation must treat
    that as unverifiable, since the extractor silently ignores what it cannot parse."""

    groups: list[frozenset[CitationTuple]]
    fully_consumed: bool


def citation_cover(text: str) -> CitationCover:
    """Like :func:`extract_citation_groups`, plus whether ``text`` is wholly consumed by the cites
    (plus benign pin cites / parentheticals / separators). Text longer than one parser window is
    never fully consumed (a citation field is short; a long one is not a citation)."""
    from eyecite import get_citations  # lazy: eyecite loads its reporter database on import
    from eyecite.models import FullCaseCitation

    silence_eyecite_logs()  # it would log matched (possibly model-written) text at WARNING

    if not text.strip() or len(text) > WINDOW_CHARS:
        return CitationCover([], False)
    groups: list[frozenset[CitationTuple]] = []
    spans: list[tuple[int, int]] = []
    for cite in get_citations(text):
        if not isinstance(cite, FullCaseCitation):
            continue  # short/supra/id/statute/unknown: stays in the residue
        keys: set[CitationTuple] = set()
        _add_keys(keys, cite, FullCaseCitation)
        if keys:
            groups.append(frozenset(keys))
            spans.append(cite.span())
        # a blank-page cite gives no keys and its text stays in the residue
    residue, cursor = [], 0
    for start, end in sorted(spans):
        residue.append(text[cursor:start])
        cursor = max(cursor, end)
    residue.append(text[cursor:])
    return CitationCover(
        [g for i, g in enumerate(groups) if g not in groups[:i]],
        bool(groups) and all(_benign(gap) for gap in residue),
    )


def _windows(text: str) -> Iterator[str]:
    """Pieces of at most ``WINDOW_CHARS``, cut at a paragraph break if one lies within
    ``PARAGRAPH_SLACK`` chars of the limit, else at the last whitespace (any Unicode space, so
    ``\\t``, ``\\r`` and ``\\xa0`` count), else hard at the limit.

    Consecutive windows overlap by ``OVERLAP_CHARS`` and start on a token boundary, so a citation
    straddling a cut appears whole in the next window (duplicates collapse in the key set).
    Pieces are never blank: eyecite raises on empty input.
    """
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
            yield piece
        if stop >= end:
            break
        # Back up for the overlap, then forward to the next token boundary; always progress.
        back = max(stop - OVERLAP_CHARS, start + 1)
        boundary = _WHITESPACE.search(text, back, stop)
        start = boundary.start() + 1 if boundary else stop


def _last_space(text: str, start: int, stop: int) -> int:
    """Index of the last whitespace character in ``text[start:stop]``, or -1."""
    for i in range(stop - 1, start - 1, -1):
        if text[i].isspace():
            return i
    return -1


def _add_keys(keys: set[CitationTuple], cite: Any, full_case: type) -> None:
    if not isinstance(cite, full_case):
        return  # short/supra/id cites point at a full citation already in the text
    volume = str(cite.groups.get("volume") or "").strip()
    page = str(cite.groups.get("page") or "").strip()
    if not volume or not page:  # blank-page cites ("123 U.S. ___") cannot resolve
        return
    editions = {e.short_name for e in cite.all_editions if e.short_name}
    if not editions:
        reporter = str(cite.corrected_reporter() or "").strip()
        editions = {reporter} if reporter else set()
    keys.update((volume, reporter, page) for reporter in editions)


def extract_cited_clusters(store: MetadataStore, opinion: Opinion) -> set[int]:
    """Cluster IDs (in our corpus) that ``opinion`` cites by reporter citation.

    The opinion's own cluster is excluded (a case does not cite itself, and a dissent citing its
    own majority is the same case).
    """
    cited: set[int] = set()
    for volume, reporter, page in sorted(extract_citation_keys(opinion.text)):
        cluster_id = store.cluster_by_citation(volume, reporter, page)
        if cluster_id is not None and cluster_id != opinion.cluster_id:
            cited.add(cluster_id)
    return cited
