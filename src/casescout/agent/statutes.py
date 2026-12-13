"""Federal statute resolution (ARCHITECTURE §11, §8.7): a ``FederalStatute`` is built ONLY from a
govinfo fetch. Candidates are U.S. Code citations found in the court's own writings (ranked by
frequency) plus the planner's ``statute_hints``. A hint that does not resolve is dropped.

H7: nothing the planner wrote reaches govinfo as text. A hint is parsed locally into ``(title,
section)`` and only that pair travels, but a loose section token could still carry ~30 characters of
injected situation text. Two defenses: (1) every section must fit the strict U.S. Code grammar
``SECTION`` (digits, up to 4 lowercase letters, an optional hyphenated tail: ``1983``, ``1396a``,
``78j-1``, ``2000e-2``), which leaves no room for prose; (2) a HINT is sent only if the same
``(title, section)`` also occurs in the court's own writing of a top case (corroboration), so the
planner can reorder statutes the corpus already cites but cannot make us request an arbitrary one.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Final, Protocol

from casescout.domain import FederalStatute
from casescout.sources.errors import SourceError
from casescout.sources.models import UscSection

log = logging.getLogger(__name__)

MAX_STATUTE_CANDIDATES: Final = 5

# "42 U.S.C. § 1983", "42 USC 1983(a)", "42 U.S.C. §§ 1981". The section token stops at "(" and at a
# sentence-ending period; a decimal part ("1396a-1.5") is kept.
_USC = re.compile(
    r"\b(?P<title>\d{1,2})\s+U\.?\s?S\.?\s?C\.?(?:\s*§§?|\s+[Ss]ec(?:tions?|\.))?\s*"
    r"(?P<section>\d[0-9A-Za-z\-]*(?:\.\d[0-9A-Za-z\-]*)*)"
)

StatuteKey = tuple[int, str]

# Real sections: 1983, 1331, 1396a, 78j-1, 2000e-2, 6851-1. No uppercase, no dots, no free text.
SECTION: Final = re.compile(r"^\d{1,5}[a-z]{0,4}(?:-\d{1,3}[a-z]{0,2})?$")


def valid_section(section: str) -> bool:
    return SECTION.fullmatch(section) is not None


def parse_usc(text: str) -> list[StatuteKey]:
    """Every ``(title, section)`` U.S. Code citation in ``text``, in order, deduplicated."""
    seen: dict[StatuteKey, None] = {}
    for match in _USC.finditer(text):
        title = int(match.group("title"))
        section = match.group("section").rstrip(".-")
        if 1 <= title <= 54 and valid_section(section):
            seen.setdefault((title, section))
    return list(seen)


def rank_candidates(
    hints: Iterable[str], texts: Iterable[str], limit: int = MAX_STATUTE_CANDIDATES
) -> list[StatuteKey]:
    """Statutes to fetch: those cited in ``texts`` (the court's own writings), most frequent first;
    among equals, a statute the planner also hinted comes first. A hint that no text cites is NOT
    returned (see the module docstring)."""
    counts: Counter[StatuteKey] = Counter()
    for text in texts:
        for match in _USC.finditer(text):
            title = int(match.group("title"))
            section = match.group("section").rstrip(".-")
            if 1 <= title <= 54 and valid_section(section):
                counts[(title, section)] += 1
    hinted = {key for hint in hints for key in parse_usc(hint)}
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0] not in hinted, kv[0]))
    return [key for key, _n in ranked][:limit]


class StatuteSource(Protocol):
    """The slice of ``GovinfoClient`` that statute resolution calls."""

    def get_usc_section(
        self, title: int, section: str, *, include_notes: bool = True
    ) -> UscSection | None: ...


def resolve(
    source: StatuteSource, candidates: Sequence[StatuteKey]
) -> tuple[list[FederalStatute], bool]:
    """``(statutes, any_failed)``. Only sections govinfo returned WITH text are kept; a section
    that does not exist (``None``), has no text (repealed/omitted), or fails to fetch is dropped.
    ``any_failed`` is True only for fetch errors (so a notice can say some could not be retrieved).
    """
    out: list[FederalStatute] = []
    failed = False
    for title, section in candidates:
        try:
            got = source.get_usc_section(title, section)
        except (SourceError, ValueError) as exc:
            log.info("statute %s U.S.C. %s not retrieved: %s", title, section, type(exc).__name__)
            failed = True
            continue
        if got is None or not got.text.strip():
            continue
        out.append(
            FederalStatute(
                title=got.title,
                section=got.section,
                heading=got.heading,
                text=got.text,
                source_url=got.source_url,
                retrieved_at=got.retrieved_at,
            )
        )
    return out, failed
