"""U.S. Code citation parsing (pure, stdlib only). Shared by the agent (which statutes to show) and
the ingest ``statutes`` preload (which statutes to store for local-only sources), so both read the
SAME strict grammar: what can ever be requested from govinfo is a ``(title, section)`` pair that
fits ``SECTION``, found in the corpus text itself.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Iterator
from typing import Final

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


def iter_usc_keys(text: str) -> Iterator[StatuteKey]:
    """Every valid ``(title, section)`` citation in ``text``, in order, repeats included."""
    for match in _USC.finditer(text):
        title = int(match.group("title"))
        section = match.group("section").rstrip(".-")
        if 1 <= title <= 54 and valid_section(section):
            yield title, section


def parse_usc(text: str) -> list[StatuteKey]:
    """Every ``(title, section)`` U.S. Code citation in ``text``, in order, deduplicated."""
    return list(dict.fromkeys(iter_usc_keys(text)))


def count_usc(texts: Iterable[str]) -> Counter[StatuteKey]:
    counts: Counter[StatuteKey] = Counter()
    for text in texts:
        counts.update(iter_usc_keys(text))
    return counts
