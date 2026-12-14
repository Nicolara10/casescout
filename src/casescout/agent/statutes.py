"""Federal statute resolution (ARCHITECTURE §11, §8.7): a ``FederalStatute`` is built ONLY from a
govinfo fetch (or, in local-only mode, from the local store the offline preload filled). Candidates
are U.S. Code citations found in the court's own writings, ranked by frequency, ties by citation.

H7 / Step 18a: NOTHING the planner wrote influences what is requested or in what order. The
planner's ``statute_hints`` used to break ties among equally frequent statutes, which let a
model-authored string change the outbound request sequence; that tie-break is gone. What can
travel is a ``(title, section)`` pair found in the corpus itself, and every section must fit the
strict U.S. Code grammar ``SECTION`` (digits, up to 4 lowercase letters, an optional hyphenated
tail: ``1983``, ``1396a``, ``78j-1``, ``2000e-2``), which leaves no room for prose.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import Final, Protocol

from casescout.domain import CURRENT_STATUTE_PARSER, FederalStatute
from casescout.domain.usc import SECTION, StatuteKey, count_usc, parse_usc, valid_section
from casescout.sources.errors import SourceError
from casescout.sources.models import UscSection

log = logging.getLogger(__name__)

MAX_STATUTE_CANDIDATES: Final = 5

__all__ = [
    "MAX_STATUTE_CANDIDATES",
    "SECTION",
    "StatuteKey",
    "StatuteSource",
    "StoredStatuteSource",
    "parse_usc",
    "rank_candidates",
    "resolve",
    "to_federal_statute",
    "valid_section",
]


def rank_candidates(texts: Iterable[str], limit: int = MAX_STATUTE_CANDIDATES) -> list[StatuteKey]:
    """Statutes to fetch: those cited in ``texts`` (the court's own writings), most frequent first,
    ties broken by ``(title, section)``. A pure function of the corpus text: the planner's hints
    are deliberately not an input (see the module docstring)."""
    ranked = sorted(count_usc(texts).items(), key=lambda kv: (-kv[1], kv[0]))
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
        out.append(to_federal_statute(got))
    return out, failed


def to_federal_statute(got: UscSection) -> FederalStatute:
    """``FederalStatute`` from a parsed section, carrying edition, ``current_through`` and the
    parser provenance."""
    return FederalStatute.from_section(got)


class StoredStatuteSource:
    """``StatuteSource`` over the local store (local-only sources mode): no client, no request.

    ``store`` needs only ``get_statute(title, section)`` (``MetadataStore``; the ingest
    ``statutes`` step fills it). A section the preload never saw, or one stored by an older
    parser, is simply ``None``: the statute is omitted, exactly as a section govinfo does not have.
    Currency (``edition_year``, ``current_through``) and ``retrieved_at`` are the stored ones."""

    def __init__(self, store: StatuteStore) -> None:
        self._store = store

    def get_usc_section(
        self, title: int, section: str, *, include_notes: bool = True
    ) -> UscSection | None:
        got = self._store.get_statute(title, section)
        if got is None or got.parser is not CURRENT_STATUTE_PARSER or got.edition_year is None:
            return None
        return UscSection(
            title=got.title,
            section=got.section,
            heading=got.heading,
            text=got.text,
            edition_year=got.edition_year,
            current_through=got.current_through,
            source_url=got.source_url,
            retrieved_at=got.retrieved_at,
            parser=got.parser.value,
        )


class StatuteStore(Protocol):
    def get_statute(self, title: int, section: str) -> FederalStatute | None: ...
