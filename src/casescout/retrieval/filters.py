"""``SearchFilters``: the hard retrieval filters (ARCHITECTURE §6.1).

Derived from an ``Issue`` (forum + law type + date range) and intersected with the in-scope court
allowlist (``get_courts()``). Immutable. The same object produces the ``where`` clauses both
retrieval legs apply *before* ranking and the ``permits`` predicate used for the post-filter
assert and for re-filtering untrusted remote hits.

Court-set mapping (retrieval SCOPE only; precise binding status is Step 11, §12.2):

=================  =========================================================================
``law_type``       courts in scope
=================  =========================================================================
``FEDERAL``        scotus, ca11, ca5, flnd, flmd, flsd
``FLORIDA``        fla, fladistctapp; **plus** the federal set when the forum is FEDERAL
                   (federal courts applying Florida law under Erie)
``MIXED``          union of the two sets above
``UNKNOWN``        every in-scope court
=================  =========================================================================

The forum is never used to *narrow* the court set below what the law type needs: a Florida forum
still gets the federal set for a federal question (persuasive authority is retrieved and ranked
down later), and ``fl_district`` / ``federal_district`` are not filters (the Pardo rule and the
district-level binding rules live in Step 11, not in retrieval).

The ca5 cutoff (``CourtInfo.filed_before``, exclusive; ca5 covers only 1981-10-01 and earlier) is
enforced by option (b): any court with a cutoff is **removed from the main court set** and given
its own sub-query whose where-clause bounds ``date_filed`` below the cutoff. Why not a
post-filter drop (a)? Both legs would rank and truncate to 60 first, so post-cutoff ca5 chunks
(which are semantically close to pre-cutoff ca5 chunks) would burn top-60 slots and then vanish;
the cutoff must hold *before ranking* like every other filter. ``permits`` also checks the
cutoff, so the post-filter assert is a second independent line of defence.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any, Final, Self

from casescout.domain import CourtLevel, CourtSystem, Issue, LawType, get_courts

Where = Mapping[str, Any]

_FEDERAL_COURTS: Final = frozenset({"scotus", "ca11", "ca5", "flnd", "flmd", "flsd"})
_FLORIDA_COURTS: Final = frozenset({"fla", "fladistctapp"})


def date_int(d: date) -> int:
    """``date`` -> ``YYYYMMDD`` int, the ``date_filed`` metadata encoding."""
    return d.year * 10000 + d.month * 100 + d.day


def _court_set(law_type: LawType, forum_system: CourtSystem) -> frozenset[str]:
    if law_type is LawType.FEDERAL:
        return _FEDERAL_COURTS
    if law_type is LawType.FLORIDA:
        if forum_system is CourtSystem.FEDERAL:
            return _FLORIDA_COURTS | _FEDERAL_COURTS  # Erie
        return _FLORIDA_COURTS
    if law_type is LawType.MIXED:
        return _FEDERAL_COURTS | _FLORIDA_COURTS
    return frozenset(get_courts())  # UNKNOWN: everything in scope


@dataclass(frozen=True, slots=True)
class SearchFilters:
    """Hard filters: ``court_id IN court_ids`` AND ``date_filed`` in range AND court cutoffs."""

    court_ids: frozenset[str]
    date_from: int | None = None  # inclusive, YYYYMMDD
    date_to: int | None = None  # inclusive, YYYYMMDD

    def __post_init__(self) -> None:
        unknown = sorted(self.court_ids - set(get_courts()))
        if unknown:
            raise ValueError(f"courts outside the in-scope allowlist: {unknown}")
        for value in (self.date_from, self.date_to):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                raise ValueError("date bounds must be YYYYMMDD integers")
        if (
            self.date_from is not None
            and self.date_to is not None
            and self.date_from > self.date_to
        ):
            raise ValueError("date_from must be <= date_to")

    # -- construction ------------------------------------------------------------------

    @classmethod
    def of(
        cls,
        *,
        courts: Collection[str] | None = None,
        levels: Collection[CourtLevel] | None = None,
        systems: Collection[CourtSystem] | None = None,
        date_range: tuple[date, date] | None = None,
    ) -> Self:
        """Explicit filters. ``courts=None`` means every in-scope court; ``levels`` and
        ``systems`` narrow further. Unknown court ids raise ``ValueError``."""
        registry = get_courts()
        chosen = set(registry) if courts is None else set(courts)
        unknown = sorted(chosen - set(registry))
        if unknown:
            raise ValueError(f"courts outside the in-scope allowlist: {unknown}")
        if levels is not None:
            chosen = {c for c in chosen if registry[c].level in set(levels)}
        if systems is not None:
            chosen = {c for c in chosen if registry[c].system in set(systems)}
        lo, hi = (date_int(date_range[0]), date_int(date_range[1])) if date_range else (None, None)
        return cls(frozenset(chosen), lo, hi)

    @classmethod
    def from_issue(cls, issue: Issue, *, levels: Collection[CourtLevel] | None = None) -> Self:
        """Derive filters from the issue's forum, law type and date range (see module doc)."""
        return cls.of(
            courts=_court_set(issue.law_type, issue.forum.system),
            levels=levels,
            date_range=issue.date_range,
        )

    # -- derived -----------------------------------------------------------------------

    @property
    def cutoffs(self) -> dict[str, int]:
        """``court_id -> exclusive YYYYMMDD upper bound`` for in-scope courts that have one."""
        registry = get_courts()
        return {
            cid: date_int(registry[cid].filed_before)  # type: ignore[arg-type]
            for cid in sorted(self.court_ids)
            if registry[cid].filed_before is not None
        }

    @property
    def is_empty(self) -> bool:
        return not self.where_clauses()

    def _date_conditions(self) -> dict[str, int]:
        cond: dict[str, int] = {}
        if self.date_from is not None:
            cond["$gte"] = self.date_from
        if self.date_to is not None:
            cond["$lte"] = self.date_to
        return cond

    def where_clauses(self) -> tuple[dict[str, Any], ...]:
        """The sub-queries (a union of conjunctive where-clauses) each leg runs.

        One main clause for all courts without a cutoff, plus one clause per cutoff court (ca5)
        with ``date_filed < cutoff``. Clauses are court-disjoint, so results never overlap.
        Empty when nothing can match (no courts, or a date range wholly past every cutoff).
        """
        cutoffs = self.cutoffs
        clauses: list[dict[str, Any]] = []
        plain = sorted(self.court_ids - set(cutoffs))
        if plain:
            clause: dict[str, Any] = {"court_id": {"$in": plain}}
            if dates := self._date_conditions():
                clause["date_filed"] = dates
            clauses.append(clause)
        for court_id, cutoff in cutoffs.items():
            if self.date_from is not None and self.date_from >= cutoff:
                continue  # nothing before the cutoff can fall in the requested range
            clauses.append(
                {
                    "court_id": court_id,
                    "date_filed": {**self._date_conditions(), "$lt": cutoff},
                }
            )
        return tuple(clauses)

    def to_where(self) -> dict[str, Any]:
        """The single where-clause for these filters; raises when a cutoff court needs its own
        sub-query (use :meth:`where_clauses`, which is what the retriever uses)."""
        clauses = self.where_clauses()
        if len(clauses) != 1:
            raise ValueError(
                f"filters need {len(clauses)} sub-queries (cutoff courts); use where_clauses()"
            )
        return clauses[0]

    # -- predicate ---------------------------------------------------------------------

    def violation(self, metadata: Mapping[str, Any]) -> str | None:
        """Why ``metadata`` (a chunk's filter metadata) is NOT permitted, or ``None`` if it is.

        Missing or mistyped fields are violations: nothing is permitted by default.
        """
        court_id = metadata.get("court_id")
        if not isinstance(court_id, str) or court_id not in self.court_ids:
            return f"court_id {court_id!r} not in scope"
        filed = metadata.get("date_filed")
        if isinstance(filed, bool) or not isinstance(filed, int):
            return f"date_filed {filed!r} is missing or not an int"
        if self.date_from is not None and filed < self.date_from:
            return f"date_filed {filed} before {self.date_from}"
        if self.date_to is not None and filed > self.date_to:
            return f"date_filed {filed} after {self.date_to}"
        cutoff = self.cutoffs.get(court_id)
        if cutoff is not None and filed >= cutoff:
            return f"{court_id} chunk filed {filed} on/after cutoff {cutoff}"
        return None

    def permits(self, metadata: Mapping[str, Any]) -> bool:
        return self.violation(metadata) is None

    def describe(self) -> dict[str, Any]:
        """JSON-able summary for ``FilterAudit``."""
        return {
            "courts": sorted(self.court_ids),
            "date_from": self.date_from,
            "date_to": self.date_to,
            "cutoffs": self.cutoffs,
            "clauses": [dict(c) for c in self.where_clauses()],
        }
