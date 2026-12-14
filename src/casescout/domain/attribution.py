"""Attribution of opinion text to "the opinion of the court" (ARCHITECTURE §8.3, Step 18c / audit H2).

This module is pure and holds the vocabulary plus the ONE read-side gate:

* :data:`ATTRIBUTION_VERSION`: bumped whenever the attribution rules change. A stored opinion whose
  ``attribution_version`` differs is STALE and yields no attributable text until
  ``python -m casescout.ingest reattribute`` recomputes it.
* :class:`WritingBasis`, the confidence tier of a stored span. The only tier is
  ``TYPED_BY_SOURCE``: the source filed this writing as its own typed record (``020lead`` or
  ``015unamimous``). A court span is NEVER cut out of an untyped ``010combined`` blob: that record
  is metadata-only under every setting, because where its dissent begins cannot be proven.
* :class:`AttributionPolicy`: the read-time policy object, injected from composition roots. Its one
  knob (Step 18d) is whether a PLURALITY writing may be displayed; it is, but only ever LABELLED as
  a plurality (the response carries the writing role; see ``domain.results.VerifiedExcerpt``).
* :func:`eligible_spans`: THE single chokepoint. Every consumer of attributable text (quote
  verifier, stance cache, good-law, statute selection, evals) calls it; nothing outside
  ``domain.attribution``, ``domain.cases`` (the field), ``store.metadata`` (persistence) and
  ``ingest`` (the writer) may read ``Opinion.attributable_spans`` (architecture test). It fails
  CLOSED: an outdated version, a missing tier, or a type that is not court authority returns ``[]``.

Authority by CourtListener ``type`` (see :func:`writing_role`):

====================================  =========================================================
``020lead`` / ``015unamimous``        COURT: the court's own writing (editorial syllabus removed)
``025plurality``                      PLURALITY: displayed (Step 18d), always LABELLED a plurality, and
                                      never an unlabelled binding holding
``030concurrence`` / ``040dissent``   SEPARATE: never the holding (retained and labelled)
``035concurrenceinpart``              SEPARATE: ambiguous (part majority, part not), so non-authority
``010combined``                       COMBINED: unknown or mixed; metadata-only, never authority
anything else                         OTHER: addendum, remittitur, ... never attributable
====================================  =========================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from casescout.domain.cases import Opinion
    from casescout.domain.spans import Span

ATTRIBUTION_VERSION: Final = 3  # 0 = a row written before attribution was versioned (legacy)

LEAD_TYPE: Final = "020lead"
UNANIMOUS_TYPE: Final = "015unamimous"  # misspelled upstream; match it exactly
PLURALITY_TYPE: Final = "025plurality"
COMBINED_TYPE: Final = "010combined"
SEPARATE_TYPES: Final = frozenset({"030concurrence", "035concurrenceinpart", "040dissent"})
# A "typed" writing is one the source labelled as a specific kind of writing (not combined/unknown).
UNTYPED: Final = frozenset({COMBINED_TYPE, "unrecognized"})


class WritingRole(StrEnum):
    COURT = "COURT"
    PLURALITY = "PLURALITY"
    SEPARATE = "SEPARATE"
    COMBINED = "COMBINED"
    OTHER = "OTHER"


def writing_role(type_code: str) -> WritingRole:
    """The authority role of a CourtListener ``type`` code (unknown codes are ``OTHER``)."""
    if type_code in (LEAD_TYPE, UNANIMOUS_TYPE):
        return WritingRole.COURT
    if type_code == PLURALITY_TYPE:
        return WritingRole.PLURALITY
    if type_code in SEPARATE_TYPES:
        return WritingRole.SEPARATE
    if type_code == COMBINED_TYPE:
        return WritingRole.COMBINED
    return WritingRole.OTHER


def is_typed(type_code: str) -> bool:
    """Did the source label this record as one specific kind of writing?"""
    return type_code not in UNTYPED


class WritingBasis(StrEnum):
    """Confidence tier of a stored attributable span (one tier: a heuristic split is never stored)."""

    TYPED_BY_SOURCE = "TYPED_BY_SOURCE"


class Completeness(StrEnum):
    """Is the stored set of a cluster's writings KNOWN to be all of them? ``UNKNOWN`` unless a
    canonical manifest proved it (fail closed)."""

    PROVEN = "PROVEN"
    UNKNOWN = "UNKNOWN"


class AttributionOutcome(StrEnum):
    """Why an opinion has (or has no) attributable span: for metrics, evals and operators."""

    TYPED_WHOLE = "TYPED_WHOLE"  # lead/unanimous, whole text, no separate-writing cue
    TYPED_TRUNCATED = "TYPED_TRUNCATED"  # cut at the first separate-writing cue
    TYPED_SYLLABUS_STRIPPED = (
        "TYPED_SYLLABUS_STRIPPED"  # leading editorial removed (may be cut too)
    )
    SYLLABUS_NO_BODY = "SYLLABUS_NO_BODY"  # syllabus-only, or the court body cannot be located
    COMBINED_NOT_AUTHORITY = "COMBINED_NOT_AUTHORITY"  # untyped record: metadata-only, always
    COMBINED_TYPED_SIBLINGS = "COMBINED_TYPED_SIBLINGS"  # ... and the cluster has typed siblings
    COMBINED_COMPLETENESS_UNKNOWN = "COMBINED_COMPLETENESS_UNKNOWN"  # ... and the set is unproven
    # LEGACY (rows written by Step 18c; no longer produced, kept so old rows still load). From
    # Step 18d a plurality is attributed like a court writing and shown with a plurality label.
    PLURALITY_WITHHELD = "PLURALITY_WITHHELD"
    NOT_AUTHORITY = "NOT_AUTHORITY"  # dissent / concurrence / addendum / unknown type
    EMPTY = "EMPTY"


@dataclass(frozen=True, slots=True)
class AttributionPolicy:
    """Read-time attribution policy. Built only in composition roots. Combined records are never
    authority under any setting. ``allow_plurality`` lets a ``025plurality`` writing be DISPLAYED
    (Step 18d); it is never displayed unlabelled: every excerpt carries its writing role."""

    allow_plurality: bool = True


DEFAULT_POLICY: Final = AttributionPolicy()


def excerpt_role(
    opinion: Opinion, policy: AttributionPolicy = DEFAULT_POLICY
) -> WritingRole | None:
    """The writing role an excerpt of ``opinion`` is shown under: COURT or PLURALITY (the latter only
    when the policy allows), else ``None``. Derived from the STORED record type, never from a draft.
    """
    role = writing_role(opinion.type)
    if role is WritingRole.COURT:
        return role
    if role is WritingRole.PLURALITY and policy.allow_plurality:
        return role
    return None


def eligible_spans(opinion: Opinion, policy: AttributionPolicy = DEFAULT_POLICY) -> list[Span]:
    """The spans of ``opinion`` that may be shown as the court's own writing. THE chokepoint.

    Empty (fail closed) unless ALL hold: the stored attribution version is current; the record's
    type is ``020lead``/``015unamimous`` (COURT) or, when ``policy.allow_plurality``, ``025plurality``
    (PLURALITY: displayed only with its label); and its tier is ``TYPED_BY_SOURCE``. The type is
    checked here too, so a stored row whose spans disagree with its type (a forged or buggy row,
    or a combined/dissent record) still yields nothing.
    """
    if opinion.attribution_version != ATTRIBUTION_VERSION:
        return []
    if excerpt_role(opinion, policy) is None:
        return []
    if opinion.writing_basis is not WritingBasis.TYPED_BY_SOURCE:
        return []
    return list(opinion.attributable_spans)


def court_spans(opinion: Opinion, policy: AttributionPolicy = DEFAULT_POLICY) -> list[Span]:
    """:func:`eligible_spans` restricted to the COURT's own writing: a plurality yields nothing.

    For consumers that treat the text as the COURT's act (a good-law treatment of another case,
    audit H3 follow-up): a plurality may be DISPLAYED, labelled, but its language is never the
    court's treatment and must not supply evidence, a verified-quote count, or a rank penalty."""
    if excerpt_role(opinion, policy) is not WritingRole.COURT:
        return []
    return eligible_spans(opinion, policy)


__all__ = [
    "court_spans",
    "ATTRIBUTION_VERSION",
    "COMBINED_TYPE",
    "DEFAULT_POLICY",
    "AttributionOutcome",
    "AttributionPolicy",
    "Completeness",
    "WritingBasis",
    "WritingRole",
    "eligible_spans",
    "excerpt_role",
    "is_typed",
    "writing_role",
]
