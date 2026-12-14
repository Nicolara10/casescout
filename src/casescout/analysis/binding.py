"""Binding status of a case for the user's forum (ARCHITECTURE §12.2). Pure: domain only.

.. warning::
   **DESIGN READING OF DOCTRINE, PENDING FLORIDA-PRACTITIONER SIGN-OFF.** Every table cell below
   is the architecture's reading of the controlling rules (Pardo, Erie, prior-panel, Bonner,
   vertical stare decisis), not a verified statement of law. ``graph/goodlaw.py``'s
   ``court_can_overrule`` (Step 8) is reviewed with it. Nothing here is legal advice.

``assess(case, issue)`` maps (forum, law type, court, precedential status, district) to a
``BindingAssessment`` (status + :class:`BasisCode` + :class:`ConditionCode`\\ s). It never uses a
weight, an LLM, or I/O, and it is independent of ``authority.authority_weight``.

Rules that apply everywhere
---------------------------
* FORUM PROVENANCE GATE (Step 18b, audit H5; INPUT PROVENANCE, not doctrine). Every table below is
  read ONLY when ``Issue.forum_provenance`` is ``USER_SELECTED``: the user chose their court from
  the in-scope list. A forum the model inferred from the description (or none) yields UNDETERMINED
  / ``FORUM_NOT_CONFIRMED`` (no conditions) for EVERY case, with NO exception: a published U.S.
  Supreme Court decision on a federal question is UNDETERMINED too until a court is selected. The
  tables themselves (including SCOTUS binding on a federal question once a forum IS selected) are
  unchanged by this gate.
  ATTORNEY / DESIGN QUESTION (deferred): treating SCOTUS-on-a-federal-question as forum-INDEPENDENT
  is DEFERRED. It needs a signal INDEPENDENT of the planner (``law_type`` is model-inferred) that
  the holding resolves the federal question, plus attorney sign-off. Until then we fail closed.
* Inter-district conflict state is ALWAYS "unchecked" in the MVP (no conflict detection), so the
  Pardo row can never resolve to BINDING (it yields UNDETERMINED + ``INTER_DISTRICT_CONFLICT_UNCHECKED``).
* ``UNDETERMINED`` (+ ``INSUFFICIENT_INPUT``) whenever a needed input is unknown: an unmodeled
  forum, a court id outside the registry, an unknown forum district (where DCA/trial comparisons
  need it), or a would-be-binding case whose precedential status is neither Published nor
  Unpublished.
* Non-precedential (``PrecedentialStatus.UNPUBLISHED``): any cell that would be BINDING,
  PRESUMPTIVELY_FOLLOWED, or district-dependent becomes PERSUASIVE / ``NON_PRECEDENTIAL``. Cells
  that are already PERSUASIVE keep their own basis. (Unpublished 11th Cir. is the §12.2 example.)
* ``law_type`` MIXED or UNKNOWN: both the Florida-law and federal-question branches are
  evaluated; the result is returned only if the branches AGREE on the status, else UNDETERMINED
  / ``INSUFFICIENT_INPUT``. On agreement the federal-question basis is reported (``NON_PRECEDENTIAL``
  preferred if either branch produced it; ASSUMPTION A9) and the conditions of both branches are
  unioned (more caveats, never fewer).
* District identity: the 6th DCA (2023) redrew the districts, so a decision attributed to the 6th
  district but filed before 2023-01-01 has an inconsistent district identity and is treated as
  "unknown district". A missing ``Case.fl_district`` is "unknown district" too.

Forum groups and cell index (``§12.2 [G.row]``; each branch below carries its tag)
-----------------------------------------------------------------------------------
Group 1, Florida TRIAL court in known district D (``_state_trial``):

====== ============================================= ============================ ================================
Tag    Court                                         Florida law                  Federal question
====== ============================================= ============================ ================================
1.1    ``fla``                                       BINDING (SAME_SYSTEM_SUP.)   BINDING (+SUBJECT_TO_SCOTUS)
1.2    DCA of district D                             BINDING (OWN_DISTRICT_DCA)   BINDING (+SUBJECT_TO_SCOTUS)
1.3    DCA of another / unknown district             UNDETERMINED                 UNDETERMINED
                                                     (OTHER_OR_UNKNOWN_DISTRICT   (+INTER_DISTRICT_CONFLICT_UNCHECKED,
                                                     _DCA, +INTER_DISTRICT_...)   +SUBJECT_TO_SCOTUS)
1.4    ``scotus``                                    PERSUASIVE (NOT_BINDING)     BINDING (SCOTUS_FEDERAL_QUESTION)
1.5    ``ca11``, ``ca5``, ``flnd/flmd/flsd``         PERSUASIVE (NOT_BINDING)     PERSUASIVE (NOT_BINDING)
====== ============================================= ============================ ================================

Group 2, other Florida forums:

====== ============================================= ============================ ================================
Tag    Forum / court                                 Florida law                  Federal question
====== ============================================= ============================ ================================
2.1    DCA forum: ``fla``                            BINDING (SAME_SYSTEM_SUP.)   BINDING (+SUBJECT_TO_SCOTUS)
2.2    DCA forum: the forum DCA's own decisions      BINDING (OWN_DISTRICT_DCA)   BINDING (+SUBJECT_TO_SCOTUS)
2.3    DCA forum: sister DCA                         PERSUASIVE (SISTER_DCA)      PERSUASIVE (SISTER_DCA)
2.4    DCA forum: ``scotus`` / federal courts        as rows 1.4 / 1.5 (EXTENSION: §12.2 does not list these; the
                                                     rows depend only on the forum being a state court)
2.5    ``fla`` forum: ``scotus``                     UNDETERMINED                 BINDING (SCOTUS_FEDERAL_QUESTION)
2.6    ``fla`` forum: everything else                UNDETERMINED                 UNDETERMINED
====== ============================================= ============================ ================================

Group 3, federal forum (Florida district court or 11th Cir.):

====== ============================================= ============================ ================================
Tag    Court                                         Florida law (Erie)           Federal question
====== ============================================= ============================ ================================
3.1    ``scotus``                                    PERSUASIVE (NOT_BINDING)     BINDING (SCOTUS_FEDERAL_QUESTION)
3.2    ``ca11`` (published)                          BINDING (CIRCUIT_PRIOR_PANEL BINDING (CIRCUIT_PRIOR_PANEL)
                                                     +ABSENT_INTERVENING_STATE_
                                                     AUTHORITY)
3.3    ``ca5`` filed before 1981-10-01 (Bonner)      as 3.2                       as 3.2
3.4    ``fla``                                       BINDING (ERIE_STATE_AUTH.)   PERSUASIVE (NOT_BINDING)
3.5    DCA (any district)                            PRESUMPTIVELY_FOLLOWED       PERSUASIVE (NOT_BINDING)
                                                     (ERIE_STATE_AUTHORITY
                                                     +ABSENT_CONTRARY_STATE_HIGH_
                                                     COURT_INDICATION)
3.6    ``flnd/flmd/flsd`` (and ca5 on/after cutoff)  PERSUASIVE (NOT_BINDING)     PERSUASIVE (NOT_BINDING)
====== ============================================= ============================ ================================

Review register (grep these tags; each also appears at its code site)
----------------------------------------------------------------------
Tags: ``§12.2 [x.y]`` = a cell of the architecture's table (a design reading). ``EXTENSION`` =
behavior §12.2 does not state. ``ASSUMPTION`` = an input or scope assumption. ``PRACTITIONER-REVIEW``
= doctrine the encoding handles safely (UNDETERMINED/persuasive, never over-claiming) but whose
legal correctness a Florida practitioner must check.

* EXTENSION E1: row 2.4. §12.2 does not say how scotus or federal courts rank in a DCA forum; they
  are read as rows 1.4 / 1.5 (the rows depend only on the forum being a state court).
* REMOVED (Step 18b, audit H5): former ASSUMPTIONS A1 (a federal APPELLATE forum is the 11th Cir.)
  and A2 (a federal forum with no ``federal_district`` sits in the 11th Cir.). A federal forum is
  now modeled only with a confirmed in-scope district (``flnd``/``flmd``/``flsd``) or
  ``federal_circuit == "ca11"``; anything else is unspecified and UNDETERMINED. This is strictly
  more conservative. ATTORNEY QUESTION (a), FYI: confirm the removal. The labels A1/A2 are retired,
  not reused.
* ASSUMPTION A3: a federal TRIAL forum whose ``federal_district`` is missing or is not a registry
  district court is out of scope / unspecified (UNDETERMINED).
* ASSUMPTION A4: a federal SUPREME forum (SCOTUS itself) is out of scope (UNDETERMINED). It can be
  It is not a selectable forum (``ForumChoice`` has no SCOTUS member; SCOTUS is only ever a CASE's
  court), so this row is reachable only by constructing a ``Forum`` directly.
* ATTORNEY QUESTION (c), design question for the Florida-practitioner review: every status,
  including a published SCOTUS federal-question decision, stays UNDETERMINED until the user selects
  a court. SCOTUS-as-forum-independent is deferred (see the provenance gate above); the attorney may
  relax it later once a planner-independent signal exists.
* ASSUMPTION A5: a court id outside the registry (e.g. a Florida circuit or county court) cannot
  be assessed (UNDETERMINED).
* ASSUMPTION A6: when a cell would bind, any precedential status other than Published or
  Unpublished (Unknown, Errata, Separate, In-chambers, Relating-to) cannot be shown to bind
  (UNDETERMINED). CourtListener maps unrecognized statuses to Unknown, so this is conservative.
* ASSUMPTION A7: ``BasisCode.INSUFFICIENT_INPUT`` is reused for "forum modeled as UNDETERMINED in
  the MVP" (row 2.6) and for MIXED/UNKNOWN branch disagreement; the starter set has nothing more
  specific.
* ASSUMPTION A8: ``ca11`` on Florida law (Erie) uses ``CIRCUIT_PRIOR_PANEL`` (+
  ``ABSENT_INTERVENING_STATE_AUTHORITY``); ``ERIE_STATE_AUTHORITY`` is reserved for ``fla`` and
  DCA authority in a federal forum.
* ASSUMPTION A9: MIXED/UNKNOWN agreement reports the federal-question basis, EXCEPT that
  ``NON_PRECEDENTIAL`` is preferred if either branch produced it (so the explanation never loses
  it); conditions are the union of both branches.
* ASSUMPTION A10: the non-precedential rule is applied BEFORE district checks: an unpublished
  decision is PERSUASIVE / ``NON_PRECEDENTIAL`` whether or not its district or the forum's
  district is known, and whatever the Pardo conflict state would have been.
* ASSUMPTION A11: a case from a district court of appeal whose own district is unknown, or whose
  ``fl_district`` is 6 but filed before 2023-01-01 (no 6th DCA existed), is "unknown district".
* PRACTITIONER-REVIEW P1: a pre-2023 2nd or 5th DCA decision in a 6th-district forum is treated
  as a sister-DCA decision (PERSUASIVE in a DCA forum) or a Pardo case (UNDETERMINED in a trial
  court).
* PRACTITIONER-REVIEW P2: in a 2nd-district forum, a pre-2023 2nd DCA decision counts as
  own-district even if it arose from counties that moved to the 6th DCA in 2023 (the district
  number is treated as the court's identity).
* PRACTITIONER-REVIEW P3: rows 1.3 / 1.5 / 3.3: Pardo (other-district DCA); state courts not bound
  by lower federal courts; Bonner (pre-1981-10-01 5th Cir.) with an exclusive date cutoff.
* PRACTITIONER-REVIEW P4: a post-cutoff ``ca5`` decision is PERSUASIVE (NOT_BINDING_COURT) in
  every forum modeled here.
* PRACTITIONER-REVIEW P5: every other cell and every condition code (the whole §12.2 reading).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from enum import Enum, auto
from typing import Final

from casescout.domain import (
    BasisCode,
    BindingAssessment,
    BindingStatus,
    Case,
    ConditionCode,
    CourtInfo,
    CourtLevel,
    CourtSystem,
    Forum,
    ForumProvenance,
    Issue,
    LawType,
    PrecedentialStatus,
    get_courts,
)

# Conflict state is ALWAYS unchecked in the MVP (§12.2); kept as a named constant so the
# Pardo rows read as a deliberate rule, not an omission.
INTER_DISTRICT_CONFLICT_CHECKED: Final = False

# The 6th DCA began on 2023-01-01; before that no decision can carry district 6 (§12.2 notes).
SIXTH_DCA_FIRST_DAY: Final = date(2023, 1, 1)
SIXTH_DISTRICT: Final = 6

_SCOTUS: Final = "scotus"
_CA11: Final = "ca11"
_CA5: Final = "ca5"
_FLA: Final = "fla"

_B = BindingStatus
_X = BasisCode
_C = ConditionCode


@dataclass(frozen=True, slots=True)
class _Cell:
    """One table cell: a status, why, and its caveats."""

    status: BindingStatus
    basis: BasisCode
    conditions: tuple[ConditionCode, ...] = ()


# Shared cells.
_INSUFFICIENT: Final = _Cell(_B.UNDETERMINED, _X.INSUFFICIENT_INPUT)
_NOT_BINDING: Final = _Cell(_B.PERSUASIVE, _X.NOT_BINDING_COURT)
_NON_PRECEDENTIAL: Final = _Cell(_B.PERSUASIVE, _X.NON_PRECEDENTIAL)
_SCOTUS_FQ: Final = _Cell(_B.BINDING, _X.SCOTUS_FEDERAL_QUESTION)


class _Group(Enum):
    STATE_TRIAL = auto()
    STATE_DCA = auto()
    STATE_SUPREME = auto()
    FEDERAL = auto()


class _Kind(Enum):
    """The case's court, reduced to the distinctions §12.2 draws."""

    FLA = auto()
    DCA = auto()
    SCOTUS = auto()
    CIRCUIT_BINDING = auto()  # ca11, or ca5 filed before its cutoff (Bonner)
    CIRCUIT_OTHER = auto()  # ca5 on/after the cutoff
    FEDERAL_DISTRICT = auto()


class _Prec(Enum):
    PRECEDENTIAL = auto()  # Published
    NON_PRECEDENTIAL = auto()  # Unpublished
    UNCLEAR = auto()  # Errata, Separate, In-chambers, Relating-to, Unknown


class _Relation(Enum):
    SAME = auto()
    OTHER = auto()
    UNKNOWN = auto()  # case district missing, or inconsistent with its date


_FORUM_NOT_CONFIRMED: Final = _Cell(_B.UNDETERMINED, _X.FORUM_NOT_CONFIRMED)


def assess(case: Case, issue: Issue) -> BindingAssessment:
    """§12.2: the binding status of ``case`` for ``issue``'s forum and law type. Pure.

    Forum provenance gate (Step 18b, audit H5): the tables are consulted only for a forum the user
    SELECTED. Otherwise the result is UNDETERMINED / ``FORUM_NOT_CONFIRMED`` with no conditions, for
    every case (no exception; see the module docstring)."""
    if issue.forum_provenance is not ForumProvenance.USER_SELECTED:
        return _to_assessment(_FORUM_NOT_CONFIRMED)
    # Branches in a fixed order: federal question first, so its basis is the one reported when
    # MIXED/UNKNOWN branches agree.
    if issue.law_type is LawType.FEDERAL:
        laws = (LawType.FEDERAL,)
    elif issue.law_type is LawType.FLORIDA:
        laws = (LawType.FLORIDA,)
    else:  # MIXED, UNKNOWN: every applicable branch must agree (§12.2)
        laws = (LawType.FEDERAL, LawType.FLORIDA)
    cells = [_cell_for(case, issue.forum, law) for law in laws]
    if len(cells) == 1:
        return _to_assessment(cells[0])
    if len({cell.status for cell in cells}) != 1:
        return _to_assessment(_INSUFFICIENT)  # ASSUMPTION A7: no more specific BasisCode exists
    # ASSUMPTION A9: federal-question basis, but NON_PRECEDENTIAL wins if either branch has it.
    basis = cells[0].basis
    if any(cell.basis is _X.NON_PRECEDENTIAL for cell in cells):
        basis = _X.NON_PRECEDENTIAL
    conditions: list[ConditionCode] = []
    for cell in cells:
        conditions.extend(c for c in cell.conditions if c not in conditions)
    return _to_assessment(_Cell(cells[0].status, basis, tuple(conditions)))


def _to_assessment(cell: _Cell) -> BindingAssessment:
    return BindingAssessment(status=cell.status, basis=cell.basis, conditions=list(cell.conditions))


def _cell_for(case: Case, forum: Forum, law: LawType) -> _Cell:
    """The §12.2 cell for one branch (``law`` is FEDERAL or FLORIDA)."""
    courts = get_courts()
    court = courts.get(case.court_id)
    group = _forum_group(forum, courts)
    if court is None or group is None:
        # ASSUMPTION A5 (court outside the registry) / A3, A4 (forum not modeled)
        return _INSUFFICIENT
    kind = _court_kind(court, case)
    prec = _precedential(case)
    federal_q = law is LawType.FEDERAL
    if group is _Group.STATE_TRIAL:
        return _state_trial(kind, case, forum, federal_q, prec)
    if group is _Group.STATE_DCA:
        return _state_dca(kind, case, forum, federal_q, prec)
    if group is _Group.STATE_SUPREME:
        return _state_supreme(kind, federal_q, prec)
    return _federal(kind, federal_q, prec)


# -- classification helpers ---------------------------------------------------------------------


def _forum_group(forum: Forum, courts: Mapping[str, CourtInfo]) -> _Group | None:
    """Which §12.2 forum group applies, or None when the forum is not modeled / unspecified."""
    if forum.system is CourtSystem.FLORIDA:
        return {
            CourtLevel.TRIAL: _Group.STATE_TRIAL,
            CourtLevel.APPELLATE: _Group.STATE_DCA,
            CourtLevel.SUPREME: _Group.STATE_SUPREME,
        }[forum.level]
    if forum.level is CourtLevel.SUPREME:
        return None  # ASSUMPTION A4: SCOTUS as the forum is out of scope
    if forum.level is CourtLevel.TRIAL:
        district = None if forum.federal_district is None else courts.get(forum.federal_district)
        if (
            district is None
            or district.system is not CourtSystem.FEDERAL
            or district.level is not CourtLevel.TRIAL
        ):
            return None  # ASSUMPTION A3: missing or not a federal district court we model
        return _Group.FEDERAL
    # Federal APPELLATE: only a confirmed ``ca11`` is modeled. (Removed, Step 18b: a federal forum
    # with no district / no circuit used to be assumed to sit in the 11th Cir.)
    if forum.federal_circuit == _CA11 and _CA11 in courts:
        return _Group.FEDERAL
    return None


def _court_kind(court: CourtInfo, case: Case) -> _Kind:
    if court.system is CourtSystem.FLORIDA:
        return _Kind.FLA if court.level is CourtLevel.SUPREME else _Kind.DCA
    if court.level is CourtLevel.SUPREME:
        return _Kind.SCOTUS
    if court.level is CourtLevel.TRIAL:
        return _Kind.FEDERAL_DISTRICT
    # Federal appellate. The 11th Cir. always binds in-circuit; a circuit with a ``filed_before``
    # cutoff (ca5, Bonner) binds only for decisions before it.
    # PRACTITIONER-REVIEW P3 (Bonner, exclusive cutoff) / P4 (post-cutoff ca5 is only persuasive).
    if court.filed_before is None:
        return _Kind.CIRCUIT_BINDING
    return _Kind.CIRCUIT_BINDING if case.date_filed < court.filed_before else _Kind.CIRCUIT_OTHER


def _precedential(case: Case) -> _Prec:
    if case.precedential_status is PrecedentialStatus.PUBLISHED:
        return _Prec.PRECEDENTIAL
    if case.precedential_status is PrecedentialStatus.UNPUBLISHED:
        return _Prec.NON_PRECEDENTIAL
    return _Prec.UNCLEAR


def _gate(prec: _Prec, cell: _Cell) -> _Cell:
    """§12.2 non-precedential rule, applied to every cell that could exceed PERSUASIVE.

    Unpublished -> PERSUASIVE / NON_PRECEDENTIAL (persuasive at most, whatever the district or
    conflict state would have said). A status that is neither Published nor Unpublished cannot be
    shown to bind -> UNDETERMINED / INSUFFICIENT_INPUT.
    """
    if prec is _Prec.NON_PRECEDENTIAL:
        return _NON_PRECEDENTIAL  # ASSUMPTION A10: before any district / conflict check
    if prec is _Prec.UNCLEAR:
        return _INSUFFICIENT  # ASSUMPTION A6
    return cell


def _relation(forum_district: int, case: Case) -> _Relation:
    """Is the case's DCA the forum's own district? (see the district-identity rule above)"""
    # ASSUMPTION A11 (unknown / inconsistent district); PRACTITIONER-REVIEW P1, P2: the district
    # NUMBER is the court's identity, so a pre-2023 2nd DCA decision is "own" in a 2nd-district
    # forum (P2) and a pre-2023 2nd/5th DCA decision is "other" in a 6th-district forum (P1).
    if case.fl_district is None:
        return _Relation.UNKNOWN
    if case.fl_district == SIXTH_DISTRICT and case.date_filed < SIXTH_DCA_FIRST_DAY:
        return _Relation.UNKNOWN  # no 6th DCA before 2023: district identity is inconsistent
    return _Relation.SAME if case.fl_district == forum_district else _Relation.OTHER


def _with_scotus(federal_q: bool, status: BindingStatus, basis: BasisCode) -> _Cell:
    """A BINDING-style cell that carries SUBJECT_TO_SCOTUS on federal questions only."""
    return _Cell(status, basis, (_C.SUBJECT_TO_SCOTUS,) if federal_q else ())


# -- group 1: Florida trial court ---------------------------------------------------------------


def _state_trial(kind: _Kind, case: Case, forum: Forum, federal_q: bool, prec: _Prec) -> _Cell:
    if kind is _Kind.FLA:  # §12.2 [1.1]
        return _gate(prec, _with_scotus(federal_q, _B.BINDING, _X.SAME_SYSTEM_SUPREME_COURT))
    if kind is _Kind.DCA:
        if forum.fl_district is None:  # own vs other cannot be told: input missing
            return _gate(prec, _INSUFFICIENT)
        relation = _relation(forum.fl_district, case)
        if relation is _Relation.SAME:  # §12.2 [1.2] trial courts follow their own DCA
            return _gate(prec, _with_scotus(federal_q, _B.BINDING, _X.OWN_DISTRICT_DCA))
        # §12.2 [1.3] other or unknown district: Pardo binds only absent inter-district conflict,
        # and conflict is unchecked, so UNDETERMINED with the condition shown. (PRACTITIONER-REVIEW P3)
        conditions = [_C.INTER_DISTRICT_CONFLICT_UNCHECKED]
        if federal_q:
            conditions.append(_C.SUBJECT_TO_SCOTUS)
        pardo = _Cell(_B.UNDETERMINED, _X.OTHER_OR_UNKNOWN_DISTRICT_DCA, tuple(conditions))
        return _gate(prec, pardo)
    return _vertical_federal_authority(kind, federal_q, prec)


def _vertical_federal_authority(kind: _Kind, federal_q: bool, prec: _Prec) -> _Cell:
    """§12.2 [1.4]/[1.5], reused by DCA forums as EXTENSION E1 ([2.4]): federal courts in a
    STATE-court forum. PRACTITIONER-REVIEW P3 ([1.5]: state courts are not bound by lower federal
    courts)."""
    if kind is _Kind.SCOTUS:  # [1.4] binds on federal questions only
        return _gate(prec, _SCOTUS_FQ) if federal_q else _NOT_BINDING
    # [1.5] ca11, ca5, flnd/flmd/flsd: state courts are not bound by lower federal courts.
    return _NOT_BINDING


# -- group 2: other Florida forums --------------------------------------------------------------


def _state_dca(kind: _Kind, case: Case, forum: Forum, federal_q: bool, prec: _Prec) -> _Cell:
    if kind is _Kind.FLA:  # §12.2 [2.1]
        return _gate(prec, _with_scotus(federal_q, _B.BINDING, _X.SAME_SYSTEM_SUPREME_COURT))
    if kind is _Kind.DCA:
        if forum.fl_district is None:
            return _gate(prec, _INSUFFICIENT)  # own vs sister cannot be told
        relation = _relation(forum.fl_district, case)
        if relation is _Relation.SAME:  # §12.2 [2.2] the forum DCA's own decisions
            return _gate(prec, _with_scotus(federal_q, _B.BINDING, _X.OWN_DISTRICT_DCA))
        if relation is _Relation.OTHER:  # §12.2 [2.3] DCAs are not bound by each other
            return _Cell(_B.PERSUASIVE, _X.SISTER_DCA)
        return _gate(prec, _INSUFFICIENT)  # case district unknown/inconsistent: own or sister?
    return _vertical_federal_authority(kind, federal_q, prec)  # [2.4] EXTENSION E1, see docstring


def _state_supreme(kind: _Kind, federal_q: bool, prec: _Prec) -> _Cell:
    if kind is _Kind.SCOTUS and federal_q:  # §12.2 [2.5]
        return _gate(prec, _SCOTUS_FQ)
    return _INSUFFICIENT  # §12.2 [2.6] everything else is UNDETERMINED in the MVP


# -- group 3: federal forum ---------------------------------------------------------------------


def _federal(kind: _Kind, federal_q: bool, prec: _Prec) -> _Cell:
    if kind is _Kind.SCOTUS:  # §12.2 [3.1]
        return _gate(prec, _SCOTUS_FQ) if federal_q else _NOT_BINDING
    if kind is _Kind.CIRCUIT_BINDING:  # §12.2 [3.2] ca11 (published); [3.3] ca5 pre-Bonner cutoff
        # Prior-panel rule. On Florida law (Erie) a published Eleventh Circuit holding binds
        # absent intervening Florida authority. ASSUMPTION A8: basis stays CIRCUIT_PRIOR_PANEL.
        if federal_q:
            return _gate(prec, _Cell(_B.BINDING, _X.CIRCUIT_PRIOR_PANEL))
        erie = _Cell(_B.BINDING, _X.CIRCUIT_PRIOR_PANEL, (_C.ABSENT_INTERVENING_STATE_AUTHORITY,))
        return _gate(prec, erie)
    if kind is _Kind.FLA:  # §12.2 [3.4]
        if federal_q:
            return _NOT_BINDING
        return _gate(prec, _Cell(_B.BINDING, _X.ERIE_STATE_AUTHORITY))
    if kind is _Kind.DCA:  # §12.2 [3.5]
        if federal_q:
            return _NOT_BINDING
        presumptive = _Cell(
            _B.PRESUMPTIVELY_FOLLOWED,
            _X.ERIE_STATE_AUTHORITY,
            (_C.ABSENT_CONTRARY_STATE_HIGH_COURT_INDICATION,),
        )
        return _gate(prec, presumptive)
    return (
        _NOT_BINDING  # §12.2 [3.6] district courts (not binding even in-district), ca5 post-cutoff
    )
