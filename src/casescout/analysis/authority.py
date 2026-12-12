"""Court-authority weight for ranking (ARCHITECTURE §12.1). Pure: domain (and ``binding``) only.

.. warning::
   ``authority_weight`` is a TUNABLE RANKING HEURISTIC. **It is not a statement of law** and must
   never be shown as one: what the user is told about authority is the ``BindingAssessment``
   from :func:`casescout.analysis.binding.assess` (a design reading pending Florida-practitioner
   sign-off). The weights only decide display order and are pinned by ``tests/test_analysis_authority.py``.

The weight is looked up from the case's binding status for the user's forum and the case's court
level, so the shared "how authoritative is this court here?" notion lives in ONE place (``binding``)
and is not re-derived. Relationship to Step 8: ``graph/goodlaw.py::court_can_overrule`` ranks courts
(SUPREME > APPELLATE > TRIAL, same-system, ``ca11`` over ``ca5``) to decide whose "overruled"
language counts; that is a different question (can court X overrule court Y) and is unchanged.
Both use the same level order (SUPREME > APPELLATE > TRIAL), so the two never disagree about which
court outranks which; this module does not import ``graph`` (analysis stays pure).

Tiers (highest first)::

    1.00  BINDING, supreme court            (e.g. fla in a Florida forum, scotus on a federal question)
    0.90  BINDING, appellate court          (own-district DCA, ca11 prior-panel)
    0.80  BINDING, trial court              (not reachable from the §12.2 tables; kept for totality)
    0.75  PRESUMPTIVELY_FOLLOWED            (DCA on Florida law in a federal forum)
    0.55  UNDETERMINED                      (could bind; inputs or the MVP cannot say)
    0.50  PERSUASIVE, supreme court
    0.40  PERSUASIVE, appellate court
    0.30  PERSUASIVE, trial court
    0.20  ANY unpublished case              (non-precedential; whatever its basis or status)
    0.10  court outside the in-scope registry

Review tags. ASSUMPTION W1: every weight is a tunable ranking heuristic, NOT law (§12.1); none is
shown to the user. ASSUMPTION W2: an unpublished case takes the non-precedential weight whatever
its binding basis (an unpublished sister DCA must not outrank an unpublished own-district DCA);
it still ranks above a court outside the registry. ASSUMPTION W3: UNDETERMINED outranks persuasive
authority, because it may bind. PRACTITIONER-REVIEW: the relative order of the tiers (e.g. that a
presumptively-followed DCA outranks an UNDETERMINED Pardo case) is a judgment about ordering only.

``UNDETERMINED`` sits above persuasive authority on purpose: such a case may bind (e.g. the Pardo
row), so it must not be buried below cases that certainly do not.
"""

from __future__ import annotations

from typing import Final

from casescout.analysis.binding import assess
from casescout.domain import (
    BasisCode,
    BindingAssessment,
    BindingStatus,
    Case,
    CourtLevel,
    Issue,
    PrecedentialStatus,
    get_courts,
)

# Pinned by tests. Keyed by (status, court level) for the tiers that depend on level.
BINDING_WEIGHTS: Final[dict[CourtLevel, float]] = {
    CourtLevel.SUPREME: 1.00,
    CourtLevel.APPELLATE: 0.90,
    CourtLevel.TRIAL: 0.80,
}
PRESUMPTIVELY_FOLLOWED_WEIGHT: Final = 0.75
UNDETERMINED_WEIGHT: Final = 0.55
PERSUASIVE_WEIGHTS: Final[dict[CourtLevel, float]] = {
    CourtLevel.SUPREME: 0.50,
    CourtLevel.APPELLATE: 0.40,
    CourtLevel.TRIAL: 0.30,
}
NON_PRECEDENTIAL_WEIGHT: Final = 0.20
OUT_OF_SCOPE_WEIGHT: Final = 0.10


def authority_weight(
    case: Case, issue: Issue, assessment: BindingAssessment | None = None
) -> float:
    """Ranking weight in ``(0, 1]`` for ``case`` in ``issue``'s forum. Deterministic and pure.

    ``assessment`` may be passed to avoid recomputing ``binding.assess`` (it must be that function's
    result for the same case and issue).
    """
    court = get_courts().get(case.court_id)
    if court is None:
        return OUT_OF_SCOPE_WEIGHT
    result = assessment if assessment is not None else assess(case, issue)
    if case.precedential_status is PrecedentialStatus.UNPUBLISHED:
        return NON_PRECEDENTIAL_WEIGHT  # ASSUMPTION W2: before the basis/status tiers
    status = result.status
    if status is BindingStatus.BINDING:
        return BINDING_WEIGHTS[court.level]
    if status is BindingStatus.PRESUMPTIVELY_FOLLOWED:
        return PRESUMPTIVELY_FOLLOWED_WEIGHT
    if status is BindingStatus.PERSUASIVE:
        if result.basis is BasisCode.NON_PRECEDENTIAL:  # defensive: also covered by W2 above
            return NON_PRECEDENTIAL_WEIGHT
        return PERSUASIVE_WEIGHTS[court.level]
    return UNDETERMINED_WEIGHT
