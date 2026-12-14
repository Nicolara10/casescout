"""Self-check (ARCHITECTURE §7): pure retry criteria over the verified draft.

Retry when ANY of:

* ``FEW_VERIFIED``: a list (supporting or opposing) has fewer than 2 verified entries;
* ``HIGH_DROP_RATE``: more than 40% of the candidates that reached classification were dropped
  (the classifier or the verifier could not produce a verified passage for them; a NEUTRAL stance
  is a decision, not a drop);
* ``NO_BINDING_TOP5``: none of the top 5 ranked cases (both lists, by score) is ``BINDING`` or
  ``PRESUMPTIVELY_FOLLOWED``. SKIPPED when the user did not select their court: no forum-dependent
  status can then be stated, so retrying could only burn iterations and model budget chasing a
  status that can never appear (Step 18b, audit H5);
* ``LOW_RELEVANCE``: the best classifier relevance among the verified cases is below 0.5.

The criteria names are fixed codes: they (and the queries already tried) are all the planner is told
on a retry.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Final

from casescout.domain import BindingStatus, RankedCase, StanceResult

MIN_VERIFIED_PER_LIST: Final = 2
MAX_DROP_RATE: Final = 0.40
TOP_N_BINDING: Final = 5
MIN_BEST_RELEVANCE: Final = 0.5
_BINDINGISH: Final = frozenset({BindingStatus.BINDING, BindingStatus.PRESUMPTIVELY_FOLLOWED})


class Criterion(StrEnum):
    FEW_VERIFIED = "FEW_VERIFIED"
    HIGH_DROP_RATE = "HIGH_DROP_RATE"
    NO_BINDING_TOP5 = "NO_BINDING_TOP5"
    LOW_RELEVANCE = "LOW_RELEVANCE"


def failed_criteria(
    supporting: list[RankedCase],
    opposing: list[RankedCase],
    *,
    stances: Mapping[int, StanceResult],
    attempted: int,
    dropped: int,
    forum_confirmed: bool,
) -> list[Criterion]:
    """The failed criteria (empty = pass). ``attempted`` is the number of candidates that reached
    classification; ``dropped`` how many of them ended without a verified passage.
    ``forum_confirmed``: the user selected their court (required: there is no safe default)."""
    failed: list[Criterion] = []
    if len(supporting) < MIN_VERIFIED_PER_LIST or len(opposing) < MIN_VERIFIED_PER_LIST:
        failed.append(Criterion.FEW_VERIFIED)
    if attempted > 0 and dropped / attempted > MAX_DROP_RATE:
        failed.append(Criterion.HIGH_DROP_RATE)
    top = sorted(
        [*supporting, *opposing], key=lambda r: (-r.score, -r.case.cite_count, r.case.cluster_id)
    )[:TOP_N_BINDING]
    if forum_confirmed and not any(r.binding.status in _BINDINGISH for r in top):
        failed.append(Criterion.NO_BINDING_TOP5)
    best = max(
        (
            stances[r.case.cluster_id].relevance
            for r in [*supporting, *opposing]
            if r.case.cluster_id in stances
        ),
        default=0.0,
    )
    if best < MIN_BEST_RELEVANCE:
        failed.append(Criterion.LOW_RELEVANCE)
    return failed
