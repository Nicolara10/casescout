"""The ``/compare`` result (ARCHITECTURE §14): CaseScout beside a naive RAG baseline.

TRUST BOUNDARY. This module is the whole of what ``/compare`` may say about the baseline, and it
admits NO baseline-authored text:

* a baseline item that did not verify is a :class:`BaselineRedaction`: a failure category (an enum)
  and the fixed string :data:`REDACTED_PLACEHOLDER` (a ``Literal``, so no other string validates);
* a baseline item that verified is a :class:`BaselineVerifiedItem`: a stored ``Case`` (store
  metadata) and a ``SourceSpan`` (the stored opinion's own text), plus the baseline's claimed
  stance as a two-value enum. Nothing the baseline wrote is carried over;
* everything else is a count.

The evals layer builds these from the store, and re-checks them before returning
(``evals.failures.guard_report``).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Final, Literal, Self

from pydantic import Field, model_validator

from casescout.domain.base import DomainModel
from casescout.domain.cases import Case
from casescout.domain.results import ResearchResponse, UsageSummary
from casescout.domain.spans import SourceSpan

REDACTED_PLACEHOLDER: Final = "[redacted: unverified authority]"


class FailureCategory(StrEnum):
    """Why a baseline item is unusable. Declaration order IS the precedence order: an item that
    fails several ways is counted once, under the FIRST category it fails (see
    ``evals.failures.classify_item``)."""

    NONEXISTENT_CITATION = "nonexistent_citation"
    UNKNOWN_CASE_NAME = "unknown_case_name"
    UNVERIFIABLE_QUOTE = "unverifiable_quote"
    DISSENT_SOURCED = "dissent_sourced"
    OUT_OF_JURISDICTION = "out_of_jurisdiction"


# Invented authority: the cited case, its name or its quote does not exist as claimed. A
# dissent-sourced quote is real text under the wrong writer, and an out-of-jurisdiction case is
# real and verified but not one CaseScout would have kept; neither is "fabricated".
FABRICATED_CATEGORIES: Final = frozenset(
    {
        FailureCategory.NONEXISTENT_CITATION,
        FailureCategory.UNKNOWN_CASE_NAME,
        FailureCategory.UNVERIFIABLE_QUOTE,
    }
)


class BaselineStance(StrEnum):
    """What the baseline CLAIMED about a verified case. It is the baseline's own (unchecked) claim,
    shown as a two-value enum; CaseScout's stance comes from its classifier, not from this."""

    SUPPORTING = "supporting"
    OPPOSING = "opposing"


class BaselineRedaction(DomainModel):
    category: FailureCategory
    text: Literal[REDACTED_PLACEHOLDER] = REDACTED_PLACEHOLDER  # type: ignore[valid-type]


class BaselineVerifiedItem(DomainModel):
    case: Case  # store metadata, never the baseline's name or citation
    passage: SourceSpan  # the stored opinion's own text, verified as a majority passage
    claimed_stance: BaselineStance


class BaselineReport(DomainModel):
    items_total: int = Field(ge=0)
    verified: list[BaselineVerifiedItem] = Field(default_factory=list)
    redacted: list[BaselineRedaction] = Field(default_factory=list)
    # Every category is present (zero included) so a reader never has to guess.
    failure_counts: dict[FailureCategory, int]
    # Items in FABRICATED_CATEGORIES: the baseline's invented-authority tally.
    fabricated_authority: int = Field(ge=0)
    usage: UsageSummary = Field(default_factory=UsageSummary)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if set(self.failure_counts) != set(FailureCategory):
            raise ValueError("failure_counts must hold every category")
        if any(n < 0 for n in self.failure_counts.values()):
            raise ValueError("failure_counts cannot be negative")
        if self.items_total != len(self.verified) + len(self.redacted):
            raise ValueError("items_total must equal verified + redacted")
        by_category = {c: 0 for c in FailureCategory}
        for item in self.redacted:
            by_category[item.category] += 1
        if by_category != self.failure_counts:
            raise ValueError("failure_counts must match the redacted items")
        if self.fabricated_authority != sum(self.failure_counts[c] for c in FABRICATED_CATEGORIES):
            raise ValueError("fabricated_authority must be the sum of the fabricated categories")
        return self


def check_report_shape(report: BaselineReport) -> None:
    """Re-validate ``report`` from its own dump (so a ``model_construct``-ed or mutated report is
    caught) and require every redaction to be exactly the placeholder. Needs no store: it is the
    last, shape-only check at the API boundary (``evals.failures.guard_report`` also checks that
    verified items are store text). Raises ``ValueError`` with a fixed message."""
    try:
        BaselineReport.model_validate(report.model_dump(mode="json"))
    except ValueError:
        raise ValueError("baseline report failed re-validation") from None
    if any(r.text != REDACTED_PLACEHOLDER for r in report.redacted):
        raise ValueError("a redaction carries text")


class CompareResult(DomainModel):
    casescout: ResearchResponse
    baseline: BaselineReport
