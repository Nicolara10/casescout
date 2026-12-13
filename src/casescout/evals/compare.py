"""``CompareEngine``: CaseScout and the naive baseline over the same corpus (ARCHITECTURE §14).

``run`` does the real agent run, then the baseline's single call, then classifies the baseline's
items against the SAME hard filters CaseScout applied to this matter (derived from the issue the
agent returned: law type + forum). The result carries CaseScout's response in full and, for the
baseline, only per-category counts, the items that verified (rendered from the store) and a
placeholder per failed item. ``failures.guard_report`` re-checks that before it leaves.

The two runs are sequential: the agent keeps its own 120 s budget and the baseline is one metered
call, so the worst case is bounded and no state is shared between threads.

Date range note: ``IssueSummary`` (the returned form of the issue) carries no date range, so the
filters rebuilt here are the court scope (and court cutoffs such as ca5); a user-stated date range
that the agent applied is not re-applied to the baseline items.
"""

from __future__ import annotations

from typing import Protocol

from casescout.agent import ResearchRequest
from casescout.domain import CompareResult, Issue, IssueSummary, ResearchResponse
from casescout.evals.baseline import BaselineRAG
from casescout.evals.failures import build_report, guard_report
from casescout.retrieval import SearchFilters
from casescout.store import MetadataStore


class Researcher(Protocol):
    def run(self, request: ResearchRequest) -> ResearchResponse: ...


def filters_for(issue: IssueSummary) -> SearchFilters:
    """CaseScout's retrieval scope for this matter (see the module docstring on dates)."""
    return SearchFilters.from_issue(
        Issue(law_type=issue.law_type, forum=issue.forum, user_side=issue.user_side)
    )


class CompareEngine:
    def __init__(self, agent: Researcher, baseline: BaselineRAG, store: MetadataStore) -> None:
        self._agent = agent
        self._baseline = baseline
        self._store = store

    def run(self, request: ResearchRequest) -> CompareResult:
        response = self._agent.run(request)
        run = self._baseline.run(request.situation, request.side)
        report = build_report(run.items, self._store, filters_for(response.issue), run.usage)
        guard_report(report, self._store)
        return CompareResult(casescout=response, baseline=report)
