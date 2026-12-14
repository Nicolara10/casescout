"""``ResearchRequest``, ``ResearchState`` and ``StepEvent`` (ARCHITECTURE §7).

The state is internal working memory for one ``ResearchAgent.run``. It may hold LLM-authored
strings (queries, rationales): those live here and in the trace only, and ``agent.assemble`` never
reads them (§8.1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from casescout.agent.budget import BudgetLedger
from casescout.analysis.verify import VerificationEvidence, VerificationReport, VerifiedDraft
from casescout.domain import (
    Case,
    CitationKey,
    ForumChoice,
    GoodLawSignal,
    Issue,
    IssueSummary,
    NoticeCode,
    RankedCase,
    ResearchResponse,
    StanceResult,
    UserSide,
)
from casescout.domain.issues import USER_INPUT_MAX_CHARS
from casescout.retrieval import SearchFilters


@dataclass(frozen=True, slots=True)
class ResearchRequest:
    """The user's input: the situation text, their side (an enum, or free text up to 200
    characters) and, optionally, the court they selected. Lengths are enforced by the planner
    (``IssueExtractor``). ``forum=None`` means NOT SELECTED: binding status is then not stated
    (Step 18b, audit H5)."""

    situation: str
    side: str | UserSide | None = None
    forum: ForumChoice | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.situation, str) or not self.situation.strip():
            raise ValueError("situation is empty")
        if len(self.situation) > USER_INPUT_MAX_CHARS:
            raise ValueError(f"situation exceeds {USER_INPUT_MAX_CHARS} characters")
        if self.forum is not None and not isinstance(self.forum, ForumChoice):
            raise ValueError("forum is not a known court choice")


@dataclass(frozen=True, slots=True)
class StepEvent:
    """One step of the loop, for DEBUG logs and evals. Never user-facing; numbers and fixed names
    only (no user text)."""

    step: str
    iteration: int
    duration_seconds: float
    counts: dict[str, int] = field(default_factory=dict)
    budget: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Candidate:
    """A case under consideration: where it came from and its (retrieval) pre-rank."""

    case: Case
    rrf: float = 0.0  # raw RRF score from retrieval (0 for an authority found only by expansion)
    authority_pos: int | None = None  # position in the expansion's leading-authority order
    chunk_ids: tuple[str, ...] = ()  # best retrieved chunks first (relevance order)


@dataclass(frozen=True, slots=True)
class AgentRun:
    """A finished run with what the agent actually applied (for evals; the API uses ``run``).

    ``filters`` are the hard filters of the final plan: the real allowed courts and date range,
    so a measurement need not re-derive them from the returned ``IssueSummary`` (which has no
    date range). ``trace`` is numbers and fixed step names only."""

    response: ResearchResponse
    filters: SearchFilters
    trace: tuple[StepEvent, ...] = ()


@dataclass(slots=True)
class ResearchState:
    request: ResearchRequest
    budget: BudgetLedger
    issue: Issue | None = None
    issue_summary: IssueSummary | None = None
    issue_hash: str = ""
    filters: SearchFilters | None = None  # the hard filters of the LAST plan (what the run applied)
    iteration: int = 0
    queries_tried: list[str] = field(default_factory=list)
    candidates: dict[int, Candidate] = field(default_factory=dict)
    stances: dict[int, StanceResult] = field(default_factory=dict)  # verified passage present
    unclassified: dict[int, str] = field(default_factory=dict)  # cluster_id -> why (trace)
    ranked: list[RankedCase] = field(default_factory=list)
    supporting: list[RankedCase] = field(default_factory=list)
    opposing: list[RankedCase] = field(default_factory=list)
    unresolved_labels: list[str] = field(default_factory=list)  # classifier rejections (trace)
    fetched_clusters: list[int] = field(default_factory=list)  # confirmed by lookup, then stored
    statutes: list[Any] = field(default_factory=list)
    statute_cache: dict[tuple[int, str], Any] = field(default_factory=dict)  # govinfo results
    good_law: dict[int, GoodLawSignal] = field(default_factory=dict)
    looked_up: set[CitationKey] = field(default_factory=set)  # citations already sent to lookup
    evidence: VerificationEvidence | None = None
    verified: VerifiedDraft | None = None
    verification: VerificationReport | None = None
    notices: list[NoticeCode] = field(default_factory=list)
    failed_criteria: list[str] = field(default_factory=list)
    trace: list[StepEvent] = field(default_factory=list)

    def note(self, code: NoticeCode) -> None:
        if code not in self.notices:
            self.notices.append(code)
