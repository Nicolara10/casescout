"""Concurrent stance classification with a persistent cache (ARCHITECTURE §7 classify).

* ONE case per LLM call (the classifier's own rule, §9), at most ``per_iteration`` (15) NEW cases per
  iteration, at most ``max_workers`` (4) calls in flight.
* Reserve before dispatch: the dispatcher thread reserves the call, estimated input tokens and the
  worst-case output tokens from the ``BudgetLedger`` BEFORE it submits a task; a refused reservation
  stops dispatching (the remaining cases are simply not analyzed; the ledger records which budget
  ran out, and the agent adds the template notice). In-flight calls hold their worst case, so
  concurrency cannot overshoot a cap.
* Only the classifier call runs in a worker thread. All store reads and writes (``MetadataStore``
  holds one connection and is not thread-safe) happen on the dispatcher thread, before a task is
  queued and after it finishes.
* Stance cache: key ``(cluster_id, issue_hash, prompt_version, model)`` plus the store's attribution
  fingerprint of the cluster (every writing's text hash, type, spans, tier and version). A cache
  hit costs no LLM call and does not count toward the 15. Only verified results are cached (never
  ``None``, which may be a transient failure), with the rationale blanked. A cached passage is
  RE-VERIFIED ON READ (``quotes.reverify_span``: the same gate as a fresh quote) against the CURRENT
  stored opinion and the current attribution policy, so a stale or forged row cannot inject a
  passage that is no longer, or never was, the court's own writing into ranking, good-law or
  statute selection ahead of the final verify. A failed re-verify is a miss.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Final

from pydantic import ValidationError

from casescout.agent.budget import BudgetLedger, LLMReservation
from casescout.agent.metering import LLMBudgetExceeded, MeteredProvider
from casescout.agent.state import Candidate, ResearchState
from casescout.analysis.excerpt import framing_for
from casescout.analysis.quotes import reverify_span
from casescout.analysis.stance import MAX_CASE_CHARS, STANCE_SYSTEM_PROMPT, StanceClassifier
from casescout.domain import (
    DEFAULT_POLICY,
    AttributionPolicy,
    Case,
    Chunk,
    Issue,
    NoticeCode,
    Opinion,
    StanceResult,
    WritingRole,
    eligible_spans,
    excerpt_role,
)
from casescout.llm.base import LLMError, LLMProvider
from casescout.store import MetadataStore

log = logging.getLogger(__name__)

PER_ITERATION: Final = 15
MAX_WORKERS: Final = 4
_PROMPT_OVERHEAD_CHARS: Final = 600  # the <matter> block and fixed instructions


@dataclass(slots=True)
class _Task:
    cluster_id: int
    case: Case
    opinion: Opinion
    chunks: list[Chunk]
    estimate: int  # input tokens to reserve


@dataclass(slots=True)
class _Outcome:
    result: StanceResult | None
    calls: int


def pre_score(candidate: Candidate, max_rrf: float) -> float:
    """Pre-rank for the per-iteration cap: normalized retrieval score for a hit; a leading
    authority found by expansion competes at ``0.6 - 0.05 * position`` (so the first few authorities
    are not starved by a long list of weak hits)."""
    score = candidate.rrf / max_rrf if max_rrf > 0 else 0.0
    if candidate.authority_pos is not None:
        score = max(score, 0.6 - 0.05 * candidate.authority_pos)
    return score


class StanceStage:
    def __init__(
        self,
        *,
        store: MetadataStore,
        provider: LLMProvider,
        ledger: BudgetLedger,
        model: str,
        prompt_version: str,
        max_tokens: int,
        per_iteration: int = PER_ITERATION,
        max_workers: int = MAX_WORKERS,
        attribution_policy: AttributionPolicy = DEFAULT_POLICY,
    ) -> None:
        self._policy = attribution_policy
        if per_iteration < 1 or max_workers < 1:
            raise ValueError("per_iteration and max_workers must be at least 1")
        self._store = store
        self._provider = provider
        self._ledger = ledger
        self._model = model
        self._prompt_version = prompt_version
        self._max_tokens = max_tokens
        self._per_iteration = per_iteration
        self._max_workers = max_workers

    # -- public ---------------------------------------------------------------------------

    def run(self, state: ResearchState) -> dict[str, int]:
        """Classify the pool's not-yet-classified candidates. Returns counts for the trace."""
        issue = state.issue
        assert issue is not None
        counts = {"cache_hits": 0, "dispatched": 0, "classified": 0, "failed": 0, "skipped": 0}
        max_rrf = max((c.rrf for c in state.candidates.values()), default=0.0)
        pool = sorted(
            (
                c
                for cid, c in state.candidates.items()
                if cid not in state.stances and cid not in state.unclassified
            ),
            key=lambda c: (-pre_score(c, max_rrf), c.case.cluster_id),
        )
        tasks: deque[_Task] = deque()
        for candidate in pool:
            cid = candidate.case.cluster_id
            cached = self._cache_get(cid, state.issue_hash)
            if cached is not None:
                state.stances[cid] = cached
                counts["cache_hits"] += 1
                continue
            if len(tasks) >= self._per_iteration:
                counts["skipped"] += 1  # waits for a later iteration (or stays unanalyzed)
                continue
            task = self._prepare(candidate)
            if task is None:
                state.unclassified[cid] = "no_attributable_text"
                counts["failed"] += 1
                continue
            tasks.append(task)

        self._dispatch(state, issue, tasks, counts)
        return counts

    # -- cache ----------------------------------------------------------------------------

    def _cache_get(self, cluster_id: int, issue_hash: str) -> StanceResult | None:
        raw = self._store.get_stance_cache(
            cluster_id, issue_hash, self._prompt_version, self._model
        )
        if raw is None:
            return None
        try:
            result = StanceResult.model_validate_json(raw)
        except ValidationError:
            return None
        span = result.passage
        if span is None or result.cluster_id != cluster_id or span.cluster_id != cluster_id:
            return None
        # Re-verify ON READ against the current stored opinion and attribution policy: exact text,
        # 40-600 characters, inside an eligible span of the CURRENT version and tier.
        opinion = self._store.get_opinion(span.opinion_id)
        if opinion is None or not reverify_span(span, cluster_id, opinion, self._policy):
            return None  # the text, spans, tier or version changed since: treat as a miss
        # The writing role and framing cues are DERIVED from the stored opinion, never read back
        # from the cache row (a forged row cannot relabel a plurality or hide a framing flag).
        return result.model_copy(
            update={
                "writing_role": excerpt_role(opinion, self._policy) or WritingRole.COURT,
                "framing": framing_for(opinion, span, self._policy),
            }
        )

    def _cache_put(self, result: StanceResult, issue_hash: str) -> None:
        blank = result.model_copy(update={"rationale": ""})  # LLM free text is not persisted
        self._store.put_stance_cache(
            result.cluster_id,
            issue_hash,
            self._prompt_version,
            self._model,
            blank.model_dump_json(),
        )

    # -- inputs ---------------------------------------------------------------------------

    def _prepare(self, candidate: Candidate) -> _Task | None:
        """The case, ONE opinion with attributable text, and its chunks in relevance order."""
        case = candidate.case
        opinions = {o.opinion_id: o for o in self._store.get_opinions_for_cluster(case.cluster_id)}
        chunks_by_opinion: dict[int, list[Chunk]] = {}
        for chunk in self._store.iter_chunks(cluster_id=case.cluster_id):
            if (
                chunk.attributable
                and chunk.opinion_id in opinions
                and eligible_spans(opinions[chunk.opinion_id], self._policy)
            ):
                chunks_by_opinion.setdefault(chunk.opinion_id, []).append(chunk)
        if not chunks_by_opinion:
            return None
        retrieved = [self._store.get_chunk(cid) for cid in candidate.chunk_ids]
        best = next(
            (c for c in retrieved if c is not None and c.opinion_id in chunks_by_opinion), None
        )
        opinion_id = (
            best.opinion_id
            if best is not None
            else max(chunks_by_opinion, key=lambda oid: (len(chunks_by_opinion[oid]), -oid))
        )
        by_id = {c.chunk_id: c for c in chunks_by_opinion[opinion_id]}
        ordered: list[Chunk] = []
        for chunk in retrieved:  # retrieval's best chunks first
            if chunk is not None and chunk.chunk_id in by_id and chunk not in ordered:
                ordered.append(chunk)
        ordered.extend(c for c in chunks_by_opinion[opinion_id] if c not in ordered)
        shown, used = [], 0
        for chunk in ordered:
            if shown and used + len(chunk.text) > MAX_CASE_CHARS:
                break
            shown.append(chunk)
            used += len(chunk.text)
        estimate = (len(STANCE_SYSTEM_PROMPT) + _PROMPT_OVERHEAD_CHARS + used) // 3 + 1
        return _Task(case.cluster_id, case, opinions[opinion_id], ordered, estimate)

    # -- dispatch -------------------------------------------------------------------------

    def _dispatch(
        self,
        state: ResearchState,
        issue: Issue,
        tasks: deque[_Task],
        counts: dict[str, int],
    ) -> None:
        if not tasks:
            return
        in_flight: dict[Future[_Outcome], _Task] = {}
        with ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="stance") as pool:
            stopped = False
            while tasks or in_flight:
                while tasks and not stopped and len(in_flight) < self._max_workers:
                    reservation = self._ledger.reserve_llm(tasks[0].estimate, self._max_tokens)
                    if reservation is None:  # a budget (or the clock) ran out: stop dispatching
                        stopped = True
                        break
                    task = tasks.popleft()
                    counts["dispatched"] += 1
                    in_flight[pool.submit(self._work, task, issue, reservation)] = task
                if not in_flight:
                    break
                done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                for future in done:
                    self._collect(state, in_flight.pop(future), future, counts)
            counts["skipped"] += len(tasks)  # never dispatched: not analyzed
        for task in tasks:
            state.unclassified.setdefault(task.cluster_id, "not_analyzed_budget")

    def _work(self, task: _Task, issue: Issue, reservation: LLMReservation) -> _Outcome:
        meter = MeteredProvider(self._provider, self._ledger, first=reservation)
        classifier = StanceClassifier(
            meter,
            prompt_version=self._prompt_version,
            max_tokens=self._max_tokens,
            attribution_policy=self._policy,
        )
        try:
            result = classifier.classify(task.case, task.opinion, task.chunks, issue)
        finally:
            meter.finish()
        return _Outcome(result, meter.calls_made)

    def _collect(
        self,
        state: ResearchState,
        task: _Task,
        future: Future[_Outcome],
        counts: dict[str, int],
    ) -> None:
        cid = task.cluster_id
        try:
            outcome = future.result()
        except LLMBudgetExceeded:
            state.unclassified[cid] = "not_analyzed_budget"
            counts["skipped"] += 1
            return
        except LLMError as exc:  # transport/API error: this case is dropped, the request goes on
            log.warning("classify failed for cluster %s: %s", cid, type(exc).__name__)
            state.unclassified[cid] = "llm_error"
            state.note(NoticeCode.CLASSIFY_INCOMPLETE)
            counts["failed"] += 1
            return
        except Exception:
            log.exception("classify crashed for cluster %s", cid)
            state.unclassified[cid] = "classify_crashed"
            state.note(NoticeCode.CLASSIFY_INCOMPLETE)
            counts["failed"] += 1
            return
        result = outcome.result
        if result is None or result.passage is None or result.cluster_id != cid:
            state.unclassified[cid] = "no_verified_stance"
            counts["failed"] += 1
            if outcome.calls:
                # The model answered, but with nothing we could verify (an unknown chunk label, an
                # off-schema value, or a fabricated/unattributable quote): a hallucination event.
                state.unresolved_labels.append(f"classify:{cid}")
            return
        state.stances[cid] = result
        counts["classified"] += 1
        try:
            self._cache_put(result, state.issue_hash)
        except Exception:  # noqa: BLE001 - a cache write failure must not fail the request
            log.warning("stance cache write failed for cluster %s", cid, exc_info=True)


def issue_hash(issue: Issue) -> str:
    """Hash of the issue fields the classifier is shown (the ``<matter>`` block). LLM-authored
    ``local_queries`` and ``statute_hints`` are NOT shown to it, so they are not in the key: a
    re-plan that only rewords its queries keeps its stance cache."""
    forum = issue.forum
    payload = {
        "law_type": issue.law_type.value,
        "forum": [
            forum.system.value,
            forum.level.value,
            forum.fl_district,
            forum.federal_district,
        ],
        "user_side": issue.user_side.value,
        "area_terms": list(issue.area_terms),
    }
    if forum.federal_circuit is not None:  # only a user-selected forum has one; keeps old hashes
        payload["federal_circuit"] = forum.federal_circuit
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:32]
