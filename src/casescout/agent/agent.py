"""``ResearchAgent``: the agentic loop (ARCHITECTURE §7). ``run(request) -> ResearchResponse``.

    plan -> retrieve -> expand -> classify -> rerank -> gather evidence -> verify -> self-check
         -> (retry with feedback | assemble)

Every collaborator is injected, so CI runs the whole loop on ``FakeProvider`` + in-memory stores +
fake sources. The agent never reads settings and never builds a remote capability: whether the
retriever and ``GoodLawChecker`` hold a remote search is fixed by whoever constructs them (the
composition root, from ``Settings.remote_search_enabled``); ``remote_enabled`` here is only the
informational copy of that decision (it decides whether remote calls are budgeted and whether the
"remote disabled" notice may be shown). The retry loop has no way to change it (§6.2).

Error/budget policy (§7, §10.2): exhausting ANY budget stops more work of that kind and yields an
ANSWER plus a template notice, never an error. A transport error classifying one case drops that
case. A failure to PLAN on the first pass has nothing to answer from and propagates (the API maps it).

Thread use: one ``run`` uses the injected ``MetadataStore`` only on the calling thread (the store
holds a single SQLite connection); the classifier workers never touch it. A server that runs
``run`` in a thread pool must give each thread its own store/agent (Step 14).
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Final

from casescout.agent.assemble import assemble
from casescout.agent.budget import BudgetLedger, BudgetLimits, Resource
from casescout.agent.classify import PER_ITERATION, StanceStage, issue_hash, pre_score
from casescout.agent.lookup import unstored_citation_keys
from casescout.agent.metering import LLMBudgetExceeded, MeteredProvider
from casescout.agent.ports import CaseFetcher
from casescout.agent.selfcheck import Criterion, failed_criteria
from casescout.agent.signals import confine_signal
from casescout.agent.state import (
    AgentRun,
    Candidate,
    ResearchRequest,
    ResearchState,
    StepEvent,
)
from casescout.agent.statutes import StatuteSource, rank_candidates, resolve
from casescout.analysis.evidence import CitationLookup, gather, resolve_nested
from casescout.analysis.excerpt import displayed_ranges
from casescout.analysis.issues import IssueExtractor, PlanFeedback, to_issue_summary
from casescout.analysis.rerank import RerankCandidate, normalize_rrf, rerank
from casescout.analysis.verify import Draft, DraftCandidate, decide
from casescout.domain import (
    DEFAULT_POLICY,
    AttributionPolicy,
    CitationKey,
    CitationStatus,
    ForumProvenance,
    GoodLawSignal,
    GoodLawStatus,
    Issue,
    NoticeCode,
    RankedCase,
    ResearchResponse,
    Stance,
    eligible_spans,
    get_vocab,
)
from casescout.graph import CitationGraph, GoodLawChecker, build_inbound_edges, expand
from casescout.graph.builder import OpinionsCitedSource
from casescout.llm.base import LLMError, LLMOutputError, LLMProvider
from casescout.retrieval import HybridRetriever, SearchFilters, date_int
from casescout.sources.errors import SourceError
from casescout.store import MetadataStore

log = logging.getLogger(__name__)

RETRIEVE_K: Final = 30
EXPAND_K: Final = 10
INBOUND_ANCHORS: Final = 3  # paid inbound-edge enrichment: at most this many CourtListener calls
GOOD_LAW_TOP: Final = 5  # good-law checks per list
MAX_FETCHED: Final = 3  # lookup-confirmed cases fetched and stored per request
MAX_TREATMENT_OPINIONS: Final = 3  # the remote good-law adapter refuses a case with more
PLAN_ATTEMPTS: Final = 2  # a plan whose output fails validation is asked once more (a metered call)
# Why a case ended without a verified stance AFTER a classification was attempted. A case with no
# attributable text ("no_attributable_text") never reached the model, so it is not a "drop".
_FAILED_REASONS: Final = frozenset({"no_verified_stance", "llm_error", "classify_crashed"})
_UNKNOWN_SIGNAL: Final = GoodLawSignal(status=GoodLawStatus.UNKNOWN)


def _forum_confirmed(issue: Issue | None) -> bool:
    """True only when the user SELECTED their court (Step 18b, audit H5)."""
    return issue is not None and issue.forum_provenance is ForumProvenance.USER_SELECTED


def remote_check_cost(opinion_count: int) -> int:
    """CourtListener calls one remote good-law check makes: one query per opinion of the case. A
    case with more opinions than ``MAX_TREATMENT_OPINIONS`` is refused by the adapter before any
    request, so it costs nothing (the check degrades to local-only/UNKNOWN)."""
    if opinion_count > MAX_TREATMENT_OPINIONS:
        return 0
    return max(1, opinion_count)


def _masked(text: str, start: int, end: int, hidden: tuple[int, int] | None) -> str:
    """``text[start:end]`` with the ``hidden`` range replaced by spaces (same length)."""
    piece = text[start:end]
    if hidden is None:
        return piece
    lo, hi = max(hidden[0], start) - start, min(hidden[1], end) - start
    if lo >= hi:
        return piece
    return piece[:lo] + " " * (hi - lo) + piece[hi:]


class _LookupRefused(Exception):
    """The per-request Citation Lookup budget is spent (``gather`` treats any error as UNCHECKED)."""


class _BudgetedLookup:
    """Charge the Citation Lookup budget before the (single) batched call ``gather`` makes."""

    def __init__(self, inner: CitationLookup, ledger: BudgetLedger) -> None:
        self._inner = inner
        self._ledger = ledger

    def citation_lookup(self, keys):  # type: ignore[no-untyped-def]
        if not self._ledger.charge_lookup():
            raise _LookupRefused
        return self._inner.citation_lookup(keys)


class ResearchAgent:
    def __init__(
        self,
        *,
        provider: LLMProvider,
        retriever: HybridRetriever,
        graph: CitationGraph,
        good_law: GoodLawChecker,
        store: MetadataStore,
        lookup: CitationLookup | None = None,
        fetcher: CaseFetcher | None = None,
        statutes: StatuteSource | None = None,
        inbound: OpinionsCitedSource | None = None,
        model: str | None = None,
        remote_enabled: bool = False,
        limits: BudgetLimits | None = None,
        stance_prompt_version: str = "v2",
        plan_max_tokens: int = 1024,
        stance_max_tokens: int = 1024,
        attribution_policy: AttributionPolicy = DEFAULT_POLICY,
        classify_per_iteration: int = PER_ITERATION,
        max_workers: int = 4,
        clock: Callable[[], float] = time.monotonic,
        id_factory: Callable[[], str] | None = None,
    ) -> None:
        self._provider = provider
        self._retriever = retriever
        self._graph = graph
        self._good_law = good_law
        self._store = store
        self._lookup = lookup
        self._fetcher = fetcher
        self._statutes = statutes
        self._inbound = inbound
        self._model = model or str(getattr(provider, "model", "unknown"))
        self._remote_enabled = remote_enabled
        self._limits = limits or BudgetLimits()
        self._prompt_version = stance_prompt_version
        self._plan_max_tokens = plan_max_tokens
        self._stance_max_tokens = stance_max_tokens
        self._policy = attribution_policy
        self._per_iteration = classify_per_iteration
        self._max_workers = max_workers
        self._clock = clock
        self._id_factory = id_factory or (lambda: "req_" + uuid.uuid4().hex)

    # -- the loop -----------------------------------------------------------------------------

    def run(self, request: ResearchRequest) -> ResearchResponse:
        return self.run_detailed(request).response

    def run_detailed(self, request: ResearchRequest) -> AgentRun:
        """``run`` plus the hard filters the run actually applied (and its trace), for evals."""
        ledger = BudgetLedger(self._limits, clock=self._clock)
        state = ResearchState(request=request, budget=ledger)
        metered = MeteredProvider(self._provider, ledger)
        extractor = IssueExtractor(metered, max_tokens=self._plan_max_tokens)
        stage = StanceStage(
            store=self._store,
            provider=self._provider,
            ledger=ledger,
            model=self._model,
            prompt_version=self._prompt_version,
            max_tokens=self._stance_max_tokens,
            attribution_policy=self._policy,
            per_iteration=self._per_iteration,
            max_workers=self._max_workers,
        )
        feedback: PlanFeedback | None = None
        while True:
            state.iteration += 1
            if not self._plan(state, extractor, feedback):
                break
            assert state.issue is not None
            filters = SearchFilters.from_issue(state.issue)
            state.filters = filters
            self._prune(state, filters)
            self._retrieve(state, filters)
            self._expand(state, filters)
            self._classify(state, stage)
            self._rerank(state)
            self._verify(state, filters)
            state.failed_criteria = [c.value for c in self._self_check(state)]
            if not state.failed_criteria:
                break
            if state.iteration >= self._limits.max_iterations:
                state.note(NoticeCode.ITERATIONS_EXHAUSTED)
                break
            if ledger.expired() or ledger.is_exhausted(Resource.LLM_CALLS):
                break
            feedback = PlanFeedback(state.failed_criteria, list(state.queries_tried))
        response = self._assemble(state)
        assert state.filters is not None  # a run that got past the first plan always set it
        return AgentRun(response, state.filters, tuple(state.trace))

    # -- plan ---------------------------------------------------------------------------------

    def _plan(
        self, state: ResearchState, extractor: IssueExtractor, feedback: PlanFeedback | None
    ) -> bool:
        """One LLM call. False = a RE-plan was refused or failed: keep the previous answer."""
        request = state.request
        with self._step(state, "plan") as counts:
            issue = None
            failure: Exception | None = None
            for _ in range(PLAN_ATTEMPTS):
                try:
                    issue = extractor.extract(
                        request.situation, request.side, feedback=feedback, forum=request.forum
                    )
                    break
                except LLMBudgetExceeded:
                    if state.issue is None:
                        raise
                    return False  # the ledger already recorded which budget ran out
                except LLMOutputError as exc:  # invalid output: one more (separately metered) ask
                    failure = exc
                    continue
                except (LLMError, ValueError) as exc:
                    failure = exc
                    break
            if issue is None:
                if state.issue is None:
                    assert failure is not None
                    raise failure  # nothing to answer from
                log.warning("re-plan failed: %s", type(failure).__name__)
                state.note(NoticeCode.REPLAN_FAILED)  # keep the previous answer, and say so
                return False
            state.issue = issue
            # The echo is the user's actual input, never model output (Step 12 follow-up 2).
            state.issue_summary = to_issue_summary(issue, request.situation)
            new_hash = issue_hash(issue)
            if new_hash != state.issue_hash:  # stances depend on the matter the model was shown
                state.stances.clear()
                state.unclassified.clear()
                state.unresolved_labels.clear()  # those cases are re-asked: do not count twice
                state.issue_hash = new_hash
            state.queries_tried.extend(
                q for q in issue.local_queries if q not in state.queries_tried
            )
            counts["queries"] = len(issue.local_queries)
            counts["area_terms"] = len(issue.area_terms)
        return True

    # -- hard filters -------------------------------------------------------------------------

    def _prune(self, state: ResearchState, filters: SearchFilters) -> None:
        """Re-apply the hard filters to everything carried over from an earlier plan. A re-plan can
        narrow the dates or the court set; a case that was in scope under the old filters must not be
        classified or listed under the new ones (§6.1)."""
        with self._step(state, "prune") as counts:
            out = [
                cid for cid, c in state.candidates.items() if not self._permitted(filters, c.case)
            ]
            for cid in out:
                del state.candidates[cid]
                state.stances.pop(cid, None)
                state.unclassified.pop(cid, None)
                state.good_law.pop(cid, None)
            keep: list[int] = []
            for cid in state.fetched_clusters:
                case = self._store.get_case(cid)
                if case is not None and self._permitted(filters, case):
                    keep.append(cid)
                else:
                    out.append(cid)
            state.fetched_clusters = keep
            counts["pruned"] = len(out)

    # -- retrieve -----------------------------------------------------------------------------

    def _retrieve(self, state: ResearchState, filters: SearchFilters) -> None:
        issue = state.issue
        assert issue is not None
        ledger = state.budget
        with self._step(state, "retrieve") as counts:
            vocab = get_vocab()
            queries = [
                *issue.local_queries,
                *(vocab[t].phrase for t in issue.area_terms if t in vocab),
            ]
            terms: tuple[str, ...] = ()
            if self._remote_enabled and issue.area_terms and ledger.charge_courtlistener():
                terms = tuple(issue.area_terms)  # vocabulary ids only (H7)
            try:
                result = self._retriever.search(queries, filters, RETRIEVE_K, terms=terms)
            except SourceError as exc:
                log.warning("retrieval failed: %s", type(exc).__name__)
                counts["retrieval_error"] = 1
                return
            for hit in result.cases:
                if not self._permitted(filters, hit.case):  # second line behind the retriever
                    continue
                known = state.candidates.get(hit.cluster_id)
                chunk_ids = tuple(c.chunk_id for c in hit.chunks)
                if known is None:
                    state.candidates[hit.cluster_id] = Candidate(
                        hit.case, hit.score, None, chunk_ids
                    )
                else:
                    known.rrf = max(known.rrf, hit.score)
                    known.chunk_ids = tuple(dict.fromkeys((*chunk_ids, *known.chunk_ids)))
            counts["hits"] = len(result.cases)
            counts["remote_leg_hits"] = int(result.audit.leg_hits.get("remote", 0))

    @staticmethod
    def _permitted(filters: SearchFilters, case) -> bool:  # type: ignore[no-untyped-def]
        return filters.permits({"court_id": case.court_id, "date_filed": date_int(case.date_filed)})

    # -- expand -------------------------------------------------------------------------------

    def _expand(self, state: ResearchState, filters: SearchFilters) -> None:
        ledger = state.budget
        with self._step(state, "expand") as counts:
            graph = self._graph
            seeds = sorted(
                (c for c in state.candidates.values() if c.authority_pos is None),
                key=lambda c: (-c.rrf, c.case.cluster_id),
            )
            if self._inbound is not None and seeds:
                graph = self._enrich_inbound(state, graph, [c.case.cluster_id for c in seeds])
            leading = expand(
                graph, self._store, [c.case.cluster_id for c in seeds], filters, EXPAND_K
            )
            for pos, cluster_id in enumerate(leading):
                case = self._store.get_case(cluster_id)
                if case is None or not self._permitted(filters, case):
                    continue
                known = state.candidates.get(cluster_id)
                if known is None:
                    state.candidates[cluster_id] = Candidate(case, 0.0, pos)
                elif known.authority_pos is None or pos < known.authority_pos:
                    known.authority_pos = pos
            counts["authorities"] = len(leading)
            counts["cl_calls_left"] = ledger.courtlistener_remaining()

    def _enrich_inbound(
        self, state: ResearchState, graph: CitationGraph, seeds: list[int]
    ) -> CitationGraph:
        """OPTIONAL paid enrichment (off unless an ``inbound`` source was injected): opinions-cited
        pages for the top seeds, at most 3 CourtListener calls and never past the request cap."""
        assert self._inbound is not None
        cap = min(INBOUND_ANCHORS, state.budget.courtlistener_remaining())
        if cap < 1:
            state.budget.charge_courtlistener()  # records the exhaustion for the notice
            return graph
        try:
            report = build_inbound_edges(
                self._store, self._inbound, anchors=seeds[:INBOUND_ANCHORS], cap=cap
            )
        except SourceError as exc:
            log.warning("inbound enrichment failed: %s", type(exc).__name__)
            return graph
        state.budget.charge_courtlistener(max(0, min(report.api_calls, cap)))
        return CitationGraph.from_store(self._store) if report.edges_added else graph

    # -- classify -----------------------------------------------------------------------------

    def _classify(self, state: ResearchState, stage: StanceStage) -> None:
        with self._step(state, "classify") as counts:
            counts.update(stage.run(state))

    # -- rerank -------------------------------------------------------------------------------

    def _rerank(self, state: ResearchState) -> None:
        issue = state.issue
        assert issue is not None
        with self._step(state, "rerank") as counts:
            ids = sorted(state.stances)
            raw = [state.candidates[c].rrf if c in state.candidates else 0.0 for c in ids]
            rrf = dict(zip(ids, normalize_rrf(raw), strict=True))
            by_side: dict[Stance, list[int]] = {
                Stance.SUPPORTS_USER: [],
                Stance.SUPPORTS_OPPONENT: [],
            }
            for cluster_id in ids:
                side = state.stances[cluster_id].stance
                if side in by_side and cluster_id in state.candidates:
                    by_side[side].append(cluster_id)

            def build(side: Stance) -> list[RankedCase]:
                return rerank(
                    [
                        RerankCandidate(
                            case=state.candidates[c].case,
                            stance=state.stances[c],
                            good_law=state.good_law.get(c, _UNKNOWN_SIGNAL),
                            rrf=rrf[c],
                        )
                        for c in by_side[side]
                    ],
                    issue,
                )

            first = {s: build(s) for s in by_side}
            for ranked in first.values():  # good-law checks for the top cases only
                for rc in ranked[:GOOD_LAW_TOP]:
                    self._check_good_law(state, rc)
            state.supporting = build(Stance.SUPPORTS_USER)
            state.opposing = build(Stance.SUPPORTS_OPPONENT)
            state.ranked = sorted(
                [*state.supporting, *state.opposing],
                key=lambda r: (-r.score, -r.case.cite_count, r.case.cluster_id),
            )
            counts["supporting"] = len(state.supporting)
            counts["opposing"] = len(state.opposing)
            counts["good_law_checked"] = len(state.good_law)

    def _check_good_law(self, state: ResearchState, rc: RankedCase) -> None:
        cluster_id = rc.case.cluster_id
        if cluster_id in state.good_law:
            return
        cost = remote_check_cost(len(rc.case.opinion_ids))
        if self._remote_enabled and cost and not state.budget.charge_courtlistener(cost):
            return  # the check would issue remote searches we cannot afford: leave it UNKNOWN
        try:
            signal = self._good_law.check(rc.case)
        except Exception:  # noqa: BLE001 - a failed caution check must not sink the request
            log.exception("good-law check failed for cluster %s", cluster_id)
            return
        state.good_law[cluster_id] = confine_signal(signal, self._store, self._policy)

    # -- evidence + verify --------------------------------------------------------------------

    def _verify(self, state: ResearchState, filters: SearchFilters) -> None:
        assert state.issue_summary is not None
        ledger = state.budget
        with self._step(state, "gather_evidence") as counts:
            self._resolve_statutes(state)
            ranked_ids = {r.case.cluster_id for r in state.ranked}
            max_rrf = max((c.rrf for c in state.candidates.values()), default=0.0)
            rest = sorted(
                (c for cid, c in state.candidates.items() if cid not in ranked_ids),
                key=lambda c: (-pre_score(c, max_rrf), c.case.cluster_id),
            )
            unclassified = [DraftCandidate(cluster_id=c.case.cluster_id) for c in rest]
            unclassified += [DraftCandidate(cluster_id=c) for c in state.fetched_clusters]
            draft = Draft(
                issue=state.issue_summary,
                supporting=state.supporting,
                opposing=state.opposing,
                unclassified=unclassified,
                statutes=list(state.statutes),
                unresolved_labels=list(state.unresolved_labels),
            )
            # Citations shown inside an excerpt are resolved from the local store AS IT IS NOW, before
            # any lookup or fetch below, and that answer is the one displayed (audit H3): a case
            # fetched later in this request can never turn a shown citation into a link.
            nested = resolve_nested(draft, self._store, self._policy)
            keys = self._lookup_keys(state)
            evidence = None
            if keys:
                probe = draft.model_copy(
                    update={
                        "unclassified": [*unclassified, *(DraftCandidate(citation=k) for k in keys)]
                    }
                )
                assert self._lookup is not None
                evidence = gather(
                    probe, self._store, _BudgetedLookup(self._lookup, ledger), self._policy, nested
                )
                counts["lookup_keys"] = len(keys)
                fetched = self._fetch_confirmed(state, filters, keys, evidence.citations)
                counts["fetched"] = len(fetched)
                if fetched:
                    draft = draft.model_copy(
                        update={
                            "unclassified": [
                                *unclassified,
                                *(DraftCandidate(cluster_id=c) for c in fetched),
                            ]
                        }
                    )
                    evidence = None  # new clusters: gather again (store reads only, no lookup)
            if evidence is None:
                evidence = gather(draft, self._store, None, self._policy, nested)
            # The verifier's forum backstop reads the ISSUE's provenance (user selection), never the
            # draft (Step 18b, audit H5).
            state.evidence = evidence.model_copy(
                update={
                    "forum_confirmed": _forum_confirmed(state.issue),
                    "attribution_policy": self._policy,
                }
            )
        with self._step(state, "verify") as counts:
            verified, report = decide(draft, state.evidence)
            state.verified, state.verification = verified, report
            counts["dropped"] = report.summary.items_dropped
            counts["hallucination_events"] = report.summary.hallucination_events
            counts["quotes_verified"] = report.summary.quotes_verified

    def _lookup_keys(self, state: ResearchState) -> list[CitationKey]:
        """Citations in the top cases' own writings that point at cases we do not hold."""
        if (
            self._lookup is None
            or self._fetcher is None
            or len(state.fetched_clusters) >= MAX_FETCHED
        ):
            return []
        texts: list[str] = []
        for rc in state.ranked[:GOOD_LAW_TOP]:
            for opinion in self._store.get_opinions_for_cluster(rc.case.cluster_id):
                # NOTHING DISPLAYED may cause a request: the excerpt and its context are masked out
                # (blanked in place), so a citation shown there is never sent to Citation Lookup.
                # The rest of the court's writing may still seed the lookup-confirmed-cases feature.
                shown = (
                    displayed_ranges(opinion, rc.passage, self._policy)
                    if opinion.opinion_id == rc.passage.opinion_id
                    else None
                )
                for a in eligible_spans(opinion, self._policy):
                    texts.append(_masked(opinion.text, a.char_start, a.char_end, shown))
        keys = unstored_citation_keys(self._store, texts, exclude=state.looked_up)
        state.looked_up.update(keys)
        return keys

    def _fetch_confirmed(
        self,
        state: ResearchState,
        filters: SearchFilters,
        keys: list[CitationKey],
        citations: dict,  # type: ignore[type-arg]
    ) -> list[int]:
        """FETCH + STORE every case Citation Lookup confirmed (and we do not hold) so it becomes a
        real stored candidate (Step 12 follow-up 3). Budgeted (CourtListener calls); a case the
        filters do not permit is not listed."""
        assert self._fetcher is not None
        fetched: list[int] = []
        for key in keys:
            resolution = citations.get(key)
            if (
                resolution is None
                or resolution.status is not CitationStatus.VERIFIED_LOOKUP
                or resolution.cluster_id is None
                or len(state.fetched_clusters) + len(fetched) >= MAX_FETCHED
            ):
                continue
            cluster_id = resolution.cluster_id
            case = self._store.get_case(cluster_id)
            if case is None:
                try:
                    case = self._fetcher.fetch_and_store(
                        cluster_id, state.budget.charge_courtlistener
                    )
                except Exception as exc:  # noqa: BLE001 - a failed fetch must never become a 500
                    log.warning("fetch of cluster %s failed: %s", cluster_id, type(exc).__name__)
                    state.note(NoticeCode.FETCH_FAILED)
                    continue
            # The hard filters apply to a case we already held AND to one we just fetched: a
            # parallel-cite lookup can resolve to a stored case that is out of scope for this issue.
            if case is None or not self._permitted(filters, case):
                continue
            fetched.append(cluster_id)
        state.fetched_clusters.extend(fetched)
        return fetched

    def _resolve_statutes(self, state: ResearchState) -> None:
        """``FederalStatute`` ONLY from a govinfo fetch (Step 12 follow-up 1, §8.7)."""
        issue = state.issue
        assert issue is not None
        if self._statutes is None or state.budget.expired():
            return
        texts: list[str] = []
        for rc in state.ranked[:GOOD_LAW_TOP]:
            for opinion in self._store.get_opinions_for_cluster(rc.case.cluster_id):
                texts.extend(
                    opinion.text[a.char_start : a.char_end]
                    for a in eligible_spans(opinion, self._policy)
                )
        wanted = rank_candidates(texts)  # corpus text only: planner hints never pick or order
        todo = [key for key in wanted if key not in state.statute_cache]
        if todo:
            found, failed = resolve(self._statutes, todo)
            by_key = {(s.title, s.section): s for s in found}
            for key in todo:
                state.statute_cache[key] = by_key.get(key)
            if failed:
                state.note(NoticeCode.STATUTE_UNAVAILABLE)
        state.statutes = [s for key in wanted if (s := state.statute_cache.get(key)) is not None]

    # -- self-check ---------------------------------------------------------------------------

    def _self_check(self, state: ResearchState) -> list[Criterion]:
        verified = state.verified
        assert verified is not None
        with self._step(state, "self_check") as counts:
            failures = sum(1 for why in state.unclassified.values() if why in _FAILED_REASONS)
            attempted = len(state.stances) + failures
            lost_in_verify = (
                len(state.supporting)
                + len(state.opposing)
                - (len(verified.supporting) + len(verified.opposing))
            )
            failed = failed_criteria(
                verified.supporting,
                verified.opposing,
                stances=state.stances,
                attempted=attempted,
                dropped=failures + max(0, lost_in_verify),
                forum_confirmed=_forum_confirmed(state.issue),
            )
            counts["failed_criteria"] = len(failed)
        return failed

    # -- assemble -----------------------------------------------------------------------------

    def _assemble(self, state: ResearchState) -> ResearchResponse:
        assert state.verified is not None and state.verification is not None
        codes = [*state.notices, *state.budget.notice_codes()]
        with self._step(state, "assemble"):
            return assemble(
                request_id=self._id_factory(),
                verified=state.verified,
                summary=state.verification.summary,
                usage=state.budget.usage(),
                corpus_as_of=self._store.corpus_as_of(),
                notice_codes=codes,
                remote_enabled=self._remote_enabled,
                checks_failed=bool(state.failed_criteria),
                passages_withheld="no_attributable_text" in state.unclassified.values(),
            )

    # -- trace --------------------------------------------------------------------------------

    @contextmanager
    def _step(self, state: ResearchState, name: str) -> Iterator[dict[str, int]]:
        counts: dict[str, int] = {}
        started = self._clock()
        try:
            yield counts
        finally:
            state.trace.append(
                StepEvent(
                    step=name,
                    iteration=state.iteration,
                    duration_seconds=max(0.0, self._clock() - started),
                    counts=dict(counts),
                    budget=state.budget.snapshot(),
                )
            )


__all__ = ["ResearchAgent"]
