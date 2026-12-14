"""Composition root helpers: build collaborators from ``Settings`` (the only place that reads them
for the LLM layer and the agent; ``llm``, ``analysis`` and ``agent`` never import ``config``).

``build_research_agent`` wires the whole pipeline. It is also where the H7 remote gate lives:
``Settings.remote_search_enabled`` is read HERE and nowhere else. When it is false (the default),
the retriever AND the ``GoodLawChecker`` are built with ``remote=None``, so no query-time
``/search/`` request can be made by anything downstream, and the agent has no way to attach one.

Two egress claims, kept apart (ARCHITECTURE §1 H7):

* S (SOURCES, strong, enforced here): with ``Settings.local_only_sources`` (default ON) ANSWERING a
  question makes no request to CourtListener, govinfo or any other case-law or statute source.
  The query-time clients are built cache-only (their network layer refuses to send), the agent gets
  no lookup, fetcher, inbound or remote search, and statutes come from the local store. A
  conflicting ``remote_search_enabled`` / ``inbound_expansion_enabled`` is a startup ``ValueError``.
  INGEST (``python -m casescout.ingest`` and its ``statutes`` step) still uses the network: it is
  operator-driven and corpus-derived, and builds its own network-enabled clients.
* M (MODEL, disclosed): the description IS sent to the configured model provider. This module
  turns the provider SDK's own logging and tracing off (``AnthropicProvider``) but cannot, and does
  not claim to, keep the text off the provider.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from casescout.agent import BudgetLimits, ResearchAgent
from casescout.agent.agent import MAX_TREATMENT_OPINIONS
from casescout.agent.statutes import StoredStatuteSource
from casescout.analysis.issues import IssueExtractor
from casescout.config import Settings, check_local_only
from casescout.domain import AttributionPolicy, TermId, get_courts
from casescout.graph import (
    CitationGraph,
    GoodLawChecker,
    NegativeTreatmentSearch,
    NegTreatmentHit,
)
from casescout.ingest.__main__ import build_embedder, build_vector_store
from casescout.ingest.fetch import CourtResolver, fetch_and_store_cluster
from casescout.llm import AnthropicProvider, FakeProvider, LLMProvider
from casescout.retrieval import HybridRetriever, RemoteHit, RemoteSearch, SearchFilters
from casescout.sources import CourtListenerClient, GovinfoClient, Priority, RemoteQuery, SourceError
from casescout.sources.factory import build_courtlistener_client, build_govinfo_client
from casescout.store import Embedder, MetadataStore, VectorStore

if TYPE_CHECKING:  # annotation only: the real import is lazy (see ``build_compare_engine``)
    from casescout.evals import CompareEngine

log = logging.getLogger(__name__)


def build_llm_provider(settings: Settings, *, max_retries: int = 1) -> LLMProvider:
    """``anthropic`` -> ``AnthropicProvider`` (key checked on first call); ``fake`` -> an empty
    ``FakeProvider`` (offline demos). Anything else is a configuration error.

    ``max_retries`` is the provider's internal validation re-ask count. The agent passes 0 so that
    one ``complete_structured`` is exactly one request and its budget is exact. The SDK client gets
    ``Settings.llm_timeout_seconds`` per request and ``llm_transport_retries`` transport retries,
    so a hung call cannot outlive the request's wall-clock budget by minutes."""
    name = settings.llm_provider.strip().lower()
    if name == "anthropic":
        _lock_down_model_sdk()
        return AnthropicProvider(
            settings.anthropic_api_key,
            settings.llm_model,
            max_retries=max_retries,
            timeout=settings.llm_timeout_seconds,
            sdk_max_retries=settings.llm_transport_retries,
        )
    if name == "fake":
        return FakeProvider(max_retries=max_retries)
    raise ValueError(f"unsupported CASESCOUT_LLM_PROVIDER: {settings.llm_provider!r}")


_SDK_DIAGNOSTIC_ENV = ("ANTHROPIC_LOG", "ANTHROPIC_OPEN_TELEMETRY")


def _lock_down_model_sdk() -> None:
    """Claim M (ARCHITECTURE §1 H7): the model provider receives the description, but this app
    does not let the SDK also log or trace it. The provider turns tracing off and silences the SDK
    and HTTP loggers when it builds the client; this says so, once, if an operator tried to turn
    them on through the environment (names only, never values)."""
    from casescout.llm.anthropic_provider import silence_sdk_logging

    silence_sdk_logging()
    set_vars = sorted(
        name for name in os.environ if name.startswith(_SDK_DIAGNOSTIC_ENV) and os.environ[name]
    )
    if set_vars:
        log.warning(
            "model SDK logging/tracing variables are set (%s) and are overridden: prompts and "
            "responses are never logged or traced by this app",
            ", ".join(set_vars),
        )


def build_issue_extractor(
    settings: Settings, provider: LLMProvider | None = None
) -> IssueExtractor:
    return IssueExtractor(
        provider if provider is not None else build_llm_provider(settings),
        max_tokens=settings.llm_max_tokens,
    )


def budget_limits(settings: Settings) -> BudgetLimits:
    return BudgetLimits(
        max_iterations=settings.max_iterations,
        llm_calls=settings.request_llm_calls_budget,
        llm_input_tokens=settings.request_llm_input_tokens_budget,
        llm_output_tokens=settings.request_llm_output_tokens_budget,
        courtlistener_calls=settings.request_cl_calls_budget,
        citation_lookup_calls=settings.request_lookup_calls_budget,
        wall_clock_seconds=settings.request_wall_clock_seconds,
    )


# -- remote adapters (built ONLY when the operator gate is on) -----------------------------------


class CourtListenerRemoteSearch:
    """``RemoteSearch`` over the CourtListener client. The query is rendered from curated
    vocabulary ids only (``RemoteQuery.from_terms``); free text cannot be expressed (H7).

    NOTHING model-derived travels except those vocabulary ids (Step 18a, audit H1). ``filters``
    come from the planner's reading of the situation: its ``date_range`` can echo a confidential
    date and its court set is a model-shaped subset, so BOTH stay a LOCAL post-filter (the
    retriever re-checks every remote hit against ``filters``) and neither is sent. The request
    carries only the static, public in-scope court allowlist and no date bounds; the ca5 cutoff is
    likewise enforced locally (``SearchFilters.violation``).

    Accepted residue, disclosed (ARCHITECTURE §6.2): only when remote search is explicitly enabled,
    the SET of vocabulary phrases still reflects the model's issue reading, and which public
    follow-up IDs the negative-treatment and inbound lookups ask about depends on the local
    filters. Those are public CourtListener IDs and curated phrases, never matter text."""

    def __init__(self, client: CourtListenerClient) -> None:
        self._client = client

    def search(self, terms: Sequence[TermId], filters: SearchFilters) -> list[RemoteHit]:
        del filters  # deliberately unused: see the class docstring
        # Canonical term order: which terms the model picked, and in what order, must not show up
        # in the outbound query (the SET of vocabulary phrases still does; that is the H7 residue).
        query = RemoteQuery.from_terms(sorted(set(terms)), courts=sorted(get_courts()))
        hits: list[RemoteHit] = []
        for hit in self._client.search(query, max_pages=1):
            first = hit.opinions[0] if hit.opinions else None
            hits.append(
                RemoteHit(
                    cluster_id=hit.cluster_id,
                    opinion_id=first.id if first else None,
                    snippet=first.snippet if first else None,
                )
            )
        return hits


class CourtListenerNegativeTreatment:
    """``NegativeTreatmentSearch`` over the CourtListener client: one ``cites:`` + phrase query per
    opinion id (first page). A first page is enough: any hit makes the result at best UNKNOWN or
    POSSIBLE, and zero hits means there is no second page. More opinions than we will pay for is a
    ``SourceError`` (the checker reads it as "remote check did not run")."""

    def __init__(self, client: CourtListenerClient) -> None:
        self._client = client

    def search(self, opinion_ids: Sequence[int]) -> list[NegTreatmentHit]:
        if len(opinion_ids) > MAX_TREATMENT_OPINIONS:
            raise SourceError("too many opinions to check within the request budget")
        out: list[NegTreatmentHit] = []
        for opinion_id in opinion_ids:
            for hit in self._client.search(RemoteQuery.negative_treatment(opinion_id), max_pages=1):
                if not hit.opinions:
                    out.append(NegTreatmentHit(None, hit.cluster_id))  # never drop a hit
                out.extend(NegTreatmentHit(o.id, hit.cluster_id) for o in hit.opinions)
        return out


# -- the agent -----------------------------------------------------------------------------------


@dataclass
class AgentRuntime:
    agent: ResearchAgent
    store: MetadataStore
    courtlistener: CourtListenerClient
    govinfo: GovinfoClient
    # Shared with the baseline (``build_compare_engine``): the SAME corpus, embedder and provider.
    provider: LLMProvider
    embedder: Embedder
    vectors: VectorStore

    def close(self) -> None:
        self.courtlistener.close()
        self.govinfo.close()
        self.store.close()


def build_research_agent(
    settings: Settings,
    *,
    provider: LLMProvider | None = None,
    store: MetadataStore | None = None,
    embedder: Embedder | None = None,
    vectors: VectorStore | None = None,
    courtlistener: CourtListenerClient | None = None,
    govinfo: GovinfoClient | None = None,
    court_resolver: CourtResolver | None = None,
    id_factory: Callable[[], str] | None = None,
) -> AgentRuntime:
    """Build the REAL collaborators from ``settings`` (any can be overridden, e.g. in tests).

    A ``court_resolver`` tells the fetch-and-store of a lookup-confirmed case which court decided
    it. Without one the agent gets no fetcher and skips Citation Lookup entirely (see
    ``ingest.fetch``; the real resolver needs a dockets route, deferred to Step 14)."""
    check_local_only(settings)  # refuse to start on a contradictory configuration (loud)
    local_only = settings.local_only_sources
    provider = provider or build_llm_provider(settings, max_retries=0)
    # SERVING process: the embedding model must already be on disk; Hugging Face is never contacted.
    embedder = embedder or build_embedder(settings, offline=True)
    vectors = vectors or build_vector_store(settings, embedder)
    store = store or MetadataStore(settings.metadata_db_file)
    # QUERY-TIME clients: in local-only mode they are built CACHE-ONLY (network layer refuses).
    # (The ingest CLIs build their own network-enabled clients; they never come through here.)
    cl = courtlistener or build_courtlistener_client(
        settings, priority=Priority.QUERY, network_enabled=not local_only
    )
    gov = govinfo or build_govinfo_client(
        settings, priority=Priority.QUERY, network_enabled=not local_only
    )

    # The H7 gate: read here, once. Off => remote=None for EVERY query-time /search/ consumer.
    # (Local-only mode implies off: ``check_local_only`` refused the contradictory combination.)
    remote_search: RemoteSearch | None = None
    neg_search: NegativeTreatmentSearch | None = None
    if settings.remote_search_enabled:
        remote_search = CourtListenerRemoteSearch(cl)
        neg_search = CourtListenerNegativeTreatment(cl)

    # The read-time attribution policy (Step 18c): built here, once. An untyped combined opinion
    # never yields a displayed passage under any setting, and a plurality is displayed only LABELLED.
    attribution = AttributionPolicy()

    known_courts = set(get_courts())
    resolver = court_resolver

    def resolve_court(cluster) -> str | None:  # type: ignore[no-untyped-def]
        assert resolver is not None
        court = resolver(cluster)
        return court if court in known_courts else None

    class _Fetcher:
        def fetch_and_store(self, cluster_id: int, charge: Callable[[], bool]):  # type: ignore[no-untyped-def]
            return fetch_and_store_cluster(
                cl,
                store,
                embedder,
                vectors,
                cluster_id,
                court_resolver=resolve_court,
                charge=charge,
            )

    agent = ResearchAgent(
        provider=provider,
        retriever=HybridRetriever(store, vectors, embedder, remote_search),
        graph=CitationGraph.from_store(store),
        good_law=GoodLawChecker(store, neg_search, attribution_policy=attribution),
        store=store,
        # Local-only: no Citation Lookup, no fetch-and-store, no inbound enrichment, statutes from
        # the local store (``ingest statutes`` filled it). Otherwise (live sources, operator opt-in):
        lookup=None if local_only else cl,
        # No court resolver => a lookup-confirmed case could never be stored, so the whole
        # lookup+fetch path is skipped: it would only spend the Citation Lookup and CourtListener
        # budgets (the 25/day query reserve) for nothing.
        fetcher=_Fetcher() if (resolver is not None and not local_only) else None,
        statutes=StoredStatuteSource(store) if local_only else gov,
        inbound=cl if (settings.inbound_expansion_enabled and not local_only) else None,
        model=settings.llm_model,
        id_factory=id_factory,
        remote_enabled=settings.remote_search_enabled,
        limits=budget_limits(settings),
        plan_max_tokens=settings.llm_max_tokens,
        stance_max_tokens=settings.llm_max_tokens,
        attribution_policy=attribution,
    )
    return AgentRuntime(agent, store, cl, gov, provider, embedder, vectors)


def build_compare_engine(settings: Settings, runtime: AgentRuntime) -> CompareEngine:
    """``/compare``: the real agent plus a ``BaselineRAG`` over the SAME store, vectors, embedder
    and (``max_retries=0``) provider, so the contrast is on the pipeline, not the corpus. The
    baseline's one call is metered by a one-call ledger (``evals.baseline.default_limits``).

    ``casescout.evals`` is imported here, not at module top, so an app with ``/compare`` off never
    loads it."""
    from casescout.evals import BaselineRAG, CompareEngine
    from casescout.evals.baseline import default_limits

    limits = budget_limits(settings)
    baseline = BaselineRAG(
        runtime.store,
        runtime.vectors,
        runtime.embedder,
        runtime.provider,
        top_k=settings.baseline_top_k,
        max_tokens=settings.baseline_max_tokens,
        limits=default_limits(
            settings.baseline_max_tokens,
            llm_input_tokens=limits.llm_input_tokens,
            wall_clock_seconds=limits.wall_clock_seconds,
        ),
    )
    return CompareEngine(runtime.agent, baseline, runtime.store)
