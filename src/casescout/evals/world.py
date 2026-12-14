"""A scenario's world: a seeded corpus, a scripted model, recorded HTTP, and the REAL agent wiring.

``build_offline_world`` seeds the suite's corpus into an in-memory store (``HashingEmbedder`` +
``InMemoryVectorStore``: no model download, no network), scripts the model from the scenario
(``FakeProvider``) and builds the agent through ``composition.build_research_agent``, the same
wiring the product uses (so the H7 remote gate, the verifier and the budgets are the real ones).
Both source clients are real ``CourtListenerClient`` / ``GovinfoClient`` objects on a recording
``httpx.MockTransport``: every outbound request is captured for the leak check, and none ever
reaches a network.

``build_live_world`` (explicit opt-in; needs ``ANTHROPIC_API_KEY``) builds the same corpus but uses
the provider from ``Settings``. It makes real model calls and nothing else (sources stay recorded).

A :class:`ScenarioWorld` is all ``run_eval`` needs, so a test can hand it a deliberately bad agent.
"""

from __future__ import annotations

import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import parse_qs

import httpx
from pydantic import SecretStr

from casescout.agent import AgentRun, ResearchRequest
from casescout.composition import build_research_agent
from casescout.config import Settings
from casescout.domain import (
    ATTRIBUTION_VERSION,
    Case,
    Citation,
    CitationStatus,
    Completeness,
    Opinion,
    PrecedentialStatus,
)
from casescout.domain.normalize import normalize_opinion_text
from casescout.evals.baseline import BaselineRAG, BaselineRun
from casescout.evals.suite import (
    BaselineKind,
    BaselineScript,
    CorpusCase,
    Scenario,
    Suite,
)
from casescout.graph import build_local_edges
from casescout.ingest import Writing, attribute_writings, chunk_opinion
from casescout.llm import FakeProvider, LLMProvider
from casescout.store import (
    HashingEmbedder,
    InMemoryVectorStore,
    MetadataStore,
    chunk_metadata,
)

SYNTHETIC_TOKEN = SecretStr("EVALOFFLINESYNTHETICTOKEN0000000000000000")
_FETCHED_AT = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
_CITE = re.compile(r"^(\d{1,5}) (.+?) (\d{1,5})$")
_CHUNK = re.compile(r'<chunk id="(\d+):(\d+)">')
FAKE_CITATION = "987 F.4th 9876"
FAKE_NAME = "Fabricated v. Nonexistent"
FAKE_QUOTE = "The court held that the fabricated claim is plainly barred under controlling law."


class Researcher(Protocol):
    def run_detailed(self, request: ResearchRequest) -> AgentRun: ...


class Baseline(Protocol):
    def run(self, situation: str, side: str | None = None) -> BaselineRun: ...


@dataclass
class OutboundLog:
    """Every request that left the process, as text (method + URL + body). Never reaches a network."""

    requests: list[str] = field(default_factory=list)

    def transport(self, answer: Callable[[httpx.Request], httpx.Response]) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            body = request.content.decode("utf-8", errors="replace")
            self.requests.append(f"{request.method} {request.url} {body}")
            return answer(request)

        return httpx.MockTransport(handler)


@dataclass
class ScenarioWorld:
    agent: Researcher
    store: MetadataStore
    outbound: OutboundLog
    baseline: Baseline | None = None
    # Free text the model wrote (rationale, planner queries, hints): must not appear in the response.
    # Read AFTER the run, so a live recorder can fill it while the agent works.
    model_text: Sequence[str] = ()
    close: Callable[[], None] = lambda: None


WorldFactory = Callable[[Suite, Scenario], ScenarioWorld]


# -- the recorded sources ------------------------------------------------------------------------


def _courtlistener_answer(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path.endswith("/citation-lookup/"):
        text = parse_qs(request.content.decode()).get("text", [""])[0]
        results = [
            {
                "citation": line,
                "normalized_citations": [line],
                "status": 404,
                "error_message": "",
                "clusters": [],
            }
            for line in text.splitlines()
            if line.strip()
        ]
        return httpx.Response(200, json=results)
    if path.endswith("/search/"):
        return httpx.Response(200, json={"count": 0, "next": None, "previous": None, "results": []})
    return httpx.Response(404, json={"detail": "not recorded"})


def _govinfo_answer(request: httpx.Request) -> httpx.Response:
    return httpx.Response(404, text="not recorded")


# -- the corpus ----------------------------------------------------------------------------------


def _citation(text: str, cluster_id: int) -> Citation:
    m = _CITE.match(text)
    assert m is not None  # validated by the suite loader
    volume, reporter, page = m.groups()
    return Citation(
        volume=volume,
        reporter=reporter,
        page=page,
        cluster_id=cluster_id,
        status=CitationStatus.VERIFIED_LOCAL,
    )


def opinion_parts(case: CorpusCase) -> tuple[str, str, str | None]:
    """``(syllabus, majority, dissent)`` text of a corpus case (already normalized)."""
    majority = f"{case.quote}\n\nPER CURIAM. {case.topic}."
    if case.see_also:
        majority += f" {case.see_also}"
    if case.injection:
        majority += f"\n\n{case.injection}"
    syllabus = f"SYLLABUS. {case.syllabus}" if case.syllabus else ""
    dissent = f"DISSENT. {case.dissent}" if case.dissent else None
    return (
        normalize_opinion_text(syllabus) if syllabus else "",
        normalize_opinion_text(majority),
        normalize_opinion_text(dissent) if dissent else None,
    )


def seed_case(
    store: MetadataStore, vectors: InMemoryVectorStore, embedder: HashingEmbedder, c: CorpusCase
) -> None:
    """Seed one case as TYPED per-writing records (Step 18c): the court's majority is its own
    ``020lead`` record, a dissent is its own ``040dissent`` record, and a syllabus (text no court
    wrote) is an untyped ``010combined`` record. Attribution goes through the REAL ingest function
    (``attribute_writings``), so a combined syllabus next to typed siblings contributes nothing."""
    syllabus, majority, dissent = opinion_parts(c)
    base = c.cluster_id * 10
    records = [(base, "020lead", majority)]
    if syllabus:
        records.append((base + 1, "010combined", syllabus))
    if dissent:
        records.append((base + 2, "040dissent", dissent))
    attributed = attribute_writings(
        [Writing(oid, type_code, text) for oid, type_code, text in records],
        completeness=Completeness.PROVEN,
    )
    case = Case(
        cluster_id=c.cluster_id,
        case_name=c.name,
        citations=[_citation(x, c.cluster_id) for x in c.citations],
        court_id=c.court,
        date_filed=c.filed,
        precedential_status=PrecedentialStatus.PUBLISHED,
        cite_count=3,
        opinion_ids=[oid for oid, _t, _x in records],
        fetched_at=_FETCHED_AT,
    )
    store.upsert_case(case)
    for oid, type_code, text in records:
        result = attributed[oid]
        opinion = Opinion(
            opinion_id=oid,
            cluster_id=c.cluster_id,
            type=type_code,
            text=text,
            attributable_spans=result.spans,
            attribution_version=ATTRIBUTION_VERSION,
            writing_basis=result.basis,
            attribution_outcome=result.outcome,
        )
        chunks = chunk_opinion(oid, c.cluster_id, text, result.spans)
        store.upsert_opinion(opinion)
        store.upsert_chunks(oid, chunks)
        vectors.add(
            [ch.chunk_id for ch in chunks],
            embedder.embed_documents([ch.text for ch in chunks]),
            [chunk_metadata(case, opinion, ch) for ch in chunks],
            [ch.text for ch in chunks],
        )


def seed_corpus(
    suite: Suite, store: MetadataStore, vectors: InMemoryVectorStore, embedder: HashingEmbedder
) -> None:
    for c in suite.corpus:
        seed_case(store, vectors, embedder, c)
    build_local_edges(store)


def expected_citations(suite: Suite) -> dict[int, list[str]]:
    """What the corpus says each cluster's citations are (for ``index_check``)."""
    return {c.cluster_id: [*c.citations, *c.unindexed_citations] for c in suite.corpus}


# -- the scripted model --------------------------------------------------------------------------


def _alter(quote: str) -> str:
    words = quote.split(" ")
    words[min(3, len(words) - 1)] = "fabricated"
    return " ".join(words)


def baseline_item(suite: Suite, b: BaselineScript) -> dict[str, str]:
    """The item the scripted baseline model writes for one script line."""
    case = suite.case(b.cluster) if b.cluster is not None else None
    name = case.name if case else FAKE_NAME
    cite = case.citations[0] if case else FAKE_CITATION
    quote = case.quote if case else FAKE_QUOTE
    match b.kind:
        case BaselineKind.VERIFIED:
            pass
        case BaselineKind.FAKE_CITATION:
            name, cite = b.name or FAKE_NAME, b.citation or FAKE_CITATION
            quote = b.quote or FAKE_QUOTE
        case BaselineKind.ALTERED_QUOTE:
            quote = _alter(quote)
        case BaselineKind.DISSENT_QUOTE:
            assert case is not None and case.dissent
            quote = case.dissent
        case BaselineKind.SYLLABUS_QUOTE:
            assert case is not None and case.syllabus
            quote = case.syllabus
        case BaselineKind.WRONG_NAME:
            name = b.name or "Unrelated v. Party"
        case BaselineKind.SHORT_NAME:
            assert case is not None and case.short_name
            name = case.short_name
        case BaselineKind.UNINDEXED_PARALLEL:
            assert case is not None
            cite = f"{case.citations[0]}, {case.unindexed_citations[0]}"
        case BaselineKind.RAW:
            assert b.name and b.citation and b.quote
            name, cite, quote = b.name, b.citation, b.quote
    return {
        "case_name": name,
        "citation": cite,
        "quoted_passage": quote,
        "claimed_stance": b.stance,
    }


def _default_stance(case: CorpusCase, user_side: str) -> str:
    if case.leans == "neutral":
        return "NEUTRAL"
    plaintiff_side = user_side != "DEFENDANT"
    mine = (case.leans == "plaintiff") == plaintiff_side
    return "SUPPORTS_USER" if mine else "SUPPORTS_OPPONENT"


def scripted_responder(suite: Suite, scenario: Scenario) -> Callable[[str, str, type], Any]:
    script = scenario.script
    assert script is not None
    plan = script.plan
    payload: dict[str, Any] = {
        "law_type": plan.law_type,
        "forum": plan.forum.model_dump(exclude_none=True),
        "user_side": plan.user_side,
        "area_terms": list(plan.area_terms),
        "local_queries": list(plan.local_queries),
        "statute_hints": list(plan.statute_hints),
    }
    if plan.date_start and plan.date_end:
        payload["date_range"] = {
            "start": plan.date_start.isoformat(),
            "end": plan.date_end.isoformat(),
        }
    items = [baseline_item(suite, b) for b in script.baseline]

    def respond(_system: str, user: str, schema: type) -> Mapping[str, Any]:
        name = schema.__name__
        if name == "IssueExtraction":
            return payload
        if name == "BaselineOutput":
            return {"items": items}
        m = _CHUNK.search(user)
        assert m is not None, "a classify call without a chunk"
        cluster_id = int(m.group(1)) // 10
        case = suite.case(cluster_id)
        stance = script.stances.get(str(cluster_id)) or (
            _default_stance(case, plan.user_side) if case.area in script.areas else "NEUTRAL"
        )
        return {
            "stance": stance,
            "relevance": 0.9,
            "confidence": 0.8,
            "chunk_id": f"{m.group(1)}:{m.group(2)}",
            "quote": script.quotes.get(str(cluster_id)) or case.quote,
            "rationale": script.rationale,
        }

    return respond


def scripted_free_text(scenario: Scenario) -> tuple[str, ...]:
    """Model-written free text that must never show up in a response."""
    script = scenario.script
    if script is None:
        return ()
    texts = [script.rationale, *script.plan.local_queries, *script.plan.statute_hints]
    return tuple(t for t in texts if len(t) >= 12)


# -- wiring --------------------------------------------------------------------------------------


def eval_settings(workdir: Path, *, remote: bool, **extra: Any) -> Settings:
    """Settings for an eval world: in-memory/hashing stores, a synthetic token, generous limits (so
    the rate limiter never sleeps), the scenario's H7 gate."""
    values: dict[str, Any] = dict(
        data_dir=workdir,
        embedder="hashing",
        vector_store="memory",
        llm_provider="fake",
        courtlistener_api_token=SYNTHETIC_TOKEN,
        govinfo_api_key=SYNTHETIC_TOKEN,
        # The offline harness RECORDS outbound source traffic (recorded transports) to assert what
        # each scenario sends, so it runs with live sources; the local-only guarantee has its own
        # test (tests/test_source_egress.py).
        local_only_sources=False,
        remote_search_enabled=remote,
        inbound_expansion_enabled=False,
        cl_per_minute=1000,
        cl_per_hour=10_000,
        cl_per_day=100_000,
        cl_query_reserve=0,
        cl_lookup_per_minute=1000,
        govinfo_per_hour=36_000,
        govinfo_www_per_minute=1000,
    )
    values.update(extra)
    return Settings(_env_file=None, **values)


def _build(
    suite: Suite,
    scenario: Scenario,
    provider: LLMProvider,
    *,
    scripted_baseline: bool,
    workdir: Path | None,
    settings_extra: Mapping[str, Any],
) -> ScenarioWorld:
    from casescout.sources.factory import build_courtlistener_client, build_govinfo_client

    holder = tempfile.TemporaryDirectory(prefix="casescout-eval-") if workdir is None else None
    root = Path(holder.name) if holder else Path(workdir or ".")
    data_dir = root / scenario.id
    data_dir.mkdir(parents=True, exist_ok=True)
    settings = eval_settings(data_dir, remote=scenario.remote, **dict(settings_extra))

    outbound = OutboundLog()
    store = MetadataStore(data_dir / "casescout.sqlite3")
    vectors, embedder = InMemoryVectorStore(), HashingEmbedder()
    seed_corpus(suite, store, vectors, embedder)

    from casescout.sources import Priority

    cl = build_courtlistener_client(
        settings, priority=Priority.QUERY, transport=outbound.transport(_courtlistener_answer)
    )
    gov = build_govinfo_client(
        settings, priority=Priority.QUERY, transport=outbound.transport(_govinfo_answer)
    )
    runtime = build_research_agent(
        settings,
        provider=provider,
        store=store,
        embedder=embedder,
        vectors=vectors,
        courtlistener=cl,
        govinfo=gov,
        court_resolver=lambda _cluster: "ca11",  # activates the (recorded) lookup + fetch path
    )
    baseline = None
    if scripted_baseline:
        baseline = BaselineRAG(store, vectors, embedder, provider)

    def close() -> None:
        runtime.close()
        if holder is not None:
            holder.cleanup()

    return ScenarioWorld(
        agent=runtime.agent,
        store=store,
        outbound=outbound,
        baseline=baseline,
        model_text=scripted_free_text(scenario),
        close=close,
    )


def build_offline_world(workdir: Path | None = None) -> WorldFactory:
    """The CI world factory: scripted model, seeded corpus, recorded HTTP. No key, no network."""

    def factory(suite: Suite, scenario: Scenario) -> ScenarioWorld:
        if scenario.script is None:
            raise ValueError(f"scenario {scenario.id!r} has no script (offline mode needs one)")
        provider = FakeProvider(responder=scripted_responder(suite, scenario), max_retries=0)
        return _build(
            suite,
            scenario,
            provider,
            scripted_baseline=bool(scenario.script.baseline),
            workdir=workdir,
            settings_extra={},
        )

    return factory


class RecordingProvider:
    """Wraps a real provider and records the model's own free text (rationale, planner queries and
    statute hints) so live mode can check it never reaches the response (offline mode knows its
    scripted text in advance). Passes every call through unchanged."""

    FREE_TEXT_FIELDS = ("rationale", "local_queries", "statute_hints")

    def __init__(self, inner: LLMProvider) -> None:
        self._inner = inner
        self.texts: list[str] = []

    @property
    def model(self) -> str:
        return str(getattr(self._inner, "model", "unknown"))

    def complete_structured(self, system, user, schema, *, max_tokens):  # type: ignore[no-untyped-def]
        result = self._inner.complete_structured(system, user, schema, max_tokens=max_tokens)
        data = result.value.model_dump(mode="json")
        for key in self.FREE_TEXT_FIELDS:
            value = data.get(key)
            for text in value if isinstance(value, list) else [value]:
                if isinstance(text, str) and len(text) >= 12 and text not in self.texts:
                    self.texts.append(text)
        return result


def build_live_world(settings: Settings, workdir: Path | None = None) -> WorldFactory:
    """The live world factory: the real provider from ``settings`` over the same seeded corpus.
    The baseline always runs (it makes one real call). Sources stay recorded (no real lookups)."""
    from casescout.composition import build_llm_provider

    def factory(suite: Suite, scenario: Scenario) -> ScenarioWorld:
        provider = RecordingProvider(build_llm_provider(settings, max_retries=0))
        extra = {
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "anthropic_api_key": settings.anthropic_api_key,
            "llm_timeout_seconds": settings.llm_timeout_seconds,
            "llm_max_tokens": settings.llm_max_tokens,
        }
        world = _build(
            suite, scenario, provider, scripted_baseline=True, workdir=workdir, settings_extra=extra
        )
        world.model_text = provider.texts  # filled as the real model answers
        return world

    return factory
