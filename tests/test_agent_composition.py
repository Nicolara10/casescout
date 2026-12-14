"""The composition root: real collaborators from Settings, the remote gate, adapters, fetch."""

from __future__ import annotations

from datetime import date

import pytest

from casescout.composition import (
    CourtListenerNegativeTreatment,
    CourtListenerRemoteSearch,
    budget_limits,
    build_research_agent,
)
from casescout.config import Settings
from casescout.domain import get_courts
from casescout.ingest.fetch import fetch_and_store_cluster
from casescout.llm import FakeProvider
from casescout.retrieval import SearchFilters
from casescout.sources.errors import NotFound, SourceError
from casescout.sources.models import Cluster, SearchHit, SearchOpinion
from casescout.store import HashingEmbedder, InMemoryVectorStore, MetadataStore
from ingest_helpers import opinion_dto, paragraphs

ENV = (
    "CASESCOUT_REMOTE_SEARCH_ENABLED",
    "CASESCOUT_LLM_PROVIDER",
    "CASESCOUT_MAX_ITERATIONS",
    "CASESCOUT_INBOUND_EXPANSION_ENABLED",
    "CASESCOUT_LOCAL_ONLY_SOURCES",
)


def settings(monkeypatch, **kwargs) -> Settings:
    for var in ENV:
        monkeypatch.delenv(var, raising=False)
    return Settings(_env_file=None, **kwargs)


class FakeClient:
    """Stands in for CourtListenerClient AND GovinfoClient (only ``close`` is used at build)."""

    def __init__(self, hits=()):
        self.hits = list(hits)
        self.queries = []

    def close(self):
        pass

    def search(self, q, *, max_pages=1):
        self.queries.append(q)
        return list(self.hits)


def build(monkeypatch, tmp_path, **kwargs):
    store = MetadataStore(tmp_path / "m.sqlite3")
    runtime = build_research_agent(
        settings(monkeypatch, **kwargs.pop("settings", {})),
        provider=FakeProvider(),
        store=store,
        embedder=HashingEmbedder(),
        vectors=InMemoryVectorStore(),
        courtlistener=kwargs.pop("cl", FakeClient()),
        govinfo=FakeClient(),
        **kwargs,
    )
    return runtime


def test_gate_off_by_default_builds_every_search_consumer_without_remote(monkeypatch, tmp_path):
    runtime = build(monkeypatch, tmp_path)
    agent = runtime.agent
    assert agent._retriever._remote is None
    assert agent._good_law._remote is None
    assert agent._remote_enabled is False
    assert agent._inbound is None  # paid inbound enrichment is off too
    runtime.close()


def test_gate_on_builds_the_adapters(monkeypatch, tmp_path):
    runtime = build(
        monkeypatch,
        tmp_path,
        settings={"remote_search_enabled": True, "local_only_sources": False},
    )
    agent = runtime.agent
    assert isinstance(agent._retriever._remote, CourtListenerRemoteSearch)
    assert isinstance(agent._good_law._remote, CourtListenerNegativeTreatment)
    assert agent._remote_enabled is True
    runtime.close()


def test_inbound_expansion_is_opt_in(monkeypatch, tmp_path):
    runtime = build(
        monkeypatch,
        tmp_path,
        settings={"inbound_expansion_enabled": True, "local_only_sources": False},
    )
    assert runtime.agent._inbound is not None
    runtime.close()


def test_settings_map_to_budget_limits(monkeypatch):
    s = settings(
        monkeypatch,
        max_iterations=2,
        request_llm_calls_budget=7,
        request_cl_calls_budget=4,
        request_lookup_calls_budget=1,
        request_wall_clock_seconds=30,
    )
    limits = budget_limits(s)
    assert (limits.max_iterations, limits.llm_calls) == (2, 7)
    assert (limits.courtlistener_calls, limits.citation_lookup_calls) == (4, 1)
    assert limits.wall_clock_seconds == 30
    defaults = budget_limits(settings(monkeypatch))
    assert (defaults.llm_input_tokens, defaults.llm_output_tokens) == (250_000, 20_000)


# -- adapters ------------------------------------------------------------------------------------


def test_remote_search_adapter_sends_only_vocabulary_phrases():
    """The query is vocabulary phrases plus the STATIC public court allowlist: the model-derived
    court subset and date range (``filters``) stay a local post-filter (Step 18a, audit H1)."""
    hit = SearchHit(cluster_id=5, opinions=[SearchOpinion(id=50, snippet="a snippet")])
    client = FakeClient([hit])
    filters = SearchFilters.of(courts=["ca11"], date_range=(date(2000, 1, 2), date(2010, 3, 4)))
    got = CourtListenerRemoteSearch(client).search(["qualified_immunity"], filters)
    assert [(h.cluster_id, h.opinion_id, h.snippet) for h in got] == [(5, 50, "a snippet")]
    [query] = client.queries
    assert query.q == '"qualified immunity"'
    assert query.courts == tuple(sorted(get_courts()))  # not the model's ("ca11",)
    assert (query.filed_after, query.filed_before) == (None, None)  # not the model's dates
    with pytest.raises(Exception):  # noqa: B017 - a non-vocabulary term cannot be rendered
        CourtListenerRemoteSearch(client).search(["ZQX-CANARY-7731"], filters)


def test_remote_search_term_order_does_not_depend_on_the_models_selection():
    """FIX 4: the model's ordering (and repeats) of vocabulary terms never shapes the query."""
    filters = SearchFilters.of(courts=["ca11"])
    queries = []
    for terms in (
        ["qualified_immunity", "excessive_force", "qualified_immunity"],
        ["excessive_force", "qualified_immunity"],
        ["qualified_immunity", "excessive_force"],
    ):
        client = FakeClient()
        CourtListenerRemoteSearch(client).search(terms, filters)
        [query] = client.queries
        queries.append((query.term_ids, query.q))
    assert len(set(queries)) == 1
    assert queries[0][0] == ("excessive_force", "qualified_immunity")  # sorted, de-duplicated


def test_negative_treatment_adapter_never_drops_a_hit():
    hits = [
        SearchHit(cluster_id=1, opinions=[SearchOpinion(id=11), SearchOpinion(id=12)]),
        SearchHit(cluster_id=2),  # no opinion id: kept, unresolved
    ]
    client = FakeClient(hits)
    got = CourtListenerNegativeTreatment(client).search([100])
    assert [(h.citing_opinion_id, h.citing_cluster_id) for h in got] == [
        (11, 1),
        (12, 1),
        (None, 2),
    ]
    assert client.queries[0].q.startswith("cites:(100) AND (")
    with pytest.raises(SourceError):
        CourtListenerNegativeTreatment(client).search([1, 2, 3, 4])


# -- fetch + store a lookup-confirmed cluster -----------------------------------------------------


class FakeSource:
    def __init__(self, cluster, opinions):
        self.cluster = cluster
        self.opinions = opinions
        self.calls = []

    def get_cluster(self, cluster_id):
        self.calls.append(("cluster", cluster_id))
        if self.cluster is None:
            raise NotFound("gone")
        return self.cluster

    def get_opinion(self, opinion_id):
        self.calls.append(("opinion", opinion_id))
        return self.opinions[opinion_id]


def cluster(cluster_id=77, name="Smith v. Jones"):
    return Cluster(
        id=cluster_id,
        case_name=name,
        date_filed=date(2000, 5, 5),
        citations=[{"volume": 999, "reporter": "F.3d", "page": "1234"}],
        sub_opinions=[f"https://www.courtlistener.com/api/rest/v4/opinions/{cluster_id}0/"],
    )


TEXT = "The court holds that officers must respect clearly established constitutional rights."


def fetch(tmp_path, source, *, resolver=lambda c: "ca11", charge=lambda: True):
    store = MetadataStore(tmp_path / "f.sqlite3")
    vectors, embedder = InMemoryVectorStore(), HashingEmbedder()
    case = fetch_and_store_cluster(
        source, store, embedder, vectors, 77, court_resolver=resolver, charge=charge
    )
    return store, vectors, case


def test_fetch_stores_text_chunks_vectors_and_the_case(tmp_path):
    source = FakeSource(cluster(), {770: opinion_dto(770, 77, paragraphs(TEXT))})
    store, vectors, case = fetch(tmp_path, source)
    assert case is not None and case.case_name == "Smith v. Jones" and case.court_id == "ca11"
    assert store.get_case(77) is not None
    opinion = store.get_opinion(770)
    assert opinion is not None and TEXT in opinion.text and opinion.attributable_spans
    assert store.cluster_by_citation("999", "F.3d", "1234") == 77
    assert list(store.iter_chunks(cluster_id=77))
    assert vectors.query(HashingEmbedder().embed_query("officers rights"), 3)


def test_fetch_fails_closed(tmp_path):
    source = FakeSource(cluster(), {770: opinion_dto(770, 77, paragraphs(TEXT))})
    for kwargs in (
        {"resolver": lambda c: None},  # court unknown
        {"resolver": lambda c: "ca9"},  # out of scope
        {"charge": lambda: False},  # budget spent before any request
    ):
        store, _v, case = fetch(tmp_path / str(len(kwargs)), source, **kwargs)
        assert case is None and store.get_case(77) is None
    assert fetch(tmp_path / "nf", FakeSource(None, {}))[2] is None  # cluster not found
    empty = FakeSource(cluster(), {770: opinion_dto(770, 77, "")})
    assert fetch(tmp_path / "empty", empty)[2] is None  # no usable text


def test_fetch_charges_before_every_request(tmp_path):
    source = FakeSource(cluster(), {770: opinion_dto(770, 77, paragraphs(TEXT))})
    spent = []

    def charge():
        spent.append(len(source.calls))  # requests made so far, at each charge
        return True

    fetch(tmp_path, source, charge=charge)
    assert spent == [0, 1] and len(source.calls) == 2  # one charge per CourtListener request

    stop_after_cluster = iter([True, False])
    source2 = FakeSource(cluster(), {770: opinion_dto(770, 77, paragraphs(TEXT))})
    _s, _v, case = fetch(tmp_path / "b", source2, charge=lambda: next(stop_after_cluster, False))
    assert case is None and source2.calls == [("cluster", 77)]  # no opinion fetched, nothing stored


def test_build_research_agent_passes_the_id_factory_to_the_agent(monkeypatch, tmp_path):
    factory = lambda: "req_" + "0" * 32  # noqa: E731
    runtime = build(monkeypatch, tmp_path, id_factory=factory)
    assert runtime.agent._id_factory is factory
    assert build(monkeypatch, tmp_path / "b").agent._id_factory is not factory
