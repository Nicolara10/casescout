"""Audit H1 (Step 18a): a date or court subset the PLANNER derived from the situation never reaches
CourtListener, in any mode. Model-derived bounds are a LOCAL post-filter only; a remote request
carries vocabulary phrases plus the static public in-scope court list and nothing dated.

The recording transport below is the real ``CourtListenerClient`` over a ``MockTransport``, wired
through ``build_research_agent`` with the remote gate ON, so this exercises the production path.
"""

from __future__ import annotations

from urllib.parse import parse_qs

import httpx
import pytest

from agent_helpers import ISSUE_PLAN, SITUATION, make_world, scripted_responder
from casescout.agent import ResearchRequest
from casescout.composition import build_research_agent
from casescout.config import Settings
from casescout.domain import get_courts
from casescout.llm import FakeProvider
from casescout.sources import Priority
from casescout.sources.factory import build_courtlistener_client
from casescout.store import HashingEmbedder, InMemoryVectorStore, MetadataStore
from conftest import TOKEN

# A date the situation could plausibly contain (the day of an arrest), in every spelling a request
# could carry it in. None may appear in ANY outbound request, anywhere.
PRIVATE_START, PRIVATE_END = "1987-03-14", "1991-08-09"
PRIVATE_FORMS = (
    "03/14/1987",
    "08/09/1991",
    "1987-03-14",
    "1991-08-09",
    "19870314",
    "19910809",
    "1987",
    "1991",
)
SEARCH = "/api/rest/v4/search/"


class Recording:
    """A CourtListener stand-in: records every request, answers searches with no hits."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(200, json={"count": 0, "next": None, "results": []})

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def searches(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == SEARCH]


def run(tmp_path, monkeypatch, *, plan_overrides=None, remote=True):
    for name in ("CASESCOUT_LOCAL_ONLY_SOURCES", "CASESCOUT_REMOTE_SEARCH_ENABLED"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        embedder="hashing",
        vector_store="memory",
        llm_provider="fake",
        courtlistener_api_token=TOKEN,
        local_only_sources=False,  # remote search is the opt-in that needs live sources
        remote_search_enabled=remote,
        cl_per_minute=1000,
        cl_per_hour=10_000,
        cl_per_day=100_000,
        cl_query_reserve=0,
    )
    store = MetadataStore(tmp_path / "m.sqlite3")
    vectors, embedder = InMemoryVectorStore(), HashingEmbedder()
    make_world(store, vectors, embedder)
    server = Recording()
    plan = {
        **ISSUE_PLAN,
        "law_type": "FLORIDA",  # a model-shaped court subset: fla + fladistctapp (+ federal: Erie)
        "forum": {"system": "FLORIDA", "level": "APPELLATE"},
        "date_range": {"start": PRIVATE_START, "end": PRIVATE_END},
        **(plan_overrides or {}),
    }
    client = build_courtlistener_client(
        settings, priority=Priority.QUERY, transport=server.transport
    )
    rt = build_research_agent(
        settings,
        provider=FakeProvider(responder=scripted_responder(plan=plan), max_retries=0),
        store=store,
        embedder=embedder,
        vectors=vectors,
        courtlistener=client,
    )
    rt.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    rt.close()
    return server


def test_a_private_planner_date_never_appears_in_any_outbound_request(tmp_path, monkeypatch):
    server = run(tmp_path, monkeypatch)
    assert server.searches(), "the remote gate is ON: the remote leg must have run (not vacuous)"
    for request in server.requests:
        wire = f"{request.method} {request.url} {dict(request.headers)} {request.content!r}"
        for form in PRIVATE_FORMS:
            assert form not in wire, (form, wire)
        params = parse_qs(request.url.query.decode())
        assert "filed_after" not in params and "filed_before" not in params


def test_the_model_derived_court_subset_is_not_sent_either(tmp_path, monkeypatch):
    server = run(tmp_path, monkeypatch)
    expected = " ".join(sorted(get_courts()))  # the static, public list: not the planner's subset
    for request in server.searches():
        assert parse_qs(request.url.query.decode())["court"] == [expected]


def test_the_planner_date_still_filters_locally(tmp_path, monkeypatch):
    """Not sent does not mean ignored: the corpus's 2005 cases fall outside 1987-1991."""
    for name in ("CASESCOUT_LOCAL_ONLY_SOURCES", "CASESCOUT_REMOTE_SEARCH_ENABLED"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        embedder="hashing",
        vector_store="memory",
        llm_provider="fake",
    )
    store = MetadataStore(tmp_path / "m.sqlite3")
    vectors, embedder = InMemoryVectorStore(), HashingEmbedder()
    make_world(store, vectors, embedder)
    plan = {**ISSUE_PLAN, "date_range": {"start": PRIVATE_START, "end": PRIVATE_END}}
    rt = build_research_agent(
        settings,
        provider=FakeProvider(responder=scripted_responder(plan=plan), max_retries=0),
        store=store,
        embedder=embedder,
        vectors=vectors,
    )
    response = rt.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    assert response.supporting == [] and response.opposing == []
    rt.close()


@pytest.mark.parametrize("terms", [["qualified_immunity"]])
def test_only_vocabulary_phrases_travel_in_the_query(tmp_path, monkeypatch, terms):
    server = run(tmp_path, monkeypatch, plan_overrides={"area_terms": terms})
    for request in server.searches():
        q = parse_qs(request.url.query.decode())["q"]
        assert q == ['"qualified immunity"']
