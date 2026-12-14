"""Claim S (Step 18a, ARCHITECTURE §1 H7): ANSWERING a question makes ZERO requests to any case-law
or statute source while ``local_only_sources`` (the default) is on.

Kept separate from claim M (the description IS sent to the model provider), which has its own file
(``test_llm_egress_disclosure.py``). Nothing here says the text never leaves the machine.
"""

from __future__ import annotations

import socket
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest
from pydantic import ValidationError

from agent_helpers import (
    ISSUE_PLAN,
    SITUATION,
    FakeGovinfo,
    FakeLookup,
    build,
    make_world,
    scripted_responder,
    usc,
)
from casescout.agent import ResearchRequest
from casescout.agent.statutes import StoredStatuteSource
from casescout.composition import build_research_agent
from casescout.config import Settings, check_local_only
from casescout.domain import CURRENT_STATUTE_PARSER, FederalStatute, NoticeCode
from casescout.domain.templates import NOTICE_TEMPLATES
from casescout.ingest.statutes import run_statute_preload
from casescout.llm import FakeProvider
from casescout.sources import ApiBudget, BudgetLimits, EgressDisabled, HttpCache, Priority
from casescout.sources.cache import TTL_GOVINFO
from casescout.sources.factory import build_courtlistener_client, build_govinfo_client
from casescout.sources.http import DenyAllTransport, HttpGateway
from casescout.store import HashingEmbedder, InMemoryVectorStore, MetadataStore
from conftest import FakeClock, FakeServer

ENV = (
    "CASESCOUT_LOCAL_ONLY_SOURCES",
    "CASESCOUT_REMOTE_SEARCH_ENABLED",
    "CASESCOUT_INBOUND_EXPANSION_ENABLED",
    "CASESCOUT_LLM_PROVIDER",
)
WWW = "https://www.govinfo.gov"
LINK_1983 = f"{WWW}/link/uscode/42/1983"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)


def settings(tmp_path, **extra) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        embedder="hashing",
        vector_store="memory",
        llm_provider="fake",
        **extra,
    )


# -- the setting and the refusal to start -------------------------------------------------------


def test_local_only_sources_is_on_by_default(tmp_path):
    assert Settings(_env_file=None).local_only_sources is True


@pytest.mark.parametrize("option", ["remote_search_enabled", "inbound_expansion_enabled"])
def test_local_only_with_a_live_source_option_refuses_to_start(tmp_path, option):
    with pytest.raises(ValidationError, match="LOCAL_ONLY_SOURCES") as info:
        settings(tmp_path, **{option: True})
    assert isinstance(info.value, ValueError)
    # ...and opting out of local-only is the one way to get live sources.
    assert settings(tmp_path, **{option: True, "local_only_sources": False})


def test_the_environment_cannot_combine_them_either(tmp_path, monkeypatch):
    monkeypatch.setenv("CASESCOUT_REMOTE_SEARCH_ENABLED", "true")
    with pytest.raises(ValueError, match="LOCAL_ONLY_SOURCES"):
        Settings(_env_file=None)
    monkeypatch.setenv("CASESCOUT_LOCAL_ONLY_SOURCES", "false")
    assert Settings(_env_file=None).remote_search_enabled is True


def test_composition_refuses_a_conflicting_settings_object_even_if_validation_was_skipped(
    tmp_path,
):
    """``model_construct`` skips validators; the composition root checks again, loudly."""
    bad = Settings.model_construct(local_only_sources=True, remote_search_enabled=True)
    with pytest.raises(ValueError, match="LOCAL_ONLY_SOURCES"):
        check_local_only(bad)
    store = MetadataStore(tmp_path / "m.sqlite3")
    with pytest.raises(ValueError, match="LOCAL_ONLY_SOURCES"):
        build_research_agent(
            bad,
            provider=FakeProvider(),
            store=store,
            embedder=HashingEmbedder(),
            vectors=InMemoryVectorStore(),
        )


# -- the cache-only gateway -----------------------------------------------------------------------


class Gateway:
    """A govinfo-allowlisted ``HttpGateway`` over a recording server, cache-only or not."""

    def __init__(self, tmp_path, *, network_enabled: bool):
        self.clock = FakeClock()
        self.server = FakeServer()
        self.cache = HttpCache(tmp_path / "cache.sqlite3", clock=self.clock)
        self.budget = ApiBudget(
            tmp_path / "budget.sqlite3",
            BudgetLimits(govinfo_per_hour=1000, govinfo_www_per_minute=1000),
            clock=self.clock,
            sleep=self.clock.sleep,
            monotonic=self.clock,
        )
        self.gw = HttpGateway(
            budget=self.budget,
            cache=self.cache,
            priority=Priority.QUERY,
            transport=self.server.transport,
            network_enabled=network_enabled,
            clock=self.clock,
            sleep=self.clock.sleep,
        )

    def get(self, url: str = LINK_1983, **kw):
        return self.gw.request(
            "GET",
            url,
            params={"link-type": "html"},
            ttl=TTL_GOVINFO,
            parse=lambda r: r.text,
            **kw,
        )


def test_a_cache_only_gateway_refuses_a_miss_before_any_budget_or_io(tmp_path):
    g = Gateway(tmp_path, network_enabled=False)
    with pytest.raises(EgressDisabled):
        g.get()
    assert g.server.requests == []  # nothing reached even the (ignored) injected transport
    assert g.budget.remaining("govinfo_www", Priority.QUERY)  # and nothing was reserved
    assert g.gw.network_enabled is False


def test_a_cache_only_gateway_still_serves_what_the_cache_holds(tmp_path):
    live = Gateway(tmp_path, network_enabled=True)
    live.server.on("GET", "/link/uscode/42/1983", httpx.Response(200, text="statute body"))
    assert live.get() == "statute body"  # the INGEST side fills the cache
    assert len(live.server.requests) == 1
    live.gw.close()
    cached = Gateway(tmp_path, network_enabled=False)  # same cache file, no network
    assert cached.get() == "statute body"
    assert cached.server.requests == []


def test_the_allowlist_still_runs_first_in_a_cache_only_gateway(tmp_path):
    from casescout.sources import DisallowedRequest

    g = Gateway(tmp_path, network_enabled=False)
    with pytest.raises(DisallowedRequest):  # not EgressDisabled: refused as off-list, as before
        g.get("https://evil.example.net/x")


def test_the_transport_under_a_cache_only_gateway_is_deny_all(tmp_path):
    """Belt and braces: even code that bypassed the gateway's own check cannot send."""
    g = Gateway(tmp_path, network_enabled=False)
    request = g.gw._client.build_request("GET", LINK_1983, params={"link-type": "html"})
    with pytest.raises(EgressDisabled):
        g.gw._client.send(request)
    assert g.server.requests == []
    with pytest.raises(EgressDisabled):
        DenyAllTransport().handle_request(request)


def test_a_cache_only_govinfo_client_does_not_fall_back_to_the_api(tmp_path):
    settings_ = settings(tmp_path, govinfo_api_key="SYNTHETICGOVINFOKEY00000000000000000000")
    server = FakeServer()
    client = build_govinfo_client(
        settings_, priority=Priority.QUERY, transport=server.transport, network_enabled=False
    )
    with pytest.raises(EgressDisabled):  # not MissingApiKeyError / an api.govinfo.gov attempt
        client.get_usc_section(42, "1983")
    assert server.requests == []
    client.close()


def test_a_cache_only_courtlistener_client_refuses_every_call(tmp_path):
    server = FakeServer()
    client = build_courtlistener_client(
        settings(tmp_path, courtlistener_api_token="SYNTHETICTESTTOKEN0000000000000000000000"),
        priority=Priority.QUERY,
        transport=server.transport,
        network_enabled=False,
    )
    with pytest.raises(EgressDisabled):
        client.get_cluster(1)
    assert server.requests == []
    client.close()


def test_a_source_error_from_a_refused_request_is_a_notice_not_a_crash(tmp_path):
    """A cache-only govinfo client wired in as the statute source degrades to the fixed notice."""
    world = build(tmp_path)
    cache_only = build_govinfo_client(
        settings(tmp_path), priority=Priority.QUERY, network_enabled=False
    )
    world.agent._statutes = cache_only
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    assert response.statutes == []
    assert NOTICE_TEMPLATES[NoticeCode.STATUTE_UNAVAILABLE] in response.notices
    cache_only.close()


# -- composition wiring ----------------------------------------------------------------------------


class Exploding:
    """An injected 'live' client: any use at all is a failure."""

    def __getattr__(self, name):
        raise AssertionError(f"a local-only agent touched an injected source client: {name}")

    def close(self):
        pass


def corpus(tmp_path):
    store = MetadataStore(tmp_path / "m.sqlite3")
    vectors, embedder = InMemoryVectorStore(), HashingEmbedder()
    make_world(store, vectors, embedder)
    return store, vectors, embedder


def put_statute(store, **over):
    data = {
        "title": 42,
        "section": "1983",
        "heading": "Civil action for deprivation of rights",
        "text": "STORED TEXT of section 1983",
        "source_url": "https://www.govinfo.gov/content/pkg/USCODE-2024-title42/html/x.htm",
        "retrieved_at": datetime(2026, 1, 1, tzinfo=UTC),
        "edition_year": 2024,
        "current_through": date(2025, 1, 3),
        "parser": CURRENT_STATUTE_PARSER,
    }
    store.upsert_statute(FederalStatute(**{**data, **over}))


def runtime(tmp_path, store, vectors, embedder, **kw):
    return build_research_agent(
        settings(tmp_path, **kw.pop("settings", {})),
        provider=FakeProvider(responder=scripted_responder(), max_retries=0),
        store=store,
        embedder=embedder,
        vectors=vectors,
        court_resolver=lambda cluster: "ca11",  # would activate lookup+fetch if sources were live
        **kw,
    )


def test_local_only_wires_no_source_consumer_into_the_agent(tmp_path):
    store, vectors, embedder = corpus(tmp_path)
    rt = runtime(tmp_path, store, vectors, embedder, courtlistener=Exploding(), govinfo=Exploding())
    agent = rt.agent
    assert agent._retriever._remote is None and agent._good_law._remote is None
    assert agent._lookup is None and agent._fetcher is None and agent._inbound is None
    assert isinstance(agent._statutes, StoredStatuteSource)
    rt.close()


def test_the_default_runtime_builds_cache_only_query_clients(tmp_path):
    store, vectors, embedder = corpus(tmp_path)
    rt = runtime(tmp_path, store, vectors, embedder)  # clients built by the factory itself
    assert rt.courtlistener._gw.network_enabled is False
    assert rt.govinfo._gw.network_enabled is False
    opted_out = runtime(
        tmp_path / "b", store, vectors, embedder, settings={"local_only_sources": False}
    )
    assert opted_out.courtlistener._gw.network_enabled is True
    rt.close()
    opted_out.close()


class Recorder:
    """Every way a request could leave the process, recorded instead of performed."""

    def __init__(self, monkeypatch):
        self.attempts: list[str] = []
        real_send = httpx.Client.send

        def send(client, request, **kw):
            self.attempts.append(f"httpx.Client.send {request.method} {request.url.host}")
            return real_send(client, request, **kw)

        def connect(sock, address):
            self.attempts.append(f"socket.connect {address!r}")
            raise OSError("blocked by test")

        monkeypatch.setattr(httpx.Client, "send", send)
        monkeypatch.setattr(socket.socket, "connect", connect)
        monkeypatch.setattr(socket.socket, "connect_ex", lambda s, a: self.attempts.append(a) or 1)
        monkeypatch.setattr(socket, "getaddrinfo", self._resolve)

    def _resolve(self, host, *args, **kw):
        self.attempts.append(f"getaddrinfo {host}")
        raise OSError("blocked by test")


def test_answering_a_question_makes_zero_requests_to_any_source(tmp_path, monkeypatch):
    """THE claim-S test. Every capability is wired exactly as in production; the situation text is
    a canary; the corpus cites 42 U.S.C. § 1983, so a statute is wanted; and the stored statute
    answers it. Nothing may reach httpx, a socket, or a name lookup."""
    store, vectors, embedder = corpus(tmp_path)
    put_statute(store)
    rt = runtime(tmp_path, store, vectors, embedder)
    recorder = Recorder(monkeypatch)
    response = rt.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    assert recorder.attempts == []
    assert response.supporting and response.opposing  # a real answer, not a degenerate run
    [statute] = response.statutes
    assert statute.text == "STORED TEXT of section 1983"  # served from the store
    assert (statute.edition_year, statute.current_through) == (2024, date(2025, 1, 3))
    assert NOTICE_TEMPLATES[NoticeCode.STATUTE_CURRENCY_UNKNOWN] not in response.notices
    rt.close()


def test_the_zero_request_claim_survives_a_missing_statute_and_a_hostile_hint(
    tmp_path, monkeypatch
):
    store, vectors, embedder = corpus(tmp_path)  # no statute stored at all
    plan = {**ISSUE_PLAN, "statute_hints": ["18 U.S.C. § 242", "42 U.S.C. § 1983"]}
    rt = build_research_agent(
        settings(tmp_path),
        provider=FakeProvider(responder=scripted_responder(plan=plan), max_retries=0),
        store=store,
        embedder=embedder,
        vectors=vectors,
    )
    recorder = Recorder(monkeypatch)
    response = rt.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    assert recorder.attempts == []
    assert response.statutes == []  # not stored, so not shown; and still no request
    rt.close()


def test_without_local_only_the_same_run_does_use_the_source(tmp_path, monkeypatch):
    """The control: the recorder is not blind. With sources live, the statute IS requested."""
    store, vectors, embedder = corpus(tmp_path)

    class LiveGovinfo(FakeGovinfo):
        def close(self):
            pass

    class LiveCourtListener(FakeLookup):
        def close(self):
            pass

    gov = LiveGovinfo()
    rt = runtime(
        tmp_path,
        store,
        vectors,
        embedder,
        settings={"local_only_sources": False},
        courtlistener=LiveCourtListener(),
        govinfo=gov,
    )
    rt.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    assert (42, "1983") in gov.calls
    rt.close()


# -- statute preload (ingest) -----------------------------------------------------------------------


def test_the_preload_stores_cited_statutes_once_and_only_via_the_validated_parser(tmp_path):
    store, _vectors, _embedder = corpus(tmp_path)
    source = FakeGovinfo({(42, "1983"): usc(42, "1983", "PRELOADED TEXT")})
    first = run_statute_preload(store, source)
    assert (first.wanted, first.stored, first.already) == (1, 1, 0)
    assert store.get_statute(42, "1983").text == "PRELOADED TEXT"
    assert source.calls == [(42, "1983")]
    second = run_statute_preload(store, source)  # idempotent: no second fetch
    assert (second.stored, second.already) == (0, 1) and source.calls == [(42, "1983")]


def test_the_preload_does_not_store_text_without_parser_provenance(tmp_path):
    store, _vectors, _embedder = corpus(tmp_path)
    bare = usc(42, "1983").model_copy(update={"parser": None})
    report = run_statute_preload(store, FakeGovinfo({(42, "1983"): bare}))
    assert (report.stored, report.rejected) == (0, 1)
    assert store.get_statute(42, "1983") is None


def test_the_preload_reports_failures_and_absent_sections_without_stopping(tmp_path):
    from casescout.sources.errors import SourceError

    store, _vectors, _embedder = corpus(tmp_path)
    source = FakeGovinfo({})
    assert run_statute_preload(store, source).absent == 1
    source.raises = SourceError("govinfo down")
    report = run_statute_preload(store, source)
    assert report.errors and report.stored == 0


def test_a_stored_statute_from_an_older_parser_is_not_trusted_at_query_time(tmp_path):
    store, _vectors, _embedder = corpus(tmp_path)
    put_statute(store, parser=None)
    assert StoredStatuteSource(store).get_usc_section(42, "1983") is None
    assert store.statute_keys() == set()  # so the next preload re-fetches it


def test_the_statutes_ingest_command_is_registered_and_uses_the_network_side(
    tmp_path, monkeypatch, capsys
):
    """``python -m casescout.ingest statutes`` builds an INGEST-priority, network-enabled client."""
    from casescout.ingest import __main__ as ingest_main

    built = {}

    class FakeClient(FakeGovinfo):
        def close(self):
            pass

    def fake_build(settings_, *, priority, **kw):
        built.update(priority=priority, kw=kw)
        return FakeClient({(42, "1983"): usc(42, "1983")})

    monkeypatch.setattr(ingest_main, "build_govinfo_client", fake_build)
    monkeypatch.setenv("CASESCOUT_DATA_DIR", str(tmp_path / "data"))
    from casescout.config import get_settings

    get_settings.cache_clear()
    with MetadataStore(tmp_path / "data" / "casescout.sqlite3") as store:
        make_world(store, InMemoryVectorStore(), HashingEmbedder())
    assert ingest_main.main(["statutes", "--limit", "5"]) == 0
    assert built["priority"] is Priority.INGEST and "network_enabled" not in built["kw"]
    assert "1 stored now" in capsys.readouterr().out
    get_settings.cache_clear()


def test_a_preloaded_statute_is_answered_with_currency_unknown_when_govinfo_gave_none(tmp_path):
    store, vectors, embedder = corpus(tmp_path)
    put_statute(store, current_through=None)
    rt = runtime(tmp_path, store, vectors, embedder)
    response = rt.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    [statute] = response.statutes
    assert statute.current_through is None and statute.currency_known is False
    assert NOTICE_TEMPLATES[NoticeCode.STATUTE_CURRENCY_UNKNOWN] in response.notices
    rt.close()


def test_cache_ttl_does_not_matter_to_the_stored_statute(tmp_path):
    """The store, not the 30-day HTTP cache, is what local-only statutes rely on."""
    assert timedelta(days=30) == TTL_GOVINFO
    store, vectors, embedder = corpus(tmp_path)
    put_statute(store, retrieved_at=datetime(2020, 1, 1, tzinfo=UTC))
    assert StoredStatuteSource(store).get_usc_section(42, "1983") is not None


def test_the_recorder_is_not_blind_to_a_live_client(tmp_path, monkeypatch):
    """Sanity for the zero-request tests: a NETWORK-ENABLED gateway's attempt is recorded."""
    recorder = Recorder(monkeypatch)
    live = Gateway(tmp_path, network_enabled=True)
    live.server.on("GET", "/link/uscode/42/1983", httpx.Response(200, text="x"))
    live.get()
    assert recorder.attempts == ["httpx.Client.send GET www.govinfo.gov"]
    refused = Gateway(tmp_path / "b", network_enabled=False)
    with pytest.raises(EgressDisabled):
        refused.get()
    assert recorder.attempts == ["httpx.Client.send GET www.govinfo.gov"]  # unchanged


def test_the_api_refuses_to_start_on_a_conflicting_configuration(tmp_path):
    from casescout.api import create_app

    bad = Settings.model_construct(local_only_sources=True, inbound_expansion_enabled=True)
    with pytest.raises(ValueError, match="LOCAL_ONLY_SOURCES"):
        create_app(bad)
