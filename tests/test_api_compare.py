"""Step 16: ``POST /compare`` (gated). The agent and baseline run on FakeProvider over a seeded
corpus; no network, no key (ARCHITECTURE §14, §15 ``api`` row)."""

from __future__ import annotations

import json
import logging
import os

import pytest
from fastapi.testclient import TestClient

from agent_helpers import SITUATION
from casescout.agent import ResearchRequest
from casescout.api import ApiDeps, create_app
from casescout.api.middleware import CSP
from casescout.config import Settings
from casescout.domain import REDACTED_PLACEHOLDER, CompareResult, FailureCategory, SubCategory
from casescout.evals import BaselineRAG, CompareEngine
from casescout.llm import LLMError
from casescout.sources import ApiBudget, BudgetLimits
from casescout.sources.errors import BudgetExhausted
from evals_helpers import (
    CANARY,
    DISSENT_SENTENCE,
    FLORIDA_QUOTE,
    build_world,
)

SECRET = "sk-ant-SECRETKEY-do-not-log-0123456789"
PROBLEM = "application/problem+json"
BODY = {"situation": SITUATION, "side": "PLAINTIFF"}


def make_settings(tmp_path, **kwargs) -> Settings:
    return Settings(
        **kwargs,
        _env_file=None,
        data_dir=tmp_path / "data",
        anthropic_api_key=SECRET,
        courtlistener_api_token="CLTOKEN" + "0" * 33,
        govinfo_api_key=SECRET + "-gov",
    )


@pytest.fixture
def caplog(caplog):
    logger = logging.getLogger("casescout")
    logger.addHandler(caplog.handler)
    yield caplog
    logger.removeHandler(caplog.handler)


@pytest.fixture
def world(tmp_path):
    w = build_world(tmp_path)
    yield w
    w.store.close()


def engine(world) -> CompareEngine:
    baseline = BaselineRAG(world.store, world.vectors, world.embedder, world.provider)
    return CompareEngine(world.agent, baseline, world.store)


def make_app(tmp_path, world, comparer=None, *, compare=True, agent=None):
    deps = ApiDeps(
        agent=agent or world.agent,
        corpus=world.store,
        budget=ApiBudget(tmp_path / "budget.sqlite3", BudgetLimits()),
        comparer=comparer if comparer is not None else engine(world),
    )
    app = create_app(make_settings(tmp_path, enable_compare=compare), deps=deps)
    return app, TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def client(tmp_path, world):
    return make_app(tmp_path, world)[1]


def leaves(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for inner in value.values():
            yield from leaves(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from leaves(inner)


# -- gating ---------------------------------------------------------------------------------------


def test_compare_is_off_by_default_and_the_route_does_not_exist(tmp_path, world):
    assert Settings(_env_file=None).enable_compare is False
    app, client = make_app(tmp_path, world, compare=False)
    assert "/compare" not in {getattr(r, "path", None) for r in app.routes}
    r = client.post("/compare", json=BODY)
    assert r.status_code == 404 and r.headers["content-type"].startswith(PROBLEM)
    assert client.get("/compare").status_code == 404  # not even a 405


def test_compare_is_registered_only_when_enabled(tmp_path, world):
    app, client = make_app(tmp_path, world)
    assert "/compare" in {getattr(r, "path", None) for r in app.routes}
    r = client.post("/compare", json=BODY)
    assert r.status_code == 200
    CompareResult.model_validate(r.json())


def test_flipping_the_flag_does_not_change_research(tmp_path, world):
    _, off = make_app(tmp_path, world, compare=False)
    _, on = make_app(tmp_path, world, compare=True)
    a, b = off.post("/research", json=BODY), on.post("/research", json=BODY)
    assert a.status_code == b.status_code == 200
    assert set(a.json()) == set(b.json())


def test_enabled_but_without_a_comparer_fails_closed(tmp_path, world):
    deps = ApiDeps(
        agent=world.agent,
        corpus=world.store,
        budget=ApiBudget(tmp_path / "b.sqlite3", BudgetLimits()),
    )
    app = create_app(make_settings(tmp_path, enable_compare=True), deps=deps)
    r = TestClient(app, raise_server_exceptions=False).post("/compare", json=BODY)
    assert r.status_code == 500 and r.json()["code"] == "internal_error"


def test_build_deps_builds_a_comparer_only_when_enabled(tmp_path, monkeypatch):
    import types

    import casescout.api.app as api_app

    built = []
    fake_runtime = types.SimpleNamespace(agent=object(), store=None, close=lambda: None)
    monkeypatch.setattr(api_app, "build_research_agent", lambda s, **kw: fake_runtime)
    monkeypatch.setattr(
        api_app, "build_compare_engine", lambda s, r: built.append(r) or "the-engine"
    )
    assert api_app.build_deps(make_settings(tmp_path)).comparer is None and built == []
    assert api_app.build_deps(make_settings(tmp_path, enable_compare=True)).comparer == "the-engine"
    assert built == [fake_runtime]


# -- the comparison and the no-leak guarantee ----------------------------------------------------


def test_compare_runs_both_engines_and_reports_counts_not_text(client, world):
    r = client.post("/compare", json=BODY)
    assert r.status_code == 200
    body = r.json()
    result = CompareResult.model_validate(body)
    # CaseScout's own answer, in full
    assert result.casescout.supporting and result.casescout.opposing
    assert result.casescout.disclaimer
    # the baseline: exact counts, one verified item from the store, placeholders for the rest
    base = body["baseline"]
    assert base["items_total"] == 5 and len(base["verified"]) == 1
    assert base["failure_counts"] == {
        "nonexistent_citation": 1,
        "unknown_case_name": 0,
        "unverifiable_quote": 1,
        "dissent_sourced": 1,
        "out_of_jurisdiction": 1,
    }
    assert base["fabricated_authority"] == 2
    assert [x["text"] for x in base["redacted"]] == [REDACTED_PLACEHOLDER] * 4
    assert base["verified"][0]["case"] == json.loads(world.store.get_case(1).model_dump_json())
    # one model call for the baseline, on top of the agent's
    assert base["usage"]["llm_calls"] == 1
    assert any(c.schema.__name__ == "BaselineOutput" for c in world.provider.calls)


def test_no_raw_baseline_text_anywhere_in_the_compare_json(client, world):
    from casescout.evals.baseline import BASELINE_SYSTEM_PROMPT

    r = client.post("/compare", json=BODY)
    assert r.status_code == 200
    text = r.text
    assert CANARY not in text  # fabricated name, cite and altered quote of the baseline
    for secret in (
        "Nobody",
        "9042 F.3d",
        DISSENT_SENTENCE,
        FLORIDA_QUOTE,
        "<excerpt",
        "submit_Baseline",
    ):
        assert secret not in text
    assert BASELINE_SYSTEM_PROMPT[:40] not in text
    # every string of the baseline subtree is the placeholder, an enum, or text the store holds
    verified = r.json()["baseline"]["verified"][0]
    stored_passage = world.store.get_opinion(verified["passage"]["opinion_id"]).text[
        verified["passage"]["start"] : verified["passage"]["end"]
    ]
    allowed = (
        {REDACTED_PLACEHOLDER, stored_passage}
        | {c.value for c in FailureCategory}
        | {c.value for c in SubCategory}
        | {"supporting", "opposing"}
        | set(leaves(json.loads(world.store.get_case(1).model_dump_json())))
    )
    assert [s for s in leaves(r.json()["baseline"]) if s not in allowed] == []


def test_a_fabricated_baseline_answer_of_only_canaries_is_all_redacted(tmp_path):
    only_fake = [
        {
            "case_name": f"{CANARY} v. Fabricated",
            "citation": f"{CANARY} 123 F.3d 456",
            "quoted_passage": f"{CANARY}: a made-up holding that sounds very authoritative indeed.",
            "claimed_stance": "supporting",
        }
    ] * 3
    w = build_world(tmp_path, items=only_fake)
    try:
        _, client = make_app(tmp_path, w)
        r = client.post("/compare", json=BODY)
    finally:
        w.store.close()
    assert r.status_code == 200 and CANARY not in r.text
    base = r.json()["baseline"]
    assert base["verified"] == [] and base["fabricated_authority"] == 3
    assert [x["category"] for x in base["redacted"]] == ["nonexistent_citation"] * 3


def test_user_text_is_echoed_only_in_casescouts_own_issue_field(client):
    r = client.post("/compare", json=BODY)
    assert r.json()["casescout"]["issue"]["user_input_echo"] == SITUATION
    assert SITUATION not in json.dumps(r.json()["baseline"])


# -- boundary guard -------------------------------------------------------------------------------


class LeakyComparer:
    """A comparer that (wrongly) lets baseline text through; the API boundary must refuse."""

    def __init__(self, good: CompareResult) -> None:
        leaky = good.model_copy(deep=True)
        leaky.baseline.redacted[0] = leaky.baseline.redacted[0].model_construct(
            category=FailureCategory.NONEXISTENT_CITATION, text=f"{CANARY} v. Nobody, 1 F.3d 1"
        )
        self.result = leaky

    def run(self, request: ResearchRequest) -> CompareResult:
        return self.result


def test_the_api_boundary_refuses_a_result_carrying_baseline_text(tmp_path, world, caplog):
    good = engine(world).run(ResearchRequest(SITUATION, "PLAINTIFF"))
    _, client = make_app(tmp_path, world, LeakyComparer(good))
    r = client.post("/compare", json=BODY)
    assert r.status_code == 500 and r.json()["code"] == "internal_error"
    assert CANARY not in r.text
    assert all(
        CANARY not in rec.getMessage() and CANARY not in str(getattr(rec, "fields", ""))
        for rec in caplog.records
    )


# -- contract parity with /research --------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "fields"),
    [
        ({}, ["situation"]),
        ({"situation": ""}, ["situation"]),
        ({"situation": "x" * 4001}, ["situation"]),
        ({"situation": "   "}, ["situation"]),
        ({"situation": "ok", "side": "s" * 201}, ["side"]),
        ({"situation": "ok", "extra": 1}, ["body"]),
    ],
)
def test_same_input_limits_as_research_and_no_engine_runs(client, world, payload, fields):
    world.provider.calls.clear()
    r = client.post("/compare", json=payload)
    assert r.status_code == 422 and r.json()["code"] == "invalid_request"
    assert r.json()["fields"] == fields
    twin = client.post("/research", json=payload)  # byte-for-byte the same rejection
    assert (twin.status_code, twin.json()["fields"], twin.json()["code"]) == (
        422,
        fields,
        "invalid_request",
    )
    assert world.provider.calls == []  # neither engine ran
    assert r.headers["content-type"].startswith(PROBLEM)


def test_boundary_lengths_are_accepted(client):
    r = client.post("/compare", json={"situation": "x" * 4000, "side": "s" * 200})
    assert r.status_code == 200


def test_oversized_body_is_rejected_before_parsing(client):
    r = client.post("/compare", content='{"situation": "' + "x" * 80_000 + '"}')
    assert r.status_code == 413


def test_security_headers_and_request_id_on_success_and_error(client):
    for r in (client.post("/compare", json=BODY), client.post("/compare", json={})):
        assert r.headers["content-security-policy"] == CSP
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["referrer-policy"] == "no-referrer"
        assert r.headers["x-frame-options"]
    ok = client.post("/compare", json=BODY)
    assert ok.headers["x-request-id"] == ok.json()["casescout"]["request_id"]


def test_a_disallowed_host_is_refused(client):
    r = client.post("/compare", json=BODY, headers={"Host": "evil.example"})
    assert r.status_code == 400 and "content-security-policy" in r.headers


class RaisingComparer:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def run(self, request):
        raise self.exc


@pytest.mark.parametrize(
    ("exc", "status", "code"),
    [
        (BudgetExhausted("courtlistener secret-detail", retry_after=7), 503, "budget_exhausted"),
        (LLMError("model said CANARY-LEAK"), 502, "llm_error"),
        (RuntimeError("boom CANARY-LEAK"), 500, "internal_error"),
    ],
)
def test_engine_errors_map_to_the_same_problem_json_without_leaking(
    tmp_path, world, caplog, exc, status, code
):
    _, client = make_app(tmp_path, world, RaisingComparer(exc))
    r = client.post("/compare", json=BODY)
    assert r.status_code == status and r.json()["code"] == code
    assert r.headers["content-type"].startswith(PROBLEM)
    if status == 503:
        assert r.headers["retry-after"] == "8"
    for needle in ("CANARY-LEAK", "secret-detail", SITUATION):
        assert needle not in r.text
        assert all(needle not in rec.getMessage() for rec in caplog.records)


def test_budget_exhausted_from_the_real_agent_inside_a_compare_run_is_the_mapped_problem(
    tmp_path, world
):
    class ExhaustedAgent:
        def run(self, request):
            raise BudgetExhausted("citation lookup", retry_after=None)

    baseline = BaselineRAG(world.store, world.vectors, world.embedder, world.provider)
    comparer = CompareEngine(ExhaustedAgent(), baseline, world.store)
    world.provider.calls.clear()
    _, client = make_app(tmp_path, world, comparer)
    r = client.post("/compare", json=BODY)
    assert r.status_code == 503 and r.json()["code"] == "budget_exhausted"
    assert world.provider.calls == []  # the baseline never ran after the agent failed


def test_an_exhausted_baseline_call_budget_is_a_model_error_problem(tmp_path, world):
    from casescout.agent import BudgetLimits as AgentLimits

    baseline = BaselineRAG(
        world.store, world.vectors, world.embedder, world.provider, limits=AgentLimits(llm_calls=0)
    )
    _, client = make_app(tmp_path, world, CompareEngine(world.agent, baseline, world.store))
    r = client.post("/compare", json=BODY)
    assert r.status_code == 502 and r.json()["code"] == "llm_error"


def test_logs_hold_only_length_hash_and_counts(client, caplog):
    caplog.set_level(logging.DEBUG, logger="casescout")
    assert client.post("/compare", json=BODY).status_code == 200
    events = {r.getMessage() for r in caplog.records}
    assert {"compare_start", "compare_done"} <= events
    blob = " ".join(
        r.getMessage() + json.dumps(getattr(r, "fields", {}), default=str) for r in caplog.records
    )
    assert SITUATION not in blob and "ZQX-CANARY" not in blob and CANARY not in blob
    done = next(r for r in caplog.records if r.getMessage() == "compare_done")
    assert done.fields["baseline_total"] == 5 and done.fields["baseline_verified"] == 1


def test_compare_shares_the_research_concurrency_slots(tmp_path, world):
    """A failing compare run releases its slot (next request is served, not 429)."""
    app, client = make_app(tmp_path, world, RaisingComparer(RuntimeError("x")))
    for _ in range(4):  # default cap is 2: a leaked slot would 429 by now
        assert client.post("/compare", json=BODY).status_code == 500


def test_research_is_unchanged_by_compare_being_on(client):
    r = client.post("/research", json=BODY)
    assert r.status_code == 200 and "baseline" not in r.json()


def test_compare_is_not_part_of_the_web_page(client):
    page = client.get("/")
    assert page.status_code == 200 and "compare" not in page.text.lower()
    assert client.get("/static/app.js").status_code in (200, 404)


@pytest.mark.live
def test_live_compare_against_a_real_agent_from_settings():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set")
    settings = Settings(enable_compare=True)
    if not settings.metadata_db_file.exists():
        pytest.skip("no local corpus: run `python -m casescout.ingest` first")
    with TestClient(create_app(settings)) as live:
        r = live.post(
            "/compare",
            json={
                "situation": "I represent a plaintiff injured when a police officer used force "
                "during an arrest in Florida; the officer claims qualified immunity.",
                "side": "PLAINTIFF",
            },
        )
    assert r.status_code == 200
    result = CompareResult.model_validate(r.json())
    assert result.baseline.items_total == len(result.baseline.verified) + len(
        result.baseline.redacted
    )
    assert {x.text for x in result.baseline.redacted} <= {REDACTED_PLACEHOLDER}
