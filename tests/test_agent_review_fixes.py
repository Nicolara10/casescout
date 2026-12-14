"""Review fixes for Step 13: exact budgets, hard filters on every path, fail-soft fetch/plan/cache,
the composition gates, and the three survivor tests."""

from __future__ import annotations

import itertools
import sys
import threading
import types

import pytest

import agent_helpers
from agent_helpers import (
    FETCHED_CLUSTER,
    ISSUE_PLAN,
    ConcurrencyProbe,
    FakeLookup,
    build,
    scripted_responder,
)
from casescout.agent import BudgetLedger, BudgetLimits, ResearchRequest, Resource
from casescout.agent.agent import MAX_TREATMENT_OPINIONS, remote_check_cost
from casescout.agent.classify import StanceStage
from casescout.agent.metering import LLMBudgetExceeded, MeteredProvider
from casescout.analysis.issues import IssueExtractor
from casescout.composition import build_llm_provider, build_research_agent
from casescout.domain import NOTICE_TEMPLATES, NoticeCode
from casescout.graph import FakeNegativeTreatmentSearch
from casescout.llm import AnthropicProvider, FakeProvider, LLMError, LLMOutputError
from casescout.retrieval import FakeRemoteSearch
from casescout.store import HashingEmbedder, InMemoryVectorStore, MetadataStore
from ingest_helpers import make_case
from llm_helpers import FakeAnthropicClient, response, tool_use
from test_agent_composition import FakeClient, settings
from test_agent_selfcheck_budget import EMPTY_PLAN

REQUEST = ResearchRequest("I represent the plaintiff in federal court.", "PLAINTIFF")


def notice(code: NoticeCode) -> str:
    return NOTICE_TEMPLATES[code]


def plans(provider):
    return [c for c in provider.calls if c.schema.__name__ == "IssueExtraction"]


# -- B1: exact metering --------------------------------------------------------------------------


def test_failed_validation_settles_the_real_tokens_not_the_hold():
    ledger = BudgetLedger(BudgetLimits())
    provider = FakeProvider([{"bogus": 1}], max_retries=0)
    extractor = IssueExtractor(MeteredProvider(provider, ledger), max_tokens=1024)
    with pytest.raises(LLMOutputError) as caught:
        extractor.extract("a situation")
    call = provider.last_call
    expected_in = max(1, (len(call.system) + len(call.user)) // 4)
    usage = ledger.usage()
    assert usage.llm_calls == 1
    assert usage.input_tokens == expected_in == caught.value.input_tokens
    assert 0 < usage.output_tokens < 1024  # real output, not the worst-case hold
    assert ledger.snapshot()["held_calls"] == 0


def test_first_attempt_invalid_then_valid_counts_both_calls_and_exact_input_tokens(tmp_path):
    attempts = iter([{"bogus": 1}])  # the first plan is schema-invalid

    def override(system, user, schema):
        if schema.__name__ == "IssueExtraction":
            return next(attempts, None)
        return None

    provider = FakeProvider(responder=scripted_responder(override=override), max_retries=0)
    world = build(tmp_path, provider=provider)
    response = world.agent.run(REQUEST)
    assert len(plans(provider)) == 2  # invalid, then the agent's own second ask
    assert response.usage.llm_calls == len(provider.calls) == 2 + 5  # every invocation is 1 call
    exact_in = sum(max(1, (len(c.system) + len(c.user)) // 4) for c in provider.calls)
    assert response.usage.input_tokens == exact_in
    assert response.supporting


def test_worst_case_holds_stop_four_concurrent_calls_from_overshooting_output_tokens(tmp_path):
    probe = ConcurrencyProbe()
    base = scripted_responder(on_stance=probe)

    def fat(system, user, schema):
        out = base(system, user, schema)
        if schema.__name__ != "IssueExtraction":
            out["rationale"] = "r" * 2000  # ~500 real output tokens per call
        return out

    cap = 3500  # < 4 x 1024 worst-case holds: not all four workers may be in flight at once
    world = build(
        tmp_path,
        provider=FakeProvider(responder=fat, max_retries=0),
        limits=BudgetLimits(llm_output_tokens=cap),
        clusters=range(1, 21),
    )
    response = world.agent.run(REQUEST)
    assert response.usage.output_tokens <= cap
    assert probe.peak <= 3
    assert notice(NoticeCode.BUDGET_LLM_TOKENS) in response.notices


def test_anthropic_provider_reports_spend_on_output_errors():
    from pydantic import BaseModel, ConfigDict

    class Answer(BaseModel):
        model_config = ConfigDict(extra="forbid")
        n: int

    client = FakeAnthropicClient(
        response(tool_use("submit_Answer", {"n": "x"}), input_tokens=11, output_tokens=7)
    )
    provider = AnthropicProvider("k", "m", client=client, max_retries=0)
    with pytest.raises(LLMOutputError) as caught:
        provider.complete_structured("s", "u", Answer, max_tokens=10)
    assert (caught.value.input_tokens, caught.value.output_tokens) == (11, 7)
    assert len(client.calls) == 1
    assert LLMError("x").input_tokens is None  # unknown unless a provider says so


# -- B3: timeouts at the composition root --------------------------------------------------------


def test_model_client_gets_a_timeout_and_small_transport_retries(monkeypatch):
    made = {}

    class Anthropic:
        def __init__(self, **kwargs):
            made.update(kwargs)

    class DefaultHttpxClient:  # the production client's settings are asserted in the egress tests
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setitem(
        sys.modules,
        "anthropic",
        types.SimpleNamespace(Anthropic=Anthropic, DefaultHttpxClient=DefaultHttpxClient),
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    provider = build_llm_provider(settings(monkeypatch), max_retries=0)
    assert isinstance(provider, AnthropicProvider)
    provider._get_client()
    assert made["timeout"] == 30.0 and made["max_retries"] == 1
    assert "api_key" in made
    custom = build_llm_provider(
        settings(monkeypatch, llm_timeout_seconds=12, llm_transport_retries=0)
    )
    custom._client = None
    custom._get_client()
    assert made["timeout"] == 12 and made["max_retries"] == 0


def test_timeout_settings_are_bounded(monkeypatch):
    with pytest.raises(ValueError):
        settings(monkeypatch, llm_timeout_seconds=0)
    with pytest.raises(ValueError):
        settings(monkeypatch, llm_timeout_seconds=600)


def build_runtime(monkeypatch, tmp_path, *, live_sources=False, **kwargs):
    return build_research_agent(
        settings(monkeypatch, **({"local_only_sources": False} if live_sources else {})),
        store=MetadataStore(tmp_path / "m.sqlite3"),
        embedder=HashingEmbedder(),
        vectors=InMemoryVectorStore(),
        courtlistener=FakeClient(),
        govinfo=FakeClient(),
        **kwargs,
    )


def test_the_agents_own_provider_never_retries_internally(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    runtime = build_runtime(monkeypatch, tmp_path)
    provider = runtime.agent._provider
    assert isinstance(provider, AnthropicProvider)
    assert provider._max_retries == 0 and provider._timeout == 30.0
    runtime.close()


# -- M2: no resolver, no lookup/fetch path ---------------------------------------------------------


def test_without_a_court_resolver_there_is_no_fetcher(monkeypatch, tmp_path):
    runtime = build_runtime(monkeypatch, tmp_path, live_sources=True)
    assert runtime.agent._fetcher is None
    runtime.close()
    with_resolver = build_runtime(
        monkeypatch, tmp_path / "b", live_sources=True, court_resolver=lambda c: "ca11"
    )
    assert with_resolver.agent._fetcher is not None
    with_resolver.close()


def test_no_fetcher_means_no_lookup_call_at_all(tmp_path):
    world = build(tmp_path)
    world.agent._fetcher = None
    response = world.agent.run(REQUEST)
    assert world.lookup.calls == [] and response.usage.remote_requests == 0
    assert notice(NoticeCode.BUDGET_CITATION_LOOKUP) not in response.notices


# -- M1: a failed fetch is a notice, never a 500 -------------------------------------------------


@pytest.mark.parametrize("error", [ValueError("bad"), RuntimeError("chroma down"), KeyError("x")])
def test_fetch_failures_of_any_kind_still_answer(tmp_path, error):
    world = build(tmp_path)

    def boom(cluster_id, charge):
        raise error

    world.fetcher.fetch_and_store = boom  # type: ignore[method-assign]
    response = world.agent.run(REQUEST)
    assert response.supporting and response.opposing
    assert notice(NoticeCode.FETCH_FAILED) in response.notices
    assert FETCHED_CLUSTER not in {c.cluster_id for c in response.unclassified_candidates}


# -- M3: the hard filters hold on every path -------------------------------------------------------


def test_a_stored_out_of_filter_case_resolved_by_lookup_is_not_listed(tmp_path, monkeypatch):
    monkeypatch.setitem(agent_helpers.COURTS, 9, "fla")  # stored, but not in a federal scope
    world = build(
        tmp_path,
        clusters=(1, 2, 3, 4, 5, 9),
        lookup=FakeLookup(found={_unstored_key(): 9}),
    )
    assert world.store.get_case(9).court_id == "fla"
    response = world.agent.run(REQUEST)
    listed = {c.cluster_id for c in response.unclassified_candidates}
    listed |= {r.case.cluster_id for r in [*response.supporting, *response.opposing]}
    assert 9 not in listed
    assert world.fetcher.calls == []  # it was already stored: nothing fetched


def _unstored_key():
    from casescout.domain import CitationKey

    return CitationKey(volume="999", reporter="F.3d", page="1234")


def test_a_replan_with_narrower_dates_drops_carried_over_candidates(tmp_path):
    plan_seq = itertools.chain([ISSUE_PLAN], itertools.repeat(EMPTY_PLAN))

    def override(system, user, schema):
        return dict(next(plan_seq)) if schema.__name__ == "IssueExtraction" else None

    provider = FakeProvider(responder=scripted_responder(override=override))
    world = build(tmp_path, provider=provider, clusters=(1, 2))  # no opposing: pass 1 retries
    response = world.agent.run(REQUEST)
    assert len(plans(provider)) == 3
    # pass 1 really did find them (so they are carried candidates), and the re-plan excluded 2005
    assert any(c.schema.__name__ != "IssueExtraction" for c in provider.calls)
    shown = {r.case.cluster_id for r in [*response.supporting, *response.opposing]}
    shown |= {c.cluster_id for c in response.unclassified_candidates}
    assert shown == set()  # nothing filed outside the final date range is listed
    assert response.issue.user_input_echo == REQUEST.situation


# -- nits ----------------------------------------------------------------------------------------


def test_a_failed_replan_keeps_the_previous_answer_and_says_so(tmp_path):
    seen = []

    def override(system, user, schema):
        if schema.__name__ != "IssueExtraction":
            return None
        seen.append(1)
        if len(seen) == 1:
            return dict(ISSUE_PLAN)
        raise LLMError("model unavailable")

    provider = FakeProvider(responder=scripted_responder(override=override))
    world = build(tmp_path, provider=provider, clusters=(1, 2))  # weak: wants a retry
    response = world.agent.run(REQUEST)
    assert len(seen) == 2
    assert {r.case.cluster_id for r in response.supporting} == {1, 2}  # the earlier answer stays
    assert notice(NoticeCode.REPLAN_FAILED) in response.notices


def test_a_first_pass_plan_failure_still_propagates(tmp_path):
    world = build(tmp_path, provider=FakeProvider(max_retries=0))
    with pytest.raises(LLMError):
        world.agent.run(REQUEST)


def test_hallucination_events_are_not_double_counted_across_replans(tmp_path):
    plan_seq = itertools.chain([ISSUE_PLAN], itertools.repeat({**ISSUE_PLAN, "area_terms": []}))
    base = scripted_responder()

    def override(system, user, schema):
        if schema.__name__ == "IssueExtraction":
            return dict(next(plan_seq))
        if '<chunk id="30:' in user:  # case 3 always fabricates its quote
            return {
                **base(system, user, schema),
                "quote": "A wholly invented passage of the court.",
            }
        return None

    provider = FakeProvider(responder=scripted_responder(override=override))
    world = build(tmp_path, provider=provider, clusters=(1, 2, 3))  # weak (no opposing): retries
    response = world.agent.run(REQUEST)
    assert len(plans(provider)) == 3 and response.verification.hallucination_events == 1


def test_a_case_with_no_attributable_text_is_not_counted_as_a_drop(tmp_path):
    world = build(tmp_path, clusters=(1, 2, 3, 4, 6, 7, 8))
    for cid in (6, 7, 8):  # retrieved, but nothing the model could be shown (no classification ran)
        chunk = world.store.get_chunk(f"{cid * 10}:0")
        world.store.upsert_chunks(cid * 10, [chunk.model_copy(update={"attributable": False})])
    response = world.agent.run(REQUEST)
    assert {r.case.cluster_id for r in response.supporting} == {1, 2}
    # 3 of 7 candidates unanalyzable would be 43% > 40% if counted: it must not trigger a retry
    assert len(plans(world.provider)) == 1


def test_a_stance_cache_write_error_cannot_fail_the_request(tmp_path):
    world = build(tmp_path)

    def broken(*args, **kwargs):
        raise RuntimeError("disk full")

    world.store.put_stance_cache = broken  # type: ignore[method-assign]
    response = world.agent.run(REQUEST)
    assert {r.case.cluster_id for r in response.supporting} == {1, 2}


def test_remote_check_cost_is_per_actual_request():
    assert [remote_check_cost(n) for n in (0, 1, 2, 3)] == [1, 1, 2, 3]
    assert remote_check_cost(MAX_TREATMENT_OPINIONS + 1) == 0  # refused without a network call


def test_a_refused_many_opinion_remote_check_is_not_charged(tmp_path):
    neg = FakeNegativeTreatmentSearch()
    world = build(
        tmp_path,
        remote=FakeRemoteSearch(),
        neg_search=neg,
        remote_enabled=True,
        limits=BudgetLimits(courtlistener_calls=1),  # the retrieval leg uses the only call
    )
    case = world.store.get_case(1)
    world.store.upsert_case(case.model_copy(update={"opinion_ids": [10, 11, 12, 13]}))
    response = world.agent.run(REQUEST)
    checked = {ids for ids in neg.calls}
    assert any(10 in ids for ids in checked)  # case 1 (4 opinions) was checked at no cost
    assert not any(20 in ids or 30 in ids for ids in checked)  # the others were unaffordable
    assert response.usage.remote_requests == 2  # 1 CourtListener (retrieval) + 1 citation lookup


def test_exhaustion_marking_is_serialized_with_the_ledger_lock():
    now = [0.0]
    ledger = BudgetLedger(BudgetLimits(wall_clock_seconds=10), clock=lambda: now[0])
    now[0] = 99.0
    done = threading.Event()

    def worker():
        ledger.expired()
        done.set()

    with ledger._lock:  # another thread is inside a locked section
        thread = threading.Thread(target=worker)
        thread.start()
        assert not done.wait(0.2)  # the worker must wait for the lock before marking
        assert Resource.WALL_CLOCK not in ledger._exhausted
    thread.join(2)
    assert done.is_set() and Resource.WALL_CLOCK in ledger.exhausted


# -- survivors -----------------------------------------------------------------------------------


def test_worker_budget_refusal_drops_one_case_and_still_answers(tmp_path, monkeypatch):
    original = StanceStage._work

    def refusing(self, task, issue, reservation):
        if task.cluster_id == 3:
            reservation.release()
            raise LLMBudgetExceeded("pre-reserved hold does not cover this call")
        return original(self, task, issue, reservation)

    monkeypatch.setattr(StanceStage, "_work", refusing)
    response = build(tmp_path).agent.run(REQUEST)  # must not raise
    assert 3 not in {r.case.cluster_id for r in [*response.supporting, *response.opposing]}
    assert response.supporting


def test_retry_with_gate_off_never_asks_an_injected_remote(tmp_path):
    remote = FakeRemoteSearch()
    world = build(tmp_path, remote=remote, remote_enabled=False, clusters=(1, 2))  # retries
    world.agent.run(REQUEST)
    assert len(plans(world.provider)) > 1  # the scenario really retried
    assert remote.calls == []


def test_stale_cached_passage_is_a_miss_at_the_cache_layer(tmp_path):
    world = build(tmp_path)
    keys = []
    put = world.store.put_stance_cache

    def spy(cluster_id, issue_hash, *rest):
        keys.append((cluster_id, issue_hash))
        return put(cluster_id, issue_hash, *rest)

    world.store.put_stance_cache = spy  # type: ignore[method-assign]
    world.agent.run(REQUEST)
    cluster_id, issue_hash = next(k for k in keys if k[0] == 1)
    stage = StanceStage(
        store=world.store,
        provider=world.provider,
        ledger=BudgetLedger(),
        model=world.agent._model,
        prompt_version="v1",
        max_tokens=1024,
    )
    hit = stage._cache_get(cluster_id, issue_hash)
    assert hit is not None and hit.passage is not None
    span = hit.passage
    opinion = world.store.get_opinion(span.opinion_id)
    changed = opinion.text[: span.start] + "#" * (span.end - span.start) + opinion.text[span.end :]
    world.store.upsert_opinion(opinion.model_copy(update={"text": changed}))
    assert stage._cache_get(cluster_id, issue_hash) is None


# keep the helper import used (and the stored-case builder importable for readers)
_ = make_case
