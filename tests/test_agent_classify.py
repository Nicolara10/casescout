"""Classification: one case per call, per-iteration cap, concurrency, stance cache."""

from __future__ import annotations

import re

from agent_helpers import ConcurrencyProbe, build, scripted_responder
from casescout.agent import BudgetLimits, ResearchRequest
from casescout.llm import FakeProvider

REQUEST = ResearchRequest("I represent the plaintiff in federal court.", "PLAINTIFF")


def stance_calls(provider: FakeProvider):
    return [c for c in provider.calls if c.schema.__name__ != "IssueExtraction"]


def test_one_case_per_call_and_per_iteration_cap_and_concurrency(tmp_path):
    probe = ConcurrencyProbe()
    provider = FakeProvider(responder=scripted_responder(on_stance=probe))
    world = build(tmp_path, provider=provider, clusters=range(1, 26))
    response = world.agent.run(REQUEST)

    calls = stance_calls(provider)
    assert len(calls) == 15  # <= 15 NEW cases in the (single) iteration
    for call in calls:
        assert len(re.findall(r"<case_text ", call.user)) == 1  # ONE case per call
        assert call.attempt == 0
    clusters = {int(re.search(r'<chunk id="(\d+):', c.user).group(1)) // 10 for c in calls}
    assert len(clusters) == 15  # never the same case twice
    assert 1 < probe.peak <= 4  # genuinely concurrent, never more than 4 in flight
    assert len(response.supporting) + len(response.opposing) == 14  # case 5 is NEUTRAL
    # the ten that did not fit the cap are listed as store metadata only
    assert len(response.unclassified_candidates) == 10


def test_stance_cache_hit_skips_the_llm(tmp_path):
    world = build(tmp_path)
    first = world.agent.run(REQUEST)
    calls_after_first = len(stance_calls(world.provider))
    assert calls_after_first == 5
    assert world.store.get_stance_cache  # table is used

    second = world.agent.run(REQUEST)
    assert len(stance_calls(world.provider)) == calls_after_first  # zero new classify calls
    assert second.usage.llm_calls == 1  # just the plan
    assert [r.case.cluster_id for r in second.supporting] == [
        r.case.cluster_id for r in first.supporting
    ]
    assert [r.passage for r in second.opposing] == [r.passage for r in first.opposing]


def test_cache_key_includes_issue_model_and_prompt_version(tmp_path):
    world = build(tmp_path)
    world.agent.run(REQUEST)
    before = len(stance_calls(world.provider))
    # same store, different model name -> miss
    other = build.__wrapped__ if hasattr(build, "__wrapped__") else None  # noqa: F841
    from casescout.agent import ResearchAgent
    from casescout.graph import CitationGraph, GoodLawChecker
    from casescout.retrieval import HybridRetriever

    agent = ResearchAgent(
        provider=world.provider,
        retriever=HybridRetriever(world.store, world.vectors, world.embedder, strict=True),
        graph=CitationGraph.from_store(world.store),
        good_law=GoodLawChecker(world.store, None),
        store=world.store,
        model="another-model",
        limits=BudgetLimits(),
    )
    agent.run(REQUEST)
    assert len(stance_calls(world.provider)) == before + 5
    # a different prompt version is a different key too
    agent2 = ResearchAgent(
        provider=world.provider,
        retriever=HybridRetriever(world.store, world.vectors, world.embedder, strict=True),
        graph=CitationGraph.from_store(world.store),
        good_law=GoodLawChecker(world.store, None),
        store=world.store,
        stance_prompt_version="v3",
    )
    agent2.run(REQUEST)
    assert len(stance_calls(world.provider)) == before + 10


def test_stale_cache_entry_is_a_miss(tmp_path):
    world = build(tmp_path)
    world.agent.run(REQUEST)
    before = len(stance_calls(world.provider))
    # the stored opinion text changes: cached passages no longer match it
    for cid in (1, 2, 3, 4, 5):
        opinion = world.store.get_opinion(cid * 10)
        text = opinion.text.replace("officer", "officerX", 1) if cid == 1 else opinion.text
        world.store.upsert_opinion(opinion.model_copy(update={"text": text}))
    response = world.agent.run(REQUEST)
    # the changed case could not use its cache entry (its old passage no longer matches), and its
    # stale chunks are not shown to the model, so it is NOT served from the cache: it falls out
    assert 1 not in {r.case.cluster_id for r in response.supporting}
    assert {r.case.cluster_id for r in response.supporting} == {2}
    assert len(stance_calls(world.provider)) == before  # nothing stale was sent to the model


def test_cache_stores_no_rationale(tmp_path):
    world = build(tmp_path)
    world.agent.run(REQUEST)
    rows = world.store._conn.execute("SELECT result FROM stance_cache").fetchall()
    assert len(rows) == 5
    assert not any("LLM-RATIONALE" in r[0] for r in rows)


def test_classify_error_drops_one_case_not_the_request(tmp_path):
    from casescout.llm import LLMError

    def boom(system, user, schema):
        if schema.__name__ != "IssueExtraction" and '<chunk id="30:' in user:
            raise LLMError("transport down")

    provider = FakeProvider(responder=scripted_responder(override=boom))
    world = build(tmp_path, provider=provider)
    response = world.agent.run(REQUEST)  # does not raise
    assert 3 not in {r.case.cluster_id for r in response.opposing}
    assert {r.case.cluster_id for r in response.supporting} == {1, 2}
    from casescout.domain import NOTICE_TEMPLATES, NoticeCode

    assert NOTICE_TEMPLATES[NoticeCode.CLASSIFY_INCOMPLETE] in response.notices
