"""Self-check retries, max iterations, and budget exhaustion -> answer + notice (never an error)."""

from __future__ import annotations

import pytest

from agent_helpers import ISSUE_PLAN, build, scripted_responder
from casescout.agent import BudgetLedger, BudgetLimits, ResearchRequest, Resource
from casescout.domain import NOTICE_TEMPLATES, NoticeCode
from casescout.llm import FakeProvider

REQUEST = ResearchRequest("I represent the plaintiff in federal court.", "PLAINTIFF")
EMPTY_PLAN = {**ISSUE_PLAN, "date_range": {"start": "1990-01-01", "end": "1990-12-31"}}


def plan_calls(provider: FakeProvider):
    return [c for c in provider.calls if c.schema.__name__ == "IssueExtraction"]


def notice(code: NoticeCode) -> str:
    return NOTICE_TEMPLATES[code]


# -- self-check ----------------------------------------------------------------------------------


def test_weak_first_iteration_replans_with_feedback(tmp_path):
    plans = iter([EMPTY_PLAN, ISSUE_PLAN])

    def override(system, user, schema):
        return next(plans) if schema.__name__ == "IssueExtraction" else None

    provider = FakeProvider(responder=scripted_responder(override=override))
    world = build(tmp_path, provider=provider)
    response = world.agent.run(REQUEST)

    calls = plan_calls(provider)
    assert len(calls) == 2
    assert "<retry_feedback>" not in calls[0].user
    retry = calls[1].user
    assert "<retry_feedback>" in retry and "FEW_VERIFIED" in retry  # the failed criteria
    assert "officer qualified immunity excessive force" in retry  # queries already tried
    # the second pass found the cases
    assert {r.case.cluster_id for r in response.supporting} == {1, 2}
    assert notice(NoticeCode.ITERATIONS_EXHAUSTED) not in response.notices


def test_max_iterations_is_respected(tmp_path):
    provider = FakeProvider(responder=scripted_responder(plan=EMPTY_PLAN))
    world = build(tmp_path, provider=provider)
    response = world.agent.run(REQUEST)
    assert len(plan_calls(provider)) == 3  # default max_iterations
    assert notice(NoticeCode.ITERATIONS_EXHAUSTED) in response.notices
    assert notice(NoticeCode.NO_SUPPORTING_FOUND) in response.notices
    assert notice(NoticeCode.NO_OPPOSING_FOUND) in response.notices
    assert notice(NoticeCode.REMOTE_DISABLED) in response.notices  # the gate is off by default

    provider2 = FakeProvider(responder=scripted_responder(plan=EMPTY_PLAN))
    world2 = build(tmp_path / "b", provider=provider2, limits=BudgetLimits(max_iterations=2))
    world2.agent.run(REQUEST)
    assert len(plan_calls(provider2)) == 2


def test_good_first_iteration_does_not_retry(tmp_path):
    world = build(tmp_path)
    world.agent.run(REQUEST)
    assert len(plan_calls(world.provider)) == 1


# -- budgets -------------------------------------------------------------------------------------


def test_llm_call_budget_exhaustion_gives_answer_and_notice(tmp_path):
    world = build(tmp_path, limits=BudgetLimits(llm_calls=3))
    response = world.agent.run(REQUEST)  # no exception
    assert response.usage.llm_calls <= 3
    assert notice(NoticeCode.BUDGET_LLM_CALLS) in response.notices
    classify = [c for c in world.provider.calls if c.schema.__name__ != "IssueExtraction"]
    assert len(classify) == 2  # plan + 2 classify = the whole budget; nothing overshot


def test_concurrency_cannot_overshoot_the_call_cap(tmp_path):
    world = build(tmp_path, limits=BudgetLimits(llm_calls=7), clusters=range(1, 26))
    response = world.agent.run(REQUEST)
    assert response.usage.llm_calls == 7  # 4 workers, 25 candidates, still exactly the cap
    assert len(world.provider.calls) == 7


def test_output_token_budget_reserves_worst_case(tmp_path):
    world = build(tmp_path, limits=BudgetLimits(llm_output_tokens=1100))
    response = world.agent.run(REQUEST)
    assert response.usage.output_tokens <= 1100
    assert notice(NoticeCode.BUDGET_LLM_TOKENS) in response.notices


def test_input_token_budget(tmp_path):
    world = build(tmp_path, limits=BudgetLimits(llm_input_tokens=2500))
    response = world.agent.run(REQUEST)
    assert response.usage.input_tokens <= 2500
    assert notice(NoticeCode.BUDGET_LLM_TOKENS) in response.notices


def test_courtlistener_budget_exhaustion(tmp_path):
    world = build(tmp_path, limits=BudgetLimits(courtlistener_calls=1))
    response = world.agent.run(REQUEST)  # the fetch needs two calls; the second is refused
    assert notice(NoticeCode.BUDGET_COURTLISTENER) in response.notices
    assert response.usage.remote_requests <= 1 + 1  # lookup + at most the one allowed CL call
    assert response.supporting and response.opposing  # the answer is still there


def test_citation_lookup_budget_exhaustion(tmp_path):
    world = build(tmp_path, limits=BudgetLimits(citation_lookup_calls=0))
    response = world.agent.run(REQUEST)
    assert world.lookup.calls == []  # the budget refused it before the network
    assert notice(NoticeCode.BUDGET_CITATION_LOOKUP) in response.notices
    assert world.fetcher.calls == []
    assert response.supporting


def test_lookup_is_at_most_one_call_per_iteration(tmp_path):
    provider = FakeProvider(responder=scripted_responder(plan=EMPTY_PLAN))
    world = build(tmp_path, provider=provider)
    world.agent.run(REQUEST)
    assert len(world.lookup.calls) <= 2  # batched, capped at 2 per request


def test_wall_clock_budget_with_a_fake_clock(tmp_path):
    holder = {}

    def tick(system, user, schema):
        holder["world"].clock.now += 70.0  # every model call "takes" 70 s
        return None

    provider = FakeProvider(responder=scripted_responder(override=tick))
    world = build(tmp_path, provider=provider, limits=BudgetLimits(wall_clock_seconds=120.0))
    holder["world"] = world
    response = world.agent.run(REQUEST)  # no exception
    assert notice(NoticeCode.BUDGET_TIME) in response.notices
    assert response.usage.llm_calls < 6  # stopped before analyzing everything


def test_wall_clock_gone_after_planning_still_answers(tmp_path):
    holder = {}

    def slow_plan(system, user, schema):
        if schema.__name__ == "IssueExtraction":
            holder["world"].clock.now += 500.0
        return None

    provider = FakeProvider(responder=scripted_responder(override=slow_plan))
    world = build(tmp_path, provider=provider)
    holder["world"] = world
    response = world.agent.run(REQUEST)
    assert notice(NoticeCode.BUDGET_TIME) in response.notices
    assert response.supporting == [] and response.opposing == []
    assert response.issue.user_input_echo == REQUEST.situation
    assert len(plan_calls(provider)) == 1  # no retry past the deadline


def test_plan_failure_on_the_first_pass_propagates(tmp_path):
    from casescout.llm import LLMError

    provider = FakeProvider()  # script exhausted -> LLMError on the plan call
    world = build(tmp_path, provider=provider)
    with pytest.raises(LLMError):
        world.agent.run(REQUEST)


# -- the ledger itself ---------------------------------------------------------------------------


def test_ledger_defaults_match_the_architecture():
    limits = BudgetLimits()
    assert (limits.max_iterations, limits.llm_calls) == (3, 40)
    assert (limits.llm_input_tokens, limits.llm_output_tokens) == (250_000, 20_000)
    assert (limits.courtlistener_calls, limits.citation_lookup_calls) == (10, 2)
    assert limits.wall_clock_seconds == 120.0


def test_ledger_reserve_settle_and_exhaustion():
    now = [0.0]
    ledger = BudgetLedger(BudgetLimits(llm_calls=2, llm_output_tokens=100), clock=lambda: now[0])
    a = ledger.reserve_llm(10, 60)
    assert a is not None
    assert ledger.reserve_llm(10, 60) is None  # 60 + 60 > 100: the hold counts while in flight
    assert Resource.LLM_OUTPUT_TOKENS in ledger.exhausted
    a.settle(10, 20)
    b = ledger.reserve_llm(10, 60)
    assert b is not None
    b.release()  # never made: not charged
    usage = ledger.usage()
    assert (usage.llm_calls, usage.input_tokens, usage.output_tokens) == (1, 10, 20)
    assert NoticeCode.BUDGET_LLM_TOKENS in ledger.notice_codes()


def test_ledger_charges_and_clock():
    now = [0.0]
    ledger = BudgetLedger(
        BudgetLimits(courtlistener_calls=2, citation_lookup_calls=1), clock=lambda: now[0]
    )
    assert ledger.charge_courtlistener() and ledger.charge_courtlistener()
    assert not ledger.charge_courtlistener()
    assert ledger.charge_lookup() and not ledger.charge_lookup()
    assert ledger.usage().remote_requests == 3
    now[0] = 121.0
    assert ledger.expired() and Resource.WALL_CLOCK in ledger.exhausted
    assert ledger.reserve_llm(1, 1) is None and not ledger.charge_lookup()
    assert ledger.notice_codes() == [
        NoticeCode.BUDGET_COURTLISTENER,
        NoticeCode.BUDGET_CITATION_LOOKUP,
        NoticeCode.BUDGET_TIME,
    ]


def test_ledger_rejects_bad_limits():
    with pytest.raises(ValueError):
        BudgetLimits(max_iterations=0)
    with pytest.raises(ValueError):
        BudgetLimits(wall_clock_seconds=0)
