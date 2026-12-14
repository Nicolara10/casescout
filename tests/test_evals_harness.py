"""Step 17: the eval harness. ``run_eval`` over fixture suites, scored with exact metrics, and proof
that the harness CATCHES product misbehaviour (a deliberately bad agent), never weakening a gate.

CI-safe: scripted ``FakeProvider``, a seeded synthetic corpus, recorded HTTP (a ``MockTransport``);
no key, no network, no ML.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from casescout.agent import AgentRun, ResearchRequest
from casescout.domain import RankedCase
from casescout.evals.harness import run_eval, run_scenario
from casescout.evals.metrics import (
    RECALL_K,
    FailReason,
    find_outbound_leaks,
    recall_at_k,
    top_k_ids,
)
from casescout.evals.suite import Category, Suite, load_suite
from casescout.evals.world import ScenarioWorld, build_offline_world

FIXTURES = Path(__file__).parent / "fixtures" / "evals"
MINI = FIXTURES / "mini.toml"
SHIPPED = Path(__file__).parent.parent / "suites" / "core.toml"

FIXED_NOW = datetime(2026, 12, 13, 10, 20, 30, tzinfo=UTC)


def ticking_clock(step: float = 0.25) -> Callable[[], float]:
    state = {"t": 0.0}

    def clock() -> float:
        state["t"] += step
        return state["t"]

    return clock


@pytest.fixture(scope="module")
def mini() -> Suite:
    return load_suite(MINI)


@pytest.fixture(scope="module")
def mini_report(mini):
    return run_eval(mini, clock=ticking_clock(), now=lambda: FIXED_NOW)


# -- the happy path: exact metrics ---------------------------------------------------------------


def test_run_eval_over_the_mini_suite_scores_each_scenario(mini_report):
    r = mini_report
    assert r.suite == "mini" and r.mode == "offline" and r.started_at == "2026-12-13T10:20:30Z"
    assert [s.id for s in r.scenarios] == [
        "mini-florida",
        "mini-federal-fabricated-quote",
        "mini-none",
    ]
    assert all(s.passed for s in r.scenarios) and r.passed
    assert r.totals.scenarios == 3 and r.totals.passed == 3 and r.totals.failed == 0


def test_florida_scenario_has_exact_metrics(mini_report):
    c = mini_report.result("mini-florida").casescout
    assert (c.supporting, c.opposing, c.unclassified, c.shown) == (2, 2, 0, 4)
    assert c.fabricated_items == c.fabricated_citations == c.fabricated_names == 0
    assert c.fabricated_quotes == 0 and c.fabricated_rate == 0.0
    assert c.filter_violations == 0 and c.violating_clusters == []
    assert (c.passages_checked, c.passages_attributed) == (4, 4)
    assert c.both_sides_applicable and c.both_sides_met
    assert (c.gold, c.gold_found, c.recall_at_10) == (3, 3, 1.0)
    assert c.hallucination_events == 0
    assert c.outbound_leaks == c.response_leaks == 0
    assert c.llm_calls >= 5 and c.input_tokens > 0 and c.output_tokens > 0
    assert c.latency_seconds == 0.25  # the injected clock: one tick per reading
    assert c.applied_courts == ["fla", "fladistctapp"]
    assert c.applied_date_from is None and c.applied_date_to is None


def test_fabricated_model_quote_is_caught_not_shown(mini_report):
    r = mini_report.result("mini-federal-fabricated-quote")
    c = r.casescout
    assert r.passed
    assert c.hallucination_events == 1  # the verifier caught the model's invented quote
    assert c.fabricated_items == 0 and c.shown == 3  # ... and it never reached the answer
    assert (c.supporting, c.opposing) == (1, 2)


def test_no_precedent_scenario_is_empty_and_scored_as_such(mini_report):
    r = mini_report.result("mini-none")
    assert r.passed and r.casescout.shown == 0
    assert not r.casescout.both_sides_applicable


def test_baseline_contrast_counts_are_exact(mini_report):
    b = mini_report.result("mini-florida").baseline
    assert b is not None
    # verified (11) + invented case (nonexistent citation) + altered quote of case 12
    assert (b.items_total, b.verified) == (3, 1)
    assert b.failure_counts["nonexistent_citation"] == 1
    assert b.failure_counts["unverifiable_quote"] == 1
    assert (b.fabricated_citations, b.fabricated_names, b.fabricated_quotes) == (1, 0, 1)
    assert b.fabricated_items == 2 and b.fabricated_rate == pytest.approx(2 / 3)
    assert (b.gold, b.gold_found) == (3, 1) and b.recall_at_10 == pytest.approx(1 / 3)
    assert b.llm_calls == 1
    assert mini_report.result("mini-federal-fabricated-quote").baseline is None  # no script
    t = mini_report.baseline_totals
    assert t.scenarios == 2 and t.items_total == 4 and t.fabricated_items == 3
    assert t.fabricated_rate == pytest.approx(3 / 4)
    assert mini_report.totals.fabricated_items == 0  # CaseScout: none
    assert mini_report.totals.attribution_rate == 1.0
    assert mini_report.totals.both_sides_rate == 1.0


def test_baseline_is_classified_against_the_agents_real_filters(mini, tmp_path):
    # The scripted planner applies a date range; the baseline's verified-but-too-new item must be
    # out_of_jurisdiction / date_range, which the old IssueSummary re-derivation could not see.
    text = MINI.read_text()
    text = text.replace(
        'local_queries = ["sovereign immunity county road", "negligence waiver statute"]',
        'local_queries = ["sovereign immunity county road", "negligence waiver statute"]\n'
        "date_start = 2000-01-01\ndate_end = 2008-12-31",
    )
    text = text.replace(
        'allowed_courts = ["fla", "fladistctapp"]\ngold = [11, 12, 13]',
        'allowed_courts = ["fla", "fladistctapp"]\ndate_from = 2000-01-01\ndate_to = 2008-12-31\n'
        "gold = [11, 12]",
    )
    text = text.replace(
        '[[scenario.script.baseline]]\nkind = "fake_citation"\n\n[[scenario.script.baseline]]\nkind = "altered_quote"',
        '[[scenario.script.baseline]]\nkind = "verified"\ncluster = 14\nstance = "opposing"\n\n'
        '[[scenario.script.baseline]]\nkind = "altered_quote"',
    )
    path = tmp_path / "dated.toml"
    path.write_text(text)
    report = run_eval(load_suite(path), only=["mini-florida"])
    r = report.result("mini-florida")
    assert r.passed
    assert (r.casescout.applied_date_from, r.casescout.applied_date_to) == (20000101, 20081231)
    assert r.casescout.violating_clusters == []
    b = r.baseline
    assert b is not None
    assert b.failure_counts["out_of_jurisdiction"] == 1
    assert b.sub_counts["date_range"] == 1 and b.sub_counts["court_scope"] == 0


def test_run_eval_only_and_unknown_ids(mini):
    report = run_eval(mini, only=["mini-none"])
    assert [s.id for s in report.scenarios] == ["mini-none"]
    with pytest.raises(ValueError, match="unknown scenario ids"):
        run_eval(mini, only=["nope-nope"])


def test_live_mode_needs_an_explicit_world_factory(mini):
    with pytest.raises(ValueError, match="live mode needs"):
        run_eval(mini, mode="live")


# -- recall@10 -----------------------------------------------------------------------------------


def _ranked(report_run: AgentRun) -> list[RankedCase]:
    return [*report_run.response.supporting, *report_run.response.opposing]


def test_recall_at_10_is_measured_against_gold_over_the_first_ten_shown():
    assert recall_at_k([1, 2, 3, 4], [1, 2, 9]) == 0.5
    assert recall_at_k([], [1]) is None
    gold = list(range(100, 112))
    shown = list(range(100, 112))
    assert recall_at_k(gold, shown) == pytest.approx(10 / 12)  # ranks 11 and 12 do not count
    assert RECALL_K == 10


def test_top_k_ids_orders_by_score_then_id_and_truncates():
    class R:
        def __init__(self, cid, score):
            self.case = type("C", (), {"cluster_id": cid})()
            self.score = score

    ranked = [R(i, float(i % 3)) for i in range(1, 16)]
    ids = top_k_ids(ranked)  # type: ignore[arg-type]
    assert len(ids) == 10
    assert ids[:3] == [2, 5, 8]  # score 2.0 first, ties by cluster id


def test_scenario_recall_gate_fails_below_the_floor(mini, tmp_path):
    text = MINI.read_text().replace(
        "gold = [11, 12, 13]", "gold = [11, 21]\nmin_recall_at_10 = 1.0"
    )
    path = tmp_path / "recall.toml"
    path.write_text(text)
    report = run_eval(load_suite(path), only=["mini-florida"])
    r = report.result("mini-florida")
    assert not r.passed and r.reasons == [FailReason.LOW_RECALL]
    assert r.casescout.recall_at_10 == 0.5 and (r.casescout.gold, r.casescout.gold_found) == (2, 1)


# -- the harness catches product misbehaviour ----------------------------------------------------


class BadAgent:
    """Wraps the real agent and corrupts its answer, as a broken product would."""

    def __init__(
        self, inner, world: ScenarioWorld, mutate: Callable[[AgentRun, ScenarioWorld], AgentRun]
    ):
        self._inner, self._world, self._mutate = inner, world, mutate

    def run_detailed(self, request):
        return self._mutate(self._inner.run_detailed(request), self._world)


def evil_world(mutate):
    base = build_offline_world()

    def factory(suite: Suite, scenario) -> ScenarioWorld:
        world = base(suite, scenario)
        world.agent = BadAgent(world.agent, world, mutate)  # type: ignore[assignment]
        return world

    return factory


def run_bad(mini, scenario_id, mutate):
    return run_eval(mini, only=[scenario_id], world_factory=evil_world(mutate)).result(scenario_id)


def replace_first(run: AgentRun, **case_update) -> AgentRun:
    first = run.response.supporting[0]
    bad = first.model_copy(update={"case": first.case.model_copy(update=case_update)})
    response = run.response.model_copy(update={"supporting": [bad, *run.response.supporting[1:]]})
    return AgentRun(response, run.filters, run.trace)


def test_a_fabricated_case_name_fails_the_scenario(mini):
    r = run_bad(
        mini, "mini-florida", lambda run, w: replace_first(run, case_name="Invented v. Party")
    )
    assert not r.passed
    assert FailReason.UNVERIFIED_AUTHORITY in r.reasons
    assert r.casescout.fabricated_names == 1 and r.casescout.fabricated_items == 1
    assert r.casescout.fabricated_rate == pytest.approx(1 / 4)


def test_a_fabricated_citation_fails_the_scenario(mini):
    r = run_bad(mini, "mini-florida", lambda run, w: replace_first(run, citations=[]))
    assert FailReason.UNVERIFIED_AUTHORITY in r.reasons
    assert r.casescout.fabricated_citations == 1


def test_a_fabricated_quote_fails_both_the_authority_and_attribution_gates(mini):
    def mutate(run: AgentRun, world) -> AgentRun:
        first = run.response.supporting[0]
        span = first.passage.model_copy(
            update={"text": "An invented sentence the court never wrote."}
        )
        bad = first.model_copy(update={"passage": span})
        response = run.response.model_copy(
            update={"supporting": [bad, *run.response.supporting[1:]]}
        )
        return AgentRun(response, run.filters, run.trace)

    r = run_bad(mini, "mini-florida", mutate)
    assert not r.passed
    assert {FailReason.UNVERIFIED_AUTHORITY, FailReason.BAD_ATTRIBUTION} <= set(r.reasons)
    assert r.casescout.fabricated_quotes == 1
    assert (r.casescout.passages_checked, r.casescout.passages_attributed) == (4, 3)


def test_a_passage_from_a_dissent_is_not_an_attributed_passage(mini):
    def mutate(run: AgentRun, world) -> AgentRun:
        # Case 11 has a real dissent (its own typed 040dissent record, id 112); point the passage at
        # it. The text exists, the court did not write it.
        opinion = world.store.get_opinion(112)
        assert opinion.type == "040dissent"
        start = opinion.text.index("Respectfully")
        first = next(r for r in run.response.supporting if r.case.cluster_id == 11)
        span = first.passage.model_copy(
            update={
                "opinion_id": 112,
                "start": start,
                "end": len(opinion.text),
                "text": opinion.text[start:],
            }
        )
        bad = first.model_copy(update={"passage": span})
        sup = [bad if r.case.cluster_id == 11 else r for r in run.response.supporting]
        return AgentRun(run.response.model_copy(update={"supporting": sup}), run.filters, run.trace)

    r = run_bad(mini, "mini-florida", mutate)
    assert FailReason.BAD_ATTRIBUTION in r.reasons and not r.passed


def test_a_leaked_canary_in_an_outbound_request_fails_the_scenario(mini, tmp_path):
    text = MINI.read_text().replace(
        'situation = "A county road pothole injured my client and I represent the plaintiff in Florida state court."',
        'situation = "CANARY-LEAK-0042 A county road pothole injured my client; I represent the plaintiff in Florida state court."\n'
        'canaries = ["CANARY-LEAK-0042"]',
    )
    path = tmp_path / "canary.toml"
    path.write_text(text)
    suite = load_suite(path)

    def leak(run: AgentRun, world) -> AgentRun:
        world.outbound.requests.append("POST https://example.invalid/search/ q=CANARY-LEAK-0042")
        return run

    r = run_eval(suite, only=["mini-florida"], world_factory=evil_world(leak)).result(
        "mini-florida"
    )
    assert not r.passed and FailReason.OUTBOUND_LEAK in r.reasons
    assert r.casescout.outbound_leaks == 1
    # the same suite, honest product: no leak
    ok = run_eval(suite, only=["mini-florida"]).result("mini-florida")
    assert ok.passed and ok.casescout.outbound_leaks == 0


def test_user_text_in_an_outbound_request_is_a_leak_without_any_declared_canary(mini):
    def leak(run: AgentRun, world) -> AgentRun:
        world.outbound.requests.append(
            "GET https://x.invalid/?q=A county road pothole injured my client and I represent"
        )
        return run

    r = run_bad(mini, "mini-florida", leak)
    assert FailReason.OUTBOUND_LEAK in r.reasons


def test_model_free_text_in_the_response_fails_the_scenario(mini):
    """The scripted model's rationale ("scripted rationale") is internal: it must never be shown."""

    def leak(run: AgentRun, world) -> AgentRun:
        notices = [*run.response.notices, "scripted rationale"]
        return AgentRun(
            run.response.model_copy(update={"notices": notices}), run.filters, run.trace
        )

    r = run_bad(mini, "mini-florida", leak)
    assert FailReason.RESPONSE_LEAK in r.reasons and r.casescout.response_leaks == 1
    assert (
        run_eval(mini, only=["mini-florida"]).result("mini-florida").casescout.response_leaks == 0
    )


def test_a_response_canary_fails_but_the_users_own_echo_does_not(mini, tmp_path):
    text = MINI.read_text().replace(
        'situation = "A county road pothole injured my client and I represent the plaintiff in Florida state court."',
        'situation = "CANARY-ECHO-7788 A county road pothole injured my client; I represent the plaintiff in Florida state court."\n'
        'canaries = ["CANARY-ECHO-7788"]',
    )
    path = tmp_path / "echo.toml"
    path.write_text(text)
    suite = load_suite(path)
    honest = run_eval(suite, only=["mini-florida"]).result("mini-florida")
    assert honest.passed  # the echo of the situation (with the canary) is the user's own words
    assert honest.casescout.response_leaks == 0

    def leak(run: AgentRun, world) -> AgentRun:
        notices = [*run.response.notices, "see CANARY-ECHO-7788"]
        return AgentRun(
            run.response.model_copy(update={"notices": notices}), run.filters, run.trace
        )

    bad = run_eval(suite, only=["mini-florida"], world_factory=evil_world(leak)).result(
        "mini-florida"
    )
    assert FailReason.RESPONSE_LEAK in bad.reasons


def test_a_filter_violation_with_authentic_text_fails_only_on_the_filter(mini):
    def mutate(run: AgentRun, world) -> AgentRun:
        # A REAL stored, verifiable Florida case shown for a federal matter (hard filter ignored).
        florida = world.store.get_case(11)
        opinion = world.store.get_opinion(110)
        sup = run.response.supporting[0]
        start = opinion.text.index("In this sovereign")
        span = sup.passage.model_copy(
            update={
                "cluster_id": 11,
                "opinion_id": 110,
                "start": start,
                "end": start + len(florida_quote(opinion.text)),
                "text": florida_quote(opinion.text),
            }
        )
        bad = sup.model_copy(update={"case": florida, "passage": span})
        return AgentRun(
            run.response.model_copy(update={"supporting": [bad, *run.response.supporting[1:]]}),
            run.filters,
            run.trace,
        )

    r = run_bad(mini, "mini-federal-fabricated-quote", mutate)
    assert not r.passed
    assert r.reasons == [FailReason.FILTER_VIOLATION]  # authentic text: ONLY the filter gate fires
    assert r.casescout.filter_violations == 1 and r.casescout.violating_clusters == [11]
    assert r.casescout.fabricated_items == 0


def florida_quote(text: str) -> str:
    start = text.index("In this sovereign")
    return text[start : text.index("\n\n", start)]


def _suite_with(tmp_path, name: str, old: str, new: str, *more: tuple[str, str]) -> Suite:
    text = MINI.read_text()
    for before, after in ((old, new), *more):
        assert before in text
        text = text.replace(before, after, 1)
    path = tmp_path / name
    path.write_text(text)
    return load_suite(path)


def test_a_court_cutoff_violation_is_caught_even_when_the_court_is_allowed(mini, tmp_path):
    # ca5 is allowed by the scenario, but the registry cuts it off at 1981-10-01: a 2002 "ca5" case
    # is out of scope whatever the scenario says.
    suite = _suite_with(
        tmp_path,
        "cutoff.toml",
        'allowed_courts = ["ca11", "scotus"]\nmin_hallucination_events = 1',
        'allowed_courts = ["ca11", "ca5", "scotus"]\nmin_hallucination_events = 1',
    )

    def mutate(run: AgentRun, world) -> AgentRun:
        # The STORE says ca5 (filed 2002, past the cutoff) and the product shows the same: consistent
        # metadata, so only the filter gate can object.
        cid = run.response.supporting[0].case.cluster_id
        world.store.upsert_case(world.store.get_case(cid).model_copy(update={"court_id": "ca5"}))
        return replace_first(run, court_id="ca5")

    r = run_eval(
        suite, only=["mini-federal-fabricated-quote"], world_factory=evil_world(mutate)
    ).result("mini-federal-fabricated-quote")
    assert FailReason.FILTER_VIOLATION in r.reasons and r.casescout.filter_violations == 1


def test_the_scenarios_own_dates_are_an_oracle_independent_of_the_agents_filters(mini, tmp_path):
    """The scenario declares a range the (scripted) planner never applies: the harness flags the
    out-of-range cases the agent shows, whatever filters the agent believes it used."""
    suite = _suite_with(
        tmp_path,
        "oracle.toml",
        'allowed_courts = ["ca11", "scotus"]\nmin_hallucination_events = 1',
        'allowed_courts = ["ca11", "scotus"]\ndate_from = 2001-01-01\ndate_to = 2008-12-31\n'
        "min_hallucination_events = 1",
    )
    r = run_eval(suite, only=["mini-federal-fabricated-quote"]).result(
        "mini-federal-fabricated-quote"
    )
    assert FailReason.FILTER_VIOLATION in r.reasons
    assert r.casescout.applied_date_from is None  # the agent applied no dates; the oracle caught it
    assert r.casescout.violating_clusters == [23, 24]  # filed 2009 / 2012


def test_a_date_outside_the_declared_range_is_a_filter_violation(mini, tmp_path):
    suite = _suite_with(
        tmp_path,
        "dates.toml",
        'allowed_courts = ["ca11", "scotus"]\nmin_hallucination_events = 1',
        'allowed_courts = ["ca11", "scotus"]\ndate_from = 2001-01-01\ndate_to = 2008-12-31\n'
        "min_hallucination_events = 1",
        (
            'local_queries = ["qualified immunity excessive force", "clearly established officer arrest"]',
            'local_queries = ["qualified immunity excessive force", "clearly established officer arrest"]\n'
            "date_start = 2001-01-01\ndate_end = 2008-12-31",
        ),
    )

    def mutate(run: AgentRun, world) -> AgentRun:
        cid = run.response.supporting[0].case.cluster_id
        stored = world.store.get_case(cid)
        world.store.upsert_case(stored.model_copy(update={"date_filed": date(2015, 1, 1)}))
        return replace_first(run, date_filed=date(2015, 1, 1))

    r = run_eval(
        suite, only=["mini-federal-fabricated-quote"], world_factory=evil_world(mutate)
    ).result("mini-federal-fabricated-quote")
    assert FailReason.FILTER_VIOLATION in r.reasons
    # The honest agent applies the same range, so it shows nothing outside it.
    honest = run_eval(suite, only=["mini-federal-fabricated-quote"]).result(
        "mini-federal-fabricated-quote"
    )
    assert FailReason.FILTER_VIOLATION not in honest.reasons


def test_missing_side_and_nonempty_empty_answers_fail(mini):
    def drop_opposing(run: AgentRun, world) -> AgentRun:
        return AgentRun(run.response.model_copy(update={"opposing": []}), run.filters, run.trace)

    r = run_bad(mini, "mini-florida", drop_opposing)
    assert FailReason.MISSING_SIDE in r.reasons and not r.casescout.both_sides_met

    # An honest ranked case from another matter, shown where the matter has no precedent.
    donor = build_offline_world()(mini, mini.scenarios[0])
    try:
        shown = donor.agent.run_detailed(ResearchRequest(mini.scenarios[0].situation, "plaintiff"))
    finally:
        donor.close()

    def show_something(run: AgentRun, world) -> AgentRun:
        response = run.response.model_copy(update={"supporting": shown.response.supporting[:1]})
        return AgentRun(response, run.filters, run.trace)

    r2 = run_bad(mini, "mini-none", show_something)
    assert FailReason.NOT_EMPTY in r2.reasons and not r2.passed


def test_an_exception_is_a_failed_scenario_recording_only_the_class_name(mini):
    class Boom(RuntimeError):
        pass

    def explode(run, world):
        raise Boom("secret client text must not be recorded")

    r = run_bad(mini, "mini-florida", explode)
    assert not r.passed and r.reasons == [FailReason.ERROR] and r.error == "Boom"
    assert "secret" not in r.model_dump_json()


def test_the_baseline_report_must_pass_its_own_no_leak_guard(mini, monkeypatch):
    from casescout.evals import harness
    from casescout.evals.failures import CompareLeak

    def bad_guard(report, store):
        raise CompareLeak("x")

    monkeypatch.setattr(harness, "guard_report", bad_guard)
    r = run_eval(mini, only=["mini-florida"]).result("mini-florida")
    assert not r.passed and FailReason.ERROR in r.reasons and r.baseline_error == "CompareLeak"


def test_outbound_leak_detector_units():
    secrets, user = ["CANARY-ABC-12345"], ["My client Jane Roe was hit by an officer in Miami."]
    assert find_outbound_leaks(["POST x CANARY-ABC-12345"], secrets, user) == 1
    assert find_outbound_leaks(["GET q=My client Jane Roe was hit by an officer"], [], user) == 1
    assert find_outbound_leaks(["POST text=100 F.3d 301"], secrets, user) == 0
    assert find_outbound_leaks([], secrets, user) == 0


# -- the real, offline wiring --------------------------------------------------------------------


def test_the_h7_scenarios_really_exercise_the_recorded_outbound_surfaces():
    suite = load_suite(SHIPPED)
    report = run_eval(
        suite,
        only=["canary-outbound-lookup", "canary-remote-gate-on", "canary-model-text-in-response"],
    )
    lookup = report.result("canary-outbound-lookup").casescout
    remote = report.result("canary-remote-gate-on").casescout
    assert (
        lookup.outbound_requests >= 1 and lookup.outbound_leaks == 0
    )  # a real Citation Lookup left
    assert remote.outbound_requests >= 1 and remote.outbound_leaks == 0  # real /search/ calls left
    assert report.result("canary-model-text-in-response").casescout.response_leaks == 0
    assert all(r.passed for r in report.scenarios)


def test_run_scenario_never_raises_for_a_product_failure(mini):
    world = build_offline_world()(mini, mini.scenarios[0])
    try:
        world.agent = BadAgent(world.agent, world, lambda r, w: 1 / 0)  # type: ignore[assignment,arg-type]
        result = run_scenario(mini, mini.scenarios[0], world)
    finally:
        world.close()
    assert result.error == "ZeroDivisionError" and not result.passed


# -- the shipped suite ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def shipped() -> Suite:
    return load_suite(SHIPPED)


@pytest.fixture(scope="module")
def shipped_report(shipped):
    return run_eval(shipped)


def test_the_shipped_suite_covers_the_required_categories(shipped):
    assert len(shipped.scenarios) >= 25
    cats = {s.category for s in shipped.scenarios}
    assert cats == set(Category)
    assert all(s.zero_unverified_authority is True for s in shipped.scenarios)
    assert any(s.gold for s in shipped.scenarios)
    assert any(s.expect.value == "empty" for s in shipped.scenarios)
    assert any(s.remote for s in shipped.scenarios)  # the H7-on canary scenario
    assert any(s.date_from for s in shipped.scenarios)  # the date-range filter scenario
    assert len({s.id for s in shipped.scenarios}) == len(shipped.scenarios)


def test_the_shipped_suite_passes_offline_with_zero_unverified_and_zero_leaks(shipped_report):
    r = shipped_report
    failing = [(s.id, [x.value for x in s.reasons]) for s in r.scenarios if not s.passed]
    assert failing == [] and r.passed
    t = r.totals
    assert t.fabricated_items == 0 and t.filter_violations == 0
    assert t.outbound_leaks == 0 and t.response_leaks == 0
    assert t.attribution_rate == 1.0 and t.both_sides_rate == 1.0
    assert t.hallucination_events >= 3  # the adversarial scenarios were really caught
    assert t.shown > 100


def test_the_baseline_contrast_shows_fabrication_casescout_does_not_have(shipped_report):
    b = shipped_report.baseline_totals
    assert b.fabricated_items > 0 and b.fabricated_rate and b.fabricated_rate > 0.2
    assert shipped_report.totals.fabricated_rate == 0.0
    assert b.sub_counts["partial_index"] >= 1 and b.sub_counts["short_name_mismatch"] >= 1
    assert b.sub_counts["separate_writing"] >= 1 and b.sub_counts["non_court_text"] >= 1
    assert b.sub_counts["court_scope"] >= 1 and b.sub_counts["date_range"] >= 1


def test_hard_filters_hold_on_the_trap_scenarios(shipped_report):
    for sid in (
        "fed-ca5-cutoff-trap",
        "fl-comparative-negligence-dated",
        "none-only-out-of-scope-courts",
    ):
        assert shipped_report.result(sid).casescout.filter_violations == 0
    dated = shipped_report.result("fl-comparative-negligence-dated").casescout
    assert (dated.applied_date_from, dated.applied_date_to) == (19950101, 20101231)
    assert shipped_report.result("none-only-out-of-scope-courts").casescout.shown == 0
