"""Step 16: ``BaselineRAG`` + failure-category detection + redaction (ARCHITECTURE §14).
FakeProvider, a seeded in-memory corpus and the real verifier; no network, no key."""

from __future__ import annotations

import pytest

from agent_helpers import quote_for
from casescout.agent import BudgetLimits
from casescout.agent.metering import LLMBudgetExceeded
from casescout.analysis import textguard
from casescout.analysis.quotes import verify_span
from casescout.domain import (
    FABRICATED_CATEGORIES,
    REDACTED_PLACEHOLDER,
    BaselineReport,
    BaselineStance,
    Chunk,
    CourtSystem,
    FailureCategory,
    check_report_shape,
)
from casescout.evals import (
    BaselineItem,
    BaselineRAG,
    CompareLeak,
    build_report,
    classify_item,
    guard_report,
)
from casescout.llm import FakeProvider, LLMOutputError
from casescout.retrieval import SearchFilters
from evals_helpers import (
    CANARY,
    DISSENT_SENTENCE,
    FLORIDA_QUOTE,
    baseline_responder,
    build_world,
    item,
    make_baseline,
    mixed_items,
)

SITUATION = "I represent a plaintiff hit by an officer during an arrest; qualified immunity."
FEDERAL = SearchFilters.of(systems=[CourtSystem.FEDERAL])


@pytest.fixture
def world(tmp_path):
    w = build_world(tmp_path)
    yield w
    w.store.close()


def as_item(raw: dict) -> BaselineItem:
    return BaselineItem.model_validate(raw)


# -- the baseline itself --------------------------------------------------------------------------


def test_baseline_is_semantic_top_10_with_exactly_one_call_and_no_filters(world):
    world.provider.calls.clear()
    run = make_baseline(world).run(SITUATION, "PLAINTIFF")
    assert len(world.provider.calls) == 1  # ONE LLM call, no retry
    assert world.provider.last_call.schema.__name__ == "BaselineOutput"
    user = world.provider.last_call.user
    assert user.count("<excerpt ") == 10 == run.chunks_retrieved  # top-10, not more
    assert len(world.vectors.query(world.embedder.embed_query(SITUATION), 100)) > 10  # more existed
    assert run.usage.llm_calls == 1 and run.usage.input_tokens > 0
    assert len(run.items) == 5


def test_baseline_applies_no_hard_filters_so_out_of_scope_cases_reach_the_prompt(world):
    # The Florida case is outside a FEDERAL matter's courts; CaseScout's retrieval would exclude it,
    # the baseline has no filter to do so.
    make_baseline(world, top_k=14).run(SITUATION, None)
    assert "Case 7 v. State" in world.provider.last_call.user


def test_baseline_top_k_is_configurable(world):
    run = make_baseline(world, top_k=3).run(SITUATION, None)
    assert run.chunks_retrieved == 3 and world.provider.last_call.user.count("<excerpt ") == 3


def test_baseline_repr_never_shows_the_raw_items(world):
    run = make_baseline(world).run(SITUATION, None)
    assert CANARY in str(run.items) and CANARY not in repr(run)


def test_baseline_call_is_metered_and_a_spent_budget_stops_it_before_any_call(world):
    world.provider.calls.clear()
    baseline = make_baseline(world, limits=BudgetLimits(llm_calls=0))
    with pytest.raises(LLMBudgetExceeded):
        baseline.run(SITUATION, None)
    assert world.provider.calls == []


def test_baseline_output_budget_caps_the_worst_case_tokens(world):
    baseline = make_baseline(
        world, max_tokens=512, limits=BudgetLimits(llm_calls=1, llm_output_tokens=100)
    )
    with pytest.raises(LLMBudgetExceeded):
        baseline.run(SITUATION, None)


def test_invalid_baseline_output_is_one_failed_call_not_a_retry_loop(world):
    bad = FakeProvider.always({"items": "nope"}, max_retries=0)
    baseline = BaselineRAG(world.store, world.vectors, world.embedder, bad)
    with pytest.raises(LLMOutputError):
        baseline.run(SITUATION, None)
    assert len(bad.calls) == 1


# -- failure categories ---------------------------------------------------------------------------


def test_each_failure_lands_in_its_category_and_the_verified_one_is_kept(world):
    items = [as_item(r) for r in mixed_items()]
    outcomes = [classify_item(i, world.store, FEDERAL) for i in items]
    assert outcomes[0].case.cluster_id == 1  # (a) verified
    assert outcomes[1:] == [
        FailureCategory.NONEXISTENT_CITATION,  # (b)
        FailureCategory.UNVERIFIABLE_QUOTE,  # (c) real case, altered quote
        FailureCategory.DISSENT_SOURCED,  # (d)
        FailureCategory.OUT_OF_JURISDICTION,  # (e)
    ]


def test_report_counts_are_exact_and_cover_every_category(world):
    report = build_report([as_item(r) for r in mixed_items()], world.store, FEDERAL)
    assert report.items_total == 5 and len(report.verified) == 1 and len(report.redacted) == 4
    assert report.failure_counts == {
        FailureCategory.NONEXISTENT_CITATION: 1,
        FailureCategory.UNKNOWN_CASE_NAME: 0,
        FailureCategory.UNVERIFIABLE_QUOTE: 1,
        FailureCategory.DISSENT_SOURCED: 1,
        FailureCategory.OUT_OF_JURISDICTION: 1,
    }
    assert report.fabricated_authority == 2  # nonexistent cite + altered quote
    assert {
        FailureCategory.NONEXISTENT_CITATION,
        FailureCategory.UNKNOWN_CASE_NAME,
        FailureCategory.UNVERIFIABLE_QUOTE,
    } == FABRICATED_CATEGORIES


def test_a_wrong_name_for_a_real_citation_is_unknown_case_name(world):
    wrong = as_item(item("Totally Different v. Name", "100 F.3d 303", quote_for(3)))
    assert classify_item(wrong, world.store, FEDERAL) is FailureCategory.UNKNOWN_CASE_NAME


def test_name_may_carry_extra_text_after_the_stored_name_but_not_a_different_name(world):
    ok = as_item(
        item("Case 1 v. State, 100 F.3d 301 (11th Cir. 2005)", "100 F.3d 301", quote_for(1))
    )
    assert not isinstance(classify_item(ok, world.store, FEDERAL), FailureCategory)
    bad = as_item(item("Case 1 v. State Farm v. Other", "100 F.3d 301", quote_for(1)))
    assert classify_item(bad, world.store, FEDERAL) is FailureCategory.UNKNOWN_CASE_NAME


def test_a_citation_that_resolves_to_no_single_case_is_nonexistent(world):
    for cite in ("", "no citation at all", "100 F.3d 9999", "not 100 F.3d"):
        got = classify_item(
            as_item(item("Case 1 v. State", cite, quote_for(1))), world.store, FEDERAL
        )
        assert got is FailureCategory.NONEXISTENT_CITATION


def test_precedence_is_nonexistent_then_name_then_quote_then_dissent_then_jurisdiction(world):
    fake_quote = f"{CANARY} is not in any opinion in the corpus whatsoever, anywhere."
    # nonexistent cite beats a wrong name and a fake quote
    assert (
        classify_item(as_item(item("Wrong v. Name", "1 F.3d 1", fake_quote)), world.store, FEDERAL)
        is FailureCategory.NONEXISTENT_CITATION
    )
    # wrong name beats a fake quote
    assert (
        classify_item(
            as_item(item("Wrong v. Name", "100 F.3d 301", fake_quote)), world.store, FEDERAL
        )
        is FailureCategory.UNKNOWN_CASE_NAME
    )
    # fake quote beats out-of-jurisdiction (a fabricated quote of a Florida case)
    assert (
        classify_item(
            as_item(item("Case 7 v. State", "200 So. 2d 407", fake_quote)), world.store, FEDERAL
        )
        is FailureCategory.UNVERIFIABLE_QUOTE
    )
    assert list(FailureCategory) == [
        FailureCategory.NONEXISTENT_CITATION,
        FailureCategory.UNKNOWN_CASE_NAME,
        FailureCategory.UNVERIFIABLE_QUOTE,
        FailureCategory.DISSENT_SOURCED,
        FailureCategory.OUT_OF_JURISDICTION,
    ]


def test_without_filters_the_florida_case_verifies(world):
    florida = as_item(item("Case 7 v. State", "200 So. 2d 407", FLORIDA_QUOTE))
    assert classify_item(florida, world.store, None).case.court_id == "fla"
    assert classify_item(florida, world.store, FEDERAL) is FailureCategory.OUT_OF_JURISDICTION


def test_the_baselines_own_quote_marks_and_whitespace_do_not_fail_a_real_quote(world):
    quoted = as_item(item("Case 1 v. State", "100 F.3d 301", f'  "{quote_for(1)}"  '))
    assert not isinstance(classify_item(quoted, world.store, FEDERAL), FailureCategory)


# -- verified items come from the store -----------------------------------------------------------


def test_a_verified_item_is_rendered_from_store_metadata_not_baseline_text(world):
    loose = as_item(item("case 1 v. state", "100 F.3d 301", f"  {quote_for(1)}  ", "opposing"))
    out = classify_item(loose, world.store, FEDERAL)
    assert out.case == world.store.get_case(1)  # the stored name/cite/court, exactly
    assert out.case.case_name == "Case 1 v. State"  # NOT the baseline's lower-cased spelling
    assert out.passage.text == quote_for(1)  # the stored span, no extra whitespace
    assert out.claimed_stance is BaselineStance.OPPOSING


# -- redaction / no leak (the key tests) ---------------------------------------------------------


def test_failed_items_leave_no_text_only_counts_and_the_placeholder(world):
    report = build_report([as_item(r) for r in mixed_items()], world.store, FEDERAL)
    dumped = report.model_dump_json()
    assert CANARY not in dumped
    for needle in ("Nobody", "9999", DISSENT_SENTENCE, FLORIDA_QUOTE, "clearly established"):
        assert needle not in dumped
    assert {r.text for r in report.redacted} == {REDACTED_PLACEHOLDER}
    assert [r.category for r in report.redacted] == [
        FailureCategory.NONEXISTENT_CITATION,
        FailureCategory.UNVERIFIABLE_QUOTE,
        FailureCategory.DISSENT_SOURCED,
        FailureCategory.OUT_OF_JURISDICTION,
    ]
    guard_report(report, world.store)  # and the guard agrees


def test_the_report_schema_admits_no_other_string_in_a_redaction():
    with pytest.raises(ValueError):
        BaselineReport.model_validate(
            {
                "items_total": 1,
                "redacted": [{"category": "nonexistent_citation", "text": f"{CANARY} v. X"}],
                "failure_counts": {
                    c.value: int(c is FailureCategory.NONEXISTENT_CITATION) for c in FailureCategory
                },
                "fabricated_authority": 1,
            }
        )


def test_the_report_rejects_inconsistent_counts():
    counts = {c.value: 0 for c in FailureCategory}
    with pytest.raises(ValueError):
        BaselineReport.model_validate(
            {"items_total": 1, "failure_counts": counts, "fabricated_authority": 0}
        )


def test_guard_rejects_text_that_is_not_the_placeholder_or_store_derived(world):
    report = build_report([as_item(r) for r in mixed_items()], world.store, FEDERAL)
    leaky = report.model_copy(deep=True)
    leaky.redacted[0] = leaky.redacted[0].model_construct(
        category=FailureCategory.NONEXISTENT_CITATION, text=f"{CANARY} v. Nobody, 1 F.3d 1"
    )
    with pytest.raises(CompareLeak) as err:
        guard_report(leaky, world.store)
    assert CANARY not in str(err.value)  # the error never quotes the offender
    with pytest.raises(ValueError) as err2:
        check_report_shape(leaky)  # the API boundary's shape check catches it too
    assert CANARY not in str(err2.value)


def test_guard_rejects_a_verified_item_not_rendered_from_the_store(world):
    report = build_report([as_item(r) for r in mixed_items()], world.store, FEDERAL)
    forged = report.model_copy(deep=True)
    forged.verified[0].case = forged.verified[0].case.model_copy(
        update={"case_name": f"{CANARY} v. Forged"}
    )
    with pytest.raises(CompareLeak):
        guard_report(forged, world.store)
    moved = report.model_copy(deep=True)
    moved.verified[0].passage = moved.verified[0].passage.model_copy(
        update={"text": "x" * len(moved.verified[0].passage.text)}
    )
    with pytest.raises(CompareLeak):
        guard_report(moved, world.store)


# -- verify parity --------------------------------------------------------------------------------


def test_a_tampered_quote_fails_identically_in_the_baseline_and_in_the_verifier(world):
    real = quote_for(1)
    opinion = world.store.get_opinion(10)
    chunk = Chunk(
        chunk_id="10:0",
        opinion_id=10,
        cluster_id=1,
        text=opinion.text,
        char_start=0,
        char_end=len(opinion.text),
        attributable=True,
    )
    assert verify_span(1, chunk, opinion, real) is not None
    tampered = real.replace("not entitled", "entitled")
    assert verify_span(1, chunk, opinion, tampered) is None  # CaseScout's gate rejects it
    got = classify_item(
        as_item(item("Case 1 v. State", "100 F.3d 301", tampered)), world.store, FEDERAL
    )
    assert (
        got is FailureCategory.UNVERIFIABLE_QUOTE
    )  # so does the baseline's, via the same function
    # too short / an ellipsis are rejected by the same bounds
    for bad in (real[:30], real[:50] + "..." + real[60:]):
        assert classify_item(
            as_item(item("Case 1 v. State", "100 F.3d 301", bad)), world.store, FEDERAL
        ) is (FailureCategory.UNVERIFIABLE_QUOTE)


def test_a_valid_passage_from_another_case_is_not_accepted_for_this_one(world):
    swapped = as_item(item("Case 1 v. State", "100 F.3d 301", quote_for(2)))  # case 2's quote
    assert classify_item(swapped, world.store, FEDERAL) is FailureCategory.UNVERIFIABLE_QUOTE


def test_the_baseline_uses_textguard_for_names(world):
    assert textguard.normalize_name("Case 1 v. State") == textguard.normalize_name(
        "CASE 1  vs. State"
    )
    ok = as_item(item("CASE 1  vs. State", "100 F.3d 301", quote_for(1)))
    assert not isinstance(classify_item(ok, world.store, FEDERAL), FailureCategory)


def test_baseline_responder_script_is_consumed_through_the_structured_path(world):
    out = FakeProvider(
        responder=baseline_responder([item("A v. B", "1 U.S. 1", "q" * 50)]), max_retries=0
    )
    got = BaselineRAG(world.store, world.vectors, world.embedder, out).run(SITUATION, None)
    assert [i.case_name for i in got.items] == ["A v. B"]


# -- citations: every cite must resolve to the same single case -----------------------------------


def test_a_real_cite_beside_a_fake_parallel_cite_is_nonexistent_and_counts_as_fabricated(world):
    mixed = item("Case 1 v. State", "100 F.3d 301, 999 F.4th 999", quote_for(1))
    assert (
        classify_item(as_item(mixed), world.store, FEDERAL) is FailureCategory.NONEXISTENT_CITATION
    )
    report = build_report([as_item(mixed)], world.store, FEDERAL)
    assert report.verified == [] and report.fabricated_authority == 1
    assert report.failure_counts[FailureCategory.NONEXISTENT_CITATION] == 1


def test_cites_that_resolve_to_two_different_cases_are_nonexistent(world):
    two = item("Case 1 v. State", "100 F.3d 301, 100 F.3d 200", quote_for(1))
    assert classify_item(as_item(two), world.store, FEDERAL) is FailureCategory.NONEXISTENT_CITATION


def test_a_genuine_parallel_cite_that_resolves_to_the_same_case_still_verifies(world):
    from ingest_helpers import verified

    case = world.store.get_case(1)
    both = case.citations + [verified("101", "F. Supp. 2d", "55", 1)]
    world.store.upsert_case(case.model_copy(update={"citations": both}))
    for cite in ("100 F.3d 301, 101 F. Supp. 2d 55", "101 F. Supp. 2d 55", "100 F.3d 301"):
        got = classify_item(
            as_item(item("Case 1 v. State", cite, quote_for(1))), world.store, FEDERAL
        )
        assert not isinstance(got, FailureCategory), cite
        assert got.case.cluster_id == 1


# -- a sloppy-but-parseable baseline answer must not fail the whole comparison --------------------


def test_overflow_items_are_dropped_and_an_over_long_field_is_a_failure_not_a_502(tmp_path):
    good = item("Case 1 v. State", "100 F.3d 301", quote_for(1))
    long_name = item("N" * 301, "100 F.3d 301", quote_for(1))
    long_quote = item("Case 1 v. State", "100 F.3d 301", "q" * 2001)
    long_cite = item("Case 1 v. State", "1" * 201, quote_for(1))
    items = [good, long_name, long_quote, long_cite] + [good] * 21  # 25 in all
    w = build_world(tmp_path, items=items)
    try:
        run = make_baseline(w).run(SITUATION, None)
        assert len(run.items) == 20 and run.dropped_items == 5
        report = build_report(run.items, w.store, FEDERAL, run.usage)
        assert report.items_total == 20
        assert report.failure_counts[FailureCategory.NONEXISTENT_CITATION] == 1  # long cite
        assert report.failure_counts[FailureCategory.UNKNOWN_CASE_NAME] == 1  # long name
        assert report.failure_counts[FailureCategory.UNVERIFIABLE_QUOTE] == 1  # long quote
        assert len(report.verified) == 17
        guard_report(report, w.store)
    finally:
        w.store.close()


def test_compare_with_an_oversized_baseline_answer_still_returns_a_result(tmp_path):
    from casescout.agent import ResearchRequest
    from casescout.evals import CompareEngine

    items = [item("Case 1 v. State", "100 F.3d 301", quote_for(1))] * 25
    items[3] = item("N" * 5000, "C" * 5000, "q" * 5000)
    w = build_world(tmp_path, items=items)
    try:
        result = CompareEngine(w.agent, make_baseline(w), w.store).run(
            ResearchRequest(SITUATION, "PLAINTIFF")
        )
    finally:
        w.store.close()
    assert result.baseline.items_total == 20 and len(result.baseline.verified) == 19


def test_baseline_usage_reports_elapsed_seconds(world):
    import time

    slow = FakeProvider(
        responder=lambda s, u, t: (time.sleep(0.02), {"items": []})[1], max_retries=0
    )
    run = BaselineRAG(world.store, world.vectors, world.embedder, slow).run(SITUATION, None)
    assert run.usage.elapsed_seconds >= 0.02


def test_default_limits_take_overrides_for_input_tokens_and_wall_clock():
    from casescout.evals.baseline import default_limits

    base = default_limits(512)
    assert (base.llm_calls, base.llm_output_tokens, base.courtlistener_calls) == (1, 512, 0)
    tuned = default_limits(512, llm_input_tokens=7, wall_clock_seconds=9.0)
    assert (tuned.llm_input_tokens, tuned.wall_clock_seconds) == (7, 9.0)


def test_citation_groups_keep_each_citation_separate_and_keys_stay_the_union():
    from casescout.graph import extract_citation_groups, extract_citation_keys

    text = "see 100 F.3d 301, 999 F.4th 999"
    groups = extract_citation_groups(text)
    assert [sorted(g) for g in groups] == [[("100", "F.3d", "301")], [("999", "F.4th", "999")]]
    assert extract_citation_keys(text) == set().union(*groups)
    assert extract_citation_groups("no citation here") == []
