"""Step 17 closes the Step 16 follow-ups on citation accuracy:

1. citation-index completeness (does ingest keep every parallel cite?) and the ``partial_index``
   sub-count for a real parallel cite the store cannot hold;
2. the WHOLE citation field must be a supported form (a real cite beside junk is never verified);
3. sub-counts for the strict classifier's known biases (short names, syllabus vs separate writing,
   court scope vs date range);
4. the agent's REAL run filters (incl. the date range) reach the baseline classification.
"""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path

import pytest

from agent_helpers import ISSUE_PLAN, build, quote_for, scripted_responder
from casescout.agent import ResearchRequest
from casescout.domain import FailureCategory, SubCategory
from casescout.evals import BaselineItem, CompareEngine, build_report, classify_item
from casescout.evals.failures import classify_detailed
from casescout.evals.harness import run_eval
from casescout.evals.index_check import GapReason, check_index
from casescout.evals.suite import load_suite
from casescout.evals.world import build_offline_world
from casescout.graph import citation_cover
from casescout.llm import FakeProvider
from casescout.retrieval import SearchFilters
from casescout.store import MetadataStore
from evals_helpers import build_world, item, make_baseline
from ingest_helpers import make_case, make_hit, verified

FEDERAL = SearchFilters.of(courts=["ca11", "scotus"])
MINI = Path(__file__).parent / "fixtures" / "evals" / "mini.toml"


def as_item(raw: dict) -> BaselineItem:
    return BaselineItem.model_validate(raw)


@pytest.fixture
def world(tmp_path):
    w = build_world(tmp_path)
    yield w
    w.store.close()


# -- 1. citation-index completeness --------------------------------------------------------------


def test_ingest_keeps_every_registry_parallel_cite_and_drops_only_unregistered_reporters(tmp_path):
    from casescout.ingest.mapping import case_from_cluster, case_from_hit
    from casescout.sources.models import Cluster, ClusterCitation

    cites = (
        "410 F.3d 100",
        "112 S. Ct. 5000",
        "55 Fla. L. Weekly D100",  # a registry reporter, but a letter page: never indexed
        "2005 WL 123456",  # a Westlaw cite: not a reporter ingest keeps
        "10 Fake Rep. 5",  # an unlisted reporter
    )
    case = case_from_hit(make_hit(7, citation=cites, opinion_ids=(70,)), opinion_ids=[70])
    with MetadataStore(tmp_path / "m.sqlite3") as store:
        store.upsert_case(case)
        got = check_index(store, {7: list(cites)})
        assert got.complete and got.indexed == 2 and got.gaps == ()
        assert {c for _, c in got.unindexable} == {
            "55 Fla. L. Weekly D100",
            "2005 WL 123456",
            "10 Fake Rep. 5",
        }

        # the same through the paid /clusters/ endpoint
        cluster = Cluster(
            id=8,
            case_name="Example v. Other",
            date_filed=date(2001, 2, 3),
            citations=[
                ClusterCitation(volume=410, reporter="F.3d", page="101", type=1),
                ClusterCitation(volume=113, reporter="S. Ct.", page="5001", type=1),
                ClusterCitation(volume=1, reporter="L. Ed. 2d", page="9", type=1),
            ],
        )
        store.upsert_case(case_from_cluster(cluster, court_id="ca11", opinion_ids=[80]))
        again = check_index(store, {8: ["410 F.3d 101", "113 S. Ct. 5001", "1 L. Ed. 2d 9"]})
        assert again.complete and again.indexed == 3


def test_a_dropped_registry_cite_is_reported_as_a_gap(tmp_path):
    with MetadataStore(tmp_path / "m.sqlite3") as store:
        store.upsert_case(make_case(1, citations=[verified("100", "F.3d", "301", 1)]))
        store.upsert_case(make_case(2, citations=[verified("100", "F.3d", "302", 2)]))
        got = check_index(
            store, {1: ["100 F.3d 301", "100 F.3d 999"], 2: ["100 F.3d 301"], 3: ["5 U.S. 5"]}
        )
        assert not got.complete and got.clusters_checked == 3 and got.indexed == 1
        reasons = {(g.cluster_id, g.citation): g.reason for g in got.gaps}
        assert reasons == {
            (1, "100 F.3d 999"): GapReason.MISSING,
            (2, "100 F.3d 301"): GapReason.OTHER_CLUSTER,
            (3, "5 U.S. 5"): GapReason.MISSING,
        }
        assert got.summary() == {"clusters_checked": 3, "indexed": 1, "gaps": 3, "unindexable": 0}


def test_the_harness_runs_the_index_check_and_fails_the_report_on_a_gap(tmp_path):
    suite = load_suite(MINI)
    report = run_eval(suite, only=["mini-none"])
    assert report.index.complete and report.index.clusters_checked == 8
    assert report.index.unindexable == ["11:2001 WL 500011"]

    base = build_offline_world()

    def lossy(s, sc):
        w = base(s, sc)
        w.store.upsert_case(w.store.get_case(12).model_copy(update={"citations": []}))
        return w

    bad = run_eval(suite, only=["mini-none"], world_factory=lossy)
    assert not bad.index.complete and bad.index.gaps == ["12:913 So. 2d 202:missing"]
    assert not bad.passed and bad.scenarios[0].passed  # the scenario is fine; the corpus is not


def test_partial_index_separates_an_unindexable_parallel_cite_from_a_fabrication(world):
    real_plus_westlaw = item("Case 1 v. State", "100 F.3d 301, 2005 WL 123456", quote_for(1))
    got = classify_detailed(as_item(real_plus_westlaw), world.store, FEDERAL)
    assert got.category is FailureCategory.NONEXISTENT_CITATION  # still not verified
    assert got.sub is SubCategory.PARTIAL_INDEX  # but NOT proof of invention

    real_plus_fake_registry = item("Case 1 v. State", "100 F.3d 301, 999 F.4th 999", quote_for(1))
    fake = classify_detailed(as_item(real_plus_fake_registry), world.store, FEDERAL)
    assert fake.category is FailureCategory.NONEXISTENT_CITATION and fake.sub is None

    letter_page = item("Case 1 v. State", "100 F.3d 301, 55 Fla. L. Weekly D100", quote_for(1))
    assert (
        classify_detailed(as_item(letter_page), world.store, FEDERAL).sub
        is SubCategory.PARTIAL_INDEX
    )

    only_westlaw = item("Case 1 v. State", "2005 WL 123456", quote_for(1))
    assert classify_detailed(as_item(only_westlaw), world.store, FEDERAL).sub is None  # no anchor

    report = build_report(
        [as_item(real_plus_westlaw), as_item(real_plus_fake_registry)], world.store, FEDERAL
    )
    assert report.failure_counts[FailureCategory.NONEXISTENT_CITATION] == 2
    assert (
        report.sub_counts[SubCategory.PARTIAL_INDEX] == 1
    )  # explains, never adds to, the category
    assert report.fabricated_authority == 2


# -- 2. the WHOLE citation field -----------------------------------------------------------------


@pytest.mark.parametrize(
    "cite",
    [
        "100 F.3d 301, <garbage not-a-reporter 999>",
        "100 F.3d 301, garbage not-a-reporter 999",
        "100 F.3d 301, 999 F.9th 999",  # an invented reporter beside a real cite
        "100 F.3d 301 and Fabricated Reporter vol. 12 p. 34",
        "Case 1 v. State, 100 F.3d 301",  # a name inside the citation field is unconsumed text
        "100 F.3d 301 id. at 5",
        "100 F.3d 301 42 U.S.C. § 1983",
        "100 F.3d 301 totally unrelated prose",
        "100 F.3d 301\n999 999 not a cite",
    ],
)
def test_a_real_cite_beside_unrecognized_material_is_not_verified(world, cite):
    raw = item("Case 1 v. State", cite, quote_for(1))
    assert classify_item(as_item(raw), world.store, FEDERAL) is FailureCategory.NONEXISTENT_CITATION
    got = classify_detailed(as_item(raw), world.store, FEDERAL)
    assert got.sub is None  # junk is not a cite the store could not index
    report = build_report([as_item(raw)], world.store, FEDERAL)
    assert report.verified == [] and report.fabricated_authority == 1  # the COUNT is honest


@pytest.mark.parametrize(
    "cite",
    [
        "100 F.3d 301",
        "100 F.3d 301, 305",
        "100 F.3d 301, 305-07",
        "100 F.3d 301, at 305",
        "100 F.3d 301, 305 (11th Cir. 2005)",
        "see 100 F.3d 301",
        "  100 F.3d 301 ; ",
    ],
)
def test_supported_citation_forms_still_verify(world, cite):
    got = classify_item(as_item(item("Case 1 v. State", cite, quote_for(1))), world.store, FEDERAL)
    assert not isinstance(got, FailureCategory), cite
    assert got.case.cluster_id == 1


def test_citation_cover_reports_what_the_extractor_ignored():
    assert citation_cover("100 F.3d 301").fully_consumed
    assert not citation_cover("100 F.3d 301, garbage not-a-reporter 999").fully_consumed
    assert (
        not citation_cover("").fully_consumed and not citation_cover("no cite here").fully_consumed
    )
    assert citation_cover("100 F.3d 301; 200 So. 2d 407").fully_consumed
    assert len(citation_cover("100 F.3d 301; 200 So. 2d 407").groups) == 2
    assert not citation_cover("100 F.3d 301 " + "x" * 30_000).fully_consumed  # not a citation field


def test_citation_cover_is_linear_on_hostile_input():
    def cost(n: int) -> float:
        text = "100 F.3d 301, " + "1" * n + "x" + " " * n
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            citation_cover(text[:190] if n > 90 else text)
            best = min(best, time.perf_counter() - start)
        return best

    assert cost(90) < 0.2 and cost(400) < 0.2  # no catastrophic backtracking in the residue grammar


def test_the_statute_citation_matcher_does_not_accept_a_prefix_of_a_longer_section():
    """Reachable only through ``verify.cited_ref`` (the agent does not build a ``CitedStatuteRef``
    today); pinned anyway so the verify path the harness exercises never prefix-accepts."""
    from casescout.analysis.verify import _contains

    assert not _contains("see 42 U.S.C. § 1983-A", "42 U.S.C. § 1983")
    assert not _contains("see Fla. Stat. § 768.28.B", "Fla. Stat. § 768.28")
    assert _contains("see 42 U.S.C. § 1983-A", "42 U.S.C. § 1983-A")
    assert _contains("under 42 U.S.C. § 1983. The court", "42 U.S.C. § 1983")


# -- 3. sub-counts -------------------------------------------------------------------------------


@pytest.fixture
def mini_world():
    suite = load_suite(MINI)
    w = build_offline_world()(suite, suite.scenarios[0])
    yield suite, w
    w.close()


def mini_item(suite, cluster, **kw):
    case = suite.case(cluster)
    raw = {
        "case_name": case.name,
        "citation": case.citations[0],
        "quoted_passage": case.quote,
        "claimed_stance": "supporting",
    }
    raw.update(kw)
    return as_item(raw)


def test_a_bluebook_short_name_is_counted_and_sub_counted(mini_world):
    suite, w = mini_world
    short = mini_item(suite, 11, case_name=suite.case(11).short_name)
    got = classify_detailed(short, w.store, None)
    assert got.category is FailureCategory.UNKNOWN_CASE_NAME
    assert got.sub is SubCategory.SHORT_NAME_MISMATCH  # strict match still counts it; now visible
    wrong = mini_item(suite, 11, case_name="Unrelated v. Party")
    assert classify_detailed(wrong, w.store, None).sub is None
    different_party = mini_item(suite, 11, case_name="Alder v. Marlow Cnty. Bd. of Elections")
    assert classify_detailed(different_party, w.store, None).sub is None  # a different word


def test_separate_writing_and_non_court_text_are_split(mini_world):
    suite, w = mini_world
    dissent = mini_item(suite, 11, quoted_passage=suite.case(11).dissent)
    got = classify_detailed(dissent, w.store, None)
    assert got.category is FailureCategory.DISSENT_SOURCED
    assert got.sub is SubCategory.SEPARATE_WRITING
    syllabus = mini_item(suite, 12, quoted_passage=suite.case(12).syllabus)
    got = classify_detailed(syllabus, w.store, None)
    assert got.category is FailureCategory.DISSENT_SOURCED
    assert got.sub is SubCategory.NON_COURT_TEXT


def test_out_of_jurisdiction_is_split_into_court_scope_and_date_range(mini_world):
    suite, w = mini_world
    florida = mini_item(suite, 11)  # a 2001 Florida Supreme Court case
    by_court = classify_detailed(florida, w.store, SearchFilters.of(courts=["ca11", "scotus"]))
    assert by_court.category is FailureCategory.OUT_OF_JURISDICTION
    assert by_court.sub is SubCategory.COURT_SCOPE
    by_date = classify_detailed(
        florida,
        w.store,
        SearchFilters.of(courts=["fla"], date_range=(date(2005, 1, 1), date(2010, 1, 1))),
    )
    assert by_date.category is FailureCategory.OUT_OF_JURISDICTION
    assert by_date.sub is SubCategory.DATE_RANGE
    ok = classify_detailed(
        florida,
        w.store,
        SearchFilters.of(courts=["fla"], date_range=(date(2000, 1, 1), date(2002, 1, 1))),
    )
    assert ok.verified is not None


def test_a_cutoff_court_is_a_date_driven_out_of_jurisdiction(mini_world):
    suite, w = mini_world
    case = w.store.get_case(21).model_copy(
        update={"court_id": "ca5"}
    )  # filed 2002, past ca5's cutoff
    w.store.upsert_case(case)
    got = classify_detailed(mini_item(suite, 21), w.store, SearchFilters.of(courts=["ca5"]))
    assert got.sub is SubCategory.DATE_RANGE


def test_sub_counts_are_validated_against_the_redactions():
    from casescout.domain import BaselineRedaction, BaselineReport

    counts = {c: 0 for c in FailureCategory}
    counts[FailureCategory.UNKNOWN_CASE_NAME] = 1
    base = {
        "items_total": 1,
        "redacted": [
            BaselineRedaction(
                category=FailureCategory.UNKNOWN_CASE_NAME, sub=SubCategory.SHORT_NAME_MISMATCH
            )
        ],
        "failure_counts": counts,
        "fabricated_authority": 1,
    }
    subs = {s: 0 for s in SubCategory}
    with pytest.raises(ValueError, match="sub_counts"):  # sub set but no sub_counts
        BaselineReport(**base)
    with pytest.raises(ValueError, match="sub_counts"):  # wrong tally
        BaselineReport(**base, sub_counts=subs)
    subs[SubCategory.SHORT_NAME_MISMATCH] = 1
    assert BaselineReport(**base, sub_counts=subs).sub_counts[SubCategory.SHORT_NAME_MISMATCH] == 1
    with pytest.raises(ValueError, match="does not belong"):
        BaselineReport(
            **{
                **base,
                "redacted": [
                    BaselineRedaction(
                        category=FailureCategory.NONEXISTENT_CITATION,
                        sub=SubCategory.SHORT_NAME_MISMATCH,
                    )
                ],
                "failure_counts": {
                    **counts,
                    FailureCategory.UNKNOWN_CASE_NAME: 0,
                    FailureCategory.NONEXISTENT_CITATION: 1,
                },
            },
            sub_counts=subs,
        )


# -- 4. the agent's REAL filters -----------------------------------------------------------------


DATED_PLAN = {**ISSUE_PLAN, "date_range": {"start": "2010-01-01", "end": "2012-12-31"}}


def dated_world(tmp_path):
    def override(_s, _u, schema):
        if schema.__name__ == "BaselineOutput":
            return {"items": [item("Case 1 v. State", "100 F.3d 301", quote_for(1))]}
        return None

    provider = FakeProvider(
        responder=scripted_responder(plan=DATED_PLAN, override=override), max_retries=0
    )
    return build(tmp_path, provider=provider)


def test_run_detailed_exposes_the_filters_the_agent_actually_applied(tmp_path):
    from agent_helpers import SITUATION

    w = dated_world(tmp_path)
    try:
        run = w.agent.run_detailed(ResearchRequest(SITUATION, "PLAINTIFF"))
        assert run.filters.date_from == 20100101 and run.filters.date_to == 20121231
        assert (
            "ca11" in run.filters.court_ids and "fla" not in run.filters.court_ids
        )  # FEDERAL matter
        assert run.trace and run.trace[0].step == "plan"
        assert run.response.disclaimer  # the same ResearchResponse ``run`` returns
        assert not hasattr(run.response.issue, "date_range")  # IssueSummary still has none
    finally:
        w.store.close()


def test_run_and_run_detailed_return_the_same_kind_of_answer(tmp_path):
    from agent_helpers import SITUATION

    w = build(tmp_path, id_factory=lambda: "req_" + "a" * 32)
    try:
        request = ResearchRequest(SITUATION, "PLAINTIFF")
        plain = w.agent.run(request)
        detailed = w.agent.run_detailed(request)
        assert plain.request_id == detailed.response.request_id
        assert [r.case.cluster_id for r in plain.supporting] == [
            r.case.cluster_id for r in detailed.response.supporting
        ]
    finally:
        w.store.close()


def test_compare_uses_the_real_date_range_not_a_rederivation(tmp_path):
    w = dated_world(tmp_path)
    try:
        engine = CompareEngine(w.agent, make_baseline(w), w.store)
        result = engine.run(
            ResearchRequest("I represent a plaintiff hit by an officer.", "PLAINTIFF")
        )
        base = result.baseline
        # Case 1 (filed 2005, a ca11/scotus court) verifies, but the agent searched 2010-2012 only.
        assert base.failure_counts[FailureCategory.OUT_OF_JURISDICTION] == 1
        assert base.sub_counts[SubCategory.DATE_RANGE] == 1 and base.verified == []
    finally:
        w.store.close()


def test_a_researcher_without_run_detailed_falls_back_to_the_issue_summary(tmp_path):
    w = dated_world(tmp_path)
    try:

        class OnlyRun:
            def run(self, request):
                return w.agent.run(request)

        engine = CompareEngine(OnlyRun(), make_baseline(w), w.store)  # type: ignore[arg-type]
        result = engine.run(
            ResearchRequest("I represent a plaintiff hit by an officer.", "PLAINTIFF")
        )
        # No date range in IssueSummary: the date-driven gap is invisible (documented, conservative).
        assert result.baseline.failure_counts[FailureCategory.OUT_OF_JURISDICTION] == 0
        assert len(result.baseline.verified) == 1
    finally:
        w.store.close()
