"""Remote gate, anti-fabrication, statutes, lookup-confirmed fetch, response provenance."""

from __future__ import annotations

import json

import pytest

from agent_helpers import (
    FETCHED_CLUSTER,
    ISSUE_PLAN,
    SITUATION,
    FakeLookup,
    build,
    scripted_responder,
    usc,
)
from casescout.agent import BudgetLimits, ResearchRequest
from casescout.analysis.issues import IssueExtractor
from casescout.domain import NOTICE_TEMPLATES, FederalStatute, NoticeCode, ResearchResponse
from casescout.graph import FakeNegativeTreatmentSearch
from casescout.llm import FakeProvider
from casescout.retrieval import FakeRemoteSearch
from casescout.sources.errors import SourceError
from conftest import json_response

REQUEST = ResearchRequest(SITUATION, "PLAINTIFF")
CANARY = "ZQX-CANARY-7731"
LOOKUP_PATH = "/api/rest/v4/citation-lookup/"


def classify_calls(provider):
    return [c for c in provider.calls if c.schema.__name__ != "IssueExtraction"]


# -- the remote gate (H7) ------------------------------------------------------------------------


def test_remote_gate_off_makes_zero_search_calls_and_the_canary_never_leaves(tmp_path, h):
    """Self-check fails 3x (no opposing cases) and the top cases need good-law checks; the real
    CourtListener client is wired for Citation Lookup only; respx-style recording sees no /search/.
    """
    h.server.on(
        "POST",
        LOOKUP_PATH,
        json_response(
            [
                {
                    "citation": "999 F.3d 1234",
                    "normalized_citations": ["999 F.3d 1234"],
                    "status": 404,
                    "error_message": "",
                    "clusters": [],
                }
            ]
        ),
    )
    plan = {
        **ISSUE_PLAN,
        "local_queries": [f"{CANARY} officer", "qualified immunity excessive force"],
    }
    provider = FakeProvider(responder=scripted_responder(plan=plan))
    world = build(tmp_path, provider=provider, clusters=(1, 2), lookup_client=h.client)
    assert world.agent._good_law._remote is None
    assert world.agent._retriever._remote is None
    response = world.agent.run(REQUEST)

    assert len([c for c in provider.calls if c.schema.__name__ == "IssueExtraction"]) == 3
    assert response.supporting  # good-law checks ran locally (UNKNOWN, no remote)
    assert all(
        r.good_law.status.value in {"UNKNOWN", "POSSIBLE_NEGATIVE_TREATMENT"}
        for r in response.supporting
    )
    assert not any("/search/" in path for path in h.server.paths())
    sent = " ".join(f"{r.url} {r.content.decode()}" for r in h.server.requests)
    assert CANARY not in sent and "Jane Roe" not in sent
    assert NOTICE_TEMPLATES[NoticeCode.REMOTE_DISABLED] in response.notices


def test_planner_schema_has_no_way_to_ask_for_remote_search():
    from casescout.llm import FakeProvider as FP

    fields = set(IssueExtractor(FP()).schema.model_fields)
    assert not any("remote" in f or "search" in f for f in fields)


def test_remote_leg_is_used_only_when_the_composition_root_enabled_it(tmp_path):
    remote = FakeRemoteSearch()
    world = build(tmp_path, remote=remote, remote_enabled=True)
    world.agent.run(REQUEST)
    assert remote.calls and all(terms == ("qualified_immunity",) for terms, _f in remote.calls)
    assert CANARY not in repr(remote.calls)

    # without the flag the agent hands the retriever no terms, so a remote could never be asked
    remote2 = FakeRemoteSearch()
    world2 = build(tmp_path / "b", remote=remote2, remote_enabled=False)
    world2.agent.run(REQUEST)
    assert remote2.calls == []


def test_remote_calls_are_budgeted(tmp_path):
    remote = FakeRemoteSearch()
    neg = FakeNegativeTreatmentSearch()
    world = build(
        tmp_path,
        remote=remote,
        neg_search=neg,
        remote_enabled=True,
        limits=BudgetLimits(courtlistener_calls=3),
    )
    response = world.agent.run(REQUEST)
    assert len(remote.calls) == 1 and len(neg.calls) <= 2  # 1 retrieval + good-law checks <= cap
    assert response.usage.remote_requests <= 3 + 2  # CL budget 3, plus the lookup bucket
    assert NOTICE_TEMPLATES[NoticeCode.BUDGET_COURTLISTENER] in response.notices
    assert NOTICE_TEMPLATES[NoticeCode.REMOTE_DISABLED] not in response.notices


# -- anti-fabrication, end to end ----------------------------------------------------------------

FABRICATED = "The officer is absolutely and conclusively immune from every claim ever brought."


@pytest.mark.parametrize(
    "bad",
    [
        {"quote": FABRICATED},  # a quote that is not in the opinion
        {"chunk_id": "999:9"},  # an unknown label
        {"stance": "SUPPORTS_ALIEN"},  # a non-vocabulary stance
    ],
    ids=["fabricated-quote", "unknown-label", "bad-enum"],
)
def test_fabrication_drops_the_case_and_counts_a_hallucination(tmp_path, bad):
    base = scripted_responder()

    def override(system, user, schema):
        if schema.__name__ != "IssueExtraction" and '<chunk id="30:' in user:
            out = base(system, user, schema)
            return {**out, **bad}
        return None

    world = build(tmp_path, provider=FakeProvider(responder=scripted_responder(override=override)))
    response = world.agent.run(REQUEST)

    assert 3 not in {r.case.cluster_id for r in [*response.supporting, *response.opposing]}
    assert 3 in {c.cluster_id for c in response.unclassified_candidates}  # store metadata only
    assert response.verification.hallucination_events >= 1
    assert FABRICATED not in json.dumps(response.model_dump(mode="json"))
    assert ResearchResponse.model_validate(response.model_dump(mode="json")) == response


def test_non_vocabulary_term_from_the_planner_is_dropped(tmp_path):
    plan = {**ISSUE_PLAN, "area_terms": ["qualified_immunity", "not_a_real_term"]}
    world = build(tmp_path, provider=FakeProvider(responder=scripted_responder(plan=plan)))
    response = world.agent.run(REQUEST)
    assert response.issue.area_terms == ["qualified_immunity"]
    assert response.supporting


# -- provenance ----------------------------------------------------------------------------------


def test_planner_strings_never_reach_the_response(tmp_path):
    plan = {
        **ISSUE_PLAN,
        "local_queries": ["officer qualified immunity excessive force", "plannerqueryxyzzy"],
        "statute_hints": ["PLANNER-HINT-SECRET 42 U.S.C. § 1983"],
    }
    world = build(tmp_path, provider=FakeProvider(responder=scripted_responder(plan=plan)))
    response = world.agent.run(REQUEST)
    blob = json.dumps(response.model_dump(mode="json")).lower()
    assert "plannerqueryxyzzy" not in blob and "planner-hint-secret" not in blob
    assert world.govinfo.calls == [(42, "1983")]  # only digits left, never the hint's text


def test_free_text_notice_fails_schema_validation(tmp_path):
    world = build(tmp_path)
    dump = world.agent.run(REQUEST).model_dump(mode="json")
    dump["notices"].append("This case is clearly good law.")
    with pytest.raises(ValueError):
        ResearchResponse.model_validate(dump)
    dump["notices"].pop()
    dump["request_id"] = "not-server-generated"
    with pytest.raises(ValueError):
        ResearchResponse.model_validate(dump)


# -- statutes (govinfo only) ---------------------------------------------------------------------


def cite_in_case_one(world, extra: str) -> None:
    """Append ``extra`` to case 1's court-authored text (the chunk and quote offsets are unchanged)."""
    from casescout.domain import Span

    opinion = world.store.get_opinion(10)
    text = opinion.text + "\n\n" + extra
    world.store.upsert_opinion(
        opinion.model_copy(
            update={"text": text, "attributable_spans": [Span(char_start=0, char_end=len(text))]}
        )
    )


def test_statutes_come_only_from_the_govinfo_fetch(tmp_path):
    plan = {**ISSUE_PLAN, "statute_hints": ["42 U.S.C. § 1983", "18 U.S.C. § 242", "99 U.S.C. § 5"]}
    world = build(tmp_path, provider=FakeProvider(responder=scripted_responder(plan=plan)))
    cite_in_case_one(world, "See also 28 U.S.C. § 1331.")  # cited by the court, unresolved
    world.govinfo.sections = {(42, "1983"): usc(42, "1983", "GOVINFO TEXT OF 1983")}
    response = world.agent.run(REQUEST)
    assert len(response.statutes) == 1 and isinstance(response.statutes[0], FederalStatute)
    assert response.statutes[0].text == "GOVINFO TEXT OF 1983"  # the fetched text, not model text
    assert (99, "5") not in world.govinfo.calls  # not a valid title: never sent
    assert (28, "1331") in world.govinfo.calls  # cited + unresolved: tried and dropped
    # a hint no top case's own writing cites is never sent (corroboration rule)
    assert (18, "242") not in world.govinfo.calls


CANARY_SECTION = "1ZQXCANARY7731"


@pytest.mark.parametrize(
    "hint",
    [
        f"42 U.S.C. § {CANARY_SECTION}",  # uppercase prose in the section slot
        f"42 U.S.C. § {CANARY_SECTION.lower()}",  # lowercase, too long for the grammar
        "42 U.S.C. § 1983abcdefghijklmnopqrstuvwxyz",
        "42 U.S.C. § 1983-ZQXCANARY",
    ],
)
def test_injected_statute_hint_never_reaches_govinfo(tmp_path, hint):
    plan = {**ISSUE_PLAN, "statute_hints": [hint]}
    world = build(tmp_path, provider=FakeProvider(responder=scripted_responder(plan=plan)))
    cite_in_case_one(world, f"The court also cited 42 U.S.C. § {CANARY_SECTION.lower()}.")
    world.agent.run(REQUEST)
    sent = repr(world.govinfo.calls).lower()
    assert "zqx" not in sent and "canary" not in sent and "7731" not in sent
    assert world.govinfo.calls == [(42, "1983")]  # only the real, corroborated section


def test_no_govinfo_means_no_statutes(tmp_path):
    world = build(tmp_path, with_statutes=False)
    assert world.agent.run(REQUEST).statutes == []


def test_statute_fetch_failure_is_a_notice_not_an_error(tmp_path):
    world = build(tmp_path)
    world.govinfo.raises = SourceError("govinfo down")
    response = world.agent.run(REQUEST)
    assert response.statutes == []
    assert NOTICE_TEMPLATES[NoticeCode.STATUTE_UNAVAILABLE] in response.notices


def test_repealed_section_without_text_is_dropped(tmp_path):
    world = build(tmp_path)
    world.govinfo.sections = {(42, "1983"): usc(42, "1983", text="")}
    assert world.agent.run(REQUEST).statutes == []


# -- Citation-Lookup-confirmed cases -------------------------------------------------------------


def test_lookup_confirmed_case_is_fetched_and_stored(tmp_path):
    world = build(tmp_path)
    assert world.store.get_case(FETCHED_CLUSTER) is None
    response = world.agent.run(REQUEST)
    assert world.fetcher.calls == [FETCHED_CLUSTER]
    assert len(world.lookup.calls) == 1  # one batched call
    stored = world.store.get_case(FETCHED_CLUSTER)
    assert stored is not None and stored.case_name == "Smith v. Jones"
    listed = [c for c in response.unclassified_candidates if c.cluster_id == FETCHED_CLUSTER]
    assert listed and listed[0].case_name == stored.case_name  # store text, not model text


def test_unconfirmed_citation_is_not_fetched_or_listed(tmp_path):
    world = build(tmp_path, lookup=FakeLookup(found={}))  # lookup answers 404
    response = world.agent.run(REQUEST)
    assert world.fetcher.calls == []
    assert FETCHED_CLUSTER not in {c.cluster_id for c in response.unclassified_candidates}
    assert (
        response.verification.hallucination_events == 0
    )  # a real opinion's cite is not an LLM event


def test_lookup_outage_is_not_an_error(tmp_path):
    world = build(tmp_path, lookup=FakeLookup(raises=SourceError("429")))
    response = world.agent.run(REQUEST)
    assert world.fetcher.calls == [] and response.supporting


def test_fetched_case_outside_the_filters_is_not_listed(tmp_path):
    world = build(tmp_path)
    world.fetcher.court_id = "fla"  # a Florida court is out of scope for a federal issue
    response = world.agent.run(REQUEST)
    assert FETCHED_CLUSTER not in {c.cluster_id for c in response.unclassified_candidates}


def test_input_validation(tmp_path):
    with pytest.raises(ValueError):
        ResearchRequest("   ")
    with pytest.raises(ValueError):
        ResearchRequest("x" * 4001)
