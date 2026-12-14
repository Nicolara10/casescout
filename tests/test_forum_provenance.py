"""Step 18b (audit H5): forum PROVENANCE gates every forum-dependent binding status.

Only a court the USER selected may support BINDING / PRESUMPTIVELY_FOLLOWED / PERSUASIVE. A forum the
model inferred (or none) gives UNDETERMINED + a fixed "select your court" notice. The §12.2 tables
themselves are unchanged (``test_analysis_binding.py`` runs every cell with a selected forum).
Fakes only: no key, no network.
"""

from __future__ import annotations

import itertools
import re

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import agent_helpers
from agent_helpers import ISSUE_PLAN, SITUATION, build, scripted_responder
from casescout.agent import BudgetLimits, ResearchRequest
from casescout.agent.selfcheck import Criterion, failed_criteria
from casescout.analysis.binding import assess
from casescout.analysis.evidence import gather
from casescout.analysis.issues import IssueExtractor
from casescout.analysis.rerank import RerankCandidate, rerank
from casescout.analysis.verify import Action, Draft, Reason, decide
from casescout.api import ApiDeps, create_app
from casescout.api.models import ResearchBody
from casescout.domain import (
    FORUM_CHOICE_COURTS,
    NOTICE_TEMPLATES,
    BasisCode,
    BindingAssessment,
    BindingStatus,
    ConditionCode,
    CourtLevel,
    CourtSystem,
    Forum,
    ForumChoice,
    ForumProvenance,
    GoodLawSignal,
    GoodLawStatus,
    Issue,
    LawType,
    NoticeCode,
    PrecedentialStatus,
    Stance,
    StanceResult,
    UserSide,
    forum_from_choice,
    get_courts,
)
from casescout.domain.templates import BASIS_TEMPLATES, authority_note
from casescout.llm import FakeProvider, LLMOutputError
from casescout.sources import ApiBudget
from casescout.sources import BudgetLimits as ApiLimits
from ingest_helpers import make_case
from stance_helpers import issue as stance_issue
from test_api import FakeAgent, make_app, make_settings
from verify_helpers import FakeStore, summary

USER, MODEL = ForumProvenance.USER_SELECTED, ForumProvenance.MODEL_INFERRED
FED_APPELLATE = Forum(system=CourtSystem.FEDERAL, level=CourtLevel.APPELLATE)
CA11 = Forum(system=CourtSystem.FEDERAL, level=CourtLevel.APPELLATE, federal_circuit="ca11")
FLSD = Forum(system=CourtSystem.FEDERAL, level=CourtLevel.TRIAL, federal_district="flsd")
TRIAL_D3 = Forum(system=CourtSystem.FLORIDA, level=CourtLevel.TRIAL, fl_district=3)
NOT_CONFIRMED = (BindingStatus.UNDETERMINED, BasisCode.FORUM_NOT_CONFIRMED, [])


def make_issue(forum: Forum, law: LawType, provenance: ForumProvenance) -> Issue:
    return Issue(
        law_type=law, forum=forum, user_side=UserSide.PLAINTIFF, forum_provenance=provenance
    )


def verdict(case, issue):
    out = assess(case, issue)
    return out.status, out.basis, out.conditions


# -- 3. binding requires a USER-SELECTED forum ---------------------------------------------------

COURT_IDS = ["fla", "fladistctapp", "scotus", "ca11", "ca5", "flnd", "flmd", "flsd", "flcirct"]
LAWS = [LawType.FEDERAL, LawType.FLORIDA, LawType.MIXED, LawType.UNKNOWN]
FORUMS = [FED_APPELLATE, CA11, FLSD, TRIAL_D3]
PREC = [
    PrecedentialStatus.PUBLISHED,
    PrecedentialStatus.UNPUBLISHED,
    PrecedentialStatus.ERRATA,
    PrecedentialStatus.UNKNOWN,
]


def test_a_model_inferred_forum_never_yields_a_forum_dependent_status():
    """Exhaustive property: whatever the court (SCOTUS included), precedential status, law type or
    forum, an unconfirmed forum gives UNDETERMINED / FORUM_NOT_CONFIRMED with no conditions. There
    is no exception (the former published-SCOTUS federal-question carve-out is gone)."""
    cells = 0
    for court, law, forum, prec in itertools.product(COURT_IDS, LAWS, FORUMS, PREC):
        case = make_case(court_id=court, status=prec, fl_district=3)
        assert verdict(case, make_issue(forum, law, MODEL)) == NOT_CONFIRMED, (court, law, prec)
        cells += 1
    assert cells == 9 * 4 * 4 * 4


@pytest.mark.parametrize("prec", PREC)
@pytest.mark.parametrize("law", LAWS)
def test_scotus_is_undetermined_without_a_selected_forum_but_binds_with_one(law, prec):
    case = make_case(court_id="scotus", status=prec)
    assert verdict(case, make_issue(CA11, law, MODEL)) == NOT_CONFIRMED
    selected = assess(case, make_issue(CA11, law, USER))
    if law is LawType.FEDERAL and prec is PrecedentialStatus.PUBLISHED:  # the tables, unchanged
        assert (selected.status, selected.basis) == (
            BindingStatus.BINDING,
            BasisCode.SCOTUS_FEDERAL_QUESTION,
        )
    assert selected.basis is not BasisCode.FORUM_NOT_CONFIRMED


def test_the_default_provenance_fails_closed():
    issue = Issue(law_type=LawType.FEDERAL, forum=CA11, user_side=UserSide.PLAINTIFF)
    assert issue.forum_provenance is MODEL
    assert verdict(make_case(court_id="ca11"), issue) == NOT_CONFIRMED


def test_a_selected_in_scope_forum_still_shows_binding_per_the_existing_tables():
    ca11_case = make_case(court_id="ca11")
    assert verdict(ca11_case, make_issue(CA11, LawType.FEDERAL, USER)) == (
        BindingStatus.BINDING,
        BasisCode.CIRCUIT_PRIOR_PANEL,
        [],
    )
    assert verdict(ca11_case, make_issue(FLSD, LawType.FEDERAL, USER))[0] is BindingStatus.BINDING
    fla = make_case(court_id="fla")
    assert verdict(fla, make_issue(TRIAL_D3, LawType.FLORIDA, USER))[0] is BindingStatus.BINDING


def test_the_forum_not_confirmed_basis_has_a_fixed_template():
    text = BASIS_TEMPLATES[BasisCode.FORUM_NOT_CONFIRMED]
    assert "not selected" in text
    assert NOTICE_TEMPLATES[NoticeCode.FORUM_UNCONFIRMED].startswith("Select your court")


# -- 2. A1/A2 removed: an unspecified federal forum is never the 11th Circuit ---------------------


@pytest.mark.parametrize(
    "forum", [FED_APPELLATE, Forum(system=CourtSystem.FEDERAL, level=CourtLevel.TRIAL)]
)
@pytest.mark.parametrize("law", LAWS)
def test_an_unspecified_federal_forum_is_not_defaulted_to_the_11th_circuit(forum, law):
    published_ca11 = make_case(court_id="ca11", status=PrecedentialStatus.PUBLISHED)
    for provenance in (USER, MODEL):
        got = assess(published_ca11, make_issue(forum, law, provenance))
        assert got.status is BindingStatus.UNDETERMINED


def test_an_unknown_model_district_stays_unspecified_and_never_binds():
    plan = {
        **ISSUE_PLAN,
        "forum": {"system": "FEDERAL", "level": "TRIAL", "federal_district": "gasd"},
    }
    issue = IssueExtractor(FakeProvider([plan])).extract(SITUATION)
    assert issue.forum.federal_district is None  # dropped, not replaced by a court
    assert issue.forum.federal_circuit is None
    assert issue.forum_provenance is MODEL
    got = assess(make_case(court_id="ca11"), issue)
    assert (got.status, got.basis) == (BindingStatus.UNDETERMINED, BasisCode.FORUM_NOT_CONFIRMED)


def test_the_model_cannot_name_a_circuit_or_select_a_forum_itself():
    plan = {
        **ISSUE_PLAN,
        "forum": {"system": "FEDERAL", "level": "APPELLATE", "federal_circuit": "ca11"},
    }
    with pytest.raises(LLMOutputError):  # extra="forbid" on the model's forum schema
        IssueExtractor(FakeProvider([plan, plan])).extract(SITUATION)


# -- 1. the optional forum choice ----------------------------------------------------------------


def test_scotus_is_a_case_court_not_a_selectable_forum():
    assert "FED_SCOTUS" not in {c.value for c in ForumChoice}
    assert "scotus" not in set(FORUM_CHOICE_COURTS.values())
    assert "scotus" in get_courts()  # still a roster court, for cases
    assert 'value="FED_SCOTUS"' not in INDEX


def test_every_choice_rests_on_a_registry_court_and_builds_a_forum():
    assert set(FORUM_CHOICE_COURTS) == set(ForumChoice)
    for choice in ForumChoice:
        assert FORUM_CHOICE_COURTS[choice] in get_courts()
        assert isinstance(forum_from_choice(choice), Forum)


def test_choice_to_forum_mapping_is_exact():
    assert forum_from_choice(ForumChoice.FED_FLSD) == FLSD
    assert forum_from_choice(ForumChoice.FED_CA11) == CA11
    assert forum_from_choice(ForumChoice.FL_DCA_6) == Forum(
        system=CourtSystem.FLORIDA, level=CourtLevel.APPELLATE, fl_district=6
    )
    assert forum_from_choice(ForumChoice.FL_TRIAL_DCA_2) == Forum(
        system=CourtSystem.FLORIDA, level=CourtLevel.TRIAL, fl_district=2
    )
    assert forum_from_choice(ForumChoice.FL_SUPREME).level is CourtLevel.SUPREME


def test_the_planner_builds_the_forum_from_the_selection_and_marks_it_user_selected():
    provider = FakeProvider([ISSUE_PLAN])  # the model guessed a federal appellate forum
    issue = IssueExtractor(provider).extract(SITUATION, forum=ForumChoice.FL_DCA_4)
    assert issue.forum == forum_from_choice(ForumChoice.FL_DCA_4)  # the user's choice wins
    assert issue.forum_provenance is USER
    assert "<declared_forum>FL_DCA_4</declared_forum>" in provider.calls[0].user


def test_no_selection_leaves_the_model_guess_marked_inferred():
    issue = IssueExtractor(FakeProvider([ISSUE_PLAN])).extract(SITUATION)
    assert issue.forum_provenance is MODEL


def test_a_request_rejects_a_non_choice_forum():
    with pytest.raises(ValueError):
        ResearchRequest(SITUATION, forum="FL_DCA_4")  # type: ignore[arg-type]  # a str is not a choice
    assert ResearchRequest(SITUATION).forum is None  # optional


# -- API: optional, validated, no free text -------------------------------------------------------


@pytest.fixture
def api(tmp_path):
    world = build(tmp_path)
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    agent = FakeAgent(response)
    _, client = make_app(tmp_path, world, agent)
    yield client, agent
    world.store.close()


def test_api_accepts_a_known_forum_and_passes_it_on(api):
    client, agent = api
    r = client.post("/research", json={"situation": SITUATION, "forum": "FED_CA11"})
    assert r.status_code == 200
    assert agent.calls[0].forum is ForumChoice.FED_CA11


@pytest.mark.parametrize("body", [{}, {"forum": None}])
def test_api_forum_is_optional(api, body):
    client, agent = api
    r = client.post("/research", json={"situation": SITUATION, **body})
    assert r.status_code == 200
    assert agent.calls[0].forum is None


@pytest.mark.parametrize(
    "bad",
    [
        "Eleventh Circuit",
        "FL_DCA_7",
        "fed_ca11",
        "",
        "OTHER",
        "scotus",
        "FL_DCA_1; DROP",
        7,
        ["FED_CA11"],
    ],
)
def test_api_rejects_an_unknown_or_free_text_forum_with_a_422(api, bad):
    client, agent = api
    r = client.post("/research", json={"situation": SITUATION, "forum": bad})
    assert r.status_code == 422
    assert r.headers["content-type"].startswith("application/problem+json")
    assert r.json()["fields"] == ["forum"]
    assert "Eleventh" not in r.text and "DROP" not in r.text  # the value is never echoed
    assert agent.calls == []


def test_the_request_body_model_is_closed_over_the_choices():
    assert {c.value for c in ForumChoice} == {
        c.value for c in ResearchBody.model_fields["forum"].annotation.__args__[0]
    }
    with pytest.raises(ValidationError):
        ResearchBody(situation="x", forum="free text")  # type: ignore[arg-type]


def test_compare_route_takes_the_same_optional_validated_forum(tmp_path):
    class Comparer:
        def __init__(self) -> None:
            self.calls: list[ResearchRequest] = []

        def run(self, request):
            self.calls.append(request)
            raise RuntimeError("stop here")

    world = build(tmp_path)
    comparer = Comparer()
    app = create_app(
        make_settings(tmp_path, enable_compare=True),
        deps=ApiDeps(
            agent=FakeAgent(None),
            corpus=world.store,
            budget=ApiBudget(tmp_path / "b.sqlite3", ApiLimits()),
            comparer=comparer,
        ),
    )
    client = TestClient(app, raise_server_exceptions=False)
    client.post("/compare", json={"situation": SITUATION, "forum": "FED_FLSD"})
    assert comparer.calls[0].forum is ForumChoice.FED_FLSD
    r = client.post("/compare", json={"situation": SITUATION, "forum": "the 11th Cir"})
    assert r.status_code == 422 and len(comparer.calls) == 1
    world.store.close()


# -- verifier backstop ---------------------------------------------------------------------------


def _ranked_with(status, basis, *, court="ca11", conditions=()):
    """A RankedCase from the real reranker, then given the assessment under test."""
    from verify_helpers import world as verify_world

    w = verify_world()
    from casescout.analysis.quotes import verify_span
    from ingest_helpers import make_chunk

    opinion = w.opinion_a
    chunk = make_chunk(opinion.opinion_id, opinion.cluster_id, 0, opinion.text, 0)
    quote = "We hold that an officer who uses deadly force against an unarmed and compliant suspect"
    span = verify_span(w.case_a.cluster_id, chunk, opinion, quote)
    assert span is not None
    case = w.case_a.model_copy(
        update={"court_id": court, "precedential_status": PrecedentialStatus.PUBLISHED}
    )
    stance = StanceResult(
        cluster_id=case.cluster_id,
        stance=Stance.SUPPORTS_USER,
        relevance=0.8,
        passage=span,
        rationale="x",
        confidence=0.9,
    )
    [rc] = rerank(
        [RerankCandidate(case, stance, GoodLawSignal(status=GoodLawStatus.UNKNOWN), 0.5)],
        stance_issue(),
    )
    binding = BindingAssessment(status=status, basis=basis, conditions=list(conditions))
    rc = rc.model_copy(
        update={
            "binding": binding,
            "authority_note": authority_note(binding, GoodLawStatus.UNKNOWN),
        }
    )
    store = FakeStore(cases={case.cluster_id: case}, opinions={opinion.opinion_id: opinion})
    return rc, store


def _decide(rc, store, *, forum_confirmed):
    draft = Draft(issue=summary(), supporting=[rc])
    evidence = gather(draft, store, None).model_copy(update={"forum_confirmed": forum_confirmed})
    return decide(draft, evidence)


@pytest.mark.parametrize(
    "status",
    [BindingStatus.BINDING, BindingStatus.PRESUMPTIVELY_FOLLOWED, BindingStatus.PERSUASIVE],
)
def test_verifier_downgrades_a_status_produced_without_a_confirmed_forum(status):
    rc, store = _ranked_with(status, BasisCode.CIRCUIT_PRIOR_PANEL)
    verified, report = _decide(rc, store, forum_confirmed=False)
    [shown] = verified.supporting
    assert (shown.binding.status, shown.binding.basis) == (
        BindingStatus.UNDETERMINED,
        BasisCode.FORUM_NOT_CONFIRMED,
    )
    assert shown.binding.conditions == []
    assert BASIS_TEMPLATES[BasisCode.FORUM_NOT_CONFIRMED] in shown.authority_note  # regenerated
    assert "Binding authority in your forum" not in shown.authority_note
    corrected = [r for r in report.records if r.action is Action.CORRECTED]
    assert [r.reason for r in corrected] == [Reason.FORUM_NOT_CONFIRMED]


def test_verifier_leaves_the_status_alone_when_the_forum_is_confirmed():
    rc, store = _ranked_with(BindingStatus.BINDING, BasisCode.CIRCUIT_PRIOR_PANEL)
    verified, report = _decide(rc, store, forum_confirmed=True)
    assert verified.supporting[0].binding.status is BindingStatus.BINDING
    assert not [r for r in report.records if r.reason is Reason.FORUM_NOT_CONFIRMED]


def test_verifier_defaults_to_unconfirmed():
    from casescout.analysis.verify import VerificationEvidence

    assert VerificationEvidence().forum_confirmed is False


SFQ = BasisCode.SCOTUS_FEDERAL_QUESTION


def _shown_binding(rc, store):
    verified, report = _decide(rc, store, forum_confirmed=False)
    [shown] = verified.supporting
    return shown, report


def _assert_canonical(shown):
    assert shown.binding == BindingAssessment(
        status=BindingStatus.UNDETERMINED, basis=BasisCode.FORUM_NOT_CONFIRMED, conditions=[]
    )
    assert "Binding authority in your forum" not in shown.authority_note
    assert "Binding absent" not in shown.authority_note and "Subject to" not in shown.authority_note


@pytest.mark.parametrize("status", [BindingStatus.BINDING, BindingStatus.PRESUMPTIVELY_FOLLOWED])
def test_verifier_has_no_scotus_exception_published(status):
    rc, store = _ranked_with(status, SFQ, court="scotus")
    shown, _ = _shown_binding(rc, store)
    _assert_canonical(shown)


def test_verifier_downgrades_unpublished_scotus():
    rc, store = _ranked_with(BindingStatus.BINDING, SFQ, court="scotus")
    cid = rc.case.cluster_id
    unpub = rc.case.model_copy(update={"precedential_status": PrecedentialStatus.UNPUBLISHED})
    store.cases[cid] = unpub
    rc = rc.model_copy(update={"case": unpub})
    shown, _ = _shown_binding(rc, store)
    _assert_canonical(shown)


def test_verifier_downgrades_a_conditions_bearing_scotus_case():
    rc, store = _ranked_with(
        BindingStatus.BINDING, SFQ, court="scotus", conditions=[ConditionCode.SUBJECT_TO_SCOTUS]
    )
    shown, _ = _shown_binding(rc, store)
    _assert_canonical(shown)


def test_verifier_downgrades_a_scotus_case_with_a_non_scotus_basis():
    rc, store = _ranked_with(BindingStatus.BINDING, BasisCode.CIRCUIT_PRIOR_PANEL, court="scotus")
    shown, _ = _shown_binding(rc, store)
    _assert_canonical(shown)


def test_verifier_does_not_let_a_non_scotus_case_borrow_the_scotus_basis():
    rc, store = _ranked_with(BindingStatus.BINDING, SFQ, court="ca11")
    shown, _ = _shown_binding(rc, store)
    _assert_canonical(shown)


@pytest.mark.parametrize(
    ("status", "basis", "conditions"),
    [
        (
            BindingStatus.BINDING,
            BasisCode.CIRCUIT_PRIOR_PANEL,
            [ConditionCode.ABSENT_INTERVENING_STATE_AUTHORITY],
        ),
        (
            BindingStatus.PRESUMPTIVELY_FOLLOWED,
            BasisCode.ERIE_STATE_AUTHORITY,
            [ConditionCode.ABSENT_CONTRARY_STATE_HIGH_COURT_INDICATION],
        ),
        (BindingStatus.PERSUASIVE, BasisCode.SISTER_DCA, []),
        # already UNDETERMINED, but with another basis and conditions that must not render
        (
            BindingStatus.UNDETERMINED,
            BasisCode.OTHER_OR_UNKNOWN_DISTRICT_DCA,
            [ConditionCode.INTER_DISTRICT_CONFLICT_UNCHECKED, ConditionCode.SUBJECT_TO_SCOTUS],
        ),
        (BindingStatus.UNDETERMINED, BasisCode.INSUFFICIENT_INPUT, []),
    ],
)
def test_unconfirmed_forum_normalizes_the_whole_assessment_and_strips_conditions(
    status, basis, conditions
):
    rc, store = _ranked_with(status, basis, conditions=conditions)
    shown, report = _shown_binding(rc, store)
    _assert_canonical(shown)
    corrected = [r.reason for r in report.records if r.action is Action.CORRECTED]
    assert Reason.FORUM_NOT_CONFIRMED in corrected


def test_a_canonical_undetermined_draft_is_left_alone_and_not_recorded():
    rc, store = _ranked_with(BindingStatus.UNDETERMINED, BasisCode.FORUM_NOT_CONFIRMED)
    shown, report = _shown_binding(rc, store)
    _assert_canonical(shown)
    assert not [r for r in report.records if r.reason is Reason.FORUM_NOT_CONFIRMED]


def test_a_stale_draft_cannot_survive_a_store_correction():
    """The draft says a published SCOTUS case; the STORE says an unpublished circuit case. What is
    serialized is the store's case, and no forum-dependent status can ride along with it."""
    rc, store = _ranked_with(BindingStatus.BINDING, SFQ, court="scotus")
    cid = rc.case.cluster_id
    store.cases[cid] = rc.case.model_copy(
        update={"court_id": "ca11", "precedential_status": PrecedentialStatus.UNPUBLISHED}
    )
    shown, report = _shown_binding(rc, store)
    assert shown.case.court_id == "ca11"  # rebuilt from the store
    assert shown.case.precedential_status is PrecedentialStatus.UNPUBLISHED
    _assert_canonical(shown)
    assert Reason.METADATA_MISMATCH in [r.reason for r in report.records]


def test_a_stale_draft_gets_no_exception_from_the_store_either():
    """Draft says unpublished ca11; the store says a published SCOTUS case: still no status."""
    rc, store = _ranked_with(BindingStatus.PERSUASIVE, BasisCode.NOT_BINDING_COURT, court="ca11")
    cid = rc.case.cluster_id
    store.cases[cid] = rc.case.model_copy(
        update={"court_id": "scotus", "precedential_status": PrecedentialStatus.PUBLISHED}
    )
    shown, _ = _shown_binding(rc, store)
    assert shown.case.court_id == "scotus"
    _assert_canonical(shown)


def test_a_confirmed_forum_keeps_scotus_binding_through_the_verifier():
    rc, store = _ranked_with(BindingStatus.BINDING, SFQ, court="scotus")
    verified, _ = _decide(rc, store, forum_confirmed=True)
    assert verified.supporting[0].binding.status is BindingStatus.BINDING


# -- 4. self-check -------------------------------------------------------------------------------


def _weak_lists():
    from test_agent_units import rc as unit_rc
    from test_agent_units import stance_result

    sup = [
        unit_rc(1, status=BindingStatus.UNDETERMINED),
        unit_rc(2, status=BindingStatus.UNDETERMINED),
    ]
    opp = [
        unit_rc(3, Stance.SUPPORTS_OPPONENT, BindingStatus.UNDETERMINED),
        unit_rc(4, Stance.SUPPORTS_OPPONENT, BindingStatus.UNDETERMINED),
    ]
    return sup, opp, {c: stance_result(c) for c in (1, 2, 3, 4)}


def test_selfcheck_skips_no_binding_top5_when_the_forum_is_unconfirmed_and_keeps_the_rest():
    sup, opp, stances = _weak_lists()
    kw = {"stances": stances, "attempted": 4, "dropped": 0}
    assert failed_criteria(sup, opp, forum_confirmed=True, **kw) == [Criterion.NO_BINDING_TOP5]
    assert failed_criteria(sup, opp, forum_confirmed=False, **kw) == []
    # the other criteria still apply when the forum is unconfirmed
    assert failed_criteria(sup[:1], opp, forum_confirmed=False, **kw) == [Criterion.FEW_VERIFIED]
    assert failed_criteria(
        sup, opp, forum_confirmed=False, stances=stances, attempted=5, dropped=3
    ) == [Criterion.HIGH_DROP_RATE]
    low = {c: s.model_copy(update={"relevance": 0.1}) for c, s in stances.items()}
    assert failed_criteria(
        sup, opp, forum_confirmed=False, stances=low, attempted=4, dropped=0
    ) == [Criterion.LOW_RELEVANCE]


def _all_ca11(monkeypatch):
    monkeypatch.setattr(agent_helpers, "COURTS", dict.fromkeys(range(1, 6), "ca11"))


def _run_detailed(world, request):
    return world.agent.run_detailed(request)


def test_a_forum_less_request_does_not_burn_iterations_and_shows_no_binding(tmp_path, monkeypatch):
    _all_ca11(monkeypatch)  # every case is a published 11th Cir. case: binding only IF forum known
    world = build(tmp_path)
    run = _run_detailed(world, ResearchRequest(SITUATION, "PLAINTIFF"))
    response = run.response
    assert sum(1 for e in run.trace if e.step == "plan") == 1  # not 3
    assert NOTICE_TEMPLATES[NoticeCode.ITERATIONS_EXHAUSTED] not in response.notices
    assert NOTICE_TEMPLATES[NoticeCode.FORUM_UNCONFIRMED] in response.notices
    shown = [*response.supporting, *response.opposing]
    assert shown
    for item in shown:
        assert item.binding.status is BindingStatus.UNDETERMINED
        assert item.binding.basis is BasisCode.FORUM_NOT_CONFIRMED
    assert response.issue.forum_provenance is MODEL
    world.store.close()


def test_a_selected_forum_still_chases_binding_and_shows_it(tmp_path, monkeypatch):
    _all_ca11(monkeypatch)
    world = build(tmp_path)
    run = _run_detailed(world, ResearchRequest(SITUATION, "PLAINTIFF", ForumChoice.FED_CA11))
    response = run.response
    assert sum(1 for e in run.trace if e.step == "plan") == 1  # binding found first time: passes
    assert NOTICE_TEMPLATES[NoticeCode.FORUM_UNCONFIRMED] not in response.notices
    assert response.issue.forum_provenance is USER
    assert response.issue.forum.federal_circuit == "ca11"
    assert all(
        i.binding.status is BindingStatus.BINDING
        for i in [*response.supporting, *response.opposing]
    )
    world.store.close()


def test_a_selected_forum_with_no_binding_case_still_retries_to_the_cap(tmp_path, monkeypatch):
    """Control for the skip: with a CONFIRMED forum the criterion applies and retries run."""
    _all_ca11(monkeypatch)
    world = build(tmp_path, limits=BudgetLimits(max_iterations=3))
    run = _run_detailed(world, ResearchRequest(SITUATION, "PLAINTIFF", ForumChoice.FL_SUPREME))
    assert sum(1 for e in run.trace if e.step == "plan") == 3
    assert NOTICE_TEMPLATES[NoticeCode.ITERATIONS_EXHAUSTED] in run.response.notices
    world.store.close()


def _shown(response):
    return [*response.supporting, *response.opposing]


@pytest.mark.parametrize("law_type", ["FEDERAL", "FLORIDA", "MIXED", "UNKNOWN"])
def test_end_to_end_no_case_shows_a_status_without_a_forum_not_even_scotus(tmp_path, law_type):
    """Default world: clusters 1 and 4 are published scotus cases. No forum selected, so nothing
    (the planner's law_type included) can make any case show a forum-dependent status."""
    plan = {**ISSUE_PLAN, "law_type": law_type}
    world = build(tmp_path, provider=FakeProvider(responder=scripted_responder(plan=plan)))
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    courts = {i.case.court_id for i in _shown(response)}
    assert "scotus" in courts and "ca11" in courts
    for item in _shown(response):
        assert item.binding.status is BindingStatus.UNDETERMINED, item.case.court_id
        assert item.binding.basis is BasisCode.FORUM_NOT_CONFIRMED
        assert item.binding.conditions == []
    assert NOTICE_TEMPLATES[NoticeCode.FORUM_UNCONFIRMED] in response.notices
    world.store.close()


def test_end_to_end_unpublished_scotus_and_a_non_scotus_basis_are_also_undetermined(tmp_path):
    world = build(tmp_path)
    for cluster_id in (1, 4):  # the scotus clusters
        case = world.store.get_case(cluster_id)
        world.store.upsert_case(
            case.model_copy(update={"precedential_status": PrecedentialStatus.UNPUBLISHED})
        )
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    assert any(i.case.court_id == "scotus" for i in _shown(response))
    assert all(i.binding.status is BindingStatus.UNDETERMINED for i in _shown(response))
    world.store.close()


def test_end_to_end_a_selected_forum_still_binds_scotus_on_a_federal_question(tmp_path):
    world = build(tmp_path)
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF", ForumChoice.FED_CA11))
    scotus = [i.binding for i in _shown(response) if i.case.court_id == "scotus"]
    assert scotus and all(b.status is BindingStatus.BINDING for b in scotus)
    assert all(b.basis is BasisCode.SCOTUS_FEDERAL_QUESTION for b in scotus)
    world.store.close()


def test_the_notice_is_a_fixed_template_not_free_text(tmp_path):
    world = build(tmp_path)
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    assert all(n in NOTICE_TEMPLATES.values() for n in response.notices)
    world.store.close()


# -- web form ------------------------------------------------------------------------------------

from casescout.api.static import STATIC_DIR  # noqa: E402

INDEX = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
JS = (STATIC_DIR / "app.js").read_text(encoding="utf-8")


def test_the_dropdown_is_present_optional_unnamed_and_closed_over_the_choices():
    select = re.search(r'<select id="forum"([^>]*)>(.*?)</select>', INDEX, re.S)
    assert select, "no forum <select>"
    attrs, inner = select.groups()
    assert "required" not in attrs and "name=" not in attrs  # optional; no native-submit leak
    options = re.findall(r'<option value="([^"]*)"( selected)?', inner)
    values = [v for v, _ in options]
    assert values[0] == "" and options[0][1]  # "Not specified" is the default
    assert sorted(v for v in values if v) == sorted(c.value for c in ForumChoice)
    assert re.search(r'<label for="forum">', INDEX)
    assert "6th District Court of Appeal (created 2023)" in INDEX


def test_the_script_sends_the_selection_or_null_and_labels_provenance():
    assert 'document.getElementById("forum").value || null' in JS
    assert "forum: forum" in JS
    assert "(you selected)" in JS and "(not confirmed)" in JS
    assert "forum_provenance" in JS
