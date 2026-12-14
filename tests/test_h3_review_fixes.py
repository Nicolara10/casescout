"""Step 18d review fixes (audit H3 re-audit): one failing-without-it test per finding.

1. nested citations are local-only on EVERY path (no lookup/fetch from anything displayed)
2. a labelled plurality can never SAY it binds (conditions stripped, even when already UNDETERMINED)
3. a nested link is the reporter token only, offsets are code points end to end, ambiguity is kept
4. a framing re-ask that comes back NEUTRAL never makes the case vanish
5. a plurality is not good-law treatment evidence
6. the nested note is a blanket caveat; context and Id./supra are marked; the cap is caveated
7. the no-free-text walk covers opposing, computed and patterned leaves, and adoption language
8. the framing window runs through the sentence; the re-ask policy is documented
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import typing
from datetime import date
from pathlib import Path

import pytest

import agent_helpers
from agent_helpers import SITUATION, TERM, build, cluster_of_chunk, scripted_responder
from casescout.agent import ResearchRequest
from casescout.analysis.evidence import gather, resolve_nested
from casescout.analysis.excerpt import (
    MAX_NESTED,
    build_excerpt,
    nested_authorities,
    nested_mentions,
    surrounding,
)
from casescout.analysis.framing import REASK_CUES, framing_cues
from casescout.analysis.rerank import RerankCandidate, rerank
from casescout.analysis.stance import StanceClassifier
from casescout.analysis.verify import Action, Reason, decide
from casescout.api.static import STATIC_DIR
from casescout.domain import (
    NOTICE_TEMPLATES,
    BasisCode,
    BindingAssessment,
    BindingStatus,
    ConditionCode,
    CourtLevel,
    CourtSystem,
    Forum,
    ForumProvenance,
    FramingCue,
    GoodLawSignal,
    GoodLawStatus,
    Issue,
    LawType,
    NestedPart,
    NestedStatus,
    ResearchResponse,
    SourceSpan,
    Stance,
    StanceResult,
    UserSide,
    WritingRole,
)
from casescout.domain.normalize import normalize_opinion_text
from casescout.domain.results import ModelAssessment, plurality_binding
from casescout.domain.templates import (
    CONDITION_TEMPLATES,
    EXCERPT_TEMPLATE,
    NESTED_TEMPLATE,
    excerpt_label,
)
from casescout.graph import GoodLawChecker
from casescout.ingest.attribution import attributable_spans
from casescout.llm import FakeProvider
from casescout.store import MetadataStore
from ingest_helpers import make_case, make_chunk, make_opinion, verified
from stance_helpers import issue
from test_agent_loop import provenance_violations
from verify_helpers import FakeStore, draft, ranked, rc_copy

REJECTED = (
    "an officer who uses excessive force during the arrest is not entitled to qualified immunity"
)
CLEAN = "Our precedent plainly holds that excessive force against a compliant suspect defeats qualified immunity."
UNSTORED = "999 F.3d 1234"  # the key the default fake Citation Lookup would confirm and fetch
ORIGINAL = agent_helpers.opinion_text


def card(response, cluster_id):
    return next(
        r for r in (*response.supporting, *response.opposing) if r.case.cluster_id == cluster_id
    )


def with_text(monkeypatch, cluster_1_text: str) -> None:
    monkeypatch.setattr(
        agent_helpers,
        "opinion_text",
        lambda cid: normalize_opinion_text(cluster_1_text) if cid == 1 else ORIGINAL(cid),
    )


def nested_by_text(shown, part=NestedPart.EXCERPT):
    texts = {
        NestedPart.BEFORE: (
            shown.excerpt.context_before.text if shown.excerpt.context_before else ""
        ),
        NestedPart.EXCERPT: shown.excerpt.span.text,
        NestedPart.AFTER: shown.excerpt.context_after.text if shown.excerpt.context_after else "",
    }
    text = texts[part]
    return {text[n.start : n.end]: n for n in shown.excerpt.nested if n.part is part}


# == 1. nested citations are local-only on EVERY path ============================================

SHOWN_CITE_QUOTE = f"as we explained in Smith v. Jones, {UNSTORED}, the officer is not entitled to qualified immunity"


def test_a_citation_shown_in_an_excerpt_is_never_sent_to_lookup_or_fetched(tmp_path, monkeypatch):
    with_text(monkeypatch, f"{SHOWN_CITE_QUOTE}.\n\nPER CURIAM. {TERM}.")
    provider = FakeProvider(responder=scripted_responder(quotes={1: SHOWN_CITE_QUOTE}))
    world = build(tmp_path, provider=provider)  # lookup AND fetch wired and enabled
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    assert world.lookup.calls == [] and world.fetcher.calls == []  # nothing went outbound
    shown = card(response, 1)
    assert nested_by_text(shown)[UNSTORED].status is NestedStatus.NOT_CHECKED
    assert 77 not in {c.cluster_id for c in response.unclassified_candidates}


def test_a_citation_in_the_displayed_context_is_not_sent_either(tmp_path, monkeypatch):
    # the cite sits in the sentence BEFORE the excerpt: displayed greyed context, still local-only
    text = f"See Smith v. Jones, {UNSTORED}. We hold that {REJECTED}, and so we affirm."
    with_text(monkeypatch, f"{text}\n\nPER CURIAM. {TERM}.")
    provider = FakeProvider(responder=scripted_responder(quotes={1: REJECTED}))
    world = build(tmp_path, provider=provider)
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    assert world.lookup.calls == [] and world.fetcher.calls == []
    shown = card(response, 1)
    assert nested_by_text(shown, NestedPart.BEFORE)[UNSTORED].status is NestedStatus.NOT_CHECKED


def test_elsewhere_in_the_opinion_may_seed_lookup_but_the_shown_status_stays_not_checked(
    tmp_path, monkeypatch
):
    # the same cite ALSO appears outside the excerpt: the lookup feature may use that, but the case
    # it fetches must not turn the SHOWN citation into a link (status is the pre-fetch local store)
    text = f"{SHOWN_CITE_QUOTE}.\n\nPER CURIAM. {TERM}.\n\nSee also Smith v. Jones, {UNSTORED} (11th Cir. 2000)."
    with_text(monkeypatch, text)
    provider = FakeProvider(responder=scripted_responder(quotes={1: SHOWN_CITE_QUOTE}))
    world = build(tmp_path, provider=provider)
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    assert len(world.lookup.calls) == 1 and world.fetcher.calls  # the feature still works
    assert world.store.get_case(77) is not None  # ...and the case really is stored now
    shown = card(response, 1)
    assert nested_by_text(shown)[UNSTORED].status is NestedStatus.NOT_CHECKED
    assert nested_by_text(shown)[UNSTORED].cluster_id is None


def test_gather_can_be_handed_a_pre_fetch_resolution():
    text = f"{SHOWN_CITE_QUOTE}."
    opinion, span = excerpt_of(text, SHOWN_CITE_QUOTE)
    case = make_case(1, opinion_ids=[10])
    later = make_case(77, citations=[verified("999", "F.3d", "1234", 77)])
    store = FakeStore(cases={1: case, 77: later}, opinions={10: opinion})
    d = draft(supporting=[ranked(case, span)])
    before = resolve_nested(d, FakeStore(cases={1: case}, opinions={10: opinion}))
    assert before.clusters == {}
    assert gather(d, store, None, nested=before).nested_clusters == {}  # not the later store
    assert gather(d, store, None).nested_clusters == {"999|F.3d|1234": 77}  # the default re-reads


# == 2. a plurality never SAYS it binds ==========================================================


def trial_issue() -> Issue:
    return Issue(
        law_type=LawType.FLORIDA,
        forum=Forum(system=CourtSystem.FLORIDA, level=CourtLevel.TRIAL, fl_district=3),
        user_side=UserSide.PLAINTIFF,
        forum_provenance=ForumProvenance.USER_SELECTED,
    )


@pytest.mark.parametrize("status", list(BindingStatus))
@pytest.mark.parametrize("basis", list(BasisCode))
@pytest.mark.parametrize(
    "conditions", [[], [ConditionCode.INTER_DISTRICT_CONFLICT_UNCHECKED], list(ConditionCode)]
)
def test_a_plurality_assessment_never_carries_conditions_or_a_binding_status(
    status, basis, conditions
):
    out = plurality_binding(BindingAssessment(status=status, basis=basis, conditions=conditions))
    assert out.conditions == []  # nothing like "Binds absent an inter-district conflict"
    if basis is BasisCode.FORUM_NOT_CONFIRMED and not conditions:
        assert out == BindingAssessment(status=status, basis=basis)  # no court selected: kept
    else:
        assert (out.status, out.basis) == (BindingStatus.UNDETERMINED, BasisCode.PLURALITY_OPINION)


def other_dca_plurality_candidate():
    case = make_case(1, court_id="fladistctapp", fl_district=2, date_filed=date(2020, 1, 1))
    span = SourceSpan(cluster_id=1, opinion_id=10, start=0, end=4, text="abcd")
    stance = StanceResult(
        cluster_id=1,
        stance=Stance.SUPPORTS_USER,
        relevance=0.9,
        passage=span,
        rationale="",
        confidence=0.9,
        writing_role=WritingRole.PLURALITY,
    )
    return RerankCandidate(case, stance, GoodLawSignal(status=GoodLawStatus.UNKNOWN), 0.5)


def test_the_ranker_shows_no_binds_wording_for_an_other_dca_plurality_in_a_selected_trial_forum():
    from casescout.analysis.binding import assess

    # the table cell for a lead opinion really is the one that says "Binds absent ... conflict"
    lead = assess(other_dca_plurality_candidate().case, trial_issue())
    assert lead.status is BindingStatus.UNDETERMINED
    assert ConditionCode.INTER_DISTRICT_CONFLICT_UNCHECKED in lead.conditions
    [shown] = rerank([other_dca_plurality_candidate()], trial_issue())
    assert shown.binding.conditions == []
    assert shown.binding.basis is BasisCode.PLURALITY_OPINION  # even though already UNDETERMINED
    assert not any(t in shown.authority_note for t in CONDITION_TEMPLATES.values())
    assert not re.search(r"\bBinds\b|Binding authority|Binding absent", shown.authority_note)


def test_the_verifier_strips_binds_wording_from_a_plurality_that_is_already_undetermined():
    text = f"{CLEAN}"
    opinion, span = excerpt_of(text, CLEAN, "025plurality")
    case = make_case(1, court_id="fladistctapp", fl_district=2, opinion_ids=[10])
    pardo = BindingAssessment(
        status=BindingStatus.UNDETERMINED,
        basis=BasisCode.OTHER_OR_UNKNOWN_DISTRICT_DCA,
        conditions=[ConditionCode.INTER_DISTRICT_CONFLICT_UNCHECKED],
    )
    d = draft(supporting=[rc_copy(ranked(case, span), binding=pardo)])
    store = FakeStore(cases={1: case}, opinions={10: opinion})
    evidence = gather(d, store, None).model_copy(update={"forum_confirmed": True})
    verified_, report = decide(d, evidence)
    [shown] = verified_.supporting
    assert shown.binding.conditions == [] and shown.binding.basis is BasisCode.PLURALITY_OPINION
    assert CONDITION_TEMPLATES[ConditionCode.INTER_DISTRICT_CONFLICT_UNCHECKED] not in (
        shown.authority_note
    )
    assert any(r.reason is Reason.PLURALITY_BINDING for r in report.records)


# == 3. a nested link: code points, reporter token only, ambiguity ===============================


def excerpt_of(text: str, quote: str, type_: str = "020lead"):
    text = normalize_opinion_text(text)
    opinion = make_opinion(10, 1, text, type_, attributable_spans(type_, text))
    start = text.index(quote)
    span = SourceSpan(cluster_id=1, opinion_id=10, start=start, end=start + len(quote), text=quote)
    return opinion, span


def test_a_case_name_is_never_joined_to_the_citation_it_precedes():
    text = "See Doe v. Roe, 100 F.3d 200 (11th Cir. 2000)."
    found = nested_authorities(text, {"100|F.3d|200": 2})
    linked = [text[n.start : n.end] for n in found if n.status is NestedStatus.IN_CORPUS]
    assert linked == ["100 F.3d 200"]  # the reporter token ONLY: no caption can mislabel the link
    names = [text[n.start : n.end] for n in found if n.status is NestedStatus.NOT_CHECKED]
    assert names == ["Doe v. Roe"]  # the caption stays a separate, unchecked mention


def test_offsets_are_code_points_even_with_a_character_outside_the_bmp():
    text = "\U0001f600\U0001f600 see 100 F.3d 200."
    [found] = [n for n in nested_authorities(text, {"100|F.3d|200": 2})]
    assert text[found.start : found.end] == "100 F.3d 200"  # Python indices: code points
    assert len("\U0001f600".encode("utf-16-le")) // 2 == 2  # (a UTF-16 slice would be off by 2)
    assert found.start == 7  # (a UTF-16 slice would start at 9)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_page_slices_by_code_points_so_the_link_lands_on_the_right_text(tmp_path):
    from test_frontend_behavior import _issue_response, drive, excerpt
    from test_frontend_behavior import ranked as page_ranked

    text = "\U0001f600\U0001f600 see 100 F.3d 200 and Doe v. Roe."
    a = len("\U0001f600\U0001f600 see ")
    nested = {
        "part": "EXCERPT",
        "start": a,
        "end": a + len("100 F.3d 200"),
        "kind": "CITATION",
        "status": "IN_CORPUS",
        "cluster_id": 9,
    }
    item = page_ranked(5, excerpt=excerpt(text, nested=[nested]))
    body = {**_issue_response("USER_SELECTED"), "supporting": [item]}
    out = drive(tmp_path, [{"ok": True, "status": 200, "body": body}])
    found = [x for x in out["states"][0]["done"]["anchors"] if "nested-found" in x["cls"]]
    assert [(x["href"], x["text"]) for x in found] == [
        ("https://www.courtlistener.com/opinion/9/", "100 F.3d 200")
    ]
    shown = next(m for m in out["states"][0]["done"]["marked"] if "excerpt-text" in m["cls"])[
        "text"
    ]
    assert shown == text  # nothing duplicated, dropped or shifted


def test_a_link_is_labelled_with_the_reporter_token_not_a_neighbouring_caption(tmp_path):
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    from test_frontend_behavior import _issue_response, drive, excerpt
    from test_frontend_behavior import ranked as page_ranked

    text = "See Doe v. Roe, 100 F.3d 200."
    a = text.index("100")
    nested = [
        {"part": "EXCERPT", "start": 4, "end": 14, "kind": "CASE_NAME", "status": "NOT_CHECKED"},
        {
            "part": "EXCERPT",
            "start": a,
            "end": a + 12,
            "kind": "CITATION",
            "status": "IN_CORPUS",
            "cluster_id": 9,
        },
    ]
    item = page_ranked(5, excerpt=excerpt(text, nested=nested))
    out = drive(
        tmp_path,
        [
            {
                "ok": True,
                "status": 200,
                "body": {**_issue_response("USER_SELECTED"), "supporting": [item]},
            }
        ],
    )
    done = out["states"][0]["done"]
    [link] = [x for x in done["anchors"] if "nested-found" in x["cls"]]
    assert link["text"] == "100 F.3d 200" and "Doe" not in link["text"]
    assert [m["text"] for m in done["marked"] if "nested-unchecked" in m["cls"]] == ["Doe v. Roe"]


def test_an_ambiguous_key_is_not_a_miss_and_never_lets_another_key_win():
    # "B.R." names two editions: one key resolves uniquely, the other is shared by several cases
    text = "see 100 B.R. 200."
    resolved = {"100|B.R.|200": 5}
    [alone] = nested_authorities(text, resolved)
    assert alone.status is NestedStatus.IN_CORPUS and alone.cluster_id == 5
    [guarded] = nested_authorities(text, resolved, ambiguous=["100|Balt. C. Rep.|200"])
    assert guarded.status is NestedStatus.NOT_CHECKED and guarded.cluster_id is None


def test_the_store_tells_ambiguous_from_missing(tmp_path):
    with MetadataStore(tmp_path / "m.sqlite3") as store:
        for cid in (1, 2):
            store.upsert_case(make_case(cid, citations=[verified("100", "F.3d", "200", cid)]))
        store.upsert_case(make_case(3, citations=[verified("100", "F.3d", "300", 3)]))
        text = "See 100 F.3d 200 and 100 F.3d 300 and 100 F.3d 999."
        opinion, span = excerpt_of(text, text)
        store.upsert_case(make_case(9, opinion_ids=[10]))
        store.upsert_opinion(opinion)
        assert store.citation_clusters("100", "F.3d", "200") == [1, 2]  # ambiguous
        assert store.citation_clusters("100", "F.3d", "300") == [3]
        assert store.citation_clusters("100", "F.3d", "999") == []  # a miss
        assert store.cluster_by_citation("100", "F.3d", "200") is None  # (unchanged contract)
        case = make_case(9, opinion_ids=[10])
        got = resolve_nested(draft(supporting=[ranked(case, span)]), store)
        assert got.clusters == {"100|F.3d|300": 3} and got.ambiguous == ["100|F.3d|200"]


# == 4. a NEUTRAL re-ask never makes a case vanish ==============================================


def classifier_world(text: str):
    opinion = make_opinion(10, 1, normalize_opinion_text(text))
    return make_case(1, opinion_ids=[10]), opinion, [make_chunk(10, 1, 0, opinion.text)]


def answer(quote: str, stance: str = "SUPPORTS_USER") -> dict:
    return {
        "stance": stance,
        "relevance": 0.9,
        "confidence": 0.8,
        "chunk_id": "10:0",
        "quote": quote,
        "rationale": "x",
    }


def test_a_neutral_reask_keeps_the_first_directional_card_and_its_flag():
    case, opinion, chunks = classifier_world(f"We reject the argument that {REJECTED}.\n\n{CLEAN}")
    provider = FakeProvider([answer(REJECTED), answer(CLEAN, "NEUTRAL")])
    result = StanceClassifier(provider).classify(case, opinion, chunks, issue())
    assert len(provider.calls) == 2  # the re-ask happened...
    assert result.stance is Stance.SUPPORTS_USER  # ...and was NOT allowed to remove the case
    assert result.passage.text == REJECTED and result.framing == [FramingCue.REJECTION]


def test_a_directional_reask_still_wins():
    case, opinion, chunks = classifier_world(f"We reject the argument that {REJECTED}.\n\n{CLEAN}")
    provider = FakeProvider([answer(REJECTED), answer(CLEAN, "SUPPORTS_OPPONENT")])
    result = StanceClassifier(provider).classify(case, opinion, chunks, issue())
    assert result.stance is Stance.SUPPORTS_OPPONENT and result.passage.text == CLEAN


def test_end_to_end_a_neutral_reask_keeps_the_case_visible_with_its_excerpt(tmp_path, monkeypatch):
    with_text(
        monkeypatch, f"We reject the argument that {REJECTED}.\n\n{CLEAN}\n\nPER CURIAM. {TERM}."
    )

    def override(system, user, schema):
        if schema.__name__ == "StanceOutput" and "Reconsider" in user:
            cid = cluster_of_chunk(user)
            return {
                "stance": "NEUTRAL",
                "relevance": 0.4,
                "confidence": 0.5,
                "chunk_id": f"{cid * 10}:0",
                "quote": CLEAN,
                "rationale": "x",
            }
        return None

    provider = FakeProvider(responder=scripted_responder(quotes={1: REJECTED}, override=override))
    world = build(tmp_path, provider=provider)
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    shown = card(response, 1)  # still in a column, never silently moved to the unclassified list
    assert shown in response.supporting
    assert shown.excerpt.span.text == REJECTED and shown.excerpt.framing == [FramingCue.REJECTION]
    assert 1 not in {c.cluster_id for c in response.unclassified_candidates}


# == 5. a plurality is not good-law treatment evidence ===========================================

TARGET_CITE = "Smith v. Jones, 100 So.2d 200 (Fla. 1960)"


def treatment_store(store, citing_type: str):
    store.upsert_case(
        make_case(
            1,
            court_id="fladistctapp",
            name="Smith v. Jones",
            opinion_ids=[10],
            citations=[verified("100", "So. 2d", "200", 1)],
        )
    )
    store.upsert_opinion(make_opinion(10, 1, "The target opinion."))
    text = f"We hold that {TARGET_CITE}, is overruled to the extent it conflicts."
    store.upsert_case(make_case(2, court_id="fla", name="Citer v. X", opinion_ids=[20]))
    store.upsert_opinion(make_opinion(20, 2, normalize_opinion_text(text), citing_type, None))
    from casescout.store import Edge

    store.add_edges([Edge(20, 10)])
    return store.get_case(1)


def test_a_citing_lead_opinion_is_treatment_evidence(tmp_path):
    with MetadataStore(tmp_path / "m.sqlite3") as store:
        case = treatment_store(store, "020lead")
        signal = GoodLawChecker(store).check(case)
        assert signal.status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT and signal.evidence


def test_a_citing_plurality_supplies_no_treatment_evidence_and_cannot_lower_a_rank(tmp_path):
    with MetadataStore(tmp_path / "m.sqlite3") as store:
        case = treatment_store(store, "025plurality")
        signal = GoodLawChecker(store).check(case)
        assert signal.evidence == []  # no unlabelled SourceSpan from a plurality
        assert signal.status is not GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT
        assert signal.status is GoodLawStatus.UNKNOWN  # unscanned court-like text: said, not hidden


def test_the_verifier_rejects_a_forged_good_law_span_from_a_plurality():
    text = f"We hold that {TARGET_CITE}, is overruled to the extent it conflicts."
    plural, span = excerpt_of(text, text, "025plurality")
    lead_text = "The court below erred in every respect that matters to this case."
    lead = make_opinion(30, 3, normalize_opinion_text(lead_text), "020lead", None)
    lead_span = SourceSpan(cluster_id=3, opinion_id=30, start=0, end=len(lead.text), text=lead.text)
    target = make_case(3, opinion_ids=[30])
    citer = make_case(1, opinion_ids=[10])
    forged = GoodLawSignal(status=GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT, evidence=[span])
    rc = rc_copy(ranked(target, lead_span), good_law=forged)
    d = draft(supporting=[rc])
    store = FakeStore(cases={3: target, 1: citer}, opinions={30: lead, 10: plural})
    verified_, report = decide(d, gather(d, store, None))
    [shown] = verified_.supporting
    assert shown.good_law.evidence == [] and shown.good_law.status is GoodLawStatus.UNKNOWN
    assert any(r.reason is Reason.EVIDENCE_SPAN_UNVERIFIED for r in report.records)
    assert (
        report.summary.quotes_verified == 1
    )  # only the excerpt: the plurality span is not counted
    assert not any(r.action is Action.DROPPED and r.kind.name == "CASE" for r in report.records)


# == 6. the nested note is a blanket caveat ======================================================


def test_the_nested_note_never_claims_a_name_was_searched():
    assert "not found" not in NESTED_TEMPLATE.lower()
    assert "were not independently checked" in NESTED_TEMPLATE
    assert NESTED_TEMPLATE in excerpt_label(plurality=False, framing=[], has_nested=True)
    assert NESTED_TEMPLATE not in excerpt_label(plurality=False, framing=[], has_nested=False)


def test_citations_in_the_displayed_context_are_marked_too():
    text = (
        f"Earlier, 100 F.3d 200 settled it. We hold that {REJECTED}, and then Roe v. Wade controls."
    )
    opinion, span = excerpt_of(text, REJECTED)
    excerpt = build_excerpt(span, opinion, resolved={"100|F.3d|200": 2})
    before = [n for n in excerpt.nested if n.part is NestedPart.BEFORE]
    after = [n for n in excerpt.nested if n.part is NestedPart.AFTER]
    assert [excerpt.context_before.text[n.start : n.end] for n in before] == ["100 F.3d 200"]
    assert before[0].status is NestedStatus.IN_CORPUS
    assert [excerpt.context_after.text[n.start : n.end] for n in after] == ["Roe v. Wade"]
    assert (
        NESTED_TEMPLATE in excerpt.label
    )  # the caveat covers context mentions with no excerpt ones


def test_id_and_supra_are_marked_not_checked_and_never_linked():
    text = "Id. at 5; see also Smith, supra, at 7."
    found = nested_authorities(text, {})
    assert {text[n.start : n.end] for n in found} >= {"Id. at 5"}
    assert all(n.status is NestedStatus.NOT_CHECKED and n.cluster_id is None for n in found)
    assert len(found) >= 2


def test_the_mention_cap_is_kept_and_the_blanket_caveat_still_covers_the_rest():
    text = " ".join(f"See {100 + i} F.3d {200 + i}." for i in range(MAX_NESTED + 8))
    assert len(nested_mentions(text)) == MAX_NESTED
    opinion, span = excerpt_of(text[:590], text[:590])
    excerpt = build_excerpt(span, opinion)
    assert excerpt.nested and NESTED_TEMPLATE in excerpt.label


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_page_marks_context_citations_and_shows_the_blanket_caveat(tmp_path):
    from test_frontend_behavior import _issue_response, drive, excerpt
    from test_frontend_behavior import ranked as page_ranked

    item = page_ranked(5, excerpt=excerpt("an excerpt with no citation of its own here at all."))
    item["excerpt"]["context_before"] = {"text": "Earlier see 100 F.3d 200 here. "}
    item["excerpt"]["nested"] = [
        {"part": "BEFORE", "start": 12, "end": 24, "kind": "CITATION", "status": "NOT_CHECKED"}
    ]
    body = {**_issue_response("USER_SELECTED"), "supporting": [item]}
    out = drive(tmp_path, [{"ok": True, "status": 200, "body": body}])
    done = out["states"][0]["done"]
    [mark] = [m for m in done["marked"] if "nested-unchecked" in m["cls"]]
    assert mark["text"] == "100 F.3d 200"
    assert "were not independently checked" in done["resultsText"]  # the blanket caveat


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_page_never_lists_conditions_for_a_plurality(tmp_path):
    from test_frontend_behavior import _issue_response, drive, excerpt
    from test_frontend_behavior import ranked as page_ranked

    item = page_ranked(
        5, excerpt=excerpt("a plurality wrote this long enough text here", role="PLURALITY")
    )
    item["binding"] = {
        "status": "UNDETERMINED",
        "basis": "OTHER_OR_UNKNOWN_DISTRICT_DCA",
        "conditions": ["INTER_DISTRICT_CONFLICT_UNCHECKED"],
    }
    body = {**_issue_response("USER_SELECTED"), "supporting": [item]}
    out = drive(tmp_path, [{"ok": True, "status": 200, "body": body}])
    assert "Binds absent" not in out["states"][0]["done"]["resultsText"]


# == 7. the no-free-text walk is not just a word registry ========================================


def leaf_paths(model, prefix="") -> set[str]:
    """EVERY path that can hold a string, including pattern-constrained, Literal and computed ones
    (the older walk skipped those)."""
    found: set[str] = set()
    fields = {**model.model_fields, **model.model_computed_fields}
    for name, info in fields.items():
        stack = [getattr(info, "annotation", None) or getattr(info, "return_type", None)]
        while stack:
            ann = stack.pop()
            origin = typing.get_origin(ann)
            if origin is typing.Annotated:
                stack.append(typing.get_args(ann)[0])
            elif origin is typing.Literal:
                if any(isinstance(a, str) for a in typing.get_args(ann)):
                    found.add(f"{prefix}{name}")
            elif origin in (typing.Union, __import__("types").UnionType, list, tuple, dict):
                stack.extend(typing.get_args(ann))
            elif ann is str:
                found.add(f"{prefix}{name}")
            elif isinstance(ann, type) and issubclass(ann, __import__("enum").Enum):
                if issubclass(ann, str):
                    found.add(f"{prefix}{name}")
            elif isinstance(ann, type) and hasattr(ann, "model_fields"):
                found |= leaf_paths(ann, f"{prefix}{name}.")
    return found


RANKED_LEAVES = {
    "case.case_name",
    "case.court_id",
    "case.url",
    "case.precedential_status",
    "case.citations.volume",
    "case.citations.reporter",
    "case.citations.page",
    "case.citations.status",
    "excerpt.span.text",
    "excerpt.role",
    "excerpt.writing_basis",
    "excerpt.context_before.text",
    "excerpt.context_after.text",
    "excerpt.framing",
    "excerpt.nested.part",
    "excerpt.nested.kind",
    "excerpt.nested.status",
    "excerpt.label",
    "assessment.stance",
    "assessment.note",
    "assessment.method",
    "binding.status",
    "binding.basis",
    "binding.conditions",
    "good_law.status",
    "good_law.evidence.text",
    "good_law.method",
    "good_law.caution",
    "authority_note",
    "score_breakdown",  # closed-enum KEYS (ScoreComponent), numbers as values
}


def test_the_walk_covers_the_opposing_list_computed_url_and_patterned_leaves():
    paths = leaf_paths(ResearchResponse)
    for side in ("supporting", "opposing"):  # NOT canonicalized away: both lists are checked
        assert {f"{side}.{p}" for p in RANKED_LEAVES} <= paths, side
    assert "request_id" in paths  # pattern-constrained
    assert "issue.area_terms" in paths  # term-id pattern
    assert "issue.user_input_echo" in paths and "disclaimer" in paths  # Literal
    assert "supporting.case.url" in paths  # a computed field
    unaccounted = {
        p
        for p in paths
        if p.split(".", 1)[0] in {"supporting", "opposing"}
        and p.split(".", 1)[1] not in RANKED_LEAVES
    }
    assert unaccounted == set(), unaccounted


ADOPTION = [
    "The court adopted this rule.",
    "The court holds that the officer is liable.",
    "This is the controlling rule in your forum.",
]


@pytest.mark.parametrize("sentence", ADOPTION)
def test_adoption_language_without_any_banned_word_is_still_rejected(sentence):
    banned = re.compile(r"\bsupport(s|ed|ing)?\b|\bholding\b|good law", re.I)
    assert not banned.search(sentence)  # the sentence passes a pure word-list check...
    opinion, span = excerpt_of(CLEAN, CLEAN)
    case = make_case(1, opinion_ids=[10])
    good = ranked(case, span)
    note = good.assessment.note
    for mutated in (
        {
            "assessment": good.assessment.model_construct(
                **{**good.assessment.__dict__, "note": sentence}
            )
        },
        {
            "assessment": good.assessment.model_construct(
                **{**good.assessment.__dict__, "note": f"{note} {sentence}"}
            )
        },
        {"authority_note": f"{good.authority_note} {sentence}"},
        {
            "excerpt": good.excerpt.model_construct(
                **{**good.excerpt.__dict__, "label": f"{good.excerpt.label} {sentence}"}
            )
        },
    ):
        bad = good.model_construct(**{**good.__dict__, **mutated})
        d = draft(supporting=[bad])
        store = FakeStore(cases={1: case}, opinions={10: opinion})
        out, report = decide(d, gather(d, store, None))
        assert out.supporting == []  # ...but the VERIFIER rejects it: the walk is a fragment match
        assert sentence not in out.model_dump_json()
        assert any(r.reason is Reason.SCHEMA_INVALID for r in report.records)


@pytest.mark.parametrize("sentence", ADOPTION)
def test_adoption_language_in_a_response_leaf_fails_the_provenance_walk(tmp_path, sentence):
    world = build(tmp_path)
    dump = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF")).model_dump(mode="json")
    assert provenance_violations(dump, world, SITUATION) == []
    for side in ("supporting", "opposing"):  # the opposing list is walked too
        for leaf in ("authority_note",):
            bad = json.loads(json.dumps(dump))
            bad[side][0][leaf] += f" {sentence}"
            assert provenance_violations(bad, world, SITUATION)
        bad = json.loads(json.dumps(dump))
        bad[side][0]["assessment"]["note"] = sentence
        assert provenance_violations(bad, world, SITUATION)
        bad = json.loads(json.dumps(dump))
        bad[side][0]["excerpt"]["label"] += f" {sentence}"
        assert provenance_violations(bad, world, SITUATION)
    bad = json.loads(json.dumps(dump))
    bad["notices"].append(sentence)
    assert provenance_violations(bad, world, SITUATION)


def test_a_notice_cannot_carry_adoption_language_either():
    from casescout.domain import NoticeCode

    with pytest.raises(ValueError):
        ResearchResponse(
            request_id="req_" + "0" * 32,
            issue=__import__("verify_helpers").summary(),
            notices=[
                NOTICE_TEMPLATES[NoticeCode.UNVERIFIED_OMITTED] + " The court adopted this rule."
            ],
        )


# == 8. the framing window runs through the sentence =============================================


def test_a_rejection_in_the_sentence_after_the_proposition_is_caught():
    text = f"We note the following. {CLEAN} That argument is without merit. We affirm."
    opinion, span = excerpt_of(text, CLEAN)
    around = surrounding(opinion, span)
    assert "without merit" in around.framing_window
    assert FramingCue.REJECTION in framing_cues(around.framing_window)
    assert FramingCue.REJECTION in build_excerpt(span, opinion).framing


def test_a_cue_in_the_rest_of_the_same_sentence_is_caught():
    text = f"We hold that {REJECTED}, even if the State argues that this is wrong."
    opinion, span = excerpt_of(text, REJECTED)
    cues = build_excerpt(span, opinion).framing
    assert FramingCue.HYPOTHETICAL in cues and FramingCue.PARTY_ARGUMENT in cues


def test_the_window_stays_inside_the_paragraph_and_the_courts_writing():
    text = f"{CLEAN}\n\nThat argument is without merit."
    opinion, span = excerpt_of(text, CLEAN)
    assert build_excerpt(span, opinion).framing == []  # the next paragraph is not scanned


def test_the_wider_window_is_bounded_on_hostile_text():
    hostile = CLEAN + " " + ("argues " * 20_000) + "."
    opinion, span = excerpt_of(hostile, CLEAN)
    around = surrounding(opinion, span)
    assert len(around.framing_window) <= len(CLEAN) + 450
    assert build_excerpt(span, opinion) is not None


def test_the_reask_policy_is_documented_and_matches_the_code():
    import casescout.analysis.framing as framing

    assert {
        FramingCue.PARTY_ARGUMENT,
        FramingCue.REJECTION,
        FramingCue.HYPOTHETICAL,
    } == REASK_CUES
    doc = framing.__doc__
    assert "re-ask" in doc.lower() and "REASK_CUES" in doc
    for cue in ("LOWER_COURT", "SEPARATE_WRITING_REFERENCE"):
        assert cue in doc  # the flag-only classes are named, with why


# keep helpers referenced for readers
_ = (EXCERPT_TEMPLATE, ModelAssessment, Path, STATIC_DIR, subprocess)
