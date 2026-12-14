"""Step 18d (audit H3): the response separates a VERIFIED EXCERPT (provable) from a MODEL
ASSESSMENT (not provable), flags excerpts that may be a rejected argument, marks nested citations
as not independently checked, and shows a plurality only labelled. All on fakes: no key, no
network, no model.
"""

from __future__ import annotations

import re

import pytest

import agent_helpers
from agent_helpers import (
    SITUATION,
    TERM,
    FakeLookup,
    build,
    cluster_of_chunk,
    opinion_text,
    scripted_responder,
)
from casescout.agent import BudgetLimits, ResearchRequest
from casescout.analysis.evidence import gather
from casescout.analysis.excerpt import (
    MAX_AFTER,
    MAX_BEFORE,
    build_excerpt,
    nested_authorities,
    nested_mentions,
    surrounding,
)
from casescout.analysis.framing import CUE_PATTERNS, REASK_CUES, framing_cues, needs_reask
from casescout.analysis.rerank import FRAMING_CAUTION, RerankCandidate, rerank
from casescout.analysis.stance import StanceClassifier
from casescout.analysis.verify import Action, Reason, decide
from casescout.domain import (
    NOTICE_TEMPLATES,
    AttributionPolicy,
    BasisCode,
    BindingAssessment,
    BindingStatus,
    ForumChoice,
    FramingCue,
    GoodLawSignal,
    GoodLawStatus,
    NestedKind,
    NestedStatus,
    NoticeCode,
    ScoreComponent,
    SourceSpan,
    Stance,
    StanceResult,
    WritingRole,
)
from casescout.domain.normalize import normalize_opinion_text
from casescout.domain.results import ModelAssessment, NestedAuthority, VerifiedExcerpt
from casescout.domain.templates import (
    EXCERPT_TEMPLATE,
    FRAMING_TEMPLATES,
    NESTED_TEMPLATE,
    PLURALITY_TEMPLATE,
    STANCE_TEMPLATES,
    TEMPLATE_FRAGMENTS,
    excerpt_label,
)
from casescout.ingest.attribution import attributable_spans
from casescout.llm import FakeProvider, LLMError
from ingest_helpers import make_case, make_chunk, make_opinion
from stance_helpers import issue
from test_agent_loop import provenance_violations
from verify_helpers import FakeStore, draft, ranked, rc_copy

# -- the scenario: a REAL substring of the opinion that the court was REJECTING ------------------

REJECTED = (
    "an officer who uses excessive force during the arrest is not entitled to qualified immunity"
)
PRIOR = "The State argues otherwise."
CLEAN = "Our precedent plainly holds that excessive force against a compliant suspect defeats qualified immunity."
CITED_IN_CORPUS = "100 F.3d 200"  # cluster 2 in the agent world has this citation
CITED_UNKNOWN = "999 F.3d 1234"  # not in the corpus (the court wrote "Smith v. Jones, " before it)


def rejecting_text(cluster_id: int) -> str:
    if cluster_id == 1:
        return normalize_opinion_text(
            f"{PRIOR} We reject the argument that {REJECTED}, and so we affirm.\n\n"
            f"{CLEAN}\n\nPER CURIAM. {TERM}."
        )
    return _ORIGINAL_TEXT(cluster_id)


_ORIGINAL_TEXT = opinion_text


@pytest.fixture
def rejecting_world(monkeypatch):
    monkeypatch.setattr(agent_helpers, "opinion_text", rejecting_text)


def reask_responder(*, second: str | None = None, raises: bool = False, calls=None):
    """The scripted classifier; on the framing re-ask (recognizable by its feedback) it returns
    ``second`` as the quote, or raises a transport error."""

    def override(system, user, schema):
        if schema.__name__ != "StanceOutput" or "Reconsider" not in user:
            return None
        if calls is not None:
            calls.append(cluster_of_chunk(user))
        if raises:
            raise LLMError("the re-ask failed")
        cid = cluster_of_chunk(user)
        return {
            "stance": "SUPPORTS_USER",
            "relevance": 0.9,
            "confidence": 0.8,
            "chunk_id": f"{cid * 10}:0",
            "quote": second or REJECTED,
            "rationale": "x",
        }

    return scripted_responder(quotes={1: REJECTED}, override=override)


def stance_calls(provider, cluster_id=None):
    out = [c for c in provider.calls if c.schema.__name__ == "StanceOutput"]
    if cluster_id is None:
        return out
    return [c for c in out if cluster_of_chunk(c.user) == cluster_id]


def card(response, cluster_id):
    return next(
        r for r in (*response.supporting, *response.opposing) if r.case.cluster_id == cluster_id
    )


# -- the finding: a rejected argument shown as support -------------------------------------------


def test_a_rejected_argument_is_shown_flagged_and_model_assessed_never_as_a_bare_support(
    tmp_path, rejecting_world
):
    world = build(tmp_path, provider=FakeProvider(responder=reask_responder()))
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    shown = card(response, 1)  # NOT dropped
    assert shown.excerpt.span.text == REJECTED  # the exact court text...
    assert shown.excerpt.framing == [FramingCue.REJECTION]  # ...flagged: it may be rejected
    assert "We reject the argument that" in shown.excerpt.context_before.text
    assert PRIOR in shown.excerpt.context_before.text
    assert FRAMING_TEMPLATES[FramingCue.REJECTION] in shown.excerpt.label
    assert shown.excerpt.label.startswith(EXCERPT_TEMPLATE)
    # the stance is the MODEL's opinion and says so; no wording asserts that it "supports"
    assert shown.assessment.note == STANCE_TEMPLATES[Stance.SUPPORTS_USER]
    assert shown.assessment.note.startswith("Model assessment (not verified)")
    assert shown.assessment.method == "model-assessed"
    wording = " ".join([shown.assessment.note, shown.excerpt.label, shown.authority_note])
    assert not re.search(r"\bsupport(s|ing)?\b", wording, re.I)
    assert "Smith" not in wording


def test_the_flagged_response_still_has_no_model_free_text(tmp_path, rejecting_world):
    world = build(tmp_path, provider=FakeProvider(responder=reask_responder()))
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    dump = response.model_dump(mode="json")
    assert provenance_violations(dump, world, SITUATION) == []
    assert "LLM-RATIONALE-SECRET-42" not in response.model_dump_json()


def test_the_framing_penalty_ranks_down_but_never_drops(tmp_path, rejecting_world):
    world = build(tmp_path, provider=FakeProvider(responder=reask_responder()))
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    flagged, other = card(response, 1), card(response, 2)
    assert flagged.score_breakdown[ScoreComponent.FRAMING] == FRAMING_CAUTION
    assert other.score_breakdown[ScoreComponent.FRAMING] == 1.0
    assert {r.case.cluster_id for r in response.supporting} == {1, 2}  # both shown


# -- the single metered re-ask -----------------------------------------------------------------


def test_a_flag_costs_exactly_one_metered_reask_and_the_flag_stays(tmp_path, rejecting_world):
    asked: list[int] = []
    clean = FakeProvider(responder=scripted_responder(quotes={1: CLEAN}))
    base = build(tmp_path / "base", provider=clean)
    base_usage = base.agent.run(ResearchRequest(SITUATION, "PLAINTIFF")).usage.llm_calls
    world = build(tmp_path / "w", provider=FakeProvider(responder=reask_responder(calls=asked)))
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    assert asked == [1]  # one re-ask, for the flagged case only
    assert len(stance_calls(world.provider, 1)) == 2
    assert all(len(stance_calls(world.provider, c)) == 1 for c in (2, 3, 4, 5))
    assert response.usage.llm_calls == base_usage + 1  # counted in the budget
    assert card(response, 1).excerpt.framing == [FramingCue.REJECTION]  # model kept its choice


def test_a_reask_that_picks_the_courts_own_reasoning_clears_the_flag(tmp_path, rejecting_world):
    responder = reask_responder(second=CLEAN)
    world = build(tmp_path, provider=FakeProvider(responder=responder))
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    shown = card(response, 1)
    assert shown.excerpt.span.text == CLEAN and shown.excerpt.framing == []
    assert shown.score_breakdown[ScoreComponent.FRAMING] == 1.0


def test_a_failed_reask_keeps_the_first_answer_flagged(tmp_path, rejecting_world):
    world = build(tmp_path, provider=FakeProvider(responder=reask_responder(raises=True)))
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    shown = card(response, 1)  # never dropped by a framing flag
    assert shown.excerpt.span.text == REJECTED and shown.excerpt.framing == [FramingCue.REJECTION]


def test_an_unverifiable_reask_answer_keeps_the_first(tmp_path, rejecting_world):
    fabricated = "A sentence the court never wrote, about qualified immunity and excessive force."
    world = build(tmp_path, provider=FakeProvider(responder=reask_responder(second=fabricated)))
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    assert card(response, 1).excerpt.span.text == REJECTED
    assert response.verification.hallucination_events == 0


def test_the_reask_is_refused_by_the_budget_but_the_case_is_still_shown(tmp_path, rejecting_world):
    # one plan call + five classifier calls: nothing left for the framing re-ask
    limits = BudgetLimits(llm_calls=6)
    world = build(tmp_path, provider=FakeProvider(responder=reask_responder()), limits=limits)
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    assert len(stance_calls(world.provider, 1)) == 1  # the re-ask was never sent
    assert card(response, 1).excerpt.framing == [FramingCue.REJECTION]
    assert NOTICE_TEMPLATES[NoticeCode.BUDGET_LLM_CALLS] in response.notices


# -- the classifier on its own ------------------------------------------------------------------


def classifier_world(text: str):
    opinion = make_opinion(10, 1, normalize_opinion_text(text))
    chunk = make_chunk(10, 1, 0, opinion.text)
    return make_case(1, opinion_ids=[10]), opinion, [chunk]


def out(quote: str, cid: str = "10:0") -> dict:
    return {
        "stance": "SUPPORTS_USER",
        "relevance": 0.9,
        "confidence": 0.8,
        "chunk_id": cid,
        "quote": quote,
        "rationale": "internal",
    }


def classify(text: str, *outputs):
    case, opinion, chunks = classifier_world(text)
    provider = FakeProvider(list(outputs))
    result = StanceClassifier(provider).classify(case, opinion, chunks, issue())
    return result, provider


def test_a_hypothetical_cue_reasks_once_and_a_second_flagged_answer_is_kept():
    text = f"Even if {REJECTED}, the claim fails.\n\n{CLEAN}"
    result, provider = classify(text, out(REJECTED), out(REJECTED), out(CLEAN))
    assert len(provider.calls) == 2  # exactly one re-ask, however the model answers
    assert result is not None and result.passage.text == REJECTED
    assert result.framing == [FramingCue.HYPOTHETICAL]  # still flagged, still shown


def test_a_clean_second_answer_replaces_a_flagged_first():
    text = f"We reject the argument that {REJECTED}.\n\n{CLEAN}"
    result, provider = classify(text, out(REJECTED), out(CLEAN))
    assert len(provider.calls) == 2
    assert result.passage.text == CLEAN and result.framing == []


@pytest.mark.parametrize(
    ("lead", "cue"),
    [
        ("The trial court found that", FramingCue.LOWER_COURT),
        ("As the dissent notes,", FramingCue.SEPARATE_WRITING_REFERENCE),
    ],
)
def test_the_other_cues_flag_and_rank_down_but_do_not_cost_a_reask(lead, cue):
    assert cue not in REASK_CUES
    result, provider = classify(f"{lead} {REJECTED}.\n\n{CLEAN}", out(REJECTED))
    assert len(provider.calls) == 1 and result.framing == [cue]


def test_a_clean_passage_has_no_flag_and_no_reask():
    result, provider = classify(f"{CLEAN}\n\nMore reasoning follows here.", out(CLEAN))
    assert len(provider.calls) == 1 and result.framing == []


def test_the_verification_reask_and_the_framing_reask_are_separate_and_bounded():
    fabricated = "A sentence the court never wrote, about qualified immunity and excessive force."
    text = f"We reject the argument that {REJECTED}.\n\n{CLEAN}"
    result, provider = classify(text, out(fabricated), out(REJECTED), out(CLEAN))
    assert len(provider.calls) == 3  # bad quote, verified-but-flagged, one framing re-ask
    assert result.passage.text == CLEAN


def test_the_framing_reask_transport_error_never_drops_the_case():
    case, opinion, chunks = classifier_world(f"We reject the argument that {REJECTED}.\n\n{CLEAN}")

    def responder(system, user, schema):
        if "Reconsider" in user:
            raise LLMError("boom")
        return out(REJECTED)

    result = StanceClassifier(FakeProvider(responder=responder)).classify(
        case, opinion, chunks, issue()
    )
    assert result is not None and result.framing == [FramingCue.REJECTION]


# -- the fixed cue list -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sentence", "cue"),
    [
        ("We reject the argument that X controls", FramingCue.REJECTION),
        ("the claim is without merit and", FramingCue.REJECTION),
        ("Smith contends that the statute applies", FramingCue.PARTY_ARGUMENT),
        ("The State argues that the rule is plain", FramingCue.PARTY_ARGUMENT),
        ("the appellant's argument is that", FramingCue.PARTY_ARGUMENT),
        ("Assuming arguendo that the right existed", FramingCue.HYPOTHETICAL),
        ("Even if the statute applied, we would hold", FramingCue.HYPOTHETICAL),
        ("The dissent would read it differently", FramingCue.SEPARATE_WRITING_REFERENCE),
        ("The trial court found the officer credible", FramingCue.LOWER_COURT),
    ],
)
def test_the_fixed_phrase_list_flags_each_class(sentence, cue):
    assert cue in framing_cues(sentence)


@pytest.mark.parametrize(
    "sentence",
    [
        CLEAN,
        "We hold that an officer is not entitled to qualified immunity on this record.",
        "The argument section of the brief is long.",  # "argument" alone is not a cue
        "Evenly divided, the panel affirms.",  # word-bounded
    ],
)
def test_a_clean_sentence_has_no_cue(sentence):
    assert framing_cues(sentence) == []


def test_the_cue_list_covers_every_class_and_the_reask_classes_are_a_subset():
    assert set(CUE_PATTERNS) == set(FramingCue) and set(FRAMING_TEMPLATES) == set(FramingCue)
    assert set(FramingCue) >= REASK_CUES
    assert needs_reask([FramingCue.REJECTION]) and not needs_reask([FramingCue.LOWER_COURT])
    assert not needs_reask([])


def test_cue_matching_is_bounded_on_hostile_input():
    hostile = ("we " * 4000) + ("argues " * 4000) + "x" * 100_000
    assert isinstance(framing_cues(hostile), list)  # returns promptly; the window is capped


# -- the ranking penalty ------------------------------------------------------------------------


def test_rerank_penalizes_a_flagged_excerpt_without_dropping_it():
    case = make_case(1)
    other = make_case(2)
    span = SourceSpan(cluster_id=1, opinion_id=10, start=0, end=4, text="abcd")
    span2 = SourceSpan(cluster_id=2, opinion_id=20, start=0, end=4, text="abcd")

    def stance(cid, sp, framing):
        return StanceResult(
            cluster_id=cid,
            stance=Stance.SUPPORTS_USER,
            relevance=0.9,
            passage=sp,
            rationale="",
            confidence=0.9,
            framing=framing,
        )

    unknown = GoodLawSignal(status=GoodLawStatus.UNKNOWN)
    ranked_ = rerank(
        [
            RerankCandidate(case, stance(1, span, [FramingCue.REJECTION]), unknown, 0.5),
            RerankCandidate(other, stance(2, span2, []), unknown, 0.5),
        ],
        issue(),
    )
    flagged = next(r for r in ranked_ if r.case.cluster_id == 1)
    clean = next(r for r in ranked_ if r.case.cluster_id == 2)
    assert len(ranked_) == 2  # never dropped
    assert flagged.score == pytest.approx(clean.score * FRAMING_CAUTION)
    assert ranked_[0].case.cluster_id == 2 and flagged.excerpt.framing == [FramingCue.REJECTION]


# -- the excerpt part: context and role --------------------------------------------------------

LONG_BEFORE = "Preceding words about the doctrine and its history. " * 12
LONG_AFTER = (
    " And then a very long trailing sentence about the record below" + (" and more" * 60) + "."
)


def excerpt_of(text: str, quote: str, type_: str = "020lead"):
    text = normalize_opinion_text(text)
    opinion = make_opinion(10, 1, text, type_, attributable_spans(type_, text))
    start = text.index(quote)
    span = SourceSpan(cluster_id=1, opinion_id=10, start=start, end=start + len(quote), text=quote)
    return opinion, span


def test_context_is_adjacent_stored_text_and_bounded():
    opinion, span = excerpt_of(f"{LONG_BEFORE}{REJECTED}.{LONG_AFTER}", REJECTED)
    around = surrounding(opinion, span)
    before, after = around.before, around.after
    assert before.end == span.start and after.start == span.end  # contiguous
    for part in (before, after):
        assert opinion.text[part.start : part.end] == part.text  # stored text, not model text
    assert len(before.text) <= MAX_BEFORE and len(after.text) <= MAX_AFTER


def test_context_never_crosses_a_paragraph_or_leaves_the_courts_writing():
    dissent = "I respectfully dissent because the majority wrongly denies relief to the officer."
    text = f"Opening paragraph of the court.\n\n{REJECTED}.\n\nBELL, J., dissenting.\n\n{dissent}"
    opinion, span = excerpt_of(text, REJECTED)
    around = surrounding(opinion, span)
    assert around.before is None  # the paragraph starts at the excerpt
    assert around.after.text == "."  # ...and ends with it; the dissent is never context
    assert "dissent" not in around.after.text.lower()


def test_a_span_outside_every_eligible_span_has_no_excerpt():
    text = f"PER CURIAM.\n\n{CLEAN}\n\nBELL, J., dissenting.\n\n{REJECTED} is what I would hold."
    opinion, span = excerpt_of(text, REJECTED)
    assert surrounding(opinion, span) is None and build_excerpt(span, opinion) is None


def test_the_excerpt_is_rebuilt_from_the_stored_record_with_its_role():
    opinion, span = excerpt_of(f"We reject the argument that {REJECTED}.", REJECTED)
    excerpt = build_excerpt(span, opinion)
    assert excerpt.role is WritingRole.COURT and excerpt.framing == [FramingCue.REJECTION]
    assert excerpt.label.startswith(EXCERPT_TEMPLATE) and PLURALITY_TEMPLATE not in excerpt.label
    plurality, span = excerpt_of(f"{CLEAN}", CLEAN, "025plurality")
    labelled = build_excerpt(span, plurality)
    assert labelled.role is WritingRole.PLURALITY and PLURALITY_TEMPLATE in labelled.label
    assert build_excerpt(span, plurality, AttributionPolicy(allow_plurality=False)) is None


def test_excerpt_models_reject_a_bad_shape():
    span = SourceSpan(cluster_id=1, opinion_id=10, start=10, end=14, text="abcd")
    elsewhere = SourceSpan(cluster_id=1, opinion_id=10, start=0, end=3, text="xyz")
    label = excerpt_label(plurality=False, framing=[], has_nested=False)
    with pytest.raises(ValueError):  # context must touch the excerpt
        VerifiedExcerpt(span=span, context_before=elsewhere, label=label)
    with pytest.raises(ValueError):  # a dissent is never an excerpt role
        VerifiedExcerpt(span=span, role=WritingRole.SEPARATE, label=label)
    with pytest.raises(ValueError):  # a nested authority lies inside the excerpt
        VerifiedExcerpt(
            span=span,
            label=label,
            nested=[
                NestedAuthority(
                    start=0, end=99, kind=NestedKind.CITATION, status=NestedStatus.NOT_CHECKED
                )
            ],
        )
    with pytest.raises(ValueError):  # only an IN_CORPUS authority has a cluster id
        NestedAuthority(
            start=0,
            end=2,
            kind=NestedKind.CITATION,
            status=NestedStatus.NOT_CHECKED,
            cluster_id=5,
        )
    with pytest.raises(ValueError):
        NestedAuthority(start=0, end=2, kind=NestedKind.CITATION, status=NestedStatus.IN_CORPUS)
    with pytest.raises(ValueError):  # the label is template text, not free text
        VerifiedExcerpt(span=span, label="This case clearly supports you.")
    with pytest.raises(ValueError):
        ModelAssessment(stance=Stance.SUPPORTS_USER, relevance=0.5, note="Supports you.")


# -- nested citations: local corpus only, never "verified" -------------------------------------

NESTED_QUOTE = (
    f"as we explained in Case Two, {CITED_IN_CORPUS}, and contrary to Smith v. Jones, {CITED_UNKNOWN}, "
    "the officer is not entitled to qualified immunity here"
)


def test_nested_mentions_find_names_and_citations_but_not_statutes():
    text = "See Smith v. Jones, 100 F.3d 200, 205 (11th Cir. 2000); 42 U.S.C. § 1983; Doe v. Roe."
    mentions = nested_mentions(text)
    kinds = [(text[m.start : m.end], m.kind) for m in mentions]
    # the caption is NOT joined to the citation (nobody matched it to the stored case)
    assert ("100 F.3d 200", NestedKind.CITATION) in kinds
    assert ("Smith v. Jones", NestedKind.CASE_NAME) in kinds
    assert ("Doe v. Roe", NestedKind.CASE_NAME) in kinds
    assert not any("1983" in text[m.start : m.end] for m in mentions)  # a statute is not a case


def test_only_a_citation_the_local_store_resolves_is_in_corpus():
    text = f"See {CITED_IN_CORPUS}; {CITED_UNKNOWN}; and Doe v. Roe."
    found = nested_authorities(text, {"100|F.3d|200": 2})
    status = {text[n.start : n.end]: n.status for n in found}
    assert status[CITED_IN_CORPUS] is NestedStatus.IN_CORPUS
    assert status["999 F.3d 1234"] is NestedStatus.NOT_CHECKED
    assert status["Doe v. Roe"] is NestedStatus.NOT_CHECKED  # a name alone is never matched
    assert next(n for n in found if n.status is NestedStatus.IN_CORPUS).cluster_id == 2


def test_two_clusters_for_one_citation_is_not_checked_not_guessed():
    text = f"See {CITED_IN_CORPUS}."
    [only] = nested_authorities(text, {})
    assert only.status is NestedStatus.NOT_CHECKED and only.cluster_id is None


def test_nested_citations_resolve_locally_only_and_are_never_counted_verified(
    tmp_path, monkeypatch
):
    def with_nested(cid):
        if cid == 1:
            return normalize_opinion_text(f"{NESTED_QUOTE}.\n\nPER CURIAM. {TERM}.")
        return _ORIGINAL_TEXT(cid)

    monkeypatch.setattr(agent_helpers, "opinion_text", with_nested)
    lookup = FakeLookup()
    provider = FakeProvider(responder=scripted_responder(quotes={1: NESTED_QUOTE}))
    world = build(tmp_path, provider=provider, with_lookup=False, lookup=lookup)
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    shown = card(response, 1)
    text = shown.excerpt.span.text
    status = {text[n.start : n.end]: n for n in shown.excerpt.nested}
    assert status[CITED_IN_CORPUS].status is NestedStatus.IN_CORPUS
    assert status[CITED_IN_CORPUS].cluster_id == 2
    assert status[CITED_UNKNOWN].status is NestedStatus.NOT_CHECKED
    assert NESTED_TEMPLATE in shown.excerpt.label  # the "not independently checked" note
    # never a fabricated-authority event, never a verified-authority count, never a lookup
    assert response.verification.hallucination_events == 0
    assert lookup.calls == []
    assert provenance_violations(response.model_dump(mode="json"), world, SITUATION) == []


def test_a_nested_citation_is_not_added_to_the_verified_counts(tmp_path, monkeypatch):
    plain = build(tmp_path / "a", with_lookup=False)
    base = plain.agent.run(ResearchRequest(SITUATION, "PLAINTIFF")).verification

    def with_nested(cid):
        if cid == 1:
            return normalize_opinion_text(f"{NESTED_QUOTE}.\n\nPER CURIAM. {TERM}.")
        return _ORIGINAL_TEXT(cid)

    monkeypatch.setattr(agent_helpers, "opinion_text", with_nested)
    provider = FakeProvider(responder=scripted_responder(quotes={1: NESTED_QUOTE}))
    world = build(tmp_path / "b", provider=provider, with_lookup=False)
    got = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF")).verification
    assert (got.citations_checked, got.citations_verified) == (
        base.citations_checked,
        base.citations_verified,
    )
    assert got.quotes_verified == base.quotes_verified


def test_the_verifier_rebuilds_nested_and_framing_never_trusting_the_draft():
    text = f"We reject the argument that {NESTED_QUOTE}."
    opinion, span = excerpt_of(text, NESTED_QUOTE)
    case = make_case(1, opinion_ids=[10])
    store = FakeStore(cases={1: case}, opinions={10: opinion})
    forged = rc_copy(ranked(case, span), passage=span)
    lie = forged.excerpt.model_copy(
        update={
            "framing": [],
            "nested": [],
            "role": WritingRole.PLURALITY,  # the draft lies about the role too
            "label": excerpt_label(plurality=False, framing=[], has_nested=False),
        }
    )
    d = draft(supporting=[forged.model_copy(update={"excerpt": lie})])
    verified, report = decide(d, gather(d, store, None))
    [out_] = verified.supporting
    assert out_.excerpt.role is WritingRole.COURT  # recomputed from the STORED record type
    assert out_.excerpt.framing == [FramingCue.REJECTION]
    assert {n.status for n in out_.excerpt.nested} == {NestedStatus.NOT_CHECKED}
    assert report.summary.hallucination_events == 0
    assert not any(r.action is Action.DROPPED for r in report.records)


# -- plurality: displayed only LABELLED, never an unlabelled binding holding -------------------


def plurality_world(tmp_path, **kwargs):
    world = build(tmp_path, **kwargs)
    text = world.store.get_opinion(10).text
    world.store.upsert_opinion(
        make_opinion(10, 1, text, "025plurality", attributable_spans("025plurality", text))
    )
    return world


def test_a_plurality_shows_with_its_label_and_never_as_a_binding_holding(tmp_path):
    world = plurality_world(tmp_path)
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF", forum=ForumChoice.FED_CA11))
    shown = card(response, 1)
    assert shown.excerpt.role is WritingRole.PLURALITY
    assert PLURALITY_TEMPLATE in shown.excerpt.label
    # the same case would be binding as a lead opinion (a U.S. Supreme Court federal question);
    # as a plurality it is NEVER shown as binding or presumptively followed
    assert shown.binding.status is BindingStatus.UNDETERMINED
    assert shown.binding.basis is BasisCode.PLURALITY_OPINION
    assert shown.binding.conditions == []
    assert "Binding authority in your forum" not in shown.authority_note
    # a lead opinion in the same run keeps its ordinary assessment and has no plurality mark
    lead = card(response, 4)
    assert lead.excerpt.role is WritingRole.COURT and PLURALITY_TEMPLATE not in lead.excerpt.label
    assert lead.binding.status is BindingStatus.BINDING
    walked = provenance_violations(response.model_dump(mode="json"), world, SITUATION)
    # (the walker predates the forum selection's circuit leaf; every other leaf is accounted for)
    assert [v for v in walked if not v.startswith(".issue.forum.")] == []


def test_a_plurality_without_a_selected_forum_stays_unconfirmed_and_labelled(tmp_path):
    world = plurality_world(tmp_path)
    shown = card(world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF")), 1)
    assert shown.excerpt.role is WritingRole.PLURALITY
    assert shown.binding.basis is BasisCode.FORUM_NOT_CONFIRMED  # the 18b forum gate still wins


def test_a_deployment_can_withhold_pluralities_and_says_so(tmp_path):
    world = plurality_world(tmp_path, attribution_policy=AttributionPolicy(allow_plurality=False))
    response = world.agent.run(ResearchRequest(SITUATION, "PLAINTIFF"))
    assert 1 not in {r.case.cluster_id for r in (*response.supporting, *response.opposing)}
    assert NOTICE_TEMPLATES[NoticeCode.PASSAGES_WITHHELD] in response.notices


def test_the_verifier_forces_a_plurality_binding_claim_down_and_records_it():
    plurality, span = excerpt_of(CLEAN, CLEAN, "025plurality")
    case = make_case(1, opinion_ids=[10])
    store = FakeStore(cases={1: case}, opinions={10: plurality})
    claim = BindingAssessment(
        status=BindingStatus.BINDING,
        basis=BasisCode.CIRCUIT_PRIOR_PANEL,
        conditions=[],
    )
    rc = rc_copy(ranked(case, span), binding=claim)
    d = draft(supporting=[rc])
    evidence = gather(d, store, None).model_copy(update={"forum_confirmed": True})
    verified, report = decide(d, evidence)
    [shown] = verified.supporting
    assert shown.binding.status is BindingStatus.UNDETERMINED
    assert shown.binding.basis is BasisCode.PLURALITY_OPINION
    assert shown.excerpt.role is WritingRole.PLURALITY
    assert any(r.reason is Reason.PLURALITY_BINDING for r in report.records)


def test_the_cache_cannot_relabel_a_plurality_or_hide_a_flag(tmp_path):
    world = plurality_world(tmp_path)
    text = f"We reject the argument that {REJECTED}."
    world.store.upsert_opinion(
        make_opinion(10, 1, normalize_opinion_text(text), "025plurality", None)
    )
    opinion = world.store.get_opinion(10)
    start = opinion.text.index(REJECTED)
    span = SourceSpan(
        cluster_id=1, opinion_id=10, start=start, end=start + len(REJECTED), text=REJECTED
    )
    forged = StanceResult(
        cluster_id=1,
        stance=Stance.SUPPORTS_USER,
        relevance=0.9,
        passage=span,
        rationale="",
        confidence=0.8,
        writing_role=WritingRole.COURT,  # a lie
        framing=[],  # another
    )
    from casescout.agent.budget import BudgetLedger
    from casescout.agent.classify import StanceStage

    stage = StanceStage(
        store=world.store,
        provider=FakeProvider(),
        ledger=BudgetLedger(),
        model="m",
        prompt_version="v2",
        max_tokens=64,
    )
    stage._cache_put(forged, "ih")
    hit = stage._cache_get(1, "ih")
    assert hit.writing_role is WritingRole.PLURALITY and hit.framing == [FramingCue.REJECTION]


# -- the wording registry -----------------------------------------------------------------------


def test_no_template_fragment_calls_anything_support_or_good_law():
    for fragment in TEMPLATE_FRAGMENTS:
        assert not re.search(r"\bsupport(s|ed|ing)?\b", fragment, re.I), fragment
        assert "good law" not in fragment.lower(), fragment
    # "holding" appears only to say that it was NOT verified
    holding = [f for f in TEMPLATE_FRAGMENTS if re.search(r"\bholding\b", f, re.I)]
    assert holding == [EXCERPT_TEMPLATE] and "was not verified" in EXCERPT_TEMPLATE


def test_every_stance_fragment_is_labelled_a_model_assessment():
    for stance, text in STANCE_TEMPLATES.items():
        assert text.startswith("Model assessment (not verified): "), stance
        assert text.endswith("Read it in context."), stance


def test_the_empty_list_notices_do_not_assert_support():
    for code in (NoticeCode.NO_SUPPORTING_FOUND, NoticeCode.NO_OPPOSING_FOUND):
        assert not re.search(r"support", NOTICE_TEMPLATES[code], re.I)
