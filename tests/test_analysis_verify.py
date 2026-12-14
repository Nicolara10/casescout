"""Step 12: the citation/quote verifier and its §8.6 battery (fake store, fake lookup, no network).

Every scenario runs the real pipeline ``gather`` (impure, fake store/lookup) -> ``decide`` (pure),
and builds spans with the real Step 10 ``verify_span`` or forges them by hand.
"""

from __future__ import annotations

import json
import typing
from datetime import UTC, datetime
from enum import StrEnum

import pytest
from pydantic import BaseModel, ValidationError

from casescout.analysis.evidence import gather
from casescout.analysis.quotes import verify_span
from casescout.analysis.verify import (
    Action,
    Draft,
    Reason,
    VerificationEvidence,
    VerifiedDraft,
    decide,
)
from casescout.domain import (
    CURRENT_STATUTE_PARSER,
    DISCLAIMER,
    GOOD_LAW_CAUTION,
    NOTICE_TEMPLATES,
    REPORTERS,
    CitationStatus,
    CitedStatuteRef,
    CourtSystem,
    FederalStatute,
    GoodLawSignal,
    GoodLawStatus,
    NoticeCode,
    RankedCase,
    ResearchResponse,
    SourceSpan,
    Stance,
    VerificationSummary,
    get_courts,
    get_vocab,
    is_template_text,
)
from casescout.domain import attribution as domain_attribution
from casescout.domain import enums as domain_enums
from casescout.domain.templates import STANCE_TEMPLATES
from ingest_helpers import make_case, make_chunk, make_opinion
from test_domain_models import _str_field_paths
from verify_helpers import (
    DISSENT_A,
    FETCHED_NAME,
    MAJ_A,
    MAJ_A2,
    MAJ_B,
    SECRET,
    STATUTE_P,
    TEXT_A,
    TEXT_B,
    TEXT_C,
    TEXT_D,
    TEXT_E,
    FakeLookup,
    FakeStore,
    candidate,
    draft,
    key,
    opinion_with_spans,
    ranked,
    rc_copy,
    summary,
    world,
)

NOW = datetime(2026, 1, 2, tzinfo=UTC)


def run(d: Draft, store: FakeStore, lookup: FakeLookup | None = None):
    evidence = gather(d, store, lookup)
    return decide(d, evidence)


def forged(cluster_id: int, opinion_id: int, text: str, start: int = 0) -> SourceSpan:
    """A SourceSpan nobody verified (the type only checks len(text) == end - start)."""
    return SourceSpan(
        cluster_id=cluster_id, opinion_id=opinion_id, start=start, end=start + len(text), text=text
    )


# -- (1) a fake reporter citation is rejected ---------------------------------------------------


@pytest.mark.parametrize("status", [404, 400])
def test_fake_reporter_citation_is_rejected_and_counted(status):
    w = world()
    fake = key("999", "F.3d", "1234")
    lookup = FakeLookup({fake: (status, [])})
    verified, report = run(draft(unclassified=[candidate(citation=fake)]), w.store, lookup)
    assert verified.unclassified_candidates == []
    assert report.summary.hallucination_events == 1
    assert report.summary.items_dropped == 1
    assert (report.records[0].reason, report.records[0].action) == (
        Reason.CITATION_NOT_FOUND,
        Action.DROPPED,
    )
    assert len(lookup.calls) == 1  # one batched call


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ((300, [5, 6]), Reason.CITATION_AMBIGUOUS),
        ((500, []), Reason.CITATION_UNCHECKED),  # an unrecognized status is never confirmation
        ((200, [5, 6]), Reason.CITATION_UNCHECKED),  # a "200" with several clusters is not one
        ((200, []), Reason.CITATION_UNCHECKED),
    ],
)
def test_unconfirmed_lookup_answers_drop_without_a_hallucination_event(answer, reason):
    w = world()
    fake = key("999", "F.3d", "1234")
    verified, report = run(
        draft(unclassified=[candidate(citation=fake)]), w.store, FakeLookup({fake: answer})
    )
    assert verified.unclassified_candidates == []
    assert [r.reason for r in report.records] == [reason]
    assert report.summary.items_dropped == 1
    assert report.summary.hallucination_events == 0  # could not verify != proven invented


def test_throttled_429_and_no_lookup_are_unchecked_and_dropped():
    w = world()
    ref = key("999", "F.3d", "1234")
    throttled = FakeLookup(unchecked=[ref])
    verified, report = run(draft(unclassified=[candidate(citation=ref)]), w.store, throttled)
    assert verified.unclassified_candidates == []
    assert [r.reason for r in report.records] == [Reason.CITATION_UNCHECKED]

    verified, report = run(draft(unclassified=[candidate(citation=ref)]), w.store, None)
    assert verified.unclassified_candidates == []
    assert report.summary.hallucination_events == 0


def test_lookup_that_raises_fails_closed():
    w = world()
    ref = key("999", "F.3d", "1234")
    lookup = FakeLookup(raises=RuntimeError("boom"))
    verified, report = run(draft(unclassified=[candidate(citation=ref)]), w.store, lookup)
    assert verified.unclassified_candidates == []
    assert report.summary.items_dropped == 1


def test_lookup_200_resolving_to_one_stored_cluster_is_confirmed_and_kept():
    w = world()
    ref = key("123", "F.3d", "456")  # not in our own citation table, so Citation Lookup decides
    lookup = FakeLookup({ref: (200, [2])})
    verified, report = run(draft(unclassified=[candidate(citation=ref)]), w.store, lookup)
    assert [c.cluster_id for c in verified.unclassified_candidates] == [2]
    assert verified.unclassified_candidates[0].case_name == "Gamma v. Delta"  # store text
    assert report.summary.citations_checked == report.summary.citations_verified == 1
    assert report.summary.hallucination_events == 0
    assert report.records == []


def test_lookup_200_for_a_cluster_we_do_not_hold_is_dropped_but_not_a_hallucination():
    w = world()
    ref = key("123", "F.3d", "456")
    lookup = FakeLookup({ref: (200, [777])})
    verified, report = run(draft(unclassified=[candidate(citation=ref)]), w.store, lookup)
    assert verified.unclassified_candidates == []  # exists, but there is no store text to show
    assert [r.reason for r in report.records] == [Reason.CONFIRMED_NOT_STORED]
    assert report.summary.citations_verified == 1  # the citation is real...
    assert report.summary.items_dropped == 1  # ...but nothing may be shown from the draft
    assert report.summary.hallucination_events == 0


def test_citation_in_our_own_store_needs_no_lookup():
    w = world()
    lookup = FakeLookup()
    verified, _ = run(
        draft(unclassified=[candidate(citation=key("100", "F.3d", "200"))]), w.store, lookup
    )
    assert [c.cluster_id for c in verified.unclassified_candidates] == [1]
    assert lookup.calls == []  # free local resolution first; the budgeted call is never made


def test_cluster_id_and_citation_that_disagree_are_dropped():
    w = world()
    ref = key("5", "U.S.", "7")  # resolves locally to cluster 2
    verified, report = run(
        draft(unclassified=[candidate(cluster_id=1, citation=ref)]), w.store, None
    )
    assert verified.unclassified_candidates == []
    assert [r.reason for r in report.records] == [Reason.CITATION_MISMATCH]
    assert report.summary.hallucination_events == 1


# -- (2) a fabricated case name with no citation is rejected ------------------------------------


def test_fabricated_case_name_with_no_citation_is_dropped():
    w = world()
    # The only handle the pipeline gives a hallucinated case is a label no candidate carries.
    verified, report = run(draft(unresolved_labels=["C41"]), w.store)
    assert verified.unclassified_candidates == [] and verified.supporting == []
    assert [r.reason for r in report.records] == [Reason.UNKNOWN_LABEL]
    assert report.records[0].label == "C41"
    assert report.summary.hallucination_events == 1


def test_a_reference_with_neither_cluster_nor_citation_is_dropped():
    w = world()
    verified, report = run(draft(unclassified=[candidate(label="C7")]), w.store)
    assert verified.unclassified_candidates == []
    assert report.summary.hallucination_events == 1
    assert report.records[0].reason is Reason.UNKNOWN_LABEL


def test_case_metadata_comes_from_the_store_not_the_draft():
    w = world()
    span = w.span("a", MAJ_A)
    tampered = ranked(w.case_a, span)
    tampered = tampered.model_copy(
        update={"case": w.case_a.model_copy(update={"case_name": "Fabricated v. Invention"})}
    )
    verified, report = run(draft(supporting=[tampered]), w.store)
    assert [c.case.case_name for c in verified.supporting] == [FETCHED_NAME]
    assert [(r.action, r.reason) for r in report.records] == [
        (Action.CORRECTED, Reason.METADATA_MISMATCH)
    ]
    assert "Fabricated" not in verified.model_dump_json()
    assert report.summary.hallucination_events == 1 and report.summary.items_dropped == 0


# -- (3) a fabricated quote attributed to a real case is rejected -------------------------------


FABRICATED = "The court hereby holds that every defendant is liable regardless of any fault shown."


def test_fabricated_quote_is_rejected_by_the_step_10_verifier():
    w = world()
    chunk = make_chunk(10, 1, 0, w.opinion_a.text, 0)
    assert verify_span(1, chunk, w.opinion_a, FABRICATED) is None


def test_forged_passage_with_fabricated_text_is_stripped_and_case_demoted():
    w = world()
    real = w.span("a", MAJ_A)
    forged_span = forged(1, 10, FABRICATED, start=real.start)  # right place, invented words
    rc = rc_copy(ranked(w.case_a, real), passage=forged_span)
    verified, report = run(draft(supporting=[rc]), w.store)
    assert verified.supporting == []
    assert [c.cluster_id for c in verified.unclassified_candidates] == [1]  # metadata only
    assert FABRICATED not in verified.model_dump_json()
    assert (report.records[0].action, report.records[0].reason) == (
        Action.DEMOTED,
        Reason.PASSAGE_UNVERIFIED,
    )
    assert report.summary.quotes_verified == 0
    assert report.summary.hallucination_events == 1
    assert NOTICE_TEMPLATES[NoticeCode.UNVERIFIED_OMITTED] in verified.notices


def test_a_genuine_passage_is_kept_and_counted():
    w = world()
    rc = ranked(w.case_a, w.span("a", MAJ_A))
    verified, report = run(draft(supporting=[rc]), w.store)
    assert [c.passage.text for c in verified.supporting] == [MAJ_A]
    assert report.summary == VerificationSummary(
        citations_checked=1, citations_verified=1, quotes_verified=1
    )
    assert verified.notices == [] and report.records == []


def test_span_with_real_offsets_but_edited_text_is_rejected():
    w = world()
    real = w.span("a", MAJ_A)
    edited = forged(1, 10, MAJ_A.replace("not entitled", "entitled"), start=real.start)
    rc = rc_copy(ranked(w.case_a, real), passage=edited)
    verified, _ = run(draft(supporting=[rc]), w.store)
    assert verified.supporting == []


# -- (3b) swapped label: a valid passage from case B submitted for case A ------------------------


def test_swapped_label_is_rejected_by_step_10_ownership():
    w = world()
    chunk_b = make_chunk(20, 2, 0, w.opinion_b.text, 0)
    assert verify_span(2, chunk_b, w.opinion_b, MAJ_B) is not None
    assert verify_span(1, chunk_b, w.opinion_b, MAJ_B) is None  # label 1 does not own opinion 20


def test_passage_from_case_b_on_case_a_card_is_stripped():
    w = world()
    b_passage = w.span("b", MAJ_B)
    rc = rc_copy(ranked(w.case_a, w.span("a", MAJ_A)), passage=b_passage)
    verified, report = run(draft(supporting=[rc]), w.store)
    assert verified.supporting == []
    assert [c.cluster_id for c in verified.unclassified_candidates] == [1]
    assert report.records[0].reason is Reason.PASSAGE_UNVERIFIED


def test_span_claiming_case_a_but_pointing_into_opinion_of_b_is_rejected():
    w = world()
    sneaky = forged(1, 20, MAJ_B)  # cluster 1 label on opinion 20's text
    rc = rc_copy(ranked(w.case_a, w.span("a", MAJ_A)), passage=sneaky)
    verified, _ = run(draft(supporting=[rc]), w.store)
    assert verified.supporting == []


# -- (4) a real quote from the dissent of a combined opinion is not the court's passage ---------


def test_dissent_quote_is_not_attributable_and_a_forged_span_over_it_is_stripped():
    w = world()
    chunk = make_chunk(10, 1, 1, w.opinion_a.text, 0)
    assert verify_span(1, chunk, w.opinion_a, DISSENT_A) is None  # Step 10
    start = TEXT_A.index(DISSENT_A)
    assert w.opinion_a.attributable_spans[0].char_end <= start  # the span ends before the dissent
    over_dissent = forged(1, 10, DISSENT_A, start=start)
    rc = rc_copy(ranked(w.case_a, w.span("a", MAJ_A)), passage=over_dissent)
    verified, report = run(draft(supporting=[rc]), w.store)
    assert verified.supporting == []
    assert DISSENT_A not in verified.model_dump_json()
    assert report.records[0].reason is Reason.PASSAGE_UNVERIFIED


# -- (4b) combined opinion without a detected start or end boundary -> nothing attributable -----


@pytest.mark.parametrize(
    ("text", "quote"),
    [
        (TEXT_C, MAJ_A),  # no markers at all
        (TEXT_D, MAJ_A),  # a court start, but no separate-writing end
        (TEXT_E, MAJ_A),  # dissent first, no court start before it
    ],
    ids=["no-boundaries", "no-end", "no-start"],
)
def test_combined_opinion_without_both_boundaries_has_no_attributable_span(text, quote):
    w = world()
    opinion = opinion_with_spans(30, 3, text, "010combined")
    assert opinion.attributable_spans == []
    w.store.opinions[30] = opinion
    case = make_case(3, name="Epsilon v. Zeta", opinion_ids=[30])
    w.store.cases[3] = case
    chunk = make_chunk(30, 3, 0, text, 0)
    assert verify_span(3, chunk, opinion, quote) is None  # Step 10
    start = text.index(quote)
    rc = rc_copy(
        ranked(w.case_a, w.span("a", MAJ_A)), case=case, passage=forged(3, 30, quote, start=start)
    )
    verified, report = run(draft(supporting=[rc]), w.store)
    assert verified.supporting == []
    assert [c.cluster_id for c in verified.unclassified_candidates] == [3]
    assert report.records[0].reason is Reason.PASSAGE_UNVERIFIED


# -- (5) an unknown label / dangling cluster id is dropped and counted --------------------------


def test_unknown_label_and_dangling_cluster_ids_are_dropped_and_counted():
    w = world()
    ghost = make_case(9999, name="Ghost v. Case", opinion_ids=[99990])
    ghost_rc = ranked(w.case_a, w.span("a", MAJ_A)).model_copy(update={"case": ghost})
    d = draft(
        supporting=[ghost_rc],
        unclassified=[candidate(cluster_id=8888), candidate(label="C99")],
        unresolved_labels=["C77"],
    )
    verified, report = run(d, w.store)
    assert verified.supporting == [] and verified.unclassified_candidates == []
    assert sorted(r.reason for r in report.records) == sorted(
        [Reason.NOT_STORED, Reason.NOT_STORED, Reason.UNKNOWN_LABEL, Reason.UNKNOWN_LABEL]
    )
    assert report.summary.hallucination_events == 4
    assert report.summary.items_dropped == 4
    assert all(r.action is Action.DROPPED and r.hallucination for r in report.records)


# -- (6) an LLM-authored string fails schema validation / the schema walk -----------------------

# Every field of a ResearchResponse that can hold an arbitrary string, with its §8.1 provenance.
# Adding any other string field (a "summary", a "rationale", ...) makes the walk test fail.
PROVENANCE = {
    # ``request_id`` is pattern-constrained (``^req_[0-9a-f]{32}$``), so it is not free text.
    "issue.user_input_echo": "UserEcho",
    "supporting.case.case_name": "StoreText",
    "supporting.case.citations.volume": "StoreText",
    "supporting.case.citations.reporter": "StoreText",
    "supporting.case.citations.page": "StoreText",
    "supporting.excerpt.span.text": "SourceSpan",
    "supporting.excerpt.context_before.text": "SourceSpan",
    "supporting.excerpt.context_after.text": "SourceSpan",
    "supporting.excerpt.label": "TemplateText",
    "supporting.assessment.note": "TemplateText",
    "supporting.good_law.evidence.text": "SourceSpan",
    "supporting.authority_note": "TemplateText",
    "notices": "TemplateText",
    "unclassified_candidates.case_name": "StoreText",
    "unclassified_candidates.citations.volume": "StoreText",
    "unclassified_candidates.citations.reporter": "StoreText",
    "unclassified_candidates.citations.page": "StoreText",
    "statutes.heading": "govinfo text (FederalStatute)",
    "statutes.text": "govinfo text (FederalStatute)",
    "statutes.source_url": "govinfo URL (FederalStatute)",
    "statutes.section": "govinfo (FederalStatute)",
    "statutes.citation_text": "SourceSpan (CitedStatuteRef)",
    "statutes.source.text": "SourceSpan",
}


def _canonical(paths: set[str]) -> set[str]:
    return {p.replace("opposing.", "supporting.") for p in paths if not p.startswith("opposing.")}


def test_response_schema_walk_has_no_unaccounted_string_field():
    paths = _canonical(_str_field_paths(ResearchResponse))
    assert paths == set(PROVENANCE), sorted(paths ^ set(PROVENANCE))
    # The disclaimer is a Literal (fixed text), not a free string.
    assert "disclaimer" not in paths


def test_schema_walk_catches_an_added_free_text_field():
    class Leaky(ResearchResponse):
        summary: str = ""

    assert "summary" in _canonical(_str_field_paths(Leaky))
    assert _canonical(_str_field_paths(Leaky)) != set(PROVENANCE)


def test_verified_draft_walk_matches_the_response_walk():
    def walk(model: type[BaseModel]) -> set[str]:
        return _canonical(_str_field_paths(model)) - {"request_id"}

    got = walk(VerifiedDraft)
    got = {p.replace("unclassified_candidates", "unclassified_candidates") for p in got}
    assert got == set(PROVENANCE) - {"request_id"}


def test_free_text_explanation_fails_validation():
    w = world()
    rc = ranked(w.case_a, w.span("a", MAJ_A))
    for bad in [
        "Smith v. Jones, 100 F.3d 200, holds that your client wins.",
        f"{STANCE_TEMPLATES[Stance.SUPPORTS_USER]} {SECRET}",  # a real fragment plus free text
        "",
    ]:
        with pytest.raises(ValidationError):
            RankedCase.model_validate({**rc.model_dump(), "authority_note": bad})


def test_free_text_notice_fails_response_validation():
    base = {"request_id": "req_" + "0" * 32, "issue": summary()}
    ResearchResponse(**base, notices=[NOTICE_TEMPLATES[NoticeCode.UNVERIFIED_OMITTED]])
    with pytest.raises(ValidationError):
        ResearchResponse(**base, notices=["The model says this case is controlling."])


def test_template_text_matcher():
    frag = NOTICE_TEMPLATES[NoticeCode.UNVERIFIED_OMITTED]
    assert is_template_text(frag)
    assert is_template_text(f"{frag} {STANCE_TEMPLATES[Stance.NEUTRAL]}")
    assert not is_template_text(frag + "!")
    assert not is_template_text(frag + " extra")
    assert not is_template_text(f"{frag}  {frag}")  # exactly one space joins fragments
    assert not is_template_text("")
    assert not is_template_text(None)
    assert not is_template_text(frag * 400)  # length cap


def test_free_text_smuggled_past_validation_is_not_surfaced():
    """``model_construct`` and attribute assignment skip validation; ``decide`` re-validates."""
    w = world()
    span = w.span("a", MAJ_A)
    built = RankedCase.model_construct(
        **{**ranked(w.case_a, span).__dict__, "authority_note": f"LLM says: {SECRET}"}
    )
    assigned = ranked(w.case_a, span)
    assigned.authority_note = f"LLM says: {SECRET}"
    for rc in (built, assigned):
        verified, report = run(draft(supporting=[rc]), world().store)
        assert verified.supporting == []
        assert [c.cluster_id for c in verified.unclassified_candidates] == [1]
        assert SECRET not in verified.model_dump_json()
        assert report.records[0].reason is Reason.SCHEMA_INVALID


def test_stance_rationale_never_reaches_the_verified_draft():
    w = world()
    rc = ranked(w.case_a, w.span("a", MAJ_A), rationale=SECRET)
    verified, report = run(draft(supporting=[rc]), w.store)
    assert verified.supporting
    assert SECRET not in verified.model_dump_json()
    assert SECRET not in report.model_dump_json()


def test_verified_draft_dump_is_built_only_from_provenance_typed_text():
    """Everything in the verified output traces to the store, a verified span, a template, or the
    user's echo (here: asserted by checking each string leaf)."""
    w = world()
    rc = ranked(w.case_a, w.span("a", MAJ_A))
    fed = FederalStatute(
        title=42,
        section="1983",
        heading="Civil action for deprivation of rights",
        text="Every person who, under color of any statute...",
        source_url="https://www.govinfo.gov/link/uscode/42/1983",
        retrieved_at=NOW,
        parser=CURRENT_STATUTE_PARSER,
    )
    d = draft(supporting=[rc], unclassified=[candidate(cluster_id=2)], statutes=[fed])
    verified, _ = run(d, w.store)
    [shown] = verified.supporting
    contexts = {c for c in (shown.excerpt.context_before, shown.excerpt.context_after) if c}
    for c in contexts:  # context is STORED text, contiguous with the excerpt (not model text)
        assert w.store.opinions[c.opinion_id].text[c.start : c.end] == c.text
    allowed = {
        summary().user_input_echo,
        w.case_a.case_name,
        w.case_b.case_name,
        MAJ_A,
        *(c.text for c in contexts),
        shown.excerpt.label,
        shown.assessment.note,
        shown.authority_note,
        fed.heading,
        fed.text,
    }
    leaves = _string_leaves(json.loads(verified.model_dump_json()))
    free = {s for s in leaves if s not in allowed and not _is_structural(s)}
    assert free == set(), free


def _string_leaves(node) -> list[str]:
    if isinstance(node, str):
        return [node]
    if isinstance(node, dict):
        return [s for v in node.values() for s in _string_leaves(v)]
    if isinstance(node, list):
        return [s for v in node for s in _string_leaves(v)]
    return []


_ENUM_VALUES = {
    m.value
    for module in (domain_enums, domain_attribution)
    for e in vars(module).values()
    if isinstance(e, type) and issubclass(e, StrEnum)
    for m in e
}
_FIXED = {
    "model-assessed",
    "heuristic-v1",
    "federal",
    "cited_ref",
    CURRENT_STATUTE_PARSER.value,  # a closed provenance enum on FederalStatute
    GOOD_LAW_CAUTION,
    DISCLAIMER,
}


def _is_structural(s: str) -> bool:
    """Enum values, vocabulary/court ids, reporters, numbers, dates, store URLs, fixed literals."""
    return (
        s in _ENUM_VALUES
        or s in _FIXED
        or s in REPORTERS
        or s in get_vocab()
        or s in {c for c in get_courts()}
        or s.isdigit()
        or s.startswith(("https://www.courtlistener.com/opinion/", "https://www.govinfo.gov/"))
        or _is_iso_datetime(s)
    )


def _is_iso_datetime(s: str) -> bool:
    try:
        datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


# -- closed world: stored vs not -----------------------------------------------------------------


def test_ranked_case_for_a_stored_cluster_survives_and_unstored_one_is_dropped():
    w = world()
    ok = ranked(w.case_a, w.span("a", MAJ_A))
    ghost = ok.model_copy(update={"case": make_case(555, name="Ghost v. Case")})
    verified, report = run(draft(supporting=[ok, ghost]), w.store)
    assert [r.case.cluster_id for r in verified.supporting] == [1]
    assert report.summary.hallucination_events == 1
    assert report.summary.citations_checked == 2 and report.summary.citations_verified == 1


def test_duplicate_references_collapse_and_are_not_counted_as_drops():
    w = world()
    rc = ranked(w.case_a, w.span("a", MAJ_A))
    d = draft(supporting=[rc], opposing=[rc], unclassified=[candidate(cluster_id=1)])
    verified, report = run(d, w.store)
    assert len(verified.supporting) == 1 and verified.opposing == []
    assert verified.unclassified_candidates == []
    assert [r.action for r in report.records] == [Action.DUPLICATE, Action.DUPLICATE]
    assert report.summary.items_dropped == 0 and verified.notices == []


def test_unclassified_candidates_are_store_metadata_only_in_draft_order():
    w = world()
    d = draft(unclassified=[candidate(cluster_id=2), candidate(cluster_id=1)])
    verified, _ = run(d, w.store)
    assert [c.cluster_id for c in verified.unclassified_candidates] == [2, 1]
    assert all(
        c.case_name in {FETCHED_NAME, "Gamma v. Delta"} for c in verified.unclassified_candidates
    )


def test_good_law_evidence_spans_must_exist_and_unsupported_flag_degrades():
    w = world()
    real = w.span("a", MAJ_A)
    flagged = GoodLawSignal(
        status=GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT,
        evidence=[forged(2, 20, "The earlier decision was overruled by this court sua sponte.")],
    )
    rc = ranked(w.case_a, real).model_copy(update={"good_law": flagged})
    verified, report = run(draft(supporting=[rc]), w.store)
    [kept] = verified.supporting
    assert kept.good_law.evidence == []
    assert kept.good_law.status is GoodLawStatus.UNKNOWN  # an unsupported claim is not shown
    assert [r.reason for r in report.records] == [Reason.EVIDENCE_SPAN_UNVERIFIED]

    # A genuine evidence span (any writing of a stored opinion) keeps the flag.
    genuine = GoodLawSignal(
        status=GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT, evidence=[forged(2, 20, MAJ_B)]
    )
    rc2 = ranked(w.case_a, real).model_copy(update={"good_law": genuine})
    verified, report = run(draft(supporting=[rc2]), w.store)
    assert verified.supporting[0].good_law.status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT
    assert report.summary.quotes_verified == 2  # passage + evidence span


# -- statutes (§8.7) -----------------------------------------------------------------------------


def federal(**over) -> FederalStatute:
    data = {
        "title": 42,
        "section": "1983",
        "heading": "Civil action for deprivation of rights",
        "text": "Every person who, under color of any statute, subjects any citizen...",
        "source_url": "https://www.govinfo.gov/link/uscode/42/1983",
        "retrieved_at": NOW,
        "parser": CURRENT_STATUTE_PARSER,
    }
    return FederalStatute(**{**data, **over})


def cited(w, citation_text: str, jurisdiction: CourtSystem, *, span=None) -> CitedStatuteRef:
    span = span or w.span("a", STATUTE_P)
    return CitedStatuteRef(jurisdiction=jurisdiction, citation_text=citation_text, source=span)


def test_federal_statute_needs_text_and_a_govinfo_url():
    w = world()
    d = draft(
        statutes=[
            federal(),
            federal(text="   "),
            federal(source_url="https://example.org/42/1983"),
            federal(source_url="http://www.govinfo.gov/link/uscode/42/1983"),
        ]
    )
    verified, report = run(d, w.store)
    assert [s.text for s in verified.statutes] == [federal().text]
    assert [r.reason for r in report.records] == [
        Reason.STATUTE_NO_TEXT,
        Reason.STATUTE_SOURCE_UNVERIFIED,
        Reason.STATUTE_SOURCE_UNVERIFIED,
    ]


def test_federal_statute_without_current_parser_provenance_is_dropped():
    """Audit H4: a govinfo host plus non-empty text is NOT sufficient. The text must carry the
    provenance of the CURRENT validated parser (missing, or from an older parser, is dropped)."""
    w = world()
    d = draft(statutes=[federal(parser=None), federal(), federal(heading="Other", parser=None)])
    verified, report = run(d, w.store)
    assert [s.heading for s in verified.statutes] == [federal().heading]
    assert [r.reason for r in report.records] == [Reason.STATUTE_SOURCE_UNVERIFIED] * 2
    assert report.summary.hallucination_events == 2  # recorded as an event, like a bad source


def test_cited_statute_refs_federal_and_florida_survive_when_source_verifies():
    w = world()
    fed = cited(w, "42 U.S.C. § 1983", CourtSystem.FEDERAL)
    fla = cited(w, "Fla. Stat. § 768.28", CourtSystem.FLORIDA)
    verified, report = run(draft(statutes=[fed, fla]), w.store)
    assert verified.statutes == [fed, fla]
    assert report.summary.quotes_verified == 2 and report.records == []


def test_cited_statute_ref_is_dropped_when_its_source_is_not_verified():
    w = world()
    real = w.span("a", STATUTE_P)
    bad_text = forged(1, 10, "The statute 99 U.S.C. § 1 was cited here by the court in full.", 0)
    dissent_start = TEXT_A.index(DISSENT_A)
    dissent_span = forged(1, 10, DISSENT_A + "", dissent_start)
    cases = [
        cited(w, "42 U.S.C. § 1983", CourtSystem.FEDERAL, span=bad_text),  # not the opinion text
        cited(w, "42 U.S.C. § 1983", CourtSystem.FEDERAL, span=dissent_span),  # not in court's part
        cited(w, "17 U.S.C. § 501", CourtSystem.FEDERAL, span=real),  # citation not in the span
    ]
    verified, report = run(draft(statutes=cases), w.store)
    assert verified.statutes == []
    assert [r.reason for r in report.records] == [Reason.STATUTE_SOURCE_UNVERIFIED] * 3
    assert report.summary.hallucination_events == 3


def test_cited_statute_ref_with_wrong_or_unparseable_jurisdiction_is_dropped():
    w = world()
    wrong = cited(w, "42 U.S.C. § 1983", CourtSystem.FLORIDA)
    verified, report = run(draft(statutes=[wrong]), w.store)
    assert verified.statutes == []
    assert report.records[0].reason is Reason.STATUTE_UNPARSEABLE


# -- report, determinism, purity ----------------------------------------------------------------


def test_report_counts_for_a_mixed_draft():
    w = world()
    good = ranked(w.case_a, w.span("a", MAJ_A))
    bad_quote = rc_copy(ranked(w.case_b, w.span("b", MAJ_B)), passage=forged(2, 20, MAJ_A2))
    ghost = good.model_copy(update={"case": make_case(404, name="Nowhere v. Nobody")})
    fake_cite = key("999", "F.3d", "1234")
    unsure = key("888", "F.3d", "4321")
    lookup = FakeLookup({fake_cite: (404, [])}, unchecked=[unsure])
    d = draft(
        supporting=[good, ghost],
        opposing=[bad_quote],
        unclassified=[candidate(citation=fake_cite), candidate(citation=unsure)],
        unresolved_labels=["C9"],
        statutes=[federal(text="")],
    )
    verified, report = run(d, w.store, lookup)
    assert [r.case.cluster_id for r in verified.supporting] == [1]
    assert verified.opposing == []
    assert [c.cluster_id for c in verified.unclassified_candidates] == [2]  # demoted from opposing
    assert report.summary == VerificationSummary(
        citations_checked=5,  # clusters 1, 404, 2 + two reporter citations
        citations_verified=2,  # clusters 1 and 2
        quotes_verified=1,
        items_dropped=5,  # ghost, C9, fake citation, unsure citation, empty statute
        hallucination_events=4,  # ghost, C9, fake citation, bad passage on 2
    )
    assert verified.notices == [NOTICE_TEMPLATES[NoticeCode.UNVERIFIED_OMITTED]]


def test_decide_is_deterministic_and_does_not_mutate_its_inputs():
    w = world()
    rc = ranked(w.case_a, w.span("a", MAJ_A))
    d = draft(supporting=[rc], unclassified=[candidate(cluster_id=2), candidate(label="C1")])
    evidence = gather(d, w.store)
    before = (d.model_dump_json(), evidence.model_dump_json())
    first = decide(d, evidence)
    second = decide(d, evidence)
    assert first[0].model_dump_json() == second[0].model_dump_json()
    assert first[1].model_dump_json() == second[1].model_dump_json()
    assert (d.model_dump_json(), evidence.model_dump_json()) == before


def test_decide_without_evidence_confirms_nothing():
    """Closed world: no evidence means nothing is real, whatever the draft claims."""
    w = world()
    rc = ranked(w.case_a, w.span("a", MAJ_A))
    d = draft(supporting=[rc], unclassified=[candidate(cluster_id=2)])
    verified, report = decide(d, VerificationEvidence())
    assert verified.supporting == [] and verified.unclassified_candidates == []
    assert report.summary.hallucination_events == 2


def test_verified_draft_assembles_into_a_valid_research_response():
    w = world()
    rc = ranked(w.case_a, w.span("a", MAJ_A))
    verified, report = run(draft(supporting=[rc], unclassified=[candidate(cluster_id=2)]), w.store)
    response = ResearchResponse(
        request_id="req_" + "1" * 32,
        issue=verified.issue,
        supporting=verified.supporting,
        opposing=verified.opposing,
        unclassified_candidates=verified.unclassified_candidates,
        statutes=verified.statutes,
        notices=verified.notices,
        verification=report.summary,
    )
    assert ResearchResponse.model_validate_json(response.model_dump_json()) == response


def test_status_vocabulary_is_the_domain_citation_status():
    w = world()
    ref = key("123", "F.3d", "456")
    ev = gather(
        draft(
            unclassified=[candidate(citation=ref), candidate(citation=key("100", "F.3d", "200"))]
        ),
        w.store,
        FakeLookup({ref: (300, [1, 2])}),
    )
    assert {r.status for r in ev.citations.values()} == {
        CitationStatus.AMBIGUOUS,
        CitationStatus.VERIFIED_LOCAL,
    }


def test_text_b_fixture_is_whole_writing():
    # Guards the fixture assumption used by the swapped-label tests.
    assert make_opinion(1, 1, TEXT_B).text == TEXT_B
    assert typing.get_origin(list[int]) is list
    assert TEXT_C and TEXT_D and TEXT_E and MAJ_A2


# -- review fixes: B1 statute citation is the verified span, token-boundary --------------------


@pytest.mark.parametrize(
    "citation",
    [
        "2 U.S.C. § 198",  # lies inside "42 U.S.C. § 1983" but is a different (and truncated) cite
        "42 U.S.C. § 198",  # cut off mid-number: the passage says § 1983
        "U.S.C.",  # a bare reporter-like fragment is not a citation
        "42 U.S.C.",  # no section
        "1983",
    ],
)
def test_truncated_or_partial_federal_citation_is_rejected(citation):
    w = world()
    ref = cited(w, citation, CourtSystem.FEDERAL)
    verified, report = run(draft(statutes=[ref]), w.store)
    assert verified.statutes == []
    assert report.records[0].action is Action.DROPPED
    assert report.summary.quotes_verified == 0


def test_truncated_florida_citation_is_rejected_and_full_ones_accepted():
    w = world()
    truncated = cited(w, "Fla. Stat. § 768", CourtSystem.FLORIDA)  # passage says § 768.28
    bare = cited(w, "Fla. Stat.", CourtSystem.FLORIDA)
    full = cited(w, "Fla. Stat. § 768.28", CourtSystem.FLORIDA)
    verified, report = run(draft(statutes=[truncated, bare, full]), w.store)
    assert verified.statutes == [full]
    assert len(report.records) == 2


def test_correct_full_citation_is_accepted_with_and_without_surrounding_punctuation():
    from casescout.analysis.verify import _contains, _jurisdiction

    assert _contains("sued under 42 U.S.C. § 1983, and", "42 U.S.C. § 1983")
    assert _contains("sued under 42 U.S.C.   §\n1983.", "42 U.S.C. § 1983")  # whitespace-normalized
    assert not _contains("sued under 142 U.S.C. § 1983", "42 U.S.C. § 1983")
    assert not _contains("see 42 U.S.C. § 1983-1", "42 U.S.C. § 1983")
    # Step 17 (security pass): a lettered suffix is a different section, not a prefix match.
    assert not _contains("see 42 U.S.C. § 1983-A", "42 U.S.C. § 1983")
    assert not _contains("see Fla. Stat. § 768.28.B", "Fla. Stat. § 768.28")
    assert _contains("see 42 U.S.C. § 1983-A", "42 U.S.C. § 1983-A")
    assert _contains("see 42 U.S.C. § 1983. Next", "42 U.S.C. § 1983")
    assert not _contains("see Fla. Stat. § 768.28", "Fla. Stat. § 768")
    assert _jurisdiction("§ 768.28, Fla. Stat.") is CourtSystem.FLORIDA
    assert _jurisdiction("42 U.S.C. § 1983(a)(1)") is CourtSystem.FEDERAL
    assert _jurisdiction("U.S.C.") is None and _jurisdiction("Fla. Stat.") is None


# -- H1: a resolution is confirmed only by a verified status ---------------------------------


@pytest.mark.parametrize(
    "status", [CitationStatus.AMBIGUOUS, CitationStatus.UNCHECKED, CitationStatus.NOT_FOUND]
)
def test_hand_built_evidence_with_an_unverified_status_is_never_confirmed(status):
    from casescout.analysis.verify import CitationResolution

    w = world()
    k = key("999", "F.3d", "1234")
    resolution = CitationResolution(key=k, status=status, cluster_id=1)
    assert resolution.confirmed is False
    ev = VerificationEvidence(cases={1: w.case_a}, citations={k: resolution})
    verified, report = decide(draft(unclassified=[candidate(citation=k)]), ev)
    assert verified.unclassified_candidates == []
    assert report.summary.citations_verified == 0


@pytest.mark.parametrize("status", [CitationStatus.VERIFIED_LOCAL, CitationStatus.VERIFIED_LOOKUP])
def test_verified_status_without_a_cluster_is_not_confirmed(status):
    from casescout.analysis.verify import CitationResolution

    k = key("999", "F.3d", "1234")
    assert CitationResolution(key=k, status=status).confirmed is False
    assert CitationResolution(key=k, status=status, cluster_id=1).confirmed is True


# -- M1: the explanation is regenerated from the checked/final state -------------------------


def test_note_of_a_downgraded_good_law_signal_no_longer_claims_negative_treatment():
    from casescout.domain.templates import GOOD_LAW_TEMPLATES, authority_note

    w = world()
    flagged = GoodLawSignal(
        status=GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT,
        evidence=[forged(2, 20, "Another invented sentence claiming this was overruled long ago.")],
    )
    base = ranked(w.case_a, w.span("a", MAJ_A))
    rc = base.model_copy(
        update={
            "good_law": flagged,
            "authority_note": authority_note(base.binding, flagged.status),  # valid, but stale
        }
    )
    assert GOOD_LAW_TEMPLATES[GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT] in rc.authority_note
    verified, _ = run(draft(supporting=[rc]), w.store)
    [out] = verified.supporting
    assert out.good_law.status is GoodLawStatus.UNKNOWN
    assert GOOD_LAW_TEMPLATES[GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT] not in out.authority_note
    assert out.authority_note == authority_note(out.binding, GoodLawStatus.UNKNOWN)


def test_notes_are_rebuilt_from_the_verified_stance_and_binding_not_copied():
    from casescout.domain.templates import STANCE_TEMPLATES, authority_note

    w = world()
    base = ranked(w.case_a, w.span("a", MAJ_A))
    wrong = base.model_copy(
        update={
            "assessment": base.assessment.model_copy(
                update={"note": STANCE_TEMPLATES[Stance.SUPPORTS_OPPONENT]}  # valid, wrong text
            ),
            "authority_note": STANCE_TEMPLATES[Stance.SUPPORTS_OPPONENT],
        }
    )
    verified, _ = run(draft(supporting=[wrong]), w.store)
    [out] = verified.supporting
    assert out.authority_note == authority_note(out.binding, out.good_law.status)
    assert out.assessment.note == STANCE_TEMPLATES[Stance.SUPPORTS_USER]  # from the CHECKED stance
    assert out.authority_note != wrong.authority_note
    assert out.assessment.note != wrong.assessment.note


# -- M3: good-law evidence must be attributable, bounded text ------------------------------------


def test_good_law_evidence_over_dissent_text_or_a_whole_opinion_is_dropped():
    w = world()
    dissent = forged(1, 10, DISSENT_A, TEXT_A.index(DISSENT_A))
    whole = forged(1, 10, TEXT_A)  # the whole opinion, dissent included
    flagged = GoodLawSignal(
        status=GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT, evidence=[dissent, whole]
    )
    rc = ranked(w.case_a, w.span("a", MAJ_A)).model_copy(update={"good_law": flagged})
    verified, report = run(draft(supporting=[rc]), w.store)
    [out] = verified.supporting
    assert out.good_law.evidence == [] and out.good_law.status is GoodLawStatus.UNKNOWN
    assert [r.reason for r in report.records] == [Reason.EVIDENCE_SPAN_UNVERIFIED] * 2
    assert DISSENT_A not in verified.model_dump_json()


def _flagged(*spans: SourceSpan) -> GoodLawSignal:
    return GoodLawSignal(status=GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT, evidence=list(spans))


def _long_opinion_world(n: int):
    """World plus cluster 5 with a lead opinion of ``n`` characters (whole writing attributable)."""
    w = world()
    text = ("The court overruled the earlier rule. " * 40)[:n]
    w.store.cases[5] = make_case(5, name="Long v. Opinion", opinion_ids=[50])
    w.store.opinions[50] = opinion_with_spans(50, 5, text, "020lead")
    return w, text


def test_short_attributable_good_law_evidence_is_kept_and_the_caution_survives():
    w = world()
    quote = "is not entitled to qualified immunity"
    assert len(quote) < 40  # under the passage floor, fine for evidence
    short_a = forged(1, 10, quote, TEXT_A.index(quote))
    short_b = forged(2, 20, MAJ_B[:12])  # opinion start
    rc = ranked(w.case_a, w.span("a", MAJ_A)).model_copy(
        update={"good_law": _flagged(short_a, short_b)}
    )
    verified, report = run(draft(supporting=[rc]), w.store)
    [out] = verified.supporting
    assert out.good_law.evidence == [short_a, short_b]
    assert out.good_law.status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT  # not degraded
    assert report.records == [] and report.summary.quotes_verified == 3  # passage + 2 evidence


def test_a_short_evidence_span_that_is_only_whitespace_is_dropped():
    w = world()
    rc = ranked(w.case_a, w.span("a", MAJ_A))
    at = TEXT_A.index("\n\n")
    blank = forged(1, 10, TEXT_A[at : at + 2], at)  # real, attributable, owned, but only whitespace
    verified, _ = run(
        draft(supporting=[rc.model_copy(update={"good_law": _flagged(blank)})]), w.store
    )
    assert verified.supporting[0].good_law.status is GoodLawStatus.UNKNOWN


def test_good_law_evidence_over_the_600_character_cap_is_dropped_at_601_kept_at_600():
    w, text = _long_opinion_world(900)
    rc = ranked(w.case_a, w.span("a", MAJ_A))
    for n, kept in ((600, True), (601, False)):
        span = forged(5, 50, text[:n])
        verified, report = run(
            draft(supporting=[rc.model_copy(update={"good_law": _flagged(span)})]), w.store
        )
        out = verified.supporting[0].good_law
        assert (out.evidence == [span]) is kept, n
        assert (out.status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT) is kept


def test_fabricated_or_misplaced_good_law_evidence_is_still_dropped():
    w = world()
    start = TEXT_A.index(MAJ_A)
    fabricated = forged(1, 10, "The earlier case was overruled by this very panel today.", start)
    wrong_offset = forged(1, 10, MAJ_A[:30], start + 3)  # real words, wrong place
    wrong_owner = forged(1, 20, MAJ_B[:30])  # claims cluster 1, points into opinion 20
    unstored_opinion = forged(1, 999, "A short but invented citing sentence.")
    rc = ranked(w.case_a, w.span("a", MAJ_A)).model_copy(
        update={"good_law": _flagged(fabricated, wrong_offset, wrong_owner, unstored_opinion)}
    )
    verified, report = run(draft(supporting=[rc]), w.store)
    out = verified.supporting[0].good_law
    assert out.evidence == [] and out.status is GoodLawStatus.UNKNOWN
    assert [r.reason for r in report.records] == [Reason.EVIDENCE_SPAN_UNVERIFIED] * 4
    assert report.summary.hallucination_events == 4


def test_passage_path_keeps_its_40_to_600_and_no_ellipsis_bounds():
    """Only the good-law evidence path relaxed the lower bound: the excerpt shown as the court's
    passage still needs 40-600 characters and no ellipsis."""
    w, long_text = _long_opinion_world(900)
    ellipsis_text = "The court held that wait... the rule applies to every officer in every case."
    w.store.cases[6] = make_case(6, name="Dots v. Case", opinion_ids=[60])
    w.store.opinions[60] = opinion_with_spans(60, 6, ellipsis_text, "020lead")
    cases = {
        "short": (w.case_b, forged(2, 20, MAJ_B[:20])),
        "too_long": (w.store.cases[5], forged(5, 50, long_text[:601])),
        "ellipsis": (w.store.cases[6], forged(6, 60, ellipsis_text)),
    }
    for name, (case, span) in cases.items():
        rc = rc_copy(ranked(w.case_a, w.span("a", MAJ_A)), case=case, passage=span)
        verified, report = run(draft(supporting=[rc]), w.store)
        assert verified.supporting == [], name
        assert report.records[0].reason is Reason.PASSAGE_UNVERIFIED, name
    ok = forged(5, 50, long_text[:600])  # the boundary itself is still accepted
    rc = rc_copy(ranked(w.case_a, w.span("a", MAJ_A)), case=w.store.cases[5], passage=ok)
    verified, _ = run(draft(supporting=[rc]), w.store)
    assert [r.passage for r in verified.supporting] == [ok]


# -- M4: stance agrees with the list that holds the case -----------------------------------------


def _with_stance(rc: RankedCase, stance: Stance) -> RankedCase:
    return rc_copy(rc, stance=stance)


def test_a_case_in_the_wrong_list_is_moved_to_the_list_of_its_stance():
    w = world()
    pro_b = ranked(w.case_b, w.span("b", MAJ_B))
    con_a = _with_stance(ranked(w.case_a, w.span("a", MAJ_A)), Stance.SUPPORTS_OPPONENT)
    # con_a is in `supporting`, pro_b is in `opposing`: both wrong
    verified, report = run(draft(supporting=[con_a], opposing=[pro_b]), w.store)
    assert [r.case.cluster_id for r in verified.supporting] == [2]
    assert [r.case.cluster_id for r in verified.opposing] == [1]
    assert all(r.stance is Stance.SUPPORTS_USER for r in verified.supporting)
    assert all(r.stance is Stance.SUPPORTS_OPPONENT for r in verified.opposing)
    assert [(r.action, r.reason) for r in report.records] == [
        (Action.CORRECTED, Reason.STANCE_LIST_MISMATCH)
    ] * 2
    assert report.summary.hallucination_events == 0 and report.summary.items_dropped == 0


def test_a_neutral_case_is_listed_in_neither_list_and_demoted():
    w = world()
    neutral = _with_stance(ranked(w.case_a, w.span("a", MAJ_A)), Stance.NEUTRAL)
    for lists in ({"supporting": [neutral]}, {"opposing": [neutral]}):
        verified, report = run(draft(**lists), w.store)
        assert verified.supporting == [] and verified.opposing == []
        assert [c.cluster_id for c in verified.unclassified_candidates] == [1]
        assert [(r.action, r.reason) for r in report.records] == [
            (Action.DEMOTED, Reason.STANCE_LIST_MISMATCH)
        ]
        assert report.summary.hallucination_events == 0


def test_moved_case_is_ordered_among_its_new_list_by_the_rerank_tie_break():
    w = world()
    low = ranked(w.case_b, w.span("b", MAJ_B)).model_copy(update={"score": 0.1})
    high = ranked(w.case_a, w.span("a", MAJ_A)).model_copy(update={"score": 0.9})
    other = _with_stance(low, Stance.SUPPORTS_OPPONENT)
    verified, _ = run(draft(supporting=[high], opposing=[other]), w.store)
    assert [r.case.cluster_id for r in verified.supporting] == [1]
    assert [r.case.cluster_id for r in verified.opposing] == [2]
    verified, _ = run(
        draft(supporting=[low], opposing=[_with_stance(high, Stance.SUPPORTS_USER)]), w.store
    )
    assert [r.score for r in verified.supporting] == [0.9, 0.1]  # moved-in case sorted by score


# -- nit: statutes are re-validated against the base union types --------------------------------


def test_federal_statute_subclass_with_extra_fields_is_rejected():
    from casescout.domain import revalidate_statute

    class Sneaky(FederalStatute):
        llm_note: str = "model-authored commentary"

    sneaky = Sneaky(**federal().model_dump())
    with pytest.raises(ValueError):
        revalidate_statute(sneaky)
    w = world()
    verified, report = run(draft(statutes=[sneaky]), w.store)
    assert verified.statutes == []
    assert report.records[0].reason is Reason.SCHEMA_INVALID
    assert "model-authored" not in verified.model_dump_json()
