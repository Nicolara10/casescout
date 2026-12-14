"""Writing attribution (ARCHITECTURE §8.3 step 2, §8.6 tests 4/4b). Default is *nothing*."""

from __future__ import annotations

import time

import pytest

from casescout.domain import Span
from casescout.ingest import attributable_spans, normalize_text
from casescout.ingest.attribution import _is_court_start, _is_separate_writing

MAJORITY = "The district court dismissed the complaint, and we affirm for the reasons below."
DISSENT_BODY = "I would reverse because the plaintiff plainly stated a claim."


def lead_spans(text: str) -> list[Span]:
    """Attribution of ``text`` filed as a typed ``020lead`` record (the only way to get a span)."""
    return attributable_spans("020lead", text)


def combined_spans(text: str) -> list[Span]:
    """Attribution of ``text`` filed as an untyped ``010combined`` record: always nothing."""
    return attributable_spans("010combined", text)


def _doc(*paragraphs: str) -> str:
    return normalize_text("\n\n".join(paragraphs))


def _span_text(text: str, spans: list[Span]) -> str:
    assert len(spans) == 1
    return text[spans[0].char_start : spans[0].char_end]


# -- by opinion type ---------------------------------------------------------------------------


@pytest.mark.parametrize("type_", ["020lead", "015unamimous"])
def test_lead_and_unanimous_are_wholly_attributable(type_):
    text = _doc(MAJORITY, "More reasoning.")
    assert attributable_spans(type_, text) == [Span(char_start=0, char_end=len(text))]


@pytest.mark.parametrize(
    "type_",
    [
        "030concurrence",
        "035concurrenceinpart",
        "040dissent",
        "050addendum",
        "060remittitur",
        "070rehearing",
        "080onthemerits",
        "090onmotiontostrike",
        "100trialcourt",
        "unrecognized",
        "999made-up",
        "",
    ],
)
def test_every_other_type_has_no_attributable_text(type_):
    # even text that *looks* like a court opinion is not attributable outside lead/unanimous/combined
    text = _doc("PER CURIAM.", MAJORITY, "SMITH, J., dissenting.", DISSENT_BODY)
    assert attributable_spans(type_, text) == []


def test_plurality_is_attributed_like_a_court_writing_for_a_labelled_display():
    text = _doc(MAJORITY, "More reasoning.")
    spans = attributable_spans("025plurality", text)
    assert spans and spans == attributable_spans("020lead", text)  # shown only labelled (18d)


def test_empty_text_has_no_spans():
    assert attributable_spans("020lead", "") == []
    assert combined_spans("  \n ") == []


# -- combined records are NEVER authority; typed records are cut at the first cue --------------


def test_a_lead_record_is_cut_at_the_first_separate_writing():
    text = _doc(
        "Counsel for Appellant.", "PER CURIAM.", MAJORITY, "SMITH, J., dissenting.", DISSENT_BODY
    )
    body = _span_text(text, lead_spans(text))
    assert body.endswith("below.") and MAJORITY in body
    assert DISSENT_BODY not in body and "dissenting" not in body


@pytest.mark.parametrize(
    "doc",
    [
        ("PER CURIAM.", MAJORITY, "SMITH, J., dissenting.", DISSENT_BODY),
        (MAJORITY, "SMITH, J., dissenting.", DISSENT_BODY),
        ("SMITH, J., dissenting.", DISSENT_BODY, "PER CURIAM.", MAJORITY),
        ("PER CURIAM.", MAJORITY),
        ("PER CURIAM.", MAJORITY, "A separate writing in an unrecognized form.", DISSENT_BODY),
        ("OPINION OF THE COURT", "WELLS, J.", MAJORITY, "BELL, J., dissenting.", DISSENT_BODY),
    ],
)
def test_a_combined_record_never_yields_a_span_whatever_it_looks_like(doc):
    text = _doc(*doc)
    assert combined_spans(text) == []
    assert attributable_spans("unrecognized", text) == []


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ("PER CURIAM:", "ANDERSON, Circuit Judge, concurring:"),
        ("OPINION OF THE COURT", "BELL, J., dissenting."),
        ("JUSTICE KENNEDY delivered the opinion of the Court.", "JUSTICE SCALIA, dissenting."),
        (
            "Justice Stevens delivered the opinion of the court.",
            "Justice Breyer, with whom Justice Souter joins, dissenting.",
        ),
        (
            "TJOFLAT, Circuit Judge:",
            "WILSON, Circuit Judge, concurring in part and dissenting in part:",
        ),
        ("WELLS, J.", "ANSTEAD, J., specially concurring."),
        ("PARIENTE, C.J.", "LEWIS, J., concurring in result only."),
        ("Per Curiam.", "JONES, Senior District Judge, dissenting."),
        ("PER CURIAM.", "DISSENTING OPINION"),
        ("PER CURIAM.", "CONCURRING OPINION OF JUDGE ROE"),
        ("PER CURIAM.", "LEWIS, J., concurring specially."),
        ("PER CURIAM.", "LEWIS, J., specially concurring."),
        ("PER CURIAM.", "X, J., dissenting with opinion."),
        ("PER CURIAM.", "X, J., concurring with an opinion:"),
        ("PER CURIAM.", "X, J., concurring only."),
        ("PER CURIAM.", "HULL, Circuit Judge, Dissenting:"),
        ("PER CURIAM.", "HULL, Circuit Judge, DISSENTING:"),
        ("PER CURIAM.", "DISSENTING:"),
        ("PER CURIAM.", "CONCURRING:"),
        ("PER CURIAM.", "Pariente, J., Concurring in Part and Dissenting in Part."),
        ("PER CURIAM.", "QUINCE, J., concurring in result only with opinion."),
    ],
)
def test_marker_styles_end_a_lead_record_and_a_leading_syllabus_is_stripped(start, end):
    text = _doc("Syllabus: holdings below.", start, MAJORITY, end, DISSENT_BODY)
    body = _span_text(text, lead_spans(text))
    assert MAJORITY in body
    assert DISSENT_BODY not in body and "Syllabus" not in body


def test_a_lead_without_any_marker_stays_whole():
    # (the cue scan, not a missing start marker, is what restricts a typed record)
    text = _doc("PER CURIAM.", MAJORITY, "A separate writing in an unrecognized form.")
    assert lead_spans(text) == [Span(char_start=0, char_end=len(text))]


def test_a_dissent_before_any_court_text_leaves_a_lead_with_nothing():
    text = _doc("SMITH, J., dissenting.", DISSENT_BODY, "PER CURIAM.", MAJORITY)
    assert lead_spans(text) == []


def test_a_lead_is_cut_at_the_first_of_several_separate_writings():
    text = _doc(
        "PER CURIAM.", MAJORITY, "ROE, J., concurring.", "My view.", "DOE, J., dissenting.", "No."
    )
    body = _span_text(text, lead_spans(text))
    assert "My view" not in body and "No." not in body and MAJORITY in body


# -- the court's own prose is not mistaken for a marker ----------------------------------------


@pytest.mark.parametrize(
    "paragraph",
    [
        "Justice Brennan, dissenting in Smith, argued that the rule was unworkable.",
        "The dissent contends that we are wrong; we disagree.",
        "As Judge Friendly noted, concurring opinions do not bind us.",
        "SMITH argued the point in a dissenting brief, which the panel rejected.",
        "In his concurring opinion, Judge Roe wrote at length about standing.",
        "We therefore join the dissent of Justice Harlan in Poe v. Ullman.",
    ],
)
def test_majority_prose_is_not_a_separate_writing_marker(paragraph):
    assert not _is_separate_writing(paragraph)
    text = _doc(
        "PER CURIAM.",
        MAJORITY,
        paragraph,
        "More majority reasoning.",
        "BELL, J., dissenting.",
        "No.",
    )
    body = _span_text(text, lead_spans(text))
    assert paragraph in body and "More majority reasoning." in body


@pytest.mark.parametrize(
    "paragraph",
    [
        "Per curiam opinions are rarely signed.",
        "The opinion of the court below is reproduced in the appendix.",
        "Judge Smith delivered the opinion in the trial court.",
    ],
)
def test_ordinary_prose_is_not_a_court_start_marker(paragraph):
    assert not _is_court_start(paragraph)


def test_markers_inside_a_paragraph_count_too():
    # the H2 fix: a cue after a sentence end INSIDE a paragraph (a folded <br>) ends the span
    text = _doc(MAJORITY + " SMITH, J., dissenting. " + DISSENT_BODY)
    assert _span_text(text, lead_spans(text)) == MAJORITY


# -- hostile input stays bounded ---------------------------------------------------------------


def test_hostile_inputs_are_handled_in_bounded_time():
    # Each pathological input must yield no attributable span. The per-input ceiling is a generous
    # anti-hang backstop only (10 s absorbs a slow/loaded CI runner); the real anti-backtracking
    # guarantee is the machine-independent scaling check in the next test.
    hostile = [
        "A, J., " * 40000,  # many title-like tokens in one huge paragraph
        ("A" * 80 + ", J., " + "x" * 120 + " concurring ") * 2000,  # near-matches that never end
        "\n\n".join(["JUSTICE " + "A " * 60 + "concurring"] * 3000),
        "\n\n".join(["PER CURIAM"] * 20000),  # starts without terminators
        "Q" * 500_000,
        "\n\n" * 200_000,
        ("J. " * 100 + "dissenting ") * 2000,
        "'" * 300_000 + "dissenting",
        "\n\n".join(["Smith, J., " + "concurring specially with an opinion " * 40] * 2000),
        "\n\n".join(["A, J., " + "DISSENTING with " * 60] * 3000),
    ]
    for doc in hostile:
        norm = normalize_text(doc)
        t0 = time.perf_counter()
        assert combined_spans(norm) == []
        lead_spans(norm)  # must terminate; the result is irrelevant here
        assert time.perf_counter() - t0 < 10.0  # anti-hang; not a slow-runner tripwire


def test_combined_attribution_scales_sub_quadratically():
    # Catches catastrophic backtracking regardless of machine speed: with 4x the input, a linear
    # scanner takes ~4x the time and a quadratic one ~16x. We assert well under quadratic (< 8x),
    # using the worst near-matching separate-writing pattern and the min of a few runs to damp noise.
    def worst(n: int) -> str:
        unit = "Smith, J., " + "concurring specially with an opinion " * 40
        return normalize_text("\n\n".join([unit] * n))

    def best_time(doc: str) -> float:
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            lead_spans(doc)
            best = min(best, time.perf_counter() - t0)
        return best

    small, big = worst(2000), worst(8000)  # 4x input
    t_small = max(best_time(small), 0.005)  # floor avoids dividing by timer noise
    t_big = best_time(big)
    assert t_big < 8 * t_small, f"attribution scales worse than linear: {t_small=:.4f} {t_big=:.4f}"


def test_truncated_input_is_handled():
    for text in (
        "PER CURIAM",
        "PER CURIAM.",
        "PER CURIAM.\n\nSMITH, J., dissen",
        "SMITH, J.,",
        "J.",
    ):
        lead_spans(text)  # must not raise
    assert combined_spans("PER CURIAM.\n\nSMITH, J., dissen") == []


def test_result_spans_are_valid_for_the_opinion_model():
    from casescout.domain import Opinion

    text = _doc("PER CURIAM.", MAJORITY, "BELL, J., dissenting.", DISSENT_BODY)
    Opinion(
        opinion_id=1,
        cluster_id=1,
        type="020lead",
        text=text,
        attributable_spans=lead_spans(text),
    )


# -- B1: Florida / 11th Cir. separate-writing intros must end the court's span -----------------


def test_special_concurrence_inside_a_lead_is_not_attributable():
    special = "I write separately because the statute of limitations point deserves emphasis."
    text = _doc(
        "PER CURIAM.",
        MAJORITY,
        "LEWIS, J., concurring specially.",
        special,
        "BELL, J., dissenting.",
        DISSENT_BODY,
    )
    body = _span_text(text, lead_spans(text))
    assert MAJORITY in body
    assert special not in body and "concurring" not in body and DISSENT_BODY not in body


@pytest.mark.parametrize(
    "intro",
    [
        "LEWIS, J., concurring specially.",
        "X, J., dissenting with opinion.",
        "HULL, Circuit Judge, Dissenting:",
        "HULL, Circuit Judge, DISSENTING:",
    ],
)
def test_b1_forms_are_detected_as_separate_writings(intro):
    assert _is_separate_writing(intro)


@pytest.mark.parametrize(
    "paragraph",
    [
        "Justice Brennan, dissenting with fervor in Smith, argued otherwise.",
        "LEWIS, J., concurring specially in the earlier decision, wrote that it was wrong.",
        "The concurring judge dissenting only in part would have remanded.",
    ],
)
def test_suffix_widening_does_not_make_prose_a_marker(paragraph):
    assert not _is_separate_writing(paragraph)


# -- M5: whole-writing types are cut at the first separate writing -----------------------------


@pytest.mark.parametrize("type_", ["020lead", "015unamimous"])
def test_whole_writing_types_are_cut_at_a_bundled_dissent(type_):
    text = _doc(MAJORITY, "More reasoning.", "BELL, J., dissenting.", DISSENT_BODY)
    body = _span_text(text, attributable_spans(type_, text))
    assert body == _doc(MAJORITY, "More reasoning.")
    assert DISSENT_BODY not in body


def test_whole_writing_that_is_itself_a_dissent_is_not_attributable():
    text = _doc("BELL, J., dissenting.", DISSENT_BODY)
    assert attributable_spans("020lead", text) == []


def test_whole_writing_without_a_marker_stays_whole():
    text = _doc(MAJORITY, "The dissent below argued otherwise; we disagree.")
    assert attributable_spans("020lead", text) == [Span(char_start=0, char_end=len(text))]


# -- syllabus line that reads as both a start and a separate writing ---------------------------

SYLLABUS = (
    "KENNEDY, J., delivered the opinion of the Court, in which ROBERTS, C.J., joined. "
    "BREYER, J., concurring."
)


def test_a_syllabus_line_that_matches_both_is_never_a_court_start():
    assert _is_separate_writing(SYLLABUS) and not _is_court_start(SYLLABUS)


def test_a_syllabus_line_does_not_become_the_attributable_span():
    text = _doc(SYLLABUS, "Held: the judgment is affirmed.", "BELL, J., dissenting.", DISSENT_BODY)
    assert lead_spans(text) == []  # the roster line is read as a separate-writing cue at offset 0
    real = _doc(SYLLABUS, "PER CURIAM.", MAJORITY, "BELL, J., dissenting.", DISSENT_BODY)
    # the syllabus line is read as the first separate-writing marker, so the real writing after it
    # is not attributed either (the unsafe direction is attributing too much)
    assert lead_spans(real) == []
