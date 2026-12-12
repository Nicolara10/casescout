"""verify_span: the §8.3 matrix (ownership, exact match, bounds, ellipsis, attributable writing)."""

from __future__ import annotations

import pytest

from casescout.analysis.quotes import MAX_QUOTE_CHARS, MIN_QUOTE_CHARS, verify_span
from casescout.domain.normalize import normalize_opinion_text
from casescout.domain.spans import SourceSpan, Span
from ingest_helpers import make_chunk, make_opinion
from stance_helpers import COURT_END, DISSENT_P, MAJ_P1, MAJ_P2, TEXT, build


def test_exact_majority_quote_becomes_source_span():
    opinion, (c0, _c1) = build()
    span = verify_span(1, c0, opinion, MAJ_P1)
    assert isinstance(span, SourceSpan)
    assert (span.cluster_id, span.opinion_id) == (1, 10)
    assert span.text == MAJ_P1 == TEXT[span.start : span.end]


def test_quote_is_normalized_like_stored_text():
    opinion, (c0, _c1) = build()
    fancy = "“" + MAJ_P1[:60].replace("'", "’") + "”"
    # curly quote wrappers are normalized to straight quotes, which are not in the text -> no match
    assert verify_span(1, c0, opinion, fancy) is None
    # but typographic variants INSIDE the quote normalize to the stored straight form
    inner = MAJ_P2.replace("-", "‑").replace(" ", "  ")
    span = verify_span(1, c0, opinion, "  " + inner + "\n")
    assert span is not None and span.text == MAJ_P2
    # a smart-quote/dash text round-trips through the shared normalization
    stored = normalize_opinion_text(
        "The court’s holding — clear and unambiguous — controls this appeal."
    )
    op = make_opinion(5, 2, stored, "020lead", [Span(char_start=0, char_end=len(stored))])
    ch = make_chunk(5, 2, 0, stored)
    got = verify_span(
        2, ch, op, "The court’s holding — clear and unambiguous — controls this appeal."
    )
    assert got is not None and got.text == stored


def test_paragraph_spanning_quote_with_paragraph_break_matches():
    opinion, (c0, _c1) = build()
    both = f"{MAJ_P1[-30:]}\n\n{MAJ_P2[:30]}"
    span = verify_span(1, c0, opinion, both)
    assert span is not None and span.text == both


@pytest.mark.parametrize(
    "quote",
    [
        MAJ_P1.replace("deadly", "lethal"),  # paraphrase
        MAJ_P1 + " Moreover, the sky is blue.",  # extended beyond the text
        "The court holds that all police officers are always immune from every lawsuit ever filed.",
        "",
    ],
)
def test_non_substring_is_rejected(quote):
    opinion, (c0, _c1) = build()
    assert verify_span(1, c0, opinion, quote) is None


@pytest.mark.parametrize("ellipsis", ["…", "..."])
def test_near_match_with_ellipsis_is_rejected(ellipsis):
    opinion, (c0, _c1) = build()
    assert verify_span(1, c0, opinion, f"{MAJ_P1[:50]}{ellipsis}{MAJ_P1[-50:]}") is None
    assert verify_span(1, c0, opinion, f"{MAJ_P1}{ellipsis}") is None


def test_length_bounds():
    opinion, (c0, _c1) = build()
    short = MAJ_P1[: MIN_QUOTE_CHARS - 1]
    assert verify_span(1, c0, opinion, short) is None
    exact = MAJ_P1[: MIN_QUOTE_CHARS + 1]  # no trailing space: normalized length is 41
    assert len(exact) == 41 and verify_span(1, c0, opinion, exact) is not None
    assert verify_span(1, c0, opinion, MAJ_P1[:MIN_QUOTE_CHARS]) is None  # 'deadly ' -> 39 chars
    # 601 chars of a long stored text fail; 600 pass
    long_text = normalize_opinion_text(" ".join(f"word{i}" for i in range(400)))
    op = make_opinion(7, 3, long_text, "020lead", [Span(char_start=0, char_end=len(long_text))])
    ch = make_chunk(7, 3, 0, long_text)
    assert verify_span(3, ch, op, long_text[:MAX_QUOTE_CHARS]) is not None
    assert verify_span(3, ch, op, long_text[: MAX_QUOTE_CHARS + 1]) is None


def test_dissent_quote_is_not_attributable():
    opinion, (c0, c1) = build()
    assert TEXT.find(DISSENT_P) > COURT_END
    assert verify_span(1, c1, opinion, DISSENT_P) is None
    assert verify_span(1, c0, opinion, DISSENT_P) is None  # naming another chunk does not help


def test_dissent_opinion_with_no_attributable_spans():
    opinion = make_opinion(11, 1, TEXT, "040dissent", [])
    chunk = make_chunk(11, 1, 0, TEXT)
    assert verify_span(1, chunk, opinion, MAJ_P1) is None


def test_quote_straddling_court_writing_boundary_is_rejected():
    opinion, (c0, _c1) = build()
    straddle = TEXT[COURT_END - 30 : COURT_END + 40]
    assert verify_span(1, c0, opinion, straddle) is None


def test_combined_opinion_without_boundary_evidence_has_no_attributable_text():
    opinion, (c0, _c1) = build(spans=[])
    assert verify_span(1, c0, opinion, MAJ_P1) is None


def test_ownership_wrong_cluster_label():
    opinion, (c0, _c1) = build(cluster_id=1)
    assert verify_span(2, c0, opinion, MAJ_P1) is None  # label says case 2


def test_ownership_chunk_from_a_different_opinion():
    opinion, (c0, _c1) = build(opinion_id=10, cluster_id=1)
    other_opinion, (o0, _o1) = build(opinion_id=20, cluster_id=1)
    assert verify_span(1, o0, opinion, MAJ_P1) is None
    assert verify_span(1, c0, other_opinion, MAJ_P1) is None


def test_ownership_valid_passage_from_case_b_never_attaches_to_case_a():
    op_a, (a0, _a1) = build(opinion_id=10, cluster_id=1)
    b_text = normalize_opinion_text(
        "Case B holds that a distinct rule governs summary judgment here."
    )
    op_b = make_opinion(20, 2, b_text, "020lead", [Span(char_start=0, char_end=len(b_text))])
    b0 = make_chunk(20, 2, 0, b_text)
    quote = "Case B holds that a distinct rule governs summary judgment here."
    assert verify_span(2, b0, op_b, quote) is not None  # real for B
    assert verify_span(1, b0, op_b, quote) is None  # not for A
    assert verify_span(1, a0, op_a, quote) is None  # and not in A's text


def test_prefers_occurrence_inside_referenced_chunk():
    para = "The same sentence is repeated verbatim in two places within this opinion."
    stored = normalize_opinion_text(f"{para}\n\nMiddle paragraph here.\n\n{para}")
    second = stored.rindex(para)
    op = make_opinion(8, 4, stored, "020lead", [Span(char_start=0, char_end=len(stored))])
    ch = make_chunk(8, 4, 1, stored[second:], second)
    span = verify_span(4, ch, op, para)
    assert span is not None and span.start == second


def test_repeated_quote_falls_back_to_an_attributable_occurrence():
    para = "The same sentence is repeated verbatim in two places within this opinion."
    stored = normalize_opinion_text(f"{para}\n\nSMITH, J., dissenting.\n\n{para}")
    dissent_start = stored.index("SMITH")
    op = make_opinion(9, 5, stored, "010combined", [Span(char_start=0, char_end=dissent_start)])
    ch = make_chunk(9, 5, 1, stored[dissent_start:], dissent_start)  # points at the dissent copy
    span = verify_span(5, ch, op, para)
    assert span is not None and span.start == 0  # the attributable occurrence, not the dissent's


# --- ellipsis defense in depth (T1) and bracket remap (T2) ---------------------------------------

LIT = "The court noted the facts of the case... and then held the officer is entitled to immunity."


def _lit_opinion():
    stored = normalize_opinion_text(LIT)
    assert "..." in stored
    op = make_opinion(60, 6, stored, "020lead", [Span(char_start=0, char_end=len(stored))])
    return op, make_chunk(60, 6, 0, stored), stored


@pytest.mark.parametrize("quote", [LIT, LIT.replace("...", "…")])
def test_literal_ellipsis_in_stored_text_cannot_be_quoted(quote):
    # An exact copy of real stored text is still rejected: ellipsis rule is conservative by design.
    op, ch, _ = _lit_opinion()
    assert verify_span(6, ch, op, quote) is None
    # The same sentence without the ellipsis in the stored text WOULD verify (control).
    clean = normalize_opinion_text(LIT.replace("...", ","))
    op2 = make_opinion(61, 6, clean, "020lead", [Span(char_start=0, char_end=len(clean))])
    assert verify_span(6, make_chunk(61, 6, 0, clean), op2, clean) is not None


def test_ellipsis_checks_are_independent():
    # raw "…" normalizes to "..." (pre-check); raw "..." is caught after normalization too.
    from casescout.analysis import quotes

    op, ch, stored = _lit_opinion()
    assert normalize_opinion_text("a…b") == "a...b"
    assert quotes.verify_span(6, ch, op, stored) is None


ANGLE_TEXT = "The statute provides that a claim <if timely filed> may proceed to trial."


def _angle_opinion():
    stored = normalize_opinion_text(ANGLE_TEXT)
    op = make_opinion(62, 7, stored, "020lead", [Span(char_start=0, char_end=len(stored))])
    return op, make_chunk(62, 7, 0, stored), stored


def test_fabricated_quote_with_brackets_is_rejected():
    op, ch, _ = _angle_opinion()
    for fab in (
        "The statute provides that a claim ‹if never filed› may proceed to trial at once.",
        "The statute provides that a claim ＜if never filed＞ may proceed to trial at once.",
    ):
        assert verify_span(7, ch, op, fab) is None


def test_real_fullwidth_bracket_quote_returns_stored_text():
    op, ch, stored = _angle_opinion()
    span = verify_span(7, ch, op, ANGLE_TEXT.replace("<", "＜").replace(">", "＞"))
    assert span is not None and span.text == stored and "<" in span.text
