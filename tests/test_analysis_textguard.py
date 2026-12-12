"""``analysis.textguard``: §8.5 free-text guard (flags, redaction, bounded time on hostile input)."""

from __future__ import annotations

import time

import pytest

from casescout.analysis.textguard import (
    MAX_TEXT_CHARS,
    FlagKind,
    TextFlag,
    normalize_name,
    redact,
    scan,
)

KNOWN = {"Smith v. Jones", "In re Gault", "Brown v. Board of Education of Topeka, Inc."}


def kinds(text: str, known=KNOWN) -> list[tuple[FlagKind, str]]:
    return [(f.kind, f.text) for f in scan(text, known)]


# -- case names ----------------------------------------------------------------------------------


def test_known_name_is_not_flagged_and_unknown_name_is():
    assert scan("The court in Smith v. Jones disagreed.", KNOWN) == []
    assert kinds("The court in Fakeman v. Nobody disagreed.") == [
        (FlagKind.CASE_NAME, "Fakeman v. Nobody")
    ]


def test_no_known_names_means_every_name_is_flagged():
    assert kinds("Smith v. Jones was decided.", set()) == [(FlagKind.CASE_NAME, "Smith v. Jones")]


@pytest.mark.parametrize(
    ("text", "flagged"),
    [
        ("In re Gault is cited.", False),
        ("In re Madeup is cited.", True),
        ("Ex parte Bogus is cited.", True),
        ("Ex parte Gault is cited.", True),  # same surname, different caption
        ("State v. Invented is cited.", True),
        ("United States v. Phantom Holdings, Inc. is cited.", True),
        ("Bob Smith v. Jones is cited.", True),  # a real surname inside an invented caption
        ("smith v. jones", False),  # case-insensitive, like the stored-name comparison
        ("Smith vs. Jones", False),
        ("Smith v Jones", False),
        ("Smith  v.   Jones", False),  # whitespace collapses
        ("See Smith v. Jones, 5 U.S. 7.", False),
        ("Under the Smith v. Jones framework", False),  # a leading signal is not part of the name
        ("Brown v. Board of Education of Topeka, Inc. held", False),  # comma inside a stored name
    ],
)
def test_name_matrix(text, flagged):
    names = [f for f in scan(text, KNOWN) if f.kind is FlagKind.CASE_NAME]
    assert bool(names) is flagged, names


def test_known_name_prefix_extension_with_trailing_party_text_is_still_known():
    known = {"Smith v. Jones, Inc."}
    assert [
        f for f in scan("Smith v. Jones, Inc. held", known) if f.kind is FlagKind.CASE_NAME
    ] == []


def test_curly_apostrophe_in_a_known_name():
    known = {"O'Brien v. Smith"}
    assert scan("O’Brien v. Smith is cited", known) == []
    assert kinds("O’Brien v. Other is cited", known)


def test_sentence_boundary_does_not_glue_two_names_together():
    flags = [
        f
        for f in scan("Ex parte Bogus. Nobody v. Else. Done.", set())
        if f.kind is FlagKind.CASE_NAME
    ]
    assert [f.text for f in flags] == ["Ex parte Bogus", "Nobody v. Else"]


def test_names_chained_with_and_are_both_seen():
    text = "In re Gault and In re Madeup"
    assert kinds(text) == [(FlagKind.CASE_NAME, "In re Madeup")]


def test_normalize_name():
    assert normalize_name("  Smith   VS.  O’Brien, ") == "smith v. o'brien"
    assert normalize_name("A v B") == "a v. b"


# -- citations (eyecite) ---------------------------------------------------------------------------


def test_stray_reporter_citations_are_flagged_full_and_short():
    text = (
        "See 347 U.S. 483, 495 (1954); later, 347 U.S. at 495; and 999 F.3d 1234 (11th Cir. 2020)."
    )
    found = [f.text for f in scan(text, set()) if f.kind is FlagKind.CITATION]
    assert "347 U.S. 483" in found and "999 F.3d 1234" in found
    assert any(t.endswith("at 495") for t in found)


def test_statutes_and_id_are_not_case_citations():
    assert scan("See 42 U.S.C. § 1983; Fla. Stat. § 768.28; Id. at 5.", set()) == []


def test_flag_offsets_slice_the_original_text():
    text = 'Intro "quoted words" then 100 F.3d 200 and Fake v. Name end.'
    for flag in scan(text, set()):
        assert isinstance(flag, TextFlag)
        assert text[flag.start : flag.end] == flag.text
    assert [f.start for f in scan(text, set())] == sorted(f.start for f in scan(text, set()))


def test_a_citation_straddling_a_window_boundary_is_found():
    from casescout.analysis.textguard import WINDOW_CHARS

    filler = "word " * (WINDOW_CHARS // 5)
    text = filler[: WINDOW_CHARS - 6] + " 100 F.3d 200 " + filler
    found = [f for f in scan(text, set()) if f.kind is FlagKind.CITATION]
    assert [(f.text, text[f.start : f.end]) for f in found] == [("100 F.3d 200", "100 F.3d 200")]


# -- quotation marks -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ['He said "hello there" twice', "He said “hello there” twice", "He said «hello there» twice"],
)
def test_quoted_text_is_flagged_as_one_span_straight_or_curly(text):
    [flag] = [f for f in scan(text, set()) if f.kind is FlagKind.QUOTE]
    assert "hello there" in flag.text


def test_unmatched_quote_mark_is_still_flagged_and_apostrophes_are_not():
    assert kinds('A stray " mark', set()) == [(FlagKind.QUOTE, '"')]
    assert scan("The court's holding isn’t ‘quoted’ here", set()) == []


def test_quote_pairs_are_matched_in_order():
    flags = [f.text for f in scan('"one" and "two"', set())]
    assert flags == ['"one"', '"two"']


# -- redaction -----------------------------------------------------------------------------------


def test_redact_replaces_every_flagged_span_and_keeps_known_text():
    text = 'See Smith v. Jones, 347 U.S. 483. Fakeman v. Nobody held "all defendants lose."'
    out = redact(text, KNOWN)
    assert "347 U.S. 483" not in out and "Fakeman" not in out and "all defendants" not in out
    assert out.startswith("See Smith v. Jones, [redacted]")
    assert scan(out, KNOWN) == []  # nothing left to flag, so redaction is idempotent
    assert redact(out, KNOWN) == out


def test_redact_merges_overlapping_flags_and_supports_a_placeholder():
    text = 'Fake v. Name, 100 F.3d 200, said "Fake v. Name".'
    out = redact(text, set(), placeholder="###")
    assert out == "###, ###, said ###."


def test_redact_of_clean_text_is_the_text():
    clean = "The officer was not entitled to qualified immunity."
    assert redact(clean, KNOWN) == clean and scan(clean, KNOWN) == []


def test_text_beyond_the_cap_is_flagged_unscanned_not_ignored():
    text = "a " * (MAX_TEXT_CHARS // 2) + 'tail "fabricated quote" here'
    flags = scan(text, set())
    assert [f.kind for f in flags] == [FlagKind.UNSCANNED]
    assert flags[0].start == MAX_TEXT_CHARS and flags[0].end == len(text)
    assert redact(text, set()).endswith("[redacted]")
    assert "fabricated" not in redact(text, set())


# -- bounded time (no absolute wall-clock bound: assert scaling, per the CI-flake lesson) --------


def _best_time(fn, runs=3):
    best = float("inf")
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


HOSTILE = [
    "Q" * 300_000,
    "\n\n" * 100_000,
    "v. " * 60_000,
    "1 F.3d " * 8_000,
    "A v. " * 40_000,
    "In re " * 50_000,
    "Ex parte A and " * 20_000,
    '"' * 100_000,
    "(" * 100_000 + "1 U.S. 1",
    "A " * 200_000,
    "Aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa " * 10_000,
    "A. " * 100_000,
]


@pytest.mark.parametrize("doc", HOSTILE, ids=range(len(HOSTILE)))
def test_hostile_inputs_terminate(doc):
    # Anti-hang only (generous ceiling); the real guarantee is the scaling test below.
    t0 = time.perf_counter()
    scan(doc, KNOWN)
    redact(doc, KNOWN)
    assert time.perf_counter() - t0 < 120.0


@pytest.mark.parametrize(
    "unit",
    [
        'See Foo v. Bar, 100 F.3d 200, 205 (11th Cir. 1999); "a quoted passage"; In re Zed. ',
        "A v. " * 4,
        "Aaaa Bbbb Cccc Dddd Eeee Ffff Gggg Hhhh Iiii Jjjj ",
        "In re ",
    ],
    ids=["mixed", "chained-v", "long-party", "prefix-only"],
)
def test_scan_scales_sub_quadratically(unit):
    # 4x input must cost well under 16x (quadratic): assert < 8x on the best of a few runs.
    def doc(n: int) -> str:
        return unit * n

    scan(doc(10), KNOWN)  # warm eyecite's lazy tables
    small, big = doc(100), doc(400)
    t_small = max(_best_time(lambda: scan(small, KNOWN)), 0.005)
    t_big = _best_time(lambda: scan(big, KNOWN))
    assert t_big / t_small < 8


def test_known_names_do_not_make_scanning_quadratic():
    names = {f"Party{i} v. Other{i}" for i in range(50)}
    doc = lambda n: "See Party3 v. Other3 and Party9 v. Other9 held. " * n  # noqa: E731
    scan(doc(10), names)
    t_small = max(_best_time(lambda: scan(doc(1000), names)), 0.005)
    t_big = _best_time(lambda: scan(doc(4000), names))
    assert t_big / t_small < 8


def test_a_known_name_extended_into_a_different_caption_is_flagged():
    for text in (
        "Smith v. Jonesville held",
        "Smith v. Jones Fabricated Co. held",
        "Smith v. Jones Fabricated held",
    ):
        names = [f.text for f in scan(text, KNOWN) if f.kind is FlagKind.CASE_NAME]
        assert names, text
    assert scan("Smith v. Jones's brief argued", KNOWN) == []  # a possessive is the same caption
    assert scan("Smith v. Jones, and the court agreed", KNOWN) == []
