"""Audit core-H4 (Step 18a): govinfo markup that is inert or self-contradictory is not statute text.

Crafted (synthetic) payloads, built from the same skeleton the other govinfo tests use. The parser
must (1) reject a document whose tracked fields hold content a browser would not render (an inert
``<template>``/``<noscript>`` or an element marked hidden), (2) reject a repealed/omitted heading
that nonetheless carries a statutory body, and (3) stamp the sections it does accept with parser
provenance, which the verifier then requires. The currency fields govinfo supplies are carried.
"""

from __future__ import annotations

from datetime import date

import pytest

from casescout.domain import CURRENT_STATUTE_PARSER, FederalStatute
from casescout.sources import SourceError
from casescout.sources.govinfo import USC_PARSER, parse_usc_section
from test_sources_govinfo import (
    CONTENT_1983,
    CREDIT,
    HEAD,
    PREAMBLE,
    STATUTE,
    TAIL,
    WWW,
    _response,
    doc,
    fixture,
    parse_doc,
    specialised_head_doc,
)

BODY = '<p class="statutory-body">HIDDEN-BODY text that a reader would never see.</p>'


def statute_field(inner: str) -> str:
    return f"<!-- field-start:statute -->{inner}<!-- field-end:statute -->"


# -- (1) inert and hidden content -----------------------------------------------------------------


@pytest.mark.parametrize(
    "inner",
    [
        f"<template>{BODY}</template>",  # the whole body is inert
        f"{BODY}<template><p>an inert aside</p></template>",  # inert content INSIDE the field
        f"<noscript>{BODY}</noscript>",
        f"<TEMPLATE >{BODY}</TEMPLATE >",  # case and spacing do not hide it
        f"<template>{BODY}",  # never closed: runs to the end of the document
        f"<div hidden>{BODY}</div>",
        f'<p style="display: none">{BODY[3:]}',
        f'<span style="color:red;VISIBILITY:hidden">{BODY}</span>',
        f'<div aria-hidden="true">{BODY}</div>',
        f"<div HIDDEN=''>{BODY}</div>",
        f'<div class="x"><div><p hidden>{BODY}</p></div></div>',  # hidden, nested
    ],
)
def test_inert_or_hidden_content_in_the_statute_field_is_rejected(inner):
    with pytest.raises(SourceError, match="inert or hidden"):
        parse_doc(doc(middle=statute_field(inner) + CREDIT))


def test_field_markers_inside_an_inert_element_are_rejected():
    """The markers are real comments, but the field they delimit sits inside a template."""
    middle = f"<template>{statute_field(BODY)}{CREDIT}</template>"
    with pytest.raises(SourceError, match="inert or hidden"):
        parse_doc(doc(middle=middle))


def test_an_inert_element_in_the_heading_or_source_credit_is_rejected_too():
    with pytest.raises(SourceError, match="inert or hidden"):
        parse_doc(doc(head=f"<template>{HEAD}</template>"))
    hidden_credit = CREDIT.replace('<p class="source-credit">', '<p hidden class="source-credit">')
    with pytest.raises(SourceError, match="inert or hidden"):
        parse_doc(doc(middle=STATUTE + hidden_credit))


@pytest.mark.parametrize(
    "inner",
    [
        '<p class="statutory-body">Every person who.</p>',  # the real class
        '<p class="note hidden-note">Every person who.</p>',  # a different class NAME
        '<p style="font-size:10pt">Every person who.</p>',  # the real files use inline styles
        '<p style="display:block">Every person who.</p>',
        '<p title="hidden template">Every person who.</p>',  # the words in a VALUE
    ],
)
def test_ordinary_markup_is_still_accepted(inner):
    section = parse_doc(doc(middle=statute_field(inner) + CREDIT))
    assert section.text == "Every person who."


@pytest.mark.parametrize(
    "classes",
    [
        "hidden",
        "d-none",
        "sr-only",
        "visually-hidden",
        "screen-reader-text",
        "invisible",
        "usa-sr-only",
        "statutory-body Hidden",  # one of several classes, any case
        "x\tsr-only\ny",  # any HTML whitespace separates class names
    ],
)
def test_content_hidden_by_a_utility_class_name_is_rejected(classes):
    inner = f'<p class="{classes}">HIDDEN-BODY text.</p>'
    with pytest.raises(SourceError, match="inert or hidden"):
        parse_doc(doc(middle=statute_field(inner) + CREDIT))


def test_a_hiding_class_outside_the_tracked_fields_is_ignored():
    body = (
        PREAMBLE.format(head=HEAD).replace("<span>", '<span class="sr-only">skip</span><span>')
        + STATUTE
        + CREDIT
        + TAIL
    ).encode()
    assert parse_doc(body).text == "Every person who."


def test_inert_content_outside_the_tracked_fields_does_not_matter():
    """A template in the page chrome (not in head/statute/credit/notes) does not touch the text."""
    body = (
        PREAMBLE.format(head=HEAD).replace("<span>", "<template><p>menu</p></template><span>")
        + STATUTE
        + CREDIT
        + "<noscript>enable scripts</noscript>"
        + TAIL
    ).encode()
    assert parse_doc(body).text == "Every person who."


def test_a_stray_closing_tag_does_not_hide_or_unhide_anything():
    assert parse_doc(doc(middle=statute_field("</template></div>" + BODY) + CREDIT)).text
    with pytest.raises(SourceError, match="inert or hidden"):
        parse_doc(doc(middle=statute_field("<template></div></template>" + BODY) + CREDIT))


def test_the_real_fixtures_still_parse():
    for name, title, section, url in [
        ("usc_42_1983.html", 42, "1983", WWW + CONTENT_1983),
    ]:
        parsed = parse_usc_section(title, section, True, _response(fixture(name), url))
        assert parsed.text and parsed.parser == USC_PARSER


def test_the_inert_scan_is_linear_on_hostile_nesting():
    import time

    body = statute_field("<b>" * 40_000 + BODY + "</i>" * 40_000)
    start = time.perf_counter()
    section = parse_doc(doc(middle=body + CREDIT))
    assert section.text and time.perf_counter() - start < 10


# -- (2) contradictory headings --------------------------------------------------------------------


@pytest.mark.parametrize("field", ["repealedhead", "omittedhead"])
def test_a_repealed_or_omitted_head_field_with_a_statute_body_is_rejected(field):
    head = '<h3 class="section-head">[&sect;1983. Repealed. Pub. L. 1-2]</h3>'
    with pytest.raises(SourceError, match="repealed or omitted heading"):
        parse_doc(specialised_head_doc(field, head, STATUTE + CREDIT))


@pytest.mark.parametrize("word", ["Repealed", "Omitted", "repealed. Pub. L. 98-473", "OMITTED"])
def test_a_bracketed_repealed_or_omitted_ordinary_head_with_a_body_is_rejected(word):
    head = f'<h3 class="section-head">[&sect;1983. {word}]</h3>'
    with pytest.raises(SourceError, match="repealed or omitted heading"):
        parse_doc(doc(head=head))


def test_a_heading_only_repealed_section_is_still_accepted():
    head = '<h3 class="section-head">[&sect;1983. Repealed. Pub. L. 98-473]</h3>'
    section = parse_doc(specialised_head_doc("repealedhead", head, CREDIT))
    assert section.disposition == "repealed" and section.text == ""


@pytest.mark.parametrize(
    "catchline",
    [
        "Repealed.",
        "Repealed",
        "Omitted.",
        "Omitted",
        "REPEALED.",
        "Repealed. Pub. L. 98&ndash;473, title II, &sect;218(a)(1), Oct. 12, 1984",
        "Omitted. See note",
        "Repealed, Pub. L. 98-473",
        "Repealed Pub. L. 98-473",
        "Omitted Act June 25, 1948",
        "Repealed; see section 2",
        "Repealed (Pub. L. 98-473)",
    ],
)
def test_an_unbracketed_standalone_disposition_with_a_body_is_rejected(catchline):
    head = f'<h3 class="section-head">&sect;1983. {catchline}</h3>'
    with pytest.raises(SourceError, match="repealed or omitted heading"):
        parse_doc(doc(head=head))


@pytest.mark.parametrize(
    "catchline",
    [
        "Repealed rights of action",  # a real catchline that STARTS with the word
        "Omitted persons",
        "Repealed laws revived",
        "Omitted and forgotten claims",
        "Civil action for deprivation of rights",
        "Notice of repealed statutes",  # the word is not first
    ],
)
def test_a_substantive_catchline_that_merely_starts_with_the_word_is_kept(catchline):
    head = f'<h3 class="section-head">&sect;1983. {catchline}</h3>'
    assert parse_doc(doc(head=head)).text == "Every person who."


# -- (3) provenance and currency -------------------------------------------------------------------


def test_an_accepted_section_carries_the_parser_provenance_the_verifier_requires():
    section = parse_doc(doc())
    assert section.parser == USC_PARSER == CURRENT_STATUTE_PARSER.value == "govinfo-usc-html-v3"
    assert FederalStatute.from_section(section).parser is CURRENT_STATUTE_PARSER


def test_a_hand_built_section_has_no_provenance():
    from agent_helpers import usc

    bare = usc(42, "1983").model_copy(update={"parser": None})
    assert FederalStatute.from_section(bare).parser is None
    forged = usc(42, "1983").model_copy(update={"parser": "govinfo-usc-html-v1"})
    assert FederalStatute.from_section(forged).parser is None  # an unknown (older) parser


def test_edition_and_current_through_are_carried_to_the_statute():
    parsed = parse_usc_section(
        42, "1983", True, _response(fixture("usc_42_1983.html"), WWW + CONTENT_1983)
    )
    statute = FederalStatute.from_section(parsed)
    assert (statute.edition_year, statute.current_through) == (2024, date(2025, 1, 6))
    assert statute.currency_known is True


def test_a_document_without_a_currentthrough_marker_has_unknown_currency():
    body = doc().replace(b" currentthrough:20250106", b"")
    statute = FederalStatute.from_section(parse_doc(body))
    assert statute.current_through is None and statute.currency_known is False
    assert statute.edition_year == 2024  # still known: it comes from the document URL


def test_a_statute_stored_under_the_previous_parser_reads_as_absent_until_re_preloaded(tmp_path):
    """v2 -> v3 changed what the parser accepts, so a v2 row is not trusted: it reads as absent
    (``get_statute`` None, not in ``statute_keys``), and the next preload fetches it again."""
    from datetime import UTC, datetime

    from agent_helpers import FakeGovinfo, make_world, usc
    from casescout.agent.statutes import StoredStatuteSource
    from casescout.ingest.statutes import run_statute_preload
    from casescout.store import HashingEmbedder, InMemoryVectorStore, MetadataStore

    store = MetadataStore(tmp_path / "m.sqlite3")
    make_world(store, InMemoryVectorStore(), HashingEmbedder())
    store._conn.execute(
        "INSERT INTO statutes(jurisdiction, title, section, heading, text, source_url, "
        "edition_year, retrieved_at, current_through, parser) "
        "VALUES ('federal', 42, '1983', 'h', 'OLD TEXT', 'https://www.govinfo.gov/x', 2024, ?, "
        "'2025-01-03', 'govinfo-usc-html-v2')",
        (datetime(2026, 1, 1, tzinfo=UTC).isoformat(),),
    )
    assert store.get_statute(42, "1983") is None
    assert StoredStatuteSource(store).get_usc_section(42, "1983") is None
    assert store.statute_keys() == set()
    report = run_statute_preload(store, FakeGovinfo({(42, "1983"): usc(42, "1983", "NEW TEXT")}))
    assert report.stored == 1 and store.get_statute(42, "1983").text == "NEW TEXT"
