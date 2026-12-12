from __future__ import annotations

import pytest

from casescout.ingest import html_to_text, normalize_text


def test_nfkc_quotes_dashes_and_invisibles():
    raw = "“It’s” — the ‘rule’–ok ­​﻿com­bine d ﬁle …"
    assert normalize_text(raw) == "\"It's\" - the 'rule'-ok combine d file ..."


def test_whitespace_collapses_but_paragraph_breaks_survive():
    raw = "one \t two\nthree\r\nfour\n\n\n  five   six \n \nseven"
    assert normalize_text(raw) == "one two three four\n\nfive six\n\nseven"
    assert normalize_text("  \n\n  ") == ""
    assert normalize_text("a b  c") == "a b\n\nc"


def test_control_characters_are_removed():
    assert normalize_text("a\x00b\x07c\x1bd") == "abcd"


@pytest.mark.parametrize(
    "raw",
    [
        "plain text",
        "“Quoted” — text­ with\n\nbreaks \t and   spaces\n",
        "Foﬁ ① ＡＢ ½",
        "a\n \n \nb",
        "",
    ],
)
def test_normalization_is_idempotent(raw):
    once = normalize_text(raw)
    assert normalize_text(once) == once


def test_a_quote_normalizes_to_a_substring_of_the_normalized_opinion():
    """The verifier relies on this: normalize(quote) must be findable in normalize(text)."""
    text = normalize_text("The court held that “the rule’s purpose”\n\nwas — plainly — clear.")
    quote = normalize_text("“the rule’s purpose”")
    assert quote in text


def test_html_blocks_become_paragraphs_and_inline_tags_do_not():
    html = (
        '<div><p>First <em>emphasized</em> and <a class="citation" href="/x">123 F.3d 4</a>.</p>'
        "<p>Second&nbsp;para &amp; more&#8217;s</p><h2>Heading</h2><blockquote>Quote</blockquote></div>"
    )
    assert html_to_text(html) == (
        "First emphasized and 123 F.3d 4.\n\nSecond para & more's\n\nHeading\n\nQuote"
    )


def test_br_is_a_line_break_not_a_paragraph():
    assert (
        html_to_text("<p>line one<br>line two<br/><br/>after</p>") == "line one line two\n\nafter"
    )


def test_script_style_and_star_pagination_are_dropped():
    html = (
        '<style>p{}</style><script>alert(1)</script><p>Before <span class="star-pagination">*123</span>'
        "after <b>bold</b></p><p>x<script>evil()</script>y</p>"
    )
    assert html_to_text(html) == "Before after bold\n\nxy"


def test_pre_blocks_keep_blank_line_paragraphs_and_unwrap_hard_wraps():
    html = '<pre class="inline">Wrapped line\nsecond half\n\nNew paragraph</pre>'
    assert html_to_text(html) == "Wrapped line second half\n\nNew paragraph"


def test_malformed_html_does_not_raise():
    for html in (
        "<p>unclosed <b>bold",
        "</div></p>stray",
        "<<<>>>",
        "<p a='x>text</p>",
        "",
        "plain",
    ):
        assert isinstance(html_to_text(html), str)
    assert "text" in html_to_text("<p><i>text")


def test_html_to_text_is_linear_enough_on_hostile_input():
    html = "<div>" * 5000 + "word " * 20000 + "</div>" * 5000
    assert html_to_text(html).count("word") == 20000
    assert html_to_text("<a " * 20000) == ""  # unterminated tags: nothing to extract, no hang
