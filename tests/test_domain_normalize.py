"""One canonical normalization: domain and ingest are the SAME function."""

from __future__ import annotations

import pytest

import casescout.ingest as ingest
from casescout.analysis import quotes
from casescout.domain.normalize import normalize_opinion_text
from casescout.ingest import text as ingest_text

SAMPLES = [
    "“It’s” — the ‘rule’–ok ­​﻿com­bine d ﬁle …",
    "one \t two\nthree\r\nfour\n\n\n  five   six \n \nseven",
    "a\x00b\x07c\x1bd",
    "Foﬁ ① ＡＢ ½",
    "",
]


def test_ingest_reexports_the_domain_function():
    assert ingest.normalize_text is normalize_opinion_text
    assert ingest_text.normalize_text is normalize_opinion_text
    assert quotes.normalize_opinion_text is normalize_opinion_text


@pytest.mark.parametrize("raw", SAMPLES)
def test_same_behavior_and_idempotent(raw):
    assert ingest.normalize_text(raw) == normalize_opinion_text(raw)
    once = normalize_opinion_text(raw)
    assert normalize_opinion_text(once) == once


def test_html_stored_text_matches_a_model_quote():
    stored = ingest.html_to_text("<p>The court’s rule — plainly stated — governs.</p><p>Next.</p>")
    quote = "The court’s rule — plainly stated — governs."
    assert normalize_opinion_text(quote) in stored
