from __future__ import annotations

import pytest

from casescout.domain import Span
from casescout.ingest import chunk_opinion, normalize_text
from casescout.ingest.chunking import TOKENS_PER_WORD, _words_for

MAX_WORDS = _words_for(350)
OVERLAP = _words_for(50)


def _para(prefix: str, n_words: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(n_words)) + "."


def _text(*paras: str) -> str:
    return normalize_text("\n\n".join(paras))


def _words(chunk_text: str) -> list[str]:
    return chunk_text.split()


def test_size_heuristic_is_documented_and_consistent():
    assert TOKENS_PER_WORD == 1.3
    assert (MAX_WORDS, OVERLAP) == (269, 38)


def test_empty_and_whitespace_text_has_no_chunks():
    assert chunk_opinion(1, 1, "") == []
    assert chunk_opinion(1, 1, "  \n\n ") == []


def test_short_text_is_one_chunk_with_exact_offsets():
    text = _text("Short opinion text.", "Second paragraph.")
    (chunk,) = chunk_opinion(7, 3, text)
    assert chunk.chunk_id == "7:0" and chunk.opinion_id == 7 and chunk.cluster_id == 3
    assert (chunk.char_start, chunk.char_end) == (0, len(text))
    assert chunk.text == text


def test_offsets_always_slice_the_normalized_text_and_ids_are_sequential():
    text = _text(*[_para(f"p{p}w", 120) for p in range(12)])
    chunks = chunk_opinion(9, 2, text)
    assert len(chunks) > 3
    for n, chunk in enumerate(chunks):
        assert chunk.chunk_id == f"9:{n}"
        assert chunk.text == text[chunk.char_start : chunk.char_end]
        assert chunk.text == chunk.text.strip()
        assert len(_words(chunk.text)) <= MAX_WORDS
    assert chunks[0].char_start == 0
    assert chunks[-1].char_end == len(text)


def test_chunks_cover_every_word_and_overlap_consecutively():
    text = _text(*[_para(f"p{p}w", 100) for p in range(10)])
    chunks = chunk_opinion(1, 1, text)
    seen: set[str] = set()
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert b.char_start > a.char_start and b.char_end > a.char_end  # strictly advancing
        assert b.char_start < a.char_end  # they overlap...
        shared = set(_words(a.text)) & set(_words(b.text))
        assert 0 < len(shared) <= OVERLAP  # ...by at most ~50 tokens' worth of words
    for chunk in chunks:
        seen.update(_words(chunk.text))
    assert seen == set(_words(text))


def test_chunks_prefer_paragraph_boundaries():
    paras = [_para(f"p{p}w", 100) for p in range(6)]
    text = _text(*paras)
    chunks = chunk_opinion(1, 1, text)
    first = chunks[0].text
    # 269-word window over 100-word paragraphs: the chunk ends after paragraph 2 (200 words), not
    # in the middle of paragraph 3.
    assert first.endswith("p1w99.") and "p2w0" not in first
    # and the next chunk starts at a paragraph start inside the overlap window
    assert chunks[1].text.startswith("p2w0") or chunks[1].text.startswith("p1w")
    assert all(c.text.startswith("p") for c in chunks)


def test_a_paragraph_longer_than_the_window_is_split_on_word_boundaries():
    text = _text(_para("w", 1000))
    chunks = chunk_opinion(1, 1, text)
    assert len(chunks) >= 4
    for chunk in chunks:
        assert chunk.text == text[chunk.char_start : chunk.char_end]
        assert chunk.text.split()[0].startswith("w")
        assert len(_words(chunk.text)) <= MAX_WORDS
    assert chunks[-1].char_end == len(text)
    assert len(chunks[0].text.split()) == MAX_WORDS


def test_attributable_flag_follows_spans():
    a, b, c = (_para(f"{x}w", 150) for x in "abc")
    text = _text(a, b, c)
    mid = text.index("\n\n") + 2
    spans = [Span(char_start=0, char_end=text.index("\n\n", mid))]  # paragraphs a and b
    chunks = chunk_opinion(1, 1, text, spans)
    for chunk in chunks:
        inside = chunk.char_end <= spans[0].char_end
        assert chunk.attributable is inside
    assert any(c.attributable for c in chunks) and any(not c.attributable for c in chunks)


def test_a_chunk_straddling_a_span_edge_is_not_attributable():
    text = _text(_para("x", 200))
    half = len(text) // 2
    chunks = chunk_opinion(1, 1, text, [Span(char_start=0, char_end=half)])
    straddling = [c for c in chunks if c.char_start < half < c.char_end]
    assert straddling and not any(c.attributable for c in straddling)


def test_adjacent_spans_are_merged_and_no_spans_means_not_attributable():
    text = _text(_para("x", 50))
    cut = len(text) // 2
    both = [Span(char_start=0, char_end=cut), Span(char_start=cut, char_end=len(text))]
    assert all(c.attributable for c in chunk_opinion(1, 1, text, both))
    assert not any(c.attributable for c in chunk_opinion(1, 1, text))
    assert not any(c.attributable for c in chunk_opinion(1, 1, text, []))


def test_whole_opinion_span_makes_every_chunk_attributable():
    text = _text(*[_para(f"p{p}w", 90) for p in range(8)])
    chunks = chunk_opinion(1, 1, text, [Span(char_start=0, char_end=len(text))])
    assert len(chunks) > 1 and all(c.attributable for c in chunks)


def test_custom_sizes_and_validation():
    text = _text(_para("w", 400))
    small = chunk_opinion(1, 1, text, target_tokens=130, overlap_tokens=0)
    assert max(len(_words(c.text)) for c in small) <= _words_for(130)
    assert small[0].char_end <= small[1].char_start  # no overlap requested: disjoint
    with pytest.raises(ValueError):
        chunk_opinion(1, 1, text, target_tokens=50, overlap_tokens=50)
    with pytest.raises(ValueError):
        chunk_opinion(1, 1, text, target_tokens=50, overlap_tokens=-1)


def test_pathological_inputs_terminate():
    for text in ("x", "x " * 50_000, "\n\n".join(["a b"] * 20_000), "w" * 300_000):
        chunks = chunk_opinion(1, 1, normalize_text(text))
        assert chunks and chunks[0].char_start == 0
