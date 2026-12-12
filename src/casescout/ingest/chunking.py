"""Paragraph-aware chunking with offsets (ARCHITECTURE §5, §8.3).

Sizes are in *approximate tokens*. No tokenizer is loaded (CI has none), so a token is estimated as
``1 / WORDS_PER_TOKEN`` words: legal prose with citations and numerals runs about 1.3 BERT
word-pieces per whitespace-delimited word. The defaults (350 tokens, 50 overlap) therefore become
269 and 38 words, which keeps a chunk inside bge-small's 512-token window with margin.

A chunk is a run of whole words from the normalized opinion text. It ends at a paragraph boundary
when one falls in the last half of the window, and a following chunk begins at a paragraph start
inside the overlap when there is one. A single paragraph longer than the window is split on word
boundaries. ``chunk.text == text[char_start:char_end]`` always holds (offsets index the normalized
opinion text, which is what ``Opinion.text`` stores).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final

from casescout.domain import Chunk, Span

TARGET_TOKENS: Final = 350
OVERLAP_TOKENS: Final = 50
TOKENS_PER_WORD: Final = 1.3
_WORD = re.compile(r"\S+")


def _words_for(tokens: int) -> int:
    return max(1, int(tokens / TOKENS_PER_WORD))


def _merged(spans: Sequence[Span]) -> list[Span]:
    out: list[Span] = []
    for span in sorted(spans, key=lambda s: (s.char_start, s.char_end)):
        if out and span.char_start <= out[-1].char_end:
            if span.char_end > out[-1].char_end:
                out[-1] = Span(char_start=out[-1].char_start, char_end=span.char_end)
        else:
            out.append(span)
    return out


def within_spans(start: int, end: int, spans: Sequence[Span]) -> bool:
    """Whether ``[start, end)`` lies entirely inside one (merged) span."""
    return any(s.char_start <= start and end <= s.char_end for s in _merged(spans))


def chunk_opinion(
    opinion_id: int,
    cluster_id: int,
    text: str,
    attributable_spans: Sequence[Span] = (),
    *,
    target_tokens: int = TARGET_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[Chunk]:
    """Split normalized ``text`` into overlapping chunks. Empty text gives no chunks."""
    if overlap_tokens < 0 or target_tokens <= overlap_tokens:
        raise ValueError("need 0 <= overlap_tokens < target_tokens")
    max_words = _words_for(target_tokens)
    overlap = min(_words_for(overlap_tokens) if overlap_tokens else 0, max_words // 2)
    min_fill = max(overlap + 1, max_words // 2)  # a snap to a paragraph end must fill this much

    words: list[tuple[int, int]] = []
    para_starts: set[int] = set()  # indexes of words that begin a paragraph
    prev_end = 0
    for m in _WORD.finditer(text):
        if not words or "\n\n" in text[prev_end : m.start()]:
            para_starts.add(len(words))
        words.append((m.start(), m.end()))
        prev_end = m.end()
    if not words:
        return []

    spans = _merged(attributable_spans)
    chunks: list[Chunk] = []
    i = 0
    n = len(words)
    while i < n:
        j = min(i + max_words, n)
        if j < n:
            # Prefer ending where a paragraph ends (the next word starts a paragraph).
            snap = next((k for k in range(j, i + min_fill - 1, -1) if k in para_starts), None)
            if snap is not None:
                j = snap
        start, end = words[i][0], words[j - 1][1]
        chunks.append(
            Chunk(
                chunk_id=f"{opinion_id}:{len(chunks)}",
                opinion_id=opinion_id,
                cluster_id=cluster_id,
                text=text[start:end],
                char_start=start,
                char_end=end,
                attributable=any(s.char_start <= start and end <= s.char_end for s in spans),
            )
        )
        if j >= n:
            break
        nxt = max(j - overlap, i + 1)
        # Start the next chunk at a paragraph start inside the overlap when there is one.
        nxt = next((k for k in range(nxt, j) if k in para_starts), nxt)
        i = nxt
    return chunks
