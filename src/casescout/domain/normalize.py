"""THE canonical opinion-text normalization (ARCHITECTURE §8.3).

Lives in ``domain`` so both sides use ONE function: ingest normalizes stored opinion text with it,
and ``analysis.quotes.verify_span`` normalizes the model's quote with it before exact-substring
matching. (``analysis`` may not import ``ingest``, §3.)

NFKC, straight quotes and dashes, soft hyphens and other invisible format characters removed,
whitespace collapsed. Deterministic and idempotent:
``normalize_opinion_text(normalize_opinion_text(x)) == normalize_opinion_text(x)``.

Whitespace rule: runs of spaces/tabs/newlines inside a paragraph collapse to one space; a blank
line (or a block element boundary in the HTML) is a paragraph break, kept as exactly ``"\\n\\n"``.
Chunking and writing attribution need those breaks.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Final

_QUOTES: Final = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "′": "'",
        "ʼ": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "‟": '"',
        "″": '"',
        "«": '"',
        "»": '"',
        "‐": "-",  # hyphen
        "‑": "-",  # non-breaking hyphen
        "‒": "-",  # figure dash
        "–": "-",  # en dash
        "—": "-",  # em dash
        "―": "-",  # horizontal bar
        "−": "-",  # minus sign
    }
)
_LINE_BREAKS = re.compile(r"\r\n|[\r  \x0b\x0c\x85]")


def normalize_opinion_text(text: str) -> str:
    """Normalize ``text`` per §8.3 (see module docstring)."""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES)
    text = _LINE_BREAKS.sub("\n", text)
    # Drop format characters (soft hyphen, zero-width, bidi marks) and non-newline controls.
    text = "".join(
        ch
        for ch in text
        if ch == "\n" or ch.isspace() or unicodedata.category(ch) not in ("Cf", "Cc", "Cs")
    )
    paragraphs: list[str] = []
    current: list[str] = []
    for line in text.split("\n"):
        words = line.split()  # splits on every kind of whitespace
        if words:
            current.append(" ".join(words))
        elif current:
            paragraphs.append(" ".join(current))
            current = []
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs)
