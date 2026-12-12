"""Opinion HTML to normalized text (ARCHITECTURE §8.3 step 1).

``normalize_text`` is THE normalization: NFKC, straight quotes and dashes, soft hyphens and other
invisible format characters removed, whitespace collapsed. The quote verifier (Step 10) runs a
candidate quote through the same function before matching, so it must stay deterministic and
idempotent: ``normalize_text(normalize_text(x)) == normalize_text(x)``.

Whitespace rule: runs of spaces/tabs/newlines inside a paragraph collapse to one space; a blank
line (or a block element boundary in the HTML) is a paragraph break, kept as exactly ``"\\n\\n"``.
Chunking and writing attribution need those breaks.
"""

from __future__ import annotations

import re
import unicodedata
from html.parser import HTMLParser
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


def normalize_text(text: str) -> str:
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


_BLOCK_TAGS: Final = frozenset(
    [
        "p",
        "div",
        "section",
        "article",
        "blockquote",
        "center",
        "pre",
        "ul",
        "ol",
        "li",
        "table",
        "tr",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "hr",
        "footer",
        "header",
        "aside",
        "dl",
        "dt",
        "dd",
        "footnote",
        "address",
    ]
)
_SKIP_TAGS: Final = frozenset({"script", "style", "head", "title"})
_SKIP_CLASSES: Final = ("star-pagination",)  # "*123" page markers are not opinion text
_VOID_TAGS: Final = frozenset({"br", "hr", "img", "meta", "link", "input", "wbr"})
_TAG = re.compile(r"<[^>]{0,2000}>")


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip: list[str] = []  # open tag names whose content is being dropped

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skip:
            if tag not in _VOID_TAGS:
                self._skip.append(tag)
            return
        classes = dict(attrs).get("class") or ""
        if tag in _SKIP_TAGS or any(c in classes for c in _SKIP_CLASSES):
            if tag not in _VOID_TAGS:
                self._skip.append(tag)
            return
        if tag == "br":
            self.parts.append("\n")
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n\n")
        elif tag in ("td", "th"):
            self.parts.append(" ")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if not self._skip:
            self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        if self._skip:
            if tag in self._skip:  # pop up to the matching open tag (tolerates sloppy nesting)
                while self._skip and self._skip.pop() != tag:
                    pass
            return
        if tag in _BLOCK_TAGS:
            self.parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    """CourtListener ``html_with_citations`` (or any HTML) to normalized plain text."""
    parser = _TextExtractor()
    try:
        parser.feed(html)
        parser.close()
        raw = "".join(parser.parts)
    except (AssertionError, ValueError, RecursionError):  # malformed markup: strip tags instead
        raw = _TAG.sub(" ", html)
    return normalize_text(raw)
