"""govinfo client for the federal United States Code (ARCHITECTURE §10, §11; build step 3).

Primary path (no API key, www.govinfo.gov): the link service
``GET /link/uscode/{title}/{section}?link-type=html`` answers 302 to the section's HTML file under
``/content/pkg/USCODE-{year}-title{N}/html/``. The gateway follows that single redirect, checking
the allowlist and a govinfo-specific redirect policy on each hop, and the HTML is parsed into a
``UscSection``. HTTP 400 from the link service means the section does not exist: ``None``.

Fallback (api.govinfo.gov, needs ``GOVINFO_API_KEY``), only when the link service *fails* (outage,
5xx after retries, unexpected body), never when it answers 400: find the newest edition by probing
``/packages/USCODE-{year}-title{N}/summary``, ``POST /search`` for the granule, read its summary and
fetch its ``/htm`` rendition, which is the same HTML. The key is sent in the ``X-Api-Key`` header
only to ``https://api.govinfo.gov`` (never in a URL, cache key or log, never to www.govinfo.gov).

Budget: api.govinfo.gov calls consume the ``govinfo_api`` bucket (hourly ceiling); the keyless
www.govinfo.gov hops consume a light ``govinfo_www`` per-minute bucket. Neither depends on the
exact upstream limit (DEMO_KEY showed 10/hour, real keys 1000+/hour): a 429/503 ``Retry-After`` is
honored by the gateway.

Currency: every section carries ``edition_year`` (from the URL), ``current_through`` (govinfo's
``currentthrough`` marker, the date the edition is current to) and ``last_modified``.
"""

from __future__ import annotations

import email.utils
import html
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import partial
from typing import Any

import httpx
from pydantic import SecretStr, ValidationError

from casescout.sources.allowlist import (
    GOVINFO_API_HOST,
    GOVINFO_LINK_PATH,
    GOVINFO_WWW_HOST,
)
from casescout.sources.budget import ApiBudget, Priority
from casescout.sources.cache import TTL_GOVINFO, TTL_SEARCH, HttpCache
from casescout.sources.errors import (
    BudgetExhausted,
    DisallowedRequest,
    DiscoveryInconclusive,
    EgressDisabled,
    InvalidApiKeyError,
    MissingApiKeyError,
    NotFound,
    SourceError,
)
from casescout.sources.http import Credential, HttpGateway, configure_logging
from casescout.sources.models import UscSection

logger = logging.getLogger("casescout.sources.govinfo")

LINK_URL = f"https://{GOVINFO_WWW_HOST}/link/uscode"
API_URL = f"https://{GOVINFO_API_HOST}"
API_KEY_HEADER = "X-Api-Key"

MAX_RESPONSE_BYTES = 5_000_000  # 42 U.S.C. 1396a (with notes) is ~0.9 MB of HTML
MAX_TITLE = 54
EDITION_PROBES = 5  # newest edition is probed first; govinfo may lag a year or two
SEARCH_PAGE_SIZE = 100
SEARCH_MAX_PAGES = 3

_API_KEY = re.compile(r"[A-Za-z0-9]{20,100}")  # api.data.gov keys are 40 alphanumerics
PUBLIC_DEMO_KEY = "DEMO_KEY"  # api.data.gov's shared, heavily throttled demo key
_SECTION = re.compile(r"[0-9A-Za-z][0-9A-Za-z.-]{0,31}")
_CONTENT_URL = re.compile(
    r"/content/pkg/USCODE-(?P<year>[0-9]{4})-title(?P<title>[0-9]{1,3})/html/(?P<name>[^/]+)\.htm"
)
_API_HTM_URL = re.compile(
    r"/packages/USCODE-(?P<year>[0-9]{4})-title(?P<title>[0-9]{1,3})/granules/(?P<name>[^/]+)/htm"
)
_BLOCK_TAGS = frozenset(
    {"p", "div", "br", "li", "ul", "ol", "table", "tr", "blockquote", "pre"}
    | {f"h{n}" for n in range(1, 7)}
)
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")  # the allowlist's path-segment grammar

# Hostile-input bounds. Every scan below moves forward only and every pattern is length-bounded,
# so parsing time is linear in the (already size-limited) body.
MAX_COMMENT = 4096  # longest marker comment we accept; an unterminated/longer one is a rejection
MAX_MARKERS = 20_000  # field/document markers per document
MAX_TAG = 4096
MAX_JSON_BYTES = 1_000_000
MAX_MARK = 1024  # pagination offsetMark length
_MARKER = re.compile(
    r"\s*(?:documentid:(?P<doc>\S{1,64})|field-(?P<kind>start|end):(?P<name>[A-Za-z0-9_-]{1,64}))"
)
_CURRENT_THROUGH = re.compile(r"currentthrough:(?P<date>[0-9]{8})")
_TRACKED_FIELDS = frozenset({"head", "statute", "sourcecredit", "notes"})
# A heading-only section is recognised ONLY by its specialised heading field, never by guessing
# from the catchline's first word ("Vacant office" and "Reserved rights" are active sections).
# Only the field names seen in real govinfo data are listed; add others when they are observed.
HEAD_DISPOSITIONS = {"repealedhead": "repealed", "omittedhead": "omitted"}
_HEAD_FIELDS = frozenset({"head", *HEAD_DISPOSITIONS})  # exactly one per document
_TRACKED_FIELDS = _HEAD_FIELDS | {"statute", "sourcecredit", "notes"}
_FIELD_ORDER = ("statute", "sourcecredit", "notes")  # after the head field, never overlapping
# HTML tag names end at ASCII whitespace, "/" or ">" (not at Unicode whitespace); the first
# character must be an ASCII letter.
_TAG_NAME = re.compile(r"<(?P<close>/?)(?P<name>[A-Za-z][^\t\n\f\r /<>]{0,63})")
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
# One run of attribute text: plain characters, then at most one complete quoted value (so a ">"
# inside quotes does not end the tag). Applied with an end bound, so every attempt is bounded.
_ATTR_CHUNK = re.compile(r"""[^<>"']*(?:"[^"]*"|'[^']*')?""")
# Elements whose contents HTML treats as character data (RAWTEXT: script, style, xmp, iframe,
# noembed, noframes; RCDATA: title, textarea): a comment-looking string inside is just text, so it
# is skipped up to the end tag and holds no field markers. We do NOT emulate a browser here; any
# construct that makes the end of the region ambiguous rejects the whole document (fail closed):
#   * an end tag that carries anything but optional ASCII whitespace before ">" (attributes,
#     quotes, "/"), since where such a tag really ends depends on browser quirks;
#   * a "<!--" inside the region (the HTML "double-escaped" script data state we do not model).
# Real govinfo US Code HTML contains neither. Matching is ASCII-only (``re.ASCII``), so a Unicode
# look-alike ("ſ", no-break space) neither starts nor ends a region.
RAW_TEXT_ELEMENT_NAMES = (
    "script",
    "style",
    "xmp",
    "iframe",
    "noembed",
    "noframes",
    "title",
    "textarea",
)
_RAW_TEXT_ELEMENTS = {  # "</name" followed by an HTML end-tag delimiter (the candidate end tag)
    name: re.compile(rf"</{name}(?=[\t\n\f\r />])", re.ASCII | re.IGNORECASE)
    for name in RAW_TEXT_ELEMENT_NAMES
}
_STRICT_END_TAG_TAIL = re.compile(r"[\t\n\f\r ]*>")
_LONG_CHARREF = re.compile(r"&#[xX]?[0-9A-Fa-f]{17,}")  # a valid code point needs <= 7 digits
MAX_SECTION_TOKEN = 32
# Parser provenance (Step 18a, audit H4). Bump when the acceptance rules change; it travels on
# ``UscSection.parser`` -> ``FederalStatute.parser`` and the verifier requires the current value.
# (Kept equal to ``casescout.domain.CURRENT_STATUTE_PARSER`` by a test: ``sources`` may not import
# ``domain``.)
USC_PARSER = "govinfo-usc-html-v3"
# Elements whose contents a browser never renders as page text. Statute text (or a field marker)
# inside one is inert content a human reader would not see, so a document that has any inside a
# tracked field is rejected whole. Real govinfo U.S. Code HTML contains none.
INERT_ELEMENTS = frozenset({"template", "noscript"})
_VOID_ELEMENTS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param"}
    | {"source", "track", "wbr"}
)
_ATTRIBUTE = re.compile(r"""([^\s"'<>/=]+)(?:\s*=\s*("[^"]*"|'[^']*'|[^\s"'=<>`]+))?""", re.ASCII)
_HIDING_STYLE = re.compile(r"(?:display\s*:\s*none|visibility\s*:\s*hidden)", re.IGNORECASE)
# Common utility class names that hide content from sighted readers (Bootstrap, USWDS, WordPress,
# generic). Defense in depth only: a stylesheet is never parsed, and the real U.S. Code HTML uses
# none of these. A class-hidden element overlapping a tracked field rejects the document.
HIDDEN_CLASS_NAMES = frozenset(
    {
        "hidden",
        "hide",
        "invisible",
        "d-none",
        "display-none",
        "sr-only",
        "sr-only-focusable",
        "screen-reader-only",
        "screen-reader-text",
        "screenreader",
        "visually-hidden",
        "visuallyhidden",
        "usa-sr-only",
        "offscreen",
        "off-screen",
        "is-hidden",
        "u-hidden",
        "u-sr-only",
        "govuk-visually-hidden",
        "assistive-text",
    }
)
# A STANDALONE disposition at the head of a catchline: the word, then the end of the heading or a
# sentence/clause break ("Repealed." / "Omitted" / "Repealed, Pub. L. ..." / "Repealed]"), or the
# word followed directly by legislative history ("Repealed Pub. L. 98-473", "Omitted Act ..."). A
# catchline that merely STARTS with the word and goes on with substance ("Repealed rights of
# action", "Omitted persons") is a real section title and does not match.
_STANDALONE_DISPOSITION = re.compile(
    r"(?:repealed|omitted)(?:\s*$|\s*[.;:,\[\](]|\s+(?:pub\b|act\b|\d))", re.IGNORECASE
)
_DASHES = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-"})


# -- HTML -> text ---------------------------------------------------------------------------


def _walk(markup: str):
    """Forward, context-aware tokenizer shared by text extraction and marker scanning.

    Yields ``("text", start, end, None)``, ``("comment", start, end, None)`` and
    ``("tag", start, end, (lowercase name, is_closing))`` in document order. A comment is only
    recognised where HTML itself would: never inside a quoted attribute value and never inside
    ``<script>``/``<style>`` text. Everything is length-bounded and moves forward only, so the
    time is linear; a malformed construct (unterminated comment, declaration, tag or raw-text
    element, an over-long tag or comment) raises a value-free ``SourceError``.
    """
    n = len(markup)
    i = 0
    while i < n:
        j = markup.find("<", i)
        if j == -1:
            yield "text", i, n, None
            return
        if j > i:
            yield "text", i, j, None
        if markup.startswith("<!--", j):
            end = markup.find("-->", j + 4, j + 4 + MAX_COMMENT)
            if end == -1:
                raise SourceError("govinfo document has an unterminated or oversized comment")
            yield "comment", j, end + 3, None
            i = end + 3
            continue
        tag = _TAG_NAME.match(markup, j)
        if tag is None:
            if markup[j + 1 : j + 2] in ("!", "?"):  # declaration / processing instruction
                end = markup.find(">", j + 2, j + 2 + MAX_TAG)
                if end == -1:
                    raise SourceError("govinfo document has an unterminated declaration")
                i = end + 1
            else:  # a stray "<" is text
                yield "text", j, j + 1, None
                i = j + 1
            continue
        pos, limit = tag.end(), min(n, tag.end() + MAX_TAG)
        while (chunk := _ATTR_CHUNK.match(markup, pos, limit)).end() > pos:
            pos = chunk.end()
        if pos >= limit or markup[pos] != ">":
            raise SourceError("govinfo document has an unterminated or oversized tag")
        i = pos + 1
        name, closing = tag["name"].translate(_ASCII_LOWER), bool(tag["close"])
        if name == "plaintext" and not closing:  # never ends: the rest of the file is text
            raise SourceError("govinfo document contains a plaintext element")
        yield "tag", j, i, (name, closing)
        if not closing and name in _RAW_TEXT_ELEMENTS:
            end_tag = _RAW_TEXT_ELEMENTS[name].search(markup, i)
            if end_tag is None:
                raise SourceError(f"govinfo document has an unterminated {name} element")
            if markup.find("<!--", i, end_tag.start()) != -1:
                raise SourceError(f"govinfo document has a comment inside a {name} element")
            tail = _STRICT_END_TAG_TAIL.match(markup, end_tag.end())
            if tail is None:
                raise SourceError(f"govinfo document has an unsupported {name} end tag")
            i = tail.end()  # the element's contents are not text and hold no markers


def html_to_text(fragment: str) -> str:
    """Plain text of an HTML fragment: one line per block element, entities unescaped.

    Comments (including the inline ``<!-- PDFPage -->`` markers) vanish, tags are skipped with
    quote-aware attribute handling, ``<script>``/``<style>`` elements are dropped with their
    contents, and ``&sect;``/``&#160;`` and friends are unescaped. Raises a value-free
    ``SourceError`` for malformed markup or an unparseable entity (see ``_walk``).
    """
    if _LONG_CHARREF.search(fragment):  # bounded before unescape ever sees it
        raise SourceError("govinfo document contains an unparseable entity")
    blocks: list[str] = []
    parts: list[str] = []

    def flush() -> None:
        text = " ".join("".join(parts).split())  # collapses runs and NBSP
        if text:
            blocks.append(text)
        parts.clear()

    try:
        for kind, start, end, extra in _walk(fragment):
            if kind == "text":
                parts.append(html.unescape(fragment[start:end]))
            elif kind == "tag" and extra[0] in _BLOCK_TAGS:
                flush()
    except (ValueError, RecursionError, OverflowError) as exc:
        raise SourceError("govinfo document contains an unparseable entity") from exc
    flush()
    return "\n".join(blocks)


@dataclass(frozen=True, slots=True)
class _Document:
    document_id: str
    current_through: date | None
    fields: dict[str, tuple[int, int]]  # tracked field name -> (content start, content end)
    head_field: str  # which head-like field carries the heading (head/repealedhead/omittedhead)


def scan_document(markup: str) -> _Document:
    """One forward pass over the real comment tokens; reject anything ambiguous or incomplete.

    Markers count only where ``_walk`` finds a genuine comment, so a ``field-start`` string inside
    a quoted attribute or a ``<script>`` body is inert. Requires exactly one ``documentid``,
    exactly one head-like field (``head``, ``repealedhead`` or ``omittedhead``), at most one
    properly ordered start/end pair for each other tracked field (an unclosed or duplicated field
    is an error, never "empty"), a complete (``</html>``-terminated) document, and that the
    tracked fields are disjoint and in document order (head, statute, source credit, notes), so
    editorial notes can never be read as statutory text.
    """
    if not markup.rstrip()[-16:].lower().endswith("</html>"):
        raise SourceError("govinfo document is truncated")
    docs: list[tuple[str, date | None]] = []
    starts: dict[str, list[int]] = {}
    ends: dict[str, list[int]] = {}
    markers = 0
    for kind, start, end, _ in _walk(markup):
        if kind != "comment":
            continue
        marker = _MARKER.match(markup, start + 4, end - 3)
        if marker is None:
            continue
        markers += 1
        if markers > MAX_MARKERS:
            raise SourceError("govinfo document has too many markers")
        if marker["doc"] is not None:
            through = _CURRENT_THROUGH.search(markup, start + 4, end - 3)
            parsed: date | None = None
            if through:
                try:
                    parsed = datetime.strptime(through["date"], "%Y%m%d").date()
                except ValueError:
                    parsed = None
            docs.append((marker["doc"], parsed))
        elif marker["name"] in _TRACKED_FIELDS:
            if marker["kind"] == "start":
                starts.setdefault(marker["name"], []).append(end)
            else:
                ends.setdefault(marker["name"], []).append(start)
    if len(docs) != 1:
        raise SourceError("govinfo document does not carry exactly one document id")
    fields: dict[str, tuple[int, int]] = {}
    for name in sorted(_TRACKED_FIELDS):
        opened, closed = starts.get(name, []), ends.get(name, [])
        if len(opened) != len(closed) or len(opened) > 1:
            raise SourceError(f"govinfo document has an unclosed or repeated {name} field")
        if opened:
            if opened[0] > closed[0]:
                raise SourceError(f"govinfo document has a misordered {name} field")
            fields[name] = (opened[0], closed[0])
    heads = [name for name in sorted(_HEAD_FIELDS) if name in fields]
    if len(heads) != 1:
        raise SourceError("govinfo document does not have exactly one heading field")
    previous_end = fields[heads[0]][1]
    for name in _FIELD_ORDER:
        if name in fields:
            start, end = fields[name]
            if start < previous_end:
                raise SourceError(f"govinfo document has an overlapping or misordered {name} field")
            previous_end = end
    inert = _inert_ranges(markup)
    for name, (first, last) in fields.items():
        if any(start < last and first < end for start, end in inert):
            raise SourceError(f"govinfo document has inert or hidden content in its {name} field")
    return _Document(docs[0][0], docs[0][1], fields, heads[0])


def _is_hidden(tag_source: str) -> bool:
    """Whether an opening tag marks its element as not shown: ``hidden``, ``aria-hidden="true"``,
    an inline ``display:none`` / ``visibility:hidden``, or a well-known hiding utility class
    (``HIDDEN_CLASS_NAMES``; we cannot judge arbitrary class names without the stylesheet).
    Attributes are tokenised (quote-aware), so the words inside another attribute's value
    (``title="hidden"``) are not a match."""
    for attribute in _ATTRIBUTE.finditer(tag_source):
        name = attribute[1].translate(_ASCII_LOWER)
        value = (attribute[2] or "").strip("\"'")
        if name == "hidden" or (name == "aria-hidden" and value.strip().lower() == "true"):
            return True
        if name == "class" and HIDDEN_CLASS_NAMES & set(value.translate(_ASCII_LOWER).split()):
            return True
        if name == "style" and _HIDING_STYLE.search(value):
            return True
    return False


def _inert_ranges(markup: str) -> list[tuple[int, int]]:
    """Source ranges ``(start, end)`` of every inert (``template``, ``noscript``) or hidden element.

    One forward pass with an open-element stack. A closing tag closes the nearest open element of
    that name (and anything left open above it, as HTML would), a closing tag with no open match is
    ignored, and an element still open at the end runs to the end of the document: fail closed.
    Each pop is paid for by its push, so the pass is linear."""
    ranges: list[tuple[int, int]] = []
    stack: list[tuple[str, bool, int]] = []
    open_names: dict[str, int] = {}
    for kind, start, end, extra in _walk(markup):
        if kind != "tag":
            continue
        name, closing = extra
        if closing:
            if not open_names.get(name):
                continue
            while stack:
                top_name, flagged, opened = stack.pop()
                open_names[top_name] -= 1
                if flagged:
                    ranges.append((opened, end))
                if top_name == name:
                    break
            continue
        if name in _VOID_ELEMENTS:
            continue
        flagged = name in INERT_ELEMENTS or _is_hidden(markup[start + 1 + len(name) : end])
        stack.append((name, flagged, start))
        open_names[name] = open_names.get(name, 0) + 1
    ranges.extend((opened, len(markup)) for _name, flagged, opened in stack if flagged)
    return ranges


def _normalize_section(value: str) -> str:
    return value.translate(_DASHES).strip().lower()


def _split_heading(heading: str) -> tuple[str, str]:
    """``(section number, catchline)`` from ``§1983. Civil action`` / ``[§1. Repealed. ...]``.

    Deterministic, no backtracking: strip one optional ``[``, require one ``§``, skip spaces, then
    take a bounded token that must end in ``.``. Anything else (``§§`` ranges, a missing sign, an
    over-long or unterminated token) is a ``SourceError``.
    """
    n = len(heading)
    i = 0
    while i < n and heading[i] == " ":
        i += 1
    if i < n and heading[i] == "[":
        i += 1
    if i >= n or heading[i] != "§":
        raise SourceError("govinfo document has no recognizable section heading")
    i += 1
    while i < n and heading[i] == " ":
        i += 1
    end = i
    while end < n and heading[end] != " " and end - i <= MAX_SECTION_TOKEN:
        end += 1
    token = heading[i:end]
    if not token.endswith(".") or len(token) - 1 > MAX_SECTION_TOKEN or len(token) < 2:
        raise SourceError("govinfo document has no recognizable section heading")
    return token[:-1], heading[end:].strip()


def _document_identity(document_id: str) -> str:
    """``42_1983`` or, for a repealed section, ``18_[1``: drop that one leading bracket."""
    prefix, sep, rest = document_id.partition("_")
    return f"{prefix}{sep}{rest[1:] if rest.startswith('[') else rest}"


# -- parsing --------------------------------------------------------------------------------


def _cached_at(response: httpx.Response) -> datetime:
    raw = response.headers.get("x-casescout-cached-at")  # set by the gateway on a cache hit
    if raw:
        try:
            return datetime.fromtimestamp(float(raw), UTC)
        except (ValueError, OverflowError, OSError):
            pass
    return datetime.now(UTC)


def _last_modified(response: httpx.Response) -> datetime | None:
    raw = response.headers.get("last-modified")
    if not raw:
        return None
    try:
        when = email.utils.parsedate_to_datetime(raw)
    except (TypeError, ValueError, OverflowError):  # unreadable or out-of-range: no timestamp
        return None
    return when if when.tzinfo else when.replace(tzinfo=UTC)


def _identify(url: httpx.URL, title: int, section: str) -> tuple[int, str]:
    """Edition year and canonical URL of a content/htm response, checked against the request."""
    if url.host == GOVINFO_WWW_HOST:
        match = _CONTENT_URL.fullmatch(url.path)
    elif url.host == GOVINFO_API_HOST:
        match = _API_HTM_URL.fullmatch(url.path)
    else:
        match = None
    if match is None:
        raise SourceError(f"unexpected govinfo document location: {url.host}{url.path}")
    if int(match["title"]) != title or not match["name"].lower().endswith(f"-sec{section.lower()}"):
        raise SourceError("govinfo returned a different section than requested")
    return int(match["year"]), f"https://{url.host}{url.path}"


def parse_usc_section(
    title: int, section: str, include_notes: bool, response: httpx.Response
) -> UscSection:
    """Parse a govinfo U.S. Code section HTML response (link-service content or API ``/htm``).

    Raises ``SourceError`` for anything that is not the complete, self-consistent document of the
    requested section: wrong URL, content type, document id or heading number, truncation, or an
    unclosed/duplicated field. Such a response is never cached. A section that legitimately has
    only a heading (repealed, omitted) carries no ``statute`` field and parses with ``text=""``.
    """
    if "html" not in response.headers.get("content-type", "").lower():
        raise SourceError("govinfo did not return an HTML document")
    markup = response.content.decode("utf-8", errors="replace")
    edition_year, source_url = _identify(response.request.url, title, section)
    doc = scan_document(markup)
    if _normalize_section(_document_identity(doc.document_id)) != _normalize_section(
        f"{title}_{section}"
    ):
        raise SourceError("govinfo document id does not match the requested section")

    def text_of(name: str) -> str | None:
        span = doc.fields.get(name)
        return html_to_text(markup[span[0] : span[1]]) if span else None

    heading = (text_of(doc.head_field) or "").replace("\n", " ")
    number, catchline = _split_heading(heading)
    if _normalize_section(number) != _normalize_section(section):
        raise SourceError("govinfo document heading is for a different section")
    text = text_of("statute") or ""
    # Heading-only is legitimate solely under a specialised heading field (repealedhead, ...);
    # an ordinary head always needs statutory text, whatever its catchline says.
    disposition = HEAD_DISPOSITIONS.get(doc.head_field)
    if not text and disposition is None:
        raise SourceError("govinfo document has no statutory text")
    # Contradictory documents (audit H4): a section published as repealed/omitted has NO body, so
    # a body beside such a heading is not statute text we can vouch for. Two shapes: a specialised
    # repealed/omitted head field with a statute body, and an ordinary head whose catchline is a
    # STANDALONE disposition (bracketed or not: "[§1. Repealed. Pub. L. ...]", "§1. Omitted") with a
    # body. A catchline that merely starts with the word ("Repealed rights of action") is a real
    # title and is never judged by its first word (see HEAD_DISPOSITIONS).
    if text and (disposition is not None or _STANDALONE_DISPOSITION.match(catchline)):
        raise SourceError("govinfo document has a repealed or omitted heading with statutory text")
    try:
        return UscSection(
            title=title,
            section=section,
            heading=heading,
            text=text,
            disposition=disposition,
            source_credit=text_of("sourcecredit") or None,
            notes=(text_of("notes") or None) if include_notes else None,
            edition_year=edition_year,
            current_through=doc.current_through,
            last_modified=_last_modified(response),
            source_url=source_url,
            retrieved_at=_cached_at(response),
            parser=USC_PARSER,
        )
    except ValidationError:
        raise SourceError("unexpected govinfo document shape") from None


def _json(response: httpx.Response, what: str) -> dict[str, Any]:
    """A JSON object, or a value-free ``SourceError`` (oversized, deeply nested, not an object)."""
    if len(response.content) > MAX_JSON_BYTES:
        raise SourceError(f"unexpected response from govinfo ({what})")
    try:
        body = response.json()
    except (ValueError, RecursionError):  # RecursionError: pathologically nested arrays/objects
        raise SourceError(f"unexpected response from govinfo ({what})") from None
    if not isinstance(body, dict):
        raise SourceError(f"unexpected response from govinfo ({what})")
    return body


def _parse_package(package_id: str, response: httpx.Response) -> str:
    if _json(response, "package summary").get("packageId") != package_id:
        raise SourceError("govinfo package summary does not match the requested package")
    return package_id


@dataclass(frozen=True, slots=True)
class _SearchPage:
    granules: list[str]  # ids in the requested package that end with -sec{section}
    mark: str | None  # opaque continuation to request the next page, if any
    more: bool  # the server signalled further results (even if we cannot continue)


def _parse_search(package_id: str, section: str, response: httpx.Response) -> _SearchPage:
    """Validate a search page strictly: a malformed shape is an error, never a (cached) miss."""
    body = _json(response, "search")
    results = body.get("results")
    if not isinstance(results, list) or len(results) > SEARCH_PAGE_SIZE:
        raise SourceError("unexpected response from govinfo (search)")
    suffix = f"-sec{section}".lower()
    prefix = f"{package_id}-".lower()
    found: list[str] = []
    for item in results:
        granule = item.get("granuleId") if isinstance(item, dict) else None
        package = item.get("packageId") if isinstance(item, dict) else None
        if not isinstance(granule, str) or not isinstance(package, str):
            raise SourceError("unexpected response from govinfo (search)")
        if not _NAME.fullmatch(granule):  # it becomes a URL path segment: grammar first
            raise SourceError("unexpected granule id in govinfo search results")
        lowered = granule.lower()
        if package == package_id and lowered.startswith(prefix) and lowered.endswith(suffix):
            found.append(granule)
    mark = body.get("offsetMark")
    if mark is not None:
        if not isinstance(mark, str) or len(mark) > MAX_MARK:
            raise SourceError("unexpected response from govinfo (search)")
        try:
            mark.encode("utf-8")  # an unpaired surrogate would poison every later request
        except UnicodeEncodeError:
            raise SourceError("unexpected response from govinfo (search)") from None
    more = bool(body.get("nextPage")) or len(results) >= SEARCH_PAGE_SIZE
    return _SearchPage(found, mark if more and mark else None, more)


def _parse_granule_summary(package_id: str, granule_id: str, response: httpx.Response) -> str:
    """The granule's ``/htm`` URL; it must be exactly the one we would build ourselves."""
    body = _json(response, "granule summary")
    download = body.get("download")
    link = download.get("txtLink") if isinstance(download, dict) else None
    expected = f"{API_URL}/packages/{package_id}/granules/{granule_id}/htm"
    if body.get("granuleId") != granule_id or link != expected:
        raise SourceError("govinfo granule summary does not match the requested granule")
    return expected


# -- client ---------------------------------------------------------------------------------


class GovinfoClient:
    def __init__(
        self,
        gateway: HttpGateway,
        *,
        api_key: SecretStr | str | None = None,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
        today: Callable[[], date] = lambda: datetime.now(UTC).date(),
    ) -> None:
        if not isinstance(gateway, HttpGateway):
            raise TypeError("a configured HttpGateway (with a budget) is required")
        self._gw = gateway
        self._key = SecretStr(api_key) if isinstance(api_key, str) else api_key
        self._max_bytes = max_response_bytes
        self._today = today

    @classmethod
    def create(
        cls,
        *,
        api_key: SecretStr | str | None,
        cache: HttpCache | None,
        budget: ApiBudget,
        priority: Priority | str = Priority.QUERY,
        transport: httpx.BaseTransport | None = None,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
        **gateway_kwargs: Any,
    ) -> GovinfoClient:
        gateway = HttpGateway(
            budget=budget, cache=cache, priority=priority, transport=transport, **gateway_kwargs
        )
        configure_logging()
        return cls(gateway, api_key=api_key, max_response_bytes=max_response_bytes)

    def close(self) -> None:
        self._gw.close()

    def __repr__(self) -> str:  # never expose the key
        return f"GovinfoClient(api_key={'set' if self._key else 'unset'})"

    # -- public API ------------------------------------------------------------------------

    def get_usc_section(
        self, title: int, section: str, *, include_notes: bool = True
    ) -> UscSection | None:
        """Text and currency of ``{title} U.S.C. § {section}``; ``None`` if it does not exist.

        ``ValueError`` for an invalid title/section (before any request). Raises ``SourceError``
        subclasses for network/parse failures once the API fallback is also exhausted, and
        ``MissingApiKeyError`` if the link service failed and no API key is configured.
        """
        if isinstance(title, bool) or not isinstance(title, int) or not 1 <= title <= MAX_TITLE:
            raise ValueError(f"title must be an integer from 1 to {MAX_TITLE}")
        if not isinstance(section, str) or not _SECTION.fullmatch(section):
            raise ValueError("section must be 1-32 letters, digits, '.' or '-'")
        parse = partial(parse_usc_section, title, section, include_notes)
        try:
            return self._gw.request(
                "GET",
                f"{LINK_URL}/{title}/{section}",
                params={"link-type": "html"},
                ttl=TTL_GOVINFO,
                max_bytes=self._max_bytes,
                parse=parse,
            )
        except (BudgetExhausted, DisallowedRequest, EgressDisabled):
            raise  # throttling, refused and local-only requests are never papered over by the fallback
        except SourceError as exc:
            # Only the link endpoint itself saying 400 means "no such section". A 400 on the
            # content hop after a good 302 is a broken response, so it goes to the fallback.
            if (
                exc.status_code == 400
                and exc.hop_host == GOVINFO_WWW_HOST
                and exc.hop_path is not None
                and GOVINFO_LINK_PATH.fullmatch(exc.hop_path)
            ):
                return None
            logger.warning("govinfo link service failed (%s); trying the API", type(exc).__name__)
            return self._via_api(title, section, parse, exc)

    # -- API fallback ----------------------------------------------------------------------

    def _credential(self, cause: SourceError) -> Credential:
        value = self._key.get_secret_value() if self._key is not None else ""
        if not value:
            raise MissingApiKeyError(
                "the govinfo link service failed and GOVINFO_API_KEY is not set, "
                f"so the API fallback is unavailable (link service: {cause})"
            ) from cause
        if value != PUBLIC_DEMO_KEY and not _API_KEY.fullmatch(value):
            # Checked before the header is built; the message deliberately omits the value.
            raise InvalidApiKeyError(
                "GOVINFO_API_KEY is malformed (expected 20-100 letters/digits)"
            ) from None
        return Credential(API_URL, API_KEY_HEADER, self._key)

    def _api_get(
        self, path: str, credential: Credential, parse: Callable[[httpx.Response], Any]
    ) -> Any:
        return self._gw.request(
            "GET",
            f"{API_URL}{path}",
            credential=credential,
            ttl=TTL_GOVINFO,
            max_bytes=min(self._max_bytes, MAX_JSON_BYTES),
            parse=parse,
        )

    def _via_api(
        self,
        title: int,
        section: str,
        parse: Callable[[httpx.Response], UscSection],
        cause: SourceError,
    ) -> UscSection:
        """Fallback lookup. It never returns ``None``: only the link endpoint's own 400 means
        "no such section", so every dead end here is ``DiscoveryInconclusive`` (degraded)."""
        credential = self._credential(cause)
        package_id = self._find_package(title, credential)
        granule_id = self._find_granule(package_id, section, credential)
        url = self._api_get(
            f"/packages/{package_id}/granules/{granule_id}/summary",
            credential,
            partial(_parse_granule_summary, package_id, granule_id),
        )
        return self._gw.request(
            "GET",
            url,
            credential=credential,
            ttl=TTL_GOVINFO,
            max_bytes=self._max_bytes,
            parse=parse,
        )

    def _find_package(self, title: int, credential: Credential) -> str:
        """Newest edition that has this title: probe years downward (404 = not that year)."""
        year = self._today().year
        for candidate in range(year, year - EDITION_PROBES, -1):
            package_id = f"USCODE-{candidate}-title{title}"
            try:
                return self._api_get(
                    f"/packages/{package_id}/summary",
                    credential,
                    partial(_parse_package, package_id),
                )
            except NotFound:
                continue
        raise DiscoveryInconclusive(
            f"no USCODE edition of title {title} found in the last {EDITION_PROBES} years"
        )

    def _find_granule(self, package_id: str, section: str, credential: Credential) -> str:
        """Search discovers the granule id; only an exact ``-sec{section}`` id is accepted.

        UNVERIFIED LIVE: the query shape below (a quoted ``"Sec. {section}"`` phrase within the
        package) could not be confirmed against api.govinfo.gov (the DEMO_KEY quota ran out; the
        ``granuleid:*`` wildcard returned 500 and ``heading:"Sec. N"`` returned nothing). Confirm
        with a real key. Because the shape is unverified, an empty result is *not* evidence the
        section is absent, so it is reported as inconclusive rather than as "not found".
        """
        mark: str | None = "*"
        more = False
        for _ in range(SEARCH_MAX_PAGES):
            body = {
                "query": f'collection:USCODE AND packageid:{package_id} AND "Sec. {section}"',
                "pageSize": SEARCH_PAGE_SIZE,
                "offsetMark": mark,
                "sorts": [{"field": "lastModified", "sortOrder": "DESC"}],
            }
            page = self._gw.request(
                "POST",
                f"{API_URL}/search",
                json=body,
                credential=credential,
                ttl=TTL_SEARCH,
                max_bytes=min(self._max_bytes, MAX_JSON_BYTES),
                parse=partial(_parse_search, package_id, section),
            )
            if page.granules:
                return page.granules[0]
            mark, more = page.mark, page.more
            if mark is None:
                break
        reason = "more results remain after the page limit" if more else "no matching granule"
        raise DiscoveryInconclusive(f"govinfo search for {package_id} was inconclusive: {reason}")


__all__ = ["GovinfoClient", "html_to_text", "parse_usc_section"]
