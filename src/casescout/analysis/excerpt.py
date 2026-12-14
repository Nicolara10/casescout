"""Build the VERIFIED EXCERPT part of a shown case (Step 18d, audit H3). Pure: ``domain``, the
pure ``analysis.framing`` / ``analysis.textguard`` modules and ``eyecite`` (imported lazily).

What code can PROVE about a model-chosen passage is small: its text occurs word for word in the
stored court writing (``analysis.quotes``). This module adds what a reader needs to judge it, all
derived from the STORED opinion and never from a draft or a model:

* **Context**: a little verified text on each side of the excerpt, contiguous with it, inside the
  same eligible span and the same paragraph (at most :data:`MAX_BEFORE` / :data:`MAX_AFTER`
  characters). It is shown greyed; it is not part of the verified claim.
* **Framing cues**: fixed phrases in the sentence around the excerpt that suggest the court may be
  describing an argument it rejected or assumed (``analysis.framing``).
* **Nested authorities**: case names and reporter citations INSIDE the excerpt. Each is checked
  against the LOCAL corpus only (the caller supplies ``resolved``: citation key -> cluster id for
  keys exactly one stored case owns). A found citation is ``IN_CORPUS`` (it may link); anything
  else is ``NOT_CHECKED`` and is shown as such. Nothing here is "verified authority", and a nested
  citation that is not found is never a fabricated-authority event: it came from a real opinion.
* The **role** (court or plurality) and **basis**, recomputed from the stored record.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Final

from casescout.analysis import textguard
from casescout.analysis.framing import framing_cues
from casescout.domain import (
    DEFAULT_POLICY,
    AttributionPolicy,
    FramingCue,
    NestedAuthority,
    NestedKind,
    NestedPart,
    NestedStatus,
    Opinion,
    SourceSpan,
    VerifiedExcerpt,
    WritingRole,
    eligible_spans,
    excerpt_role,
)
from casescout.domain.loglock import silence_eyecite_logs
from casescout.domain.templates import excerpt_label

MAX_BEFORE: Final = 300  # characters of context before the excerpt (the sentence + one prior)
MAX_AFTER: Final = 200  # characters of context after it (to the end of the sentence)
MAX_FRAMING_AFTER: Final = 400  # how far past the excerpt the framing scan reads (same sentence)
MAX_NESTED: Final = 24  # nested mentions reported per excerpt
_SEARCH_BACK: Final = 900  # how far back sentence starts are looked for
_SEARCH_FWD: Final = 700

# A sentence boundary: terminal punctuation, optional closing quotes/brackets, whitespace, then a
# capital, quote or opening bracket. Bounded quantifiers only.
_BOUNDARY = re.compile(r"(?P<end>[.?!][\"'”’)\]]{0,3})[ \t]{1,4}(?=[A-Z\"“‘(\[])")
_ABBREVIATIONS: Final = frozenset(
    [
        "v",
        "vs",
        "inc",
        "co",
        "corp",
        "ltd",
        "llc",
        "no",
        "nos",
        "st",
        "dr",
        "mr",
        "mrs",
        "ms",
        "mt",
        "ft",
        "cir",
        "ct",
        "dist",
        "fla",
        "stat",
        "supp",
        "ann",
        "app",
        "ed",
        "div",
        "cf",
        "id",
        "e.g",
        "i.e",
        "u.s",
        "s",
        "p",
        "f",
        "so",
        "jr",
        "sr",
        "sec",
        "secs",
        "para",
        "art",
        "cl",
    ]
)


def _real_boundary(text: str, m: re.Match[str], lo: int) -> bool:
    """Is the boundary match ``m`` a real sentence end (not "v. Jones", "U.S.", an initial)?"""
    j = m.start()
    k = j
    while k > lo and (text[k - 1].isalnum() or text[k - 1] in "'’"):
        k -= 1
    token = text[k:j].lower()
    return not (
        text[j] == "." and (token in _ABBREVIATIONS or (len(token) == 1 and token.isalpha()))
    )


def _starts(text: str, lo: int, hi: int) -> list[int]:
    """Offsets in ``[lo, hi]`` where a sentence begins (``lo`` itself counts)."""
    starts = [lo]
    for m in _BOUNDARY.finditer(text, lo, hi):
        if _real_boundary(text, m, lo):
            starts.append(m.end())
    return starts


def _paragraph_bounds(text: str, start: int, end: int, lo: int, hi: int) -> tuple[int, int]:
    """The paragraph (blank-line separated) around ``[start, end)``, clamped to ``[lo, hi]``."""
    p_lo = text.rfind("\n\n", lo, start)
    p_hi = text.find("\n\n", end, hi)
    return (lo if p_lo < 0 else p_lo + 2), (hi if p_hi < 0 else p_hi)


@dataclass(frozen=True, slots=True)
class Surrounding:
    before: SourceSpan | None
    after: SourceSpan | None
    framing_window: str  # from the sentence containing the excerpt's start to the end of the sentence it ends in


def _word_start(text: str, pos: int, limit: int) -> int:
    """``pos`` moved forward to the start of the next word (so a hard cut never splits one)."""
    while pos < limit and not text[pos - 1].isspace():
        pos += 1
    return pos


def surrounding(
    opinion: Opinion, span: SourceSpan, policy: AttributionPolicy = DEFAULT_POLICY
) -> Surrounding | None:
    """Context and framing window for ``span`` inside ``opinion``, or ``None`` when the span is not
    inside one ELIGIBLE span of it (the caller treats that as unverified)."""
    text = opinion.text
    if span.end > len(text) or text[span.start : span.end] != span.text:
        return None
    eligible = next(
        (
            s
            for s in eligible_spans(opinion, policy)
            if s.char_start <= span.start and span.end <= s.char_end
        ),
        None,
    )
    if eligible is None:
        return None
    lo, hi = eligible.char_start, min(eligible.char_end, len(text))
    p_lo, p_hi = _paragraph_bounds(text, span.start, span.end, lo, hi)

    # -- before: the sentence containing the excerpt's start, plus one prior sentence ----------
    back = max(p_lo, span.start - _SEARCH_BACK)
    starts = [s for s in _starts(text, back, min(len(text), span.start + 2)) if s <= span.start]
    c0 = starts[-1]
    c1 = starts[-2] if len(starts) >= 2 else None
    if c1 is not None and span.start - c1 <= MAX_BEFORE:
        before_start = c1
    elif span.start - c0 <= MAX_BEFORE:
        before_start = c0
    else:
        before_start = _word_start(text, span.start - MAX_BEFORE, span.start)
    window_start = c0 if span.start - c0 <= MAX_BEFORE else before_start
    before = _span(opinion, span, before_start, span.start)

    # -- after: through the end of the sentence the excerpt ends in (or follows) ---------------
    after_end = _sentence_end(text, span.end, p_hi, MAX_AFTER)
    after = _span(opinion, span, span.end, after_end)
    # The framing window runs through the end of that sentence too (not just to the excerpt's end),
    # so "...X. That argument is without merit." right after the proposition is seen. It is longer
    # than the displayed context but still bounded.
    window_end = _sentence_end(text, span.end, p_hi, MAX_FRAMING_AFTER)
    return Surrounding(before, after, text[window_start:window_end])


def _sentence_end(text: str, pos: int, limit: int, cap: int) -> int:
    """End of the sentence that ends at or after ``pos`` (through its closing marks), never past
    ``limit`` (the paragraph end) and at most ``cap`` characters on, cut at a space."""
    fwd = min(limit, pos + _SEARCH_FWD)
    m = next((b for b in _BOUNDARY.finditer(text, pos, fwd) if _real_boundary(text, b, pos)), None)
    if m is not None:
        end = m.end("end")
    elif fwd < limit or limit - pos <= cap:
        end = min(fwd, limit)
    else:
        end = pos
    if end - pos > cap:
        cut = text.rfind(" ", pos, pos + cap)
        end = cut if cut > pos else pos
    return end


def _span(opinion: Opinion, base: SourceSpan, start: int, end: int) -> SourceSpan | None:
    text = opinion.text
    if start == base.end and end > start:  # context AFTER: drop trailing whitespace only
        end = start + len(text[start:end].rstrip())
    if end <= start or not text[start:end].strip():
        return None
    return SourceSpan(
        cluster_id=base.cluster_id,
        opinion_id=base.opinion_id,
        start=start,
        end=end,
        text=text[start:end],
    )


def framing_for(
    opinion: Opinion, span: SourceSpan, policy: AttributionPolicy = DEFAULT_POLICY
) -> list[FramingCue]:
    """Framing cues for ``span`` (empty when the span is not inside an eligible span)."""
    around = surrounding(opinion, span, policy)
    return [] if around is None else framing_cues(around.framing_window)


# -- nested authorities ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Mention:
    """A case name or citation at ``text[start:end]`` of a displayed text; ``keys`` are the
    alternative ``volume|reporter|page`` strings of a FULL reporter citation (empty for a name, a
    short cite, ``Id.`` or ``supra``). Offsets are code points (Python string indices)."""

    start: int
    end: int
    kind: NestedKind
    keys: tuple[str, ...] = ()


def _full_cite_keys(cite: object) -> tuple[str, ...]:
    groups = getattr(cite, "groups", {})
    volume = str(groups.get("volume") or "").strip()
    page = str(groups.get("page") or "").strip()
    if not volume or not page:
        return ()
    editions = {e.short_name for e in getattr(cite, "all_editions", ()) if e.short_name}
    if not editions:
        reporter = str(cite.corrected_reporter() or "").strip()  # type: ignore[attr-defined]
        editions = {reporter} if reporter else set()
    return tuple(sorted(f"{volume}|{reporter}|{page}" for reporter in editions))


def nested_mentions(text: str) -> list[Mention]:
    """Case names and reporter citations (and ``Id.``/``supra``) inside ``text``, in order, at most
    :data:`MAX_NESTED`. A case NAME is never joined to the citation next to it: the name was not
    matched to the stored case, so a link built on the citation must not carry (or be labelled
    with) a caption nobody checked. Only the reporter token is a citation mention."""
    from eyecite import get_citations  # lazy: eyecite loads its reporter database on import
    from eyecite.models import FullCaseCitation, IdCitation, ShortCaseCitation, SupraCitation

    if not text.strip():
        return []
    silence_eyecite_logs()  # it would log matched text at WARNING
    found: list[Mention] = []
    for cite in get_citations(text):
        if isinstance(cite, FullCaseCitation | ShortCaseCitation | IdCitation | SupraCitation):
            start, end = cite.span()
            keys = _full_cite_keys(cite) if isinstance(cite, FullCaseCitation) else ()
            found.append(Mention(start, end, NestedKind.CITATION, keys))
    for flag in textguard.scan(text, []):
        if flag.kind is textguard.FlagKind.CASE_NAME:
            found.append(Mention(flag.start, flag.end, NestedKind.CASE_NAME))
    found.sort(key=lambda m: (m.start, m.end))
    merged: list[Mention] = []
    for m in found:  # drop anything overlapping an earlier mention
        if merged and m.start < merged[-1].end:
            continue
        if 0 <= m.start < m.end <= len(text):
            merged.append(m)
    return merged[:MAX_NESTED]


def nested_keys(text: str) -> list[str]:
    """Every ``volume|reporter|page`` key of a full citation inside ``text`` (for the local lookup)."""
    return sorted({k for m in nested_mentions(text) for k in m.keys})


def nested_texts(
    opinion: Opinion, span: SourceSpan, policy: AttributionPolicy = DEFAULT_POLICY
) -> dict[NestedPart, str]:
    """The three DISPLAYED texts whose citations are marked: context before, the excerpt, context
    after (the first and last may be absent)."""
    around = surrounding(opinion, span, policy)
    if around is None:
        return {}
    parts = {NestedPart.BEFORE: around.before, NestedPart.AFTER: around.after}
    out = {p: ctx.text for p, ctx in parts.items() if ctx is not None}
    out[NestedPart.EXCERPT] = span.text
    return out


def nested_authorities(
    text: str,
    resolved: Mapping[str, int],
    ambiguous: Collection[str] = (),
    part: NestedPart = NestedPart.EXCERPT,
) -> list[NestedAuthority]:
    """The nested authorities of one displayed text. ``resolved`` maps a citation key to the ONE
    stored cluster that has it; ``ambiguous`` lists keys several stored clusters share. A mention
    is ``IN_CORPUS`` only when at least one of its keys resolved, they all agree on one cluster, and
    NONE of its keys is ambiguous (an ambiguous answer is not a miss: it never lets another key's
    answer be picked in its place). Names, short cites, ``Id.`` and ``supra`` are always
    ``NOT_CHECKED``."""
    out: list[NestedAuthority] = []
    for m in nested_mentions(text):
        clusters = {resolved[k] for k in m.keys if k in resolved}
        if len(clusters) == 1 and not any(k in ambiguous for k in m.keys):
            out.append(
                NestedAuthority(
                    part=part,
                    start=m.start,
                    end=m.end,
                    kind=m.kind,
                    status=NestedStatus.IN_CORPUS,
                    cluster_id=next(iter(clusters)),
                )
            )
        else:
            out.append(
                NestedAuthority(
                    part=part,
                    start=m.start,
                    end=m.end,
                    kind=m.kind,
                    status=NestedStatus.NOT_CHECKED,
                )
            )
    return out


# -- the excerpt ---------------------------------------------------------------------------------


def build_excerpt(
    span: SourceSpan,
    opinion: Opinion,
    policy: AttributionPolicy = DEFAULT_POLICY,
    resolved: Mapping[str, int] | None = None,
    ambiguous: Collection[str] = (),
) -> VerifiedExcerpt | None:
    """The :class:`VerifiedExcerpt` for an ALREADY-VERIFIED ``span`` of ``opinion``, rebuilt from
    the stored record: role and basis from the opinion, context and framing from its text, nested
    authorities (in the excerpt AND the displayed context) from that text and the local
    resolutions. ``None`` when the opinion cannot show the span at all (no role, or the span is not
    inside an eligible span)."""
    role = excerpt_role(opinion, policy)
    around = surrounding(opinion, span, policy)
    if role is None or around is None or opinion.writing_basis is None:
        return None
    cues = framing_cues(around.framing_window)
    nested: list[NestedAuthority] = []
    for part, text in nested_texts(opinion, span, policy).items():
        nested.extend(nested_authorities(text, resolved or {}, ambiguous, part))
    return VerifiedExcerpt(
        span=span,
        role=role,
        writing_basis=opinion.writing_basis,
        context_before=around.before,
        context_after=around.after,
        framing=cues,
        nested=nested,
        label=excerpt_label(
            plurality=role is WritingRole.PLURALITY,
            framing=cues,
            has_nested=bool(nested),
        ),
    )


def displayed_ranges(
    opinion: Opinion, span: SourceSpan, policy: AttributionPolicy = DEFAULT_POLICY
) -> tuple[int, int] | None:
    """The ``[start, end)`` range of ``opinion.text`` that is DISPLAYED for ``span`` (context before
    through context after), or ``None`` if the span cannot be shown. The agent masks it out of the
    text it scans for remote Citation Lookup candidates: nothing shown in an excerpt may cause a
    request."""
    around = surrounding(opinion, span, policy)
    if around is None:
        return None
    start = around.before.start if around.before is not None else span.start
    end = around.after.end if around.after is not None else span.end
    return start, end


__all__ = [
    "MAX_AFTER",
    "MAX_BEFORE",
    "Mention",
    "Surrounding",
    "build_excerpt",
    "displayed_ranges",
    "framing_for",
    "nested_authorities",
    "nested_keys",
    "nested_mentions",
    "nested_texts",
    "surrounding",
]
