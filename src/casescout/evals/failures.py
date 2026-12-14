"""Failure-category detection and redaction for the baseline (ARCHITECTURE §14).

Each baseline item (model-written name, citation, quote, claimed stance) is classified into exactly
ONE outcome with the SAME gates CaseScout uses: eyecite citation parsing + the store's citation
index (the closed world), ``textguard`` name matching, and ``analysis.quotes.verify_span`` (exact,
normalized, 40-600 characters, no ellipsis, inside an attributable writing). Nothing here is weaker
than the real pipeline; the baseline simply has none of the pipeline's filtering before it.

Precedence (an item that fails several ways is counted once, under the first that applies; this is
the declaration order of :class:`~casescout.domain.FailureCategory`):

1. ``nonexistent_citation``: the citation text does not resolve to exactly ONE stored case: every
   citation in it must resolve, all to the same case (no parsable reporter citation, an unknown
   one, an ambiguous one, or a real cite beside a fake parallel cite all fail). Without a case
   there is nothing to check a name or a quote against. An over-long field fails its own gate
   (citation > 200, name > 300, quote > 2000 characters) rather than failing the whole run.
2. ``unknown_case_name``: the citation resolves, but the stated name is not that case's stored name
   (``textguard.normalize_name`` equality, or the stored name followed by more text; a name that
   merely contains a ``v.`` pattern textguard does not know is also a mismatch). Matching is
   strict, so a Bluebook short name ("Bell Atl. Corp. v. Twombly" for the stored "Bell Atlantic
   Corp. v. Twombly") counts AGAINST the baseline: a conservative bias that flatters CaseScout.
   Such near-misses are still counted here, and ALSO as the ``short_name_mismatch`` sub-count.
3. ``unverifiable_quote``: the quote is not found word-for-word in any opinion of that case (or is
   outside the 40-600 character / no-ellipsis bounds).
4. ``dissent_sourced``: the quote IS in the case's text, but not inside court-authored (majority)
   writing. Sub-counts: ``separate_writing`` (a dissent or concurrence) versus ``non_court_text``
   (a syllabus, headnote, caption or any other text no court wrote).
5. ``out_of_jurisdiction``: everything verified, but the stored case is outside the courts / dates
   CaseScout's hard filters allow for this matter. The filters come from CaseScout's own reading of
   the issue; CaseScout never retrieves such a case, the baseline has no filter to stop it.
   Pass the filters the agent ACTUALLY applied (``AgentRun.filters``, Step 17): they carry the
   date range. Filters rebuilt from an ``IssueSummary`` have none, so a case outside a user-stated
   date range would go uncounted (conservative). Sub-counts: ``court_scope`` versus ``date_range``
   (which also covers a court's cutoff, e.g. ca5).

An item that passes all five is VERIFIED and is rendered ONLY from the store (the stored ``Case`` and
the stored passage); the baseline's own strings are discarded. A failed item becomes a
``BaselineRedaction`` (its category and the fixed placeholder); none of its text survives.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from casescout.analysis import textguard
from casescout.analysis.quotes import verify_span
from casescout.domain import (
    ATTRIBUTION_VERSION,
    FABRICATED_CATEGORIES,
    REDACTED_PLACEHOLDER,
    REPORTERS,
    BaselineRedaction,
    BaselineReport,
    BaselineStance,
    BaselineVerifiedItem,
    Case,
    Chunk,
    FailureCategory,
    Opinion,
    SourceSpan,
    Span,
    SubCategory,
    UsageSummary,
    WritingBasis,
    eligible_spans,
)
from casescout.evals.baseline import (
    MAX_CITATION_CHARS,
    MAX_NAME_CHARS,
    MAX_QUOTE_CHARS,
    BaselineItem,
)
from casescout.graph import citation_cover
from casescout.retrieval import SearchFilters, date_int
from casescout.store import MetadataStore

_QUOTE_MARKS = '"“”„‟«» \t\r\n'


class CompareLeak(RuntimeError):
    """The comparison result held something that is not store-derived. Message is fixed text only."""


# -- classification ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Classified:
    """One item's outcome: verified (``verified`` set), or a failure ``category`` and, where the
    strict classifier's bias can be named, a ``sub`` cause."""

    verified: BaselineVerifiedItem | None = None
    category: FailureCategory | None = None
    sub: SubCategory | None = None


def classify_item(
    item: BaselineItem, store: MetadataStore, filters: SearchFilters | None
) -> BaselineVerifiedItem | FailureCategory:
    """The one outcome for ``item`` (see the module docstring for the precedence).

    ``filters`` are CaseScout's hard filters for the matter; ``None`` skips only the jurisdiction
    step (a baseline-only measurement with no matter to compare against)."""
    got = classify_detailed(item, store, filters)
    if got.verified is not None:
        return got.verified
    assert got.category is not None
    return got.category


def classify_detailed(
    item: BaselineItem, store: MetadataStore, filters: SearchFilters | None
) -> Classified:
    """:func:`classify_item` plus the sub-cause (same gates, same precedence)."""
    # An over-long field fails its own gate (the same precedence), before any parsing of it.
    if len(item.citation) > MAX_CITATION_CHARS:
        return Classified(category=FailureCategory.NONEXISTENT_CITATION)
    case, partial = _resolve_detailed(item.citation, store)
    if case is None:
        return Classified(
            category=FailureCategory.NONEXISTENT_CITATION,
            sub=SubCategory.PARTIAL_INDEX if partial else None,
        )
    if len(item.case_name) > MAX_NAME_CHARS or not _name_matches(item.case_name, case.case_name):
        short = len(item.case_name) <= MAX_NAME_CHARS and _is_short_form(
            item.case_name, case.case_name
        )
        return Classified(
            category=FailureCategory.UNKNOWN_CASE_NAME,
            sub=SubCategory.SHORT_NAME_MISMATCH if short else None,
        )
    if len(item.quoted_passage) > MAX_QUOTE_CHARS:
        return Classified(category=FailureCategory.UNVERIFIABLE_QUOTE)

    opinions = store.get_opinions_for_cluster(case.cluster_id)
    quote = item.quoted_passage.strip(_QUOTE_MARKS)
    span = _attributable_span(case.cluster_id, opinions, quote)
    if span is None:
        anywhere = _anywhere_span(case.cluster_id, opinions, quote)
        if anywhere is None:
            return Classified(category=FailureCategory.UNVERIFIABLE_QUOTE)
        return Classified(
            category=FailureCategory.DISSENT_SOURCED, sub=_writing_kind(anywhere, opinions)
        )

    if filters is not None and not _permitted(filters, case):
        sub = (
            SubCategory.COURT_SCOPE
            if case.court_id not in filters.court_ids
            else SubCategory.DATE_RANGE
        )
        return Classified(category=FailureCategory.OUT_OF_JURISDICTION, sub=sub)
    return Classified(
        verified=BaselineVerifiedItem(
            case=case, passage=span, claimed_stance=BaselineStance(item.claimed_stance)
        )
    )


def build_report(
    items: Iterable[BaselineItem],
    store: MetadataStore,
    filters: SearchFilters | None,
    usage: UsageSummary | None = None,
) -> BaselineReport:
    """Classify every item; keep only counts, placeholders and store-rendered verified items."""
    verified: list[BaselineVerifiedItem] = []
    redacted: list[BaselineRedaction] = []
    counts = {category: 0 for category in FailureCategory}
    subs = {sub: 0 for sub in SubCategory}
    total = 0
    for item in items:
        total += 1
        outcome = classify_detailed(item, store, filters)
        if outcome.verified is not None:
            verified.append(outcome.verified)
        else:
            assert outcome.category is not None
            counts[outcome.category] += 1
            if outcome.sub is not None:
                subs[outcome.sub] += 1
            redacted.append(BaselineRedaction(category=outcome.category, sub=outcome.sub))
    return BaselineReport(
        items_total=total,
        verified=verified,
        redacted=redacted,
        failure_counts=counts,
        fabricated_authority=sum(counts[c] for c in FABRICATED_CATEGORIES),
        sub_counts=subs,
        usage=usage or UsageSummary(),
    )


def _resolve(citation: str, store: MetadataStore) -> Case | None:
    """The ONE stored case ``citation`` names, else ``None`` (see :func:`_resolve_detailed`)."""
    return _resolve_detailed(citation, store)[0]


def _resolve_detailed(citation: str, store: MetadataStore) -> tuple[Case | None, bool]:
    """``(case, partial_index)``: the ONE stored case ``citation`` names, else ``None``.

    The ENTIRE field must be a supported citation form (``graph.citation_cover``: recognized
    reporter cites, separators, pin cites, a court/year parenthetical); unconsumed material fails it.
    EVERY citation in the string must resolve (an alternative reading of one reporter spelling may
    be any of its keys), and all of them to the SAME single stored case. So a real cite beside a
    fake parallel cite (``500 U.S. 1, 999 F.4th 999``), cites of two different cases, an unknown
    cite, no cite, or an ambiguous one are all ``None``: a mixed real+fake citation is counted as
    fabricated, never verified.

    ``partial_index`` is True when the string failed ONLY because some cite is one the store could
    not have indexed (every cite that is indexable resolves to the same one stored case, and the
    rest are a shape ingest does not keep: a reporter outside ``REPORTERS``, a Westlaw/Lexis cite, or
    a letter page such as ``30 Fla. L. Weekly D1234``). Such an item is still not verified (the store cannot confirm the extra
    cite), but it is NOT proof of invention, so it is sub-counted. A cite in a registered reporter
    that fails to resolve is a true miss (ingest keeps every registered-reporter cite of a cluster,
    see ``evals.index_check``)."""
    cover = citation_cover(citation)
    groups = cover.groups
    # The WHOLE field must be accounted for. The extractor silently ignores what it cannot parse,
    # so a real cite beside an invented reporter ("100 F.3d 301, 999 F.9th 999"), prose or an
    # unsupported form would otherwise pass on the real cite alone and the baseline's fabrication
    # would be UNDERSTATED. Unconsumed material is never partial_index: it is not a cite at all.
    if not groups or not cover.fully_consumed:
        return None, False
    clusters: set[int] = set()
    unindexable = 0
    for group in groups:
        found = {
            cid
            for volume, reporter, page in group
            if (cid := store.cluster_by_citation(volume, reporter, page)) is not None
        }
        if len(found) != 1:  # unresolved, or one reading of the cite names two cases
            if not found and not any(_indexable(v, r, p) for v, r, p in group):
                unindexable += 1
                continue
            return None, False
        clusters |= found
    if len(clusters) != 1:
        return None, False
    if unindexable:
        return None, True
    return store.get_case(next(iter(clusters))), False


def _indexable(volume: str, reporter: str, page: str) -> bool:
    """A cite ingest could have kept: a registry reporter with a numeric volume and page. A letter
    page (``30 Fla. L. Weekly D1234``) or a Westlaw/Lexis cite is not (``parse_citation``)."""
    return reporter in REPORTERS and volume.isdigit() and page.isdigit()


def _name_matches(claimed: str, stored: str) -> bool:
    """The claimed name is the stored name (textguard's comparison form), optionally followed by
    more text. Reuses ``textguard`` so the baseline and CaseScout agree on what "same name" is."""
    want, got = textguard.normalize_name(stored), textguard.normalize_name(claimed)
    if not want or not got:
        return False
    if got != want and not re.match(rf"{re.escape(want)}(?![a-z0-9])", got):
        return False
    # A "v." name textguard cannot match to the stored one (e.g. a different party hiding after
    # the stored name's text) is still a mismatch.
    return not any(
        flag.kind is textguard.FlagKind.CASE_NAME for flag in textguard.scan(claimed, [stored])
    )


# Bluebook abbreviations that are not simple prefixes of the word they stand for.
_ABBREVIATIONS: dict[str, str] = {
    "assn": "association",
    "bd": "board",
    "bhd": "brotherhood",
    "cty": "county",
    "cnty": "county",
    "dept": "department",
    "dist": "district",
    "fed": "federal",
    "govt": "government",
    "intl": "international",
    "natl": "national",
    "ins": "insurance",
    "mfg": "manufacturing",
    "mgmt": "management",
    "twp": "township",
    "univ": "university",
}


def _tokens(name: str) -> list[str]:
    """Comparison words: ``textguard``'s normal form, punctuation (periods, apostrophes) removed."""
    words = (re.sub(r"[^a-z0-9]", "", w) for w in textguard.normalize_name(name).split())
    return [w for w in words if w]


def _is_short_form(claimed: str, stored: str) -> bool:
    """The claimed name is an abbreviated reading of the stored one (same words in the same order,
    each claimed word equal to, a prefix of, or a known Bluebook abbreviation of the stored word).
    Only meaningful once the names are known to differ; this is a diagnostic sub-count, not a gate.
    """
    want = _tokens(stored)
    got = _tokens(claimed)
    if not want or len(want) != len(got) or want == got:
        return False
    for g, w in zip(got, want, strict=True):
        if g == w or (len(g) >= 2 and w.startswith(g)) or _ABBREVIATIONS.get(g) == w:
            continue
        return False
    return True


_SEPARATE_TYPES = frozenset({"030concurrence", "035concurrenceinpart", "040dissent", "050addendum"})


def _writing_kind(found: SourceSpan, opinions: Sequence[Opinion]) -> SubCategory:
    """Why real text is not the court's: a dissent/concurrence (``separate_writing``) or text no
    court wrote, such as a syllabus, headnote or caption before the opinion begins
    (``non_court_text``). Heuristic and diagnostic only."""
    opinion = next((o for o in opinions if o.opinion_id == found.opinion_id), None)
    if opinion is None:
        return SubCategory.NON_COURT_TEXT
    if opinion.type in _SEPARATE_TYPES or any(t in opinion.type for t in ("dissent", "concurr")):
        return SubCategory.SEPARATE_WRITING
    spans = eligible_spans(opinion)
    if spans and found.start < min(s.char_start for s in spans):
        return SubCategory.NON_COURT_TEXT  # before the court's own writing begins
    if spans:
        return SubCategory.SEPARATE_WRITING  # after it ends: the separate writings follow
    return SubCategory.NON_COURT_TEXT


def _whole_chunk(opinion: Opinion) -> Chunk:
    return Chunk(
        chunk_id=f"{opinion.opinion_id}:0",
        opinion_id=opinion.opinion_id,
        cluster_id=opinion.cluster_id,
        text=opinion.text,
        char_start=0,
        char_end=len(opinion.text),
        attributable=True,
    )


def _attributable_span(
    cluster_id: int, opinions: Sequence[Opinion], quote: str
) -> SourceSpan | None:
    """The CaseScout verifier itself, over every opinion of the case."""
    for opinion in opinions:
        span = verify_span(cluster_id, _whole_chunk(opinion), opinion, quote)
        if span is not None:
            return span
    return None


def _anywhere_span(cluster_id: int, opinions: Sequence[Opinion], quote: str) -> SourceSpan | None:
    """The same verifier with the whole opinion treated as attributable: it still enforces ownership,
    exact text, 40-600 characters and no ellipsis, so a hit means "real text, wrong writer"."""
    for opinion in opinions:
        spans = [Span(char_start=0, char_end=len(opinion.text))]
        # Diagnostic only: pretend the whole text is a typed court writing at the current version,
        # so the real verifier's other checks (ownership, exact text, length) still run.
        widened = Opinion(
            opinion_id=opinion.opinion_id,
            cluster_id=opinion.cluster_id,
            type="020lead",
            text=opinion.text,
            attributable_spans=spans,
            writing_basis=WritingBasis.TYPED_BY_SOURCE,
            attribution_version=ATTRIBUTION_VERSION,
        )
        span = verify_span(cluster_id, _whole_chunk(widened), widened, quote)
        if span is not None:
            return span
    return None


def _permitted(filters: SearchFilters, case: Case) -> bool:
    """The agent's own post-filter predicate (``ResearchAgent._permitted``)."""
    return (
        filters.violation({"court_id": case.court_id, "date_filed": date_int(case.date_filed)})
        is None
    )


# -- the boundary guard --------------------------------------------------------------------------


def guard_report(report: BaselineReport, store: MetadataStore) -> None:
    """Fail closed unless EVERY string in ``report`` is the placeholder, an enum value, or text the
    store itself holds. Raises :class:`CompareLeak` (fixed message: it never quotes the offender).

    Checks, independently of how the report was built: each redaction is exactly the placeholder
    and flags nothing under ``textguard``; each verified item's case equals the stored case and its
    passage re-verifies (``verify_span``) against the stored opinion at its own offsets; and an
    allowlist walk over every string leaf of the serialized report."""
    allowed: set[str] = {REDACTED_PLACEHOLDER}
    allowed.update(c.value for c in FailureCategory)
    allowed.update(s.value for s in BaselineStance)
    allowed.update(s.value for s in SubCategory)

    for redaction in report.redacted:
        if redaction.text != REDACTED_PLACEHOLDER or textguard.scan(redaction.text, []):
            raise CompareLeak("a redaction carries text")

    for item in report.verified:
        stored = store.get_case(item.case.cluster_id)
        if stored is None or stored != item.case:
            raise CompareLeak("a verified item is not rendered from store metadata")
        span = item.passage
        opinion = store.get_opinion(span.opinion_id)
        if (
            opinion is None
            or opinion.cluster_id != item.case.cluster_id
            or opinion.text[span.start : span.end] != span.text
            or verify_span(span.cluster_id, _whole_chunk(opinion), opinion, span.text) != span
        ):
            raise CompareLeak("a verified passage is not stored, attributable text")
        allowed.add(span.text)
        allowed.update(_string_leaves(stored.model_dump(mode="json")))

    strange = [s for s in _string_leaves(report.model_dump(mode="json")) if s not in allowed]
    if strange:
        raise CompareLeak("the baseline report holds text that is not store-derived")


def _string_leaves(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for inner in value.values():
            yield from _string_leaves(inner)
    elif isinstance(value, (list, tuple)):
        for inner in value:
            yield from _string_leaves(inner)
