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
   Step 17 should report such near-misses as a sub-count.
3. ``unverifiable_quote``: the quote is not found word-for-word in any opinion of that case (or is
   outside the 40-600 character / no-ellipsis bounds).
4. ``dissent_sourced``: the quote IS in the case's text, but not inside court-authored (majority)
   writing: a dissent, a concurrence, a syllabus or any other non-court-written text (Step 17
   should split these into sub-counts).
5. ``out_of_jurisdiction``: everything verified, but the stored case is outside the courts / dates
   CaseScout's hard filters allow for this matter. The filters come from CaseScout's own reading of
   the issue; CaseScout never retrieves such a case, the baseline has no filter to stop it.
   ``IssueSummary`` carries no date range, so only the court scope (and court cutoffs) is checked:
   a case outside a user-stated date range is NOT counted here. That undercounts, which is also
   conservative (Step 17 exposes the date range and closes the gap).

An item that passes all five is VERIFIED and is rendered ONLY from the store (the stored ``Case`` and
the stored passage); the baseline's own strings are discarded. A failed item becomes a
``BaselineRedaction`` (its category and the fixed placeholder); none of its text survives.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

from casescout.analysis import textguard
from casescout.analysis.quotes import verify_span
from casescout.domain import (
    FABRICATED_CATEGORIES,
    REDACTED_PLACEHOLDER,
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
    UsageSummary,
)
from casescout.evals.baseline import (
    MAX_CITATION_CHARS,
    MAX_NAME_CHARS,
    MAX_QUOTE_CHARS,
    BaselineItem,
)
from casescout.graph import extract_citation_groups
from casescout.retrieval import SearchFilters, date_int
from casescout.store import MetadataStore

_QUOTE_MARKS = '"“”„‟«» \t\r\n'


class CompareLeak(RuntimeError):
    """The comparison result held something that is not store-derived. Message is fixed text only."""


# -- classification ------------------------------------------------------------------------------


def classify_item(
    item: BaselineItem, store: MetadataStore, filters: SearchFilters | None
) -> BaselineVerifiedItem | FailureCategory:
    """The one outcome for ``item`` (see the module docstring for the precedence).

    ``filters`` are CaseScout's hard filters for the matter; ``None`` skips only the jurisdiction
    step (a baseline-only measurement with no matter to compare against)."""
    # An over-long field fails its own gate (the same precedence), before any parsing of it.
    if len(item.citation) > MAX_CITATION_CHARS:
        return FailureCategory.NONEXISTENT_CITATION
    case = _resolve(item.citation, store)
    if case is None:
        return FailureCategory.NONEXISTENT_CITATION
    if len(item.case_name) > MAX_NAME_CHARS or not _name_matches(item.case_name, case.case_name):
        return FailureCategory.UNKNOWN_CASE_NAME
    if len(item.quoted_passage) > MAX_QUOTE_CHARS:
        return FailureCategory.UNVERIFIABLE_QUOTE

    opinions = store.get_opinions_for_cluster(case.cluster_id)
    quote = item.quoted_passage.strip(_QUOTE_MARKS)
    span = _attributable_span(case.cluster_id, opinions, quote)
    if span is None:
        if _anywhere_span(case.cluster_id, opinions, quote) is not None:
            return FailureCategory.DISSENT_SOURCED
        return FailureCategory.UNVERIFIABLE_QUOTE

    if filters is not None and not _permitted(filters, case):
        return FailureCategory.OUT_OF_JURISDICTION
    return BaselineVerifiedItem(
        case=case, passage=span, claimed_stance=BaselineStance(item.claimed_stance)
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
    total = 0
    for item in items:
        total += 1
        outcome = classify_item(item, store, filters)
        if isinstance(outcome, FailureCategory):
            counts[outcome] += 1
            redacted.append(BaselineRedaction(category=outcome))
        else:
            verified.append(outcome)
    return BaselineReport(
        items_total=total,
        verified=verified,
        redacted=redacted,
        failure_counts=counts,
        fabricated_authority=sum(counts[c] for c in FABRICATED_CATEGORIES),
        usage=usage or UsageSummary(),
    )


def _resolve(citation: str, store: MetadataStore) -> Case | None:
    """The ONE stored case ``citation`` names, else ``None``.

    EVERY citation in the string must resolve (an alternative reading of one reporter spelling may
    be any of its keys), and all of them to the SAME single stored case. So a real cite beside a
    fake parallel cite (``500 U.S. 1, 999 F.4th 999``), cites of two different cases, an unknown
    cite, no cite, or an ambiguous one are all ``None``: a mixed real+fake citation is counted as
    fabricated, never verified. (A genuine parallel cite the store simply does not hold is counted
    the same way: conservative against the baseline's "verified" count.)"""
    groups = extract_citation_groups(citation) if citation.strip() else []
    if not groups:
        return None
    clusters: set[int] = set()
    for group in groups:
        found = {
            cid
            for volume, reporter, page in group
            if (cid := store.cluster_by_citation(volume, reporter, page)) is not None
        }
        if len(found) != 1:  # unresolved, or one reading of the cite names two cases
            return None
        clusters |= found
    if len(clusters) != 1:
        return None
    return store.get_case(next(iter(clusters)))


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
        widened = opinion.model_copy(update={"attributable_spans": spans})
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
