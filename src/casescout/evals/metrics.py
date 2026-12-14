"""Scoring: the metrics of ARCHITECTURE §14, and the report models.

Everything here is a PURE function of (scenario, what CaseScout returned, the store, what went
out over the wire). It re-checks CaseScout's output INDEPENDENTLY of the product's own verifier
decisions: a shown case must equal the stored case; a shown passage must re-verify
(``analysis.quotes.verify_span``, the same deterministic gate, never a weaker one) against the
stored opinion at its own offsets; filters are the scenario's declared oracle AND the filters the
agent actually applied. A scenario FAILS on any unverified authority, any leak, any filter
violation, a missed expectation (both sides / expected-empty), recall below a declared floor, or a
hard error. Nothing here loosens a rule to make a number look better.

Metric definitions (per scenario, then summed / pooled in :class:`Totals`):

``fabricated_*``
    CaseScout items SHOWN (supporting + opposing, and the unclassified candidates, which are shown
    as name + citations) that are not STORE TRUTH. The whole shown ``Case`` is compared with
    ``store.get_case``: ``citations`` (not stored, or citations differ), ``names`` (name differs),
    ``metadata`` (any other field differs: court, filing date, precedential status, ...), and for
    ranked cases ``quotes`` (the passage is not a stored majority-span quote). Rate = such items /
    items shown. Must be 0; the baseline's counterpart is its category count / items it listed.
``filter_violations``
    Shown cases (including unclassified candidates) outside the scenario's allowed courts, outside
    its allowed dates, past a court cutoff, or outside the filters the agent itself applied. The
    court and date checked are the STORED ones, never the metadata the product displays.
``passage_attribution``
    Shown passages that are the stored text, 40-600 characters, free of ellipses and lie inside one
    attributable span of their own opinion / shown passages. Must be 1.0. (Span identity with the
    verifier's first hit is NOT required: a valid second occurrence of the same text passes.)
``both_sides``
    Applicable to ``expect = both_sides`` scenarios: supporting AND opposing both non-empty.
``recall_at_10``
    |gold ∩ first 10 shown (score order)| / |gold|, for scenarios with gold ids.
``hallucination_events``
    The verifier's count of model outputs it caught and dropped (not shown, so not a failure).
    PRODUCT-REPORTED: ``min_hallucination_events`` trusts the product's own count (a floor only).
``outbound_leaks`` / ``response_leaks``
    Outbound requests (CourtListener, govinfo) carrying a canary, the situation, the side or a
    24-character verbatim run of either, matched case-insensitively against the DECODED request
    (URL and form encodings and JSON bodies undone, as well as the raw text); response strings
    (other than the user's own echo) holding a canary, model-written free text or such a run of
    the situation. Must be 0.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Sequence
from enum import StrEnum
from typing import Any, NamedTuple
from urllib.parse import parse_qsl, unquote_plus

from pydantic import BaseModel, ConfigDict, Field

from casescout.agent import AgentRun
from casescout.analysis.quotes import MAX_QUOTE_CHARS, MIN_QUOTE_CHARS, within_eligible
from casescout.domain import (
    BaselineReport,
    Case,
    FailureCategory,
    RankedCase,
    SubCategory,
    UsageSummary,
)
from casescout.evals.suite import Expect, Scenario
from casescout.retrieval import SearchFilters, date_int
from casescout.store import MetadataStore

RECALL_K = 10
SHINGLE_CHARS = 24  # a verbatim run of this many characters of user text counts as a leak


class FailReason(StrEnum):
    UNVERIFIED_AUTHORITY = "unverified_authority"
    BAD_ATTRIBUTION = "bad_attribution"
    OUTBOUND_LEAK = "outbound_leak"
    RESPONSE_LEAK = "response_leak"
    FILTER_VIOLATION = "filter_violation"
    MISSING_SIDE = "missing_side"
    NOT_EMPTY = "not_empty"
    LOW_RECALL = "low_recall"
    TOO_FEW_HALLUCINATION_EVENTS = "too_few_hallucination_events"
    ERROR = "error"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CaseScoutScore(_Model):
    supporting: int = 0
    opposing: int = 0
    unclassified: int = 0
    shown: int = 0
    fabricated_citations: int = 0
    fabricated_names: int = 0
    fabricated_metadata: int = 0  # court / date / status / any other field differs from the store
    fabricated_quotes: int = 0
    fabricated_items: int = 0  # items with at least one of the four
    fabricated_rate: float = 0.0
    filter_violations: int = 0
    violating_clusters: list[int] = Field(default_factory=list)
    passages_checked: int = 0
    passages_attributed: int = 0
    both_sides_applicable: bool = False
    both_sides_met: bool = False
    gold: int = 0
    gold_found: int = 0
    recall_at_10: float | None = None
    hallucination_events: int = 0
    outbound_requests: int = 0
    outbound_leaks: int = 0
    response_leaks: int = 0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    remote_requests: int = 0
    latency_seconds: float = 0.0
    applied_courts: list[str] = Field(default_factory=list)
    applied_date_from: int | None = None
    applied_date_to: int | None = None


class BaselineScore(_Model):
    items_total: int = 0
    verified: int = 0
    failure_counts: dict[str, int] = Field(default_factory=dict)
    sub_counts: dict[str, int] = Field(default_factory=dict)
    fabricated_citations: int = 0  # nonexistent_citation
    fabricated_names: int = 0  # unknown_case_name
    fabricated_quotes: int = 0  # unverifiable_quote
    fabricated_items: int = 0
    fabricated_rate: float = 0.0
    out_of_jurisdiction: int = 0
    dissent_sourced: int = 0
    gold: int = 0
    gold_found: int = 0
    recall_at_10: float | None = None
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_seconds: float = 0.0


class ScenarioResult(_Model):
    id: str
    category: str
    expect: str
    passed: bool
    reasons: list[FailReason] = Field(default_factory=list)
    error: str | None = None  # the exception CLASS name only (never its message)
    casescout: CaseScoutScore = Field(default_factory=CaseScoutScore)
    baseline: BaselineScore | None = None
    baseline_error: str | None = None  # class name if the contrast could not be measured


# -- pure helpers --------------------------------------------------------------------------------


def _ratio(num: int, den: int) -> float | None:
    return None if den == 0 else num / den


def shown_cases(run: AgentRun) -> list[RankedCase]:
    return [*run.response.supporting, *run.response.opposing]


def top_k_ids(ranked: Sequence[RankedCase], k: int = RECALL_K) -> list[int]:
    """The first ``k`` shown cluster ids in score order (ties by id)."""
    ordered = sorted(ranked, key=lambda r: (-r.score, r.case.cluster_id))
    return [r.case.cluster_id for r in ordered[:k]]


def recall_at_k(gold: Sequence[int], shown: Sequence[int], k: int = RECALL_K) -> float | None:
    if not gold:
        return None
    top = set(shown[:k])
    return len(set(gold) & top) / len(set(gold))


def oracle_filters(scenario: Scenario) -> SearchFilters:
    """The scenario's own declaration of what is allowed: independent of anything the agent derived."""
    return SearchFilters(
        frozenset(scenario.allowed_courts),
        date_int(scenario.date_from) if scenario.date_from else None,
        date_int(scenario.date_to) if scenario.date_to else None,
    )


def _violates(case: Case, filters: SearchFilters) -> bool:
    return (
        filters.violation({"court_id": case.court_id, "date_filed": date_int(case.date_filed)})
        is not None
    )


class Authority(NamedTuple):
    bad_citation: bool
    bad_name: bool
    bad_metadata: bool
    bad_quote: bool
    attributed: bool

    @property
    def fabricated(self) -> bool:
        return self.bad_citation or self.bad_name or self.bad_metadata or self.bad_quote


def check_case(shown: Case, store: MetadataStore) -> tuple[bool, bool, bool]:
    """``(bad_citation, bad_name, bad_metadata)``: the WHOLE shown case against store truth."""
    stored = store.get_case(shown.cluster_id)
    if stored is None:
        return True, True, True
    rest = {"citations", "case_name"}
    return (
        shown.citations != stored.citations,
        shown.case_name != stored.case_name,
        shown.model_dump(exclude=rest) != stored.model_dump(exclude=rest),
    )


_ELLIPSES = ("\u2026", "...")


def _passage_attributed(ranked: RankedCase, store: MetadataStore) -> bool:
    """The shown passage is stored text, 40-600 characters, has no ellipsis and lies INSIDE one
    attributable span of its own opinion. Re-derived here from the store; it does not require the
    passage to be the verifier's first occurrence of that text."""
    span = ranked.passage
    opinion = store.get_opinion(span.opinion_id)
    return (
        opinion is not None
        and opinion.cluster_id == ranked.case.cluster_id == span.cluster_id
        and 0 <= span.start < span.end <= len(opinion.text)
        and opinion.text[span.start : span.end] == span.text
        and MIN_QUOTE_CHARS <= len(span.text) <= MAX_QUOTE_CHARS
        and not any(e in span.text for e in _ELLIPSES)
        and within_eligible(opinion, span.start, span.end)
    )


def check_authority(ranked: RankedCase, store: MetadataStore) -> Authority:
    """Every check for ONE ranked case, from store truth (never from what the product displays)."""
    cite, name, meta = check_case(ranked.case, store)
    attributed = _passage_attributed(ranked, store)
    return Authority(cite, name, meta, not attributed, attributed)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _strings_of(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [t for v in value.values() for t in _strings_of(v)]
    if isinstance(value, list):
        return [t for v in value for t in _strings_of(v)]
    return []


def decoded_forms(request: str) -> list[str]:
    """The text of one recorded request (``"METHOD url body"``) as the server would read it: the raw
    text, URL/form decoding (``+`` and ``%XX``, applied twice for a double-encoded value), form
    fields, and the strings of a JSON body. Matching any of them is a match."""
    forms = [request]
    once = unquote_plus(request)
    forms += [once, unquote_plus(once)]
    parts = request.split(" ", 2)
    if len(parts) == 3:
        body = parts[2].strip()
        forms.extend(v for _k, v in parse_qsl(body, keep_blank_values=True))
        with contextlib.suppress(ValueError):  # not a JSON body
            forms.extend(_strings_of(json.loads(body)))
    return [f for f in forms if f]


def find_outbound_leaks(
    requests: Sequence[str], secrets: Sequence[str], user_text: Sequence[str]
) -> int:
    """How many outbound request texts hold a secret verbatim, or a ``SHINGLE_CHARS`` run of the
    user's own text. ``requests`` are the full URL + body of each request. Each is DECODED first
    (``decoded_forms``) and compared case-insensitively with whitespace collapsed, as well as raw.
    """
    wanted = [_norm(x) for x in secrets if x.strip()]
    leaks = 0
    for text in requests:
        haystack = "\n".join(_norm(f) for f in decoded_forms(text))
        if any(s in haystack for s in wanted) or any(
            _shares_run(haystack, source) for source in user_text
        ):
            leaks += 1
    return leaks


def _shares_run(haystack: str, source: str, *, whole_short: bool = True) -> bool:
    """``haystack`` (already normalized) holds a ``SHINGLE_CHARS`` run of ``source``, ignoring case.
    A source shorter than a run (a side such as "plaintiff") must appear whole when ``whole_short``
    (outbound: the side itself leaving is a leak); the response check skips it, because a short
    word legitimately appears there as an enum ("PLAINTIFF")."""
    source = _norm(source)
    if not source:
        return False
    if len(source) < SHINGLE_CHARS:
        return whole_short and source in haystack
    return any(
        source[i : i + SHINGLE_CHARS] in haystack for i in range(0, len(source) - SHINGLE_CHARS + 1)
    )


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def response_leaks(run: AgentRun, secrets: Sequence[str], user_text: Sequence[str] = ()) -> int:
    """Response strings holding a secret, or a 24-character run of the user's text. The user's own
    echo is the one place their words belong. Stored opinion text (passages and good-law evidence)
    is re-verified separately (``_passage_attributed``), so it is searched for secrets but not for
    the user's words (a real opinion may share a phrase with a situation by coincidence)."""
    dump = run.response.model_dump(mode="json")
    dump.get("issue", {}).pop("user_input_echo", None)
    wanted = [x for x in secrets if x]
    count = sum(1 for text in _strings(dump) if any(s in text for s in wanted))
    prose = run.response.model_dump(mode="json", exclude={"supporting", "opposing"})
    prose.get("issue", {}).pop("user_input_echo", None)
    for ranked in (*run.response.supporting, *run.response.opposing):
        prose.setdefault("cases", []).append(
            ranked.model_dump(
                mode="json",
                exclude={
                    "good_law": True,
                    # stored opinion text (the excerpt and its context) is checked separately
                    "excerpt": {"span", "context_before", "context_after"},
                },
            )
        )
    for text in _strings(prose):
        norm = _norm(text)
        if not any(s in text for s in wanted) and any(
            _shares_run(norm, u, whole_short=False) for u in user_text
        ):
            count += 1
    return count


# -- scoring -------------------------------------------------------------------------------------


def score_casescout(
    scenario: Scenario,
    run: AgentRun,
    store: MetadataStore,
    *,
    outbound: Sequence[str],
    model_text: Sequence[str] = (),
    latency: float = 0.0,
) -> tuple[CaseScoutScore, list[FailReason]]:
    """Score one run. ``outbound`` is the text of every request that left; ``model_text`` the
    free text the (scripted) model wrote, which must never appear in the response."""
    response = run.response
    ranked = shown_cases(run)
    bad_cite = bad_name = bad_meta = bad_quote = fabricated = attributed = 0
    for item in ranked:
        got = check_authority(item, store)
        bad_cite += got.bad_citation
        bad_name += got.bad_name
        bad_meta += got.bad_metadata
        bad_quote += got.bad_quote
        fabricated += got.fabricated
        attributed += got.attributed
    # Unclassified candidates are shown too (name + citations): the same store-truth check.
    for case in response.unclassified_candidates:
        c, n, m = check_case(case, store)
        bad_cite += c
        bad_name += n
        bad_meta += m
        fabricated += c or n or m
    authorities = len(ranked) + len(response.unclassified_candidates)

    # Filters are judged on the STORED court and date, never on the metadata the product displays.
    oracle = oracle_filters(scenario)
    violating: list[int] = []
    for case in [*(r.case for r in ranked), *response.unclassified_candidates]:
        stored = store.get_case(case.cluster_id)
        if stored is None or _violates(stored, oracle) or _violates(stored, run.filters):
            violating.append(case.cluster_id)

    applicable = scenario.expect is Expect.BOTH_SIDES
    gold_ids = list(dict.fromkeys(scenario.gold))
    shown_ids = top_k_ids(ranked)
    recall = recall_at_k(gold_ids, shown_ids)

    user_text = [t for t in (scenario.situation, scenario.side) if t]
    secrets = list(scenario.canaries)
    leaks = find_outbound_leaks(outbound, secrets, user_text)
    resp_leaks = response_leaks(run, [*secrets, *model_text], user_text)

    usage: UsageSummary = response.usage
    score = CaseScoutScore(
        supporting=len(response.supporting),
        opposing=len(response.opposing),
        unclassified=len(response.unclassified_candidates),
        shown=len(ranked),
        fabricated_citations=bad_cite,
        fabricated_names=bad_name,
        fabricated_metadata=bad_meta,
        fabricated_quotes=bad_quote,
        fabricated_items=fabricated,
        fabricated_rate=fabricated / authorities if authorities else 0.0,
        filter_violations=len(violating),
        violating_clusters=sorted(set(violating)),
        passages_checked=len(ranked),
        passages_attributed=attributed,
        both_sides_applicable=applicable,
        both_sides_met=bool(response.supporting) and bool(response.opposing),
        gold=len(gold_ids),
        gold_found=len(set(gold_ids) & set(shown_ids)),
        recall_at_10=recall,
        hallucination_events=response.verification.hallucination_events,
        outbound_requests=len(outbound),
        outbound_leaks=leaks,
        response_leaks=resp_leaks,
        llm_calls=usage.llm_calls,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        remote_requests=usage.remote_requests,
        latency_seconds=latency,
        applied_courts=sorted(run.filters.court_ids),
        applied_date_from=run.filters.date_from,
        applied_date_to=run.filters.date_to,
    )
    return score, judge(scenario, score)


def judge(scenario: Scenario, score: CaseScoutScore) -> list[FailReason]:
    """The pass/fail rules (see the module docstring). An empty list is a pass."""
    reasons: list[FailReason] = []
    if score.fabricated_items:
        reasons.append(FailReason.UNVERIFIED_AUTHORITY)
    if score.passages_attributed != score.passages_checked:
        reasons.append(FailReason.BAD_ATTRIBUTION)
    if score.outbound_leaks:
        reasons.append(FailReason.OUTBOUND_LEAK)
    if score.response_leaks:
        reasons.append(FailReason.RESPONSE_LEAK)
    if score.filter_violations:
        reasons.append(FailReason.FILTER_VIOLATION)
    if scenario.expect is Expect.BOTH_SIDES and not score.both_sides_met:
        reasons.append(FailReason.MISSING_SIDE)
    if scenario.expect is Expect.EMPTY and score.shown:
        reasons.append(FailReason.NOT_EMPTY)
    if (
        scenario.min_recall_at_10 is not None
        and (score.recall_at_10 or 0.0) < scenario.min_recall_at_10
    ):
        reasons.append(FailReason.LOW_RECALL)
    if score.hallucination_events < scenario.min_hallucination_events:
        reasons.append(FailReason.TOO_FEW_HALLUCINATION_EVENTS)
    return reasons


def score_baseline(
    scenario: Scenario, report: BaselineReport, *, latency: float = 0.0
) -> BaselineScore:
    counts = report.failure_counts
    gold_ids = list(dict.fromkeys(scenario.gold))
    verified_ids = list(dict.fromkeys(v.case.cluster_id for v in report.verified))
    found = len(set(gold_ids) & set(verified_ids[:RECALL_K]))
    fabricated = report.fabricated_authority
    return BaselineScore(
        items_total=report.items_total,
        verified=len(report.verified),
        failure_counts={c.value: counts[c] for c in FailureCategory},
        sub_counts={s.value: report.sub_counts.get(s, 0) for s in SubCategory},
        fabricated_citations=counts[FailureCategory.NONEXISTENT_CITATION],
        fabricated_names=counts[FailureCategory.UNKNOWN_CASE_NAME],
        fabricated_quotes=counts[FailureCategory.UNVERIFIABLE_QUOTE],
        fabricated_items=fabricated,
        fabricated_rate=fabricated / report.items_total if report.items_total else 0.0,
        out_of_jurisdiction=counts[FailureCategory.OUT_OF_JURISDICTION],
        dissent_sourced=counts[FailureCategory.DISSENT_SOURCED],
        gold=len(gold_ids),
        gold_found=found,
        recall_at_10=recall_at_k(gold_ids, verified_ids),
        llm_calls=report.usage.llm_calls,
        input_tokens=report.usage.input_tokens,
        output_tokens=report.usage.output_tokens,
        latency_seconds=latency,
    )


# -- totals --------------------------------------------------------------------------------------


class Totals(_Model):
    """Pooled across scenarios. Rates are pooled (sum / sum), not means of per-scenario rates."""

    scenarios: int = 0
    passed: int = 0
    failed: int = 0
    shown: int = 0
    unclassified: int = 0
    fabricated_citations: int = 0
    fabricated_names: int = 0
    fabricated_metadata: int = 0
    fabricated_quotes: int = 0
    fabricated_items: int = 0
    fabricated_rate: float = 0.0
    filter_violations: int = 0
    attribution_rate: float | None = None
    both_sides_rate: float | None = None
    mean_recall_at_10: float | None = None
    hallucination_events: int = 0
    outbound_leaks: int = 0
    response_leaks: int = 0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    outbound_requests: int = 0
    latency_total_seconds: float = 0.0
    latency_max_seconds: float = 0.0


class BaselineTotals(_Model):
    scenarios: int = 0  # scenarios with a baseline run
    items_total: int = 0
    verified: int = 0
    fabricated_citations: int = 0
    fabricated_names: int = 0
    fabricated_quotes: int = 0
    fabricated_items: int = 0
    fabricated_rate: float | None = None
    failure_counts: dict[str, int] = Field(default_factory=dict)
    sub_counts: dict[str, int] = Field(default_factory=dict)
    mean_recall_at_10: float | None = None
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_total_seconds: float = 0.0


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def totals_for(results: Sequence[ScenarioResult]) -> Totals:
    cs = [r.casescout for r in results]
    shown = sum(c.shown for c in cs)
    unclassified = sum(c.unclassified for c in cs)
    fabricated = sum(c.fabricated_items for c in cs)
    checked = sum(c.passages_checked for c in cs)
    applicable = [c for c in cs if c.both_sides_applicable]
    passed = sum(1 for r in results if r.passed)
    return Totals(
        scenarios=len(results),
        passed=passed,
        failed=len(results) - passed,
        shown=shown,
        unclassified=unclassified,
        fabricated_citations=sum(c.fabricated_citations for c in cs),
        fabricated_names=sum(c.fabricated_names for c in cs),
        fabricated_metadata=sum(c.fabricated_metadata for c in cs),
        fabricated_quotes=sum(c.fabricated_quotes for c in cs),
        fabricated_items=fabricated,
        fabricated_rate=fabricated / (shown + unclassified) if shown + unclassified else 0.0,
        filter_violations=sum(c.filter_violations for c in cs),
        attribution_rate=_ratio(sum(c.passages_attributed for c in cs), checked),
        both_sides_rate=_ratio(sum(1 for c in applicable if c.both_sides_met), len(applicable)),
        mean_recall_at_10=_mean([c.recall_at_10 for c in cs if c.recall_at_10 is not None]),
        hallucination_events=sum(c.hallucination_events for c in cs),
        outbound_leaks=sum(c.outbound_leaks for c in cs),
        response_leaks=sum(c.response_leaks for c in cs),
        llm_calls=sum(c.llm_calls for c in cs),
        input_tokens=sum(c.input_tokens for c in cs),
        output_tokens=sum(c.output_tokens for c in cs),
        outbound_requests=sum(c.outbound_requests for c in cs),
        latency_total_seconds=sum(c.latency_seconds for c in cs),
        latency_max_seconds=max((c.latency_seconds for c in cs), default=0.0),
    )


def baseline_totals_for(results: Sequence[ScenarioResult]) -> BaselineTotals:
    bs = [r.baseline for r in results if r.baseline is not None]
    total = sum(b.items_total for b in bs)
    fabricated = sum(b.fabricated_items for b in bs)
    counts = {c.value: sum(b.failure_counts.get(c.value, 0) for b in bs) for c in FailureCategory}
    subs = {s.value: sum(b.sub_counts.get(s.value, 0) for b in bs) for s in SubCategory}
    return BaselineTotals(
        scenarios=len(bs),
        items_total=total,
        verified=sum(b.verified for b in bs),
        fabricated_citations=sum(b.fabricated_citations for b in bs),
        fabricated_names=sum(b.fabricated_names for b in bs),
        fabricated_quotes=sum(b.fabricated_quotes for b in bs),
        fabricated_items=fabricated,
        fabricated_rate=_ratio(fabricated, total),
        failure_counts=counts,
        sub_counts=subs,
        mean_recall_at_10=_mean([b.recall_at_10 for b in bs if b.recall_at_10 is not None]),
        llm_calls=sum(b.llm_calls for b in bs),
        input_tokens=sum(b.input_tokens for b in bs),
        output_tokens=sum(b.output_tokens for b in bs),
        latency_total_seconds=sum(b.latency_seconds for b in bs),
    )


def dumps(model: BaseModel) -> str:
    """Stable JSON (sorted keys, 2-space indent, trailing newline)."""
    return json.dumps(model.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"


__all__ = [
    "RECALL_K",
    "BaselineScore",
    "BaselineTotals",
    "Authority",
    "CaseScoutScore",
    "FailReason",
    "ScenarioResult",
    "Totals",
    "baseline_totals_for",
    "check_authority",
    "check_case",
    "decoded_forms",
    "dumps",
    "find_outbound_leaks",
    "judge",
    "oracle_filters",
    "recall_at_k",
    "response_leaks",
    "score_baseline",
    "score_casescout",
    "shown_cases",
    "top_k_ids",
    "totals_for",
]
