"""Good-law caution signal (ARCHITECTURE §12.3). A heuristic, never a citator.

``GoodLawChecker.check(case)`` returns a tri-state ``GoodLawSignal``; the enum deliberately has no
"good law" member and every signal is ``method="heuristic-v1"``:

* ``POSSIBLE_NEGATIVE_TREATMENT``: at least one **proximity hit**, i.e. a negative-treatment phrase
  within ±250 characters of a mention of the target (a reporter citation or the case name) in a
  citing opinion we hold. The hits are returned as ``SourceSpan`` evidence.
* ``NO_NEGATIVE_SIGNAL_FOUND``: the remote check AND the local check both ran and found nothing.
  Requires the operator gate to be on (a ``remote`` was injected): the local corpus alone is never
  enough to claim "no signal".
* ``UNKNOWN``: anything else: gate off with no local hit, the remote search failed, the case has
  nothing to search with, or a remote co-occurrence could not be resolved to proximity.

Local proximity (always runs). Citing clusters come from the store's cluster-level in-edges; only
the court's own ATTRIBUTABLE spans are scanned (``domain.attribution.eligible_spans``, the single
read gate: dissents, concurrences, unrecognized types, stale-version rows and untyped combined
records contribute nothing). The mention AND the treatment phrase must BOTH lie inside ONE
attributable span (never across a writing boundary), so a majority mention next to a dissent's
"overruled" language cannot produce a warning (Step 18c, audit H2); evidence is capped per opinion
and by length. A citing record that might hold court text but has no eligible span (an untyped
combined record, a stale row) or a LISTED writing we do not hold (missing, unreadable) makes the
scan INCOMPLETE, so the result is ``UNKNOWN`` rather than a "no signal found" claim. Anchors were
stripped at ingest, so the target is located by its stored reporter citations (spacing-insensitive: ``So.2d`` finds ``So. 2d``) and by its full case name (word
bounded, so "State v. Smith" does not match "State v. Smithers"). The phrases are
``sources.remote_query.NEGATIVE_TREATMENT_PHRASES`` (every inflection: CourtListener does not stem).

Whose phrase counts. Two readings of an "overruled"/"receded from" phrase are kept apart:

* SUBSEQUENT HISTORY (reporting): "Smith, 100 So. 2d 200, overruled by ...", "receded from in ...",
  "overruled on other grounds". A court of ANY rank reports history, and lower courts most often
  do, so these count from any court. In this heuristic that is the past-participle form
  (``overruled``, ``receded from``) not preceded by a first-person subject.
* THE COURT'S OWN TREATMENT: "we overrule", "we recede from", "recedes from", "overrules",
  "overruling" (present/active forms, or "we (hereby) overruled"). A court can only overrule what
  it has authority over, so these count only when the CITING court is of equal-or-higher authority
  than the target court (see ``court_can_overrule``).

The other phrases (abrogate, disapprove, quash, vacate, reverse, superseded by statute) count from
any court. FLAG: ``court_can_overrule``, ``_SUCCESSORS`` and the subsequent-history rule are a design
reading of doctrine that a Florida practitioner must review, with the §12.2 binding tables.

Scan bounds. A check scans at most ``max_citing_clusters`` citing cases and ``max_scan_chars``
characters of opinion text. If either bound stops the scan early and nothing was found, the result
is ``UNKNOWN`` (never ``NO_NEGATIVE_SIGNAL_FOUND``): a heavily-cited case is not silently
under-scanned into looking clean.

Remote co-occurrence (only when ``remote`` is not None). ONE search per case, covering ALL of the
case's opinions (CourtListener may link citing opinions to any writing of the cluster), through the
``NegativeTreatmentSearch`` seam. Each returned citing opinion is resolved to a local proximity hit
if we hold it. A co-occurrence that cannot be resolved (opinion not held, no phrase near the
target, or no citing opinion id at all) does NOT prove negative treatment: it only keeps the
result at ``UNKNOWN`` rather than ``NO_NEGATIVE_SIGNAL_FOUND``.

Adapter contract (the real adapter is a composition-root concern). A ``NegativeTreatmentSearch``
must: (1) return ALL result pages, or raise ``SourceError`` if it cannot; (2) wrap transport and
validation errors (``httpx`` errors, ``InvalidRemoteQuery``/``ValueError``) as ``SourceError``, which
the checker reads as "remote check did not run" (``UNKNOWN``); (3) never silently drop a hit that
lacks a citing opinion id: return it with ``citing_opinion_id=None`` so it counts as unresolved.

Gate-off guarantee. With ``remote=None`` no code path in this module can issue a search: the only
call site is ``self._remote.search``, reached only after ``self._remote is not None``, and this
module imports nothing that talks to the network. The real adapter (a cached
``CourtListenerClient.search(RemoteQuery.negative_treatment(opinion_id))``) belongs to the
composition root and is built only when ``Settings.remote_search_enabled`` is true.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Protocol

from casescout.domain import (
    DEFAULT_POLICY,
    AttributionPolicy,
    Case,
    CourtInfo,
    CourtLevel,
    GoodLawSignal,
    GoodLawStatus,
    Opinion,
    SourceSpan,
    WritingRole,
    eligible_spans,
    get_courts,
    writing_role,
)
from casescout.sources.errors import SourceError
from casescout.sources.remote_query import NEGATIVE_TREATMENT_PHRASES
from casescout.store import MetadataStore

PROXIMITY_CHARS: Final = 250
_MAX_EVIDENCE: Final = 20  # per signal; keeps the caution chip small and bounded
_MAX_PER_OPINION: Final = 5  # per citing opinion: one opinion cannot fill the whole chip
_MAX_EVIDENCE_CHARS: Final = 600  # one window; the verifier's own cap (``MAX_EVIDENCE_CHARS``)
MAX_CITING_CLUSTERS: Final = 200  # citing cases scanned per check
MAX_SCAN_CHARS: Final = 5_000_000  # opinion characters scanned per check

_LEVEL_RANK: Final = {CourtLevel.TRIAL: 1, CourtLevel.APPELLATE: 2, CourtLevel.SUPREME: 3}
# Courts that inherit another's precedent (Bonner: the 11th Cir. adopted the 5th Cir.'s pre-1981
# decisions as its own), so the successor may overrule the predecessor despite equal level.
_SUCCESSORS: Final = frozenset({("ca11", "ca5")})


def court_can_overrule(
    citing_court_id: str,
    target_court_id: str,
    courts: Mapping[str, CourtInfo] | None = None,
) -> bool:
    """May the citing court's overrule / recede-from language count against the target court?

    Conservative design reading (flag for a Florida-practitioner check, like the §12.2 tables):

    * Same system: the citing court must rank at or above the target by level
      (SUPREME > APPELLATE > TRIAL). Equal level counts only for the SAME court id (e.g. ``fla``
      receding from its own precedent, one DCA id, or ``ca11`` over ``ca11``) or a successor
      (``ca11`` over ``ca5``); two different trial courts are peers and cannot overrule each other.
    * Across systems: only the U.S. Supreme Court counts (it can overrule a state court on a federal
      question; this layer cannot tell the question, so it errs toward showing a caution). A federal
      court below it never overrules a state court's state-law holding, and a state court never
      overrules a federal one.
    * Unknown court ids never count.
    """
    registry = courts if courts is not None else get_courts()
    citing, target = registry.get(citing_court_id), registry.get(target_court_id)
    if citing is None or target is None:
        return False
    if citing.system != target.system:
        return citing.id == "scotus"
    c_rank, t_rank = _LEVEL_RANK[citing.level], _LEVEL_RANK[target.level]
    if c_rank != t_rank:
        return c_rank > t_rank
    return citing.id == target.id or (citing.id, target.id) in _SUCCESSORS


# -- the remote seam --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NegTreatmentHit:
    """A (remote) opinion that cites the target AND contains a negative-treatment phrase.

    ``citing_opinion_id`` is ``None`` when the remote result carried no usable opinion id; such a
    hit is kept (not dropped) and counts as unresolved.
    """

    citing_opinion_id: int | None
    citing_cluster_id: int | None = None


class NegativeTreatmentSearch(Protocol):
    """Its own seam, NOT the retriever's term-based ``RemoteSearch``.

    ``search(opinion_ids)`` is ONE (cached, budgeted) ``cites:`` + phrase-list query covering every
    opinion of the case. See the module docstring for the adapter contract (all pages; wrap errors
    as ``SourceError``; never drop hits without an opinion id).
    """

    def search(self, opinion_ids: Sequence[int]) -> Sequence[NegTreatmentHit]: ...


class FakeNegativeTreatmentSearch:
    """Test double: canned hits keyed by cited opinion id; records every call.

    A search returns the hits of every requested opinion that has some (de-duplicated, in order).
    """

    def __init__(
        self,
        hits: Mapping[int, Iterable[NegTreatmentHit]] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self._hits = {k: list(v) for k, v in (hits or {}).items()}
        self._error = error
        self.calls: list[tuple[int, ...]] = []

    def search(self, opinion_ids: Sequence[int]) -> list[NegTreatmentHit]:
        self.calls.append(tuple(opinion_ids))
        if self._error is not None:
            raise self._error
        out: list[NegTreatmentHit] = []
        for opinion_id in opinion_ids:
            for hit in self._hits.get(opinion_id, []):
                if hit not in out:
                    out.append(hit)
        return out


# -- proximity matching -----------------------------------------------------------------------


def _phrase_pattern() -> re.Pattern[str]:
    alts = sorted(NEGATIVE_TREATMENT_PHRASES, key=len, reverse=True)
    body = "|".join(r"\s+".join(re.escape(w) for w in p.split()) for p in alts)
    return re.compile(rf"\b(?:{body})\b", re.IGNORECASE)


_PHRASES: Final = _phrase_pattern()
_AUTHORITY_STEM: Final = re.compile(r"^(?:overrul|recede)", re.IGNORECASE)
# overrule / overrules / overruling / recede(s) from / receding from: a court doing it now.
_ACTIVE_FORMS: Final = frozenset(
    {"overrule", "overrules", "overruling", "recede from", "recedes from", "receding from"}
)
# "we overruled", "this court hereby receded from": past tense, but the court's own act.
_FIRST_PERSON: Final = re.compile(
    r"\b(?:we|i|this\s+court|the\s+court|court)\s+(?:(?:hereby|now|today|expressly|have|has)\s+)*$",
    re.IGNORECASE,
)


def _is_own_treatment(text: str, start: int, matched: str) -> bool:
    """Is this overrule/recede phrase the citing court's OWN treatment (needs rank), rather than
    subsequent history it reports (counts from any court)?"""
    if _AUTHORITY_STEM.match(matched) is None:
        return False
    if " ".join(matched.lower().split()) in _ACTIVE_FORMS:
        return True
    return _FIRST_PERSON.search(text[max(0, start - 60) : start]) is not None


def _reporter_pattern(reporter: str) -> str:
    chars = [re.escape(c) for c in reporter if not c.isspace()]
    return r"\s*".join(chars)


def target_patterns(case: Case) -> list[re.Pattern[str]]:
    """How the target may be mentioned in a citing opinion: each stored reporter citation, and the
    full case name (case-insensitive, whitespace-tolerant, word-bounded)."""
    patterns: list[re.Pattern[str]] = []
    for cite in case.citations:
        body = (
            rf"(?<![\w.]){re.escape(cite.volume)}\s+{_reporter_pattern(cite.reporter)}"
            rf"\s+{re.escape(cite.page)}(?!\w)"
        )
        patterns.append(re.compile(body))
    name = " ".join(case.case_name.split())
    if len(name) >= 5:
        body = r"\s+".join(re.escape(w) for w in name.split())
        patterns.append(re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE))
    return patterns


def _span_proximity(
    opinion: Opinion,
    lo: int,
    hi: int,
    patterns: Sequence[re.Pattern[str]],
    *,
    may_overrule: bool,
) -> list[SourceSpan]:
    """Evidence in ONE attributable span ``[lo, hi)``: a phrase within ±250 chars of a mention of
    the target, BOTH inside the span. Anything outside it is invisible to the scan."""
    text = opinion.text[lo:hi]
    mentions = sorted({m.span() for p in patterns for m in p.finditer(text)})
    if not mentions:
        return []
    phrases = [(m.start(), m.end(), m.group(0)) for m in _PHRASES.finditer(text)]
    out: list[SourceSpan] = []
    for p_start, p_end, matched in phrases:
        if not may_overrule and _is_own_treatment(text, p_start, matched):
            continue
        near = [
            (m_start, m_end)
            for m_start, m_end in mentions
            if p_end > m_start - PROXIMITY_CHARS and p_start < m_end + PROXIMITY_CHARS
        ]
        if not near:
            continue
        # One piece of evidence per phrase occurrence: tie it to the closest mention of the target
        # (a case name and its citation next to one phrase are one treatment, not two).
        m_start, m_end = min(near, key=lambda m: max(m[0] - p_end, p_start - m[1], 0))
        start, end = min(m_start, p_start), max(m_end, p_end)
        if end - start > _MAX_EVIDENCE_CHARS:
            continue  # cannot be shown whole without cutting an anchor: not evidence
        out.append(
            SourceSpan(
                cluster_id=opinion.cluster_id,
                opinion_id=opinion.opinion_id,
                start=lo + start,
                end=lo + end,
                text=text[start:end],
            )
        )
    return out


def _proximity_spans(
    opinion: Opinion,
    patterns: Sequence[re.Pattern[str]],
    *,
    may_overrule: bool,
    policy: AttributionPolicy = DEFAULT_POLICY,
) -> list[SourceSpan]:
    """Evidence spans in ``opinion``, confined to its eligible (attributable) spans, one span at a
    time, capped per opinion."""
    out: list[SourceSpan] = []
    for span in eligible_spans(opinion, policy):
        out.extend(
            _span_proximity(
                opinion, span.char_start, span.char_end, patterns, may_overrule=may_overrule
            )
        )
        if len(out) >= _MAX_PER_OPINION:
            break
    return out[:_MAX_PER_OPINION]


def _writes_for_the_court(opinion: Opinion) -> bool:
    """Could this record hold the court's own writing? Skips dissents, concurrences and other
    non-authority types (their "overruled" language is not the court's holding). A court-or-combined
    record with no ELIGIBLE span still "writes for the court" in this sense: the caller marks the
    scan incomplete, because text it cannot certify might hold a treatment."""
    return writing_role(opinion.type) in (
        WritingRole.COURT,
        WritingRole.PLURALITY,
        WritingRole.COMBINED,
    )


# -- the checker ------------------------------------------------------------------------------


@dataclass(slots=True)
class _Scan:
    """Per-check scan allowance; ``complete`` turns False once a bound skips any text."""

    max_clusters: int
    chars_left: int
    complete: bool = True
    seen_clusters: set[int] = field(default_factory=set)

    def take(self, n: int) -> bool:
        if n > self.chars_left:
            self.complete = False
            return False
        self.chars_left -= n
        return True


class GoodLawChecker:
    def __init__(
        self,
        store: MetadataStore,
        remote: NegativeTreatmentSearch | None = None,
        *,
        courts: Mapping[str, CourtInfo] | None = None,
        max_citing_clusters: int = MAX_CITING_CLUSTERS,
        max_scan_chars: int = MAX_SCAN_CHARS,
        attribution_policy: AttributionPolicy = DEFAULT_POLICY,
    ) -> None:
        self._policy = attribution_policy
        self._store = store
        self._remote = remote  # None = operator gate off: no search can ever be issued
        self._courts = courts if courts is not None else get_courts()
        self._max_clusters = max_citing_clusters
        self._max_chars = max_scan_chars

    def check(self, case: Case) -> GoodLawSignal:
        patterns = target_patterns(case)
        scan = _Scan(self._max_clusters, self._max_chars)
        evidence = self._local_hits(case, patterns, scan)

        remote_ran = False
        unresolved = False
        if self._remote is not None:
            remote_ran, resolved, unresolved = self._remote_check(case, patterns, scan)
            evidence = _merge(evidence, resolved)

        if evidence:
            status = GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT
        elif self._remote is not None and remote_ran and not unresolved and scan.complete:
            status = GoodLawStatus.NO_NEGATIVE_SIGNAL_FOUND  # remote AND local ran: nothing found
        else:
            status = GoodLawStatus.UNKNOWN
        return GoodLawSignal(status=status, evidence=evidence[:_MAX_EVIDENCE])

    # -- local proximity --------------------------------------------------------------------

    def _local_hits(
        self, case: Case, patterns: Sequence[re.Pattern[str]], scan: _Scan
    ) -> list[SourceSpan]:
        if not patterns:
            return []
        hits: list[SourceSpan] = []
        citing_clusters = sorted(
            {e.citing_cluster_id for e in self._store.in_edges(case.cluster_id)} - {case.cluster_id}
        )
        if len(citing_clusters) > scan.max_clusters:
            scan.complete = False
            citing_clusters = citing_clusters[: scan.max_clusters]
        for cluster_id in citing_clusters:
            hits.extend(self._cluster_hits(cluster_id, case, patterns, scan))
        return hits

    def _cluster_hits(
        self, cluster_id: int, case: Case, patterns: Sequence[re.Pattern[str]], scan: _Scan
    ) -> list[SourceSpan]:
        citing = self._store.get_case(cluster_id)
        if citing is None:
            return []
        may = court_can_overrule(citing.court_id, case.court_id, self._courts)
        out: list[SourceSpan] = []
        opinions = self._store.get_opinions_for_cluster(cluster_id)
        # A writing the citing case lists but we do not hold (not fetched, unreadable, dropped)
        # might carry the court's treatment: the scan is INCOMPLETE, so never "no signal found".
        if set(citing.opinion_ids) - {o.opinion_id for o in opinions} or not opinions:
            scan.complete = False
        for opinion in opinions:
            out.extend(self._opinion_hits(opinion, patterns, may, scan))
        return out

    def _opinion_hits(
        self,
        opinion: Opinion,
        patterns: Sequence[re.Pattern[str]],
        may: bool,
        scan: _Scan,
    ) -> list[SourceSpan]:
        if not _writes_for_the_court(opinion):
            return []
        if not eligible_spans(opinion, self._policy):
            scan.complete = False  # court text we cannot certify was not scanned
            return []
        if not scan.take(len(opinion.text)):
            return []
        return _proximity_spans(opinion, patterns, may_overrule=may, policy=self._policy)

    # -- remote co-occurrence -----------------------------------------------------------------

    def _remote_check(
        self, case: Case, patterns: Sequence[re.Pattern[str]], scan: _Scan
    ) -> tuple[bool, list[SourceSpan], bool]:
        """``(ran, resolved_evidence, any_unresolved)``. ONE search covering all the opinions."""
        assert self._remote is not None
        opinion_ids = sorted(
            set(self._store.opinion_ids_for_cluster(case.cluster_id)) | set(case.opinion_ids)
        )
        if not opinion_ids:
            return False, [], False  # nothing to search with: not checked
        try:
            hits = list(self._remote.search(opinion_ids))
        except SourceError:
            return False, [], False  # budget exhausted / transport failure: not checked
        resolved: list[SourceSpan] = []
        unresolved = False
        for hit in hits:
            spans = self._resolve(hit, case, patterns, scan)
            if spans:
                resolved.extend(spans)
            else:
                unresolved = True
        return True, resolved, unresolved

    def _resolve(
        self,
        hit: NegTreatmentHit,
        case: Case,
        patterns: Sequence[re.Pattern[str]],
        scan: _Scan,
    ) -> list[SourceSpan]:
        """A remote co-occurrence -> local proximity evidence, if we hold the citing opinion.

        No opinion id, an opinion we do not hold, or no phrase near the target: unresolved."""
        if hit.citing_opinion_id is None:
            return []
        opinion = self._store.get_opinion(hit.citing_opinion_id)
        if opinion is None or opinion.cluster_id == case.cluster_id or not patterns:
            return []
        citing = self._store.get_case(opinion.cluster_id)
        if citing is None:
            return []
        may = court_can_overrule(citing.court_id, case.court_id, self._courts)
        return self._opinion_hits(opinion, patterns, may, scan)


def _merge(a: Sequence[SourceSpan], b: Sequence[SourceSpan]) -> list[SourceSpan]:
    seen: set[tuple[int, int, int]] = set()
    out: list[SourceSpan] = []
    for span in (*a, *b):
        key = (span.opinion_id, span.start, span.end)
        if key not in seen:
            seen.add(key)
            out.append(span)
    return out
