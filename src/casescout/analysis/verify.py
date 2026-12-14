"""Pure citation / quote verifier: the last gate before assembly (ARCHITECTURE §8.4). Imports
``domain`` (and the pure ``analysis.quotes``) only: no I/O, no clock, no randomness.

``decide(draft, evidence) -> (VerifiedDraft, VerificationReport)`` enforces hard rule H1 ("never
invent a case, citation, or quote") on a :class:`Draft` using facts gathered beforehand by
``analysis.evidence.gather`` (store reads and at most one Citation Lookup):

* **Closed world (§8.2).** A case survives only if ``evidence`` confirms it exists: it is a STORED
  cluster, or its reporter citation resolved to exactly ONE cluster (local store or a Citation
  Lookup 200) that is also stored (so there is store text to show). Everything else is dropped:
  an unknown label, a dangling ``cluster_id`` and a citation the lookup answered 404/400 are
  counted as ``hallucination_events``; 300 (ambiguous), 429 or "not checked" are dropped without
  that count (we could not verify them, which is not proof that they were invented).
* **Provenance (§8.1).** Every user-visible field of a ``VerifiedDraft`` is rebuilt from evidence:
  case metadata from the stored ``Case`` (never the draft's copy), passages and statute sources
  only from ``SourceSpan``s that RE-VERIFY against the stored opinion (ownership, exact text,
  attributable writing; ``quotes.verify_span`` is reused, not re-implemented; good-law evidence
  spans: ownership, exact text, attributable writing, <= 600 characters and no 40-character
  minimum), explanations REGENERATED from the checked stance and binding and
  the final good-law status (``domain.templates.explain``), notices only from the fixed template
  registry, the issue from ``IssueSummary`` (enums, vocab ids and the user's echo). A ``StanceResult.rationale`` or any other LLM free text has no path
  into the output. Each ranked case is re-validated first, so a mutated or ``model_construct``-ed
  field holding free text is caught (the case is demoted to store metadata).
* **Stance (M4).** A case is listed by its verified stance: SUPPORTS_USER in ``supporting``,
  SUPPORTS_OPPONENT in ``opposing`` (a case in the wrong list is moved), NEUTRAL in neither (it is
  demoted to store metadata).
* **Quotes (§8.3).** A ranked case whose passage fails re-verification loses its passage and
  stance and moves to ``unclassified_candidates`` as store metadata only.
* **Statutes (§8.7).** A ``FederalStatute`` is kept only with govinfo text and a govinfo URL; a
  ``CitedStatuteRef`` only if its citation text is a COMPLETE statute citation that occurs as a
  whole (token-boundary) citation inside a verified, attributable ``SourceSpan`` and its
  jurisdiction agrees with that citation. Anything else is dropped.

TRUST BOUNDARIES (what this module cannot re-confirm; do not widen them):

* ``FederalStatute`` text/heading/URL are trusted if the text is non-empty and the URL is https
  govinfo. They must be built ONLY from the govinfo fetch (TODO(Step 13)); re-reading the section
  as evidence is TODO(Step 14).
* ``IssueSummary.user_input_echo`` is copied unchecked. TODO(Step 13): the agent must set it from
  the ACTUAL user input (``issues.to_issue_summary``), never from model output.
* Binding assessment and good-law STATUS are validated enums taken from the draft (the verifier
  has no ``Issue`` to recompute them); the explanation is regenerated from them. ONE binding check
  IS enforced here (Step 18b, audit H5, defense in depth): unless ``VerificationEvidence.forum_confirmed``
  (set by the agent from the ``Issue``'s forum provenance, never from the draft) says the user
  selected their court, EVERY ranked case's assessment is normalized to UNDETERMINED /
  ``FORUM_NOT_CONFIRMED`` with no conditions (recorded as CORRECTED when it changed). There is no
  exception, not even for a SCOTUS federal-question decision (see ``analysis.binding``).

A "citation" in the summary counts distinct case REFERENCES examined (by cluster id or by
reporter citation); ``quotes_verified`` counts source spans that re-verified (passages, statute
sources, good-law evidence); ``items_dropped`` counts only items removed outright (a demoted case
and a collapsed duplicate are listed in the report but not counted there).
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Final
from urllib.parse import urlsplit

from casescout.analysis.excerpt import build_excerpt
from casescout.analysis.quotes import MAX_QUOTE_CHARS, reverify_span, within_eligible
from casescout.domain import (
    CURRENT_STATUTE_PARSER,
    DEFAULT_POLICY,
    NOTICE_TEMPLATES,
    AttributionPolicy,
    BasisCode,
    BindingAssessment,
    BindingStatus,
    Case,
    CitationKey,
    CitationStatus,
    CitedStatuteRef,
    CourtSystem,
    FederalStatute,
    GoodLawSignal,
    GoodLawStatus,
    IssueSummary,
    ModelAssessment,
    NoticeCode,
    Opinion,
    RankedCase,
    SourceSpan,
    Stance,
    Statute,
    TemplateText,
    VerificationSummary,
    WritingRole,
    excerpt_role,
    revalidate_statute,
)
from casescout.domain.base import DomainModel, PositiveId
from casescout.domain.results import plurality_binding
from casescout.domain.templates import assessment_note, authority_note

# -- the draft the agent hands in ---------------------------------------------------------------


class DraftCandidate(DomainModel):
    """A case named by REFERENCE only: store metadata is never taken from the draft.

    ``cluster_id`` and/or ``citation`` identify it; with neither it is an unresolved label (the
    model named a candidate the code could not map). ``label`` is for the trace only.
    """

    cluster_id: PositiveId | None = None
    citation: CitationKey | None = None
    label: str | None = None  # trace only, never surfaced


class Draft(DomainModel):
    """What the agent (Step 13) passes to ``gather`` and ``decide``."""

    issue: IssueSummary
    supporting: list[RankedCase] = []
    opposing: list[RankedCase] = []
    # Candidates with no verified passage: store metadata only (§8.3 step 3).
    unclassified: list[DraftCandidate] = []
    statutes: list[Statute] = []
    # Labels the LLM emitted that map to no candidate; each is a hallucination event (§8.2).
    unresolved_labels: list[str] = []


# -- the evidence ``gather`` returns (defined here so ``decide`` stays pure) ---------------------


class CitationResolution(DomainModel):
    """How one reporter citation resolved (``gather``): status is ``VERIFIED_LOCAL`` (our own
    store), ``VERIFIED_LOOKUP`` (Citation Lookup 200, exactly one cluster), ``AMBIGUOUS`` (300),
    ``NOT_FOUND`` (404, and 400: not a real citation) or ``UNCHECKED`` (429, error, no lookup)."""

    key: CitationKey
    status: CitationStatus
    cluster_id: PositiveId | None = None

    @property
    def confirmed(self) -> bool:
        return (
            self.status in (CitationStatus.VERIFIED_LOCAL, CitationStatus.VERIFIED_LOOKUP)
            and self.cluster_id is not None
        )


class VerificationEvidence(DomainModel):
    """Facts read from the outside world, keyed for the pure verifier.

    ``cases``: ``cluster_id -> stored Case`` (store text), or ``None`` = looked up, not stored; a
    cluster absent from the map was never looked up, which means the same. ``opinions`` likewise
    for every opinion a source span points at. ``citations``: reporter citation -> resolution.
    """

    cases: dict[int, Case | None] = {}
    opinions: dict[int, Opinion | None] = {}
    citations: dict[CitationKey, CitationResolution] = {}
    lookup_ran: bool = False
    # Did the USER select their court? Set by the agent from ``Issue.forum_provenance``, never from
    # the draft. Fails closed (False): without it no forum-dependent binding status survives.
    forum_confirmed: bool = False
    # Which attribution tiers may count as the court's writing (Step 18c). Set by the agent from
    # its composition-root policy, never from the draft. Fails closed.
    attribution_policy: AttributionPolicy = DEFAULT_POLICY
    # Nested citations found INSIDE the shown excerpts (``volume|reporter|page`` -> the ONE stored
    # cluster that has it), from the LOCAL store only (Step 18d, audit H3). A key absent here is
    # "not checked". Never a Citation Lookup, and never counted as verified authority.
    nested_clusters: dict[str, int] = {}
    # Keys that SEVERAL stored clusters share: ambiguous, which is not the same as "not found" (an
    # ambiguous answer is never overridden by another key of the same mention resolving).
    nested_ambiguous: list[str] = []


# -- what comes out -----------------------------------------------------------------------------


class VerifiedDraft(DomainModel):
    """The provenance-safe pieces Step 13's ``assemble`` turns into a ``ResearchResponse``. Every
    field is built from store text, re-verified spans, templates, or the user's echo."""

    issue: IssueSummary
    supporting: list[RankedCase] = []
    opposing: list[RankedCase] = []
    unclassified_candidates: list[Case] = []
    statutes: list[Statute] = []
    notices: list[TemplateText] = []


class ItemKind(StrEnum):
    CASE = "CASE"
    STATUTE = "STATUTE"
    QUOTE = "QUOTE"


class Action(StrEnum):
    DROPPED = "DROPPED"  # removed outright
    DEMOTED = "DEMOTED"  # kept as store metadata only (a ranked case lost its passage)
    CORRECTED = "CORRECTED"  # kept, but shown from store text instead of the draft's copy
    DUPLICATE = "DUPLICATE"  # a second reference to a case already kept


class Reason(StrEnum):
    UNKNOWN_LABEL = "UNKNOWN_LABEL"
    NOT_STORED = "NOT_STORED"  # dangling cluster id: not a stored cluster
    CITATION_NOT_FOUND = "CITATION_NOT_FOUND"  # lookup 404 / 400
    CITATION_AMBIGUOUS = "CITATION_AMBIGUOUS"  # lookup 300
    CITATION_UNCHECKED = "CITATION_UNCHECKED"  # 429, error, or no lookup available
    CITATION_MISMATCH = "CITATION_MISMATCH"  # cluster id and citation point at different cases
    CONFIRMED_NOT_STORED = "CONFIRMED_NOT_STORED"  # exists, but no store text to show yet
    PASSAGE_UNVERIFIED = "PASSAGE_UNVERIFIED"
    SCHEMA_INVALID = "SCHEMA_INVALID"  # a field failed re-validation (e.g. free text)
    METADATA_MISMATCH = "METADATA_MISMATCH"  # the draft's case fields differ from the store's
    EVIDENCE_SPAN_UNVERIFIED = "EVIDENCE_SPAN_UNVERIFIED"  # a good-law evidence span
    STATUTE_NO_TEXT = "STATUTE_NO_TEXT"
    STATUTE_SOURCE_UNVERIFIED = "STATUTE_SOURCE_UNVERIFIED"
    STATUTE_UNPARSEABLE = "STATUTE_UNPARSEABLE"
    STANCE_LIST_MISMATCH = "STANCE_LIST_MISMATCH"  # stance disagrees with the list holding it
    FORUM_NOT_CONFIRMED = "FORUM_NOT_CONFIRMED"  # a binding status with no user-selected forum
    PLURALITY_BINDING = "PLURALITY_BINDING"  # a plurality excerpt was shown as binding
    DUPLICATE = "DUPLICATE"


class VerificationRecord(DomainModel):
    """One thing the verifier did, for the trace and eval reports (never in a response)."""

    kind: ItemKind
    action: Action
    reason: Reason
    cluster_id: int | None = None
    citation: str | None = None
    label: str | None = None
    hallucination: bool = False  # counted in ``hallucination_events``


class VerificationReport(DomainModel):
    summary: VerificationSummary
    records: list[VerificationRecord] = []


# -- decide -------------------------------------------------------------------------------------

# Upper bound on a good-law evidence span (same as a quote), so no whole opinion is "evidence".
MAX_EVIDENCE_CHARS: Final = MAX_QUOTE_CHARS
_GOVINFO_HOSTS: Final = frozenset({"www.govinfo.gov", "api.govinfo.gov"})
_SECTION = r"\d[0-9A-Za-z\-]*(?:\.\d[0-9A-Za-z\-]*)*(?:\([A-Za-z0-9]+\))*"
_FEDERAL_CITE = re.compile(rf"\d{{1,2}} U\.S\.C\.?(?: §§?)? {_SECTION}")
_FLORIDA_CITE = re.compile(
    rf"(?:(?:Fla\. Stat\.?|Florida Statutes)(?: §§?)? {_SECTION}|§§? {_SECTION},? Fla\. Stat\.?)",
    re.IGNORECASE,
)


def decide(
    draft: Draft, evidence: VerificationEvidence
) -> tuple[VerifiedDraft, VerificationReport]:
    """Filter ``draft`` against ``evidence`` (see the module docstring). Pure and deterministic."""
    run = _Run(evidence)
    kept_ids: set[int] = set()
    supporting, opposing = run.rank_lists(draft.supporting, draft.opposing, kept_ids)
    for label in draft.unresolved_labels:
        run.record(ItemKind.CASE, Action.DROPPED, Reason.UNKNOWN_LABEL, label=label, event=True)
    for candidate in draft.unclassified:
        run.candidate(candidate, kept_ids)
    statutes = [s for statute in draft.statutes if (s := run.statute(statute)) is not None]

    notices: list[TemplateText] = []
    if any(r.action in (Action.DROPPED, Action.DEMOTED) for r in run.records):
        notices.append(NOTICE_TEMPLATES[NoticeCode.UNVERIFIED_OMITTED])
    verified = VerifiedDraft(
        issue=IssueSummary.model_validate(draft.issue.model_dump()),
        supporting=supporting,
        opposing=opposing,
        unclassified_candidates=run.unclassified,
        statutes=statutes,
        notices=notices,
    )
    return verified, VerificationReport(summary=run.summary(), records=run.records)


class _Run:
    def __init__(self, evidence: VerificationEvidence) -> None:
        self.evidence = evidence
        self.records: list[VerificationRecord] = []
        self.unclassified: list[Case] = []
        self.checked: set[object] = set()
        self.verified: set[object] = set()
        self.quotes_verified = 0

    # -- bookkeeping --------------------------------------------------------------------------

    def record(
        self,
        kind: ItemKind,
        action: Action,
        reason: Reason,
        *,
        cluster_id: int | None = None,
        citation: CitationKey | None = None,
        label: str | None = None,
        event: bool = False,
    ) -> None:
        self.records.append(
            VerificationRecord(
                kind=kind,
                action=action,
                reason=reason,
                cluster_id=cluster_id,
                citation=str(citation) if citation is not None else None,
                label=label,
                hallucination=event,
            )
        )

    def summary(self) -> VerificationSummary:
        return VerificationSummary(
            citations_checked=len(self.checked),
            citations_verified=len(self.verified),
            quotes_verified=self.quotes_verified,
            items_dropped=sum(r.action is Action.DROPPED for r in self.records),
            hallucination_events=sum(r.hallucination for r in self.records),
        )

    def stored(self, cluster_id: int, *, count: bool = True) -> Case | None:
        """The stored case. ``count`` records a cluster-id reference as checked (and verified when
        stored); a case introduced by citation is counted once, as that citation."""
        case = self.evidence.cases.get(cluster_id)
        if count:
            self.checked.add(("cluster", cluster_id))
            if case is not None:
                self.verified.add(("cluster", cluster_id))
        return case

    # -- ranked cases -------------------------------------------------------------------------

    def ranked(self, rc: RankedCase, kept: set[int]) -> RankedCase | None:
        cluster_id = rc.case.cluster_id
        stored = self.stored(cluster_id)
        if stored is None:
            self.record(
                ItemKind.CASE, Action.DROPPED, Reason.NOT_STORED, cluster_id=cluster_id, event=True
            )
            return None
        if cluster_id in kept:
            self.record(ItemKind.CASE, Action.DUPLICATE, Reason.DUPLICATE, cluster_id=cluster_id)
            return None
        kept.add(cluster_id)

        try:  # defense in depth: model_construct / attribute assignment can skip validation
            checked = RankedCase.model_validate(rc.model_dump())
        except ValueError:
            return self.demote(stored, Reason.SCHEMA_INVALID, event=True)
        if _identity(checked.case) != _identity(stored):
            self.record(
                ItemKind.CASE,
                Action.CORRECTED,
                Reason.METADATA_MISMATCH,
                cluster_id=cluster_id,
                event=True,
            )

        checked = self.binding_gate(checked, stored)

        if checked.stance is Stance.NEUTRAL:  # neither list may hold a case with no side (M4)
            self.demote(stored, Reason.STANCE_LIST_MISMATCH, event=False)
            return None

        opinion = (
            self.stored_text(checked.passage)
            if self.attributable(checked.passage, cluster_id)
            else None
        )
        # The excerpt is REBUILT from the stored opinion (role, basis, context, framing, nested
        # authorities): nothing of it is taken from the draft except the span, which just re-verified.
        excerpt = (
            build_excerpt(
                checked.passage,
                opinion,
                self.evidence.attribution_policy,
                self.evidence.nested_clusters,
                self.evidence.nested_ambiguous,
            )
            if opinion is not None
            else None
        )
        if excerpt is None:
            self.record(
                ItemKind.QUOTE,
                Action.DEMOTED,
                Reason.PASSAGE_UNVERIFIED,
                cluster_id=cluster_id,
                event=True,
            )
            self.unclassified.append(stored)
            return None
        self.quotes_verified += 1
        binding = checked.binding
        if excerpt.role is WritingRole.PLURALITY:
            binding = plurality_binding(binding)
            if binding != checked.binding:
                self.record(
                    ItemKind.CASE,
                    Action.CORRECTED,
                    Reason.PLURALITY_BINDING,
                    cluster_id=cluster_id,
                )
        good_law = self.good_law(checked.good_law, cluster_id)
        return checked.model_copy(
            update={
                "case": stored,
                "excerpt": excerpt,
                # Never the draft's text: regenerated from the CHECKED stance and binding and the
                # FINAL good-law status, so it cannot describe a state this method changed.
                "assessment": ModelAssessment(
                    stance=checked.stance,
                    relevance=checked.assessment.relevance,
                    note=assessment_note(checked.stance),
                ),
                "binding": binding,
                "good_law": good_law,
                "authority_note": authority_note(binding, good_law.status),
            }
        )

    def binding_gate(self, rc: RankedCase, stored: Case) -> RankedCase:
        """Forum provenance backstop (Step 18b, audit H5), fail closed with NO exception: with no
        user-selected forum the WHOLE assessment becomes UNDETERMINED / FORUM_NOT_CONFIRMED with no
        conditions, whatever status, basis or conditions the draft carried and whatever court the
        draft said the case was from. Reports against the STORED case (the one that is serialized).
        """
        if self.evidence.forum_confirmed:
            return rc
        canonical = BindingAssessment(
            status=BindingStatus.UNDETERMINED, basis=BasisCode.FORUM_NOT_CONFIRMED, conditions=[]
        )
        if rc.binding == canonical:
            return rc
        self.record(
            ItemKind.CASE,
            Action.CORRECTED,
            Reason.FORUM_NOT_CONFIRMED,
            cluster_id=stored.cluster_id,
        )
        return rc.model_copy(update={"binding": canonical})

    def rank_lists(
        self, supporting: list[RankedCase], opposing: list[RankedCase], kept: set[int]
    ) -> tuple[list[RankedCase], list[RankedCase]]:
        """Check every ranked case and place it by its VERIFIED stance: SUPPORTS_USER in
        ``supporting``, SUPPORTS_OPPONENT in ``opposing`` (a case in the wrong list is moved, and
        recorded as CORRECTED; NEUTRAL cases are demoted). A list that received a moved case is
        re-ordered with the reranker's tie-break (score, cite count, cluster id)."""
        lists: dict[Stance, list[RankedCase]] = {
            Stance.SUPPORTS_USER: [],
            Stance.SUPPORTS_OPPONENT: [],
        }
        moved_into: set[Stance] = set()
        for draft_stance, items in (
            (Stance.SUPPORTS_USER, supporting),
            (Stance.SUPPORTS_OPPONENT, opposing),
        ):
            for rc in items:
                checked = self.ranked(rc, kept)
                if checked is None:
                    continue
                if checked.stance is not draft_stance:
                    moved_into.add(checked.stance)
                    self.record(
                        ItemKind.CASE,
                        Action.CORRECTED,
                        Reason.STANCE_LIST_MISMATCH,
                        cluster_id=checked.case.cluster_id,
                    )
                lists[checked.stance].append(checked)
        for stance in moved_into:
            lists[stance].sort(key=lambda r: (-r.score, -r.case.cite_count, r.case.cluster_id))
        return lists[Stance.SUPPORTS_USER], lists[Stance.SUPPORTS_OPPONENT]

    def demote(self, stored: Case, reason: Reason, *, event: bool) -> None:
        self.record(
            ItemKind.CASE,
            Action.DEMOTED,
            reason,
            cluster_id=stored.cluster_id,
            event=event,
        )
        self.unclassified.append(stored)

    def good_law(self, signal: GoodLawSignal, cluster_id: int) -> GoodLawSignal:
        """Keep only evidence spans that pass :meth:`evidence_span_ok` against the CITING opinion
        the span points into. An unsupported "possible negative treatment" claim (no span
        survives) degrades to UNKNOWN."""
        kept: list[SourceSpan] = []
        for span in signal.evidence:
            if self.evidence_span_ok(span):
                kept.append(span)
                self.quotes_verified += 1
            else:
                self.record(
                    ItemKind.QUOTE,
                    Action.DROPPED,
                    Reason.EVIDENCE_SPAN_UNVERIFIED,
                    cluster_id=cluster_id,
                    event=True,
                )
        status = signal.status
        if status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT and not kept:
            status = GoodLawStatus.UNKNOWN
        return signal.model_copy(update={"evidence": kept, "status": status})

    # -- explicit candidates (store metadata only) --------------------------------------------

    def candidate(self, candidate: DraftCandidate, kept: set[int]) -> None:
        cluster_id, key, label = candidate.cluster_id, candidate.citation, candidate.label
        if cluster_id is None and key is None:
            self.record(
                ItemKind.CASE, Action.DROPPED, Reason.UNKNOWN_LABEL, label=label, event=True
            )
            return
        resolved: int | None = cluster_id
        if key is not None:
            self.checked.add(("citation", key))
            resolution = self.evidence.citations.get(key)
            if resolution is None or not resolution.confirmed:
                reason, event = _unconfirmed(resolution)
                self.record(
                    ItemKind.CASE,
                    Action.DROPPED,
                    reason,
                    cluster_id=cluster_id,
                    citation=key,
                    label=label,
                    event=event,
                )
                return
            self.verified.add(("citation", key))
            if cluster_id is not None and resolution.cluster_id != cluster_id:
                self.record(
                    ItemKind.CASE,
                    Action.DROPPED,
                    Reason.CITATION_MISMATCH,
                    cluster_id=cluster_id,
                    citation=key,
                    label=label,
                    event=True,
                )
                return
            resolved = resolution.cluster_id
        assert resolved is not None
        stored = self.stored(resolved, count=key is None)
        if stored is None:
            confirmed_only = cluster_id is None  # the citation exists; we just hold no text for it
            self.record(
                ItemKind.CASE,
                Action.DROPPED,
                Reason.CONFIRMED_NOT_STORED if confirmed_only else Reason.NOT_STORED,
                cluster_id=resolved,
                citation=key,
                label=label,
                event=not confirmed_only,
            )
            return
        if resolved in kept:
            self.record(ItemKind.CASE, Action.DUPLICATE, Reason.DUPLICATE, cluster_id=resolved)
            return
        kept.add(resolved)
        self.unclassified.append(stored)

    # -- spans --------------------------------------------------------------------------------

    def stored_text(self, span: SourceSpan) -> Opinion | None:
        """The stored opinion ``span`` points into, if the span is exactly its text (ownership:
        the opinion belongs to ``span.cluster_id``)."""
        opinion = self.evidence.opinions.get(span.opinion_id)
        if opinion is None or opinion.cluster_id != span.cluster_id:
            return None
        if span.end > len(opinion.text) or opinion.text[span.start : span.end] != span.text:
            return None
        return opinion

    def attributable(self, span: SourceSpan, cluster_id: int) -> bool:
        """Re-run the Step 10 verifier: ownership by ``cluster_id``, exact text, 40-600 chars, no
        ellipsis, inside an attributable writing, at exactly the span's offsets."""
        if span.cluster_id != cluster_id:
            return False
        return reverify_span(
            span, cluster_id, self.stored_text(span), self.evidence.attribution_policy
        )

    def evidence_span_ok(self, span: SourceSpan) -> bool:
        """Good-law evidence (§12.3): ownership (the opinion belongs to ``span.cluster_id``), exact
        stored text, inside ONE attributable span of that opinion (a dissent or concurrence never
        counts as the court's treatment), and at most ``MAX_EVIDENCE_CHARS``. Unlike a passage
        (``attributable``: 40-600 characters, no ellipsis) there is no 40-character minimum:
        Step 8 builds a window around a treatment phrase, and one near the start or end of an
        opinion can be short; dropping it would hide a real caution. It must still hold at least
        one non-whitespace character."""
        opinion = self.stored_text(span)
        if opinion is None:
            return False
        if not span.text.strip() or len(span.text) > MAX_EVIDENCE_CHARS:
            return False
        # A plurality's language is never the COURT's treatment of another case (Step 18d).
        if excerpt_role(opinion, self.evidence.attribution_policy) is not WritingRole.COURT:
            return False
        return within_eligible(opinion, span.start, span.end, self.evidence.attribution_policy)

    # -- statutes -----------------------------------------------------------------------------

    def statute(self, statute: Statute) -> Statute | None:
        try:
            statute = revalidate_statute(statute)
        except ValueError:
            self.record(ItemKind.STATUTE, Action.DROPPED, Reason.SCHEMA_INVALID, event=True)
            return None
        if isinstance(statute, FederalStatute):
            # TRUST BOUNDARY (§8.7): the verifier cannot re-confirm govinfo text without govinfo
            # evidence, so a FederalStatute is trusted if it has text and a govinfo https URL.
            # Callers must build it ONLY from the govinfo fetch, never from model output.
            # TODO(Step 13): construct FederalStatute only from the govinfo fetch.
            # TODO(Step 14): re-read the section from govinfo (evidence) and compare the text.
            if not statute.text.strip():
                self.record(ItemKind.STATUTE, Action.DROPPED, Reason.STATUTE_NO_TEXT)
                return None
            # Parser provenance (Step 18a, audit H4): "govinfo host + non-empty text" is NOT enough.
            # The text must have come through the CURRENT validated parser (which rejects inert or
            # hidden markup and a repealed/omitted heading carrying a body).
            if statute.parser is not CURRENT_STATUTE_PARSER:
                self.record(
                    ItemKind.STATUTE, Action.DROPPED, Reason.STATUTE_SOURCE_UNVERIFIED, event=True
                )
                return None
            url = urlsplit(statute.source_url)
            if url.scheme != "https" or url.hostname not in _GOVINFO_HOSTS:
                self.record(
                    ItemKind.STATUTE, Action.DROPPED, Reason.STATUTE_SOURCE_UNVERIFIED, event=True
                )
                return None
            return statute
        assert isinstance(statute, CitedStatuteRef)
        return self.cited_ref(statute)

    def cited_ref(self, ref: CitedStatuteRef) -> CitedStatuteRef | None:
        cluster_id = ref.source.cluster_id
        if not self.attributable(ref.source, cluster_id) or not _contains(
            ref.source.text, ref.citation_text
        ):
            self.record(
                ItemKind.STATUTE,
                Action.DROPPED,
                Reason.STATUTE_SOURCE_UNVERIFIED,
                cluster_id=cluster_id,
                event=True,
            )
            return None
        jurisdiction = _jurisdiction(ref.citation_text)
        if jurisdiction is None or jurisdiction is not ref.jurisdiction:
            self.record(
                ItemKind.STATUTE,
                Action.DROPPED,
                Reason.STATUTE_UNPARSEABLE,
                cluster_id=cluster_id,
            )
            return None
        self.quotes_verified += 1
        return ref


def _identity(case: Case) -> tuple[str, str, object]:
    return case.case_name, case.court_id, case.date_filed


def _unconfirmed(resolution: CitationResolution | None) -> tuple[Reason, bool]:
    """Reason a citation did not confirm, and whether it counts as a hallucination event (only a
    definitive "no such citation": 404/400)."""
    if resolution is None:
        return Reason.CITATION_UNCHECKED, False
    match resolution.status:
        case CitationStatus.NOT_FOUND:
            return Reason.CITATION_NOT_FOUND, True
        case CitationStatus.AMBIGUOUS:
            return Reason.CITATION_AMBIGUOUS, False
        case _:
            return Reason.CITATION_UNCHECKED, False


def _contains(haystack: str, needle: str) -> bool:
    """``needle`` occurs in ``haystack`` as a whole citation (whitespace-normalized): it may not
    start inside a longer token (``2 U.S.C. § 198`` is not in ``42 U.S.C. § 1983``) nor be cut off
    mid-number or mid-section (``§ 198`` before ``3``, ``§ 768`` before ``.28``, ``§ 123`` before
    ``-A``): a whole citation token must match, never a prefix of a longer one."""
    needle = " ".join(needle.split())
    if not needle:
        return False
    pattern = rf"(?<![\w.§]){re.escape(needle)}(?!\w|[.\-][0-9A-Za-z])"
    return re.search(pattern, " ".join(haystack.split())) is not None


def _jurisdiction(citation_text: str) -> CourtSystem | None:
    """FEDERAL or FLORIDA iff ``citation_text`` is, in full, a statute citation of that kind
    (``42 U.S.C. § 1983``, ``Fla. Stat. § 768.28``, ``§ 768.28, Fla. Stat.``); a bare
    ``U.S.C.`` or ``Fla. Stat.`` with no section is not a citation (§8.7)."""
    text = " ".join(citation_text.split())
    federal = _FEDERAL_CITE.fullmatch(text) is not None
    florida = _FLORIDA_CITE.fullmatch(text) is not None
    if federal == florida:  # neither, or both: unparseable
        return None
    return CourtSystem.FEDERAL if federal else CourtSystem.FLORIDA


__all__ = [
    "Action",
    "CitationResolution",
    "Draft",
    "DraftCandidate",
    "ItemKind",
    "Reason",
    "VerificationEvidence",
    "VerificationRecord",
    "VerificationReport",
    "VerifiedDraft",
    "decide",
]
