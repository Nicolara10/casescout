"""Closed vocabularies shared across the pipeline (ARCHITECTURE §4, §12).

Every enumerated field in the domain models is a ``StrEnum``, so values serialize as plain strings
and compare equal to their string form.
"""

from __future__ import annotations

from enum import StrEnum


class CourtSystem(StrEnum):
    FEDERAL = "FEDERAL"
    FLORIDA = "FLORIDA"


class CourtLevel(StrEnum):
    SUPREME = "SUPREME"
    APPELLATE = "APPELLATE"
    TRIAL = "TRIAL"


class ForumProvenance(StrEnum):
    """Where the issue's forum came from (Step 18b, audit H5). Only ``USER_SELECTED`` may support a
    forum-dependent binding status; a forum the model inferred from the description is used for
    retrieval scope only."""

    USER_SELECTED = "USER_SELECTED"
    MODEL_INFERRED = "MODEL_INFERRED"


class CitationStatus(StrEnum):
    """Outcome of checking a reporter citation (§6.2, §8.2)."""

    VERIFIED_LOCAL = "VERIFIED_LOCAL"  # resolved against the local store
    VERIFIED_LOOKUP = "VERIFIED_LOOKUP"  # Citation Lookup 200 resolving to one cluster
    AMBIGUOUS = "AMBIGUOUS"  # Citation Lookup 300
    # Citation Lookup 404, or 400: a well-formed key the server rejects is treated as fabricated
    # (``analysis.evidence`` maps both here; it is dropped and counted as a hallucination event).
    NOT_FOUND = "NOT_FOUND"
    UNCHECKED = "UNCHECKED"  # not checked, or lookup 429/error/unrecognized status


class LawType(StrEnum):
    FEDERAL = "FEDERAL"
    FLORIDA = "FLORIDA"
    MIXED = "MIXED"
    UNKNOWN = "UNKNOWN"


class UserSide(StrEnum):
    """Which party the user's attorney represents, by procedural posture."""

    PLAINTIFF = "PLAINTIFF"
    DEFENDANT = "DEFENDANT"
    APPELLANT = "APPELLANT"
    APPELLEE = "APPELLEE"
    MOVANT = "MOVANT"
    RESPONDENT = "RESPONDENT"
    OTHER = "OTHER"


class Stance(StrEnum):
    SUPPORTS_USER = "SUPPORTS_USER"
    SUPPORTS_OPPONENT = "SUPPORTS_OPPONENT"
    NEUTRAL = "NEUTRAL"


class BindingStatus(StrEnum):
    BINDING = "BINDING"
    PRESUMPTIVELY_FOLLOWED = "PRESUMPTIVELY_FOLLOWED"
    PERSUASIVE = "PERSUASIVE"
    UNDETERMINED = "UNDETERMINED"


class GoodLawStatus(StrEnum):
    """Heuristic caution signal; deliberately has no "good law" member (§12.3)."""

    NO_NEGATIVE_SIGNAL_FOUND = "NO_NEGATIVE_SIGNAL_FOUND"
    POSSIBLE_NEGATIVE_TREATMENT = "POSSIBLE_NEGATIVE_TREATMENT"
    UNKNOWN = "UNKNOWN"


class PrecedentialStatus(StrEnum):
    """CourtListener cluster ``precedential_status`` values; §12.2 binding depends on it."""

    PUBLISHED = "Published"
    UNPUBLISHED = "Unpublished"
    ERRATA = "Errata"
    SEPARATE = "Separate"
    IN_CHAMBERS = "In-chambers"
    RELATING_TO = "Relating-to"
    UNKNOWN = "Unknown"


class ScoreComponent(StrEnum):
    """Closed set of keys for ``RankedCase.score_breakdown`` (§12.1); no free-form keys."""

    RELEVANCE = "relevance"
    AUTHORITY = "authority"
    CAUTION = "caution"
    FRAMING = "framing"  # Step 18d: ranking penalty for a framing-flagged excerpt (1.0 = none)
    CITE_BOOST = "cite_boost"
    RRF = "rrf"


class BasisCode(StrEnum):
    """Why a binding status was assigned (§12.2); rendered by templates, never free text.

    Starter set covering the §12.2 tables. Step 11 extends it.
    """

    SAME_SYSTEM_SUPREME_COURT = "SAME_SYSTEM_SUPREME_COURT"  # e.g. `fla` for a Florida forum
    OWN_DISTRICT_DCA = "OWN_DISTRICT_DCA"  # trial court follows its own DCA
    OTHER_OR_UNKNOWN_DISTRICT_DCA = "OTHER_OR_UNKNOWN_DISTRICT_DCA"  # Pardo, conflict unchecked
    SISTER_DCA = "SISTER_DCA"  # DCAs are not bound by each other
    SCOTUS_FEDERAL_QUESTION = "SCOTUS_FEDERAL_QUESTION"
    CIRCUIT_PRIOR_PANEL = "CIRCUIT_PRIOR_PANEL"  # published 11th Cir. (or pre-split 5th Cir.)
    ERIE_STATE_AUTHORITY = "ERIE_STATE_AUTHORITY"  # federal court applying Florida law
    NOT_BINDING_COURT = "NOT_BINDING_COURT"  # court has no binding force on the forum
    NON_PRECEDENTIAL = "NON_PRECEDENTIAL"  # unpublished; persuasive at most
    INSUFFICIENT_INPUT = "INSUFFICIENT_INPUT"  # forum, district, or law type unknown
    # The user did not select their court (Step 18b, audit H5): no forum-dependent status is stated.
    FORUM_NOT_CONFIRMED = "FORUM_NOT_CONFIRMED"
    # The excerpt is from a plurality opinion, which is not a majority holding (Step 18d, audit H3).
    PLURALITY_OPINION = "PLURALITY_OPINION"


class ConditionCode(StrEnum):
    """Caveats attached to a binding status (§12.2); rendered by templates.

    Starter set. Step 11 extends it.
    """

    SUBJECT_TO_SCOTUS = "SUBJECT_TO_SCOTUS"  # subject to controlling U.S. Supreme Court authority
    INTER_DISTRICT_CONFLICT_UNCHECKED = "INTER_DISTRICT_CONFLICT_UNCHECKED"  # Pardo
    ABSENT_INTERVENING_STATE_AUTHORITY = "ABSENT_INTERVENING_STATE_AUTHORITY"  # Erie, 11th Cir.
    ABSENT_CONTRARY_STATE_HIGH_COURT_INDICATION = "ABSENT_CONTRARY_STATE_HIGH_COURT_INDICATION"


class NoticeCode(StrEnum):
    """Keys of the fixed user-facing notices (``domain.templates.NOTICE_TEMPLATES``, §8.1)."""

    UNVERIFIED_OMITTED = "UNVERIFIED_OMITTED"  # the verifier dropped or demoted unverified items
    # Step 13 (agent loop). Budget codes: a per-request cap stopped further work of that kind.
    BUDGET_LLM_CALLS = "BUDGET_LLM_CALLS"
    BUDGET_LLM_TOKENS = "BUDGET_LLM_TOKENS"
    BUDGET_COURTLISTENER = "BUDGET_COURTLISTENER"
    BUDGET_CITATION_LOOKUP = "BUDGET_CITATION_LOOKUP"
    BUDGET_TIME = "BUDGET_TIME"
    ITERATIONS_EXHAUSTED = "ITERATIONS_EXHAUSTED"  # quality checks still failing at the last pass
    NO_SUPPORTING_FOUND = "NO_SUPPORTING_FOUND"
    NO_OPPOSING_FOUND = "NO_OPPOSING_FOUND"
    CLASSIFY_INCOMPLETE = "CLASSIFY_INCOMPLETE"  # some candidates could not be analyzed
    REMOTE_DISABLED = "REMOTE_DISABLED"  # live CourtListener search is off (operator gate)
    FETCH_FAILED = "FETCH_FAILED"  # retrieving a confirmed cited case failed
    REPLAN_FAILED = "REPLAN_FAILED"  # a follow-up planning pass failed; earlier results are shown
    STATUTE_UNAVAILABLE = "STATUTE_UNAVAILABLE"  # a statute lookup failed or returned no text
    # A shown statute's edition is not known to be current (govinfo gave no ``current_through``).
    STATUTE_CURRENCY_UNKNOWN = "STATUTE_CURRENCY_UNKNOWN"
    # The user did not select their court, so binding effect was not assessed (Step 18b, audit H5).
    FORUM_UNCONFIRMED = "FORUM_UNCONFIRMED"
    # Some matching cases have no passage because their opinion text could not be attributed to the
    # court (an untyped combined record, a syllabus-only record, or a plurality the deployment
    # withholds). NOT "no precedent".
    PASSAGES_WITHHELD = "PASSAGES_WITHHELD"


class FramingCue(StrEnum):
    """Why an excerpt may NOT be the court's own adopted reasoning (Step 18d, audit H3 / D5).

    Deterministic cue classes found by ``analysis.framing`` in the sentence around the excerpt.
    A cue is a FLAG, a ranking caution and a one-time model re-ask; it never drops a case."""

    PARTY_ARGUMENT = "PARTY_ARGUMENT"  # "argues that", "contends that", "the State argues"
    REJECTION = "REJECTION"  # "we reject", "without merit", "unpersuasive"
    HYPOTHETICAL = "HYPOTHETICAL"  # "assuming arguendo", "even if", "would hold"
    SEPARATE_WRITING_REFERENCE = "SEPARATE_WRITING_REFERENCE"  # "the dissent", "the concurrence"
    LOWER_COURT = "LOWER_COURT"  # "the trial court found"


class NestedKind(StrEnum):
    """What a nested authority inside an excerpt looks like (a citation or only a case name)."""

    CITATION = "CITATION"
    CASE_NAME = "CASE_NAME"


class NestedStatus(StrEnum):
    """Whether a nested authority was found in the LOCAL corpus. Never "verified authority": it is
    the court's own citation, shown with this status and nothing more (Step 18d, audit H3)."""

    IN_CORPUS = "IN_CORPUS"  # exactly one stored cluster matches the citation
    NOT_CHECKED = "NOT_CHECKED"  # not independently checked


class NestedPart(StrEnum):
    """Which displayed text a nested authority's offsets index (code points into that part's text):
    the greyed context before, the verified excerpt itself, or the context after."""

    BEFORE = "BEFORE"
    EXCERPT = "EXCERPT"
    AFTER = "AFTER"
