"""Fixed, enum-keyed message text (ARCHITECTURE §8.1 ``TemplateText``).

Every fragment a user can read that is neither store metadata, a verified source span, nor the
user's own words lives here, keyed by an enum. :func:`is_template_text` is the single predicate
behind the ``TemplateText`` field type (``domain.base``): a string is template text only if it is
one or more registered fragments joined by single spaces. A free-text (LLM-authored) string cannot
satisfy it, so a ``ResearchResponse`` carrying one fails schema validation (§8.6 test 6).

Slots: none yet. A future fragment that interpolates anything may take only store-derived text or
numbers (§8.1) and must extend the matcher, not loosen it.

Wording of the binding/basis/condition fragments is a plain-language rendering of the §12.2 codes
(PRACTITIONER-REVIEW R3, see ``analysis.rerank``); no fragment says "good law" or gives advice.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from typing import TYPE_CHECKING, Final

from casescout.domain.enums import (
    BasisCode,
    BindingStatus,
    ConditionCode,
    FramingCue,
    GoodLawStatus,
    NoticeCode,
    Stance,
)

if TYPE_CHECKING:  # results imports base, which imports this module
    from casescout.domain.results import BindingAssessment

MAX_TEMPLATE_CHARS: Final = 4000

# Step 18d (audit H3, D4): a stance is the MODEL'S opinion, never a proven fact, so every stance
# fragment is labelled as a model assessment. No fragment states that a passage "supports" a point.
STANCE_TEMPLATES: Final[dict[Stance, str]] = {
    Stance.SUPPORTS_USER: (
        "Model assessment (not verified): this excerpt appears to favor your position. "
        "Read it in context."
    ),
    Stance.SUPPORTS_OPPONENT: (
        "Model assessment (not verified): this excerpt appears to favor the opposing position. "
        "Read it in context."
    ),
    Stance.NEUTRAL: (
        "Model assessment (not verified): this excerpt is relevant but does not clearly favor "
        "either side. Read it in context."
    ),
}
# What code PROVED about an excerpt: the text occurs word for word in the court's writing. It does
# not prove the court adopted the proposition.
EXCERPT_TEMPLATE: Final = (
    "Verified excerpt: this text appears word for word in the court's opinion. Whether it states "
    "the court's holding was not verified."
)
PLURALITY_TEMPLATE: Final = (
    "This excerpt is from a plurality opinion, which is not a majority opinion of the court."
)
FRAMING_TEMPLATES: Final[dict[FramingCue, str]] = {
    FramingCue.PARTY_ARGUMENT: (
        "This excerpt may describe a party's argument rather than the court's own reasoning; "
        "read it in context."
    ),
    FramingCue.REJECTION: (
        "This excerpt is near language suggesting the court may be rejecting a position; read it "
        "in context."
    ),
    FramingCue.HYPOTHETICAL: (
        "This excerpt is near hypothetical language, such as assuming a point without deciding "
        "it; read it in context."
    ),
    FramingCue.SEPARATE_WRITING_REFERENCE: (
        "This excerpt refers to a separate opinion, such as a dissent or concurrence; read it in "
        "context."
    ),
    FramingCue.LOWER_COURT: (
        "This excerpt may describe a lower court's ruling rather than this court's own; read it "
        "in context."
    ),
}
# UI-only wording the front end shows around the two parts of a card. Not response text (the server
# never sends it), but pinned to the page by a drift test so the two cannot disagree: the product
# never calls a column "supports", because a stance is the model's opinion (Step 18d, decision D4).
COLUMN_TITLES: Final[dict[str, str]] = {
    "SUPPORT": "May help you (model-assessed)",
    "OPPOSE": "Opposing side may cite (model-assessed)",
}
PART_HEADINGS: Final[dict[str, str]] = {
    "EXCERPT": "Verified excerpt",
    "ASSESSMENT": "Model assessment (not verified)",
    "RELEVANCE": "Relevance (model-assessed): ",
}
NESTED_TEMPLATE: Final = (
    "Case names and citations in this text are the court's own and were not independently "
    "checked; a citation marked as found in the local corpus was matched by its reporter "
    "citation only."
)
STATUS_TEMPLATES: Final[dict[BindingStatus, str]] = {
    BindingStatus.BINDING: "Binding authority in your forum.",
    BindingStatus.PRESUMPTIVELY_FOLLOWED: "Presumptively followed in your forum.",
    BindingStatus.PERSUASIVE: "Persuasive authority only in your forum.",
    BindingStatus.UNDETERMINED: "Binding effect in your forum could not be determined.",
}
BASIS_TEMPLATES: Final[dict[BasisCode, str]] = {
    BasisCode.SAME_SYSTEM_SUPREME_COURT: "Basis: decision of the highest court of the forum's own system.",
    BasisCode.OWN_DISTRICT_DCA: "Basis: decision of the forum's own district court of appeal.",
    BasisCode.OTHER_OR_UNKNOWN_DISTRICT_DCA: (
        "Basis: decision of another or unidentified district court of appeal."
    ),
    BasisCode.SISTER_DCA: "Basis: decision of a sister district court of appeal.",
    BasisCode.SCOTUS_FEDERAL_QUESTION: "Basis: U.S. Supreme Court decision on a federal question.",
    BasisCode.CIRCUIT_PRIOR_PANEL: "Basis: published decision of the controlling federal circuit.",
    BasisCode.ERIE_STATE_AUTHORITY: "Basis: state authority applied by a federal court on state law.",
    BasisCode.NOT_BINDING_COURT: "Basis: this court's decisions do not bind your forum.",
    BasisCode.NON_PRECEDENTIAL: "Basis: non-precedential decision.",
    BasisCode.INSUFFICIENT_INPUT: "Basis: forum, district, or law type not sufficiently identified.",
    BasisCode.FORUM_NOT_CONFIRMED: (
        "Basis: your court was not selected, so binding effect was not determined."
    ),
    BasisCode.PLURALITY_OPINION: (
        "Basis: the excerpt is from a plurality opinion, so binding effect was not determined."
    ),
}
CONDITION_TEMPLATES: Final[dict[ConditionCode, str]] = {
    ConditionCode.SUBJECT_TO_SCOTUS: "Subject to controlling U.S. Supreme Court authority.",
    ConditionCode.INTER_DISTRICT_CONFLICT_UNCHECKED: (
        "Binds absent an inter-district conflict; conflicts were not checked."
    ),
    ConditionCode.ABSENT_INTERVENING_STATE_AUTHORITY: (
        "Binding absent intervening Florida authority."
    ),
    ConditionCode.ABSENT_CONTRARY_STATE_HIGH_COURT_INDICATION: (
        "Followed unless there is persuasive indication the Florida Supreme Court would decide "
        "otherwise."
    ),
}
GOOD_LAW_TEMPLATES: Final[dict[GoodLawStatus, str]] = {
    GoodLawStatus.NO_NEGATIVE_SIGNAL_FOUND: "No negative treatment signal was found by the heuristic check.",
    GoodLawStatus.UNKNOWN: "Negative treatment was not checked or could not be resolved.",
    GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT: (
        "Possible negative treatment was detected; verify before relying on it."
    ),
}
# TODO(post-12): notices and explanations share one validated ``TemplateText`` type; give them
# separate types so a notice cannot be placed in an explanation field (and vice versa).
# Notices (``ResearchResponse.notices``): the verifier's and the Step 13 agent's fixed messages.
NOTICE_TEMPLATES: Final[dict[NoticeCode, str]] = {
    NoticeCode.UNVERIFIED_OMITTED: (
        "Some candidate authorities could not be verified against the case database and were "
        "omitted."
    ),
    NoticeCode.BUDGET_LLM_CALLS: (
        "The per-request limit on analysis calls was reached, so some candidate cases were not "
        "analyzed."
    ),
    NoticeCode.BUDGET_LLM_TOKENS: (
        "The per-request limit on analysis size was reached, so some candidate cases were not "
        "analyzed."
    ),
    NoticeCode.BUDGET_COURTLISTENER: (
        "The per-request limit on CourtListener requests was reached; some optional lookups "
        "were skipped."
    ),
    NoticeCode.BUDGET_CITATION_LOOKUP: (
        "The per-request limit on citation checks was reached; some citations were not checked."
    ),
    NoticeCode.BUDGET_TIME: (
        "The time limit for this request was reached; results may be incomplete."
    ),
    NoticeCode.ITERATIONS_EXHAUSTED: (
        "The search was repeated the maximum number of times and some quality checks were still "
        "not met; results may be incomplete."
    ),
    NoticeCode.NO_SUPPORTING_FOUND: (
        "No on-point precedent that may help your position was found in the indexed corpus."
    ),
    NoticeCode.NO_OPPOSING_FOUND: (
        "No on-point precedent that the opposing side may cite was found in the indexed corpus."
    ),
    NoticeCode.CLASSIFY_INCOMPLETE: (
        "Some candidate cases could not be analyzed and are listed without analysis."
    ),
    NoticeCode.REMOTE_DISABLED: (
        "Live CourtListener search is disabled; results come from the local corpus only."
    ),
    NoticeCode.FETCH_FAILED: ("Some cited cases could not be retrieved and are not shown."),
    NoticeCode.REPLAN_FAILED: (
        "A follow-up search pass could not be completed; results from the earlier pass are shown."
    ),
    NoticeCode.STATUTE_UNAVAILABLE: ("Some statutes could not be retrieved and are not shown."),
    NoticeCode.PASSAGES_WITHHELD: (
        "Some matching cases are listed without a passage because their opinion text could not be "
        "reliably attributed to the court. This is not a finding that no relevant precedent "
        "exists; read those opinions directly."
    ),
    NoticeCode.FORUM_UNCONFIRMED: ("Select your court to see whether each case is binding there."),
    NoticeCode.STATUTE_CURRENCY_UNKNOWN: (
        "The currency of some statute text could not be determined; confirm the current "
        "version of each statute before relying on it."
    ),
}

TEMPLATE_FRAGMENTS: Final[frozenset[str]] = frozenset(
    {
        *STANCE_TEMPLATES.values(),
        EXCERPT_TEMPLATE,
        PLURALITY_TEMPLATE,
        *FRAMING_TEMPLATES.values(),
        NESTED_TEMPLATE,
        *STATUS_TEMPLATES.values(),
        *BASIS_TEMPLATES.values(),
        *CONDITION_TEMPLATES.values(),
        *GOOD_LAW_TEMPLATES.values(),
        *NOTICE_TEMPLATES.values(),
    }
)
# Longest first so the matcher tries the most specific fragment at each position.
_ORDERED: Final[tuple[str, ...]] = tuple(sorted(TEMPLATE_FRAGMENTS, key=len, reverse=True))


def is_template_text(text: object) -> bool:
    """True iff ``text`` is one or more registered fragments joined by single spaces."""
    if not isinstance(text, str) or not text or len(text) > MAX_TEMPLATE_CHARS:
        return False
    return _matches(text, 0)


def _matches(text: str, start: int) -> bool:
    @cache
    def from_(i: int) -> bool:
        for fragment in _ORDERED:
            if not text.startswith(fragment, i):
                continue
            end = i + len(fragment)
            if end == len(text):
                return True
            if text[end] == " " and from_(end + 1):
                return True
        return False

    return from_(start)


def require_template_text(value: str) -> str:
    """Pydantic validator body for ``TemplateText``."""
    if not is_template_text(value):
        raise ValueError("not a registered template message (free text is not allowed here)")
    return value


def assessment_note(stance: Stance) -> str:
    """The MODEL-ASSESSMENT fragment for ``stance`` (fixed template, no interpolation)."""
    return STANCE_TEMPLATES[stance]


def excerpt_label(*, plurality: bool, framing: Sequence[FramingCue], has_nested: bool) -> str:
    """The VERIFIED-EXCERPT label: the fixed proof statement, then (when they apply) the plurality
    mark, one fragment per framing cue class (in enum order) and the nested-authority note. Built
    only from registered fragments chosen by enum, so it is template text."""
    parts = [EXCERPT_TEMPLATE]
    if plurality:
        parts.append(PLURALITY_TEMPLATE)
    parts.extend(FRAMING_TEMPLATES[cue] for cue in FramingCue if cue in set(framing))
    if has_nested:
        parts.append(NESTED_TEMPLATE)
    return " ".join(parts)


def authority_note(binding: BindingAssessment, good_law: GoodLawStatus) -> str:
    """Binding, basis, conditions and the good-law heuristic as fixed fragments chosen by enum value
    (no free text, no interpolation, and no stance words: the stance is the MODEL ASSESSMENT's).

    Used by the reranker and, again, by the verifier, which regenerates it from the CHECKED binding
    and the FINAL good-law status (never from the draft's text)."""
    parts = [
        STATUS_TEMPLATES[binding.status],
        BASIS_TEMPLATES[binding.basis],
        *(CONDITION_TEMPLATES[c] for c in binding.conditions),
        GOOD_LAW_TEMPLATES[good_law],
    ]
    return " ".join(parts)
