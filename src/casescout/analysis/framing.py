"""Deterministic framing cues (Step 18d, audit H3 / decision D5). Pure: stdlib and ``domain`` only.

A verified excerpt is proven to be the court's TEXT, not to be what the court ADOPTED. Courts quote
and describe arguments in order to reject them ("We reject the argument that X"), to assume them
for the sake of argument ("even if X"), or to describe a lower court's ruling. This module looks at
the sentence that contains the start of an excerpt, plus the excerpt itself, for a FIXED list of
such phrases and returns the matching :class:`FramingCue` classes.

A cue is a FLAG only: the card shows it, the reranker applies a ranking caution, and, for the
argument-like classes in :data:`REASK_CUES` (PARTY_ARGUMENT, REJECTION, HYPOTHETICAL), the
classifier asks the model ONCE to reconsider (a re-ask). The two classes that only DESCRIBE
context, LOWER_COURT ("the trial court found") and SEPARATE_WRITING_REFERENCE ("the dissent"), are
flagged and ranked down but cost no model call: a majority opinion mentions both constantly while
stating its own rule, so a re-ask on them would spend the budget for little signal. The window
scanned runs from the start of the sentence that holds the excerpt through the END of the sentence
it ends in (or, when the excerpt is a whole sentence, through the sentence that follows it), so
"...X. That argument is without merit." is seen. A cue NEVER drops a case: a party-argument passage can legitimately be exactly what the opposing side
would cite, so hiding it would hide information.

The list is deliberately small, word-bounded and case-insensitive. It is a heuristic (attorney
review is non-blocking) and every quantifier is bounded, so hostile text cannot cause backtracking.
"""

from __future__ import annotations

import re
from typing import Final

from casescout.domain.enums import FramingCue

_VERB = r"(?:argu(?:e|es|ed|ing)|contend(?:s|ed|ing)?|assert(?:s|ed|ing)?|urg(?:e|es|ed|ing)|maintain(?:s|ed|ing)?|claim(?:s|ed|ing)?|alleg(?:e|es|ed|ing)|submit(?:s|ted|ting)?|insist(?:s|ed|ing)?)"
_PARTY = (
    r"(?:the\s+)?(?:appellants?|appellees?|petitioners?|respondents?|plaintiffs?|defendants?|"
    r"movants?|claimants?|employer|employee|state|government|(?:the\s+)?parties)"
)

# Phrase lists per cue class. Each entry is a regex fragment, matched case-insensitively between
# word boundaries. Keep this list FIXED and reviewable: it is the documented definition of a cue.
CUE_PATTERNS: Final[dict[FramingCue, tuple[str, ...]]] = {
    FramingCue.PARTY_ARGUMENT: (
        rf"{_VERB}\s+that",
        rf"{_PARTY}(?:['’]s)?\s+(?:argument|position|contention|theory|claim)",
        rf"{_PARTY}\s+{_VERB}",
        r"according\s+to\s+(?:the\s+)?(?:appellants?|appellees?|petitioners?|respondents?|"
        r"plaintiffs?|defendants?)",
    ),
    FramingCue.REJECTION: (
        r"we\s+(?:reject|disagree|decline|disapprove|cannot\s+accept|do\s+not\s+agree|"
        r"are\s+not\s+persuaded|find\s+no\s+merit)",
        r"(?:is|are|was|were)\s+(?:without\s+merit|unpersuasive|rejected)",
        r"without\s+merit",
        r"unpersuasive",
        r"(?:rejects?|rejected|rejecting)\s+(?:the|this|that|any)\s+(?:argument|contention|claim|"
        r"position|theory)",
    ),
    FramingCue.HYPOTHETICAL: (
        r"assuming\s+(?:arguendo|without\s+deciding|that)",
        r"even\s+(?:if|assuming|were)",
        r"would\s+hold",
        r"we\s+(?:need\s+not\s+(?:decide|reach|address)|express\s+no\s+opinion|assume|will\s+assume)",
        r"without\s+deciding",
        r"for\s+(?:the\s+)?(?:purposes?|sake)\s+of\s+(?:this\s+)?(?:argument|discussion|analysis)",
    ),
    FramingCue.SEPARATE_WRITING_REFERENCE: (
        r"the\s+(?:dissent|dissenting\s+(?:opinion|justices?|judges?)|concurrence|"
        r"concurring\s+(?:opinion|justices?|judges?))",
        r"(?:justice|judge)\s+[A-Z][A-Za-z'’\-]{1,30}['’]s\s+(?:dissent|concurrence|opinion)",
    ),
    FramingCue.LOWER_COURT: (
        r"the\s+(?:trial|district|circuit|lower|county)\s+court\s+(?:found|ruled|held|"
        r"concluded|determined|erred|reasoned)",
        r"the\s+(?:trial\s+judge|magistrate\s+judge)\s+(?:found|ruled|held|concluded|determined)",
    ),
}

# The classes that make the classifier re-ask once ("choose the court's own reasoning"). The other
# classes are flagged and ranked down but do not cost a model call.
REASK_CUES: Final[frozenset[FramingCue]] = frozenset(
    {FramingCue.PARTY_ARGUMENT, FramingCue.REJECTION, FramingCue.HYPOTHETICAL}
)

# Most characters of a window ever scanned (a window is one sentence plus one excerpt).
MAX_WINDOW_CHARS: Final = 1600

_COMPILED: Final[dict[FramingCue, re.Pattern[str]]] = {
    cue: re.compile(r"(?<![A-Za-z])(?:" + "|".join(parts) + r")(?![A-Za-z])", re.IGNORECASE)
    for cue, parts in CUE_PATTERNS.items()
}


def framing_cues(window: str) -> list[FramingCue]:
    """The cue classes whose fixed phrases occur in ``window`` (one sentence plus the excerpt), in
    enum order, without duplicates. Pure and deterministic."""
    text = " ".join(window[:MAX_WINDOW_CHARS].split())
    return [cue for cue in FramingCue if _COMPILED[cue].search(text) is not None]


def needs_reask(cues: list[FramingCue]) -> bool:
    """Should the classifier ask the model to reconsider (once) because of these cues?"""
    return any(cue in REASK_CUES for cue in cues)


__all__ = ["CUE_PATTERNS", "REASK_CUES", "framing_cues", "needs_reask"]
