"""Assemble the ``ResearchResponse`` (ARCHITECTURE §7, §8.1). Pure.

Every user-visible field comes from one of four provenance types and nothing else:

* store text: case metadata inside the verified ``RankedCase``/``Case`` objects (rebuilt from the
  store by ``analysis.verify.decide``);
* verified ``SourceSpan``s (passages, good-law evidence, statute sources) from the same ``VerifiedDraft``;
* ``TemplateText``: notices looked up by ``NoticeCode`` in ``NOTICE_TEMPLATES`` (fixed strings);
* the user's own input (``IssueSummary.user_input_echo``, set from the actual request).

This module reads only the ``VerifiedDraft`` and numbers. It never receives a ``StanceResult`` (so a
rationale has no path in), planner queries, hints, or any LLM string. ``ResearchResponse`` itself
revalidates ``TemplateText`` and the fixed disclaimer, so a slip fails here, not in the user's hands.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Final

from casescout.analysis.verify import VerifiedDraft
from casescout.domain import (
    NOTICE_TEMPLATES,
    FederalStatute,
    ForumProvenance,
    NoticeCode,
    ResearchResponse,
    UsageSummary,
    VerificationSummary,
)

MAX_UNCLASSIFIED: Final = 10


def assemble(
    *,
    request_id: str,
    verified: VerifiedDraft,
    summary: VerificationSummary,
    usage: UsageSummary,
    corpus_as_of: datetime | None,
    notice_codes: Sequence[NoticeCode],
    remote_enabled: bool,
    checks_failed: bool,
    passages_withheld: bool = False,
) -> ResearchResponse:
    """``notice_codes`` are the agent's own notices (budget, classify, ...). This adds the "no
    on-point precedent" notices for an empty list, and the operator-gate notice when the remote
    search is off and the result is weak."""
    codes: list[NoticeCode] = list(notice_codes)
    # No user-selected court: say why binding effect is not stated (fixed notice, never free text).
    if verified.issue.forum_provenance is not ForumProvenance.USER_SELECTED:
        codes.insert(0, NoticeCode.FORUM_UNCONFIRMED)
    if passages_withheld:
        # An empty list may only mean "no passage could be attributed", so never say "none found".
        codes.append(NoticeCode.PASSAGES_WITHHELD)
    else:
        if not verified.supporting:
            codes.append(NoticeCode.NO_SUPPORTING_FOUND)
        if not verified.opposing:
            codes.append(NoticeCode.NO_OPPOSING_FOUND)
    if not remote_enabled and (checks_failed or not verified.supporting or not verified.opposing):
        codes.append(NoticeCode.REMOTE_DISABLED)
    # Say so when a SHOWN statute's currency is unknown (edition/current_through are on each one).
    if any(isinstance(s, FederalStatute) and not s.currency_known for s in verified.statutes):
        codes.append(NoticeCode.STATUTE_CURRENCY_UNKNOWN)

    notices: list[str] = list(verified.notices)  # the verifier's own fixed notices
    for code in codes:
        text = NOTICE_TEMPLATES[code]
        if text not in notices:
            notices.append(text)

    return ResearchResponse(
        request_id=request_id,
        issue=verified.issue,
        supporting=verified.supporting,
        opposing=verified.opposing,
        unclassified_candidates=verified.unclassified_candidates[:MAX_UNCLASSIFIED],
        statutes=verified.statutes,
        notices=notices,
        verification=summary,
        usage=usage,
        corpus_as_of=corpus_as_of,
    )
