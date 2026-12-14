"""Issue extractor: one constrained LLM call turns the user's situation into an ``Issue`` (§7 plan).

Safety design (§9):

* the situation is untrusted DATA, delimited in ``<situation>`` with tag-forming characters
  neutralized (see ``prompts.neutralize``) and the system prompt says to ignore instructions in it;
* the provider gets one forced schema and no other tools, so the model's output is whatever
  :class:`IssueExtraction` allows: enums, a vocabulary-constrained term list, short capped strings;
* ``area_terms`` outside the vocabulary are dropped (schema validator and again in the mapping), so
  a hallucinated term never reaches the ``Issue``;
* ``local_queries`` / ``statute_hints`` are the only free text. They live on the internal ``Issue``
  and are used only locally; :func:`to_issue_summary` (the returned form) never copies them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic import create_model as _create_model

from casescout.analysis.prompts import ISSUE_SYSTEM_PROMPT, delimit, neutralize
from casescout.domain.base import FlDistrict
from casescout.domain.courts import get_courts
from casescout.domain.enums import CourtLevel, CourtSystem, ForumProvenance, LawType, UserSide
from casescout.domain.issues import (
    USER_INPUT_MAX_CHARS,
    Forum,
    ForumChoice,
    Issue,
    IssueSummary,
    forum_from_choice,
)
from casescout.domain.vocab import TermId, VocabTerm, get_vocab
from casescout.llm.base import LLMProvider

MAX_SIDE_CHARS = 200
MAX_AREA_TERMS = 8
MAX_LOCAL_QUERIES = 4
MIN_LOCAL_QUERIES = 2
MAX_QUERY_CHARS = 120
MAX_STATUTE_HINTS = 5
MAX_HINT_CHARS = 100
DEFAULT_MAX_TOKENS = 1024

_Query = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=2, max_length=MAX_QUERY_CHARS)
]
_Hint = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_HINT_CHARS)
]


MAX_FEEDBACK_QUERIES = 12


@dataclass(frozen=True, slots=True)
class PlanFeedback:
    """Retry feedback for a re-plan (§7): which self-check criteria failed (fixed ``codes``) and the
    local queries already tried. Nothing else: no case text, names, or user input beyond what the
    planner itself wrote earlier. The planner may widen dates or add persuasive courts; it can never
    enable remote search (that is a constructor-time operator gate, not part of the plan)."""

    failed: Sequence[str]
    queries_tried: Sequence[str] = ()


class ExtractedDateRange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: date
    end: date

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.start > self.end:
            raise ValueError("start must be on or before end")
        return self


def federal_district_ids() -> tuple[str, ...]:
    """Court ids the model may name as a federal district court (FEDERAL + TRIAL in the registry)."""
    return tuple(
        cid
        for cid, c in get_courts().items()
        if c.system is CourtSystem.FEDERAL and c.level is CourtLevel.TRIAL
    )


class ExtractedForum(BaseModel):
    """``Forum`` as the model may write it. The factory narrows ``federal_district`` to an enum of
    real federal district court ids; an unknown id is dropped to ``None`` (never invented).

    The model's forum is a GUESS from the description. It scopes retrieval only: it is never
    ``USER_SELECTED``, so it cannot support a binding status (Step 18b, audit H5). A dropped or
    absent district stays unspecified (``None``); nothing downstream turns it into a circuit."""

    model_config = ConfigDict(extra="forbid")

    system: CourtSystem
    level: CourtLevel
    fl_district: FlDistrict | None = None
    federal_district: str | None = Field(default=None, pattern=r"^[a-z0-9]{2,16}$")

    @model_validator(mode="after")
    def _district_matches_system(self) -> Self:
        if self.federal_district is not None and self.system is not CourtSystem.FEDERAL:
            raise ValueError("federal_district requires system FEDERAL")
        if self.fl_district is not None and self.system is not CourtSystem.FLORIDA:
            raise ValueError("fl_district requires system FLORIDA")
        return self


class IssueExtraction(BaseModel):
    """What the model may say. ``extra="forbid"``: an unexpected field fails validation."""

    model_config = ConfigDict(extra="forbid")

    law_type: LawType
    forum: ExtractedForum
    user_side: UserSide
    area_terms: list[str] = Field(default_factory=list, max_length=MAX_AREA_TERMS)
    local_queries: list[_Query] = Field(
        min_length=MIN_LOCAL_QUERIES,
        max_length=MAX_LOCAL_QUERIES,
        description="Short search phrases used only for local keyword search",
    )
    date_range: ExtractedDateRange | None = None
    statute_hints: list[_Hint] = Field(default_factory=list, max_length=MAX_STATUTE_HINTS)


def build_extraction_schema(
    vocab: Mapping[TermId, VocabTerm],
) -> type[IssueExtraction]:
    """``IssueExtraction`` with ``area_terms`` constrained to an enum of ``vocab`` ids.

    The JSON schema shown to the model lists the allowed ids. Validation is lenient in one way:
    unknown ids are dropped (and duplicates removed) rather than failing the whole output, so a
    hallucinated term can never get through but a single stray one does not waste a retry.
    """
    ids = tuple(vocab)
    if not ids:
        raise ValueError("vocabulary is empty")
    allowed = frozenset(ids)

    def _drop_unknown(cls: type, value: Any) -> Any:
        if not isinstance(value, list):
            return value
        seen: dict[str, None] = {}
        for item in value:
            if isinstance(item, str) and item in allowed:
                seen.setdefault(item)
        return list(seen)[:MAX_AREA_TERMS]

    districts = federal_district_ids()
    known_districts = frozenset(districts)

    def _drop_unknown_district(cls: type, value: Any) -> Any:
        return value if isinstance(value, str) and value in known_districts else None

    district = Literal[districts] if districts else Literal["__none__"]  # type: ignore[valid-type]
    forum_schema = _create_model(
        "ExtractedForum",
        __base__=ExtractedForum,
        __validators__={
            "_drop_unknown_district": field_validator("federal_district", mode="before")(
                classmethod(_drop_unknown_district)
            )
        },
        federal_district=(district | None, None),  # type: ignore[valid-type]
    )

    term = Literal[ids]  # type: ignore[valid-type]
    schema = _create_model(
        "IssueExtraction",
        __base__=IssueExtraction,
        __validators__={
            "_drop_unknown_terms": field_validator("area_terms", mode="before")(
                classmethod(_drop_unknown)
            )
        },
        forum=(forum_schema, ...),
        area_terms=(
            list[term],  # type: ignore[valid-type]
            Field(
                default_factory=list,
                max_length=MAX_AREA_TERMS,
                description="Legal-issue vocabulary ids that clearly fit the matter",
            ),
        ),
    )
    return schema


def _declared_side(side: str | UserSide | None) -> tuple[UserSide | None, str | None]:
    """(enum side declared by the user, free-text side to show the model)."""
    if side is None:
        return None, None
    if isinstance(side, UserSide):
        return side, None
    text = side.strip()
    if not text:
        return None, None
    try:
        return UserSide(text.upper().replace(" ", "_")), None
    except ValueError:
        return None, text


class IssueExtractor:
    """``extract(situation, side)`` -> ``Issue`` using one structured provider call.

    Over-long input raises ``ValueError`` and nothing is silently truncated. The cap applies to the
    raw input AND to its neutralized form (NFKC can expand text, e.g. U+FDFA -> 18 characters), so
    the model never sees more than the cap. ``user_input_echo`` is the user's exact input; the model
    saw a neutralized form of it. A ``side`` that is a ``UserSide`` (or its exact name)
    is the user's declaration and always wins; free-text sides are shown to the model, which maps
    them to a ``UserSide``.

    A ``forum`` (a :class:`ForumChoice`) is the user's own selection and likewise always wins: the
    issue's forum is built from it and marked ``USER_SELECTED``. Without one the model's forum is
    kept for retrieval scope only and marked ``MODEL_INFERRED`` (Step 18b, audit H5).
    """

    def __init__(
        self,
        provider: LLMProvider,
        *,
        vocab: Mapping[TermId, VocabTerm] | None = None,
        max_situation: int = USER_INPUT_MAX_CHARS,
        max_side: int = MAX_SIDE_CHARS,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        if max_situation > USER_INPUT_MAX_CHARS:
            raise ValueError(f"max_situation cannot exceed {USER_INPUT_MAX_CHARS}")
        self._provider = provider
        self._vocab: Mapping[TermId, VocabTerm] = get_vocab() if vocab is None else vocab
        self._schema = build_extraction_schema(self._vocab)
        self._max_situation = max_situation
        self._max_side = max_side
        self._max_tokens = max_tokens

    @property
    def schema(self) -> type[IssueExtraction]:
        return self._schema

    def build_user_message(
        self,
        situation: str,
        side: str | UserSide | None = None,
        feedback: PlanFeedback | None = None,
        forum: ForumChoice | None = None,
    ) -> str:
        declared, free_side = _declared_side(side)
        parts = []
        if forum is not None:
            parts.append(f"<declared_forum>{ForumChoice(forum).value}</declared_forum>")
        if declared is not None:
            parts.append(f"<declared_side>{declared.value}</declared_side>")
        if free_side is not None:
            parts.append(delimit("side", free_side))
        parts.append(delimit("situation", situation))
        if feedback is not None:
            codes = ", ".join(neutralize(c) for c in feedback.failed) or "none"
            parts.append(
                "<retry_feedback>\nThe previous search did not meet these quality checks: "
                f"{codes}.\nUse different local queries, and consider a wider date range or "
                "additional persuasive courts (a broader law_type). Do not repeat queries already "
                "tried.\n</retry_feedback>"
            )
            tried = [q for q in feedback.queries_tried if q.strip()][-MAX_FEEDBACK_QUERIES:]
            if tried:
                parts.append(delimit("queries_tried", "\n".join(f"- {q}" for q in tried)))
        parts.append("Record the facts about the matter above by calling the tool.")
        return "\n".join(parts)

    def extract(
        self,
        situation: str,
        side: str | UserSide | None = None,
        *,
        feedback: PlanFeedback | None = None,
        forum: ForumChoice | None = None,
    ) -> Issue:
        if not situation.strip():
            raise ValueError("situation is empty")
        if len(situation) > self._max_situation or len(neutralize(situation)) > self._max_situation:
            raise ValueError(f"situation exceeds {self._max_situation} characters")
        if isinstance(side, str) and (
            len(side) > self._max_side or len(neutralize(side)) > self._max_side
        ):
            raise ValueError(f"side exceeds {self._max_side} characters")
        declared, _ = _declared_side(side)

        result = self._provider.complete_structured(
            ISSUE_SYSTEM_PROMPT,
            self.build_user_message(situation, side, feedback, forum),
            self._schema,
            max_tokens=self._max_tokens,
        )
        out = result.value
        terms = list(dict.fromkeys(t for t in out.area_terms if t in self._vocab))
        district = out.forum.federal_district
        if forum is not None:
            # The user's selection replaces the model's guess entirely (as a declared side does).
            issue_forum = forum_from_choice(ForumChoice(forum))
            provenance = ForumProvenance.USER_SELECTED
        else:
            issue_forum = Forum(
                system=out.forum.system,
                level=out.forum.level,
                fl_district=out.forum.fl_district,
                # second layer: never carry a court id that is not a real federal district court.
                # An unknown id becomes None = UNSPECIFIED; it is never defaulted to a court
                # (binding no longer assumes the 11th Cir.: Step 18b, audit H5).
                federal_district=district if district in federal_district_ids() else None,
            )
            provenance = ForumProvenance.MODEL_INFERRED
        return Issue(
            law_type=out.law_type,
            forum=issue_forum,
            forum_provenance=provenance,
            user_side=declared if declared is not None else out.user_side,
            area_terms=terms[:MAX_AREA_TERMS],
            local_queries=list(out.local_queries),
            date_range=(out.date_range.start, out.date_range.end) if out.date_range else None,
            statute_hints=list(out.statute_hints),
        )


def to_issue_summary(issue: Issue, situation: str) -> IssueSummary:
    """The returned form: enums, vocabulary ids, and the user's own words only (§8.1).

    ``local_queries`` and ``statute_hints`` (LLM-authored strings) are deliberately not copied.
    """
    return IssueSummary(
        law_type=issue.law_type,
        forum=issue.forum,
        user_side=issue.user_side,
        area_terms=list(issue.area_terms),
        forum_provenance=issue.forum_provenance,
        user_input_echo=situation,
    )
