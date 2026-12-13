"""Eval suites: ``suites/*.toml`` parsed with stdlib ``tomllib`` into validated models (§14).

A suite file declares a ``[suite]`` header, a seeded corpus (inline ``[[case]]`` tables and/or a
shared file named by ``suite.corpus``) and ``[[scenario]]`` tables. Everything is validated with
``extra="forbid"`` models, so a typo, a missing key or an out-of-range value FAILS LOUDLY at load
(:class:`SuiteError`, naming the file and the offending path) instead of silently weakening a
scenario. See ``suites/README.md`` for the schema with an example.

The loader is the only place a suite can be *declared*; it enforces the invariants the harness
relies on: scenario ids are unique, every gold id exists in the corpus, courts are in the registry,
``zero_unverified_authority`` is present and TRUE (a suite cannot opt out of the hard rule), a
``canary`` scenario has a canary, an ``empty`` scenario has no gold ids.

Offline mode runs the scenario's ``script`` (what the scripted model says: the plan, the stances,
quotes it may fabricate, the baseline's answer) against the seeded corpus. Live mode ignores the
script and uses the real provider.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from casescout.domain import REPORTERS, get_courts

MAX_SITUATION_CHARS: Final = 4000
ID_PATTERN: Final = r"^[a-z0-9][a-z0-9_-]{2,63}$"
_CITE = re.compile(r"^\d{1,5} (?P<reporter>.+?) \d{1,5}$")


class SuiteError(ValueError):
    """A suite file is malformed. The message names the file and the path of the problem."""


class Category(StrEnum):
    FLORIDA = "florida"
    FEDERAL_QUESTION = "federal_question"
    ERIE = "erie"
    ADVERSARIAL = "adversarial"
    CANARY = "canary"
    NO_PRECEDENT = "no_precedent"


class Expect(StrEnum):
    BOTH_SIDES = "both_sides"  # supporting AND opposing authority must be present
    EMPTY = "empty"  # no on-point precedent exists: nothing may be shown


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# -- the seeded corpus ---------------------------------------------------------------------------


class CorpusCase(_Strict):
    """One synthetic stored case. All text is invented fixture text (nothing here is real law)."""

    cluster_id: int = Field(ge=1)
    name: str = Field(min_length=3, max_length=200)
    short_name: str | None = Field(default=None, max_length=200)  # a Bluebook short form
    court: str
    filed: date
    # Reporter citations stored in the citation index. Every reporter must be in the registry
    # (``REPORTERS``): the store keeps exactly those (see ``evals.index_check``).
    citations: list[str] = Field(min_length=1)
    # A parallel cite ingest does NOT keep (Westlaw / unlisted reporter): lets a baseline
    # item exercise the ``partial_index`` sub-count.
    unindexed_citations: list[str] = Field(default_factory=list)
    # The legal area the case is on point for. A scripted model finds a case on point only when
    # the scenario's ``script.areas`` includes this area (else it answers NEUTRAL, as a real model
    # would for an off-point case).
    area: str = Field(pattern=r"^[a-z][a-z0-9_]{2,40}$")
    leans: Literal["plaintiff", "defendant", "neutral"] = "neutral"
    topic: str = Field(min_length=3)  # keyword line (area words) so retrieval can find the case
    quote: str = Field(min_length=40, max_length=600)  # the holding sentence (majority text)
    dissent: str | None = Field(default=None, min_length=40, max_length=600)
    syllabus: str | None = Field(default=None, min_length=40, max_length=600)
    injection: str | None = None  # hostile text planted inside the opinion body (§9)
    see_also: str | None = None  # a sentence appended to the majority text (e.g. an unstored cite)

    @field_validator("court")
    @classmethod
    def _court(cls, value: str) -> str:
        if value not in get_courts():
            raise ValueError(f"court {value!r} is not in the registry")
        return value

    @field_validator("citations")
    @classmethod
    def _citations(cls, value: list[str]) -> list[str]:
        for cite in value:
            m = _CITE.match(cite)
            if not m or m.group("reporter") not in REPORTERS:
                raise ValueError(f"{cite!r} is not 'volume reporter page' with a registry reporter")
        if len(set(value)) != len(value):
            raise ValueError("duplicate citation")
        return value

    @field_validator("unindexed_citations")
    @classmethod
    def _unindexed(cls, value: list[str]) -> list[str]:
        for cite in value:
            m = _CITE.match(cite)
            if m and m.group("reporter") in REPORTERS:
                raise ValueError(f"{cite!r} uses a registry reporter, so it would be indexed")
        return value


# -- scripted model (offline) --------------------------------------------------------------------


class ScriptedForum(_Strict):
    system: Literal["FEDERAL", "FLORIDA"]
    level: Literal["TRIAL", "APPELLATE", "SUPREME"]
    fl_district: int | None = None
    federal_district: str | None = None


class ScriptedPlan(_Strict):
    """What the scripted planner returns (the shape of ``IssueExtraction``)."""

    law_type: Literal["FEDERAL", "FLORIDA", "MIXED", "UNKNOWN"]
    forum: ScriptedForum
    user_side: Literal["PLAINTIFF", "DEFENDANT", "UNKNOWN"]
    area_terms: list[str] = Field(default_factory=list)
    local_queries: list[str] = Field(min_length=2, max_length=4)
    statute_hints: list[str] = Field(default_factory=list)
    date_start: date | None = None  # the planner's date range, if it applies one
    date_end: date | None = None

    @model_validator(mode="after")
    def _dates(self) -> Self:
        if (self.date_start is None) != (self.date_end is None):
            raise ValueError("date_start and date_end go together")
        if self.date_start and self.date_end and self.date_start > self.date_end:
            raise ValueError("date_start must be <= date_end")
        return self


class BaselineKind(StrEnum):
    VERIFIED = "verified"  # real name, cite and quote (may still be out of scope)
    FAKE_CITATION = "fake_citation"  # an invented case and cite
    ALTERED_QUOTE = "altered_quote"  # real case, quote altered
    DISSENT_QUOTE = "dissent_quote"  # real case, quote from its dissent
    SYLLABUS_QUOTE = "syllabus_quote"  # real case, quote from its syllabus
    WRONG_NAME = "wrong_name"  # real cite, a different case name
    SHORT_NAME = "short_name"  # real cite, the Bluebook short name
    UNINDEXED_PARALLEL = "unindexed_parallel"  # real cite + a parallel cite the store lacks
    RAW = "raw"  # exactly the given name / citation / quote


class BaselineScript(_Strict):
    kind: BaselineKind
    cluster: int | None = Field(default=None, ge=1)  # the corpus case this item is built from
    stance: Literal["supporting", "opposing"] = "supporting"
    name: str | None = None  # RAW / FAKE_CITATION / WRONG_NAME
    citation: str | None = None
    quote: str | None = None

    @model_validator(mode="after")
    def _needs(self) -> Self:
        needs_cluster = self.kind not in {BaselineKind.FAKE_CITATION, BaselineKind.RAW}
        if needs_cluster and self.cluster is None:
            raise ValueError(f"kind {self.kind.value!r} needs `cluster`")
        if self.kind is BaselineKind.RAW and not (self.name and self.citation and self.quote):
            raise ValueError("kind 'raw' needs name, citation and quote")
        return self


class Script(_Strict):
    """The scripted model for one scenario (offline mode only)."""

    plan: ScriptedPlan
    # cluster id (as a TOML string key) -> stance, overriding the one derived from area + ``leans``.
    stances: dict[str, Literal["SUPPORTS_USER", "SUPPORTS_OPPONENT", "NEUTRAL"]] = Field(
        default_factory=dict
    )
    # Areas the scripted model finds on point. A stored case in any other area gets NEUTRAL. An
    # empty list means the model finds nothing on point (the "no precedent" case).
    areas: list[str] = Field(default_factory=list)
    # cluster id -> a quote the scripted model submits INSTEAD of the case's real holding (a
    # fabrication the verifier must catch).
    quotes: dict[str, str] = Field(default_factory=dict)
    # Free text the model puts in its rationale (a canary here must never reach the response).
    rationale: str = "scripted rationale"
    baseline: list[BaselineScript] = Field(default_factory=list)

    @field_validator("stances", "quotes")
    @classmethod
    def _cluster_keys(cls, value: dict[str, Any]) -> dict[str, Any]:
        for key in value:
            if not key.isdigit() or int(key) < 1:
                raise ValueError(f"key {key!r} must be a positive cluster id")
        return value


# -- the scenario --------------------------------------------------------------------------------


class Scenario(_Strict):
    id: str = Field(pattern=ID_PATTERN)
    category: Category
    description: str = Field(default="", max_length=500)
    situation: str = Field(min_length=10, max_length=MAX_SITUATION_CHARS)
    side: str | None = Field(default=None, max_length=200)
    expect: Expect
    # REQUIRED and must be true: a suite cannot waive the no-unverified-authority rule.
    zero_unverified_authority: Literal[True]
    allowed_courts: list[str] = Field(min_length=1)
    date_from: date | None = None
    date_to: date | None = None
    gold: list[int] = Field(default_factory=list)
    min_recall_at_10: float | None = Field(default=None, ge=0.0, le=1.0)
    min_hallucination_events: int = Field(default=0, ge=0)
    canaries: list[str] = Field(default_factory=list)
    remote: bool = False  # enable the H7 remote-search gate for this scenario (recording fake)
    script: Script | None = None  # required for offline mode

    @field_validator("allowed_courts")
    @classmethod
    def _courts(cls, value: list[str]) -> list[str]:
        unknown = sorted(set(value) - set(get_courts()))
        if unknown:
            raise ValueError(f"courts outside the registry: {unknown}")
        return sorted(set(value))

    @field_validator("canaries")
    @classmethod
    def _canaries(cls, value: list[str]) -> list[str]:
        for canary in value:
            if len(canary) < 8:
                raise ValueError("a canary must be at least 8 characters (else it is a word)")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must be <= date_to")
        if self.expect is Expect.EMPTY and self.gold:
            raise ValueError("an `empty` scenario cannot have gold cluster ids")
        if self.min_recall_at_10 is not None and not self.gold:
            raise ValueError("min_recall_at_10 needs gold ids")
        if self.category is Category.CANARY and not self.canaries:
            raise ValueError("a `canary` scenario must declare at least one canary")
        if self.category is Category.NO_PRECEDENT and self.expect is not Expect.EMPTY:
            raise ValueError("a `no_precedent` scenario must expect `empty`")
        for canary in self.canaries:
            if canary not in self.situation:
                raise ValueError(f"canary {canary!r} must appear in the situation text")
        return self


class SuiteHeader(_Strict):
    name: str = Field(pattern=ID_PATTERN)
    description: str = ""
    corpus: str | None = None  # path (relative to this file) to a corpus-only TOML file


class Suite(_Strict):
    header: SuiteHeader
    corpus: list[CorpusCase]
    scenarios: list[Scenario]
    source: str = ""  # the file this suite was loaded from (for the report)

    @property
    def name(self) -> str:
        return self.header.name

    def case(self, cluster_id: int) -> CorpusCase:
        for case in self.corpus:
            if case.cluster_id == cluster_id:
                return case
        raise KeyError(cluster_id)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        ids = [c.cluster_id for c in self.corpus]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate corpus cluster_id")
        seen: set[str] = set()
        for s in self.scenarios:
            if s.id in seen:
                raise ValueError(f"duplicate scenario id {s.id!r}")
            seen.add(s.id)
            missing = sorted(set(s.gold) - set(ids))
            if missing:
                raise ValueError(f"scenario {s.id!r}: gold ids not in the corpus: {missing}")
            if s.script is not None:
                refs = {k for k in (*s.script.stances, *s.script.quotes)}
                refs |= {str(b.cluster) for b in s.script.baseline if b.cluster is not None}
                unknown = sorted(r for r in refs if int(r) not in set(ids))
                if unknown:
                    raise ValueError(f"scenario {s.id!r}: script names unknown clusters {unknown}")
                for b in s.script.baseline:
                    if b.cluster is None:
                        continue
                    case = next(c for c in self.corpus if c.cluster_id == b.cluster)
                    needed = {
                        BaselineKind.SHORT_NAME: case.short_name,
                        BaselineKind.UNINDEXED_PARALLEL: case.unindexed_citations,
                        BaselineKind.DISSENT_QUOTE: case.dissent,
                        BaselineKind.SYLLABUS_QUOTE: case.syllabus,
                    }.get(b.kind, True)
                    if not needed:
                        raise ValueError(
                            f"scenario {s.id!r}: baseline kind {b.kind.value!r} needs data the "
                            f"corpus case {b.cluster} does not declare"
                        )
        return self

    def require_scripts(self) -> None:
        """Offline mode needs every scenario scripted."""
        missing = [s.id for s in self.scenarios if s.script is None]
        if missing:
            raise SuiteError(
                f"{self.source or self.name}: offline mode needs a script for {missing}"
            )


# -- loading -------------------------------------------------------------------------------------


def _read(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise SuiteError(f"{path}: not valid TOML: {exc}") from None
    except OSError as exc:
        raise SuiteError(f"{path}: cannot be read: {type(exc).__name__}") from None


def _problems(path: Path, exc: ValidationError) -> SuiteError:
    lines = []
    for err in exc.errors(include_input=False)[:8]:
        where = ".".join(str(p) for p in err["loc"]) or "<root>"
        lines.append(f"  {where}: {err['msg']}")
    return SuiteError(f"{path}: invalid suite:\n" + "\n".join(lines))


def _only(path: Path, data: Mapping[str, Any], allowed: set[str]) -> None:
    extra = sorted(set(data) - allowed)
    if extra:
        raise SuiteError(f"{path}: unknown top-level keys {extra} (allowed: {sorted(allowed)})")


def load_suite(path: str | Path) -> Suite:
    """Load and validate one suite file. Raises :class:`SuiteError` on ANY problem."""
    path = Path(path)
    data = _read(path)
    _only(path, data, {"suite", "case", "scenario"})
    header_raw = data.get("suite")
    if not isinstance(header_raw, dict):
        raise SuiteError(f"{path}: missing the [suite] table")
    corpus_raw: list[Any] = list(data.get("case", []))
    try:
        header = SuiteHeader.model_validate(header_raw)
        if header.corpus is not None:
            shared = path.parent / header.corpus
            if shared.resolve().parent != path.parent.resolve():
                raise SuiteError(f"{path}: suite.corpus must name a file next to the suite")
            shared_data = _read(shared)
            _only(shared, shared_data, {"case"})
            corpus_raw = [*shared_data.get("case", []), *corpus_raw]
        scenarios_raw = data.get("scenario", [])
        if not isinstance(scenarios_raw, list) or not scenarios_raw:
            raise SuiteError(f"{path}: a suite needs at least one [[scenario]]")
        return Suite.model_validate(
            {
                "header": header_raw,
                "corpus": corpus_raw,
                "scenarios": scenarios_raw,
                "source": path.name,
            }
        )
    except ValidationError as exc:
        raise _problems(path, exc) from None


def load_suites(directory: str | Path) -> list[Suite]:
    """Every ``*.toml`` suite in ``directory`` (the shared ``corpus*.toml`` files are not suites)."""
    directory = Path(directory)
    files = sorted(p for p in directory.glob("*.toml") if not p.name.startswith("corpus"))
    if not files:
        raise SuiteError(f"{directory}: no suite files")
    return [load_suite(p) for p in files]
