"""Schema tests for the core domain models (Step 4). No network, no I/O."""

from __future__ import annotations

import types
import typing
from datetime import date, datetime
from enum import StrEnum

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from casescout.domain import (
    DISCLAIMER,
    GOOD_LAW_CAUTION,
    NOTICE_TEMPLATES,
    BasisCode,
    BindingAssessment,
    BindingStatus,
    Case,
    Chunk,
    Citation,
    CitationKey,
    CitationStatus,
    CitedStatuteRef,
    ConditionCode,
    CourtEntry,
    CourtInfo,
    CourtLevel,
    CourtSystem,
    FederalStatute,
    Forum,
    GoodLawSignal,
    GoodLawStatus,
    Issue,
    IssueSummary,
    LawType,
    ModelAssessment,
    NoticeCode,
    Opinion,
    PrecedentialStatus,
    RankedCase,
    ResearchResponse,
    ScoreComponent,
    SourceSpan,
    Span,
    Stance,
    StanceResult,
    Statute,
    UserSide,
    VerifiedExcerpt,
    WritingRole,
    cluster_url,
    get_courts,
    get_vocab,
)
from casescout.domain.templates import STANCE_TEMPLATES, STATUS_TEMPLATES, excerpt_label

NOW = datetime(2026, 1, 2, 3, 4, 5)

REQ = "req_" + "0" * 32


def roundtrip(model: BaseModel) -> BaseModel:
    """dump -> validate (python mode and JSON mode) must reproduce an equal model."""
    cls = type(model)
    assert cls.model_validate(model.model_dump()) == model
    assert cls.model_validate_json(model.model_dump_json()) == model
    return model


def make_span() -> SourceSpan:
    return SourceSpan(cluster_id=10, opinion_id=20, start=5, end=45, text="x" * 40)


def make_case(**over) -> Case:
    data = {
        "cluster_id": 12345,
        "case_name": "Doe v. Roe",
        "citations": [Citation(volume="123", reporter="So. 3d", page="456")],
        "court_id": "fla",
        "date_filed": date(2020, 5, 6),
        "precedential_status": PrecedentialStatus.PUBLISHED,
        "cite_count": 7,
        "fl_district": None,
        "opinion_ids": [1, 2],
        "fetched_at": NOW,
    }
    data.update(over)
    return Case(**data)


def make_forum() -> Forum:
    return Forum(system=CourtSystem.FLORIDA, level=CourtLevel.TRIAL, fl_district=3)


def make_summary() -> IssueSummary:
    return IssueSummary(
        law_type=LawType.FLORIDA,
        forum=make_forum(),
        user_side=UserSide.PLAINTIFF,
        area_terms=["negligence"],
        user_input_echo="slip and fall at a store",
    )


def make_ranked() -> RankedCase:
    return RankedCase(
        case=make_case(),
        excerpt=VerifiedExcerpt(
            span=make_span(),
            label=excerpt_label(plurality=False, framing=[], has_nested=False),
        ),
        assessment=ModelAssessment(
            stance=Stance.SUPPORTS_USER,
            relevance=0.9,
            note=STANCE_TEMPLATES[Stance.SUPPORTS_USER],
        ),
        binding=BindingAssessment(
            status=BindingStatus.BINDING,
            basis=BasisCode.SAME_SYSTEM_SUPREME_COURT,
            conditions=[ConditionCode.SUBJECT_TO_SCOTUS],
        ),
        good_law=GoodLawSignal(status=GoodLawStatus.UNKNOWN),
        score=0.42,
        score_breakdown={ScoreComponent.RELEVANCE: 0.7, ScoreComponent.AUTHORITY: 1.0},
        authority_note=STATUS_TEMPLATES[BindingStatus.BINDING],
    )


# --- enums -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("enum", "members"),
    [
        (CourtSystem, {"FEDERAL", "FLORIDA"}),
        (CourtLevel, {"SUPREME", "APPELLATE", "TRIAL"}),
        (
            CitationStatus,
            {"VERIFIED_LOCAL", "VERIFIED_LOOKUP", "AMBIGUOUS", "NOT_FOUND", "UNCHECKED"},
        ),
        (LawType, {"FEDERAL", "FLORIDA", "MIXED", "UNKNOWN"}),
        (Stance, {"SUPPORTS_USER", "SUPPORTS_OPPONENT", "NEUTRAL"}),
        (
            PrecedentialStatus,
            {
                "Published",
                "Unpublished",
                "Errata",
                "Separate",
                "In-chambers",
                "Relating-to",
                "Unknown",
            },
        ),
        (ScoreComponent, {"relevance", "authority", "caution", "framing", "cite_boost", "rrf"}),
        (
            BindingStatus,
            {"BINDING", "PRESUMPTIVELY_FOLLOWED", "PERSUASIVE", "UNDETERMINED"},
        ),
        (
            GoodLawStatus,
            {"NO_NEGATIVE_SIGNAL_FOUND", "POSSIBLE_NEGATIVE_TREATMENT", "UNKNOWN"},
        ),
    ],
)
def test_enum_members_match_architecture(enum, members):
    assert issubclass(enum, StrEnum)
    assert {m.value for m in enum} == members


def test_good_law_has_no_good_law_member():
    assert not any("GOOD" in m.name for m in GoodLawStatus)


def test_code_enums_are_nonempty_strenums():
    for enum in (BasisCode, ConditionCode, UserSide):
        assert issubclass(enum, StrEnum)
        assert len(enum) >= 4
        assert all(m.value == m.name for m in enum)


def test_enum_field_rejects_unknown_value():
    with pytest.raises(ValidationError):
        Forum(system="MARS", level="TRIAL")


# --- courts / citations ------------------------------------------------------------------------


def test_court_info_is_court_entry_and_registry_unchanged():
    assert CourtEntry is CourtInfo
    courts = get_courts()
    assert courts["fla"].system == "FLORIDA"
    assert courts["fla"].system is CourtSystem.FLORIDA
    assert courts["ca5"].filed_before == date(1981, 10, 1)
    assert all(isinstance(c, CourtInfo) for c in courts.values())
    roundtrip(courts["fla"])


def test_court_info_forbids_unknown_fields():
    base = get_courts()["ca5"].model_dump()
    with pytest.raises(ValidationError):
        CourtInfo.model_validate({**base, "filed_befor": "1981-10-01"})  # typo must be loud


def test_citation_and_key_forbid_unknown_fields():
    with pytest.raises(ValidationError):
        CitationKey.model_validate({"volume": "1", "reporter": "So.", "page": "1", "pin": "3"})
    with pytest.raises(ValidationError):
        Citation.model_validate({"volume": "1", "reporter": "So.", "page": "1", "cluster_idd": 3})


def test_court_info_is_frozen():
    with pytest.raises(ValidationError):
        get_courts()["fla"].name = "x"


def test_citation_roundtrip_and_key():
    c = Citation(volume="123", reporter="So. 3d", page="456", cluster_id=9)
    assert c.status is CitationStatus.UNCHECKED
    roundtrip(c)
    assert c.key == CitationKey(volume="123", reporter="So. 3d", page="456")
    assert type(c.key) is CitationKey
    assert str(c) == "123 So. 3d 456"
    assert isinstance(c, CitationKey)


def test_citation_reuses_key_validation_and_is_frozen():
    with pytest.raises(ValidationError):
        Citation(volume="12x", reporter="So. 3d", page="1")
    with pytest.raises(ValidationError):
        Citation(volume="1", reporter="Made Up Rptr.", page="1")
    with pytest.raises(ValidationError):
        Citation(volume="1", reporter="So.", page="1", cluster_id=0)
    with pytest.raises(ValidationError):
        Citation(volume="1", reporter="So.", page="1", status="MAYBE")
    c = Citation(volume="1", reporter="So.", page="1")
    with pytest.raises(ValidationError):
        c.page = "2"


# --- spans -------------------------------------------------------------------------------------


def test_span_roundtrip_frozen_and_bounds():
    s = Span(char_start=0, char_end=0)  # empty span is allowed
    roundtrip(s)
    roundtrip(Span(char_start=3, char_end=9))
    with pytest.raises(ValidationError):
        s.char_end = 5
    with pytest.raises(ValidationError):
        Span(char_start=5, char_end=4)
    with pytest.raises(ValidationError):
        Span(char_start=-1, char_end=4)


def test_source_span_roundtrip_and_validation():
    s = roundtrip(make_span())
    assert s.cluster_id == 10
    with pytest.raises(ValidationError, match="start must be <= end"):
        SourceSpan(cluster_id=1, opinion_id=1, start=9, end=3, text="x")
    with pytest.raises(ValidationError):
        SourceSpan(cluster_id=0, opinion_id=1, start=0, end=3, text="xyz")
    with pytest.raises(ValidationError):
        s.text = "other"


def test_source_span_text_length_must_match_offsets():
    ok = SourceSpan(cluster_id=1, opinion_id=1, start=2, end=5, text="abc")
    assert ok.text == "abc"
    with pytest.raises(ValidationError, match=r"len\(text\)"):
        SourceSpan(cluster_id=1, opinion_id=1, start=2, end=5, text="ab")
    with pytest.raises(ValidationError, match=r"len\(text\)"):
        SourceSpan(cluster_id=1, opinion_id=1, start=2, end=5, text="abcd")
    with pytest.raises(ValidationError, match=r"len\(text\)"):
        SourceSpan(cluster_id=1, opinion_id=1, start=0, end=0, text="x")


# --- case / opinion / chunk --------------------------------------------------------------------


def test_case_roundtrip_and_url():
    case = roundtrip(make_case())
    assert case.url == "https://www.courtlistener.com/opinion/12345/"
    assert case.url == cluster_url(12345)
    assert case.model_dump()["url"] == case.url
    assert Case.model_validate_json(case.model_dump_json()).url == case.url


def test_case_url_is_derived_and_cannot_be_overridden():
    data = make_case().model_dump()
    data.pop("url")
    assert Case.model_validate(data).url == "https://www.courtlistener.com/opinion/12345/"
    assert Case.model_validate({**data, "url": cluster_url(12345)}).cluster_id == 12345
    with pytest.raises(ValidationError, match="url is derived"):
        Case.model_validate({**data, "url": "https://evil.example/x"})
    with pytest.raises(ValidationError, match="url is derived"):  # another case's real URL
        Case.model_validate({**data, "url": cluster_url(999)})
    with pytest.raises(ValidationError):  # bad cluster_id still reports on the field
        Case.model_validate({**data, "cluster_id": "abc", "url": "x"})


@pytest.mark.parametrize(
    "over",
    [
        {"cite_count": -1},
        {"fl_district": 7},
        {"fl_district": 0},
        {"cluster_id": 0},
        {"opinion_ids": [0]},
        {"date_filed": "not a date"},
        {"precedential_status": "Pubished"},
        {"precedential_status": "published"},
        {"court_id": "FLA"},
        {"court_id": "f"},
        {"court_id": "fla app"},
        {"court_id": "a" * 21},
        {"court_id": ""},
    ],
)
def test_case_rejects_bad_values(over):
    with pytest.raises(ValidationError):
        make_case(**over)


@pytest.mark.parametrize("district", [1, 6])
def test_case_accepts_district_bounds(district):
    assert make_case(fl_district=district).fl_district == district


def test_case_rejects_typo_fields_instead_of_dropping_them():
    data = make_case().model_dump()
    del data["fl_district"]
    with pytest.raises(ValidationError, match="fl_distict"):
        Case.model_validate({**data, "fl_distict": 3})  # would silently be None if ignored
    with pytest.raises(ValidationError):
        Case.model_validate({**data, "holding": "x"})


def test_case_accepts_courtlistener_precedential_values():
    for value in ("Published", "Unpublished", "In-chambers", "Relating-to", "Unknown"):
        assert make_case(precedential_status=value).precedential_status == value
    assert make_case().precedential_status is PrecedentialStatus.PUBLISHED


def test_other_schemas_forbid_unknown_fields():
    with pytest.raises(ValidationError):
        Span.model_validate({"char_start": 0, "char_end": 1, "extra": 1})


def test_opinion_roundtrip_and_validation():
    op = Opinion(
        opinion_id=2,
        cluster_id=1,
        type="020lead",
        text="a" * 100,
        attributable_spans=[Span(char_start=0, char_end=100)],
    )
    roundtrip(op)
    roundtrip(op.model_copy(update={"type": "unrecognized"}))
    with pytest.raises(ValidationError):
        op.model_validate({**op.model_dump(), "type": "dissent!"})
    with pytest.raises(ValidationError):
        Opinion.model_validate({**op.model_dump(), "type": "Lead Opinion"})
    with pytest.raises(ValidationError):
        Opinion.model_validate(
            {**op.model_dump(), "attributable_spans": [{"char_start": 0, "char_end": 101}]}
        )


def test_opinion_type_rejects_unicode_digits():
    base = {"opinion_id": 2, "cluster_id": 1, "text": "t"}
    assert Opinion(**base, type="010combined").type == "010combined"
    with pytest.raises(ValidationError):
        Opinion(**base, type="\u0660\u0661\u0660combined")  # Arabic-Indic digits


def test_chunk_roundtrip_and_validation():
    chunk = roundtrip(
        Chunk(
            chunk_id="77:3",
            opinion_id=77,
            cluster_id=5,
            text="hello",
            char_start=10,
            char_end=15,
            attributable=True,
        )
    )
    base = chunk.model_dump()
    for bad in (
        "77",
        "77:",
        ":3",
        "77:x",
        "a:3",
        "77:3:4",
        " 77:3",
        "77:3\n",
        "\u0667\u0667:3",
        "77:\u0663",
    ):
        with pytest.raises(ValidationError):
            Chunk.model_validate({**base, "chunk_id": bad})
    with pytest.raises(ValidationError):  # prefix must be this opinion
        Chunk.model_validate({**base, "chunk_id": "78:3"})
    with pytest.raises(ValidationError, match="char_start must be <= char_end"):
        Chunk.model_validate({**base, "char_start": 16})
    with pytest.raises(ValidationError):
        Chunk.model_validate({**base, "char_start": -1})


def test_chunk_id_longer_prefix_does_not_match_shorter_opinion_id():
    data = {
        "chunk_id": "12:0",
        "opinion_id": 1,
        "cluster_id": 1,
        "text": "",
        "char_start": 0,
        "char_end": 0,
        "attributable": False,
    }
    with pytest.raises(ValidationError, match="chunk_id prefix"):
        Chunk.model_validate(data)
    with pytest.raises(ValidationError, match="chunk_id prefix"):
        Chunk.model_validate({**data, "chunk_id": "01:0"})
    assert Chunk.model_validate({**data, "chunk_id": "1:0"}).chunk_id == "1:0"


def test_chunk_text_length_must_match_offsets():
    data = {
        "chunk_id": "7:0",
        "opinion_id": 7,
        "cluster_id": 1,
        "text": "hello",
        "char_start": 10,
        "char_end": 15,
        "attributable": True,
    }
    assert Chunk.model_validate(data).text == "hello"
    with pytest.raises(ValidationError, match=r"len\(text\)"):
        Chunk.model_validate({**data, "char_end": 16})
    with pytest.raises(ValidationError, match=r"len\(text\)"):
        Chunk.model_validate({**data, "text": "hell"})


# --- statutes ----------------------------------------------------------------------------------


def make_federal() -> FederalStatute:
    return FederalStatute(
        title=42,
        section="1983",
        heading="Civil action for deprivation of rights",
        text="Every person who...",
        source_url="https://www.govinfo.gov/x",
        retrieved_at=NOW,
    )


def make_ref(**over) -> CitedStatuteRef:
    data = {
        "jurisdiction": CourtSystem.FLORIDA,
        "citation_text": "Fla. Stat. § 768.81",
        "source": make_span(),
    }
    data.update(over)
    return CitedStatuteRef(**data)


def test_statute_variants_roundtrip():
    roundtrip(make_federal())
    ref = roundtrip(make_ref())
    assert ref.text_retrieved is False
    roundtrip(make_ref(jurisdiction=CourtSystem.FEDERAL))


def test_statute_union_parses_both_variants_from_dict():
    adapter = TypeAdapter(Statute)
    fed = adapter.validate_python(make_federal().model_dump())
    ref = adapter.validate_python(make_ref().model_dump())
    assert isinstance(fed, FederalStatute)
    assert isinstance(ref, CitedStatuteRef)
    assert isinstance(adapter.validate_json(make_ref().model_dump_json()), CitedStatuteRef)
    assert isinstance(adapter.validate_json(make_federal().model_dump_json()), FederalStatute)


def test_statute_union_rejects_unknown_or_missing_kind():
    adapter = TypeAdapter(Statute)
    with pytest.raises(ValidationError):
        adapter.validate_python({**make_federal().model_dump(), "kind": "state"})
    data = make_federal().model_dump()
    del data["kind"]
    with pytest.raises(ValidationError):  # tag is required in the union
        adapter.validate_python(data)


def test_statute_union_rejects_cross_variant_fields():
    adapter = TypeAdapter(Statute)
    with pytest.raises(ValidationError):
        adapter.validate_python({**make_ref().model_dump(), "kind": "federal"})


@pytest.mark.parametrize("title", [0, 55, 99, -1])
def test_federal_statute_title_bounds(title):
    with pytest.raises(ValidationError):
        FederalStatute(**{**make_federal().model_dump(), "title": title})


@pytest.mark.parametrize("title", [1, 54])
def test_federal_statute_title_accepts_bounds(title):
    assert FederalStatute(**{**make_federal().model_dump(), "title": title}).title == title


def test_federal_statute_rejects_empty_section():
    with pytest.raises(ValidationError):
        FederalStatute(**{**make_federal().model_dump(), "section": ""})


def test_cited_ref_text_retrieved_must_be_false():
    with pytest.raises(ValidationError):
        make_ref(text_retrieved=True)
    with pytest.raises(ValidationError):
        CitedStatuteRef.model_validate({**make_ref().model_dump(), "text_retrieved": True})


def test_cited_ref_requires_source_and_known_jurisdiction():
    with pytest.raises(ValidationError):
        CitedStatuteRef(jurisdiction=CourtSystem.FLORIDA, citation_text="Fla. Stat. § 1")
    with pytest.raises(ValidationError):
        make_ref(jurisdiction="GEORGIA")
    with pytest.raises(ValidationError):
        make_ref(citation_text="")


# --- forum / issue -----------------------------------------------------------------------------


def test_forum_roundtrip_frozen_and_validation():
    f = roundtrip(
        Forum(system=CourtSystem.FEDERAL, level=CourtLevel.TRIAL, federal_district="flsd")
    )
    assert f.fl_district is None
    roundtrip(make_forum())
    with pytest.raises(ValidationError):
        f.level = CourtLevel.SUPREME
    for bad in (0, 7):
        with pytest.raises(ValidationError):
            Forum(system=CourtSystem.FLORIDA, level=CourtLevel.TRIAL, fl_district=bad)
    for bad_fd in ("FLSD", "x", "flsd; drop", ""):
        with pytest.raises(ValidationError):
            Forum(system=CourtSystem.FEDERAL, level=CourtLevel.TRIAL, federal_district=bad_fd)


def test_forum_districts_must_match_system():
    with pytest.raises(ValidationError, match="federal_district requires"):
        Forum(system=CourtSystem.FLORIDA, level=CourtLevel.TRIAL, federal_district="flsd")
    with pytest.raises(ValidationError, match="fl_district requires"):
        Forum(system=CourtSystem.FEDERAL, level=CourtLevel.TRIAL, fl_district=3)
    assert Forum(system=CourtSystem.FLORIDA, level=CourtLevel.APPELLATE, fl_district=6)
    assert Forum(system=CourtSystem.FEDERAL, level=CourtLevel.TRIAL, federal_district="flmd")
    assert Forum(system=CourtSystem.FEDERAL, level=CourtLevel.APPELLATE).federal_district is None


def test_user_input_echo_is_capped():
    base = make_summary().model_dump()
    assert IssueSummary.model_validate({**base, "user_input_echo": "x" * 4000})
    with pytest.raises(ValidationError):
        IssueSummary.model_validate({**base, "user_input_echo": "x" * 4001})


def test_issue_roundtrip_and_validation():
    issue = roundtrip(
        Issue(
            law_type=LawType.MIXED,
            forum=make_forum(),
            user_side=UserSide.DEFENDANT,
            area_terms=["negligence", "premises_liability"],
            local_queries=["slip and fall duty to warn"],
            date_range=(date(2000, 1, 1), date(2020, 1, 1)),
            statute_hints=["Fla. Stat. 768.81"],
        )
    )
    assert issue.date_range == (date(2000, 1, 1), date(2020, 1, 1))
    roundtrip(Issue(law_type=LawType.UNKNOWN, forum=make_forum(), user_side=UserSide.OTHER))
    base = issue.model_dump()
    with pytest.raises(ValidationError):
        Issue.model_validate({**base, "date_range": (date(2021, 1, 1), date(2020, 1, 1))})
    with pytest.raises(ValidationError):
        Issue.model_validate({**base, "user_side": "JUDGE"})


@pytest.mark.parametrize("term", ["Not A Term", "has space", "UPPER", "1abc", "", "a" * 65, "x;y"])
def test_area_terms_must_look_like_term_ids(term):
    with pytest.raises(ValidationError):
        IssueSummary(
            law_type=LawType.FLORIDA,
            forum=make_forum(),
            user_side=UserSide.PLAINTIFF,
            area_terms=[term],
            user_input_echo="x",
        )


def test_packaged_vocab_ids_are_valid_area_terms():
    ids = list(get_vocab())
    assert ids
    summary = IssueSummary(
        law_type=LawType.FLORIDA,
        forum=make_forum(),
        user_side=UserSide.PLAINTIFF,
        area_terms=ids,
        user_input_echo="x",
    )
    assert summary.area_terms == ids


def _str_field_paths(model: type[BaseModel], prefix: str = "") -> set[str]:
    """Paths of every field in ``model`` (recursively) that can hold an arbitrary string."""
    found: set[str] = set()
    for name, info in model.model_fields.items():
        path = f"{prefix}{name}"
        stack = [info.annotation]
        while stack:
            ann = stack.pop()
            origin = typing.get_origin(ann)
            if origin is typing.Annotated:
                stack.append(typing.get_args(ann)[0])
            elif origin in (typing.Union, types.UnionType, list, tuple, dict):
                stack.extend(typing.get_args(ann))
            elif ann is str:
                # TermId-constrained / pattern-constrained strings are not free text.
                if not any(
                    getattr(m, "pattern", None) for m in info.metadata
                ) and not _annotated_pattern(info.annotation):
                    found.add(path)
            elif isinstance(ann, type) and issubclass(ann, BaseModel):
                found |= _str_field_paths(ann, f"{path}.")
    return found


def _annotated_pattern(annotation) -> bool:
    stack = [annotation]
    while stack:
        ann = stack.pop()
        if typing.get_origin(ann) is typing.Annotated:
            base, *meta = typing.get_args(ann)
            if any(getattr(m, "pattern", None) for m in meta):
                return True
            stack.append(base)
        else:
            stack.extend(typing.get_args(ann))
    return False


def test_issue_summary_has_no_free_text_field_except_user_echo():
    assert _str_field_paths(IssueSummary) == {"user_input_echo"}
    assert set(IssueSummary.model_fields) == {
        "law_type",
        "forum",
        "user_side",
        "area_terms",
        "forum_provenance",
        "user_input_echo",
    }


def test_issue_summary_is_subset_of_issue_and_rejects_extra_text():
    assert set(IssueSummary.model_fields) - {"user_input_echo"} <= set(Issue.model_fields)
    s = make_summary()
    roundtrip(s)
    with pytest.raises(ValidationError):
        IssueSummary.model_validate({**s.model_dump(), "llm_summary": "The user wants..."})


# --- stance / binding / good law / ranked ------------------------------------------------------


def test_stance_result_roundtrip_and_ranges():
    r = roundtrip(
        StanceResult(
            cluster_id=1,
            stance=Stance.NEUTRAL,
            relevance=0.0,
            passage=None,
            rationale="internal",
            confidence=1.0,
        )
    )
    roundtrip(r.model_copy(update={"passage": make_span(), "stance": Stance.SUPPORTS_OPPONENT}))
    assert r.writing_role is WritingRole.COURT and r.framing == []
    base = r.model_dump()
    for field in ("relevance", "confidence"):
        for bad in (1.5, -0.01, float("nan")):
            with pytest.raises(ValidationError):
                StanceResult.model_validate({**base, field: bad})
    with pytest.raises(ValidationError):
        StanceResult.model_validate({**base, "stance": "MAYBE"})


def test_binding_assessment_roundtrip_and_validation():
    b = roundtrip(
        BindingAssessment(
            status=BindingStatus.UNDETERMINED,
            basis=BasisCode.INSUFFICIENT_INPUT,
            conditions=[
                ConditionCode.INTER_DISTRICT_CONFLICT_UNCHECKED,
                ConditionCode.SUBJECT_TO_SCOTUS,
            ],
        )
    )
    assert BindingAssessment(status="BINDING", basis="OWN_DISTRICT_DCA").conditions == []
    with pytest.raises(ValidationError):
        BindingAssessment.model_validate({**b.model_dump(), "basis": "BECAUSE_I_SAID_SO"})
    with pytest.raises(ValidationError):
        BindingAssessment.model_validate({**b.model_dump(), "conditions": ["free text"]})


def test_good_law_signal_roundtrip_and_method_pinned():
    g = roundtrip(
        GoodLawSignal(status=GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT, evidence=[make_span()])
    )
    assert g.method == "heuristic-v1"
    with pytest.raises(ValidationError):
        GoodLawSignal(status=GoodLawStatus.UNKNOWN, method="citator-v2")
    with pytest.raises(ValidationError):
        GoodLawSignal(status="GOOD_LAW")


def test_ranked_case_roundtrip_and_validation():
    rc = roundtrip(make_ranked())
    assert rc.case.url.endswith("/12345/")
    base = rc.model_dump()
    with pytest.raises(ValidationError):
        RankedCase.model_validate({**base, "score": -0.1})
    with pytest.raises(ValidationError):
        RankedCase.model_validate({**base, "excerpt": None})
    with pytest.raises(ValidationError):  # a stance that is not model-labelled free text
        RankedCase.model_validate(
            {**base, "assessment": {**base["assessment"], "note": "Supports you."}}
        )
    with pytest.raises(ValidationError):  # the method label is a fixed constant
        RankedCase.model_validate(
            {**base, "assessment": {**base["assessment"], "method": "verified"}}
        )
    with pytest.raises(ValidationError):
        RankedCase.model_validate({**base, "score_breakdown": {"relevance": "high"}})
    with pytest.raises(ValidationError):  # free-form keys are a text channel; only the enum passes
        RankedCase.model_validate({**base, "score_breakdown": {"the court held X": 0.5}})


def test_score_breakdown_keys_are_the_closed_enum_and_roundtrip_json():
    rc = make_ranked()
    assert set(rc.score_breakdown) <= set(ScoreComponent)
    assert (
        RankedCase.model_validate_json(rc.model_dump_json()).score_breakdown == rc.score_breakdown
    )
    full = RankedCase.model_validate(
        {**rc.model_dump(), "score_breakdown": {c.value: 0.1 for c in ScoreComponent}}
    )
    assert set(full.score_breakdown) == set(ScoreComponent)


# --- response ----------------------------------------------------------------------------------


def test_research_response_roundtrip_and_defaults():
    minimal = roundtrip(ResearchResponse(request_id=REQ, issue=make_summary()))
    assert minimal.supporting == []
    assert minimal.corpus_as_of is None
    assert minimal.disclaimer == DISCLAIMER
    assert "not provide legal advice" in minimal.disclaimer

    full = roundtrip(
        ResearchResponse(
            request_id=REQ,
            issue=make_summary(),
            supporting=[make_ranked()],
            opposing=[make_ranked()],
            unclassified_candidates=[make_case(cluster_id=99)],
            statutes=[make_federal(), make_ref()],
            notices=[NOTICE_TEMPLATES[NoticeCode.UNVERIFIED_OMITTED]],
            corpus_as_of=NOW,
        )
    )
    assert isinstance(full.statutes[0], FederalStatute)
    assert isinstance(full.statutes[1], CitedStatuteRef)
    assert full.unclassified_candidates[0].url.endswith("/99/")


def test_good_law_caution_is_fixed_and_cannot_be_overridden():
    signal = GoodLawSignal(status=GoodLawStatus.UNKNOWN)
    assert signal.caution == GOOD_LAW_CAUTION
    assert signal.caution == "Heuristic; not a citator. Verify with Shepard's/KeyCite."
    data = signal.model_dump()
    assert data["caution"] == GOOD_LAW_CAUTION
    assert GoodLawSignal.model_validate(data).caution == GOOD_LAW_CAUTION
    with pytest.raises(ValidationError):
        GoodLawSignal.model_validate({**data, "caution": "This case is good law."})
    with pytest.raises(ValidationError):
        GoodLawSignal(status=GoodLawStatus.UNKNOWN, caution="")


def test_disclaimer_cannot_be_overridden():
    data = ResearchResponse(request_id=REQ, issue=make_summary()).model_dump()
    assert data["disclaimer"] == DISCLAIMER
    assert ResearchResponse.model_validate(data).disclaimer == DISCLAIMER
    with pytest.raises(ValidationError):
        ResearchResponse.model_validate({**data, "disclaimer": "This is legal advice."})
    with pytest.raises(ValidationError):
        ResearchResponse(request_id=REQ, issue=make_summary(), disclaimer="")


def test_research_response_statutes_parse_from_plain_dicts():
    data = ResearchResponse(request_id=REQ, issue=make_summary()).model_dump()
    data["statutes"] = [make_federal().model_dump(), make_ref().model_dump()]
    parsed = ResearchResponse.model_validate(data)
    assert [type(s) for s in parsed.statutes] == [FederalStatute, CitedStatuteRef]


def test_research_response_rejects_llm_free_text_fields():
    data = ResearchResponse(request_id=REQ, issue=make_summary()).model_dump()
    with pytest.raises(ValidationError):
        ResearchResponse.model_validate({**data, "summary": "The cases hold..."})
    with pytest.raises(ValidationError):
        ResearchResponse.model_validate({**data, "verification": {"note": "all verified"}})
    with pytest.raises(ValidationError):
        ResearchResponse.model_validate({**data, "usage": {"llm_calls": -1}})


def test_unclassified_candidates_are_case_metadata_only():
    names = set(Case.model_fields) | {"url"}
    assert not names & {"passage", "stance", "rationale", "quote", "explanation"}
