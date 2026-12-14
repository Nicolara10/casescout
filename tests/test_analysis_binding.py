"""§12.2 binding-status matrix (pure, no network).

DESIGN READING OF DOCTRINE, PENDING FLORIDA-PRACTITIONER SIGN-OFF. This file is the review
artifact: one row per §12.2 table cell (tag ``[group.row]``, matching the tags in
``analysis/binding.py``), then the UNDETERMINED / non-precedential / MIXED paths.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pytest

from casescout.analysis.binding import assess
from casescout.domain import (
    BasisCode as X,
)
from casescout.domain import (
    BindingStatus as B,
)
from casescout.domain import (
    ConditionCode as C,
)
from casescout.domain import (
    CourtLevel,
    CourtSystem,
    Forum,
    ForumProvenance,
    Issue,
    LawType,
    PrecedentialStatus,
    UserSide,
)
from ingest_helpers import make_case

FL, FQ, MIXED, UNK = LawType.FLORIDA, LawType.FEDERAL, LawType.MIXED, LawType.UNKNOWN
DCA = "fladistctapp"
AFTER_6TH = date(2023, 6, 1)
BEFORE_6TH = date(2022, 6, 1)


def trial(district: int | None = 3) -> Forum:
    return Forum(system=CourtSystem.FLORIDA, level=CourtLevel.TRIAL, fl_district=district)


def dca_forum(district: int | None = 3) -> Forum:
    return Forum(system=CourtSystem.FLORIDA, level=CourtLevel.APPELLATE, fl_district=district)


FLA_FORUM = Forum(system=CourtSystem.FLORIDA, level=CourtLevel.SUPREME)
FED_DISTRICT = Forum(system=CourtSystem.FEDERAL, level=CourtLevel.TRIAL, federal_district="flsd")
CA11_FORUM = Forum(system=CourtSystem.FEDERAL, level=CourtLevel.APPELLATE, federal_circuit="ca11")


def run(forum: Forum, law: LawType, court_id: str, **case_kwargs):
    # The tables are read only for a forum the user SELECTED (Step 18b); the doctrine cells below
    # are exactly the pre-18b cells, so this file doubles as the "tables unchanged" golden check.
    issue = Issue(
        law_type=law,
        forum=forum,
        user_side=UserSide.PLAINTIFF,
        forum_provenance=ForumProvenance.USER_SELECTED,
    )
    result = assess(make_case(court_id=court_id, **case_kwargs), issue)
    return result.status, result.basis, result.conditions


def dca_case(district: int | None, **kw):
    kw.setdefault("date_filed", AFTER_6TH)
    return {"fl_district": district, **kw}


def cell(status, basis, *conditions):
    return (status, basis, list(conditions))


# (tag, forum, court_id, case kwargs, law, expected)
GROUP_1 = [
    # [1.1] fla: BINDING on both; federal question is subject to SCOTUS
    ("1.1", trial(), "fla", {}, FL, cell(B.BINDING, X.SAME_SYSTEM_SUPREME_COURT)),
    (
        "1.1",
        trial(),
        "fla",
        {},
        FQ,
        cell(B.BINDING, X.SAME_SYSTEM_SUPREME_COURT, C.SUBJECT_TO_SCOTUS),
    ),
    # [1.2] DCA of district D
    ("1.2", trial(3), DCA, dca_case(3), FL, cell(B.BINDING, X.OWN_DISTRICT_DCA)),
    (
        "1.2",
        trial(3),
        DCA,
        dca_case(3),
        FQ,
        cell(B.BINDING, X.OWN_DISTRICT_DCA, C.SUBJECT_TO_SCOTUS),
    ),
    # [1.3] another district, unknown district: Pardo, conflict unchecked
    (
        "1.3",
        trial(3),
        DCA,
        dca_case(1),
        FL,
        cell(B.UNDETERMINED, X.OTHER_OR_UNKNOWN_DISTRICT_DCA, C.INTER_DISTRICT_CONFLICT_UNCHECKED),
    ),
    (
        "1.3",
        trial(3),
        DCA,
        dca_case(1),
        FQ,
        cell(
            B.UNDETERMINED,
            X.OTHER_OR_UNKNOWN_DISTRICT_DCA,
            C.INTER_DISTRICT_CONFLICT_UNCHECKED,
            C.SUBJECT_TO_SCOTUS,
        ),
    ),
    (
        "1.3",
        trial(3),
        DCA,
        dca_case(None),
        FL,
        cell(B.UNDETERMINED, X.OTHER_OR_UNKNOWN_DISTRICT_DCA, C.INTER_DISTRICT_CONFLICT_UNCHECKED),
    ),
    (
        "1.3",
        trial(3),
        DCA,
        dca_case(None),
        FQ,
        cell(
            B.UNDETERMINED,
            X.OTHER_OR_UNKNOWN_DISTRICT_DCA,
            C.INTER_DISTRICT_CONFLICT_UNCHECKED,
            C.SUBJECT_TO_SCOTUS,
        ),
    ),
    # [1.4] scotus
    ("1.4", trial(), "scotus", {}, FL, cell(B.PERSUASIVE, X.NOT_BINDING_COURT)),
    ("1.4", trial(), "scotus", {}, FQ, cell(B.BINDING, X.SCOTUS_FEDERAL_QUESTION)),
    # [1.5] ca11, ca5 (any date), district courts: not binding on state courts
    *[
        ("1.5", trial(), court, kw, law, cell(B.PERSUASIVE, X.NOT_BINDING_COURT))
        for court, kw in [
            ("ca11", {}),
            ("ca5", {"date_filed": date(1975, 1, 1)}),
            ("ca5", {"date_filed": date(1990, 1, 1)}),
            ("flnd", {}),
            ("flmd", {}),
            ("flsd", {}),
        ]
        for law in (FL, FQ)
    ],
]

GROUP_2 = [
    # [2.1] DCA forum: fla
    ("2.1", dca_forum(), "fla", {}, FL, cell(B.BINDING, X.SAME_SYSTEM_SUPREME_COURT)),
    (
        "2.1",
        dca_forum(),
        "fla",
        {},
        FQ,
        cell(B.BINDING, X.SAME_SYSTEM_SUPREME_COURT, C.SUBJECT_TO_SCOTUS),
    ),
    # [2.2] the forum DCA's own prior decisions
    ("2.2", dca_forum(3), DCA, dca_case(3), FL, cell(B.BINDING, X.OWN_DISTRICT_DCA)),
    (
        "2.2",
        dca_forum(3),
        DCA,
        dca_case(3),
        FQ,
        cell(B.BINDING, X.OWN_DISTRICT_DCA, C.SUBJECT_TO_SCOTUS),
    ),
    # [2.3] sister DCAs: persuasive (DCAs are not bound by each other); no Pardo here
    ("2.3", dca_forum(3), DCA, dca_case(1), FL, cell(B.PERSUASIVE, X.SISTER_DCA)),
    ("2.3", dca_forum(3), DCA, dca_case(1), FQ, cell(B.PERSUASIVE, X.SISTER_DCA)),
    # [2.4] EXTENSION: scotus / federal courts in a DCA forum read as rows 1.4 / 1.5
    ("2.4", dca_forum(), "scotus", {}, FL, cell(B.PERSUASIVE, X.NOT_BINDING_COURT)),
    ("2.4", dca_forum(), "scotus", {}, FQ, cell(B.BINDING, X.SCOTUS_FEDERAL_QUESTION)),
    ("2.4", dca_forum(), "ca11", {}, FQ, cell(B.PERSUASIVE, X.NOT_BINDING_COURT)),
    ("2.4", dca_forum(), "flsd", {}, FL, cell(B.PERSUASIVE, X.NOT_BINDING_COURT)),
    # [2.5] fla forum: scotus binds on federal questions only
    ("2.5", FLA_FORUM, "scotus", {}, FQ, cell(B.BINDING, X.SCOTUS_FEDERAL_QUESTION)),
    ("2.5", FLA_FORUM, "scotus", {}, FL, cell(B.UNDETERMINED, X.INSUFFICIENT_INPUT)),
    # [2.6] fla forum: everything else UNDETERMINED in the MVP
    *[
        ("2.6", FLA_FORUM, court, kw, law, cell(B.UNDETERMINED, X.INSUFFICIENT_INPUT))
        for court, kw in [
            ("fla", {}),
            (DCA, dca_case(3)),
            ("ca11", {}),
            ("ca5", {"date_filed": date(1975, 1, 1)}),
            ("flsd", {}),
        ]
        for law in (FL, FQ)
    ],
]

ERIE_CIRCUIT_FL = cell(B.BINDING, X.CIRCUIT_PRIOR_PANEL, C.ABSENT_INTERVENING_STATE_AUTHORITY)
CIRCUIT_FQ = cell(B.BINDING, X.CIRCUIT_PRIOR_PANEL)
DCA_ERIE = cell(
    B.PRESUMPTIVELY_FOLLOWED, X.ERIE_STATE_AUTHORITY, C.ABSENT_CONTRARY_STATE_HIGH_COURT_INDICATION
)
NOT_BINDING = cell(B.PERSUASIVE, X.NOT_BINDING_COURT)


def group_3(forum: Forum):
    return [
        ("3.1", forum, "scotus", {}, FQ, cell(B.BINDING, X.SCOTUS_FEDERAL_QUESTION)),
        ("3.1", forum, "scotus", {}, FL, NOT_BINDING),
        ("3.2", forum, "ca11", {}, FQ, CIRCUIT_FQ),
        ("3.2", forum, "ca11", {}, FL, ERIE_CIRCUIT_FL),
        ("3.3", forum, "ca5", {"date_filed": date(1975, 1, 1)}, FQ, CIRCUIT_FQ),
        ("3.3", forum, "ca5", {"date_filed": date(1975, 1, 1)}, FL, ERIE_CIRCUIT_FL),
        ("3.4", forum, "fla", {}, FQ, NOT_BINDING),
        ("3.4", forum, "fla", {}, FL, cell(B.BINDING, X.ERIE_STATE_AUTHORITY)),
        ("3.5", forum, DCA, dca_case(1), FQ, NOT_BINDING),
        ("3.5", forum, DCA, dca_case(1), FL, DCA_ERIE),
        ("3.5", forum, DCA, dca_case(None), FL, DCA_ERIE),  # any district, known or not
        ("3.6", forum, "flnd", {}, FQ, NOT_BINDING),
        ("3.6", forum, "flmd", {}, FL, NOT_BINDING),
        ("3.6", forum, "flsd", {}, FL, NOT_BINDING),  # not binding even in-district
        ("3.6", forum, "flsd", {}, FQ, NOT_BINDING),
        # ca5 on/after the Bonner cutoff is just another circuit's decision
        ("3.6", forum, "ca5", {"date_filed": date(1990, 1, 1)}, FQ, NOT_BINDING),
        ("3.6", forum, "ca5", {"date_filed": date(1990, 1, 1)}, FL, NOT_BINDING),
    ]


MATRIX = [
    *GROUP_1,
    *GROUP_2,
    *group_3(FED_DISTRICT),
    *group_3(CA11_FORUM),
]


def _id(row) -> str:
    tag, forum, court, kw, law, _ = row
    where = (
        f"{forum.system.value}/{forum.level.value}/d{forum.fl_district or forum.federal_district}"
    )
    return f"[{tag}] {where} <- {court}{kw or ''} {law.value}"


@pytest.mark.parametrize("row", MATRIX, ids=[_id(r) for r in MATRIX])
def test_section_12_2_cell(row):
    _tag, forum, court, kw, law, expected = row
    assert run(forum, law, court, **kw) == expected


def test_every_12_2_tag_is_implemented_and_tested():
    tags = {f"{g}.{r}" for g, rows in {1: 5, 2: 6, 3: 6}.items() for r in range(1, rows + 1)}
    source = (Path(__file__).parents[1] / "src/casescout/analysis/binding.py").read_text()
    assert {t for t in tags if f"[{t}]" not in source} == set()
    assert {r[0] for r in MATRIX} == tags


# -- UNDETERMINED paths -------------------------------------------------------------------------


def test_unknown_forum_district_makes_dca_comparisons_undetermined():
    insufficient = cell(B.UNDETERMINED, X.INSUFFICIENT_INPUT)
    for law in (FL, FQ):
        assert run(trial(None), law, DCA, **dca_case(3)) == insufficient  # trial court
        assert run(dca_forum(None), law, DCA, **dca_case(3)) == insufficient  # DCA forum


def test_unknown_forum_district_does_not_matter_where_it_does_not_matter():
    assert run(trial(None), FL, "fla") == cell(B.BINDING, X.SAME_SYSTEM_SUPREME_COURT)
    assert run(trial(None), FQ, "scotus") == cell(B.BINDING, X.SCOTUS_FEDERAL_QUESTION)
    assert run(trial(None), FL, "ca11") == NOT_BINDING
    assert run(dca_forum(None), FL, "fla") == cell(B.BINDING, X.SAME_SYSTEM_SUPREME_COURT)


def test_dca_forum_with_unknown_case_district_cannot_tell_own_from_sister():
    assert run(dca_forum(3), FL, DCA, **dca_case(None)) == cell(
        B.UNDETERMINED, X.INSUFFICIENT_INPUT
    )


def test_pardo_conflict_is_never_resolved_in_the_mvp():
    # No input can turn the other-district row into BINDING: conflict is always "unchecked".
    for district in (1, 2, 4, 5, 6):
        status, basis, conditions = run(trial(3), FL, DCA, **dca_case(district))
        assert (status, basis) == (B.UNDETERMINED, X.OTHER_OR_UNKNOWN_DISTRICT_DCA)
        assert C.INTER_DISTRICT_CONFLICT_UNCHECKED in conditions


def test_court_outside_the_registry_is_undetermined():
    for forum in (trial(), dca_forum(), FED_DISTRICT, FLA_FORUM):
        assert run(forum, FL, "flcirct") == cell(B.UNDETERMINED, X.INSUFFICIENT_INPUT)


def test_unmodeled_forums_are_undetermined():
    scotus_forum = Forum(system=CourtSystem.FEDERAL, level=CourtLevel.SUPREME)
    other_district = Forum(
        system=CourtSystem.FEDERAL, level=CourtLevel.TRIAL, federal_district="gasd"
    )
    for forum in (scotus_forum, other_district):
        assert run(forum, FQ, "scotus") == cell(B.UNDETERMINED, X.INSUFFICIENT_INPUT)


def test_federal_forum_without_a_district_or_circuit_is_unspecified_not_the_11th_cir():
    # Former ASSUMPTIONS A1/A2 removed (Step 18b, audit H5): an unspecified federal forum is never
    # defaulted to the Eleventh Circuit, so even a published ca11 case is UNDETERMINED.
    insufficient = cell(B.UNDETERMINED, X.INSUFFICIENT_INPUT)
    no_district = Forum(system=CourtSystem.FEDERAL, level=CourtLevel.TRIAL)
    no_circuit = Forum(system=CourtSystem.FEDERAL, level=CourtLevel.APPELLATE)
    for forum in (no_district, no_circuit):
        for law in (FQ, FL, MIXED, UNK):
            assert run(forum, law, "ca11") == insufficient


# -- date-dependent district identity (6th DCA, 2023) -------------------------------------------


def test_sixth_district_after_2023_is_a_real_district():
    assert run(trial(6), FL, DCA, **dca_case(6, date_filed=AFTER_6TH)) == cell(
        B.BINDING, X.OWN_DISTRICT_DCA
    )


def test_sixth_district_before_2023_is_inconsistent_so_unknown_district():
    old = dca_case(6, date_filed=BEFORE_6TH)
    assert run(trial(6), FL, DCA, **old) == cell(
        B.UNDETERMINED, X.OTHER_OR_UNKNOWN_DISTRICT_DCA, C.INTER_DISTRICT_CONFLICT_UNCHECKED
    )
    assert run(dca_forum(6), FL, DCA, **old) == cell(B.UNDETERMINED, X.INSUFFICIENT_INPUT)


def test_sixth_dca_treats_pre_2023_second_and_fifth_decisions_as_sister():
    for district in (2, 5):
        case = dca_case(district, date_filed=BEFORE_6TH)
        assert run(dca_forum(6), FL, DCA, **case) == cell(B.PERSUASIVE, X.SISTER_DCA)
        assert run(trial(6), FL, DCA, **case)[0] is B.UNDETERMINED  # Pardo, not own-district


def test_ca5_cutoff_is_exclusive():
    assert run(FED_DISTRICT, FQ, "ca5", date_filed=date(1981, 9, 30)) == CIRCUIT_FQ
    assert run(FED_DISTRICT, FQ, "ca5", date_filed=date(1981, 10, 1)) == NOT_BINDING


# -- non-precedential decisions: PERSUASIVE at most ---------------------------------------------

NON_PREC = cell(B.PERSUASIVE, X.NON_PRECEDENTIAL)
UNPUB = {"status": PrecedentialStatus.UNPUBLISHED}


@pytest.mark.parametrize(
    ("forum", "court", "kw", "law"),
    [
        (CA11_FORUM, "ca11", {}, FQ),  # the §12.2 example: unpublished 11th Cir.
        (FED_DISTRICT, "ca11", {}, FL),
        (FED_DISTRICT, "ca5", {"date_filed": date(1975, 1, 1)}, FQ),
        (FED_DISTRICT, "scotus", {}, FQ),
        (FED_DISTRICT, "fla", {}, FL),
        (FED_DISTRICT, DCA, dca_case(1), FL),
        (trial(3), "fla", {}, FL),
        (trial(3), "scotus", {}, FQ),
        (trial(3), DCA, dca_case(3), FL),  # would be BINDING
        (trial(3), DCA, dca_case(1), FL),  # would be Pardo-UNDETERMINED
        (trial(3), DCA, dca_case(None), FQ),
        (dca_forum(3), DCA, dca_case(3), FL),
        (dca_forum(3), "fla", {}, FQ),
        (FLA_FORUM, "scotus", {}, FQ),
    ],
)
def test_unpublished_is_persuasive_at_most(forum, court, kw, law):
    assert run(forum, law, court, **{**kw, **UNPUB}) == NON_PREC


def test_unpublished_does_not_relabel_cells_that_are_already_persuasive():
    assert run(FED_DISTRICT, FL, "flsd", **UNPUB) == NOT_BINDING
    assert run(trial(3), FL, "ca11", **UNPUB) == NOT_BINDING
    assert run(dca_forum(3), FL, DCA, **dca_case(1), **UNPUB) == cell(B.PERSUASIVE, X.SISTER_DCA)


def test_unpublished_does_not_rescue_unmodeled_cells():
    assert run(FLA_FORUM, FL, DCA, **dca_case(3), **UNPUB) == cell(
        B.UNDETERMINED, X.INSUFFICIENT_INPUT
    )
    assert run(trial(3), FL, "flcirct", **UNPUB) == cell(B.UNDETERMINED, X.INSUFFICIENT_INPUT)


@pytest.mark.parametrize(
    "status",
    [
        PrecedentialStatus.UNKNOWN,
        PrecedentialStatus.ERRATA,
        PrecedentialStatus.SEPARATE,
        PrecedentialStatus.IN_CHAMBERS,
        PrecedentialStatus.RELATING_TO,
    ],
)
def test_unclear_precedential_status_cannot_be_shown_to_bind(status):
    undetermined = cell(B.UNDETERMINED, X.INSUFFICIENT_INPUT)
    assert run(CA11_FORUM, FQ, "ca11", status=status) == undetermined
    assert run(trial(3), FL, "fla", status=status) == undetermined
    assert run(FED_DISTRICT, FL, DCA, **dca_case(1), status=status) == undetermined
    # ...but it cannot lower a cell that is persuasive anyway
    assert run(FED_DISTRICT, FL, "flsd", status=status) == NOT_BINDING


# -- MIXED / UNKNOWN law type: UNDETERMINED unless every branch agrees --------------------------


@pytest.mark.parametrize("law", [MIXED, UNK])
def test_mixed_or_unknown_law_type(law):
    undetermined = cell(B.UNDETERMINED, X.INSUFFICIENT_INPUT)
    # branches disagree -> UNDETERMINED
    assert run(trial(), law, "scotus") == undetermined  # PERSUASIVE vs BINDING
    assert run(FED_DISTRICT, law, "scotus") == undetermined
    assert run(FED_DISTRICT, law, "fla") == undetermined  # PERSUASIVE vs BINDING
    assert run(FED_DISTRICT, law, DCA, **dca_case(1)) == undetermined  # PERSUASIVE vs PRESUMPTIVE
    assert run(FLA_FORUM, law, "scotus") == undetermined  # BINDING vs UNDETERMINED
    # branches agree -> that status, federal-question basis, union of the conditions
    assert run(trial(), law, "flsd") == NOT_BINDING
    assert run(trial(), law, "ca11") == NOT_BINDING
    assert run(trial(), law, "fla") == cell(
        B.BINDING, X.SAME_SYSTEM_SUPREME_COURT, C.SUBJECT_TO_SCOTUS
    )
    assert run(trial(3), law, DCA, **dca_case(3)) == cell(
        B.BINDING, X.OWN_DISTRICT_DCA, C.SUBJECT_TO_SCOTUS
    )
    assert run(trial(3), law, DCA, **dca_case(1)) == cell(
        B.UNDETERMINED,
        X.OTHER_OR_UNKNOWN_DISTRICT_DCA,
        C.INTER_DISTRICT_CONFLICT_UNCHECKED,
        C.SUBJECT_TO_SCOTUS,
    )
    assert run(CA11_FORUM, law, "ca11") == cell(
        B.BINDING, X.CIRCUIT_PRIOR_PANEL, C.ABSENT_INTERVENING_STATE_AUTHORITY
    )
    assert run(FED_DISTRICT, law, "flsd") == NOT_BINDING
    assert run(FLA_FORUM, law, "fla") == cell(B.UNDETERMINED, X.INSUFFICIENT_INPUT)


def test_mixed_with_unpublished_agrees_on_persuasive():
    assert run(CA11_FORUM, MIXED, "ca11", **UNPUB) == NON_PREC


# -- purity -------------------------------------------------------------------------------------


def test_assess_is_deterministic_and_does_not_mutate_inputs():
    case = make_case(court_id=DCA, fl_district=3, date_filed=AFTER_6TH)
    issue = Issue(
        law_type=FQ,
        forum=trial(3),
        user_side=UserSide.PLAINTIFF,
        forum_provenance=ForumProvenance.USER_SELECTED,
    )
    before = (case.model_dump(), issue.model_dump())
    first, second = assess(case, issue), assess(case, issue)
    assert first == second
    assert (case.model_dump(), issue.model_dump()) == before


def test_conditions_are_a_fresh_list_per_call():
    case = make_case(court_id="fla")
    issue = Issue(
        law_type=FQ,
        forum=trial(3),
        user_side=UserSide.PLAINTIFF,
        forum_provenance=ForumProvenance.USER_SELECTED,
    )
    first = assess(case, issue)
    first.conditions.append(C.INTER_DISTRICT_CONFLICT_UNCHECKED)
    assert assess(case, issue).conditions == [C.SUBJECT_TO_SCOTUS]


def test_tags_in_source_are_well_formed():
    source = (Path(__file__).parents[1] / "src/casescout/analysis/binding.py").read_text()
    assert set(re.findall(r"§12\.2 \[(\d\.\d)\]", source)) >= {"1.1", "2.6", "3.6"}


# -- MIXED/UNKNOWN keeps NON_PRECEDENTIAL as the basis if either branch produced it (S1) ----------


@pytest.mark.parametrize("law", [MIXED, UNK])
@pytest.mark.parametrize(
    ("forum", "court", "kw"),
    [
        (FED_DISTRICT, "fla", {}),  # fed-q: NOT_BINDING; FL law: gated -> NON_PRECEDENTIAL
        (FED_DISTRICT, DCA, dca_case(1)),  # fed-q: NOT_BINDING; FL law: gated
        (trial(3), "scotus", {}),  # FL law: NOT_BINDING; fed-q: gated
        (CA11_FORUM, "ca11", {}),  # both branches gated
    ],
)
def test_mixed_prefers_non_precedential_basis(law, forum, court, kw):
    status, basis, _conditions = run(forum, law, court, **{**kw, **UNPUB})
    assert (status, basis) == (B.PERSUASIVE, X.NON_PRECEDENTIAL)


def test_mixed_published_basis_is_still_the_federal_question_basis():
    # no non-precedential branch: unchanged (A9)
    assert run(CA11_FORUM, MIXED, "ca11")[1] is X.CIRCUIT_PRIOR_PANEL


def test_a_single_branch_persuasive_cell_keeps_its_own_basis():
    assert run(FED_DISTRICT, FL, "flsd", **UNPUB)[1] is X.NOT_BINDING_COURT


# -- review-register tags are findable in the source (A/E/P) ---------------------------------------


def test_review_register_tags_are_present_and_each_has_a_code_site():
    source = (Path(__file__).parents[1] / "src/casescout/analysis/binding.py").read_text()
    docstring_end = source.index('"""\n\nfrom __future__')
    code = source[docstring_end:]
    tagged = re.findall(
        r"(ASSUMPTION|EXTENSION|PRACTITIONER-REVIEW) ([AEP]\d+)", source[:docstring_end]
    )
    assert {t for _, t in tagged} >= {"E1", "A9", "A11", "P1", "P2"}
    assert not {"A1", "A2"} & {t for _, t in tagged}  # retired in Step 18b (audit H5)
    # every register entry except the catch-all (P5) and the 'document-only' ones is cited in code
    for tag in {t for _, t in tagged} - {"P5", "A7"}:
        assert tag in code, f"{tag} is in the register but has no code site"
    assert "A7" in code
