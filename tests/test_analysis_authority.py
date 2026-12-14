"""Pinned authority weights (§12.1). A ranking heuristic, NOT a statement of law."""

from __future__ import annotations

from datetime import date

import pytest

from casescout.analysis import authority
from casescout.analysis.authority import authority_weight
from casescout.analysis.binding import assess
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

TRIAL = Forum(system=CourtSystem.FLORIDA, level=CourtLevel.TRIAL, fl_district=3)
FLA_FORUM = Forum(system=CourtSystem.FLORIDA, level=CourtLevel.SUPREME)
FED = Forum(system=CourtSystem.FEDERAL, level=CourtLevel.TRIAL, federal_district="flsd")
DCA = "fladistctapp"


def weight(forum: Forum, law: LawType, court_id: str, **case_kwargs) -> float:
    issue = Issue(
        law_type=law,
        forum=forum,
        user_side=UserSide.PLAINTIFF,
        forum_provenance=ForumProvenance.USER_SELECTED,
    )
    return authority_weight(make_case(court_id=court_id, **case_kwargs), issue)


# (description, forum, law, court, case kwargs, pinned weight)
PINNED = [
    ("BINDING supreme (fla in FL forum)", TRIAL, LawType.FLORIDA, "fla", {}, 1.00),
    ("BINDING supreme (scotus fed-q)", FED, LawType.FEDERAL, "scotus", {}, 1.00),
    (
        "BINDING appellate (own-district DCA)",
        TRIAL,
        LawType.FLORIDA,
        DCA,
        {"fl_district": 3, "date_filed": date(2024, 1, 1)},
        0.90,
    ),
    ("BINDING appellate (ca11 prior panel)", FED, LawType.FEDERAL, "ca11", {}, 0.90),
    ("PRESUMPTIVELY_FOLLOWED (DCA, Erie)", FED, LawType.FLORIDA, DCA, {"fl_district": 1}, 0.75),
    ("UNDETERMINED (Pardo, other district)", TRIAL, LawType.FLORIDA, DCA, {"fl_district": 1}, 0.55),
    ("UNDETERMINED (fla forum, everything else)", FLA_FORUM, LawType.FLORIDA, "ca11", {}, 0.55),
    ("PERSUASIVE supreme (scotus on FL law)", TRIAL, LawType.FLORIDA, "scotus", {}, 0.50),
    ("PERSUASIVE appellate (ca11 in state court)", TRIAL, LawType.FLORIDA, "ca11", {}, 0.40),
    (
        "PERSUASIVE appellate (sister DCA)",
        Forum(system=CourtSystem.FLORIDA, level=CourtLevel.APPELLATE, fl_district=3),
        LawType.FLORIDA,
        DCA,
        {"fl_district": 1},
        0.40,
    ),
    ("PERSUASIVE trial (district court)", FED, LawType.FLORIDA, "flsd", {}, 0.30),
    (
        "PERSUASIVE non-precedential",
        FED,
        LawType.FEDERAL,
        "ca11",
        {"status": PrecedentialStatus.UNPUBLISHED},
        0.20,
    ),
    ("out of scope (court not in registry)", TRIAL, LawType.FLORIDA, "flcirct", {}, 0.10),
]


@pytest.mark.parametrize(
    ("forum", "law", "court", "kwargs", "expected"),
    [p[1:] for p in PINNED],
    ids=[p[0] for p in PINNED],
)
def test_pinned_weight(forum, law, court, kwargs, expected):
    assert weight(forum, law, court, **kwargs) == expected


def test_tier_ordering_is_strict():
    # supreme > binding appellate > persuasive > out of scope, with the middle tiers in between
    ordered = [
        authority.BINDING_WEIGHTS[CourtLevel.SUPREME],
        authority.BINDING_WEIGHTS[CourtLevel.APPELLATE],
        authority.BINDING_WEIGHTS[CourtLevel.TRIAL],
        authority.PRESUMPTIVELY_FOLLOWED_WEIGHT,
        authority.UNDETERMINED_WEIGHT,
        authority.PERSUASIVE_WEIGHTS[CourtLevel.SUPREME],
        authority.PERSUASIVE_WEIGHTS[CourtLevel.APPELLATE],
        authority.PERSUASIVE_WEIGHTS[CourtLevel.TRIAL],
        authority.NON_PRECEDENTIAL_WEIGHT,
        authority.OUT_OF_SCOPE_WEIGHT,
    ]
    assert ordered == sorted(ordered, reverse=True)
    assert len(set(ordered)) == len(ordered)
    assert min(ordered) > 0.0 and max(ordered) == 1.0


def test_undetermined_is_never_buried_below_persuasive_authority():
    assert max(authority.PERSUASIVE_WEIGHTS.values()) < authority.UNDETERMINED_WEIGHT


def test_weight_follows_the_forum():
    # The same Florida Supreme Court case weighs differently by forum and question.
    assert weight(TRIAL, LawType.FLORIDA, "fla") == 1.00
    assert weight(FED, LawType.FLORIDA, "fla") == 1.00  # Erie: binding on Florida law
    assert weight(FED, LawType.FEDERAL, "fla") == 0.50  # persuasive on a federal question


def test_precomputed_assessment_is_used_and_equals_recomputation():
    case = make_case(court_id="ca11")
    issue = Issue(
        law_type=LawType.FEDERAL,
        forum=FED,
        user_side=UserSide.PLAINTIFF,
        forum_provenance=ForumProvenance.USER_SELECTED,
    )
    assessment = assess(case, issue)
    assert authority_weight(case, issue, assessment) == authority_weight(case, issue) == 0.90


def test_weight_is_independent_of_cite_count_and_name():
    a = make_case(court_id="ca11", name="A v. B")
    b = a.model_copy(update={"cite_count": 9999, "case_name": "Z v. Y"})
    issue = Issue(
        law_type=LawType.FEDERAL,
        forum=FED,
        user_side=UserSide.PLAINTIFF,
        forum_provenance=ForumProvenance.USER_SELECTED,
    )
    assert authority_weight(a, issue) == authority_weight(b, issue)


# -- unpublished cases always take the non-precedential weight (S1) -------------------------------

UNPUB = {"status": PrecedentialStatus.UNPUBLISHED}
DCA_FORUM3 = Forum(system=CourtSystem.FLORIDA, level=CourtLevel.APPELLATE, fl_district=3)


def test_unpublished_sister_dca_gets_the_non_precedential_weight():
    sister = weight(DCA_FORUM3, LawType.FLORIDA, DCA, fl_district=1, **UNPUB)  # basis SISTER_DCA
    assert sister == authority.NON_PRECEDENTIAL_WEIGHT == 0.20
    assert sister != authority.PERSUASIVE_WEIGHTS[CourtLevel.APPELLATE]  # not 0.40
    assert weight(DCA_FORUM3, LawType.FLORIDA, DCA, fl_district=1) == 0.40  # published sister


def test_unpublished_sister_dca_does_not_outrank_unpublished_own_district_dca():
    own = weight(DCA_FORUM3, LawType.FLORIDA, DCA, fl_district=3, **UNPUB)
    sister = weight(DCA_FORUM3, LawType.FLORIDA, DCA, fl_district=1, **UNPUB)
    assert sister <= own == 0.20


@pytest.mark.parametrize(
    ("forum", "law", "court"),
    [
        (TRIAL, LawType.FLORIDA, "ca11"),  # persuasive, NOT_BINDING_COURT (would be 0.40)
        (TRIAL, LawType.FLORIDA, "scotus"),  # would be 0.50
        (FED, LawType.FLORIDA, "flsd"),  # would be 0.30
        (FED, LawType.FEDERAL, "ca11"),  # NON_PRECEDENTIAL basis
        (TRIAL, LawType.FLORIDA, "fla"),
        (FLA_FORUM, LawType.FLORIDA, "ca11"),  # UNDETERMINED (fla forum, everything else)
    ],
)
def test_any_unpublished_case_gets_the_low_weight(forum, law, court):
    assert weight(forum, law, court, **UNPUB) == authority.NON_PRECEDENTIAL_WEIGHT


def test_unpublished_still_outranks_out_of_scope_courts():
    assert weight(TRIAL, LawType.FLORIDA, "flcirct", **UNPUB) == authority.OUT_OF_SCOPE_WEIGHT
    assert authority.NON_PRECEDENTIAL_WEIGHT > authority.OUT_OF_SCOPE_WEIGHT
