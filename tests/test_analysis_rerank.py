"""Authority-aware reranker (§12.1): formula, caution, ordering, templates (pure, no network)."""

from __future__ import annotations

import math
import random

import pytest

from casescout.analysis import rerank as rr
from casescout.analysis.binding import assess
from casescout.analysis.rerank import RerankCandidate, normalize_rrf, rerank
from casescout.domain import (
    CourtLevel,
    CourtSystem,
    Forum,
    ForumProvenance,
    GoodLawSignal,
    GoodLawStatus,
    Issue,
    LawType,
    ScoreComponent,
    SourceSpan,
    Stance,
    StanceResult,
    UserSide,
)
from casescout.domain import templates as tpl
from ingest_helpers import make_case

TRIAL = Forum(system=CourtSystem.FLORIDA, level=CourtLevel.TRIAL, fl_district=3)
ISSUE = Issue(
    law_type=LawType.FLORIDA,
    forum=TRIAL,
    user_side=UserSide.PLAINTIFF,
    forum_provenance=ForumProvenance.USER_SELECTED,
)
NO_SIGNAL = GoodLawSignal(status=GoodLawStatus.NO_NEGATIVE_SIGNAL_FOUND)
UNKNOWN = GoodLawSignal(status=GoodLawStatus.UNKNOWN)
FLAGGED = GoodLawSignal(status=GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT)
SECRET = "SECRET RATIONALE and CASE NAME"


def cand(
    cluster_id: int,
    court_id: str = "fla",
    *,
    relevance: float = 0.8,
    rrf: float = 0.5,
    good_law: GoodLawSignal = NO_SIGNAL,
    stance: Stance = Stance.SUPPORTS_USER,
    cite_count: int = 3,
    **case_kwargs,
) -> RerankCandidate:
    case = make_case(cluster_id, court_id=court_id, name=SECRET, **case_kwargs)
    case = case.model_copy(update={"cite_count": cite_count})
    passage = SourceSpan(
        cluster_id=cluster_id, opinion_id=cluster_id * 10, start=0, end=4, text="abcd"
    )
    result = StanceResult(
        cluster_id=cluster_id,
        stance=stance,
        relevance=relevance,
        passage=passage,
        rationale=SECRET,
        confidence=0.9,
    )
    return RerankCandidate(case=case, stance=result, good_law=good_law, rrf=rrf)


# -- the formula --------------------------------------------------------------------------------


def test_score_formula_components():
    [r] = rerank([cand(1, "fla", relevance=0.8, rrf=0.5, cite_count=9)], ISSUE)
    relevance = 0.7 * 0.8 + 0.3 * 0.5
    cite_boost = 1 + 0.05 * math.log1p(9)
    assert r.score_breakdown[ScoreComponent.RELEVANCE] == pytest.approx(relevance)
    assert r.score_breakdown[ScoreComponent.AUTHORITY] == 1.0  # fla in a Florida forum
    assert r.score_breakdown[ScoreComponent.CAUTION] == 1.0
    assert r.score_breakdown[ScoreComponent.CITE_BOOST] == pytest.approx(cite_boost)
    assert r.score_breakdown[ScoreComponent.RRF] == 0.5
    assert r.score == pytest.approx(relevance * 1.0 * 1.0 * cite_boost)


def test_score_breakdown_keys_are_exactly_the_score_components():
    [r] = rerank([cand(1)], ISSUE)
    assert set(r.score_breakdown) == set(ScoreComponent)
    assert r.score == pytest.approx(
        math.prod(
            r.score_breakdown[k]
            for k in (
                ScoreComponent.RELEVANCE,
                ScoreComponent.AUTHORITY,
                ScoreComponent.CAUTION,
                ScoreComponent.CITE_BOOST,
            )
        )
    )


@pytest.mark.parametrize(
    ("signal", "multiplier"), [(NO_SIGNAL, 1.0), (UNKNOWN, 0.85), (FLAGGED, 0.5)]
)
def test_caution_multipliers(signal, multiplier):
    [base] = rerank([cand(1, good_law=NO_SIGNAL)], ISSUE)
    [r] = rerank([cand(1, good_law=signal)], ISSUE)
    assert r.score_breakdown[ScoreComponent.CAUTION] == multiplier
    assert r.score == pytest.approx(base.score * multiplier)


def test_zero_cite_count_has_no_boost():
    [r] = rerank([cand(1, cite_count=0)], ISSUE)
    assert r.score_breakdown[ScoreComponent.CITE_BOOST] == 1.0


def test_more_citations_raises_the_score_other_things_equal():
    ranked = rerank([cand(1, cite_count=1), cand(2, cite_count=500)], ISSUE)
    assert [r.case.cluster_id for r in ranked] == [2, 1]


def test_relevance_mix_is_70_30():
    assert rr.CLASSIFIER_WEIGHT == 0.7 and rr.RRF_WEIGHT == 0.3
    [r] = rerank([cand(1, relevance=1.0, rrf=0.0)], ISSUE)
    assert r.score_breakdown[ScoreComponent.RELEVANCE] == pytest.approx(0.7)
    [r] = rerank([cand(1, relevance=0.0, rrf=1.0)], ISSUE)
    assert r.score_breakdown[ScoreComponent.RELEVANCE] == pytest.approx(0.3)


# -- the point of the step: order differs from raw top-k ------------------------------------------


def test_reranked_order_differs_from_raw_rrf_order():
    # Raw retrieval order is by RRF: the persuasive, flagged 11th Cir. case is first.
    persuasive_flagged = cand(1, "ca11", relevance=0.9, rrf=1.0, good_law=FLAGGED)
    binding_clean = cand(2, "fla", relevance=0.8, rrf=0.2)
    raw = sorted([persuasive_flagged, binding_clean], key=lambda c: -c.rrf)
    assert [c.case.cluster_id for c in raw] == [1, 2]

    ranked = rerank(raw, ISSUE)
    assert [r.case.cluster_id for r in ranked] == [2, 1]
    assert ranked[0].binding.status.value == "BINDING"
    assert ranked[1].binding.status.value == "PERSUASIVE"


def test_authority_ladder_orders_otherwise_equal_cases():
    same = {"relevance": 0.8, "rrf": 0.5}
    ranked = rerank(
        [
            cand(1, "flsd", **same),  # persuasive trial
            cand(2, "ca11", **same),  # persuasive appellate
            cand(3, "scotus", **same),  # persuasive supreme (FL law)
            cand(4, "fladistctapp", fl_district=1, **same),  # Pardo UNDETERMINED
            cand(5, "fla", **same),  # binding supreme
        ],
        ISSUE,
    )
    assert [r.case.cluster_id for r in ranked] == [5, 4, 3, 2, 1]


def test_flagged_cases_are_demoted_but_still_shown():
    ranked = rerank([cand(1, good_law=FLAGGED), cand(2, "flsd")], ISSUE)
    assert {r.case.cluster_id for r in ranked} == {1, 2}  # nothing hidden
    flagged = next(r for r in ranked if r.case.cluster_id == 1)
    assert flagged.good_law.status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT
    assert flagged.score_breakdown[ScoreComponent.CAUTION] == 0.5


def test_undetermined_cases_are_still_listed():
    ranked = rerank([cand(1, "fladistctapp", fl_district=1)], ISSUE)
    assert len(ranked) == 1 and ranked[0].binding.status.value == "UNDETERMINED"


# -- determinism ------------------------------------------------------------------------------


def test_ties_break_by_cite_count_then_cluster_id_and_ignore_input_order():
    # Identical score inputs, differing only in id: lower cluster_id first.
    ranked = rerank([cand(9), cand(3), cand(5)], ISSUE)
    assert [r.case.cluster_id for r in ranked] == [3, 5, 9]
    assert len({r.score for r in ranked}) == 1

    # Equal scores from different cite counts are impossible to craft exactly, so pin the key:
    a, b = rerank([cand(7, cite_count=4), cand(2, cite_count=4)], ISSUE)
    assert (a.case.cluster_id, b.case.cluster_id) == (2, 7)


def test_input_order_does_not_change_output():
    items = [
        cand(i, c, rrf=i / 10, relevance=0.3 + i / 20)
        for i, c in enumerate(["fla", "ca11", "flsd", "scotus", "fla", "ca11"], start=1)
    ]
    expected = [r.case.cluster_id for r in rerank(items, ISSUE)]
    rng = random.Random(0)
    for _ in range(10):
        shuffled = items[:]
        rng.shuffle(shuffled)
        assert [r.case.cluster_id for r in rerank(shuffled, ISSUE)] == expected


def test_rerank_is_pure_and_empty_input_is_fine():
    assert rerank([], ISSUE) == []
    items = [cand(1), cand(2, "ca11")]
    snapshot = [c.case.model_dump() for c in items]
    rerank(items, ISSUE)
    assert [c.case.model_dump() for c in items] == snapshot


# -- the RankedCase it builds -----------------------------------------------------------------


def test_ranked_case_carries_the_verified_passage_stance_binding_and_good_law():
    candidate = cand(1, "fla", stance=Stance.SUPPORTS_OPPONENT, good_law=UNKNOWN)
    [r] = rerank([candidate], ISSUE)
    assert r.passage is candidate.stance.passage
    assert r.stance is Stance.SUPPORTS_OPPONENT
    assert r.case == candidate.case
    assert r.good_law == UNKNOWN
    assert r.binding == assess(candidate.case, ISSUE)


def test_stance_does_not_change_the_score():
    [user] = rerank([cand(1, stance=Stance.SUPPORTS_USER)], ISSUE)
    [opp] = rerank([cand(1, stance=Stance.SUPPORTS_OPPONENT)], ISSUE)
    assert user.score == opp.score  # splitting by stance is the agent's job (Step 13)


# -- explanation: templates only ----------------------------------------------------------------

_ALL_FRAGMENTS = {
    *tpl.STANCE_TEMPLATES.values(),
    tpl.EXCERPT_TEMPLATE,
    tpl.PLURALITY_TEMPLATE,
    *tpl.FRAMING_TEMPLATES.values(),
    tpl.NESTED_TEMPLATE,
    *tpl.STATUS_TEMPLATES.values(),
    *tpl.BASIS_TEMPLATES.values(),
    *tpl.CONDITION_TEMPLATES.values(),
    *tpl.GOOD_LAW_TEMPLATES.values(),
}


def _fragments(explanation: str) -> list[str]:
    """Greedily strip known fragments; anything left over is free text."""
    rest = explanation
    found = []
    for fragment in sorted(_ALL_FRAGMENTS, key=len, reverse=True):
        while fragment in rest:
            rest = rest.replace(fragment, "", 1)
            found.append(fragment)
    assert rest.replace(" ", "") == "", f"free text in explanation: {rest!r}"
    return found


@pytest.mark.parametrize("court", ["fla", "ca11", "scotus", "fladistctapp", "flsd", "flcirct"])
@pytest.mark.parametrize("signal", [NO_SIGNAL, UNKNOWN, FLAGGED])
def test_explanation_is_template_only(court, signal):
    [r] = rerank([cand(1, court, good_law=signal, fl_district=1)], ISSUE)
    for text in (r.authority_note, r.assessment.note, r.excerpt.label):
        _fragments(text)
        assert SECRET not in text and "Example" not in text


def test_explanation_covers_every_enum_member():
    assert set(tpl.STANCE_TEMPLATES) == set(Stance)
    assert set(tpl.GOOD_LAW_TEMPLATES) == set(GoodLawStatus)
    from casescout.domain import BasisCode, BindingStatus, ConditionCode

    assert set(tpl.STATUS_TEMPLATES) == set(BindingStatus)
    assert set(tpl.BASIS_TEMPLATES) == set(BasisCode)
    assert set(tpl.CONDITION_TEMPLATES) == set(ConditionCode)
    assert (
        len(_ALL_FRAGMENTS)
        == sum(
            len(t)
            for t in (
                tpl.STANCE_TEMPLATES,
                tpl.FRAMING_TEMPLATES,
                tpl.STATUS_TEMPLATES,
                tpl.BASIS_TEMPLATES,
                tpl.CONDITION_TEMPLATES,
                tpl.GOOD_LAW_TEMPLATES,
            )
        )
        + 3
    )  # excerpt, plurality, nested; no two templates are identical


def test_explanation_renders_conditions_of_the_assessment():
    pardo = cand(1, "fladistctapp", fl_district=1)
    [r] = rerank([pardo], ISSUE)
    assert tpl.CONDITION_TEMPLATES[r.binding.conditions[0]] in r.authority_note
    assert tpl.authority_note(r.binding, GoodLawStatus.UNKNOWN) == " ".join(
        [
            tpl.STATUS_TEMPLATES[r.binding.status],
            tpl.BASIS_TEMPLATES[r.binding.basis],
            *(tpl.CONDITION_TEMPLATES[c] for c in r.binding.conditions),
            tpl.GOOD_LAW_TEMPLATES[GoodLawStatus.UNKNOWN],
        ]
    )


def test_explanation_never_says_good_law_or_gives_advice():
    for text in _ALL_FRAGMENTS:
        lowered = text.lower()
        assert "is good law" not in lowered and "still good" not in lowered
        assert "should" not in lowered and "legal advice" not in lowered


# -- candidate validation / helpers ---------------------------------------------------------------


def test_candidate_without_a_verified_passage_is_rejected():
    good = cand(1)
    no_passage = good.stance.model_copy(update={"passage": None})
    with pytest.raises(ValueError, match="passage"):
        RerankCandidate(case=good.case, stance=no_passage, good_law=NO_SIGNAL, rrf=0.5)


def test_candidate_cluster_mismatch_is_rejected():
    good = cand(1)
    with pytest.raises(ValueError, match="cluster_id"):
        RerankCandidate(case=cand(2).case, stance=good.stance, good_law=NO_SIGNAL, rrf=0.5)


@pytest.mark.parametrize("rrf", [-0.01, 1.01])
def test_unnormalized_rrf_is_rejected(rrf):
    good = cand(1)
    with pytest.raises(ValueError, match="rrf"):
        RerankCandidate(case=good.case, stance=good.stance, good_law=NO_SIGNAL, rrf=rrf)


def test_normalize_rrf():
    assert normalize_rrf([0.04, 0.02, 0.01]) == [1.0, 0.5, 0.25]
    assert normalize_rrf([]) == []
    assert normalize_rrf([0.0, 0.0]) == [0.0, 0.0]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_normalize_rrf_rejects_non_finite_scores(bad):
    with pytest.raises(ValueError, match="finite"):
        normalize_rrf([0.02, bad])


def test_normalize_rrf_rejects_negative_scores():
    with pytest.raises(ValueError, match="non-negative"):
        normalize_rrf([0.02, -0.01])


def test_unpublished_sister_dca_does_not_outrank_unpublished_own_district_dca_in_rerank():
    dca_forum = Forum(system=CourtSystem.FLORIDA, level=CourtLevel.APPELLATE, fl_district=3)
    issue = Issue(
        law_type=LawType.FLORIDA,
        forum=dca_forum,
        user_side=UserSide.PLAINTIFF,
        forum_provenance=ForumProvenance.USER_SELECTED,
    )
    from casescout.domain import PrecedentialStatus

    unpub = {"status": PrecedentialStatus.UNPUBLISHED}
    sister = cand(1, "fladistctapp", fl_district=1, **unpub)
    own = cand(2, "fladistctapp", fl_district=3, **unpub)
    published_sister = cand(3, "fladistctapp", fl_district=1, relevance=0.8, rrf=0.5)
    ranked = rerank([sister, own, published_sister], issue)
    assert ranked[0].case.cluster_id == 3  # published sister (0.40) beats both unpublished (0.20)
    assert {r.score_breakdown[ScoreComponent.AUTHORITY] for r in ranked[1:]} == {0.20}
