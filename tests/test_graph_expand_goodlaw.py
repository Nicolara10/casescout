"""Step 8: graph expansion and the good-law caution signal (no network, no ML)."""

from __future__ import annotations

import sys
from datetime import date

import pytest

import casescout.graph.goodlaw as goodlaw_mod
from casescout.domain import GOOD_LAW_CAUTION, GoodLawSignal, GoodLawStatus, get_courts
from casescout.graph import (
    CitationGraph,
    FakeNegativeTreatmentSearch,
    GoodLawChecker,
    NegTreatmentHit,
    court_can_overrule,
    expand,
)
from casescout.retrieval.filters import SearchFilters
from casescout.sources import BudgetExhausted
from casescout.store import Edge, MetadataStore
from ingest_helpers import make_case, make_opinion, verified


@pytest.fixture
def store(tmp_path):
    with MetadataStore(tmp_path / "m.sqlite3") as s:
        yield s


def add_case(store, cluster_id, court_id="fla", filed=date(1990, 1, 1), text="", **kw):
    """A case with one opinion (id = cluster_id * 10) holding ``text``."""
    oid = cluster_id * 10
    store.upsert_case(
        make_case(cluster_id, court_id=court_id, date_filed=filed, opinion_ids=[oid], **kw)
    )
    store.upsert_opinion(make_opinion(oid, cluster_id, text))
    return oid


def cite(store, citing, cited):
    store.add_edges([Edge(citing * 10, cited * 10)])


# -- expand ---------------------------------------------------------------------------------


@pytest.fixture
def expand_store(store):
    for cid in (1, 2, 3, 4, 5, 6):
        add_case(store, cid)
    add_case(store, 7, court_id="flsd")  # out of scope for the filters below
    add_case(store, 8, court_id="ca5", filed=date(1990, 1, 1))  # after the ca5 cutoff
    add_case(store, 9, court_id="ca5", filed=date(1970, 1, 1))  # before the cutoff: allowed
    # seeds 1 and 2 both lean on 3; 3 leans on 4; 1 also cites 7 and 8 (excluded) and 9.
    for citing, cited in [(1, 3), (2, 3), (3, 4), (1, 7), (2, 7), (1, 8), (1, 9), (5, 3), (6, 3)]:
        cite(store, citing, cited)
    return store


FILTERS = SearchFilters.of(courts={"fla", "fladistctapp", "ca5", "ca11"})


def test_expand_returns_leading_in_scope_authorities(expand_store):
    graph = CitationGraph.from_store(expand_store)
    result = expand(graph, expand_store, [1, 2], FILTERS)
    assert result[0] == 3  # the most-cited authority leads
    assert set(result) == {3, 4, 9}


def test_expand_is_filter_compliant(expand_store):
    graph = CitationGraph.from_store(expand_store)
    result = expand(graph, expand_store, [1, 2], FILTERS)
    assert 7 not in result  # court out of scope (flsd)
    assert 8 not in result  # ca5 filed after the 1981-10-01 cutoff
    for cid in result:
        case = expand_store.get_case(cid)
        d = case.date_filed
        assert FILTERS.permits(
            {"court_id": case.court_id, "date_filed": d.year * 10000 + d.month * 100 + d.day}
        )
    # a date filter is honoured too
    recent = SearchFilters.of(
        courts={"fla", "ca5"}, date_range=(date(1985, 1, 1), date(2000, 1, 1))
    )
    assert set(expand(graph, expand_store, [1, 2], recent)) == {3, 4}


def test_expand_excludes_seeds_caps_at_k_and_is_deterministic(expand_store):
    graph = CitationGraph.from_store(expand_store)
    assert 3 not in expand(graph, expand_store, [1, 2, 3], FILTERS)
    assert len(expand(graph, expand_store, [1, 2], FILTERS, k=2)) == 2
    assert expand(graph, expand_store, [1, 2], FILTERS, k=0) == []
    first = expand(graph, expand_store, [1, 2], FILTERS)
    assert all(expand(graph, expand_store, [2, 1], FILTERS) == first for _ in range(3))


def test_expand_cap_applies_after_filtering(expand_store):
    graph = CitationGraph.from_store(expand_store)
    only_fla = SearchFilters.of(courts={"fla"})
    assert expand(graph, expand_store, [1, 2], only_fla, k=2) == [3, 4]


def test_expand_unknown_or_isolated_seeds_yield_nothing(expand_store):
    graph = CitationGraph.from_store(expand_store)
    assert expand(graph, expand_store, [999], FILTERS) == []
    assert expand(graph, expand_store, [4], FILTERS) == []  # cites nothing
    assert expand(graph, expand_store, [], FILTERS) == []


def test_expand_with_no_edges_is_empty(store):
    add_case(store, 1)
    add_case(store, 2)
    assert expand(CitationGraph.from_store(store), store, [1], FILTERS) == []


def test_expand_falls_back_to_in_degree_when_pagerank_fails(expand_store, monkeypatch):
    # ``casescout.graph.expand`` is the function; reach the module through sys.modules
    monkeypatch.setattr(sys.modules["casescout.graph.expand"], "MAX_ITERATIONS", 0)
    graph = CitationGraph.from_store(expand_store)
    result = expand(graph, expand_store, [1, 2], FILTERS)
    # in-degree among the seeds' reachable cases: 3 (4 citers) > 9 / 4 (1 each; id breaks the tie)
    assert result == [3, 4, 9]


def test_expand_skips_clusters_missing_from_the_store(expand_store):
    graph = CitationGraph.from_store(expand_store)
    graph.digraph.add_edge(1, 500)  # a graph node with no stored case
    assert 500 not in expand(graph, expand_store, [1], FILTERS)


# -- court authority ordering ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("citing", "target", "expected"),
    [
        ("fla", "fladistctapp", True),
        ("fla", "fla", True),  # recede from its own precedent
        ("fladistctapp", "fladistctapp", True),
        ("fladistctapp", "fla", False),
        ("ca11", "flsd", True),
        ("flsd", "ca11", False),
        ("flsd", "flmd", False),  # peers
        ("flsd", "flsd", True),
        ("ca11", "ca5", True),  # Bonner successor
        ("ca5", "ca11", False),
        ("scotus", "fla", True),  # cross-system: only SCOTUS
        ("scotus", "fladistctapp", True),
        ("ca11", "fla", False),
        ("flsd", "fladistctapp", False),
        ("fla", "ca11", False),
        ("fla", "scotus", False),
        ("nonexistent", "fla", False),
        ("fla", "nonexistent", False),
    ],
)
def test_court_can_overrule_ordering(citing, target, expected):
    assert court_can_overrule(citing, target, get_courts()) is expected


# -- good law: local proximity --------------------------------------------------------------

TARGET_CITE = "Smith v. Jones, 100 So.2d 200 (Fla. 1960)"


def target_case(store, court_id="fladistctapp"):
    store.upsert_case(
        make_case(
            1,
            court_id=court_id,
            name="Smith v. Jones",
            opinion_ids=[10],
            citations=[verified("100", "So. 2d", "200", 1)],
        )
    )
    store.upsert_opinion(make_opinion(10, 1, "The target opinion."))
    return store.get_case(1)


def citing(store, cluster_id, court_id, text, type_="020lead"):
    store.upsert_case(make_case(cluster_id, court_id=court_id, name=f"Citer {cluster_id} v. X"))
    store.upsert_opinion(make_opinion(cluster_id * 10, cluster_id, text, type_))
    cite(store, cluster_id, 1)


def test_local_overrule_from_higher_court_is_possible_negative_with_evidence(store):
    case = target_case(store)
    text = f"We hold that {TARGET_CITE}, is overruled to the extent it conflicts."
    citing(store, 2, "fla", text)
    signal = GoodLawChecker(store).check(case)
    assert signal.status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT
    assert signal.method == "heuristic-v1"
    (span,) = signal.evidence
    assert (span.cluster_id, span.opinion_id) == (2, 20)
    assert span.text == text[span.start : span.end]
    assert "100 So.2d 200" in span.text and "overruled" in span.text


def test_reporter_spacing_variants_and_case_name_both_locate_the_target(store):
    case = target_case(store)
    citing(store, 2, "fla", "Smith v. Jones was receded from in part today.")
    assert GoodLawChecker(store).check(case).status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT
    citing(store, 3, "fla", "As in 100 So. 2d 200 which we hereby overrule.")
    spans = GoodLawChecker(store).check(case).evidence
    assert {s.cluster_id for s in spans} == {2, 3}


def test_overrule_from_lower_court_does_not_count(store):
    case = target_case(store, court_id="fla")
    citing(store, 2, "fladistctapp", f"We overrule {TARGET_CITE} today.")
    citing(store, 3, "flsd", f"We hereby recede from {TARGET_CITE}.")
    signal = GoodLawChecker(store).check(case)
    assert signal.status is GoodLawStatus.UNKNOWN
    assert signal.evidence == []


def test_non_overrule_phrase_counts_regardless_of_court_rank(store):
    case = target_case(store, court_id="fla")
    citing(store, 2, "flsd", f"{TARGET_CITE} has been disapproved of elsewhere.")
    signal = GoodLawChecker(store).check(case)
    assert signal.status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT
    assert len(signal.evidence) == 1


@pytest.mark.parametrize(
    "phrase", ["abrogated", "quashed", "vacated", "reversed", "superseded by statute"]
)
def test_other_negative_phrases_count(store, phrase):
    case = target_case(store)
    citing(store, 2, "flsd", f"{TARGET_CITE}, {phrase}.")
    assert GoodLawChecker(store).check(case).status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT


def test_phrase_beyond_250_characters_is_not_a_hit(store):
    case = target_case(store)
    far = f"{TARGET_CITE}. " + "x" * 260 + " The earlier ruling was disapproved."
    citing(store, 2, "fla", far)
    assert GoodLawChecker(store).check(case).status is GoodLawStatus.UNKNOWN
    near = f"{TARGET_CITE}. " + "x" * 200 + " The earlier ruling was disapproved."
    citing(store, 3, "fla", near)
    assert GoodLawChecker(store).check(case).status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT


def test_phrase_without_a_target_mention_is_not_a_hit(store):
    case = target_case(store)
    citing(store, 2, "fla", "Some other case was overruled and disapproved.")
    assert GoodLawChecker(store).check(case).status is GoodLawStatus.UNKNOWN


def test_dissent_and_concurrence_are_not_the_courts_treatment(store):
    case = target_case(store)
    citing(store, 2, "fla", f"{TARGET_CITE} should be overruled.", type_="040dissent")
    citing(store, 3, "fla", f"{TARGET_CITE} should be overruled.", type_="030concurrence")
    assert GoodLawChecker(store).check(case).status is GoodLawStatus.UNKNOWN


# -- good law: tri-state --------------------------------------------------------------------


def test_gate_off_without_local_hit_is_unknown_never_no_negative(store):
    case = target_case(store)
    citing(store, 2, "fla", f"{TARGET_CITE} is followed here.")
    signal = GoodLawChecker(store, None).check(case)
    assert signal.status is GoodLawStatus.UNKNOWN
    assert signal.method == "heuristic-v1"


def test_gate_off_with_local_hit_is_possible(store):
    case = target_case(store)
    citing(store, 2, "fla", f"{TARGET_CITE} is overruled.")
    assert GoodLawChecker(store).check(case).status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT


def test_gate_on_both_checks_ran_no_hits_is_no_negative_signal(store):
    case = target_case(store)
    citing(store, 2, "fla", f"{TARGET_CITE} is followed here.")
    remote = FakeNegativeTreatmentSearch()
    signal = GoodLawChecker(store, remote).check(case)
    assert signal.status is GoodLawStatus.NO_NEGATIVE_SIGNAL_FOUND
    assert signal.evidence == []
    assert remote.calls == [(10,)]  # exactly one search, covering the case's opinions


def test_gate_on_unconnected_corpus_still_no_negative_when_nothing_found(store):
    case = target_case(store)  # nobody in our corpus cites it
    status = GoodLawChecker(store, FakeNegativeTreatmentSearch()).check(case).status
    assert status is GoodLawStatus.NO_NEGATIVE_SIGNAL_FOUND


def test_remote_cooccurrence_resolving_to_local_proximity_is_possible(store):
    case = target_case(store)
    # held opinion 20 has no edge to the target, so only the remote hit can lead us to it
    store.upsert_case(make_case(2, court_id="fla", name="Citer v. X"))
    store.upsert_opinion(make_opinion(20, 2, f"{TARGET_CITE} is hereby overruled."))
    remote = FakeNegativeTreatmentSearch({10: [NegTreatmentHit(20, 2)]})
    signal = GoodLawChecker(store, remote).check(case)
    assert signal.status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT
    assert [(s.cluster_id, s.opinion_id) for s in signal.evidence] == [(2, 20)]


def test_remote_hit_and_local_hit_on_same_span_are_deduplicated(store):
    case = target_case(store)
    citing(store, 2, "fla", f"{TARGET_CITE} is overruled.")
    remote = FakeNegativeTreatmentSearch({10: [NegTreatmentHit(20, 2)]})
    assert len(GoodLawChecker(store, remote).check(case).evidence) == 1


def test_unresolvable_cooccurrence_is_unknown_not_no_negative(store):
    case = target_case(store)
    # opinion 999 is not held: the co-occurrence cannot be resolved to proximity
    remote = FakeNegativeTreatmentSearch({10: [NegTreatmentHit(999)]})
    signal = GoodLawChecker(store, remote).check(case)
    assert signal.status is GoodLawStatus.UNKNOWN
    assert signal.evidence == []


def test_cooccurrence_in_held_opinion_without_proximity_is_unknown(store):
    case = target_case(store)
    citing(store, 2, "fla", f"{TARGET_CITE} is followed. " + "x" * 400 + " Another was overruled.")
    remote = FakeNegativeTreatmentSearch({10: [NegTreatmentHit(20, 2)]})
    assert GoodLawChecker(store, remote).check(case).status is GoodLawStatus.UNKNOWN


def test_remote_failure_means_not_checked_so_unknown(store):
    case = target_case(store)
    remote = FakeNegativeTreatmentSearch(error=BudgetExhausted("no calls left"))
    assert GoodLawChecker(store, remote).check(case).status is GoodLawStatus.UNKNOWN


def test_case_without_an_opinion_id_cannot_be_remote_checked(store):
    store.upsert_case(make_case(1, name="Smith v. Jones"))  # no opinions at all
    remote = FakeNegativeTreatmentSearch()
    status = GoodLawChecker(store, remote).check(store.get_case(1)).status
    assert status is GoodLawStatus.UNKNOWN
    assert remote.calls == []


# -- the gate-off contract ------------------------------------------------------------------


def test_gate_off_makes_zero_remote_searches(store, monkeypatch):
    case = target_case(store)
    citing(store, 2, "fla", f"{TARGET_CITE} is followed here.")

    def forbidden(self, opinion_id):
        raise AssertionError("a remote search was issued with the gate off")

    monkeypatch.setattr(FakeNegativeTreatmentSearch, "search", forbidden)
    checker = GoodLawChecker(store, remote=None)
    for _ in range(3):
        assert checker.check(case).status is GoodLawStatus.UNKNOWN


def test_gate_on_issues_exactly_one_search_per_check(store):
    case = target_case(store)
    remote = FakeNegativeTreatmentSearch()
    checker = GoodLawChecker(store, remote)
    checker.check(case)
    assert remote.calls == [(10,)]


def test_goodlaw_module_cannot_reach_the_network_client():
    import casescout.graph.goodlaw as mod

    names = set(vars(mod))
    assert not {"CourtListenerClient", "RemoteQuery", "HttpGateway", "httpx"} & names


# -- invariants -----------------------------------------------------------------------------


def test_status_enum_has_no_good_law_member():
    assert {s.value for s in GoodLawStatus} == {
        "NO_NEGATIVE_SIGNAL_FOUND",
        "POSSIBLE_NEGATIVE_TREATMENT",
        "UNKNOWN",
    }


def test_every_signal_is_heuristic_v1(store):
    case = target_case(store)
    citing(store, 2, "fla", f"{TARGET_CITE} is overruled.")
    signals = [
        GoodLawChecker(store).check(case),
        GoodLawChecker(store, FakeNegativeTreatmentSearch()).check(case),
        GoodLawChecker(store).check(make_case(77, name="Nothing Here v. Anyone")),
    ]
    assert all(isinstance(s, GoodLawSignal) and s.method == "heuristic-v1" for s in signals)


# -- M1: the remote search covers ALL of a case's opinions ---------------------------------------


def test_remote_search_covers_every_opinion_of_the_case(store):
    case = target_case(store)
    store.upsert_opinion(make_opinion(11, 1, "A separate writing of the target case."))
    store.upsert_case(make_case(2, court_id="fla", name="Citer v. X"))
    store.upsert_opinion(make_opinion(20, 2, f"{TARGET_CITE} is hereby overruled."))
    # CourtListener linked the citing opinion to the NON-primary opinion 11
    remote = FakeNegativeTreatmentSearch({11: [NegTreatmentHit(20, 2)]})
    signal = GoodLawChecker(store, remote).check(store.get_case(1))
    assert remote.calls == [(10, 11)]  # still ONE search, with every opinion id
    assert signal.status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT
    assert [(s.cluster_id, s.opinion_id) for s in signal.evidence] == [(2, 20)]
    assert case.cluster_id == 1


# -- M2: inflections -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "phrase",
    [
        "overruling",
        "overrules",
        "receding from",
        "recedes from",
        "disapproving",
        "disapproves",
        "quashing",
        "vacating",
        "reversing",
        "abrogating",
        "abrogates",
        "vacates",
        "reverses",
        "quashes",
    ],
)
def test_inflected_phrases_are_detected_locally(store, phrase):
    case = target_case(store, court_id="fladistctapp")
    citing(store, 2, "fla", f"The court below erred in {phrase} {TARGET_CITE}.")
    assert GoodLawChecker(store).check(case).status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT


def test_local_and_remote_phrase_lists_agree():
    from casescout.sources.remote_query import NEGATIVE_TREATMENT_PHRASES

    for phrase in NEGATIVE_TREATMENT_PHRASES:
        assert goodlaw_mod._PHRASES.fullmatch(phrase.upper()), phrase


# -- M4: the caveat ----------------------------------------------------------------------------


def test_every_signal_carries_the_fixed_caution(store):
    case = target_case(store)
    citing(store, 2, "fla", f"{TARGET_CITE} is overruled.")
    for checker in (GoodLawChecker(store), GoodLawChecker(store, FakeNegativeTreatmentSearch())):
        assert checker.check(case).caution == GOOD_LAW_CAUTION
    assert checker.check(make_case(77, name="Nothing Here v. Anyone")).caution == GOOD_LAW_CAUTION


# -- M5: subsequent history counts from any court; own treatment needs rank -------------------


@pytest.mark.parametrize(
    "history",
    [
        "{c}, overruled by Doe v. Roe, 1 So. 3d 1 (Fla. 2010)",
        "{c}, receded from in Doe v. Roe, 1 So. 3d 1 (Fla. 2010)",
        "{c}, overruled on other grounds, Doe v. Roe",
        "{c}, abrogated by statute as stated in Doe",
        "{c}, superseded by statute as stated in Doe",
    ],
)
def test_lower_court_reporting_subsequent_history_counts(store, history):
    case = target_case(store, court_id="fla")  # a trial court cannot itself overrule fla
    citing(store, 2, "flsd", "As held in " + history.format(c=TARGET_CITE) + ".")
    signal = GoodLawChecker(store).check(case)
    assert signal.status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT
    assert len(signal.evidence) == 1


@pytest.mark.parametrize(
    "own",
    [
        "We overrule {c}.",
        "We hereby recede from {c}.",
        "We overruled {c} today.",
        "This court overrules {c}.",
        "{c} is not good: this Court recedes from it, overruling that case.",
    ],
)
def test_lower_courts_own_overruling_does_not_count(store, own):
    case = target_case(store, court_id="fla")
    citing(store, 2, "flsd", own.format(c=TARGET_CITE))
    assert GoodLawChecker(store).check(case).status is GoodLawStatus.UNKNOWN


def test_higher_courts_own_overruling_counts(store):
    case = target_case(store, court_id="fladistctapp")
    citing(store, 2, "fla", f"We hereby recede from {TARGET_CITE}.")
    assert GoodLawChecker(store).check(case).status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT


# -- M3: hits without an opinion id are unresolved, not dropped -------------------------------


def test_hit_without_citing_opinion_id_is_unresolved_so_unknown(store):
    case = target_case(store)
    remote = FakeNegativeTreatmentSearch({10: [NegTreatmentHit(None)]})
    signal = GoodLawChecker(store, remote).check(case)
    assert signal.status is GoodLawStatus.UNKNOWN
    assert NegTreatmentHit(None).citing_opinion_id is None


def test_a_none_hit_alongside_a_resolved_hit_still_reports_the_evidence(store):
    case = target_case(store)
    citing(store, 2, "fla", f"{TARGET_CITE} is overruled.")
    remote = FakeNegativeTreatmentSearch({10: [NegTreatmentHit(None), NegTreatmentHit(20, 2)]})
    signal = GoodLawChecker(store, remote).check(case)
    assert signal.status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT


# -- minors ------------------------------------------------------------------------------------


def test_expand_accepts_a_generator_of_seeds_and_never_returns_a_seed(store):
    for cid in (1, 2, 3):
        add_case(store, cid)
    cite(store, 1, 2)  # seed 1 cites seed 2: 2 is reachable but is itself a seed
    cite(store, 1, 3)
    cite(store, 3, 1)  # 2-cycle back to seed 1
    graph = CitationGraph.from_store(store)
    result = expand(graph, store, (s for s in [1, 2]), SearchFilters.of(courts={"fla"}))
    assert result == [3]


def test_expand_ranks_only_the_seed_reachable_subgraph(expand_store, monkeypatch):
    for cid in (20, 21, 22):  # a separate component the seeds cannot reach
        add_case(expand_store, cid)
    cite(expand_store, 20, 21)
    cite(expand_store, 21, 22)
    graph = CitationGraph.from_store(expand_store)
    mod = sys.modules["casescout.graph.expand"]
    real = mod._power_iteration
    seen = []

    def spy(digraph, seeds):
        seen.append(set(digraph.nodes))
        return real(digraph, seeds)

    monkeypatch.setattr(mod, "_power_iteration", spy)
    restricted = expand(graph, expand_store, [1, 2], FILTERS)
    assert seen == [{1, 2, 3, 4, 7, 8, 9}]
    full = real(graph.digraph, {1, 2})
    sub = real(graph.digraph.subgraph(seen[0]), {1, 2})
    assert all(abs(full[n] - sub[n]) < 1e-9 for n in sub)
    assert restricted == [3, 4, 9]


def test_scan_cap_on_citing_clusters_gives_unknown_not_clean(store):
    case = target_case(store)
    for cid in (2, 3, 4):
        citing(store, cid, "fla", f"{TARGET_CITE} is followed.")
    citing(store, 5, "fla", f"{TARGET_CITE} is overruled.")  # beyond the cap of 3
    remote = FakeNegativeTreatmentSearch()
    capped = GoodLawChecker(store, remote, max_citing_clusters=3).check(case)
    assert capped.status is GoodLawStatus.UNKNOWN
    assert GoodLawChecker(store, remote).check(case).status is (
        GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT
    )


def test_scan_cap_on_characters_gives_unknown_not_clean(store):
    case = target_case(store)
    citing(store, 2, "fla", f"{TARGET_CITE} is followed.")
    remote = FakeNegativeTreatmentSearch()
    assert GoodLawChecker(store, remote, max_scan_chars=10).check(case).status is (
        GoodLawStatus.UNKNOWN
    )
    assert GoodLawChecker(store, remote).check(case).status is (
        GoodLawStatus.NO_NEGATIVE_SIGNAL_FOUND
    )


def test_case_name_match_is_word_bounded(store):
    case = target_case(store)  # name: "Smith v. Jones"
    citing(store, 2, "fla", "Smith v. Joneses was overruled, and so was Asmith v. Jones.")
    assert GoodLawChecker(store).check(case).status is GoodLawStatus.UNKNOWN
    citing(store, 3, "fla", "Smith v. Jones was overruled.")
    assert GoodLawChecker(store).check(case).status is GoodLawStatus.POSSIBLE_NEGATIVE_TREATMENT


def test_unrecognized_opinion_types_are_not_scanned(store):
    case = target_case(store)
    citing(store, 2, "fla", f"{TARGET_CITE} is overruled.", type_="unrecognized")
    assert GoodLawChecker(store).check(case).status is GoodLawStatus.UNKNOWN


def test_architecture_ml_libs_include_scipy():
    from test_architecture_store_ingest import ML_LIBS

    assert "scipy" in ML_LIBS
