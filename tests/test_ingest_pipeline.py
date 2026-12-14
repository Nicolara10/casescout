"""End-to-end ingest with a fake CourtListener, HashingEmbedder and InMemoryVectorStore."""

from __future__ import annotations

from datetime import date

import pytest

from casescout.domain import (
    ATTRIBUTION_VERSION,
    AttributionOutcome,
    PrecedentialStatus,
    WritingBasis,
    eligible_spans,
)
from casescout.ingest import IngestReport, Seed, run_ingest
from casescout.sources import IngestCapability, MissingTokenError, SourceError
from casescout.store import HashingEmbedder, InMemoryVectorStore, MetadataStore
from ingest_helpers import FakeCourtListener, make_hit, opinion_dto, paragraphs

IMMUNITY = paragraphs(
    "PER CURIAM.",
    "The officer used force during the arrest and now asserts qualified immunity. "
    "Qualified immunity shields government officials from damages unless the conduct violated "
    "clearly established law. The excessive force claim fails because the right was not clearly "
    "established at the time.",
    "SMITH, J., dissenting.",
    "I dissent. A reasonable officer would have known the force was excessive, and the "
    "majority gives the badge too much protection.",
)
INSURER = paragraphs(
    "The insurer acted in bad faith by refusing to settle within the policy limits. An excess "
    "judgment followed, and the insured may recover the amount above the limits from the insurer."
)
JURISDICTION = paragraphs(
    "The long-arm statute reaches the nonresident defendant only where the cause of action "
    "arises from business operated in the state. Personal jurisdiction therefore failed."
)
BONNER_ERA = paragraphs(
    "The statute of limitations was tolled while the plaintiff pursued the administrative remedy."
)
LATE_CA5 = paragraphs("A 1985 Fifth Circuit decision that must never be stored.")


def corpus():
    hits = [
        make_hit(
            1001,
            court_id="ca11",
            name="Smith v. City",
            opinion_ids=(5001, 5002),
            citation=("123 F.3d 456", "999 Bogus Rptr. 1"),
            status="Published",
        ),
        make_hit(1002, court_id="fla", name="Doe v. Insurer", opinion_ids=(6001,), status=None),
        make_hit(
            1003,
            court_id="fladistctapp",
            court="Florida District Court of Appeal, Third District",
            name="Roe v. Corp",
            opinion_ids=(7001,),
            status="Unpublished",
        ),
        make_hit(
            1004,
            court_id="ca5",
            date_filed=date(1975, 6, 1),
            name="Old v. Fifth",
            opinion_ids=(8001,),
        ),
        make_hit(
            1005,
            court_id="ca5",
            date_filed=date(1985, 6, 1),
            name="Late v. Fifth",
            opinion_ids=(9001,),
        ),
    ]
    opinions = {
        5001: opinion_dto(5001, 1001, IMMUNITY, "010combined"),
        5002: opinion_dto(5002, 1001, paragraphs("Separate dissent text on force."), "040dissent"),
        6001: opinion_dto(6001, 1002, INSURER, "020lead"),
        7001: opinion_dto(7001, 1003, JURISDICTION, "020lead"),
        8001: opinion_dto(8001, 1004, BONNER_ERA, "020lead"),
        9001: opinion_dto(9001, 1005, LATE_CA5, "020lead"),
    }
    return hits, opinions


SEEDS = [Seed("qualified immunity", ("ca11", "fla", "fladistctapp", "ca5"))]


@pytest.fixture
def env(tmp_path):
    hits, opinions = corpus()
    return {
        "client": FakeCourtListener(hits, opinions),
        "store": MetadataStore(tmp_path / "m.sqlite3"),
        "embedder": HashingEmbedder(),
        "vectors": InMemoryVectorStore(),
        "capability": IngestCapability.issue(),
    }


def ingest(env, seeds=SEEDS, **kwargs) -> IngestReport:
    return run_ingest(seeds, **{**env, **kwargs})


def test_ingest_stores_cases_opinions_chunks_and_vectors(env):
    report = ingest(env)
    store, vectors = env["store"], env["vectors"]
    assert (report.clusters, report.opinions) == (4, 5)
    assert report.chunks == report.embedded == store.count_chunks() == vectors.count() >= 5
    assert report.skipped == 1 and not report.errors and not report.budget_exhausted
    assert {c.cluster_id for c in store.iter_cases()} == {1001, 1002, 1003, 1004}

    case = store.get_case(1001)
    assert case.opinion_ids == [5001, 5002]
    assert [str(c) for c in case.citations] == ["123 F.3d 456"]  # unknown reporter dropped
    assert case.precedential_status is PrecedentialStatus.PUBLISHED
    assert store.cluster_for_opinion(5002) == 1001  # opinion_map


def test_semantic_top_k_query_returns_the_expected_chunk(env):
    """ACCEPTANCE: opinions are chunked, embedded and stored; a semantic top-k query works."""
    ingest(env)
    emb, vectors, store = env["embedder"], env["vectors"], env["store"]

    hits = vectors.query(
        emb.embed_query("police officer excessive force and qualified immunity"), 3
    )
    assert hits[0].metadata["cluster_id"] == 1001
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    chunk = store.get_chunk(hits[0].id)  # the vector id resolves to the stored chunk
    assert chunk is not None and "qualified immunity" in chunk.text.lower()
    assert hits[0].document == chunk.text

    top = vectors.query(emb.embed_query("insurer bad faith excess judgment policy limits"), 1)
    assert top[0].metadata["cluster_id"] == 1002
    top = vectors.query(emb.embed_query("nonresident long-arm statute personal jurisdiction"), 1)
    assert top[0].metadata["cluster_id"] == 1003

    # filters work against ingested metadata
    only_fla = vectors.query(emb.embed_query("qualified immunity"), 5, {"system": "FLORIDA"})
    assert {h.metadata["court_id"] for h in only_fla} == {"fla", "fladistctapp"}
    # the lexical leg finds it too
    assert store.search_chunks("qualified immunity excessive force")[0].cluster_id == 1001


def test_vector_metadata_and_attribution_are_correct(env):
    ingest(env)
    vectors, store = env["vectors"], env["store"]
    everything = vectors.query(env["embedder"].embed_query("officer force dissent"), 50)
    by_id = {h.id: h.metadata for h in everything}

    # combined record with a TYPED dissent sibling (H2): ambiguous, so NOTHING is attributable
    combined = [c for c in store.iter_chunks(opinion_id=5001)]
    assert combined
    op = store.get_opinion(5001)
    assert op.attributable_spans == [] and op.writing_basis is None
    assert op.attribution_outcome is AttributionOutcome.COMBINED_TYPED_SIBLINGS
    assert op.attribution_version == ATTRIBUTION_VERSION
    for c in combined:
        assert c.attributable is False
        assert by_id[c.chunk_id]["attributable"] is False  # vector metadata agrees

    # separate dissent writing: nothing attributable
    assert store.get_opinion(5002).attributable_spans == []
    assert all(not c.attributable for c in store.iter_chunks(opinion_id=5002))
    # lead opinion: all attributable, typed by the source
    assert store.get_opinion(6001).writing_basis is WritingBasis.TYPED_BY_SOURCE
    assert all(c.attributable for c in store.iter_chunks(opinion_id=6001))

    meta = by_id["7001:0"]
    assert meta["fl_district"] == 3 and meta["precedential"] == "Unpublished"
    assert meta["court_id"] == "fladistctapp" and meta["level"] == "APPELLATE"
    assert meta["date_filed"] == 20010203 and meta["opinion_type"] == "020lead"
    assert by_id["6001:0"]["precedential"] == "Unknown" and by_id["6001:0"]["fl_district"] == 0


def test_precedential_status_none_maps_to_unknown(env):
    ingest(env)
    assert env["store"].get_case(1002).precedential_status is PrecedentialStatus.UNKNOWN
    assert env["store"].get_case(1003).precedential_status is PrecedentialStatus.UNPUBLISHED


def test_ca5_cutoff_is_enforced_at_ingest_even_if_the_server_ignores_it(env):
    report = ingest(env)
    store, client = env["store"], env["client"]
    assert store.get_case(1004) is not None  # 1975: in scope
    assert store.get_case(1005) is None  # 1985: never stored
    assert 9001 not in client.fetched  # not even fetched (no budget spent)
    assert store.queue_item(1005) is None
    assert all(c.opinion_ids != [9001] for c in store.iter_cases())
    assert report.skipped >= 1
    # the search itself asked for pre-cutoff ca5 only, on its own query
    ca5 = [q for q in client.queries if q.courts == ("ca5",)]
    assert [str(q.filed_before) for q in ca5] == ["1981-09-30"]
    assert all("ca5" not in q.courts for q in client.queries if q.courts != ("ca5",))
    assert 8001 in client.fetched
    assert not any(
        h.metadata["cluster_id"] == 1005 for h in env["vectors"].query([1.0] + [0.0] * 383, 100)
    )


def test_out_of_scope_courts_and_undated_hits_are_skipped(env):
    env["client"].hits += [
        make_hit(2001, court_id="cand", opinion_ids=(1,)),
        make_hit(2002, court_id="ca11", date_filed=None, opinion_ids=(1,)),
        make_hit(2003, court_id="ca11", name=None, opinion_ids=(1,)),
        make_hit(2004, court_id="ca11", opinion_ids=()),
    ]
    report = ingest(env)
    for cid in (2001, 2002, 2003, 2004):
        assert env["store"].get_case(cid) is None
    # at search: ca5 1985, 2001 (court), 2002 (no date); in the queue: 2003 (no name), 2004 (no ops)
    assert report.skipped == 5
    assert report.clusters == 4 and not report.errors


def test_second_run_skips_done_work(env):
    first = ingest(env)
    client = env["client"]
    fetched_after_first = list(client.fetched)
    snapshot = (env["store"].count_chunks(), env["vectors"].count())
    second = ingest(env)
    assert second.clusters == second.opinions == second.chunks == second.embedded == 0
    assert second.enqueued == 0 and second.queries == first.queries
    assert client.fetched == fetched_after_first  # no opinion fetched twice
    assert (env["store"].count_chunks(), env["vectors"].count()) == snapshot  # no duplicates


def test_reingesting_replaces_rather_than_duplicates(env):
    ingest(env)
    store, vectors = env["store"], env["vectors"]
    n_chunks, n_vectors = store.count_chunks(), vectors.count()
    # force a redo of everything: mark the queue pending again
    store._conn.execute("UPDATE ingest_queue SET status = 'pending'")
    redo = ingest(env)
    assert redo.clusters == 4 and redo.resumed == 4
    assert (store.count_chunks(), vectors.count(), store.count_cases()) == (n_chunks, n_vectors, 4)


def test_a_different_embedder_reembeds_into_its_own_vectors(env):
    ingest(env)
    other_vectors = InMemoryVectorStore()
    report = ingest(env, embedder=HashingEmbedder(64), vectors=other_vectors)
    assert report.clusters == 4 and other_vectors.count() == env["vectors"].count()
    assert report.queries == 2 and report.enqueued == 0  # searched again; all already queued
    assert env["store"].is_done(1001, f"hashing-v1-d64@{other_vectors.store_id}")


def test_budget_exhaustion_returns_a_partial_report_and_resumes(env):
    client = env["client"]
    client.max_calls = 4  # 1 search + 3 opinion fetches, then the daily budget is gone
    partial = ingest(env)
    assert partial.budget_exhausted is True
    assert 0 < partial.clusters < 4
    assert env["store"].count_cases() == partial.clusters  # nothing from the interrupted cluster
    pending_before = env["store"].queue_counts().get("pending", 0)
    assert pending_before >= 1

    client.max_calls = None  # tomorrow's budget
    client.calls = 0
    searches_before = len(client.queries)
    resumed = ingest(env)
    assert not resumed.budget_exhausted
    assert resumed.resumed >= 1 and env["store"].count_cases() == 4
    assert env["store"].queue_counts().get("pending", 0) == 0
    assert len(client.queries) > searches_before  # the seeds are searched again after the drain
    assert partial.clusters + resumed.clusters == 4


def test_budget_exhausted_during_search_stops_cleanly(env):
    env["client"].max_calls = 0
    report = ingest(env)
    assert report.budget_exhausted and report.clusters == 0 and report.queries == 1
    assert env["store"].count_cases() == 0


def test_a_failing_cluster_is_recorded_and_the_run_continues(env):
    env["client"].opinions[6001] = opinion_dto(6001, 4242, INSURER)  # wrong cluster
    report = ingest(env)
    assert report.clusters == 3 and len(report.errors) == 1 and "1002" in report.errors[0]
    assert env["store"].get_case(1002) is None
    item = env["store"].queue_item(1002)
    assert item.status == "error" and item.attempts == 1
    # fixed upstream: the next run retries it
    env["client"].opinions[6001] = opinion_dto(6001, 1002, INSURER)
    fixed = ingest(env)
    assert fixed.clusters == 1 and env["store"].get_case(1002) is not None


def test_retries_are_capped_across_runs(env):
    env["client"].opinions[6001] = opinion_dto(6001, 4242, INSURER)
    for _ in range(5):
        ingest(env)
    assert env["store"].queue_item(1002).attempts == 3  # then it is left alone


def test_missing_opinion_or_text_is_skipped_not_fatal(env):
    del env["client"].opinions[7001]  # NotFound
    env["client"].opinions[6001] = opinion_dto(6001, 1002, "<p> </p>")  # no text
    report = ingest(env)
    assert report.clusters == 2 and not report.errors
    assert env["store"].queue_item(1002).status == "skipped"
    assert env["store"].queue_item(1003).status == "skipped"
    assert report.skipped == 1 + 2


def test_limit_caps_clusters_and_the_rest_waits_in_the_queue(env):
    report = ingest(env, limit=2)
    assert report.clusters == 2 and report.limit_reached
    assert env["store"].count_cases() == 2
    rest = ingest(env)
    assert rest.clusters == 2 and env["store"].count_cases() == 4
    with pytest.raises(ValueError):
        ingest(env, limit=0)


def test_configuration_errors_are_not_swallowed(env):
    class NoToken(FakeCourtListener):
        def search_pages(self, q, *, max_pages=1):
            raise MissingTokenError("COURTLISTENER_API_TOKEN is not set")
            yield  # pragma: no cover

    env["client"] = NoToken([], {})
    with pytest.raises(MissingTokenError):
        ingest(env)


def test_other_search_errors_are_reported_and_the_next_seed_still_runs(env):
    class Flaky(FakeCourtListener):
        def search_pages(self, q, *, max_pages=1):
            if not self.queries:
                self.queries.append(q)
                raise SourceError("503 from search")
            yield from super().search_pages(q, max_pages=max_pages)

    hits, opinions = corpus()
    env["client"] = Flaky(hits, opinions)
    report = ingest(env, seeds=[Seed("a", ("ca11",)), Seed("b", ("ca11",))])
    assert len(report.errors) == 1 and "503" in report.errors[0]
    assert report.clusters >= 1


def test_operator_seed_queries_require_the_capability(env):
    with pytest.raises(TypeError):
        IngestCapability()  # only the composition root may mint one
    report = ingest(env)
    assert all(
        q.kind == "seed" and q.seed_text == "qualified immunity" for q in env["client"].queries
    )
    assert report.queries == len(env["client"].queries)


# -- M1: done-markers are per model AND per vector store ----------------------------------------


class StableStore(InMemoryVectorStore):
    """Stands in for a persistent store (Chroma): the id survives a new instance."""

    def __init__(self, store_id: str = "chroma:test") -> None:
        super().__init__()
        self.store_id = store_id


def test_memory_store_run_does_not_make_a_later_persistent_run_skip_clusters(env):
    first = ingest(env)  # InMemoryVectorStore: its vectors vanish when the process exits
    assert first.clusters == 4
    assert env["store"].queue_item(1001).embedder.endswith(env["vectors"].store_id)
    assert env["store"].queue_item(1001).embedder.startswith("hashing-v1@memory:")

    persistent = StableStore()
    second = ingest(env, vectors=persistent)  # "chroma" run in a later process
    assert second.clusters == 4 and persistent.count() == env["vectors"].count() > 0
    assert all(h.metadata for h in persistent.query([1.0] + [0.0] * 383, 100))


def test_a_persistent_store_run_is_skipped_by_the_next_run_with_the_same_store(env):
    ingest(env, vectors=StableStore())
    fetched = len(env["client"].fetched)
    again = ingest(env, vectors=StableStore())  # new instance, same persistent store id
    assert again.clusters == 0 and len(env["client"].fetched) == fetched
    other_dir = ingest(env, vectors=StableStore("chroma:elsewhere"))
    assert other_dir.clusters == 4  # a different store directory has no vectors yet


def test_a_new_memory_store_in_a_later_process_reprocesses(env):
    ingest(env)
    later = ingest(env, vectors=InMemoryVectorStore())
    assert later.clusters == 4


def test_reembed_forces_the_selected_model_and_store_to_be_redone(env):
    vectors = StableStore()
    ingest(env, vectors=vectors)
    fetched = len(env["client"].fetched)
    assert ingest(env, vectors=vectors).clusters == 0
    redo = ingest(env, vectors=vectors, reembed=True)
    assert redo.clusters == 4 and redo.resumed == 4
    assert len(env["client"].fetched) > fetched  # the opinions were processed again
    assert vectors.count() == env["store"].count_chunks()  # replaced, not duplicated
    # only the selected model/store is cleared
    other = StableStore("chroma:other")
    ingest(env, vectors=other)
    ingest(env, vectors=vectors, reembed=True)
    assert env["store"].queue_item(1001).embedder == "hashing-v1@chroma:test"


# -- M2: re-ingest removes stale writings --------------------------------------------------------


def _fts_chunk_ids(store, word):
    return {h.chunk_id for h in store.search_chunks(word, limit=50)}


@pytest.mark.parametrize("how", ["not_found", "empty", "dropped_from_hit"])
def test_reingest_removes_stale_opinions_chunks_and_fts_rows(env, how):
    env["client"].opinions[5002] = opinion_dto(
        5002, 1001, paragraphs("A zebracorn dissent."), "040dissent"
    )
    vectors = StableStore()
    ingest(env, vectors=vectors)
    store = env["store"]
    assert store.get_opinion(5002) is not None
    assert _fts_chunk_ids(store, "zebracorn") == {"5002:0"}

    if how == "not_found":
        del env["client"].opinions[5002]
    elif how == "empty":
        env["client"].opinions[5002] = opinion_dto(5002, 1001, "<p> </p>", "040dissent")
    else:  # the cluster now lists only the lead writing
        env["client"].hits[0] = make_hit(
            1001, court_id="ca11", name="Smith v. City", opinion_ids=(5001,)
        )
        ingest(env, vectors=vectors)  # the re-search refreshes the queued hit; done work is kept
    redo = ingest(env, vectors=vectors, reembed=True)
    assert redo.clusters == 4 and not redo.errors

    assert store.get_opinion(5002) is None
    assert list(store.iter_chunks(opinion_id=5002)) == []
    assert _fts_chunk_ids(store, "zebracorn") == set()  # FTS rows went with the cascade
    assert store.get_opinion(5001) is not None
    # lexical and vector legs still agree on exactly the same chunk set
    stored = {c.chunk_id for c in store.iter_chunks()}
    assert {h.id for h in vectors.query([1.0] + [0.0] * 383, 1000)} == stored
    assert (
        store._conn.execute(
            "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH 'zebracorn'"
        ).fetchone()[0]
        == 0
    )


def test_prune_opinions_only_touches_the_given_cluster(env):
    ingest(env)
    store = env["store"]
    assert store.prune_opinions(1001, [5001]) == 1  # drops 5002 only
    assert store.get_opinion(5001) is not None and store.get_opinion(6001) is not None
    assert store.prune_opinions(1001, [5001]) == 0
    assert store.prune_opinions(1002, []) == 1  # nothing to keep: everything of that cluster goes
    assert store.get_case(1002) is not None


# -- M4: fl_district from the opinion caption during ingest --------------------------------------


def _dca_env(env, text, *, court="Florida District Courts of Appeal"):
    env["client"].hits = [
        make_hit(3001, court_id="fladistctapp", court=court, name="A v. B", opinion_ids=(7101,))
    ]
    env["client"].opinions = {7101: opinion_dto(7101, 3001, text, "020lead")}
    return ingest(env)


def test_fl_district_comes_from_the_opinion_caption(env):
    caption = paragraphs(
        "IN THE DISTRICT COURT OF APPEAL OF THE STATE OF FLORIDA THIRD DISTRICT",
        "The trial court erred in denying the motion.",
    )
    report = _dca_env(env, caption)
    assert report.clusters == 1
    assert env["store"].get_case(3001).fl_district == 3
    metas = env["vectors"].query([1.0] + [0.0] * 383, 10)
    assert {h.metadata["fl_district"] for h in metas} == {3}


def test_fl_district_stays_unknown_without_caption_evidence(env):
    report = _dca_env(env, paragraphs("The trial court erred in denying the motion."))
    assert report.clusters == 1
    assert env["store"].get_case(3001).fl_district is None
    assert {h.metadata["fl_district"] for h in env["vectors"].query([1.0] + [0.0] * 383, 10)} == {0}


def test_fl_district_conflicting_captions_fail_to_unknown(env):
    env["client"].hits = [
        make_hit(3001, court_id="fladistctapp", name="A v. B", opinion_ids=(7101, 7102))
    ]
    env["client"].opinions = {
        7101: opinion_dto(7101, 3001, paragraphs("THIRD DISTRICT. Majority."), "020lead"),
        7102: opinion_dto(7102, 3001, paragraphs("FIFTH DISTRICT. Dissent."), "040dissent"),
    }
    ingest(env)
    assert env["store"].get_case(3001).fl_district is None


def test_hit_court_name_still_wins_over_the_caption(env):
    _dca_env(
        env,
        paragraphs("FIFTH DISTRICT. Text of the opinion."),
        court="Florida District Court of Appeal, Fourth District",
    )
    assert env["store"].get_case(3001).fl_district == 4


def test_non_dca_courts_never_get_a_caption_district(env):
    env["client"].hits = [make_hit(3002, court_id="fla", name="A v. B", opinion_ids=(7201,))]
    env["client"].opinions = {
        7201: opinion_dto(7201, 3002, paragraphs("THIRD DISTRICT."), "020lead")
    }
    ingest(env)
    assert env["store"].get_case(3002).fl_district is None


# -- Step 18c (H2): per-writing records, completeness, the heuristic opt-in -----------------------


def sole_combined_env(env, *, listed=(5001,), available=(5001,)):
    """One cluster whose only record(s) are untyped combined opinions."""
    hit = make_hit(2001, court_id="ca11", name="Sole v. Combined", opinion_ids=listed)
    opinions = {i: opinion_dto(i, 2001, IMMUNITY, "010combined") for i in available}
    env["client"] = FakeCourtListener([hit], opinions)
    return env


def test_a_sole_combined_record_is_metadata_only(env):
    ingest(sole_combined_env(env))
    op = env["store"].get_opinion(5001)
    assert op.attributable_spans == [] and op.writing_basis is None
    assert op.attribution_outcome is AttributionOutcome.COMBINED_COMPLETENESS_UNKNOWN
    assert all(not c.attributable for c in env["store"].iter_chunks(opinion_id=5001))
    assert eligible_spans(op) == []


def test_a_sole_combined_record_is_never_authority_and_the_removed_opt_in_is_inert(
    env, monkeypatch
):
    # the former opt-in setting is gone; setting its variable changes nothing (extra env ignored)
    monkeypatch.setenv("CASESCOUT_ALLOW_HEURISTIC_COMBINED_ATTRIBUTION", "true")
    from casescout.config import Settings

    assert not hasattr(Settings(_env_file=None), "allow_heuristic_combined_attribution")
    ingest(sole_combined_env(env))
    assert env["store"].get_opinion(5001).attributable_spans == []
    with pytest.raises(TypeError):
        run_ingest(SEEDS, **env, allow_heuristic_split=True)  # the parameter no longer exists


def test_a_combined_record_whose_sibling_could_not_be_fetched_is_not_certified(env):
    # the cluster lists two writings but only the combined one exists: the other might be a dissent
    ingest(sole_combined_env(env, listed=(5001, 5002), available=(5001,)))
    op = env["store"].get_opinion(5001)
    assert op.attributable_spans == []
    assert op.attribution_outcome is AttributionOutcome.COMBINED_COMPLETENESS_UNKNOWN


def test_each_writing_is_stored_with_its_type_and_author(env):
    hits, opinions = corpus()
    opinions[5002] = opinion_dto(
        5002, 1001, paragraphs("Separate dissent text on force."), "040dissent"
    ).model_copy(update={"author_id": 42, "per_curiam": False})
    env["client"] = FakeCourtListener(hits, opinions)
    ingest(env)
    dissent = env["store"].get_opinion(5002)
    assert (dissent.type, dissent.author_id, dissent.per_curiam) == ("040dissent", 42, False)
    assert dissent.attributable_spans == []  # retained, labelled, never the holding
