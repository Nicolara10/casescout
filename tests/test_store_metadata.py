from __future__ import annotations

import sqlite3
import stat
from datetime import date

import pytest

from casescout.domain import PrecedentialStatus, Span, WritingBasis
from casescout.store import (
    InMemoryVectorStore,
    MetadataStore,
    StoreError,
    chunk_metadata,
    fts_query,
)
from casescout.store import metadata as metadata_module
from casescout.store.schema import LATEST_VERSION, MIGRATIONS, TABLES
from ingest_helpers import make_case, make_chunk, make_opinion, verified


@pytest.fixture
def store(tmp_path):
    with MetadataStore(tmp_path / "db" / "casescout.sqlite3") as s:
        yield s


def _tables(store: MetadataStore) -> set[str]:
    rows = store._conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table')").fetchall()
    return {r[0] for r in rows}


def _seed_case(store, cluster_id=1, **kwargs):
    case = make_case(cluster_id, opinion_ids=[cluster_id * 10], **kwargs)
    store.upsert_case(case)
    return case


# -- schema / migrations -----------------------------------------------------------------------


def test_schema_creates_every_table_and_registers_courts(store):
    assert set(TABLES) <= _tables(store)
    assert store.schema_version == LATEST_VERSION == len(MIGRATIONS)
    assert {"scotus", "ca11", "ca5", "fla", "fladistctapp", "flnd", "flmd", "flsd"} == set(
        store.court_ids()
    )


def test_database_is_private_and_uses_wal(tmp_path):
    path = tmp_path / "sub" / "m.sqlite3"
    with MetadataStore(path) as s:
        assert s._conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert s._conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_reopening_is_a_no_op(tmp_path):
    path = tmp_path / "m.sqlite3"
    with MetadataStore(path) as s:
        s.upsert_case(make_case(1))
    with MetadataStore(path) as s:
        assert s.schema_version == LATEST_VERSION
        assert s.count_cases() == 1
        versions = s._conn.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0]
        assert versions == LATEST_VERSION


def test_forward_migration_applies_only_new_versions(tmp_path, monkeypatch):
    path = tmp_path / "m.sqlite3"
    with MetadataStore(path) as s:
        s.upsert_case(make_case(1))
    new = LATEST_VERSION + 1
    extra = (new, "ALTER TABLE cases ADD COLUMN note TEXT;")
    monkeypatch.setattr(metadata_module, "MIGRATIONS", (*MIGRATIONS, extra))
    monkeypatch.setattr(metadata_module, "LATEST_VERSION", new)
    with MetadataStore(path) as s:
        assert s.schema_version == new
        cols = [r[1] for r in s._conn.execute("PRAGMA table_info(cases)")]
        assert "note" in cols
        assert s.count_cases() == 1  # data survived


def test_failed_migration_rolls_back_completely(tmp_path, monkeypatch):
    path = tmp_path / "m.sqlite3"
    with MetadataStore(path):
        pass
    bad = (
        LATEST_VERSION + 1,
        "CREATE TABLE half_done (x INTEGER);\nSELECT * FROM no_such_table;",
    )
    monkeypatch.setattr(metadata_module, "MIGRATIONS", (*MIGRATIONS, bad))
    monkeypatch.setattr(metadata_module, "LATEST_VERSION", LATEST_VERSION + 1)
    with pytest.raises(sqlite3.OperationalError):
        MetadataStore(path)
    monkeypatch.undo()
    with MetadataStore(path) as s:
        assert s.schema_version == LATEST_VERSION
        assert "half_done" not in _tables(s)


def test_database_from_a_newer_version_is_refused(tmp_path):
    path = tmp_path / "m.sqlite3"
    with MetadataStore(path) as s:
        s._conn.execute("INSERT INTO schema_version VALUES (99, 'x')")
    with pytest.raises(StoreError, match="newer"):
        MetadataStore(path)


def test_missing_fts5_fails_with_a_clear_error(tmp_path, monkeypatch):
    real_connect = metadata_module.connect_private

    class NoFts:
        def __init__(self, conn):
            self._c = conn

        def execute(self, sql, *args):
            if "fts5" in sql.lower() and sql.startswith("CREATE VIRTUAL"):
                raise sqlite3.OperationalError("no such module: fts5")
            return self._c.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self._c, name)

        def __setattr__(self, name, value):
            if name == "_c":
                object.__setattr__(self, name, value)
            else:
                setattr(self._c, name, value)

    monkeypatch.setattr(metadata_module, "connect_private", lambda p, **k: NoFts(real_connect(p)))
    with pytest.raises(StoreError, match="FTS5"):
        MetadataStore(tmp_path / "m.sqlite3")


# -- cases / citations -------------------------------------------------------------------------


def test_case_round_trip(store):
    cites = [verified("590", "So. 2d", "1", 7), verified("12", "F.3d", "345", 7)]
    case = make_case(
        7,
        court_id="fladistctapp",
        fl_district=3,
        status=PrecedentialStatus.UNKNOWN,
        opinion_ids=[71, 70],
        citations=cites,
    )
    store.upsert_case(case)
    got = store.get_case(7)
    assert got is not None
    assert got.case_name == case.case_name
    assert got.citations == cites  # order preserved
    assert got.fl_district == 3
    assert got.precedential_status is PrecedentialStatus.UNKNOWN
    assert got.opinion_ids == [70, 71]  # via opinion_map, sorted
    assert got.fetched_at == case.fetched_at
    assert got.url == case.url
    assert store.get_case(8) is None


def test_upsert_case_is_idempotent_and_updates(store):
    store.upsert_case(make_case(1, name="Old", citations=[verified("1", "F.3d", "1", 1)]))
    store.upsert_case(make_case(1, name="New", citations=[verified("2", "F.3d", "2", 1)]))
    assert store.count_cases() == 1
    got = store.get_case(1)
    assert got.case_name == "New"
    assert [str(c) for c in got.citations] == ["2 F.3d 2"]


def test_duplicate_citations_are_stored_once(store):
    cite = verified("1", "F.3d", "1", 1)
    store.upsert_case(make_case(1, citations=[cite, cite]))
    assert len(store.get_case(1).citations) == 1


def test_case_upsert_does_not_cascade_delete_children(store):
    _seed_case(store)
    store.upsert_opinion(make_opinion(10, 1, "hello world"))
    store.upsert_chunks(10, [make_chunk(10, 1, 0, "hello world")])
    store.upsert_case(make_case(1, name="Renamed", opinion_ids=[10]))
    assert store.get_opinion(10) is not None
    assert store.count_chunks() == 1


def test_unknown_court_is_rejected_by_foreign_key(store):
    with pytest.raises(sqlite3.IntegrityError):
        store.upsert_case(make_case(1, court_id="nosuchcourt"))


def test_iter_cases_is_ordered(store):
    for cid in (3, 1, 2):
        store.upsert_case(make_case(cid, date_filed=date(2000, 1, cid)))
    assert [c.cluster_id for c in store.iter_cases()] == [1, 2, 3]


# -- opinions / opinion_map --------------------------------------------------------------------


def test_opinion_round_trip_and_opinion_map(store):
    _seed_case(store, 1)
    op = make_opinion(10, 1, "abcdefghij", "020lead", [Span(char_start=2, char_end=8)])
    store.upsert_opinion(op)
    assert store.get_opinion(10) == op
    assert store.get_opinion(10).writing_basis is WritingBasis.TYPED_BY_SOURCE
    assert store.cluster_for_opinion(10) == 1
    assert store.cluster_for_opinion(999) is None
    assert store.get_opinions_for_cluster(1) == [op]
    store.upsert_opinion(make_opinion(10, 1, "replaced", "020lead"))
    assert store.get_opinion(10).text == "replaced"
    assert store.get_opinion(10).attributable_spans == [Span(char_start=0, char_end=8)]
    assert len(store.get_opinions_for_cluster(1)) == 1


def test_opinion_requires_its_case(store):
    with pytest.raises(sqlite3.IntegrityError):
        store.upsert_opinion(make_opinion(10, 404, "orphan"))


# -- chunks / FTS5 -----------------------------------------------------------------------------


def test_chunk_round_trip_and_idempotent_upsert(store):
    _seed_case(store, 1)
    store.upsert_opinion(make_opinion(10, 1, "alpha beta gamma delta"))
    chunks = [make_chunk(10, 1, 0, "alpha beta"), make_chunk(10, 1, 1, "gamma delta", start=11)]
    assert store.upsert_chunks(10, chunks) == 2
    assert store.upsert_chunks(10, chunks) == 2
    assert store.count_chunks() == 2
    assert list(store.iter_chunks(opinion_id=10)) == chunks
    assert list(store.iter_chunks(cluster_id=1)) == chunks
    assert store.get_chunk("10:1") == chunks[1]
    assert store.get_chunk("10:9") is None
    store.upsert_chunks(10, chunks[:1])  # a shorter re-chunk drops the stale tail
    assert store.count_chunks() == 1


def test_chunks_must_belong_to_the_opinion(store):
    _seed_case(store, 1)
    store.upsert_opinion(make_opinion(10, 1, "text"))
    with pytest.raises(ValueError):
        store.upsert_chunks(10, [make_chunk(11, 1, 0, "text")])


def _fts_corpus(store):
    for cid, court in ((1, "ca11"), (2, "fla"), (3, "scotus")):
        _seed_case(store, cid, court_id=court)
        store.upsert_opinion(make_opinion(cid * 10, cid, "x"))
    store.upsert_chunks(
        10,
        [
            make_chunk(
                10, 1, 0, "qualified immunity shields officers from qualified immunity suits"
            ),
            make_chunk(10, 1, 1, "the weather was pleasant"),
        ],
    )
    store.upsert_chunks(20, [make_chunk(20, 2, 0, "qualified privilege for insurers")])
    store.upsert_chunks(30, [make_chunk(30, 3, 0, "immunity of the sovereign")])


def test_fts5_bm25_ranking(store):
    _fts_corpus(store)
    hits = store.search_chunks("qualified immunity")
    assert [h.chunk_id for h in hits] == ["10:0", "20:0", "30:0"]  # both terms x2 > one each
    assert hits[0].score > hits[1].score > 0
    assert hits[0].cluster_id == 1 and hits[0].opinion_id == 10
    assert store.search_chunks("weather")[0].chunk_id == "10:1"
    assert store.search_chunks("qualified immunity", limit=1)[0].chunk_id == "10:0"


def test_fts5_stems_and_ignores_operators(store):
    _fts_corpus(store)
    assert store.search_chunks("officer")[0].chunk_id == "10:0"  # porter: officers -> officer
    for hostile in (
        '"unbalanced',
        "AND OR NOT",
        "NEAR(",
        "a* b:c -d ^e",
        "qualified; DROP TABLE x",
    ):
        store.search_chunks(hostile)  # must not raise
    assert store.search_chunks("") == []
    assert store.search_chunks("!!!") == []


def test_fts5_filters_apply_before_limit(store):
    _fts_corpus(store)
    only_fla = store.search_chunks("qualified immunity", court_ids=["fla"], limit=1)
    assert [h.chunk_id for h in only_fla] == ["20:0"]
    assert store.search_chunks("qualified", court_ids=[]) == []


def test_fts5_attributable_only(store):
    _seed_case(store, 1)
    store.upsert_opinion(make_opinion(10, 1, "x"))
    mine = make_chunk(10, 1, 0, "alpha beta")
    other = mine.model_copy(update={"chunk_id": "10:1", "attributable": False})
    store.upsert_chunks(10, [mine, other])
    assert len(store.search_chunks("alpha")) == 2
    assert [h.chunk_id for h in store.search_chunks("alpha", attributable_only=True)] == ["10:0"]


def test_fts_index_follows_replacement_and_cascade(store):
    _fts_corpus(store)
    store.upsert_chunks(10, [make_chunk(10, 1, 0, "entirely different words")])
    assert store.search_chunks("weather") == []
    assert store.search_chunks("different")[0].chunk_id == "10:0"
    store._conn.execute("DELETE FROM cases WHERE cluster_id = 1")  # cascades to chunks
    assert store.search_chunks("different") == []
    assert store.count_chunks() == 2


def test_fts_query_builder():
    assert fts_query("Qualified Immunity!") == '"qualified" OR "immunity"'
    assert fts_query("a a a") == '"a"'
    assert fts_query("   ") is None
    assert len(fts_query(" ".join(f"w{i}" for i in range(100))).split(" OR ")) == 32


# -- transactions / queue ----------------------------------------------------------------------


def test_transaction_rolls_back_on_error_and_nests(store):
    with pytest.raises(RuntimeError), store.transaction():
        store.upsert_case(make_case(1))
        with store.transaction():
            store.upsert_case(make_case(2))
        raise RuntimeError("boom")
    assert store.count_cases() == 0
    with store.transaction(), store.transaction():
        store.upsert_case(make_case(3))
    assert store.count_cases() == 1


def test_ingest_queue_lifecycle(store):
    assert store.enqueue(1, '{"a":1}', "seed") is True
    assert store.enqueue(1, '{"a":2}', "other") is False  # not new; the newest payload is kept
    assert store.queue_item(1).payload == '{"a":2}'
    assert store.queue_item(1).seed_key == "seed" and store.queue_item(1).status == "pending"
    assert [i.cluster_id for i in store.claimable("m")] == [1]
    store.mark_done(1, "m")
    store.enqueue(1, '{"a":3}')  # a re-search refreshes the payload but never undoes done work
    assert store.queue_item(1).payload == '{"a":3}' and store.queue_item(1).status == "done"
    assert store.is_done(1, "m") and not store.is_done(1, "other-model")
    assert store.claimable("m") == []
    assert [i.cluster_id for i in store.claimable("other-model")] == [1]  # re-embed for new model

    store.enqueue(2, "{}")
    for _ in range(3):
        store.mark_error(2, "boom")
    assert store.queue_item(2).attempts == 3
    assert store.claimable("m") == []  # retries exhausted
    store.enqueue(3, "{}")
    store.mark_skipped(3, "no text")
    assert store.claimable("m") == []
    assert store.queue_counts() == {"done": 1, "error": 1, "skipped": 1}


# -- M3: the lexical leg takes the same hard filters as the vector leg --------------------------


def _filter_corpus(store):
    """Four cases; the best bm25 match for "immunity" is deliberately the one most filters drop."""
    from datetime import date as d

    rows = [
        # cluster, court, filed, status, district, opinion type, text (more "immunity" = better)
        (1, "ca11", d(1995, 5, 5), PrecedentialStatus.PUBLISHED, None, "020lead", "immunity " * 6),
        (2, "fla", d(2005, 6, 6), PrecedentialStatus.PUBLISHED, None, "020lead", "immunity " * 4),
        (
            3,
            "fladistctapp",
            d(2015, 7, 7),
            PrecedentialStatus.UNPUBLISHED,
            3,
            "040dissent",
            "immunity " * 3,
        ),
        (4, "ca5", d(1975, 1, 1), PrecedentialStatus.UNKNOWN, None, "010combined", "immunity " * 2),
    ]
    for cid, court, filed, status, district, otype, text in rows:
        store.upsert_case(
            make_case(
                cid,
                court_id=court,
                date_filed=filed,
                status=status,
                fl_district=district,
                opinion_ids=[cid * 10],
            )
        )
        store.upsert_opinion(make_opinion(cid * 10, cid, text.strip(), otype))
        chunk = make_chunk(cid * 10, cid, 0, text.strip())
        store.upsert_chunks(cid * 10, [chunk.model_copy(update={"attributable": cid != 3})])


def _ids(store, where, **kw):
    return [h.cluster_id for h in store.search_chunks("immunity", where=where, **kw)]


def test_search_chunks_applies_where_before_ranking_and_limit(store):
    _filter_corpus(store)
    assert _ids(store, None) == [1, 2, 3, 4]  # bm25 order, nothing filtered
    # the top bm25 hit (cluster 1) is excluded; limit=1 must return the best REMAINING chunk
    assert _ids(store, {"system": "FLORIDA"}, limit=1) == [2]
    assert _ids(store, {"system": "FLORIDA"}) == [2, 3]
    assert _ids(store, {"system": "FEDERAL", "level": "APPELLATE"}) == [1, 4]
    assert _ids(store, {"level": "TRIAL"}) == []
    assert _ids(store, {"court_id": {"$in": ["fla", "ca5"]}}) == [2, 4]
    assert _ids(store, {"court_id": {"$ne": "ca11"}}, limit=1) == [2]


def test_search_chunks_date_filed_is_an_int_yyyymmdd_range(store):
    _filter_corpus(store)
    assert _ids(store, {"date_filed": {"$gte": 19900101, "$lt": 20100101}}) == [1, 2]
    assert _ids(store, {"date_filed": {"$lt": 19800101}}) == [4]
    assert _ids(store, {"date_filed": {"$gt": 20050606}}) == [3]
    assert _ids(store, {"date_filed": 19950505}) == [1]
    assert _ids(store, {"date_filed": {"$lte": 19950505}}) == [1, 4]


def test_search_chunks_metadata_filters(store):
    _filter_corpus(store)
    assert _ids(store, {"opinion_type": "040dissent"}) == [3]
    assert _ids(store, {"opinion_type": {"$in": ["020lead", "010combined"]}}) == [1, 2, 4]
    assert _ids(store, {"precedential": "Unpublished"}) == [3]
    assert _ids(store, {"precedential": {"$ne": "Published"}}) == [3, 4]
    assert _ids(store, {"fl_district": 3}) == [3]
    assert _ids(store, {"fl_district": 0}) == [1, 2, 4]  # unknown district is 0, as in vectors
    assert _ids(store, {"attributable": False}) == [3]
    assert _ids(store, {"attributable": True}) == [1, 2, 4]
    assert _ids(store, {"cluster_id": 2, "opinion_id": 20}) == [2]
    assert _ids(store, {"cluster_id": 2, "opinion_id": 30}) == []


def test_search_chunks_where_combines_with_shortcuts_and_stays_bm25_ranked(store):
    _filter_corpus(store)
    hits = store.search_chunks(
        "immunity", where={"date_filed": {"$gte": 19900101}}, court_ids=["ca11", "fla"]
    )
    assert [h.cluster_id for h in hits] == [1, 2]
    assert hits[0].score > hits[1].score > 0
    assert _ids(store, {"system": "FLORIDA"}, attributable_only=True) == [2]


def test_search_chunks_rejects_bad_filters_like_the_vector_store(store):
    _filter_corpus(store)
    for bad in (
        {"court": "fla"},  # unknown field
        {"date_filed": {"$regex": "x"}},  # unknown operator
        {"court_id": {"$in": "fla"}},
        {"court_id": {}},
        {"date_filed": "19950505"},  # wrong type
        {"date_filed": {"$gte": True}},
        {"attributable": 1},
        {"court_id": {"$in": [1]}},
    ):
        with pytest.raises(ValueError):
            store.search_chunks("immunity", where=bad)
        with pytest.raises(ValueError):
            InMemoryVectorStore().query([1.0], 1, bad)
    with pytest.raises(ValueError):
        store.search_chunks("", where={"nope": 1})  # validated even for an empty query


def test_lexical_and_vector_legs_agree_on_every_filter(store):
    """The same ``where`` selects the same chunks in SQL and in the vector store."""
    _filter_corpus(store)
    vectors = InMemoryVectorStore()
    for cid in (1, 2, 3, 4):
        case, op = store.get_case(cid), store.get_opinion(cid * 10)
        for chunk in store.iter_chunks(cluster_id=cid):
            vectors.add([chunk.chunk_id], [[1.0, 0.0]], [chunk_metadata(case, op, chunk)], ["x"])
    wheres = [
        {"system": "FLORIDA"},
        {"level": "APPELLATE", "date_filed": {"$gte": 19900101}},
        {"court_id": {"$in": ["fla", "ca5"]}},
        {"opinion_type": {"$ne": "020lead"}},
        {"precedential": "Published", "fl_district": 0},
        {"attributable": False},
        {"date_filed": {"$gt": 19950505, "$lte": 20150707}},
        {"cluster_id": {"$in": [1, 3]}},
    ]
    for where in wheres:
        lexical = {h.chunk_id for h in store.search_chunks("immunity", where=where)}
        semantic = {h.id for h in vectors.query([1.0, 0.0], 10, where)}
        assert lexical == semantic, where
