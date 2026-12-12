from __future__ import annotations

import math
import subprocess
import sys
from datetime import date

import pytest

from casescout.domain import PrecedentialStatus
from casescout.store import (
    FILTER_FIELDS,
    HashingEmbedder,
    InMemoryVectorStore,
    chunk_metadata,
    collection_name,
    to_chroma_where,
)
from casescout.store.embedder import Embedder, hf_model_slug
from ingest_helpers import make_case, make_chunk, make_opinion


def _norm(v):
    return math.sqrt(sum(x * x for x in v))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


# -- HashingEmbedder ---------------------------------------------------------------------------


def test_hashing_embedder_is_deterministic_across_instances_and_processes():
    text = "The officer is entitled to qualified immunity."
    a = HashingEmbedder().embed_query(text)
    assert a == HashingEmbedder().embed_query(text) == HashingEmbedder().embed_documents([text])[0]
    code = (
        "from casescout.store import HashingEmbedder;"
        f"v = HashingEmbedder().embed_query({text!r});"
        "print(repr(v[:6]), sum(abs(x) for x in v))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == f"{a[:6]!r} {sum(abs(x) for x in a)}"  # PYTHONHASHSEED-independent


def test_hashing_embedder_dim_norm_and_protocol():
    emb = HashingEmbedder()
    assert isinstance(emb, Embedder)
    assert emb.dim == 384 and emb.model_name == "hashing-v1"
    vecs = emb.embed_documents(["alpha beta gamma", "delta epsilon"])
    assert [len(v) for v in vecs] == [384, 384]
    assert all(abs(_norm(v) - 1.0) < 1e-9 for v in vecs)
    assert HashingEmbedder(64).dim == 64 and HashingEmbedder(64).model_name == "hashing-v1-d64"
    assert len(HashingEmbedder(64).embed_query("hello world")) == 64
    with pytest.raises(ValueError):
        HashingEmbedder(2)


def test_hashing_embedder_empty_and_stopword_text_is_the_zero_vector():
    emb = HashingEmbedder()
    assert emb.embed_query("") == [0.0] * 384
    assert emb.embed_query("the of and") == [0.0] * 384
    assert emb.embed_documents([]) == []


def test_hashing_embedder_similarity_tracks_word_overlap():
    emb = HashingEmbedder()
    q = emb.embed_query("qualified immunity for police officers")
    close = emb.embed_query("police officers receive qualified immunity from suit")
    far = emb.embed_query("the contract required payment of damages upon breach")
    assert _dot(q, close) > 0.4 > _dot(q, far)
    assert _dot(q, q) == pytest.approx(1.0)


def test_negation_is_not_a_stopword():
    emb = HashingEmbedder()
    assert emb.embed_query("not liable") != emb.embed_query("liable")


# -- InMemoryVectorStore -----------------------------------------------------------------------


def _meta(**over):
    base = {
        "cluster_id": 1,
        "opinion_id": 10,
        "court_id": "ca11",
        "system": "FEDERAL",
        "level": "APPELLATE",
        "date_filed": 20010203,
        "precedential": "Published",
        "opinion_type": "020lead",
        "fl_district": 0,
        "attributable": True,
    }
    base.update(over)
    return base


@pytest.fixture
def vs():
    """Four unit vectors in 3-D with known cosines to the query (1, 0, 0)."""
    store = InMemoryVectorStore()
    store.add(
        ["a", "b", "c", "d"],
        [[1, 0, 0], [0.8, 0.6, 0], [0, 1, 0], [-1, 0, 0]],
        [
            _meta(cluster_id=1, court_id="ca11", date_filed=19900101, attributable=True),
            _meta(
                cluster_id=2,
                court_id="fla",
                system="FLORIDA",
                level="SUPREME",
                date_filed=20050505,
                attributable=False,
            ),
            _meta(cluster_id=3, court_id="ca5", date_filed=19750101, fl_district=0),
            _meta(
                cluster_id=4,
                court_id="fladistctapp",
                system="FLORIDA",
                level="APPELLATE",
                date_filed=20100101,
                fl_district=3,
            ),
        ],
        ["doc a", "doc b", "doc c", "doc d"],
    )
    return store


def test_cosine_top_k_order_scores_and_payload(vs):
    hits = vs.query([2, 0, 0], k=3)  # un-normalized query: cosine ignores magnitude
    assert [h.id for h in hits] == ["a", "b", "c"]
    assert [round(h.score, 6) for h in hits] == [1.0, 0.8, 0.0]
    assert hits[0].document == "doc a" and hits[0].metadata["court_id"] == "ca11"
    assert [h.id for h in vs.query([1, 0, 0], k=10)] == ["a", "b", "c", "d"]
    assert vs.query([1, 0, 0], k=0) == []
    assert vs.count() == 4


def test_equality_filters_are_applied_before_ranking(vs):
    assert [h.id for h in vs.query([1, 0, 0], 2, {"court_id": "fla"})] == ["b"]
    assert [h.id for h in vs.query([1, 0, 0], 4, {"system": "FLORIDA"})] == ["b", "d"]
    assert [h.id for h in vs.query([1, 0, 0], 4, {"level": "APPELLATE"})] == ["a", "c", "d"]
    assert [h.id for h in vs.query([1, 0, 0], 4, {"attributable": False})] == ["b"]
    assert [h.id for h in vs.query([1, 0, 0], 4, {"fl_district": 3})] == ["d"]
    assert [h.id for h in vs.query([1, 0, 0], 4, {"cluster_id": 3})] == ["c"]
    # the nearest chunk ("a") is excluded and must not leak into a top-1 result
    assert [h.id for h in vs.query([1, 0, 0], 1, {"court_id": {"$in": ["fla", "ca5"]}})] == ["b"]


def test_range_filters_on_date_filed(vs):
    window = {"date_filed": {"$gte": 19800101, "$lt": 20060101}}
    assert [h.id for h in vs.query([1, 0, 0], 4, window)] == ["a", "b"]
    assert [h.id for h in vs.query([1, 0, 0], 4, {"date_filed": {"$lt": 19800101}})] == ["c"]
    assert [h.id for h in vs.query([1, 0, 0], 4, {"date_filed": {"$gt": 20050505}})] == ["d"]
    assert [h.id for h in vs.query([1, 0, 0], 4, {"date_filed": {"$lte": 19900101}})] == ["a", "c"]


def test_combined_filters_are_anded(vs):
    where = {"system": "FEDERAL", "date_filed": {"$gte": 19800101}, "attributable": True}
    assert [h.id for h in vs.query([1, 0, 0], 4, where)] == ["a"]
    assert vs.query([1, 0, 0], 4, {"court_id": "fla", "attributable": True}) == []
    assert [h.id for h in vs.query([1, 0, 0], 4, {"court_id": {"$ne": "ca11"}})] == ["b", "c", "d"]


def test_filter_validation_rejects_typos(vs):
    with pytest.raises(ValueError, match="unknown filter field"):
        vs.query([1, 0, 0], 1, {"court": "fla"})
    with pytest.raises(ValueError, match="operator"):
        vs.query([1, 0, 0], 1, {"date_filed": {"$regex": "x"}})
    with pytest.raises(ValueError):
        vs.query([1, 0, 0], 1, {"court_id": {"$in": "fla"}})
    with pytest.raises(ValueError):
        vs.query([1, 0, 0], 1, {"court_id": {}})


def test_add_is_idempotent_and_delete_by_cluster(vs):
    vs.add(["a"], [[0, 0, 1]], [_meta(cluster_id=1)], ["doc a2"])
    assert vs.count() == 4
    assert vs.query([0, 0, 1], 1)[0].id == "a" and vs.query([0, 0, 1], 1)[0].document == "doc a2"
    vs.delete_cluster(1)
    assert vs.count() == 3 and "a" not in {h.id for h in vs.query([1, 0, 0], 10)}
    vs.delete(["b", "zzz"])
    assert vs.count() == 2


def test_input_validation(vs):
    with pytest.raises(ValueError, match="dimension"):
        vs.add(["x"], [[1, 0]], [_meta()], ["d"])
    with pytest.raises(ValueError, match="dimension"):
        vs.query([1, 0], 1)
    with pytest.raises(ValueError, match="same length"):
        vs.add(["x", "y"], [[1, 0, 0]], [_meta()], ["d"])
    with pytest.raises(ValueError, match="unknown metadata"):
        vs.add(["x"], [[1, 0, 0]], [{"bogus": 1}], ["d"])
    assert InMemoryVectorStore().query([1, 2], 3) == []


def test_zero_query_vector_scores_zero_without_crashing(vs):
    assert all(h.score == 0.0 for h in vs.query([0, 0, 0], 4))


def test_semantic_ranking_with_the_hashing_embedder():
    emb = HashingEmbedder()
    texts = {
        "immunity": "Officers are shielded by qualified immunity from damages for excessive force.",
        "contract": "A breach of contract entitles the plaintiff to expectation damages.",
        "venue": "Venue is proper where a substantial part of the events occurred.",
    }
    store = InMemoryVectorStore()
    ids = list(texts)
    store.add(
        ids,
        emb.embed_documents(list(texts.values())),
        [_meta(cluster_id=i + 1) for i in range(3)],
        list(texts.values()),
    )
    top = store.query(emb.embed_query("police officer excessive force qualified immunity"), 2)
    assert top[0].id == "immunity" and top[0].score > top[1].score


# -- metadata, translation, names --------------------------------------------------------------


def test_chunk_metadata_has_exactly_the_filter_fields():
    case = make_case(
        5,
        court_id="fladistctapp",
        date_filed=date(1999, 12, 31),
        status=PrecedentialStatus.UNKNOWN,
        fl_district=None,
    )
    op = make_opinion(50, 5, "text", "040dissent")
    chunk = make_chunk(50, 5, 0, "text").model_copy(update={"attributable": False})
    meta = chunk_metadata(case, op, chunk)
    assert set(meta) == set(FILTER_FIELDS)
    assert meta["date_filed"] == 19991231
    assert meta["fl_district"] == 0  # unknown is 0, never None
    assert (meta["system"], meta["level"]) == ("FLORIDA", "APPELLATE")
    assert meta["attributable"] is False and meta["opinion_type"] == "040dissent"
    assert meta["precedential"] == "Unknown"
    assert all(v is not None for v in meta.values())


def test_to_chroma_where_translation():
    assert to_chroma_where(None) is None
    assert to_chroma_where({}) is None
    assert to_chroma_where({"court_id": "fla"}) == {"court_id": {"$eq": "fla"}}
    assert to_chroma_where({"court_id": "fla", "date_filed": {"$gte": 1, "$lt": 9}}) == {
        "$and": [
            {"court_id": {"$eq": "fla"}},
            {"date_filed": {"$gte": 1}},
            {"date_filed": {"$lt": 9}},
        ]
    }
    with pytest.raises(ValueError):
        to_chroma_where({"nope": 1})


def test_collection_name_embeds_the_model_name():
    assert collection_name("bge-small-en-v1.5") == "opinion_chunks__bge-small-en-v1.5"
    assert collection_name(HashingEmbedder().model_name) == "opinion_chunks__hashing-v1"
    assert collection_name("a") != collection_name("b")
    assert hf_model_slug("BAAI/bge-small-en-v1.5") == "bge-small-en-v1.5"
    with pytest.raises(ValueError):
        collection_name("bad/name")
    with pytest.raises(ValueError):
        collection_name("x" * 80)
    with pytest.raises(ValueError):
        hf_model_slug("org/we ird")


def test_importing_store_does_not_load_ml_libraries():
    code = (
        "import sys, casescout.store, casescout.ingest;"
        "bad = [m for m in ('chromadb','sentence_transformers','torch','numpy') if m in sys.modules];"
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


def test_in_memory_stores_have_distinct_ids_so_they_never_look_persistent():
    a, b = InMemoryVectorStore(), InMemoryVectorStore()
    assert a.store_id != b.store_id and a.store_id.startswith("memory:")
