"""Tests that need the ``[ml]`` extra (sentence-transformers, chromadb). Skipped in CI."""

from __future__ import annotations

import math

import pytest

from casescout.store import ChromaVectorStore, HashingEmbedder, collection_name

pytestmark = pytest.mark.ml


def _meta(cluster_id: int, **over):
    base = {
        "cluster_id": cluster_id,
        "opinion_id": cluster_id * 10,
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


@pytest.fixture(scope="module")
def bge(tmp_path_factory):
    pytest.importorskip("sentence_transformers")
    from casescout.store import BgeEmbedder

    return BgeEmbedder(cache_dir=tmp_path_factory.mktemp("hf"))


def test_bge_embeds_normalized_384_vectors(bge):
    assert bge.dim == 384 and bge.model_name == "bge-small-en-v1.5"
    docs = bge.embed_documents(["Qualified immunity protects officers.", "Breach of contract."])
    assert [len(v) for v in docs] == [384, 384]
    assert all(abs(math.sqrt(sum(x * x for x in v)) - 1.0) < 1e-3 for v in docs)
    assert bge.embed_documents([]) == []


def test_bge_query_prefix_changes_the_query_vector(bge):
    text = "qualified immunity"
    assert bge.embed_query(text) != bge.embed_documents([text])[0]


def test_bge_is_actually_semantic(bge):
    q = bge.embed_query("a police officer used too much force")
    near, far = bge.embed_documents(
        [
            "The defendant officer is shielded by qualified immunity from the excessive force claim.",
            "The lease required the tenant to pay rent on the first of each month.",
        ]
    )
    dot = lambda a, b: sum(x * y for x, y in zip(a, b, strict=True))  # noqa: E731
    assert dot(q, near) > dot(q, far)


def test_chroma_add_query_filter_delete(tmp_path):
    pytest.importorskip("chromadb")
    emb = HashingEmbedder()
    store = ChromaVectorStore(tmp_path / "chroma", emb)
    assert store.collection_name == collection_name(emb.model_name)
    texts = ["qualified immunity officer force", "breach of contract damages", "venue statute"]
    store.add(
        ["1:0", "2:0", "3:0"],
        emb.embed_documents(texts),
        [_meta(1), _meta(2, court_id="fla", system="FLORIDA", date_filed=19900101), _meta(3)],
        texts,
    )
    store.add(["1:0"], emb.embed_documents(texts[:1]), [_meta(1)], texts[:1])  # idempotent
    assert store.count() == 3
    hits = store.query(emb.embed_query("officer qualified immunity"), 2)
    assert hits[0].id == "1:0" and hits[0].score > hits[1].score
    assert hits[0].document == texts[0] and hits[0].metadata["court_id"] == "ca11"
    florida = store.query(emb.embed_query("officer qualified immunity"), 3, {"court_id": "fla"})
    assert [h.id for h in florida] == ["2:0"]
    ranged = store.query(
        emb.embed_query("contract"), 3, {"date_filed": {"$gte": 19950101}, "system": "FEDERAL"}
    )
    assert "2:0" not in {h.id for h in ranged}
    store.delete_cluster(1)
    assert store.count() == 2
    store.delete(["2:0"])
    assert store.count() == 1


def test_chroma_collection_name_isolates_models_and_persists(tmp_path):
    pytest.importorskip("chromadb")
    first = HashingEmbedder()
    other = HashingEmbedder(64)
    a = ChromaVectorStore(tmp_path / "c", first)
    a.add(["1:0"], first.embed_documents(["alpha beta"]), [_meta(1)], ["alpha beta"])
    b = ChromaVectorStore(tmp_path / "c", other)
    assert a.collection_name == "opinion_chunks__hashing-v1"
    assert b.collection_name == "opinion_chunks__hashing-v1-d64"
    assert b.count() == 0  # vectors from different models never mix
    reopened = ChromaVectorStore(tmp_path / "c", first)
    assert reopened.count() == 1
    with pytest.raises(ValueError, match="dimension"):
        reopened.add(["x"], [[0.1, 0.2]], [_meta(2)], ["x"])


def test_chroma_store_id_is_stable_per_directory(tmp_path):
    pytest.importorskip("chromadb")
    emb = HashingEmbedder()
    a = ChromaVectorStore(tmp_path / "c", emb)
    assert a.store_id == ChromaVectorStore(tmp_path / "c", emb).store_id
    assert a.store_id != ChromaVectorStore(tmp_path / "d", emb).store_id
    assert a.store_id.startswith("chroma:")
