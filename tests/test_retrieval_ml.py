"""The §6.1 contract suite on Chroma + the real embedder. Needs the ``[ml]`` extra; skipped in CI."""

from __future__ import annotations

import pytest

from casescout.store import MetadataStore
from retrieval_helpers import assert_contract

pytestmark = pytest.mark.ml


def test_contract_on_chroma_and_bge(tmp_path):
    pytest.importorskip("chromadb")
    pytest.importorskip("sentence_transformers")
    from casescout.store import BgeEmbedder, ChromaVectorStore

    embedder = BgeEmbedder(cache_dir=tmp_path / "hf")
    vectors = ChromaVectorStore(tmp_path / "chroma", embedder)
    with MetadataStore(tmp_path / "casescout.sqlite3") as store:
        assert_contract(store, vectors, embedder)


def test_contract_on_chroma_with_hashing_embedder(tmp_path):
    pytest.importorskip("chromadb")
    from casescout.store import ChromaVectorStore, HashingEmbedder

    embedder = HashingEmbedder()
    vectors = ChromaVectorStore(tmp_path / "chroma", embedder)
    with MetadataStore(tmp_path / "casescout.sqlite3") as store:
        assert_contract(store, vectors, embedder)
