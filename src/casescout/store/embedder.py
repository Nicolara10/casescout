"""Embedders: a stdlib-only ``HashingEmbedder`` (default, CI) and the real ``BgeEmbedder``.

Both expose the same interface. ``model_name`` is a filesystem/collection-safe identifier that the
vector store embeds in its collection name, so vectors from different models never mix.

``sentence_transformers`` is imported lazily inside ``BgeEmbedder.__init__`` and nowhere else; CI
installs only ``.[dev]`` and must never import it.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Final, Protocol, runtime_checkable

Vector = list[float]

DEFAULT_DIM: Final = 384  # matches bge-small-en-v1.5
BGE_MODEL: Final = "BAAI/bge-small-en-v1.5"
BGE_QUERY_INSTRUCTION: Final = "Represent this sentence for searching relevant passages: "


@runtime_checkable
class Embedder(Protocol):
    model_name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...


_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
# Function words carry no topical signal in a bag of words; dropping them sharpens cosine scores.
_STOPWORDS: Final = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "of",
        "on",
        "or",
        "our",
        "she",
        "so",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "we",
        "were",
        "which",
        "who",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)
_BIGRAM_WEIGHT: Final = 0.5


@lru_cache(maxsize=200_000)
def _bucket(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    return value % dim, 1.0 if (value >> 63) & 1 else -1.0


class HashingEmbedder:
    """Deterministic feature-hashing bag-of-words embedding. No ML dependencies.

    Lowercased word unigrams (stopwords dropped) plus adjacent-word bigrams are hashed with
    BLAKE2b (stable across processes, unlike ``hash()``) into ``dim`` signed buckets with
    sublinear term weighting, then L2-normalized. It captures lexical overlap, not meaning, which
    is enough to exercise the whole pipeline and for CI; it is not a quality retriever. An
    empty or all-stopword text embeds to the zero vector (cosine 0 with everything).
    """

    def __init__(self, dim: int = DEFAULT_DIM) -> None:
        if dim < 8:
            raise ValueError("dim must be at least 8")
        self.dim = dim
        self.model_name = "hashing-v1" if dim == DEFAULT_DIM else f"hashing-v1-d{dim}"

    def _features(self, text: str) -> dict[str, float]:
        words = [w for w in _TOKEN.findall(text.lower()) if w not in _STOPWORDS]
        counts: dict[str, float] = {}
        for word in words:
            counts[word] = counts.get(word, 0.0) + 1.0
        bigrams: dict[str, float] = {}
        for first, second in zip(words, words[1:], strict=False):
            key = f"{first} {second}"
            bigrams[key] = bigrams.get(key, 0.0) + 1.0
        features = {k: 1.0 + math.log(v) for k, v in counts.items()}
        features.update({k: _BIGRAM_WEIGHT * (1.0 + math.log(v)) for k, v in bigrams.items()})
        return features

    def _embed(self, text: str) -> Vector:
        vec = [0.0] * self.dim
        for feature, weight in self._features(text).items():
            index, sign = _bucket(feature, self.dim)
            vec[index] += sign * weight
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            return vec
        return [x / norm for x in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> Vector:
        return self._embed(text)


def hf_model_slug(hf_name: str) -> str:
    """``BAAI/bge-small-en-v1.5`` -> ``bge-small-en-v1.5`` (safe inside a collection name)."""
    slug = hf_name.rsplit("/", 1)[-1]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", slug):
        raise ValueError(f"cannot derive a safe model name from {hf_name!r}")
    return slug


class BgeEmbedder:
    """``BAAI/bge-small-en-v1.5`` via sentence-transformers (needs the ``[ml]`` extra).

    Documents are embedded as-is; queries get the bge retrieval instruction prefix. Output vectors
    are L2-normalized. ``cache_dir`` is where Hugging Face weights are stored (the first use
    downloads the model: the one documented out-of-band egress, §10.1). ``local_files_only=True``
    (the serving process) forbids it: offline mode, no network.
    """

    def __init__(
        self,
        hf_name: str = BGE_MODEL,
        *,
        cache_dir: Path | str | None = None,
        batch_size: int = 32,
        local_files_only: bool = False,
    ) -> None:
        # ``local_files_only`` (the SERVING process): never contact Hugging Face, not even for a
        # revision check; a missing local model is an error, not a download. INGEST leaves it off
        # so the one documented download (§10.1) can happen.
        if local_files_only:
            import os

            os.environ["HF_HUB_OFFLINE"] = "1"  # read when huggingface_hub is first imported
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            from sentence_transformers import SentenceTransformer  # lazy: [ml] extra only
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise RuntimeError(
                "BgeEmbedder needs the [ml] extra: pip install -e '.[ml]' "
                "(or set CASESCOUT_EMBEDDER=hashing)"
            ) from exc
        self.hf_name = hf_name
        self.model_name = hf_model_slug(hf_name)
        self._batch_size = batch_size
        self._model = SentenceTransformer(
            hf_name,
            cache_folder=str(cache_dir) if cache_dir is not None else None,
            local_files_only=local_files_only,
        )
        # Renamed in sentence-transformers 5; the old name still works on 3.x/4.x.
        get_dim = getattr(
            self._model,
            "get_embedding_dimension",
            getattr(self._model, "get_sentence_embedding_dimension", None),
        )
        dim = get_dim() if get_dim is not None else None
        if not isinstance(dim, int):  # pragma: no cover
            raise RuntimeError("could not determine the embedding dimension")
        self.dim = dim

    def _encode(self, texts: Sequence[str]) -> list[Vector]:
        if not texts:
            return []
        matrix = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(x) for x in row] for row in matrix]

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return self._encode(texts)

    def embed_query(self, text: str) -> Vector:
        return self._encode([BGE_QUERY_INSTRUCTION + text])[0]
