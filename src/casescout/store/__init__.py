"""Local storage: SQLite metadata + FTS5, vector stores, embedders (ARCHITECTURE §3, §5).

Imports only ``casescout.domain``. ``chromadb`` and ``sentence_transformers`` are imported lazily
inside ``ChromaVectorStore`` / ``BgeEmbedder``; importing this package never loads them.
"""

from casescout.store.embedder import BgeEmbedder, Embedder, HashingEmbedder
from casescout.store.metadata import (
    ClusterEdge,
    Edge,
    FtsHit,
    MetadataStore,
    QueueItem,
    StoreError,
    fts_query,
)
from casescout.store.vectors import (
    FILTER_FIELDS,
    ChromaVectorStore,
    InMemoryVectorStore,
    VectorHit,
    VectorStore,
    chunk_metadata,
    collection_name,
    to_chroma_where,
    where_conditions,
)

__all__ = [
    "FILTER_FIELDS",
    "BgeEmbedder",
    "ChromaVectorStore",
    "ClusterEdge",
    "Edge",
    "Embedder",
    "FtsHit",
    "HashingEmbedder",
    "InMemoryVectorStore",
    "MetadataStore",
    "QueueItem",
    "StoreError",
    "VectorHit",
    "VectorStore",
    "chunk_metadata",
    "collection_name",
    "fts_query",
    "to_chroma_where",
    "where_conditions",
]
