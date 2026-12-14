"""Vector stores: ``InMemoryVectorStore`` (default, CI) and ``ChromaVectorStore`` (real, lazy).

Filters (``where``) use a small subset of Chroma's syntax so the two stores behave identically:
``{"court_id": "ca11", "date_filed": {"$gte": 19900101, "$lt": 20000101}, "attributable": True}``.
A bare value means equality; an operator dict may hold ``$eq $ne $gt $gte $lt $lte $in``; every
key is ANDed. Only the fields in ``FILTER_FIELDS`` are accepted, so a typo can never silently
match everything.
"""

from __future__ import annotations

import hashlib
import heapq
import math
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Protocol, runtime_checkable

from casescout.domain import Case, Chunk, Opinion, get_courts
from casescout.store.embedder import Embedder

Metadata = Mapping[str, str | int | float | bool]
Where = Mapping[str, Any]

FILTER_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "cluster_id",
        "opinion_id",
        "court_id",
        "system",
        "level",
        "date_filed",  # int YYYYMMDD
        "precedential",
        "opinion_type",
        "fl_district",  # 0 = unknown
        "attributable",
    }
)
_OPERATORS: Final = frozenset({"$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in"})
COLLECTION_PREFIX: Final = "opinion_chunks__"


@dataclass(frozen=True, slots=True)
class VectorHit:
    """``score`` is cosine similarity (higher is better)."""

    id: str
    score: float
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)
    document: str | None = None


@runtime_checkable
class VectorStore(Protocol):
    # Identifies WHERE vectors live. The ingest queue keys its done-marker on it (plus the model),
    # so work done into a store that no longer exists (a process-local in-memory store) is redone
    # for the next store instead of being skipped.
    store_id: str

    def add(
        self,
        ids: Sequence[str],
        vectors: Sequence[Sequence[float]],
        metadatas: Sequence[Metadata],
        documents: Sequence[str],
    ) -> None:
        """Insert or replace (idempotent by id)."""

    def query(self, vector: Sequence[float], k: int, where: Where | None = None) -> list[VectorHit]:
        """Top-``k`` by cosine similarity among entries matching ``where``, best first."""

    def delete(self, ids: Sequence[str]) -> None: ...

    def delete_cluster(self, cluster_id: int) -> None: ...

    def update_attributable(self, flags: Mapping[str, bool]) -> None: ...

    def count(self) -> int: ...


def chunk_metadata(
    case: Case, opinion: Opinion, chunk: Chunk
) -> dict[str, str | int | float | bool]:
    """The §5 filter metadata for one chunk. ``fl_district`` is 0 when unknown."""
    court = get_courts().get(case.court_id)
    return {
        "cluster_id": chunk.cluster_id,
        "opinion_id": chunk.opinion_id,
        "court_id": case.court_id,
        "system": court.system.value if court else "",
        "level": court.level.value if court else "",
        "date_filed": case.date_filed.year * 10000
        + case.date_filed.month * 100
        + case.date_filed.day,
        "precedential": case.precedential_status.value,
        "opinion_type": opinion.type,
        "fl_district": case.fl_district or 0,
        "attributable": chunk.attributable,
    }


def collection_name(model_name: str) -> str:
    """``opinion_chunks__{model_name}``, validated against Chroma's naming rules (3-63 chars)."""
    name = COLLECTION_PREFIX + model_name
    if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{1,61})[A-Za-z0-9]", name):
        raise ValueError(f"model name {model_name!r} does not make a valid collection name")
    return name


# -- filter handling -----------------------------------------------------------------------


_INT_FIELDS: Final = frozenset({"cluster_id", "opinion_id", "date_filed", "fl_district"})
_BOOL_FIELDS: Final = frozenset({"attributable"})


def _check_value(key: str, value: Any) -> None:
    """Values must have the field's type, so every store (and the SQL leg) agrees on a match."""
    if key in _BOOL_FIELDS:
        ok = isinstance(value, bool)
    elif key in _INT_FIELDS:
        ok = isinstance(value, int) and not isinstance(value, bool)
    else:
        ok = isinstance(value, str)
    if not ok:
        raise ValueError(f"filter value for {key!r} has the wrong type: {value!r}")


def where_conditions(where: Where | None) -> list[tuple[str, str, Any]]:
    """Normalize ``where`` to ``(field, operator, value)`` triples, validating everything.

    Shared by the vector stores and ``MetadataStore.search_chunks`` so both retrieval legs accept
    exactly the same filters (§6.1): unknown fields, unknown operators and wrongly typed values
    raise ``ValueError``.
    """
    out: list[tuple[str, str, Any]] = []
    for key, spec in (where or {}).items():
        if key not in FILTER_FIELDS:
            raise ValueError(f"unknown filter field: {key!r}")
        if isinstance(spec, Mapping):
            if not spec:
                raise ValueError(f"empty filter for {key!r}")
            for op, value in spec.items():
                if op not in _OPERATORS:
                    raise ValueError(f"unknown filter operator: {op!r}")
                if op == "$in":
                    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
                        raise ValueError("$in takes a list")
                    for item in value:
                        _check_value(key, item)
                else:
                    _check_value(key, value)
                out.append((key, op, value))
        else:
            _check_value(key, spec)
            out.append((key, "$eq", spec))
    return out


def _holds(actual: Any, op: str, value: Any) -> bool:
    try:
        if op == "$eq":
            return bool(actual == value)
        if op == "$ne":
            return bool(actual != value)
        if op == "$gt":
            return bool(actual > value)
        if op == "$gte":
            return bool(actual >= value)
        if op == "$lt":
            return bool(actual < value)
        if op == "$lte":
            return bool(actual <= value)
        return actual in value  # $in
    except TypeError:
        return False


def _matches(meta: Metadata, conditions: Sequence[tuple[str, str, Any]]) -> bool:
    return all(key in meta and _holds(meta[key], op, value) for key, op, value in conditions)


def to_chroma_where(where: Where | None) -> dict[str, Any] | None:
    """Translate our filter to Chroma's syntax (one condition, or an ``$and`` of several)."""
    parts = [{key: {op: value}} for key, op, value in where_conditions(where)]
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else {"$and": parts}


def _check_batch(*seqs: Sequence[Any]) -> int:
    n = len(seqs[0])
    if any(len(s) != n for s in seqs):
        raise ValueError("ids, vectors, metadatas and documents must have the same length")
    return n


# -- in-memory -----------------------------------------------------------------------------


class InMemoryVectorStore:
    """Exact cosine search over a dict. The default for tests; not persistent."""

    def __init__(self) -> None:
        self.store_id = f"memory:{uuid.uuid4().hex[:12]}"  # unique per instance: not persistent
        self._rows: dict[str, tuple[list[float], float, dict[str, Any], str]] = {}
        self._dim: int | None = None

    def add(
        self,
        ids: Sequence[str],
        vectors: Sequence[Sequence[float]],
        metadatas: Sequence[Metadata],
        documents: Sequence[str],
    ) -> None:
        n = _check_batch(ids, vectors, metadatas, documents)
        for i in range(n):
            vec = [float(x) for x in vectors[i]]
            if self._dim is None:
                self._dim = len(vec)
            if len(vec) != self._dim:
                raise ValueError(f"vector has dimension {len(vec)}, expected {self._dim}")
            meta = dict(metadatas[i])
            bad = set(meta) - FILTER_FIELDS
            if bad:
                raise ValueError(f"unknown metadata fields: {sorted(bad)}")
            norm = math.sqrt(sum(x * x for x in vec))
            self._rows[ids[i]] = (vec, norm, meta, documents[i])

    def query(self, vector: Sequence[float], k: int, where: Where | None = None) -> list[VectorHit]:
        conditions = where_conditions(where)
        if k < 1 or not self._rows:
            return []
        q = [float(x) for x in vector]
        if len(q) != self._dim:
            raise ValueError(f"query has dimension {len(q)}, expected {self._dim}")
        qnorm = math.sqrt(sum(x * x for x in q))
        scored: list[tuple[float, str]] = []
        for id_, (vec, norm, meta, _doc) in self._rows.items():
            if not _matches(meta, conditions):  # filters run BEFORE ranking
                continue
            denom = norm * qnorm
            score = sum(a * b for a, b in zip(q, vec, strict=True)) / denom if denom else 0.0
            scored.append((score, id_))
        best = heapq.nsmallest(k, scored, key=lambda s: (-s[0], s[1]))  # ties break on id
        return [
            VectorHit(id_, score, dict(self._rows[id_][2]), self._rows[id_][3])
            for score, id_ in best
        ]

    def delete(self, ids: Sequence[str]) -> None:
        for id_ in ids:
            self._rows.pop(id_, None)

    def delete_cluster(self, cluster_id: int) -> None:
        for id_ in [i for i, row in self._rows.items() if row[2].get("cluster_id") == cluster_id]:
            del self._rows[id_]

    def update_attributable(self, flags: Mapping[str, bool]) -> None:
        for id_, value in flags.items():
            if id_ in self._rows:
                self._rows[id_][2]["attributable"] = bool(value)

    def count(self) -> int:
        return len(self._rows)


# -- Chroma --------------------------------------------------------------------------------


class ChromaVectorStore:
    """Persistent Chroma collection ``opinion_chunks__{model_name}``, cosine (needs ``[ml]``)."""

    def __init__(self, path: Path | str, embedder: Embedder) -> None:
        try:
            import chromadb  # lazy: [ml] extra only
            from chromadb.config import Settings as ChromaSettings
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise RuntimeError(
                "ChromaVectorStore needs the [ml] extra: pip install -e '.[ml]' "
                "(or set CASESCOUT_VECTOR_STORE=memory)"
            ) from exc
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True, mode=0o700)
        digest = hashlib.sha256(str(self.path.resolve()).encode()).hexdigest()[:12]
        self.store_id = f"chroma:{digest}"  # stable: the same directory is the same store
        self.collection_name = collection_name(embedder.model_name)
        self.dim = embedder.dim
        # Telemetry off: nothing leaves the machine (H2 egress stays documented and minimal).
        self._client = chromadb.PersistentClient(
            path=str(self.path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self._col = self._client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )

    def add(
        self,
        ids: Sequence[str],
        vectors: Sequence[Sequence[float]],
        metadatas: Sequence[Metadata],
        documents: Sequence[str],
    ) -> None:
        n = _check_batch(ids, vectors, metadatas, documents)
        if n == 0:
            return
        for vec in vectors:
            if len(vec) != self.dim:
                raise ValueError(f"vector has dimension {len(vec)}, expected {self.dim}")
        for meta in metadatas:
            bad = set(meta) - FILTER_FIELDS
            if bad:
                raise ValueError(f"unknown metadata fields: {sorted(bad)}")
        self._col.upsert(
            ids=list(ids),
            embeddings=[[float(x) for x in v] for v in vectors],
            metadatas=[dict(m) for m in metadatas],
            documents=list(documents),
        )

    def query(self, vector: Sequence[float], k: int, where: Where | None = None) -> list[VectorHit]:
        chroma_where = to_chroma_where(where)
        total = self._col.count()
        if k < 1 or total == 0:
            return []
        if len(vector) != self.dim:
            raise ValueError(f"query has dimension {len(vector)}, expected {self.dim}")
        result = self._col.query(
            query_embeddings=[[float(x) for x in vector]],
            n_results=min(k, total),
            where=chroma_where,
            include=["metadatas", "documents", "distances"],
        )
        ids = result["ids"][0]
        distances = result["distances"][0]
        metadatas = result["metadatas"][0]
        documents = result["documents"][0]
        return [
            VectorHit(id_, 1.0 - float(dist), dict(meta or {}), doc)
            for id_, dist, meta, doc in zip(ids, distances, metadatas, documents, strict=True)
        ]

    def delete(self, ids: Sequence[str]) -> None:
        if ids:
            self._col.delete(ids=list(ids))

    def delete_cluster(self, cluster_id: int) -> None:
        self._col.delete(where={"cluster_id": cluster_id})

    def update_attributable(self, flags: Mapping[str, bool]) -> None:
        """Set the ``attributable`` metadata of existing chunks (vectors and text untouched)."""
        ids = list(flags)
        if not ids:
            return
        self._col.update(ids=ids, metadatas=[{"attributable": bool(flags[i])} for i in ids])

    def count(self) -> int:
        return int(self._col.count())
