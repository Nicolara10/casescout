"""SQLite + FTS5 metadata store (ARCHITECTURE §5).

One SQLite connection PER THREAD per ``MetadataStore``: a connection is created lazily the first
time a thread touches the store and is never used by any other thread, so a single store object can
be shared by the API's worker threads and the agent's own classifier pool (SQLite connections must
not be shared across threads). Each thread's transaction nesting depth is thread-local too. WAL lets
readers (the API) run while another connection writes, and the busy timeout serializes writers.
A thread's connection is closed when the thread ends (its holder is garbage-collected) or on
``close()``. Upserts use ``ON CONFLICT DO UPDATE``, never
``INSERT OR REPLACE``, because a replace would cascade-delete a case's opinions and chunks.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import weakref
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from casescout.domain import (
    CURRENT_STATUTE_PARSER,
    Case,
    Chunk,
    Citation,
    CitationStatus,
    CourtInfo,
    FederalStatute,
    Opinion,
    PrecedentialStatus,
    Span,
    StatuteParser,
    get_courts,
)
from casescout.store._fs import chmod_siblings, connect_private
from casescout.store.schema import LATEST_VERSION, MIGRATIONS
from casescout.store.vectors import where_conditions

MAX_QUEUE_ATTEMPTS = 3
MAX_FTS_TERMS = 32
_WORD = re.compile(r"\w+", re.UNICODE)

# The vector-store filter fields (``vectors.FILTER_FIELDS``) as SQL over chunks c, cases k,
# courts ct, opinions o. ``date_filed`` is the int YYYYMMDD the vector metadata uses.
_SQL_COLUMNS: dict[str, str] = {
    "cluster_id": "c.cluster_id",
    "opinion_id": "c.opinion_id",
    "court_id": "k.court_id",
    "system": "ct.system",
    "level": "ct.level",
    "date_filed": "CAST(REPLACE(k.date_filed, '-', '') AS INTEGER)",
    "precedential": "k.precedential_status",
    "opinion_type": "o.type",
    "fl_district": "COALESCE(k.fl_district, 0)",
    "attributable": "c.attributable",
}
_SQL_OPERATORS = {"$eq": "=", "$ne": "!=", "$gt": ">", "$gte": ">=", "$lt": "<", "$lte": "<="}

QUEUE_PENDING = "pending"
QUEUE_DONE = "done"
QUEUE_ERROR = "error"
QUEUE_SKIPPED = "skipped"


class StoreError(RuntimeError):
    """The metadata store cannot be used (missing FTS5, a newer schema than this code, ...)."""


@dataclass(frozen=True, slots=True)
class FtsHit:
    """One lexical hit. ``score`` is ``-bm25`` (higher is better); hits are best-first."""

    chunk_id: str
    opinion_id: int
    cluster_id: int
    score: float


@dataclass(frozen=True, slots=True)
class QueueItem:
    cluster_id: int
    status: str
    payload: str
    seed_key: str
    embedder: str | None
    attempts: int
    last_error: str | None


@dataclass(frozen=True, slots=True)
class Edge:
    """One opinion-level citation edge: ``citing_opinion_id`` cites ``cited_opinion_id``."""

    citing_opinion_id: int
    cited_opinion_id: int
    depth: int | None = None
    source: str = "courtlistener"


@dataclass(frozen=True, slots=True)
class ClusterEdge:
    """A cluster-level cites edge (cases, not writings; ARCHITECTURE §2.2)."""

    citing_cluster_id: int
    cited_cluster_id: int


def _now() -> str:
    return datetime.now(UTC).isoformat()


def fts_query(text: str) -> str | None:
    """Turn free text into a safe FTS5 ``MATCH`` expression: quoted terms joined by OR.

    Quoting stops FTS5 operators and punctuation in the input from being parsed as syntax. OR
    keeps recall high; bm25 ranks the chunks that match more (and rarer) terms first.
    """
    seen: dict[str, None] = {}
    for word in _WORD.findall(text.lower()):
        seen.setdefault(word, None)
        if len(seen) >= MAX_FTS_TERMS:
            break
    if not seen:
        return None
    return " OR ".join(f'"{word}"' for word in seen)


def _statements(script: str) -> Iterator[str]:
    """Split a SQL script into complete statements (understands CREATE TRIGGER ... END;)."""
    buf = ""
    for line in script.splitlines(keepends=True):
        stripped = line.strip()
        if not buf and (not stripped or stripped.startswith("--")):
            continue
        buf += line
        if sqlite3.complete_statement(buf):
            yield buf.strip()
            buf = ""
    if buf.strip():
        raise StoreError("migration script ends in an incomplete statement")


class _ThreadState:
    """One thread's connection and transaction depth. Only the owning thread uses ``conn``."""

    __slots__ = ("__weakref__", "conn", "depth")

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.depth = 0


class MetadataStore:
    def __init__(self, path: Path | str, *, timeout: float = 30.0) -> None:
        self.path = Path(path)
        self._timeout = timeout
        self._local = threading.local()
        self._all: weakref.WeakSet[_ThreadState] = weakref.WeakSet()
        self._all_lock = threading.Lock()
        self._closed = False
        self._state()  # opens the constructing thread's connection
        try:
            self._require_fts5()
            self._migrate()
            self.upsert_courts(get_courts().values())
        except BaseException:
            self.close()
            raise
        chmod_siblings(self.path)

    # -- per-thread connections --------------------------------------------------------------

    def _state(self) -> _ThreadState:
        state: _ThreadState | None = getattr(self._local, "state", None)
        if state is not None:
            return state
        if self._closed:
            raise StoreError("the metadata store is closed")
        # ``check_same_thread=False`` only so ``close()`` can close other threads' connections at
        # shutdown; in use, each connection is touched solely by the thread that owns it.
        conn = connect_private(self.path, timeout=self._timeout, check_same_thread=False)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute(f"PRAGMA busy_timeout = {int(self._timeout * 1000)}")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
        except BaseException:
            conn.close()
            raise
        state = _ThreadState(conn)
        with self._all_lock:
            closed = self._closed  # re-check under the lock ``close()`` takes: no leaked connection
            if not closed:
                self._all.add(state)
        if closed:
            conn.close()
            raise StoreError("the metadata store is closed")
        self._local.state = state
        return state

    @property
    def _conn(self) -> sqlite3.Connection:
        return self._state().conn

    @property
    def _depth(self) -> int:
        return self._state().depth

    @_depth.setter
    def _depth(self, value: int) -> None:
        self._state().depth = value

    # -- lifecycle -------------------------------------------------------------------------

    def close(self) -> None:
        """Close every thread's connection. Call at shutdown, after the worker threads are idle."""
        with self._all_lock:
            self._closed = True
            states = list(self._all)
            self._all.clear()
        for state in states:
            with suppress(sqlite3.Error):
                state.conn.close()
        self._local = threading.local()

    def __enter__(self) -> MetadataStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _require_fts5(self) -> None:
        try:
            self._conn.execute("CREATE VIRTUAL TABLE temp.__fts5_probe USING fts5(x)")
            self._conn.execute("DROP TABLE temp.__fts5_probe")
        except sqlite3.Error as exc:
            raise StoreError(
                f"this Python's SQLite ({sqlite3.sqlite_version}) lacks the FTS5 extension, which "
                "CaseScout needs for lexical search; use a Python build with FTS5 enabled"
            ) from exc

    @property
    def schema_version(self) -> int:
        row = self._conn.execute("SELECT MAX(version) FROM schema_version").fetchone()
        return int(row[0] or 0)

    def _migrate(self) -> None:
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_version ("
            "version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        for version, script in MIGRATIONS:
            # Re-read inside the write lock so two processes cannot both apply a migration.
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if self.schema_version >= version:
                    self._conn.execute("COMMIT")
                    continue
                for statement in _statements(script):
                    self._conn.execute(statement)
                self._conn.execute(
                    "INSERT INTO schema_version(version, applied_at) VALUES (?, ?)",
                    (version, _now()),
                )
                self._conn.execute("COMMIT")
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
        if self.schema_version > LATEST_VERSION:
            raise StoreError(
                f"database schema v{self.schema_version} is newer than this code (v{LATEST_VERSION})"
            )

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """All-or-nothing group of writes. Re-entrant: inner blocks join the outer one."""
        if self._depth:
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
            return
        self._conn.execute("BEGIN IMMEDIATE")
        self._depth = 1
        try:
            yield
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        else:
            self._conn.execute("COMMIT")
        finally:
            self._depth = 0

    # -- courts ----------------------------------------------------------------------------

    def upsert_courts(self, courts: Iterable[CourtInfo]) -> None:
        with self.transaction():
            for court in courts:
                self._conn.execute(
                    "INSERT INTO courts(id, name, system, level, filed_before) "
                    "VALUES (?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET "
                    "name=excluded.name, system=excluded.system, level=excluded.level, "
                    "filed_before=excluded.filed_before",
                    (
                        court.id,
                        court.name,
                        court.system.value,
                        court.level.value,
                        court.filed_before.isoformat() if court.filed_before else None,
                    ),
                )

    def court_ids(self) -> list[str]:
        return [r[0] for r in self._conn.execute("SELECT id FROM courts ORDER BY id")]

    # -- cases -----------------------------------------------------------------------------

    def upsert_case(self, case: Case) -> None:
        with self.transaction():
            self._conn.execute(
                "INSERT INTO cases(cluster_id, case_name, court_id, date_filed, "
                "precedential_status, cite_count, fl_district, fetched_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(cluster_id) DO UPDATE SET "
                "case_name=excluded.case_name, court_id=excluded.court_id, "
                "date_filed=excluded.date_filed, "
                "precedential_status=excluded.precedential_status, "
                "cite_count=excluded.cite_count, fl_district=excluded.fl_district, "
                "fetched_at=excluded.fetched_at",
                (
                    case.cluster_id,
                    case.case_name,
                    case.court_id,
                    case.date_filed.isoformat(),
                    case.precedential_status.value,
                    case.cite_count,
                    case.fl_district,
                    case.fetched_at.isoformat(),
                ),
            )
            self._conn.execute("DELETE FROM citations WHERE cluster_id = ?", (case.cluster_id,))
            seen: set[tuple[str, str, str]] = set()
            for ord_, cite in enumerate(case.citations):
                key = (cite.volume, cite.reporter, cite.page)
                if key in seen:
                    continue
                seen.add(key)
                self._conn.execute(
                    "INSERT INTO citations(cluster_id, ord, volume, reporter, page, "
                    "resolved_cluster_id, status) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        case.cluster_id,
                        ord_,
                        *key,
                        cite.cluster_id,
                        cite.status.value,
                    ),
                )
            for opinion_id in case.opinion_ids:
                self.map_opinion(opinion_id, case.cluster_id)

    def get_case(self, cluster_id: int) -> Case | None:
        row = self._conn.execute(
            "SELECT * FROM cases WHERE cluster_id = ?", (cluster_id,)
        ).fetchone()
        return self._case_from_row(row) if row else None

    def iter_cases(self) -> Iterator[Case]:
        rows = self._conn.execute("SELECT * FROM cases ORDER BY cluster_id").fetchall()
        for row in rows:
            yield self._case_from_row(row)

    def count_cases(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0])

    def corpus_as_of(self) -> datetime | None:
        """When the newest stored case was fetched (``None`` for an empty corpus)."""
        row = self._conn.execute("SELECT MAX(fetched_at) FROM cases").fetchone()
        return datetime.fromisoformat(row[0]) if row and row[0] else None

    # -- statutes (offline preload for local-only sources) ----------------------------------

    def upsert_statute(self, statute: FederalStatute) -> None:
        """Store one federal section (jurisdiction ``federal``). Written ONLY by the ingest
        ``statutes`` step; query time reads it through ``get_statute``."""
        with self.transaction():
            self._conn.execute(
                "INSERT INTO statutes(jurisdiction, title, section, heading, text, source_url, "
                "edition_year, retrieved_at, current_through, parser) "
                "VALUES ('federal', ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(jurisdiction, title, section) DO UPDATE SET "
                "heading=excluded.heading, text=excluded.text, source_url=excluded.source_url, "
                "edition_year=excluded.edition_year, retrieved_at=excluded.retrieved_at, "
                "current_through=excluded.current_through, parser=excluded.parser",
                (
                    statute.title,
                    statute.section,
                    statute.heading,
                    statute.text,
                    statute.source_url,
                    statute.edition_year,
                    statute.retrieved_at.isoformat(),
                    statute.current_through.isoformat() if statute.current_through else None,
                    statute.parser.value if statute.parser else None,
                ),
            )

    def get_statute(self, title: int, section: str) -> FederalStatute | None:
        row = self._conn.execute(
            "SELECT * FROM statutes WHERE jurisdiction = 'federal' AND title = ? AND section = ?",
            (title, section),
        ).fetchone()
        if row is None:
            return None
        try:
            return FederalStatute(
                title=row["title"],
                section=row["section"],
                heading=row["heading"],
                text=row["text"],
                source_url=row["source_url"] or "",
                retrieved_at=datetime.fromisoformat(row["retrieved_at"]),
                edition_year=row["edition_year"],
                current_through=(
                    date.fromisoformat(row["current_through"]) if row["current_through"] else None
                ),
                parser=StatuteParser(row["parser"]) if row["parser"] else None,
            )
        except ValueError:  # a row this code cannot read is absent, never half-trusted
            return None

    def statute_keys(self) -> set[tuple[int, str]]:
        """``(title, section)`` of every stored federal section whose parser is the CURRENT one."""
        rows = self._conn.execute(
            "SELECT title, section FROM statutes WHERE jurisdiction = 'federal' AND parser = ?",
            (CURRENT_STATUTE_PARSER.value,),
        ).fetchall()
        return {(int(r["title"]), str(r["section"])) for r in rows}

    # -- stance cache ----------------------------------------------------------------------

    def attribution_fingerprint(self, cluster_id: int) -> str:
        """Digest of everything that decides what is attributable in this cluster: each stored
        writing's id, type, text hash, spans, attribution version and tier. It is part of the
        stance-cache key, so any change to the text or to the attribution misses the cache."""
        rows = self._conn.execute(
            "SELECT opinion_id, type, text_sha256, attributable_spans, attribution_version, "
            "writing_basis FROM opinions WHERE cluster_id = ? ORDER BY opinion_id",
            (cluster_id,),
        ).fetchall()
        payload = json.dumps([list(r) for r in rows], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]

    def get_stance_cache(
        self, cluster_id: int, issue_hash: str, prompt_version: str, model: str
    ) -> str | None:
        """The cached classifier result (opaque JSON text) for this exact key AND the cluster's
        CURRENT attribution fingerprint, else ``None`` (callers still re-verify the passage)."""
        row = self._conn.execute(
            "SELECT result FROM stance_cache WHERE cluster_id = ? AND issue_hash = ? "
            "AND prompt_version = ? AND model = ? AND fingerprint = ?",
            (
                cluster_id,
                issue_hash,
                prompt_version,
                model,
                self.attribution_fingerprint(cluster_id),
            ),
        ).fetchone()
        return str(row[0]) if row else None

    def put_stance_cache(
        self, cluster_id: int, issue_hash: str, prompt_version: str, model: str, result: str
    ) -> None:
        with self.transaction():
            self._conn.execute(
                "INSERT INTO stance_cache(cluster_id, issue_hash, prompt_version, model, "
                "fingerprint, result, created_at) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(cluster_id, issue_hash, prompt_version, model, fingerprint) "
                "DO UPDATE SET result=excluded.result, created_at=excluded.created_at",
                (
                    cluster_id,
                    issue_hash,
                    prompt_version,
                    model,
                    self.attribution_fingerprint(cluster_id),
                    result,
                    _now(),
                ),
            )

    def clear_stance_cache(self, cluster_ids: Iterable[int] | None = None) -> int:
        """Delete cached stance results for these clusters (all of them if ``None``)."""
        with self.transaction():
            if cluster_ids is None:
                return self._conn.execute("DELETE FROM stance_cache").rowcount
            total = 0
            for cluster_id in sorted(set(cluster_ids)):
                total += self._conn.execute(
                    "DELETE FROM stance_cache WHERE cluster_id = ?", (cluster_id,)
                ).rowcount
            return total

    def _case_from_row(self, row: sqlite3.Row) -> Case:
        cid = row["cluster_id"]
        citations = [
            Citation(
                volume=r["volume"],
                reporter=r["reporter"],
                page=r["page"],
                cluster_id=r["resolved_cluster_id"],
                status=CitationStatus(r["status"]),
            )
            for r in self._conn.execute(
                "SELECT * FROM citations WHERE cluster_id = ? ORDER BY ord", (cid,)
            )
        ]
        opinion_ids = [
            r[0]
            for r in self._conn.execute(
                "SELECT opinion_id FROM opinion_map WHERE cluster_id = ? ORDER BY opinion_id",
                (cid,),
            )
        ]
        return Case(
            cluster_id=cid,
            case_name=row["case_name"],
            citations=citations,
            court_id=row["court_id"],
            date_filed=row["date_filed"],
            precedential_status=PrecedentialStatus(row["precedential_status"]),
            cite_count=row["cite_count"],
            fl_district=row["fl_district"],
            opinion_ids=opinion_ids,
            fetched_at=datetime.fromisoformat(row["fetched_at"]),
        )

    # -- opinion_map -----------------------------------------------------------------------

    def map_opinion(self, opinion_id: int, cluster_id: int) -> None:
        self._conn.execute(
            "INSERT INTO opinion_map(opinion_id, cluster_id) VALUES (?, ?) "
            "ON CONFLICT(opinion_id) DO UPDATE SET cluster_id=excluded.cluster_id",
            (opinion_id, cluster_id),
        )

    def cluster_for_opinion(self, opinion_id: int) -> int | None:
        row = self._conn.execute(
            "SELECT cluster_id FROM opinion_map WHERE opinion_id = ?", (opinion_id,)
        ).fetchone()
        return int(row[0]) if row else None

    def opinion_ids_for_cluster(self, cluster_id: int) -> list[int]:
        """Every opinion ID mapped to the cluster (including writings never fetched)."""
        rows = self._conn.execute(
            "SELECT opinion_id FROM opinion_map WHERE cluster_id = ? ORDER BY opinion_id",
            (cluster_id,),
        )
        return [int(r[0]) for r in rows]

    def primary_opinion_id(self, cluster_id: int) -> int | None:
        """The cluster's representative opinion (lowest mapped ID), or ``None`` if none is mapped."""
        row = self._conn.execute(
            "SELECT MIN(opinion_id) FROM opinion_map WHERE cluster_id = ?", (cluster_id,)
        ).fetchone()
        return int(row[0]) if row and row[0] is not None else None

    # -- citation graph edges --------------------------------------------------------------
    # This store is the single owner of the ``edges`` table (ARCHITECTURE §5); ``graph`` calls
    # these methods. Rows are opinion-level; cluster IDs are filled from ``opinion_map`` (§2.2).

    def add_edges(self, edges: Iterable[Edge]) -> int:
        """Insert edges, idempotently (PK = citing + cited opinion). Returns how many were new.

        Cluster IDs come from ``opinion_map`` when known (else stay NULL until
        ``resolve_edge_clusters``). On conflict an existing cluster ID or depth is kept unless the
        new row supplies one, and the source changes only when the new row carries a ``depth``
        (the paid ``opinions-cited`` data is richer than a locally parsed edge).
        """
        added = 0
        with self.transaction():
            for edge in edges:
                key = (edge.citing_opinion_id, edge.cited_opinion_id)
                exists = self._conn.execute(
                    "SELECT 1 FROM edges WHERE citing_opinion_id = ? AND cited_opinion_id = ?", key
                ).fetchone()
                self._conn.execute(
                    "INSERT INTO edges(citing_opinion_id, cited_opinion_id, citing_cluster_id, "
                    "cited_cluster_id, depth, source) VALUES (?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(citing_opinion_id, cited_opinion_id) DO UPDATE SET "
                    "citing_cluster_id=COALESCE(excluded.citing_cluster_id, citing_cluster_id), "
                    "cited_cluster_id=COALESCE(excluded.cited_cluster_id, cited_cluster_id), "
                    "source=CASE WHEN excluded.depth IS NOT NULL THEN excluded.source "
                    "ELSE source END, "
                    "depth=COALESCE(excluded.depth, depth)",
                    (
                        *key,
                        self.cluster_for_opinion(edge.citing_opinion_id),
                        self.cluster_for_opinion(edge.cited_opinion_id),
                        edge.depth,
                        edge.source,
                    ),
                )
                added += exists is None
        return added

    def prune_edges(self, citing_opinion_id: int, source: str, keep_cited: Iterable[int]) -> int:
        """Delete this opinion's ``source`` edges whose cited opinion is not in ``keep_cited``.

        Lets a re-parse drop edges its text no longer supports. Returns the number removed.
        """
        keep = sorted(set(keep_cited))
        # TODO(deferred): ``NOT IN`` binds one variable per kept ID, so an opinion citing more than
        # SQLite's variable limit (~32k) held cases would fail; chunk or use a temp table if needed.
        sql = "DELETE FROM edges WHERE citing_opinion_id = ? AND source = ?"
        if keep:
            sql += f" AND cited_opinion_id NOT IN ({', '.join('?' for _ in keep)})"
        return self._conn.execute(sql, [citing_opinion_id, source, *keep]).rowcount

    def resolve_edge_clusters(self) -> int:
        """Backfill NULL cluster IDs from ``opinion_map`` as it grows. Returns rows touched."""
        touched = 0
        with self.transaction():
            for column, side in (
                ("citing_cluster_id", "citing_opinion_id"),
                ("cited_cluster_id", "cited_opinion_id"),
            ):
                cur = self._conn.execute(
                    f"UPDATE edges SET {column} = (SELECT m.cluster_id FROM opinion_map m "
                    f"WHERE m.opinion_id = edges.{side}) WHERE {column} IS NULL AND EXISTS "
                    f"(SELECT 1 FROM opinion_map m WHERE m.opinion_id = edges.{side})"
                )
                touched += cur.rowcount
        return touched

    def count_edges(self) -> int:
        """Opinion-level rows in ``edges``."""
        return int(self._conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0])

    # Cluster-level view: opinion_map wins over the stored cluster IDs (it is always current);
    # rows whose ends cannot both be resolved, and self-loops, are dropped. Parameters are bound.
    _CLUSTER_EDGES = (
        "SELECT DISTINCT COALESCE(mc.cluster_id, e.citing_cluster_id) AS citing, "
        "COALESCE(md.cluster_id, e.cited_cluster_id) AS cited FROM edges e "
        "LEFT JOIN opinion_map mc ON mc.opinion_id = e.citing_opinion_id "
        "LEFT JOIN opinion_map md ON md.opinion_id = e.cited_opinion_id"
    )

    def iter_edges(self) -> Iterator[ClusterEdge]:
        """Distinct cluster→cluster cites edges (best-effort resolution, no self-loops)."""
        rows = self._conn.execute(
            f"SELECT citing, cited FROM ({self._CLUSTER_EDGES}) "
            "WHERE citing IS NOT NULL AND cited IS NOT NULL AND citing != cited "
            "ORDER BY citing, cited"
        ).fetchall()
        for row in rows:
            yield ClusterEdge(int(row[0]), int(row[1]))

    # NOTE: out_edges / in_edges / in_degree re-run the cluster view (full edge scan) per call.
    # Fine for spot lookups; Step 8 should use ``CitationGraph`` for bulk or repeated lookups.
    def out_edges(self, cluster_id: int) -> list[ClusterEdge]:
        """Cluster-level edges this case cites, ordered by cited cluster."""
        rows = self._conn.execute(
            f"SELECT citing, cited FROM ({self._CLUSTER_EDGES}) "
            "WHERE citing = ? AND cited IS NOT NULL AND cited != citing ORDER BY cited",
            (cluster_id,),
        )
        return [ClusterEdge(int(r[0]), int(r[1])) for r in rows]

    def in_edges(self, cluster_id: int) -> list[ClusterEdge]:
        """Cluster-level edges of the cases that cite this one, ordered by citing cluster."""
        rows = self._conn.execute(
            f"SELECT citing, cited FROM ({self._CLUSTER_EDGES}) "
            "WHERE cited = ? AND citing IS NOT NULL AND citing != cited ORDER BY citing",
            (cluster_id,),
        )
        return [ClusterEdge(int(r[0]), int(r[1])) for r in rows]

    def in_degree(self, cluster_id: int) -> int:
        """Distinct clusters citing this one (store-wide; ``CitationGraph`` limits it to the corpus)."""
        return len(self.in_edges(cluster_id))

    def cluster_ids(self) -> list[int]:
        """Every stored case's cluster ID."""
        return [int(r[0]) for r in self._conn.execute("SELECT cluster_id FROM cases ORDER BY 1")]

    def citation_clusters(self, volume: str, reporter: str, page: str) -> list[int]:
        """Up to TWO distinct stored cases whose own reporter citation is ``volume reporter page``
        (exact match first; then ignoring spaces in the reporter, so ``So.2d`` finds ``So. 2d``).
        Empty = no such case; two entries = AMBIGUOUS (several held cases can share one page: Florida
        DCA table affirmances, duplicate clusters). Lets a caller tell "not found" from "ambiguous".
        """
        sql = (
            "SELECT DISTINCT cluster_id FROM citations WHERE volume = ? AND {} AND page = ? LIMIT 2"
        )
        volume, reporter, page = volume.strip(), reporter.strip(), page.strip()
        rows = self._conn.execute(sql.format("reporter = ?"), (volume, reporter, page)).fetchall()
        if not rows:
            rows = self._conn.execute(
                sql.format("REPLACE(reporter, ' ', '') = ?"),
                (volume, reporter.replace(" ", ""), page),
            ).fetchall()
        return [int(r[0]) for r in rows]

    def cluster_by_citation(self, volume: str, reporter: str, page: str) -> int | None:
        """The stored case whose own reporter citation is ``volume reporter page``, if any.

        The answer is the holding row's ``cluster_id`` (always a row in ``cases``). If more than one
        distinct case matches, the citation is ambiguous and the result is ``None`` (no edge beats a
        possibly wrong one); use :meth:`citation_clusters` to tell that from "not found".
        """
        found = self.citation_clusters(volume, reporter, page)
        return found[0] if len(found) == 1 else None

    # -- opinions --------------------------------------------------------------------------

    def opinion_ids(self) -> list[int]:
        """Every stored opinion's ID, ascending (load each with ``get_opinion``)."""
        return [int(r[0]) for r in self._conn.execute("SELECT opinion_id FROM opinions ORDER BY 1")]

    def upsert_opinion(self, opinion: Opinion) -> None:
        spans = json.dumps([[s.char_start, s.char_end] for s in opinion.attributable_spans])
        digest = hashlib.sha256(opinion.text.encode("utf-8")).hexdigest()
        with self.transaction():
            self._conn.execute(
                "INSERT INTO opinions(opinion_id, cluster_id, type, text, attributable_spans, "
                "text_sha256, attribution_version, writing_basis, attribution_outcome, "
                "author_id, per_curiam) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(opinion_id) DO UPDATE SET "
                "cluster_id=excluded.cluster_id, type=excluded.type, text=excluded.text, "
                "attributable_spans=excluded.attributable_spans, "
                "text_sha256=excluded.text_sha256, "
                "attribution_version=excluded.attribution_version, "
                "writing_basis=excluded.writing_basis, "
                "attribution_outcome=excluded.attribution_outcome, "
                "author_id=excluded.author_id, per_curiam=excluded.per_curiam",
                (
                    opinion.opinion_id,
                    opinion.cluster_id,
                    opinion.type,
                    opinion.text,
                    spans,
                    digest,
                    opinion.attribution_version,
                    opinion.writing_basis.value if opinion.writing_basis else None,
                    opinion.attribution_outcome.value if opinion.attribution_outcome else None,
                    opinion.author_id,
                    None if opinion.per_curiam is None else int(opinion.per_curiam),
                ),
            )
            self.map_opinion(opinion.opinion_id, opinion.cluster_id)

    def update_attribution(self, opinion: Opinion) -> bool:
        """Rewrite ONLY the attribution columns of a stored opinion (text unchanged), as
        ``reattribute`` does. Returns whether the attribution actually changed."""
        before = self._conn.execute(
            "SELECT attributable_spans, attribution_version, writing_basis, attribution_outcome "
            "FROM opinions WHERE opinion_id = ?",
            (opinion.opinion_id,),
        ).fetchone()
        spans = json.dumps([[s.char_start, s.char_end] for s in opinion.attributable_spans])
        after = (
            spans,
            opinion.attribution_version,
            opinion.writing_basis.value if opinion.writing_basis else None,
            opinion.attribution_outcome.value if opinion.attribution_outcome else None,
        )
        if before is None or tuple(before) == after:
            return False
        with self.transaction():
            self._conn.execute(
                "UPDATE opinions SET attributable_spans = ?, attribution_version = ?, "
                "writing_basis = ?, attribution_outcome = ? WHERE opinion_id = ?",
                (*after, opinion.opinion_id),
            )
        return True

    def get_opinion(self, opinion_id: int) -> Opinion | None:
        row = self._conn.execute(
            "SELECT * FROM opinions WHERE opinion_id = ?", (opinion_id,)
        ).fetchone()
        return self._opinion_from_row(row) if row else None

    def get_opinions_for_cluster(self, cluster_id: int) -> list[Opinion]:
        rows = self._conn.execute(
            "SELECT * FROM opinions WHERE cluster_id = ? ORDER BY opinion_id", (cluster_id,)
        ).fetchall()
        return [self._opinion_from_row(r) for r in rows]

    @staticmethod
    def _opinion_from_row(row: sqlite3.Row) -> Opinion:
        spans = [Span(char_start=a, char_end=b) for a, b in json.loads(row["attributable_spans"])]
        # The PERSISTED version and tier, never a default: a legacy row (version 0) is stale.
        return Opinion(
            opinion_id=row["opinion_id"],
            cluster_id=row["cluster_id"],
            type=row["type"],
            text=row["text"],
            attributable_spans=spans,
            attribution_version=row["attribution_version"],
            writing_basis=row["writing_basis"],
            attribution_outcome=row["attribution_outcome"],
            author_id=row["author_id"],
            per_curiam=None if row["per_curiam"] is None else bool(row["per_curiam"]),
        )

    def prune_opinions(self, cluster_id: int, keep_ids: Iterable[int]) -> int:
        """Delete this cluster's stored opinions that are not in ``keep_ids``.

        Their chunks go with them (``ON DELETE CASCADE``), and the ``chunks_ad`` trigger removes
        the FTS5 rows, so a re-ingest that finds fewer writings leaves nothing stale behind.
        ``opinion_map`` is left alone (it also records opinions we never fetched). Returns the
        number of opinions removed.
        """
        keep = sorted(set(keep_ids))
        marks = ", ".join("?" for _ in keep)
        sql = "DELETE FROM opinions WHERE cluster_id = ?"
        if keep:
            sql += f" AND opinion_id NOT IN ({marks})"
        return self._conn.execute(sql, [cluster_id, *keep]).rowcount

    # -- chunks ----------------------------------------------------------------------------

    def upsert_chunks(self, opinion_id: int, chunks: Sequence[Chunk]) -> int:
        """Replace all chunks of ``opinion_id`` with ``chunks`` (idempotent). Returns the count."""
        for chunk in chunks:
            if chunk.opinion_id != opinion_id:
                raise ValueError("every chunk must belong to the given opinion")
        with self.transaction():
            self._conn.execute("DELETE FROM chunks WHERE opinion_id = ?", (opinion_id,))
            for chunk in chunks:
                n = int(chunk.chunk_id.split(":", 1)[1])
                self._conn.execute(
                    "INSERT INTO chunks(chunk_id, opinion_id, cluster_id, n, text, char_start, "
                    "char_end, attributable) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        chunk.chunk_id,
                        chunk.opinion_id,
                        chunk.cluster_id,
                        n,
                        chunk.text,
                        chunk.char_start,
                        chunk.char_end,
                        int(chunk.attributable),
                    ),
                )
        return len(chunks)

    def set_chunk_flags(self, flags: Mapping[str, bool]) -> int:
        """Set ``chunks.attributable`` for the given ``chunk_id``s (text and offsets untouched, so
        FTS and vectors are unaffected). Returns how many rows changed."""
        changed = 0
        with self.transaction():
            for chunk_id, value in flags.items():
                changed += self._conn.execute(
                    "UPDATE chunks SET attributable = ? WHERE chunk_id = ? AND attributable != ?",
                    (int(value), chunk_id, int(value)),
                ).rowcount
        return changed

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        row = self._conn.execute("SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return self._chunk_from_row(row) if row else None

    def iter_chunks(
        self, *, cluster_id: int | None = None, opinion_id: int | None = None
    ) -> Iterator[Chunk]:
        sql, args = "SELECT * FROM chunks", []
        clauses = []
        if cluster_id is not None:
            clauses.append("cluster_id = ?")
            args.append(cluster_id)
        if opinion_id is not None:
            clauses.append("opinion_id = ?")
            args.append(opinion_id)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY opinion_id, n"
        for row in self._conn.execute(sql, args):
            yield self._chunk_from_row(row)

    def count_chunks(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    @staticmethod
    def _chunk_from_row(row: sqlite3.Row) -> Chunk:
        return Chunk(
            chunk_id=row["chunk_id"],
            opinion_id=row["opinion_id"],
            cluster_id=row["cluster_id"],
            text=row["text"],
            char_start=row["char_start"],
            char_end=row["char_end"],
            attributable=bool(row["attributable"]),
        )

    def search_chunks(
        self,
        query: str,
        *,
        limit: int = 20,
        where: Mapping[str, Any] | None = None,
        court_ids: Sequence[str] | None = None,
        attributable_only: bool = False,
    ) -> list[FtsHit]:
        """FTS5 bm25 search over chunk text, best first.

        ``where`` is the same filter mapping the vector stores take (``FILTER_FIELDS``: system,
        level, court_id, date_filed range, precedential, opinion_type, fl_district, attributable,
        ...) and is applied in SQL before ranking and ``LIMIT``, so the lexical and semantic legs
        obey identical hard filters (§6.1). ``court_ids`` / ``attributable_only`` are shortcuts
        that are ANDed with it.
        """
        match = fts_query(query)
        conditions = where_conditions(where)  # validate even when the query is empty
        if court_ids is not None:
            conditions.append(("court_id", "$in", list(court_ids)))
        if attributable_only:
            conditions.append(("attributable", "$eq", True))
        if match is None or limit < 1:
            return []
        clauses, args = ["chunks_fts MATCH ?"], [match]
        for key, op, value in conditions:
            column = _SQL_COLUMNS[key]
            if op == "$in":
                clauses.append(f"{column} IN ({', '.join('?' for _ in value)})")
                args.extend(int(v) if isinstance(v, bool) else v for v in value)
            else:
                clauses.append(f"{column} {_SQL_OPERATORS[op]} ?")
                args.append(int(value) if isinstance(value, bool) else value)
        sql = (
            "SELECT c.chunk_id, c.opinion_id, c.cluster_id, bm25(chunks_fts) AS rank "
            "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
            "JOIN cases k ON k.cluster_id = c.cluster_id "
            "JOIN courts ct ON ct.id = k.court_id "
            "JOIN opinions o ON o.opinion_id = c.opinion_id "
            "WHERE " + " AND ".join(clauses) + " ORDER BY rank, c.chunk_id LIMIT ?"
        )
        args.append(limit)
        return [
            FtsHit(r["chunk_id"], r["opinion_id"], r["cluster_id"], -float(r["rank"]))
            for r in self._conn.execute(sql, args)
        ]

    # -- ingest queue ----------------------------------------------------------------------

    def enqueue(self, cluster_id: int, payload: str, seed_key: str = "") -> bool:
        """Add a cluster as pending, or refresh the payload of one already queued.

        An existing row keeps its status and attempts (so done work is not redone), but takes the
        newest search hit as payload, so a later re-ingest sees the cluster's current writings.
        Returns ``True`` if a new row was created.
        """
        now = _now()
        with self.transaction():
            exists = self._conn.execute(
                "SELECT 1 FROM ingest_queue WHERE cluster_id = ?", (cluster_id,)
            ).fetchone()
            self._conn.execute(
                "INSERT INTO ingest_queue(cluster_id, status, payload, seed_key, enqueued_at, "
                "updated_at) VALUES (?, 'pending', ?, ?, ?, ?) ON CONFLICT(cluster_id) DO UPDATE "
                "SET payload = excluded.payload",
                (cluster_id, payload, seed_key, now, now),
            )
        return exists is None

    def queue_item(self, cluster_id: int) -> QueueItem | None:
        row = self._conn.execute(
            "SELECT * FROM ingest_queue WHERE cluster_id = ?", (cluster_id,)
        ).fetchone()
        return self._queue_item(row) if row else None

    def is_done(self, cluster_id: int, marker: str) -> bool:
        """Done *for this marker* (``"{model}@{store_id}"``): a different model or vector store
        must re-embed into its own collection. (The column is still named ``embedder``.)"""
        row = self._conn.execute(
            "SELECT 1 FROM ingest_queue WHERE cluster_id = ? AND status = 'done' AND embedder = ?",
            (cluster_id, marker),
        ).fetchone()
        return row is not None

    def claimable(self, marker: str, limit: int | None = None) -> list[QueueItem]:
        """Work still to do, oldest first: pending, retryable errors, and done under another
        marker (a different embedding model or vector store)."""
        sql = (
            "SELECT * FROM ingest_queue WHERE "
            "status = 'pending' OR (status = 'error' AND attempts < ?) "
            "OR (status = 'done' AND COALESCE(embedder, '') != ?) "
            "ORDER BY enqueued_at, cluster_id"
        )
        args: list[Any] = [MAX_QUEUE_ATTEMPTS, marker]
        if limit is not None:
            sql += " LIMIT ?"
            args.append(limit)
        return [self._queue_item(r) for r in self._conn.execute(sql, args)]

    def mark_done(self, cluster_id: int, marker: str) -> None:
        self._set_status(cluster_id, QUEUE_DONE, embedder=marker, error=None)

    def clear_done(self, marker: str) -> int:
        """Forget that clusters were done for ``marker`` so they are ingested again."""
        cur = self._conn.execute(
            "UPDATE ingest_queue SET status = 'pending', updated_at = ? "
            "WHERE status = 'done' AND embedder = ?",
            (_now(), marker),
        )
        return cur.rowcount

    def mark_error(self, cluster_id: int, error: str) -> None:
        self._set_status(cluster_id, QUEUE_ERROR, error=error[:500], bump=True)

    def mark_skipped(self, cluster_id: int, reason: str) -> None:
        self._set_status(cluster_id, QUEUE_SKIPPED, error=reason[:500])

    def _set_status(
        self,
        cluster_id: int,
        status: str,
        *,
        embedder: str | None = None,
        error: str | None = None,
        bump: bool = False,
    ) -> None:
        self._conn.execute(
            "UPDATE ingest_queue SET status = ?, embedder = COALESCE(?, embedder), "
            "last_error = ?, attempts = attempts + ?, updated_at = ? WHERE cluster_id = ?",
            (status, embedder, error, 1 if bump else 0, _now(), cluster_id),
        )

    def queue_counts(self) -> dict[str, int]:
        rows = self._conn.execute("SELECT status, COUNT(*) FROM ingest_queue GROUP BY status")
        return {r[0]: int(r[1]) for r in rows}

    @staticmethod
    def _queue_item(row: sqlite3.Row) -> QueueItem:
        return QueueItem(
            cluster_id=row["cluster_id"],
            status=row["status"],
            payload=row["payload"],
            seed_key=row["seed_key"],
            embedder=row["embedder"],
            attempts=row["attempts"],
            last_error=row["last_error"],
        )
