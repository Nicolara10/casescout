"""SQLite HTTP cache with forced TTLs (ARCHITECTURE §5).

Not an RFC-7234 cache: TTLs are chosen by the caller and applied regardless of server headers.
Only HTTP 200 responses are stored (and the gateway only offers ones that already parsed as the
expected DTO). The key is the canonical validated target (method, scheme, host, port, raw path,
sorted params) plus a body hash; request headers, so the auth token, are never part of it.
For redirects, the original key stores the final validated path alongside the response.

Housekeeping: expired rows are purged on every write, and a total byte quota evicts the entries
closest to expiry first (then oldest) until the cache fits.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlencode

import httpx

from casescout.sources.allowlist import canonical_target
from casescout.sources.fsutil import connect_private, finish_private

Clock = Callable[[], float]  # seconds since the epoch

TTL_OPINION = timedelta(days=180)
TTL_CLUSTER = timedelta(days=30)
TTL_SEARCH = timedelta(days=7)
TTL_OPINIONS_CITED = timedelta(days=7)
TTL_CITATION_LOOKUP = timedelta(days=30)
TTL_GOVINFO = timedelta(days=30)

DEFAULT_MAX_BYTES = 512 * 1024 * 1024

_SCHEMA = """
CREATE TABLE IF NOT EXISTS http_cache (
    key TEXT PRIMARY KEY,
    status INTEGER NOT NULL,
    content_type TEXT,
    body BLOB NOT NULL,
    size INTEGER NOT NULL,
    final_path TEXT,
    last_modified TEXT,
    stored_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
"""


@dataclass(frozen=True, slots=True)
class CachedResponse:
    status: int
    content_type: str | None
    body: bytes
    final_path: str | None = None
    last_modified: str | None = None  # the server's Last-Modified header, verbatim
    stored_at: float = 0.0  # when the entry was written (epoch seconds)


class HttpCache:
    def __init__(
        self,
        path: Path | str,
        *,
        clock: Clock = time.time,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> None:
        if max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        self._path = Path(path)
        self._clock = clock
        self.max_bytes = max_bytes
        with closing(connect_private(self._path)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(_SCHEMA)
            columns = {row[1] for row in conn.execute("PRAGMA table_info(http_cache)")}
            if not {"size", "final_path", "last_modified"} <= columns:
                # This cache is disposable. Older rows don't record validated redirect targets.
                conn.execute("DROP TABLE http_cache")
                conn.execute(_SCHEMA)
            conn.execute("CREATE INDEX IF NOT EXISTS http_cache_expires ON http_cache (expires_at)")
            conn.execute("COMMIT")
        finish_private(self._path)
        self.purge_expired()

    def _connect(self):
        return connect_private(self._path)

    @staticmethod
    def key_for(request: httpx.Request) -> str:
        """Cache key from the canonical validated target. Raises ``DisallowedRequest``."""
        target = canonical_target(request)
        query = urlencode(target.params)
        body_hash = hashlib.sha256(request.content).hexdigest()
        raw = "\n".join(
            [
                target.method,
                target.scheme,
                target.host,
                str(target.port),
                target.path,
                query,
                body_hash,
            ]
        )
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, key: str) -> CachedResponse | None:
        now = self._clock()
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT status, content_type, body, expires_at, final_path, last_modified, stored_at"
                " FROM http_cache WHERE key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            if row[3] <= now:
                conn.execute("DELETE FROM http_cache WHERE key = ?", (key,))
                return None
            return CachedResponse(
                status=row[0],
                content_type=row[1],
                body=row[2],
                final_path=row[4],
                last_modified=row[5],
                stored_at=row[6],
            )

    def delete(self, key: str) -> None:
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM http_cache WHERE key = ?", (key,))

    def put(
        self, key: str, response: httpx.Response, ttl: timedelta, *, final_path: str | None = None
    ) -> bool:
        """Store a 200 response; return whether it was stored. 429/5xx/errors are never stored."""
        if response.status_code != 200:
            return False
        body = response.content
        if len(body) > self.max_bytes:
            return False
        now = self._clock()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM http_cache WHERE expires_at <= ?", (now,))
            conn.execute(
                "INSERT OR REPLACE INTO http_cache"
                " (key, status, content_type, body, size, stored_at, expires_at, final_path,"
                " last_modified) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    key,
                    response.status_code,
                    response.headers.get("content-type"),
                    body,
                    len(body),
                    now,
                    now + ttl.total_seconds(),
                    final_path,
                    response.headers.get("last-modified"),
                ),
            )
            self._evict(conn, keep=key)
            conn.execute("COMMIT")
        finish_private(self._path)
        return True

    def _evict(self, conn, keep: str) -> None:
        total = conn.execute("SELECT COALESCE(SUM(size), 0) FROM http_cache").fetchone()[0]
        if total <= self.max_bytes:
            return
        rows = conn.execute(
            "SELECT key, size FROM http_cache ORDER BY expires_at, stored_at"
        ).fetchall()
        for old_key, size in rows:
            if total <= self.max_bytes:
                break
            if old_key == keep:  # never evict the entry just written
                continue
            conn.execute("DELETE FROM http_cache WHERE key = ?", (old_key,))
            total -= size

    def total_bytes(self) -> int:
        with closing(self._connect()) as conn:
            return conn.execute("SELECT COALESCE(SUM(size), 0) FROM http_cache").fetchone()[0]

    def purge_expired(self) -> int:
        with closing(self._connect()) as conn:
            return conn.execute(
                "DELETE FROM http_cache WHERE expires_at <= ?", (self._clock(),)
            ).rowcount
