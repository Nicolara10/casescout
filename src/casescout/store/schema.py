"""Forward-only SQLite migrations for the metadata store (ARCHITECTURE §5).

Each entry is ``(version, sql)``. Versions are applied in order, once, and never edited after they
ship: change the schema by appending a new migration. ``api_budget`` is deliberately absent: the
budget lives in its own SQLite file owned by ``casescout.sources.budget`` (a cache clear or a
metadata rebuild must never reset rate-limit accounting).

NOTE for ARCHITECTURE.md §5: drop ``api_budget`` from the metadata-DB table list; it lives in
``api_budget.sqlite3``.
"""

from __future__ import annotations

_V1 = """
CREATE TABLE courts (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    system TEXT NOT NULL,
    level TEXT NOT NULL,
    filed_before TEXT
);

CREATE TABLE cases (
    cluster_id INTEGER PRIMARY KEY,
    case_name TEXT NOT NULL,
    court_id TEXT NOT NULL REFERENCES courts(id),
    date_filed TEXT NOT NULL,
    precedential_status TEXT NOT NULL,
    cite_count INTEGER NOT NULL DEFAULT 0,
    fl_district INTEGER,
    fetched_at TEXT NOT NULL
);
CREATE INDEX idx_cases_court_date ON cases(court_id, date_filed);

CREATE TABLE citations (
    cluster_id INTEGER NOT NULL REFERENCES cases(cluster_id) ON DELETE CASCADE,
    ord INTEGER NOT NULL,
    volume TEXT NOT NULL,
    reporter TEXT NOT NULL,
    page TEXT NOT NULL,
    resolved_cluster_id INTEGER,
    status TEXT NOT NULL,
    PRIMARY KEY (cluster_id, volume, reporter, page)
);
CREATE INDEX idx_citations_key ON citations(volume, reporter, page);

CREATE TABLE opinions (
    opinion_id INTEGER PRIMARY KEY,
    cluster_id INTEGER NOT NULL REFERENCES cases(cluster_id) ON DELETE CASCADE,
    type TEXT NOT NULL,
    text TEXT NOT NULL,
    attributable_spans TEXT NOT NULL DEFAULT '[]',
    text_sha256 TEXT NOT NULL
);
CREATE INDEX idx_opinions_cluster ON opinions(cluster_id);

CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    chunk_id TEXT NOT NULL UNIQUE,
    opinion_id INTEGER NOT NULL REFERENCES opinions(opinion_id) ON DELETE CASCADE,
    cluster_id INTEGER NOT NULL,
    n INTEGER NOT NULL,
    text TEXT NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    attributable INTEGER NOT NULL CHECK (attributable IN (0, 1))
);
CREATE INDEX idx_chunks_opinion ON chunks(opinion_id, n);
CREATE INDEX idx_chunks_cluster ON chunks(cluster_id);

-- External-content FTS5 over chunks.text; the triggers keep it in step (bm25 ranking).
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    text,
    content='chunks',
    content_rowid='id',
    tokenize='porter unicode61 remove_diacritics 2'
);
CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER chunks_au AFTER UPDATE OF text ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;

-- Citation graph (Step 7): opinion-level rows; opinion_map collapses them to clusters (§2.2).
CREATE TABLE edges (
    citing_opinion_id INTEGER NOT NULL,
    cited_opinion_id INTEGER NOT NULL,
    citing_cluster_id INTEGER,
    cited_cluster_id INTEGER,
    depth INTEGER,
    source TEXT NOT NULL DEFAULT 'courtlistener',
    PRIMARY KEY (citing_opinion_id, cited_opinion_id)
);
CREATE INDEX idx_edges_citing_cluster ON edges(citing_cluster_id);
CREATE INDEX idx_edges_cited_cluster ON edges(cited_cluster_id);

CREATE TABLE opinion_map (
    opinion_id INTEGER PRIMARY KEY,
    cluster_id INTEGER NOT NULL
);
CREATE INDEX idx_opinion_map_cluster ON opinion_map(cluster_id);

CREATE TABLE statutes (
    id INTEGER PRIMARY KEY,
    jurisdiction TEXT NOT NULL,
    title INTEGER,
    section TEXT NOT NULL,
    heading TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL DEFAULT '',
    source_url TEXT,
    edition_year INTEGER,
    retrieved_at TEXT NOT NULL,
    UNIQUE (jurisdiction, title, section)
);

CREATE TABLE statute_refs (
    cluster_id INTEGER NOT NULL,
    opinion_id INTEGER NOT NULL,
    citation_text TEXT NOT NULL,
    jurisdiction TEXT NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    PRIMARY KEY (opinion_id, char_start)
);
CREATE INDEX idx_statute_refs_cluster ON statute_refs(cluster_id);

CREATE TABLE treatment_signals (
    cluster_id INTEGER PRIMARY KEY,
    status TEXT NOT NULL,
    evidence TEXT NOT NULL DEFAULT '[]',
    method TEXT NOT NULL,
    checked_at TEXT NOT NULL
);

CREATE TABLE stance_cache (
    cluster_id INTEGER NOT NULL,
    issue_hash TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    model TEXT NOT NULL,
    result TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (cluster_id, issue_hash, prompt_version, model)
);

CREATE TABLE ingest_queue (
    cluster_id INTEGER PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('pending', 'done', 'error', 'skipped')),
    payload TEXT NOT NULL,
    seed_key TEXT NOT NULL DEFAULT '',
    embedder TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    enqueued_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX idx_ingest_queue_status ON ingest_queue(status, enqueued_at);
"""

# Step 18a: the offline statute preload (``python -m casescout.ingest statutes``) stores govinfo
# text for local-only query-time resolution, so each row now carries its currency and provenance.
# ``edition_year`` already exists; ``current_through`` is govinfo's own "current to" date and
# ``parser`` names the validated parser that accepted the text (a row from an older parser is not
# trusted at query time and is re-fetched by the next preload).
_V2 = """
ALTER TABLE statutes ADD COLUMN current_through TEXT;
ALTER TABLE statutes ADD COLUMN parser TEXT;
"""

# Step 18c (audit H2): every stored writing carries the attribution version and confidence tier
# that produced its spans, plus its source author. Rows written before this (version 0) are STALE:
# they yield no attributable text until ``python -m casescout.ingest reattribute`` recomputes them.
# The stance cache is rebuilt with a ``fingerprint`` of the cluster's attribution state in its key,
# so a cached result can never outlive a change of text, spans, tier or version (it is only a
# cache: dropping it loses nothing).
_V3 = """
ALTER TABLE opinions ADD COLUMN attribution_version INTEGER NOT NULL DEFAULT 0;
ALTER TABLE opinions ADD COLUMN writing_basis TEXT;
ALTER TABLE opinions ADD COLUMN attribution_outcome TEXT;
ALTER TABLE opinions ADD COLUMN author_id INTEGER;
ALTER TABLE opinions ADD COLUMN per_curiam INTEGER;

DROP TABLE stance_cache;
CREATE TABLE stance_cache (
    cluster_id INTEGER NOT NULL,
    issue_hash TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    model TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    result TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (cluster_id, issue_hash, prompt_version, model, fingerprint)
);
"""

MIGRATIONS: tuple[tuple[int, str], ...] = ((1, _V1), (2, _V2), (3, _V3))

LATEST_VERSION: int = MIGRATIONS[-1][0]

# Every table a fresh database must contain (checked by the tests and by ``MetadataStore``).
TABLES: tuple[str, ...] = (
    "courts",
    "cases",
    "citations",
    "opinions",
    "chunks",
    "chunks_fts",
    "edges",
    "opinion_map",
    "statutes",
    "statute_refs",
    "treatment_signals",
    "stance_cache",
    "ingest_queue",
    "schema_version",
)
