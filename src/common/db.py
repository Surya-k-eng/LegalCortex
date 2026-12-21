"""db.py -- SQLite schema and helpers for LegalCortex.

ONE database file (storage/legalcortex.db) is the source of truth.  Everything
the app shows must come from here, read through access.py (never raw SELECTs
in app code), so client separation is enforced in a single place.

Identity model
  sha256     identifies the file CONTENT (duplicate detection).
  doc_id     identifies one stored document VERSION, e.g. 'A-0002'.
             Citations point at (doc_id, page_no, char_start, char_end).
  family_id  groups versions of "the same" document (A-response).
  version    1, 2, ...; supersedes / superseded_by link v1 <-> v2.
  scope      'shared' (public law) | 'client_A' | 'client_B'.
Nothing is ever edited or deleted when a correction arrives: the old version
stays, gets superseded_by = new doc_id, so old citations still open it.

Run  python -m src.common.db  to create/inspect an empty database.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
SCOPES = ("shared", "client_A", "client_B")
SCOPE_PREFIX = {"shared": "S", "client_A": "A", "client_B": "B"}
DEFAULT_DB = Path(__file__).resolve().parents[2] / "storage" / "legalcortex.db"

DDL = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id         TEXT PRIMARY KEY,                 -- 'A-0001'
    scope          TEXT NOT NULL CHECK (scope IN ('shared','client_A','client_B')),
    sha256         TEXT NOT NULL,                    -- hash of the file bytes
    filename       TEXT NOT NULL,                    -- name when first registered
    rel_path       TEXT NOT NULL,
    source_format  TEXT NOT NULL DEFAULT 'pdf' CHECK (source_format IN ('pdf','text')),
    doc_type       TEXT NOT NULL,                    -- statute | petition | reply | private_note | ocr_exercise | transcript ...
    language       TEXT,                             -- 'en' | 'hi'
    page_count     INTEGER,
    family_id      TEXT NOT NULL,
    version        INTEGER NOT NULL DEFAULT 1,
    supersedes     TEXT REFERENCES documents(doc_id),
    superseded_by  TEXT REFERENCES documents(doc_id),
    registered_at  TEXT NOT NULL,
    UNIQUE (sha256, scope)       -- same bytes may exist once PER scope, never merged across clients
);
CREATE INDEX IF NOT EXISTS idx_documents_scope  ON documents(scope);
CREATE INDEX IF NOT EXISTS idx_documents_family ON documents(family_id, version);

-- Every extra name/path under which identical bytes were uploaded again.
CREATE TABLE IF NOT EXISTS document_aliases (
    alias_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id     TEXT NOT NULL REFERENCES documents(doc_id),
    filename   TEXT NOT NULL,
    rel_path   TEXT NOT NULL,
    seen_at    TEXT NOT NULL,
    UNIQUE (doc_id, rel_path)
);

-- One row per EXTRACTED page (we do not extract whole PDFs, only needed pages).
CREATE TABLE IF NOT EXISTS pages (
    doc_id        TEXT NOT NULL REFERENCES documents(doc_id),
    page_no       INTEGER NOT NULL,                  -- 1-based, viewer numbering
    category      TEXT CHECK (category IN ('digital_text','ocr_text','hindi_text')),
    language      TEXT,
    method        TEXT CHECK (method IN ('native','ocr')),
    text          TEXT NOT NULL DEFAULT '',
    trusted       INTEGER NOT NULL DEFAULT 1,
    quality_json  TEXT,
    ocr_json      TEXT,
    checks_json   TEXT,                              -- amounts / negations found
    warnings_json TEXT,
    error_json    TEXT,                              -- {step,type,message} or NULL
    extracted_at  TEXT NOT NULL,
    PRIMARY KEY (doc_id, page_no)
);

-- Entities / facts with exact locations (filled by the NER step).
CREATE TABLE IF NOT EXISTS spans (
    span_id      TEXT PRIMARY KEY,
    doc_id       TEXT NOT NULL,
    page_no      INTEGER NOT NULL,
    char_start   INTEGER NOT NULL,                   -- offsets into pages.text
    char_end     INTEGER NOT NULL,
    bbox_json    TEXT,                               -- [x0,y0,x1,y1] in PDF points, if known
    text         TEXT NOT NULL,                      -- exact source text
    label        TEXT NOT NULL,                      -- AMOUNT | DATE | PERSON | LAW_REF | PAYMENT_STATUS ...
    normalized   TEXT,                               -- e.g. '80000 INR', '2026-03-28'
    speaker      TEXT,                               -- petitioner | respondent | NULL
    source_kind  TEXT NOT NULL DEFAULT 'party_assertion',   -- never 'established_fact'
    status       TEXT NOT NULL DEFAULT 'found' CHECK (status IN ('found','missing')),
    FOREIGN KEY (doc_id, page_no) REFERENCES pages(doc_id, page_no),
    CHECK (char_end >= char_start)
);
CREATE INDEX IF NOT EXISTS idx_spans_doc ON spans(doc_id, page_no);

-- The 244-record public corpus, chunked.  Always public: no scope column.
CREATE TABLE IF NOT EXISTS passages (
    passage_id  TEXT PRIMARY KEY,                    -- '<record_id>:<start>-<end>'
    record_id   TEXT NOT NULL,
    char_start  INTEGER NOT NULL,                    -- offsets into the ORIGINAL record text
    char_end    INTEGER NOT NULL,
    text        TEXT NOT NULL,
    source_type TEXT NOT NULL,                       -- judgment | statute
    pdf_doc_id  TEXT REFERENCES documents(doc_id),   -- statutes: link to their PDF
    pdf_page    INTEGER,
    CHECK (char_end > char_start)
);
CREATE INDEX IF NOT EXISTS idx_passages_record ON passages(record_id);

-- Generated minutes, cached answers, cached model outputs: scoped like documents.
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    scope               TEXT NOT NULL CHECK (scope IN ('shared','client_A','client_B')),
    kind                TEXT NOT NULL,               -- minutes | answer_cache | model_output
    cache_key           TEXT NOT NULL,
    payload_json        TEXT NOT NULL,
    source_doc_ids_json TEXT NOT NULL DEFAULT '[]',
    created_at          TEXT NOT NULL,
    UNIQUE (scope, kind, cache_key)                  -- scope is PART of the cache key
);

-- Diagnostics: which step failed, for which file.
CREATE TABLE IF NOT EXISTS ingest_log (
    log_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       TEXT NOT NULL,
    level    TEXT NOT NULL CHECK (level IN ('info','warning','error')),
    step     TEXT NOT NULL,
    doc_id   TEXT,
    path     TEXT,
    message  TEXT NOT NULL
);

CREATE VIEW IF NOT EXISTS current_documents AS
    SELECT * FROM documents WHERE superseded_by IS NULL;
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    """Open (and create if needed) the database. path=':memory:' for tests."""
    target = str(path) if path is not None else str(DEFAULT_DB)
    if target != ":memory:":
        Path(target).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    init_db(conn)
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(DDL)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    conn.commit()


def dumps(obj) -> str | None:
    return None if obj is None else json.dumps(obj, ensure_ascii=False)


def loads(s):
    return None if s is None else json.loads(s)


def next_doc_id(conn: sqlite3.Connection, scope: str) -> str:
    prefix = SCOPE_PREFIX[scope]
    row = conn.execute(
        "SELECT MAX(CAST(substr(doc_id, 3) AS INTEGER)) FROM documents WHERE scope = ?",
        (scope,)).fetchone()
    return f"{prefix}-{(row[0] or 0) + 1:04d}"


def log_event(conn, level: str, step: str, message: str,
              doc_id: str | None = None, path: str | None = None) -> None:
    conn.execute(
        "INSERT INTO ingest_log (ts, level, step, doc_id, path, message) VALUES (?,?,?,?,?,?)",
        (now_iso(), level, step, doc_id, path, message))
    conn.commit()


if __name__ == "__main__":
    c = connect()
    tables = [r[0] for r in c.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table','view') ORDER BY name")]
    print(f"database: {DEFAULT_DB}\nschema v{SCHEMA_VERSION}; tables/views: {', '.join(tables)}")
