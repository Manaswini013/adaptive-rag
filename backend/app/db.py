"""SQLite is the source of truth for documents, chunks, logical groups, the entity
graph, conversations and query logs. ChromaDB only stores vectors keyed by chunk id."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    stored_path TEXT,
    sha256 TEXT UNIQUE,
    file_type TEXT,
    page_count INTEGER,
    char_count INTEGER,
    status TEXT NOT NULL DEFAULT 'pending',
    error TEXT,
    full_text TEXT,
    embedding_model TEXT,
    created_at REAL,
    indexed_at REAL,
    indexing_ms REAL
);

CREATE TABLE IF NOT EXISTS groups (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    label TEXT,
    kind TEXT,
    first_position INTEGER,
    last_position INTEGER,
    chunk_count INTEGER,
    related_group_ids TEXT DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    filename TEXT,
    position INTEGER NOT NULL,
    text TEXT NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    section TEXT,
    char_start INTEGER,
    char_end INTEGER,
    group_id TEXT,
    prev_id TEXT,
    next_id TEXT,
    embedding_model TEXT,
    index_status TEXT NOT NULL DEFAULT 'pending',
    error TEXT,
    UNIQUE(document_id, position)
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id, position);
CREATE INDEX IF NOT EXISTS idx_chunks_group ON chunks(group_id);

CREATE TABLE IF NOT EXISTS index_failures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT, chunk_id TEXT, stage TEXT, error TEXT, created_at REAL
);

CREATE TABLE IF NOT EXISTS entity_mentions (
    chunk_id TEXT NOT NULL, document_id TEXT NOT NULL, entity TEXT NOT NULL, surface TEXT,
    PRIMARY KEY (chunk_id, entity)
);
CREATE INDEX IF NOT EXISTS idx_mentions_entity ON entity_mentions(entity);

CREATE TABLE IF NOT EXISTS relations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL, chunk_id TEXT NOT NULL,
    src TEXT NOT NULL, dst TEXT NOT NULL, relation TEXT, sentence TEXT
);
CREATE INDEX IF NOT EXISTS idx_rel_src ON relations(src);
CREATE INDEX IF NOT EXISTS idx_rel_dst ON relations(dst);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY, title TEXT, created_at REAL, updated_at REAL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL, content TEXT NOT NULL, payload TEXT, created_at REAL
);
CREATE INDEX IF NOT EXISTS ix_messages_thread ON messages(conversation_id,id);
CREATE TABLE IF NOT EXISTS saved_contexts (
    message_id INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
    question TEXT NOT NULL, docs TEXT NOT NULL, refs TEXT NOT NULL,
    signature TEXT NOT NULL, vector BLOB NOT NULL, model TEXT NOT NULL, saved_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS retrieval_votes (
    message_id INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
    question TEXT NOT NULL, scope TEXT NOT NULL, version TEXT NOT NULL, model TEXT NOT NULL,
    vector BLOB NOT NULL, vote TEXT NOT NULL, first_stage TEXT, score REAL, kind TEXT, rated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_votes_scope ON retrieval_votes(scope,version,model,kind,rated_at);
CREATE TRIGGER IF NOT EXISTS forget_source_context AFTER DELETE ON documents BEGIN
    DELETE FROM saved_contexts WHERE instr(docs, '"' || OLD.id || '"') > 0;
    DELETE FROM retrieval_votes WHERE instr(scope, '"' || OLD.id || '"') > 0 OR scope='[]';
END;
CREATE TABLE IF NOT EXISTS query_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT, query TEXT, route TEXT, abstained INTEGER,
    reasons TEXT, metrics TEXT, created_at REAL
);
"""


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA)
        self._migrate()
        self._conn.commit()

    # Columns added after the first release. Added in place so existing databases keep working.
    MIGRATIONS = {
        "documents": [("page_unit", "TEXT"), ("ocr_pages", "INTEGER DEFAULT 0"), ("ocr_confidence", "REAL"),
                      ("warnings", "TEXT"), ("ocr_page_list", "TEXT")],
    }

    def _migrate(self) -> None:
        for table, cols in self.MIGRATIONS.items():
            have = {r["name"] for r in self._conn.execute(f"PRAGMA table_info({table})").fetchall()}
            for name, decl in cols:
                if name not in have:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")

    # ----- generic helpers -------------------------------------------------
    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, tuple(params))
            self._conn.commit()
            return cur

    def executemany(self, sql: str, rows: Iterable[Iterable[Any]]) -> None:
        with self._lock:
            self._conn.executemany(sql, [tuple(r) for r in rows])
            self._conn.commit()

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, tuple(params)).fetchall()]

    def one(self, sql: str, params: Iterable[Any] = ()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ----- meta ------------------------------------------------------------
    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self.one("SELECT value FROM meta WHERE key=?", (key,))
        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        self.execute("INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    # ----- chunks ----------------------------------------------------------
    def chunks_for_document(self, document_id: str) -> list[dict]:
        return self.query("SELECT * FROM chunks WHERE document_id=? ORDER BY position", (document_id,))

    def chunks_by_ids(self, ids: list[str]) -> dict[str, dict]:
        if not ids:
            return {}
        out: dict[str, dict] = {}
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            marks = ",".join("?" * len(part))
            for r in self.query(f"SELECT * FROM chunks WHERE id IN ({marks})", part):
                out[r["id"]] = r
        return out

    def all_indexed_chunks(self) -> list[dict]:
        return self.query(
            "SELECT c.* FROM chunks c JOIN documents d ON d.id=c.document_id "
            "WHERE c.index_status='indexed' AND d.status IN ('indexed','partial') ORDER BY c.document_id, c.position")

    def log_failure(self, document_id: str, chunk_id: str | None, stage: str, error: str) -> None:
        self.execute("INSERT INTO index_failures(document_id,chunk_id,stage,error,created_at) VALUES(?,?,?,?,?)",
                     (document_id, chunk_id, stage, error[:500], time.time()))

    # ----- conversations ---------------------------------------------------
    def add_message(self, conversation_id: str, role: str, content: str, payload: dict | None = None) -> int:
        cur = self.execute("INSERT INTO messages(conversation_id,role,content,payload,created_at) VALUES(?,?,?,?,?)",
                           (conversation_id, role, content, json.dumps(payload) if payload else None, time.time()))
        self.execute("UPDATE conversations SET updated_at=? WHERE id=?", (time.time(), conversation_id))
        return cur.lastrowid

    def resolve_offer(self, cid, mid, old_payload, answer, payload, metrics) -> bool:
        """Update the original reply and log together, without creating a second user turn."""
        with self._lock, self._conn:
            changed = self._conn.execute(
                "UPDATE messages SET content=?, payload=? WHERE id=? AND conversation_id=? AND payload=? "
                "AND id=(SELECT MAX(id) FROM messages WHERE conversation_id=?)",
                (answer, json.dumps(payload), mid, cid, old_payload, cid))
            if changed.rowcount != 1:
                return False
            self._conn.execute(
                "UPDATE query_logs SET route=?,abstained=?,reasons=?,metrics=? WHERE id=? AND conversation_id=?",
                (*metrics, payload["query_log_id"], cid))
            self._conn.execute("UPDATE conversations SET updated_at=? WHERE id=?", (time.time(), cid))
            return True
