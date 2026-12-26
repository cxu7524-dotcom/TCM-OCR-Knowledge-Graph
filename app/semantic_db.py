"""SQLite ownership of whole-book candidates, immutable receipts and review events."""
from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import threading

from app import store

# Do not rely on knowledge_revision: regenerating the *rules* table also bumps it.
# Epoch catches even a move followed by a move back to the previous page order.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS semantic_epochs(
 book_id TEXT PRIMARY KEY REFERENCES books(book_id) ON DELETE CASCADE, epoch INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS semantic_jobs(
 job_id TEXT PRIMARY KEY, book_id TEXT NOT NULL REFERENCES books(book_id) ON DELETE CASCADE,
 stamp TEXT NOT NULL, configuration TEXT NOT NULL, prompt TEXT NOT NULL, live INTEGER NOT NULL,
 test_only INTEGER NOT NULL, status TEXT NOT NULL, started TEXT NOT NULL, updated TEXT NOT NULL,
 info TEXT NOT NULL DEFAULT '{}', active INTEGER NOT NULL DEFAULT 0,
 payload TEXT, digest TEXT, revision INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS semantic_history ON semantic_jobs(book_id,started);
CREATE UNIQUE INDEX IF NOT EXISTS semantic_active ON semantic_jobs(book_id) WHERE active=1;
CREATE UNIQUE INDEX IF NOT EXISTS semantic_running ON semantic_jobs(book_id) WHERE status='running';
CREATE TABLE IF NOT EXISTS semantic_events(
 seq INTEGER PRIMARY KEY, review_id TEXT UNIQUE NOT NULL,
 job_id TEXT NOT NULL REFERENCES semantic_jobs(job_id) ON DELETE CASCADE,
 request_id TEXT NOT NULL, event TEXT NOT NULL, digest TEXT NOT NULL,
 UNIQUE(job_id,request_id));
CREATE TRIGGER IF NOT EXISTS semantic_insert AFTER INSERT ON pages WHEN NEW.book_id IS NOT NULL
BEGIN
 UPDATE semantic_epochs SET epoch=epoch+1 WHERE book_id=NEW.book_id;
END;
CREATE TRIGGER IF NOT EXISTS semantic_delete AFTER DELETE ON pages WHEN OLD.book_id IS NOT NULL
BEGIN
 UPDATE semantic_epochs SET epoch=epoch+1 WHERE book_id=OLD.book_id;
END;
CREATE TRIGGER IF NOT EXISTS semantic_change
AFTER UPDATE OF book_id,page_no,identity_token,content_version,image_path ON pages
WHEN OLD.book_id IS NOT NEW.book_id OR OLD.page_no IS NOT NEW.page_no
 OR OLD.identity_token IS NOT NEW.identity_token OR OLD.content_version IS NOT NEW.content_version
 OR OLD.image_path IS NOT NEW.image_path
BEGIN
 UPDATE semantic_epochs SET epoch=epoch+1 WHERE book_id IN (OLD.book_id, NEW.book_id);
END;
"""
_schema_lock = threading.Lock()


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def database(write=False):
    store.init_db()
    with closing(store.connect()) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='semantic_events'").fetchone():
            with _schema_lock:
                conn.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA + "\nCOMMIT;")
        with conn:
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield conn


def current(conn, book_id):
    return conn.execute("SELECT * FROM semantic_jobs WHERE book_id=? AND active=1", (book_id,)).fetchone()


def latest(conn, book_id):
    return conn.execute("SELECT * FROM semantic_jobs WHERE book_id=? ORDER BY rowid DESC LIMIT 1",
                        (book_id,)).fetchone()
