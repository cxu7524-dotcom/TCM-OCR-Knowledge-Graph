# -*- coding: utf-8 -*-
"""
app/store.py —— SQLite + JSON 幂等入库层

继承自旧 A23 `agent/store.py` 的设计思想（原样保留三条）：
  1. 保真：每条数据都带 quote（原文摘抄）+ 定位坐标，绝不改写原文；
  2. 规范：幂等入库（同来源同内容重复跑不膨胀、不重复）；
  3. 批次：每次入库生成 run_id，同批数据同一批次号，可追溯。
改造点：
  - 旧关系型数据库及其驱动 → 标准库 sqlite3，零装机门槛；
  - 旧 loc（行号/段落号）扩展为 bbox[x1,y1,x2,y2] + line_id + col_id；
  - 表从「办公文档五表」换成「古籍页 / 文本块 / 实体 / 三元组 / 未确认归属 / 问答日志」；
  - 同时写一份 JSON 镜像到 data/store/，便于人工核对与前端直接消费。

幂等实现：run_id 默认由「来源指纹」确定性生成（同一输入 → 同一批次号），
配合 UNIQUE(page_id, ref, run_id) 约束 + INSERT OR IGNORE，重复跑零膨胀。

命令行：
    python -m app.store --init     建表（幂等）
    python -m app.store --stats    库统计
    python -m app.store --pages    页面清单
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
import logging
import secrets
import sqlite3
import threading
from functools import wraps
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .config import CONFIG
from .schemas import (
    Answer, Block, Book, BookCuration, BookImportJob, BookImportItem, CURATION_KINDS, Entity, GraphData, OCRResult, Triple,
    source_hash_of, sanitize_ocr_containers,
)

PATHS = CONFIG.paths
_PAGE_LOCK = threading.RLock()
_UNSET = object()
_LOG = logging.getLogger(__name__)


class CollationConflict(RuntimeError):
    """人工校勘的乐观并发冲突：调用方带来的 base_version 已经不是最新版本。

    单独成类而不用 ValueError：路由层要把它翻成 409（可重试），
    而参数写错应该是 400（要改输入），两者的前端提示完全不同。
    """

    def __init__(self, expected: int, current: int, message: str = ""):
        self.expected = int(expected or 0)
        self.current = int(current or 0)
        super().__init__(message or f"版本冲突：期望第 {self.expected} 版，当前已是第 {self.current} 版")


class CollationError(ValueError):
    """校勘请求参数/内容不合法（400）。"""


def _page_locked(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        with _PAGE_LOCK:
            return fn(*args, **kwargs)
    return wrapped


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def connect() -> sqlite3.Connection:
    """每次新建连接（FastAPI 多线程下更安全），开启外键与 WAL。"""
    PATHS.ensure_dirs()
    conn = sqlite3.connect(str(PATHS.db_path), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


SCHEMA_VERSION = "12"

DDL = """
CREATE TABLE IF NOT EXISTS block_revisions (page_id TEXT NOT NULL, block_ref TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1, updated_at TEXT NOT NULL, PRIMARY KEY(page_id,block_ref));
CREATE TABLE IF NOT EXISTS vlm_review_events (event_id TEXT PRIMARY KEY, page_id TEXT NOT NULL, review_id TEXT NOT NULL, block_ref TEXT NOT NULL, line_id TEXT NOT NULL DEFAULT '', action TEXT NOT NULL, before_text TEXT NOT NULL, after_text TEXT NOT NULL, content_version INTEGER NOT NULL, block_revision INTEGER NOT NULL, request_id TEXT, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_vlm_review_events_page ON vlm_review_events(page_id);
CREATE UNIQUE INDEX IF NOT EXISTS ux_vlm_review_events_request ON vlm_review_events(review_id,request_id) WHERE request_id IS NOT NULL;
CREATE TABLE IF NOT EXISTS vlm_review_items (
 review_id TEXT PRIMARY KEY, page_id TEXT NOT NULL, round_id TEXT NOT NULL, block_ref TEXT NOT NULL,
 line_id TEXT NOT NULL DEFAULT '', col_id INTEGER NOT NULL DEFAULT 0, reading_order INTEGER NOT NULL DEFAULT 0,
 bbox TEXT NOT NULL DEFAULT '[]', crop_bbox TEXT NOT NULL DEFAULT '[]', focus_bbox TEXT NOT NULL DEFAULT 'null',
 before_text TEXT NOT NULL DEFAULT '', before_hash TEXT NOT NULL DEFAULT '', proposed_text TEXT NOT NULL DEFAULT '',
 applied_text TEXT NOT NULL DEFAULT '', trigger_reasons TEXT NOT NULL DEFAULT '[]', gate_reason TEXT NOT NULL DEFAULT '',
 dose_mutation INTEGER NOT NULL DEFAULT 0, requires_manual_review INTEGER NOT NULL DEFAULT 0, confidence REAL DEFAULT NULL,
 dual_image INTEGER NOT NULL DEFAULT 0, cache_hit INTEGER NOT NULL DEFAULT 0, has_writable_block INTEGER NOT NULL DEFAULT 1,
 decision_status TEXT NOT NULL DEFAULT 'no_change', content_version INTEGER NOT NULL DEFAULT 1,
 expected_block_revision INTEGER DEFAULT NULL,
 result_text_hash TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL DEFAULT '', decided_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ix_vlm_review_items_page ON vlm_review_items(page_id, created_at, reading_order);

CREATE TABLE IF NOT EXISTS schema_meta (
    key    TEXT PRIMARY KEY,
    value  TEXT
);

CREATE TABLE IF NOT EXISTS page_generations (
    generation INTEGER PRIMARY KEY AUTOINCREMENT
);

CREATE TABLE IF NOT EXISTS upload_requests (
    request_id TEXT PRIMARY KEY,
    signature TEXT NOT NULL,
    page_id TEXT NOT NULL,
    response TEXT NOT NULL,
    deleted INTEGER NOT NULL DEFAULT 0,
    extract_status TEXT NOT NULL DEFAULT 'not_requested'
);

CREATE TABLE IF NOT EXISTS runs (
    run_id      TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    note        TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS books (
    book_id            TEXT PRIMARY KEY,
    title              TEXT NOT NULL DEFAULT '',
    description        TEXT NOT NULL DEFAULT '',
    author             TEXT NOT NULL DEFAULT '',
    dynasty            TEXT NOT NULL DEFAULT '',
    created_at         TEXT NOT NULL DEFAULT '',
    updated_at         TEXT NOT NULL DEFAULT '',
    knowledge_revision INTEGER NOT NULL DEFAULT 0
);

-- 整书生成始终只发布一份结果，不覆写历史单页表及其校勘版本。
CREATE TABLE IF NOT EXISTS book_generations (
    book_id TEXT PRIMARY KEY,
    manifest TEXT NOT NULL,
    generated_at TEXT NOT NULL,
    payload TEXT NOT NULL
);

-- 书级人工核定记录：来源页、页哈希映射和内容以 JSON 文本保存。
CREATE TABLE IF NOT EXISTS book_curations (
    curation_id   TEXT PRIMARY KEY,
    book_id       TEXT NOT NULL,
    kind          TEXT NOT NULL,
    target_key    TEXT NOT NULL,
    page_ids      TEXT NOT NULL DEFAULT '[]',
    source_hashes TEXT NOT NULL DEFAULT '{}',
    payload       TEXT NOT NULL DEFAULT '{}',
    note          TEXT DEFAULT '',
    status        TEXT NOT NULL DEFAULT 'active',
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_curations_book ON book_curations(book_id, status);
CREATE INDEX IF NOT EXISTS ix_curations_target ON book_curations(book_id, kind, target_key);
-- 同一书、类型和目标最多有一条生效记录，历史记录不受限制。
CREATE UNIQUE INDEX IF NOT EXISTS ux_curations_active
    ON book_curations(book_id, kind, target_key) WHERE status = 'active';

CREATE TABLE IF NOT EXISTS book_import_jobs (
    job_id TEXT PRIMARY KEY, book_id TEXT NOT NULL DEFAULT '',
    source_kind TEXT NOT NULL DEFAULT '', filename TEXT NOT NULL DEFAULT '',
    storage_path TEXT NOT NULL DEFAULT '', page_range TEXT NOT NULL DEFAULT '',
    dpi INTEGER NOT NULL DEFAULT 200, auto_extract INTEGER NOT NULL DEFAULT 1, status TEXT NOT NULL DEFAULT 'staged',
    total_source_pages INTEGER NOT NULL DEFAULT 0, selected_count INTEGER NOT NULL DEFAULT 0,
    succeeded_count INTEGER NOT NULL DEFAULT 0, failed_count INTEGER NOT NULL DEFAULT 0,
    pending_count INTEGER NOT NULL DEFAULT 0, skipped_count INTEGER NOT NULL DEFAULT 0,
    error TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT '', stage_manifest TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS ix_import_jobs_book ON book_import_jobs(book_id, updated_at);
CREATE TABLE IF NOT EXISTS book_import_items (
    item_id TEXT PRIMARY KEY, job_id TEXT NOT NULL, book_id TEXT NOT NULL DEFAULT '',
    item_index INTEGER NOT NULL DEFAULT 0, source_page_no INTEGER NOT NULL DEFAULT 0,
    source_label TEXT NOT NULL DEFAULT '', member_name TEXT NOT NULL DEFAULT '',
    target_page_no INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'pending',
    page_id TEXT NOT NULL DEFAULT '', error TEXT NOT NULL DEFAULT '', failure_stage TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ix_import_items_job ON book_import_items(job_id, item_index);

CREATE TABLE IF NOT EXISTS pages (
    page_id       TEXT PRIMARY KEY,
    book_id       TEXT DEFAULT '',
    page_no       INTEGER DEFAULT 0,
    image_path    TEXT,
    width         INTEGER DEFAULT 0,
    height        INTEGER DEFAULT 0,
    engine        TEXT,
    model_loaded  INTEGER DEFAULT 0,
    is_demo       INTEGER DEFAULT 1,
    source_hash   TEXT,
    run_id        TEXT,
    created_at    TEXT NOT NULL,
    dual_track_status   TEXT DEFAULT 'not_run',
    dual_track_evidence TEXT DEFAULT '',
    dual_track_audit    TEXT DEFAULT '',
    dual_track_run      INTEGER DEFAULT 0,
    extracted_content_version INTEGER DEFAULT NULL,
    extraction_deps TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS blocks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    page_id       TEXT NOT NULL,
    block_ref     TEXT NOT NULL,
    bbox          TEXT NOT NULL,
    line_id       TEXT,
    col_id        INTEGER DEFAULT 0,
    reading_order INTEGER DEFAULT 0,
    text          TEXT,
    text_norm     TEXT,
    kind          TEXT,
    conf          REAL DEFAULT 0,
    quote         TEXT,
    source_hash   TEXT,
    run_id        TEXT,
    UNIQUE(page_id, block_ref)
);
CREATE INDEX IF NOT EXISTS ix_blocks_page ON blocks(page_id);

CREATE TABLE IF NOT EXISTS entities (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    page_id       TEXT NOT NULL,
    name          TEXT,
    etype         TEXT,
    value         TEXT,
    block_ref     TEXT,
    bbox          TEXT,
    line_id       TEXT,
    quote         TEXT,
    source_hash   TEXT,
    extractor     TEXT,
    is_demo       INTEGER DEFAULT 1,
    run_id        TEXT,
    fingerprint   TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS ix_entities_page ON entities(page_id);

CREATE TABLE IF NOT EXISTS triples (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    page_id       TEXT NOT NULL,
    head          TEXT,
    relation      TEXT,
    tail          TEXT,
    evidence_refs TEXT,
    bbox          TEXT,
    line_id       TEXT,
    quote         TEXT,
    source_hash   TEXT,
    is_demo       INTEGER DEFAULT 1,
    run_id        TEXT,
    fingerprint   TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS ix_triples_page ON triples(page_id);

-- 未确认归属：抽取时「找不到可确认主体」的关系，不产出三元组，但留审计记录，
-- 供上传后核查（哪一页 / 哪一行 / 什么关系 / 什么客体 / 为什么没归）。
CREATE TABLE IF NOT EXISTS unresolved (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    page_id       TEXT NOT NULL,
    line_id       TEXT,
    relation      TEXT,
    tail          TEXT,
    reason        TEXT,
    bbox          TEXT,
    quote         TEXT,
    source_hash   TEXT,
    reading_order INTEGER DEFAULT 0,
    run_id        TEXT,
    created_at    TEXT NOT NULL,
    fingerprint   TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS ix_unresolved_page ON unresolved(page_id);

-- 正文方剂候选及字段溯源：按页整体覆盖，重复处理保持幂等。
CREATE TABLE IF NOT EXISTS formula_extractions (
    page_id TEXT PRIMARY KEY,
    payload TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS qa_logs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    question      TEXT,
    answer_text   TEXT,
    refused       INTEGER DEFAULT 0,
    refuse_reason TEXT,
    evidence_n    INTEGER DEFAULT 0,
    backend       TEXT,
    is_demo       INTEGER DEFAULT 1,
    created_at    TEXT NOT NULL
);

-- 人工校勘：草稿与修订记录。
-- 设计约束（三条都体现在表结构里）：
--   1. 草稿独立存放、**不进 blocks 表**，所以草稿永远不会被检索/图谱读到；
--   2. 修订记录只追加不覆盖，保留每版「改前 / 改后 / 理由 / 时间 / 版本」；
--   3. 乐观并发：草稿带 draft_version、确认带 base_version，两个标签页同时改不会静默覆盖。
CREATE TABLE IF NOT EXISTS collation_drafts (
    page_id        TEXT PRIMARY KEY,
    base_version   INTEGER NOT NULL DEFAULT 1,
    draft_version  INTEGER NOT NULL DEFAULT 1,
    payload        TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS collation_revisions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    page_id         TEXT NOT NULL,
    revision_no     INTEGER NOT NULL,
    kind            TEXT NOT NULL,             -- confirm | draft_snapshot
    base_version    INTEGER NOT NULL DEFAULT 1,
    content_version INTEGER NOT NULL DEFAULT 1,
    payload         TEXT NOT NULL,             -- 变更集：block_ref / before / after / reason
    summary         TEXT DEFAULT '',
    note            TEXT DEFAULT '',
    created_at      TEXT NOT NULL,
    UNIQUE(page_id, revision_no)
);
CREATE INDEX IF NOT EXISTS ix_collation_rev_page ON collation_revisions(page_id);
CREATE TABLE IF NOT EXISTS collation_reviews (
    page_id TEXT NOT NULL REFERENCES pages(page_id) ON DELETE CASCADE,
    scope TEXT NOT NULL,
    item_key TEXT NOT NULL,
    status TEXT NOT NULL,
    note TEXT NOT NULL,
    revision INTEGER NOT NULL,
    PRIMARY KEY(page_id, scope, item_key)
);

-- Remember which independently reviewable columns belong to each OCR block.
-- The catalog can count them without decoding every scan in the book.
CREATE TABLE IF NOT EXISTS collation_columns (
    page_id TEXT NOT NULL REFERENCES pages(page_id) ON DELETE CASCADE,
    block_ref TEXT NOT NULL,
    item_key TEXT NOT NULL,
    PRIMARY KEY(page_id, block_ref, item_key)
);

CREATE TABLE IF NOT EXISTS page_layouts (
    page_id TEXT NOT NULL REFERENCES pages(page_id) ON DELETE CASCADE,
    content_version INTEGER NOT NULL,
    line_ids TEXT NOT NULL,
    text TEXT NOT NULL,
    revision INTEGER NOT NULL,
    previous_text TEXT,
    PRIMARY KEY (page_id, content_version, line_ids)
);
"""


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    """轻量迁移：列不存在就 ALTER TABLE 补上，**不重建表、不丢已有数据**。"""
    cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def _schema_is_current(conn: sqlite3.Connection) -> bool:
    """读取已有版本；新数据库尚无版本表时需要迁移。"""
    table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_meta'"
    ).fetchone()
    if table is None:
        return False
    version = conn.execute(
        "SELECT value FROM schema_meta WHERE key='version'"
    ).fetchone()
    if version is None or version[0] != SCHEMA_VERSION:
        return False
    # 缺少任何必需的表或索引时进入补建事务。
    required = {("table", "vlm_review_items"), ("index", "ix_vlm_review_items_page"), ("table", "book_curations"), ("index", "ix_curations_book"),
                ("index", "ix_curations_target"), ("index", "ux_curations_active"),
                ("table", "book_import_jobs"), ("table", "book_import_items"), ("table", "book_generations"),
                ("index", "ix_import_jobs_book"), ("index", "ix_import_items_job"),
                ("table", "block_revisions"), ("table", "vlm_review_events"), ("table", "collation_columns"),
                ("index", "ux_vlm_review_events_request"), ("table", "page_layouts")}
    present = {(row[0], row[1]) for row in conn.execute(
        "SELECT type, name FROM sqlite_master WHERE tbl_name IN "
        "('book_generations','book_curations','book_import_jobs','book_import_items','vlm_review_items','block_revisions','vlm_review_events','page_layouts','collation_columns')"
    )}
    # 早期 v7 数据库已有导入表，但没有页面重算字段。
    page_columns = {row[1] for row in conn.execute("PRAGMA table_info(pages)")}
    return (required <= present and {"needs_recompute", "recompute_reason", "extracted_content_version", "extraction_deps"} <= page_columns
            and "auto_extract" in {r[1] for r in conn.execute("PRAGMA table_info(book_import_jobs)")}
            and "failure_stage" in {r[1] for r in conn.execute("PRAGMA table_info(book_import_items)")}
            and "expected_block_revision" in {r[1] for r in conn.execute("PRAGMA table_info(vlm_review_items)")}
            and "previous_text" in {r[1] for r in conn.execute("PRAGMA table_info(page_layouts)")}
            and "extract_status" in {r[1] for r in conn.execute("PRAGMA table_info(upload_requests)")})


def init_db() -> str:
    """在单个写事务中创建或无损升级数据库。"""
    PATHS.ensure_dirs()
    conn = connect()
    try:
        if _schema_is_current(conn):
            return str(PATHS.db_path)
        conn.execute("BEGIN IMMEDIATE")
        # 等待写锁期间可能已有其他连接完成迁移。
        if _schema_is_current(conn):
            conn.commit()
            return str(PATHS.db_path)
        # executescript 会隐式提交，因此逐条执行完整 SQL 语句。
        statement = ""
        for line in DDL.splitlines(keepends=True):
            statement += line
            if sqlite3.complete_statement(statement):
                conn.execute(statement)
                statement = ""
        if statement.strip():
            raise sqlite3.OperationalError("不完整的建表语句")
        old_version = conn.execute("SELECT value FROM schema_meta WHERE key='version'").fetchone()
        old_columns = {r[1] for r in conn.execute("PRAGMA table_info(pages)")}
        needs_extraction_backfill = ("extracted_content_version" not in old_columns or
                                     old_version is None or not str(old_version[0]).isdigit() or int(old_version[0]) < 8)
        _ensure_column(conn, "vlm_review_items", "expected_block_revision", "INTEGER")
        conn.execute("INSERT OR IGNORE INTO block_revisions SELECT page_id,block_ref,1,? FROM blocks WHERE kind<>'small_column_evidence'", (_now(),))
        _ensure_column(conn, "page_layouts", "previous_text", "TEXT")
        _ensure_column(conn, "pages", "identity_token", "TEXT DEFAULT ''")
        _ensure_column(conn, "pages", "success_generation", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "pages", "book_id", "TEXT DEFAULT ''")
        _ensure_column(conn, "pages", "page_no", "INTEGER DEFAULT 0")
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS ux_pages_book_page_no "
                     "ON pages(book_id, page_no) WHERE book_id <> '' AND page_no > 0")
        conn.execute("CREATE INDEX IF NOT EXISTS ix_pages_book_page_no "
                     "ON pages(book_id, page_no, page_id)")
        # 列级迁移（幂等）：旧库补 is_demo，保留数据
        _ensure_column(conn, "entities", "is_demo", "INTEGER DEFAULT 1")
        _ensure_column(conn, "triples", "is_demo", "INTEGER DEFAULT 1")
        _ensure_column(conn, "blocks", "evidence_role", "TEXT DEFAULT ''")
        _ensure_column(conn, "blocks", "evidence_status", "TEXT DEFAULT ''")
        _ensure_column(conn, "blocks", "parent_block_ref", "TEXT DEFAULT ''")
        _ensure_column(conn, "blocks", "evidence_engine", "TEXT DEFAULT ''")
        _ensure_column(conn, "entities", "llm_metadata", "TEXT DEFAULT ''")
        _ensure_column(conn, "triples", "llm_metadata", "TEXT DEFAULT ''")
        _ensure_column(conn, "unresolved", "llm_metadata", "TEXT DEFAULT ''")
        _ensure_column(conn, "pages", "extraction_meta", "TEXT DEFAULT ''")
        _ensure_column(conn, "pages", "ocr_payload", "TEXT DEFAULT ''")
        # 人工校勘：内容版本号。每次确认写入自增 1，供草稿/确认做乐观并发校验，
        # 同时进入语料指纹，确保「改了字但块数没变」也能触发语义索引重建。
        _ensure_column(conn, "pages", "content_version", "INTEGER DEFAULT 1")
        _ensure_column(conn, "pages", "extracted_content_version", "INTEGER DEFAULT NULL")
        _ensure_column(conn, "upload_requests", "extract_status", "TEXT NOT NULL DEFAULT 'not_requested'")
        _ensure_column(conn, "pages", "extraction_deps", "TEXT NOT NULL DEFAULT '[]'")
        _ensure_column(conn, "book_import_jobs", "auto_extract", "INTEGER NOT NULL DEFAULT 1")
        _ensure_column(conn, "book_import_items", "failure_stage", "TEXT NOT NULL DEFAULT ''")
        if needs_extraction_backfill:
            conn.execute("UPDATE pages SET extracted_content_version=COALESCE(content_version,1) "
                         "WHERE extracted_content_version IS NULL AND (COALESCE(extraction_meta,'')<>'' "
                         "OR EXISTS (SELECT 1 FROM formula_extractions fe WHERE fe.page_id=pages.page_id) "
                         "OR EXISTS (SELECT 1 FROM entities e WHERE e.page_id=pages.page_id) "
                         "OR EXISTS (SELECT 1 FROM triples t WHERE t.page_id=pages.page_id) "
                         "OR EXISTS (SELECT 1 FROM unresolved u WHERE u.page_id=pages.page_id))")
        _ensure_column(conn, "pages", "needs_recompute", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "pages", "recompute_reason", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "blocks", "text_original", "TEXT DEFAULT ''")
        # 阶段七：双轨状态与证据单独成列，便于不解析整份 payload 就能查「这页跑没跑、跑成什么」
        _ensure_column(conn, "pages", "dual_track_status", "TEXT DEFAULT 'not_run'")
        _ensure_column(conn, "pages", "dual_track_evidence", "TEXT DEFAULT ''")
        _ensure_column(conn, "pages", "dual_track_audit", "TEXT DEFAULT ''")
        # 「是否尝试过」必须独立成列：failed/skipped 也是有 run 状态的组合，
        # 只靠 status 反推会把 failed+run=true 读成 false（stage7-v2 修的缺陷）。
        _ensure_column(conn, "pages", "dual_track_run", "INTEGER DEFAULT 0")
        if old_version is None or old_version[0] != SCHEMA_VERSION:
            conn.execute("UPDATE books SET knowledge_revision=knowledge_revision+1")
        conn.execute("INSERT OR REPLACE INTO schema_meta(key,value) VALUES('version',?)",
                     (SCHEMA_VERSION,))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return str(PATHS.db_path)


def make_run_id(source_hash: str, kind: str = "ingest") -> str:
    """确定性批次号：同一来源指纹 → 同一 run_id，从根上保证重复跑不膨胀。"""
    return "run-" + source_hash_of(kind, source_hash) + "-" + (source_hash or "demo")[:8]


def _bbox_json(value: Any) -> str:
    try:
        return json.dumps(list(value or [0, 0, 0, 0]), ensure_ascii=False)
    except TypeError:
        return "[0,0,0,0]"


def _dual_json(value: Any) -> str:
    """双轨 payload 落库：None → ''（没跑/失败/跳过），[] → '[]'（跑了没检出）。

    两种「空」必须分开存，否则读回后无法区分 not_run 与 completed 无结果。
    """
    if value is None:
        return ""
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return ""


def _dual_evidence_from(value: Any) -> Optional[List[Dict[str, Any]]]:
    if value is None or value == "":
        return None
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, list) else None


AUDIT_FIELDS = ("page_id", "line_id", "relation", "tail", "reason",
                "bbox", "quote", "source_hash", "reading_order")
AUDIT_EXTRA_FIELDS = ("block_ref", "entry_id", "evidence", "candidate_entry_ids", "candidate_anchor",
                      "subject", "subject_evidence", "object_evidence", "anchor_evidence", "qualifier", "condition_evidence",
                      "scope_evidence", "reason_detail")


def _norm_audit(record: Any, page_id: str) -> Dict[str, Any]:
    """把一条「未确认归属」记录整理成固定字段，快照 / 接口 / 审计三处同一形状。"""
    u = record if isinstance(record, dict) else {}
    try:
        bbox = [float(v) for v in (u.get("bbox") or [0, 0, 0, 0])][:4]
    except (TypeError, ValueError):
        bbox = [0, 0, 0, 0]
    if len(bbox) != 4:
        bbox = [0, 0, 0, 0]
    out = {key: (u.get(key) if key != "bbox" else bbox) for key in AUDIT_FIELDS}
    out["page_id"] = str(out.get("page_id") or page_id)
    for key in ("line_id", "relation", "tail", "reason", "quote", "source_hash"):
        out[key] = str(out.get(key) or "")
    out["reading_order"] = int(out.get("reading_order") or 0)
    for key in AUDIT_EXTRA_FIELDS:
        if key in u:
            out[key] = u[key]
    return out



def issue_page_rerun(page_id: str) -> Optional[Dict[str, Any]]:
    """在写事务中签发单调序号，并绑定当前页面身份和原图。"""
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT identity_token,image_path,is_demo FROM pages WHERE page_id=?", (page_id,)).fetchone()
        if row is None:
            conn.rollback()
            return None
        identity = row["identity_token"]
        if not identity:
            identity = conn.execute("SELECT lower(hex(randomblob(16)))").fetchone()[0]
            conn.execute("UPDATE pages SET identity_token=? WHERE page_id=?", (identity, page_id))
        generation = conn.execute("INSERT INTO page_generations DEFAULT VALUES").lastrowid
        conn.commit()
        return {"identity": identity, "generation": generation, "image_path": row["image_path"] or "", "is_demo": bool(row["is_demo"])}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def page_image_record(page_id: str) -> Optional[Dict[str, Any]]:
    init_db()
    conn = connect()
    try:
        row = conn.execute("SELECT image_path FROM pages WHERE page_id=?", (page_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()

def allowed_page_image(image_path: str) -> Optional[Path]:
    """只解析受管上传或仓库古籍评测集中的图片。"""
    if not image_path or "\x00" in image_path:
        return None
    try:
        candidate = Path(image_path)
        if candidate.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}:
            return None
        upload = _upload_path(image_path)
        if upload is not None:
            return upload
        root = Path(__file__).resolve().parents[1]
        sample_root = (root / "古籍评测集").resolve()
        resolved = (candidate if candidate.is_absolute() else root / candidate).resolve()
        return resolved if sample_root in resolved.parents else None
    except (OSError, ValueError, RuntimeError):
        return None

@_page_locked
def save_page(
    ocr: OCRResult,
    entities: Optional[List[Entity]] = None,
    triples: Optional[List[Triple]] = None,
    run_id: Optional[str] = None,
    unresolved: Optional[List[Dict[str, Any]]] = None,
    formula_extraction: Optional[Dict[str, Any]] = None,
    extraction_meta: Optional[Dict[str, Any]] = None,
    collation: Optional[Dict[str, Any]] = None,
    *, book_id: Optional[str] = None, page_no: Optional[int] = None,
    upload_request: Optional[Dict[str, Any]] = None,
    rerun_token: Optional[Dict[str, Any]] = None, legacy_upload: bool = False,
) -> Dict[str, Any]:
    """一个事务内写入 page / blocks / entities / triples，并返回写入统计。

    run_id 为空时按 source_hash 确定性生成；重复调用不会新增任何行。
    unresolved 为「未确认归属」审计记录：传入即整页替换（先删后插），
    保证同一页重复处理不堆积、也不会留下上一版 OCR 的旧记录；
    传 None 表示本次不涉及（例如早期调用方），表内容原样保留。

    collation 为人校确认时的附加信息：{"base_version", "changes", "summary", "note"}。
    传入时在**同一个事务**里做三件事：校验版本 → content_version+1 → 追加修订记录并清掉草稿。
    因此确认失败不会留下「文字已换、版本没变」的混合状态。
    """
    init_db()
    entities = entities or []
    triples = triples or []
    rid = run_id or make_run_id(ocr.source_hash or ocr.page_id, "ingest")
    sh = ocr.source_hash or source_hash_of(ocr.page_id, "page")
    stat = {"run_id": rid, "page_id": ocr.page_id,
            "blocks": 0, "entities": 0, "triples": 0, "skipped": 0,
            "unresolved": 0}

    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        old_block_texts = _block_texts(conn, ocr.page_id)
        if upload_request:
            previous = _upload_receipt(conn, upload_request["request_id"], upload_request["signature"],
                                       legacy_signature=upload_request.get("legacy_signature"))
            if previous is not None:
                conn.rollback()
                return {"upload_replay": previous}
        current = conn.execute("SELECT book_id,page_no,source_hash,identity_token,success_generation,image_path,content_version FROM pages WHERE page_id=?",
                               (ocr.page_id,)).fetchone()
        if collation is not None and current is None:
            raise CollationConflict(collation.get("base_version") or 0, 0, "页面已删除")
        if current is not None and collation is None and extraction_meta is not None:
            if conn.execute("SELECT 1 FROM collation_revisions WHERE page_id=? AND kind='confirm' LIMIT 1",
                            (ocr.page_id,)).fetchone():
                raise BookValidationError("collation_protected", "页面已有确认的校勘正文，请保留原页并另行上传识别")
        if rerun_token is not None:
            if current is None or current["identity_token"] != rerun_token["identity"]:
                raise BookValidationError("page_not_found", "页面已删除或身份已变化，请重新打开页面")
            if current["success_generation"] > rerun_token["generation"]:
                raise BookValidationError("rerun_stale", "已有更新的识别结果，此次结果未保存")
            if (current["image_path"] or "") != rerun_token["image_path"]:
                raise BookValidationError("rerun_stale", "页面原图已变化，此次结果未保存")
            ocr.image_path = current["image_path"]
            generation = rerun_token["generation"]
        else:
            generation = conn.execute("INSERT INTO page_generations DEFAULT VALUES").lastrowid
        if legacy_upload and current and current["book_id"]:
            raise BookValidationError("book_page_requires_rerun", "书页不能通过旧上传覆盖，请使用单页重跑接口")
        if upload_request and current:
            raise BookValidationError("page_id_conflict", "页面 ID 已被占用，请重试")
        target_book, target_no = _page_destination(conn, ocr.page_id, current, book_id, page_no)
        if current and book_id is None and page_no is None and current["book_id"] is None and current["page_no"] == 0:
            target_book = None
        conn.execute("INSERT OR IGNORE INTO runs(run_id,kind,note,created_at) VALUES(?,?,?,?)",
                     (rid, "ingest", f"{ocr.page_id} · engine={ocr.engine}", _now()))
        cur = conn.execute(
            "INSERT OR IGNORE INTO pages"
            "(page_id,image_path,width,height,engine,model_loaded,is_demo,source_hash,run_id,created_at,"
            " dual_track_status,dual_track_evidence,dual_track_audit,dual_track_run,ocr_payload)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (ocr.page_id, ocr.image_path, ocr.width, ocr.height, ocr.engine,
             int(ocr.model_loaded), int(ocr.is_demo), sh, rid, _now(),
             ocr.dual_track_status or "not_run",
             _dual_json(ocr.dual_track_evidence),
             _dual_json(ocr.dual_track_audit),
             int(bool(getattr(ocr, "dual_track_run", False))),
             json.dumps(ocr.to_dict(), ensure_ascii=False)))
        stat["skipped"] += 1 if cur.rowcount == 0 else 0
        conn.execute("UPDATE pages SET book_id=?,page_no=?, identity_token=CASE WHEN COALESCE(identity_token, '')='' THEN lower(hex(randomblob(16))) ELSE identity_token END, success_generation=? WHERE page_id=?",
                     (target_book, target_no, generation, ocr.page_id))
        conn.execute("UPDATE pages SET needs_recompute=0,recompute_reason='' WHERE page_id=?", (ocr.page_id,))
        stat["book_id"] = target_book or ""
        stat["page_no"] = target_no

        if extraction_meta is not None:
            if current is not None:
                _persist_legacy_reviews(conn, ocr.page_id)
            previous = {r["block_ref"]: (r["text"], r["bbox"]) for r in conn.execute(
                "SELECT block_ref,text,bbox FROM blocks WHERE page_id=? AND kind<>'small_column_evidence'",
                (ocr.page_id,))}
            incoming = {b.block_ref or b.line_id: (b.text, _bbox_json(b.bbox))
                        for b in ocr.blocks if b.kind != "small_column_evidence"}
            if current is not None and collation is None and previous != incoming:
                # 只有底稿变化才推进版本，保留旧草稿供重新核对。
                conn.execute("UPDATE pages SET content_version=COALESCE(content_version,1)+1 WHERE page_id=?",
                             (ocr.page_id,))
            changed_refs = [ref for ref, value in previous.items() if incoming.get(ref) != value]
            _invalidate_column_reviews(conn, ocr.page_id, changed_refs)
            # 保留未受影响文本的复核，改过的正文与重抽取后的结构需要重新核对。
            conn.executemany(
                "UPDATE collation_reviews SET status='pending',revision=revision+1"
                " WHERE page_id=? AND scope='block' AND item_key=? AND status='confirmed'",
                [(ocr.page_id, ref) for ref in changed_refs])
            conn.execute(
                "UPDATE collation_reviews SET status='pending',revision=revision+1"
                " WHERE page_id=? AND scope='structure' AND status='confirmed'", (ocr.page_id,))
            if collation is None:
                conn.execute("UPDATE collation_reviews SET status='pending',revision=revision+1"
                             " WHERE page_id=? AND scope='filtered' AND status='confirmed'",
                             (ocr.page_id,))
            conn.execute("UPDATE pages SET image_path=?,width=?,height=?,engine=?,model_loaded=?,is_demo=?,source_hash=?,run_id=?,extraction_meta=?,ocr_payload=?,dual_track_status=?,dual_track_evidence=?,dual_track_audit=?,dual_track_run=? WHERE page_id=?",
                         (ocr.image_path, ocr.width, ocr.height, ocr.engine, int(ocr.model_loaded), int(ocr.is_demo), sh, rid,
                          json.dumps(extraction_meta, ensure_ascii=False), json.dumps(ocr.to_dict(), ensure_ascii=False),
                          ocr.dual_track_status or "not_run",
                          _dual_json(ocr.dual_track_evidence),
                          _dual_json(ocr.dual_track_audit),
                          int(bool(getattr(ocr, "dual_track_run", False))), ocr.page_id))
            for table in ("blocks", "entities", "triples"):
                conn.execute(f"DELETE FROM {table} WHERE page_id=?", (ocr.page_id,))

        # 子框证据与开关状态同步替换；不触碰原 OCR 块或其他页面。
        conn.execute("DELETE FROM blocks WHERE page_id=? AND kind=?", (ocr.page_id, "small_column_evidence"))
        for b in ocr.blocks:
            cur = conn.execute(
                "INSERT OR IGNORE INTO blocks"
                "(page_id,block_ref,bbox,line_id,col_id,reading_order,text,text_norm,kind,conf,quote,source_hash,run_id,evidence_role,evidence_status,parent_block_ref,evidence_engine,text_original)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ocr.page_id, b.block_ref or b.line_id, _bbox_json(b.bbox), b.line_id,
                 b.col_id, b.reading_order, b.text, b.text_norm, b.kind, b.conf,
                 b.quote, b.source_hash, rid, b.evidence_role, b.evidence_status, b.parent_block_ref, b.evidence_engine,
                 b.text_original or b.text))
            stat["blocks"] += cur.rowcount

        _update_block_revisions(conn, ocr.page_id, old_block_texts, _block_texts(conn, ocr.page_id))

        for e in entities:
            # 唯一键只由「页 + 内容」决定，与批次 / 来源指纹无关，重复跑不膨胀
            fp = (source_hash_of("entity-llm", ocr.page_id, e.entry_id, e.name, e.type, e.value)
                  if e.entry_id else source_hash_of("entity", ocr.page_id, e.name, e.type, e.value, e.quote))
            cur = conn.execute(
                "INSERT OR IGNORE INTO entities"
                "(page_id,name,etype,value,block_ref,bbox,line_id,quote,source_hash,extractor,is_demo,run_id,fingerprint,llm_metadata)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ocr.page_id, e.name, e.type, e.value, e.block_ref, _bbox_json(e.bbox),
                 e.line_id, e.quote, e.source_hash, e.extractor, int(e.is_demo), rid, fp,
                 json.dumps({"entry_id": e.entry_id, "evidence": e.evidence}, ensure_ascii=False)))
            stat["entities"] += cur.rowcount

        for t in triples:
            fp = (source_hash_of("triple-llm", ocr.page_id, t.entry_id, t.head, t.relation, t.tail, t.qualifier)
                  if t.entry_id else source_hash_of("triple", ocr.page_id, t.head, t.relation, t.tail))
            cur = conn.execute(
                "INSERT OR IGNORE INTO triples"
                "(page_id,head,relation,tail,evidence_refs,bbox,line_id,quote,source_hash,is_demo,run_id,fingerprint,llm_metadata)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ocr.page_id, t.head, t.relation, t.tail,
                 json.dumps(t.evidence_refs, ensure_ascii=False), _bbox_json(t.bbox),
                 t.line_id, t.quote, t.source_hash, int(t.is_demo), rid, fp,
                 json.dumps({"entry_id": t.entry_id, "qualifier": t.qualifier,
                             "subject_evidence": t.subject_evidence, "relation_evidence": t.relation_evidence,
                             "condition_evidence": t.condition_evidence}, ensure_ascii=False)))
            stat["triples"] += cur.rowcount

        if unresolved is not None:
            # 整页替换：避免同一页重跑后新旧两版审计记录并存
            conn.execute("DELETE FROM unresolved WHERE page_id=?", (ocr.page_id,))
            for u in unresolved:
                line_id = str(u.get("line_id") or "")
                relation = str(u.get("relation") or "")
                tail = str(u.get("tail") or "")
                metadata = {key: u[key] for key in AUDIT_EXTRA_FIELDS if key in u}
                fp = (source_hash_of("unresolved-llm", ocr.page_id, line_id, relation, tail,
                                     str(u.get("reason") or ""), json.dumps(metadata, ensure_ascii=False, sort_keys=True))
                      if metadata else source_hash_of("unresolved", ocr.page_id, line_id, relation, tail))
                cur = conn.execute(
                    "INSERT OR IGNORE INTO unresolved"
                    "(page_id,line_id,relation,tail,reason,bbox,quote,source_hash,"
                    "reading_order,run_id,created_at,fingerprint,llm_metadata)"
                    " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (ocr.page_id, line_id, relation, tail, str(u.get("reason") or ""),
                     _bbox_json(u.get("bbox")), str(u.get("quote") or ""),
                     str(u.get("source_hash") or ""), int(u.get("reading_order") or 0),
                     rid, _now(), fp, json.dumps(metadata, ensure_ascii=False)))
                stat["unresolved"] += cur.rowcount

        if formula_extraction is not None:
            conn.execute("INSERT OR REPLACE INTO formula_extractions(page_id,payload) VALUES(?,?)",
                         (ocr.page_id, json.dumps(formula_extraction, ensure_ascii=False)))
        if current:
            stored = conn.execute("SELECT book_id,page_no,source_hash FROM pages WHERE page_id=?",
                                  (ocr.page_id,)).fetchone()
            if any(current[key] != stored[key] for key in ("book_id", "page_no", "source_hash")):
                _stale_invalid_curations(conn, current["book_id"], stored["book_id"])
        _touch_books(conn, current["book_id"] if current else None, target_book)
        if upload_request:
            response = dict(upload_request["response"], ingest=stat)
            conn.execute("INSERT INTO upload_requests(request_id,signature,page_id,response) VALUES(?,?,?,?)",
                         (upload_request["request_id"], upload_request["signature"], ocr.page_id,
                          json.dumps(response, ensure_ascii=False)))

        collation_meta = None
        if collation is not None:
            # 版本校验与写入在同一事务：要么整页换新并记一版，要么什么都没发生
            row = conn.execute("SELECT content_version FROM pages WHERE page_id=?",
                               (ocr.page_id,)).fetchone()
            current_version = int((row[0] if row is not None else 1) or 1)
            expected = int(collation.get("base_version") or 0)
            if expected and expected != current_version:
                raise CollationConflict(expected, current_version)
            draft = conn.execute("SELECT base_version,draft_version FROM collation_drafts WHERE page_id=?",
                                 (ocr.page_id,)).fetchone()
            if draft and int(draft["base_version"] or 0) != current_version:
                raise CollationConflict(draft["base_version"], current_version, "草稿基于旧版正文，请先核对")
            expected_draft = collation.get("expected_draft_version")
            if expected_draft is not None:
                current_draft = draft["draft_version"] if draft else 0
                if expected_draft != current_draft:
                    raise CollationConflict(expected_draft, current_draft, "草稿已被更新，请重新载入页面")
            new_version = current_version + 1
            changes = list(collation.get("changes") or [])
            summary = str(collation.get("summary") or "")
            note = str(collation.get("note") or "")
            rev_row = conn.execute(
                "SELECT COALESCE(MAX(revision_no), 0) FROM collation_revisions WHERE page_id=?",
                (ocr.page_id,)).fetchone()
            revision_no = int((rev_row[0] if rev_row else 0) or 0) + 1
            conn.execute(
                "INSERT INTO collation_revisions"
                "(page_id,revision_no,kind,base_version,content_version,payload,summary,note,created_at)"
                " VALUES(?,?,?,?,?,?,?,?,?)",
                (ocr.page_id, revision_no, "confirm", expected or current_version, new_version,
                 json.dumps(changes, ensure_ascii=False), summary, note, _now()))
            conn.execute("UPDATE pages SET content_version=? WHERE page_id=?",
                         (new_version, ocr.page_id))
            # 确认即消费草稿：草稿与已确认版本不允许并存，否则刷新会看到过期草稿
            preserve_draft = bool(collation.get("preserve_draft")) and not changes
            if preserve_draft:
                if draft and int(draft["base_version"] or 0) == current_version:
                    conn.execute("UPDATE collation_drafts SET base_version=? WHERE page_id=?",
                                 (new_version, ocr.page_id))
            else:
                conn.execute("DELETE FROM collation_drafts WHERE page_id=?", (ocr.page_id,))
            collation_meta = {"content_version": new_version, "revision_no": revision_no,
                              "summary": summary, "note": note,
                              "confirmed_at": _now(), "change_count": len(changes),
                              "changes": changes}
        if extraction_meta is not None:
            conn.execute("UPDATE pages SET extracted_content_version=COALESCE(content_version,1) WHERE page_id=?", (ocr.page_id,))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    # JSON 镜像：完整快照，人工可直接核对（含 bbox / quote / source_hash）
    audit = ([_norm_audit(u, ocr.page_id) for u in unresolved]
             if unresolved is not None else get_unresolved(ocr.page_id))
    snapshot = {
        "page": ocr.to_dict(),
        "entities": [e.to_dict() for e in entities],
        "triples": [t.to_dict() for t in triples],
        # 未确认归属审计：不产出关系，但入库留存，上传后可核查
        "unresolved": audit,
        "run_id": rid,
        "is_demo": ocr.is_demo,
        "note": CONFIG.demo_badge if ocr.is_demo else "本地 OCR 真实识别（非命题单位样本）",
    }
    if extraction_meta is not None:
        snapshot["extraction"] = extraction_meta
    if collation_meta is not None:
        # 快照里只留摘要（逐条变更在 collation_revisions 表，可查全量）
        snapshot["collation"] = {k: v for k, v in collation_meta.items() if k != "changes"}
        stat["collation"] = collation_meta
    if formula_extraction is not None:
        snapshot["formula_extraction"] = formula_extraction
    else:
        previous = get_formula_extraction(ocr.page_id)
        if previous is not None:
            snapshot["formula_extraction"] = previous
    try:
        snap = PATHS.store_dir / "pages" / f"{ocr.page_id}.json"
        # page_id 可能带书页层级（如「丹方彚编/page_12」），先建父目录再写
        snap.parent.mkdir(parents=True, exist_ok=True)
        snap.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    except OSError:
        if extraction_meta is None:
            raise
    return stat


def _block_texts(conn, page_id):
    return {r['block_ref']: r['text'] for r in conn.execute("SELECT block_ref,text FROM blocks WHERE page_id=? AND kind<>'small_column_evidence'", (page_id,))}


def _update_block_revisions(conn, page_id, old, new):
    for ref in old.keys() | new.keys():
        existing = conn.execute("SELECT revision FROM block_revisions WHERE page_id=? AND block_ref=?", (page_id, ref)).fetchone()
        changed = ref not in old or ref not in new or old[ref] != new[ref]
        if existing:
            if changed:
                conn.execute("UPDATE block_revisions SET revision=revision+1,updated_at=? WHERE page_id=? AND block_ref=?", (_now(),page_id,ref))
        else:
            conn.execute("INSERT INTO block_revisions VALUES(?,?,?,?)", (page_id,ref,2 if ref in old and changed else 1,_now()))


def _replace_text_blocks(conn, page_id, blocks, run_id, *, evidence=False):
    old = _block_texts(conn, page_id) if not evidence else None
    kind = "=" if evidence else "<>"
    conn.execute(f"DELETE FROM blocks WHERE page_id=? AND kind{kind}?", (page_id, "small_column_evidence"))
    count = 0
    for b in blocks:
        if (b.kind == "small_column_evidence") != evidence:
            continue
        cur = conn.execute(
            "INSERT INTO blocks(page_id,block_ref,bbox,line_id,col_id,reading_order,text,text_norm,kind,conf,quote,source_hash,run_id,evidence_role,evidence_status,parent_block_ref,evidence_engine,text_original) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (page_id, b.block_ref or b.line_id, _bbox_json(b.bbox), b.line_id, b.col_id,
             b.reading_order, b.text, b.text_norm, b.kind, b.conf, b.quote, b.source_hash,
             run_id, b.evidence_role, b.evidence_status, b.parent_block_ref, b.evidence_engine,
             b.text_original or b.text))
        count += cur.rowcount
    if not evidence:
        _update_block_revisions(conn, page_id, old, _block_texts(conn, page_id))
    return count


def _text_changes(conn, page_id, blocks, *, bbox=False):
    old = {r["block_ref"]: (r["text"], r["bbox"]) if bbox else r["text"]
           for r in conn.execute("SELECT block_ref,text,bbox FROM blocks WHERE page_id=? AND kind<>'small_column_evidence'", (page_id,))}
    new = {b.block_ref or b.line_id: (b.text, _bbox_json(b.bbox)) if bbox else b.text
           for b in blocks if b.kind != "small_column_evidence"}
    return old != new, [ref for ref in old if old[ref] != new.get(ref)]


def _invalidate_column_reviews(conn, page_id, refs):
    # A fresh OCR run / whole-block replacement cannot attest to any particular column.
    pairs = [(page_id, ref) for ref in refs]
    conn.executemany(
        "UPDATE collation_reviews SET status='pending',revision=revision+1 "
        "WHERE scope='column' AND status='confirmed' AND (page_id,item_key) IN "
        "(SELECT page_id,item_key FROM collation_columns WHERE page_id=? AND block_ref=?)", pairs)
    conn.executemany("DELETE FROM collation_columns WHERE page_id=? AND block_ref=?", pairs)


def _pending_blocks(conn, page_id, refs, *, column_edits=()):
    _invalidate_column_reviews(conn, page_id, [ref for ref in refs if ref not in column_edits])
    conn.executemany("UPDATE collation_reviews SET status='pending',revision=revision+1 WHERE page_id=? AND scope='block' AND item_key=? AND status='confirmed'", [(page_id, ref) for ref in refs])


def _check_rerun(row, token):
    if row is None or row["identity_token"] != token["identity"]:
        raise BookValidationError("page_not_found", "页面不存在或身份已变化")
    if int(row["success_generation"] or 0) > token["generation"] or (row["image_path"] or "") != token["image_path"]:
        raise BookValidationError("rerun_stale", "页面识别状态已变化，此次结果未发布")


def _sync_page_snapshot(page_id, run_id=None):
    snapshot = get_page(page_id)
    if snapshot is None:
        return
    if run_id is not None:
        snapshot["run_id"] = run_id
    snap = PATHS.store_dir / "pages" / f"{page_id}.json"
    snap.parent.mkdir(parents=True, exist_ok=True)
    snap.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")


@_page_locked
def save_ocr_page(ocr: OCRResult, *, run_id: Optional[str] = None, book_id: Optional[str] = None,
                  page_no: Optional[int] = None, upload_request: Optional[Dict[str, Any]] = None,
                  rerun_token: Optional[Dict[str, Any]] = None, legacy_upload: bool = False) -> Dict[str, Any]:
    init_db()
    rid = run_id or make_run_id(ocr.source_hash or ocr.page_id, "ingest")
    sh = ocr.source_hash or source_hash_of(ocr.page_id, "page")
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        if upload_request:
            previous = _upload_receipt(conn, upload_request["request_id"], upload_request["signature"],
                                       legacy_signature=upload_request.get("legacy_signature"))
            if previous is not None:
                conn.rollback()
                return {"upload_replay": previous}
        row = conn.execute("SELECT * FROM pages WHERE page_id=?", (ocr.page_id,)).fetchone()
        if row and conn.execute("SELECT 1 FROM collation_revisions WHERE page_id=? AND kind='confirm' LIMIT 1", (ocr.page_id,)).fetchone():
            raise BookValidationError("collation_protected", "页面已有确认的校勘正文，请保留原页并另行上传识别")
        if rerun_token is not None:
            _check_rerun(row, rerun_token)
            ocr.image_path = row["image_path"]
            generation = rerun_token["generation"]
        else:
            generation = conn.execute("INSERT INTO page_generations DEFAULT VALUES").lastrowid
        if legacy_upload and row and row["book_id"]:
            raise BookValidationError("book_page_requires_rerun", "书页请使用单页重跑接口")
        if upload_request and row:
            raise BookValidationError("page_id_conflict", "页面 ID 已被占用")
        target_book, target_no = _page_destination(conn, ocr.page_id, row, book_id, page_no)
        if row and book_id is None and page_no is None and row["book_id"] is None and row["page_no"] == 0:
            target_book = None
        conn.execute("INSERT OR IGNORE INTO runs(run_id,kind,note,created_at) VALUES(?,?,?,?)", (rid, "ingest", ocr.page_id, _now()))
        changed, refs = _text_changes(conn, ocr.page_id, ocr.blocks, bbox=True)
        if row:
            _persist_legacy_reviews(conn, ocr.page_id)
            if changed:
                _pending_blocks(conn, ocr.page_id, refs)
                conn.execute("UPDATE collation_reviews SET status='pending',revision=revision+1 WHERE page_id=? AND scope='filtered' AND status='confirmed'", (ocr.page_id,))
        else:
            conn.execute("INSERT INTO pages(page_id,created_at,content_version,extracted_content_version,extraction_meta) VALUES(?,?,1,NULL,'')", (ocr.page_id, _now()))
        conn.execute("UPDATE pages SET image_path=?,width=?,height=?,engine=?,model_loaded=?,is_demo=?,source_hash=?,run_id=?,ocr_payload=?,dual_track_status=?,dual_track_evidence=?,dual_track_audit=?,dual_track_run=?,book_id=?,page_no=?,identity_token=CASE WHEN COALESCE(identity_token,'')='' THEN lower(hex(randomblob(16))) ELSE identity_token END,success_generation=?,content_version=COALESCE(content_version,1)+? WHERE page_id=?",
                     (ocr.image_path, ocr.width, ocr.height, ocr.engine, int(ocr.model_loaded), int(ocr.is_demo), sh, rid, json.dumps(ocr.to_dict(), ensure_ascii=False), ocr.dual_track_status or "not_run", _dual_json(ocr.dual_track_evidence), _dual_json(ocr.dual_track_audit), int(bool(ocr.dual_track_run)), target_book, target_no, generation, int(bool(row and changed)), ocr.page_id))
        count = _replace_text_blocks(conn, ocr.page_id, ocr.blocks, rid)
        if row and (row["book_id"], row["page_no"], row["source_hash"]) != (target_book, target_no, sh):
            _stale_invalid_curations(conn, row["book_id"], target_book)
        _touch_books(conn, row["book_id"] if row else None, target_book)
        saved = conn.execute("SELECT content_version,extracted_content_version FROM pages WHERE page_id=?", (ocr.page_id,)).fetchone()
        stat = dict(run_id=rid, page_id=ocr.page_id, book_id=target_book or "", page_no=target_no, blocks=count, content_version=int(saved[0] or 1), extracted_content_version=saved[1], text_changed=bool(row and changed))
        if upload_request:
            response = dict(upload_request["response"], ingest=stat)
            conn.execute("INSERT INTO upload_requests(request_id,signature,page_id,response,extract_status) VALUES(?,?,?,?,?)", (upload_request["request_id"], upload_request["signature"], ocr.page_id, json.dumps(response, ensure_ascii=False), upload_request.get("extract_status", "not_requested")))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    _sync_page_snapshot(ocr.page_id, rid)
    return stat


@_page_locked
def save_collation_text(page_id: str, ocr: OCRResult, collation: Dict[str, Any]) -> Dict[str, Any]:
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM pages WHERE page_id=?", (page_id,)).fetchone()
        if row is None:
            raise CollationConflict(collation.get("base_version") or 0, 0, "页面已删除")
        current = int(row["content_version"] or 1)
        expected = int(collation.get("base_version") or 0)
        if expected != current:
            raise CollationConflict(expected, current)
        draft = conn.execute("SELECT base_version,draft_version FROM collation_drafts WHERE page_id=?", (page_id,)).fetchone()
        if draft and int(draft["base_version"] or 0) != current:
            raise CollationConflict(draft["base_version"], current, "草稿基于旧版正文，请先核对")
        expected_draft = collation.get("expected_draft_version")
        if expected_draft is not None and expected_draft != (draft["draft_version"] if draft else 0):
            raise CollationConflict(expected_draft, draft["draft_version"] if draft else 0, "草稿已更新，请重新加载页面")
        _persist_legacy_reviews(conn, page_id)
        _, refs = _text_changes(conn, page_id, ocr.blocks)
        column_edits = {c["block_ref"]: c["column_changes"] for c in collation.get("changes", [])
                        if c.get("column_changes")}
        _pending_blocks(conn, page_id, refs, column_edits=column_edits)
        conn.executemany(
            "UPDATE collation_reviews SET status='pending',revision=revision+1 "
            "WHERE page_id=? AND scope='column' AND item_key=? AND status='confirmed'",
            [(page_id, item["block_ref"]) for edits in column_edits.values() for item in edits])
        _preserve_written_segments(conn, page_id, ocr.blocks, _effective_ocr_payload(row)[0])
        count = _replace_text_blocks(conn, page_id, ocr.blocks, row["run_id"])
        new_version = current + 1
        payload = ocr.to_dict()
        _project_page_review_audit(conn, page_id, payload)
        ocr.vlm_review_audit = payload.get("vlm_review_audit")
        conn.execute("UPDATE pages SET ocr_payload=?,source_hash=?,content_version=? WHERE page_id=?", (json.dumps(payload, ensure_ascii=False), ocr.source_hash, new_version, page_id))
        changes = list(collation.get("changes") or [])
        summary, note = str(collation.get("summary") or ""), str(collation.get("note") or "")
        rev = conn.execute("SELECT COALESCE(MAX(revision_no),0)+1 FROM collation_revisions WHERE page_id=?", (page_id,)).fetchone()[0]
        now = _now()
        conn.execute("INSERT INTO collation_revisions(page_id,revision_no,kind,base_version,content_version,payload,summary,note,created_at) VALUES(?,?,?,?,?,?,?,?,?)", (page_id, rev, "confirm", current, new_version, json.dumps(changes, ensure_ascii=False), summary, note, now))
        if collation.get("preserve_draft") and not changes:
            if draft:
                conn.execute("UPDATE collation_drafts SET base_version=? WHERE page_id=?", (new_version, page_id))
        else:
            conn.execute("DELETE FROM collation_drafts WHERE page_id=?", (page_id,))
        if row["source_hash"] != ocr.source_hash:
            _stale_invalid_curations(conn, row["book_id"])
        _touch_books(conn, row["book_id"])
        meta = dict(content_version=new_version, revision_no=rev, summary=summary, note=note, confirmed_at=now, change_count=len(changes), changes=changes)
        stat = dict(page_id=page_id, book_id=row["book_id"] or "", blocks=count, content_version=new_version, extracted_content_version=row["extracted_content_version"], collation=meta)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    _sync_page_snapshot(page_id)
    return stat


@_page_locked
def save_vlm_review_text(page_id: str, ocr: OCRResult, *, rerun_token: Optional[Dict[str, Any]] = None, expected_content_version: Optional[int] = None) -> Dict[str, Any]:
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM pages WHERE page_id=?", (page_id,)).fetchone()
        if row is None:
            raise BookValidationError("page_not_found", "页面不存在或已删除")
        if rerun_token is not None:
            _check_rerun(row, rerun_token)
        current = int(row["content_version"] or 1)
        if expected_content_version is not None and expected_content_version != current:
            raise CollationConflict(expected_content_version, current)
        _persist_legacy_reviews(conn, page_id)
        changed, refs = _text_changes(conn, page_id, ocr.blocks)
        if changed:
            _pending_blocks(conn, page_id, refs)
        _preserve_written_segments(conn, page_id, ocr.blocks, _effective_ocr_payload(row)[0], aligned_review=True)
        count = _replace_text_blocks(conn, page_id, ocr.blocks, row["run_id"])
        _insert_vlm_items(conn, page_id, ocr, current + int(changed))
        payload = ocr.to_dict()
        _project_page_review_audit(conn, page_id, payload)
        ocr.vlm_review_audit = payload.get("vlm_review_audit")
        conn.execute("UPDATE pages SET ocr_payload=?,source_hash=?,content_version=?,success_generation=? WHERE page_id=?", (json.dumps(payload, ensure_ascii=False), ocr.source_hash, current + int(changed), rerun_token["generation"] if rerun_token is not None else row["success_generation"], page_id))
        if changed or row["source_hash"] != ocr.source_hash:
            _stale_invalid_curations(conn, row["book_id"])
            _touch_books(conn, row["book_id"])
        stat = dict(page_id=page_id, book_id=row["book_id"] or "", blocks=count, text_changed=changed, content_version=current + int(changed), extracted_content_version=row["extracted_content_version"])
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    _sync_page_snapshot(page_id)
    return stat


def _snapshot_page_metadata(row):
    result = dict(row)
    payload = _parse_ocr_payload(result.pop("ocr_payload", None))
    for key in ("juan", "volume", "volume_no"):
        if key not in result and payload.get(key) is not None:
            result[key] = payload[key]
    return result


def _snapshot_body_blocks(conn, page_id, *, payload=None):
    return sorted(_page_blocks(conn, page_id, payload=payload, body_only=True),
                  key=lambda b: (b.reading_order, b.line_id, b.block_ref))


def _select_preceding_pages_sql(conn, page_id, book_id, page_no, *, max_leaves=3, include_blocks=False):
    """在调用方事务中选择可用的同书前序正文页。"""
    if not book_id or type(page_no) is not int or max_leaves <= 0:
        return []
    rows = conn.execute("SELECT * FROM pages WHERE book_id=? AND page_id<>? AND page_no<? ORDER BY page_no DESC, page_id",
                        (book_id, page_id, page_no)).fetchall()
    rows = [r for r in rows if type(r['page_no']) is int]
    counts = {}
    for row in rows:
        counts[row['page_no']] = counts.get(row['page_no'], 0) + 1
    selected = []
    for row in rows:
        if counts[row['page_no']] != 1:
            continue
        blocks = _snapshot_body_blocks(conn, row['page_id'])
        if not blocks:
            continue
        meta = _snapshot_page_metadata(row)
        if include_blocks:
            meta['blocks'] = blocks
        selected.append(meta)
        if len(selected) >= max_leaves:
            break
    return list(reversed(selected))


def _effective_preceding_pages(pages, target_page_no):
    """Return the ascending run of physically consecutive preceding pages."""
    if type(target_page_no) is not int:
        return []
    expected = target_page_no - 1
    effective = []
    for page in reversed(list(pages)):
        if page.get('page_no') != expected:
            break
        effective.append(page)
        expected -= 1
    return list(reversed(effective))


def _dependency_signature(page):
    return (page['page_id'], page.get('identity_token') or '',
            int(page.get('content_version') or 1), page.get('book_id') or '',
            int(page.get('page_no') or 0))


def _has_confirmed_cross_page_source(page_id, meta, formula_extraction):
    if meta.get('continuation_sources') or meta.get('applied_cross_page_shared_doses'):
        return True
    def contains_source(value):
        if isinstance(value, dict):
            if (value.get('prior_page_id') or value.get('continued_from_page_id') or
                    (value.get('source_page_id') and value['source_page_id'] != page_id)):
                return True
            return any(contains_source(v) for v in value.values())
        if isinstance(value, list):
            return any(contains_source(v) for v in value)
        return False
    return contains_source(formula_extraction)


def _evaluate_page_dependency_state(conn, row, *, formula_extraction=None) -> tuple[bool, str]:
    if (row['extracted_content_version'] is None or
            int(row['extracted_content_version']) != int(row['content_version'] or 1)):
        return bool(row['needs_recompute']), row['recompute_reason'] or ''
    if row['needs_recompute']:
        return True, row['recompute_reason'] or '前页依赖已变化'
    def decode(value, kind):
        try:
            parsed = json.loads(value or ('{}' if kind is dict else '[]'))
        except (TypeError, ValueError):
            parsed = None
        return parsed if isinstance(parsed, kind) else kind()
    meta = decode(row['extraction_meta'], dict)
    deps = decode(row['extraction_deps'], list)
    snap = meta.get('dependency_snapshot')
    page_id = row['page_id']
    if isinstance(snap, dict):
        if snap.get('check_preceding_context'):
            if (row['book_id'] or '') != (snap.get('book_id') or '') or row['page_no'] != snap.get('page_no'):
                return True, '页面归属或页序已变化'
            actual = _select_preceding_pages_sql(conn, page_id, row['book_id'], row['page_no'],
                                                 max_leaves=int(snap.get('max_leaves') or 3))
            actual = _effective_preceding_pages(actual, row['page_no'])
            preceding = _effective_preceding_pages(snap.get('preceding') or [], row['page_no'])
            if ([_dependency_signature(p) for p in actual] !=
                    [_dependency_signature(p) for p in preceding]):
                return True, '前页上下文已变化'
        for dep in snap.get('following') or []:
            d = conn.execute('SELECT page_id,identity_token,content_version,book_id,page_no FROM pages WHERE page_id=?', (dep['page_id'],)).fetchone()
            if d is None or _dependency_signature(dict(d)) != _dependency_signature(dep):
                return True, '后页共享剂量依赖已变化'
            if row['book_id'] and type(row['page_no']) is int:
                matches = conn.execute('SELECT page_id FROM pages WHERE book_id=? AND page_no=?',
                                       (row['book_id'], row['page_no'] + 1)).fetchall()
                if len(matches) != 1 or matches[0]['page_id'] != dep['page_id']:
                    return True, '后页共享剂量依赖已变化'
        return False, ''
    if deps:
        if not all(isinstance(d, dict) and all(k in d for k in ('page_id', 'content_version', 'book_id', 'page_no')) for d in deps):
            return True, '历史跨页依赖缺少可验证快照，请重新生成'
        if meta.get('mode') == 'formula_card':
            preceding = _effective_preceding_pages(
                [d for d in deps if not (type(row['page_no']) is int and d['page_no'] == row['page_no'] + 1)],
                row['page_no'])
            following = [d for d in deps if type(row['page_no']) is int and d['page_no'] == row['page_no'] + 1]
            deps = preceding + following
        for dep in deps:
            d = conn.execute('SELECT page_id,identity_token,content_version,book_id,page_no FROM pages WHERE page_id=?', (dep['page_id'],)).fetchone()
            if d is None or _dependency_signature(dict(d)) != _dependency_signature(dep):
                return True, '跨页依赖已变化'
        if meta.get('mode') == 'formula_card':
            actual = _effective_preceding_pages(
                _select_preceding_pages_sql(conn, page_id, row['book_id'], row['page_no']), row['page_no'])
            if [_dependency_signature(p) for p in actual] != [_dependency_signature(p) for p in preceding]:
                return True, '前页上下文已变化'
        return False, ''
    if formula_extraction is None:
        formula = conn.execute('SELECT payload FROM formula_extractions WHERE page_id=?', (page_id,)).fetchone()
        formula_extraction = decode(formula[0], dict) if formula else None
    if _has_confirmed_cross_page_source(page_id, meta, formula_extraction):
        return True, '历史跨页结果缺少可验证的前页快照，请重新生成'
    return False, ''


@_page_locked
def get_page_extraction_snapshot(page_id: str, *, max_leaves: int = 3) -> Optional[Dict[str, Any]]:
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN")
        row = conn.execute("SELECT * FROM pages WHERE page_id=?", (page_id,)).fetchone()
        if row is None:
            return None
        payload, _ = _effective_ocr_payload(row)
        ocr = OCRResult.from_dict(payload)
        ocr.blocks = _snapshot_body_blocks(conn, page_id, payload=payload)
        formula = conn.execute("SELECT payload FROM formula_extractions WHERE page_id=?", (page_id,)).fetchone()
        preceding = _select_preceding_pages_sql(conn, page_id, row['book_id'], row['page_no'],
                                               max_leaves=max_leaves, include_blocks=True)
        following = None
        if row['book_id'] and type(row['page_no']) is int:
            matches = conn.execute("SELECT * FROM pages WHERE book_id=? AND page_no=?",
                                   (row['book_id'], row['page_no'] + 1)).fetchall()
            if len(matches) == 1:
                following = _snapshot_page_metadata(matches[0])
                following['blocks'] = _snapshot_body_blocks(conn, following['page_id'])
        meta = _snapshot_page_metadata(row)
        formula_data = json.loads(formula[0]) if formula else None
        needs_recompute, reason = _evaluate_page_dependency_state(conn, row, formula_extraction=formula_data)
        return dict(page_id=page_id, identity_token=row["identity_token"], content_version=int(row["content_version"] or 1), extracted_content_version=row["extracted_content_version"], book_id=row["book_id"], page_no=row["page_no"], is_demo=bool(row["is_demo"]), image_path=row["image_path"], needs_recompute=needs_recompute, recompute_reason=reason, ocr=ocr, extraction=json.loads(row["extraction_meta"]) if row["extraction_meta"] else None, extraction_deps=json.loads(row['extraction_deps'] or '[]'), formula_extraction=formula_data, preceding_pages=preceding, following_page=following, **{k: meta[k] for k in ('juan', 'volume', 'volume_no') if k in meta})
    finally:
        conn.close()


@_page_locked
def save_page_extraction(page_id: str, *, identity_token: str, expected_content_version: int,
                         dependency_versions: Sequence[Dict[str, Any]] = (), entities: List[Entity],
                         triples: List[Triple], unresolved: List[Dict[str, Any]],
                         formula_extraction: Dict[str, Any], extraction_meta: Dict[str, Any],
                         small_column_evidence: Optional[List[Block]] = None,
                         run_id: Optional[str] = None, expected_book_id: Any = _UNSET,
                         expected_page_no: Any = _UNSET, check_preceding_context: bool = False,
                         max_preceding_leaves: int = 3,
                         expected_preceding: Optional[Sequence[Dict[str, Any]]] = None,
                         expected_following: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT identity_token,content_version,book_id,page_no,ocr_payload,is_demo,source_hash FROM pages WHERE page_id=?", (page_id,)).fetchone()
        if row is None or (row["identity_token"] or "") != (identity_token or ""):
            raise BookValidationError("extraction_page_changed", "页面已删除或身份已变化，此次生成结果未发布")
        current = int(row["content_version"] or 1)
        if current != int(expected_content_version):
            raise BookValidationError("extraction_stale", "页面正文已更新，此次生成结果已过期未发布")
        if ((expected_book_id is not _UNSET and (row['book_id'] or '') != (expected_book_id or ''))
                or (expected_page_no is not _UNSET and row['page_no'] != expected_page_no)):
            raise BookValidationError("extraction_dependency_stale", "页面归属或页序已变化，此次生成结果已过期未发布")
        if check_preceding_context:
            actual = _select_preceding_pages_sql(conn, page_id, row['book_id'], row['page_no'],
                                                max_leaves=max_preceding_leaves)
            actual = _effective_preceding_pages(actual, row['page_no'])
            expected_preceding = _effective_preceding_pages(expected_preceding or (), row['page_no'])
            dependency_versions = list(expected_preceding) + list(expected_following or ())
            if ([_dependency_signature(p) for p in actual] !=
                    [_dependency_signature(p) for p in expected_preceding]):
                raise BookValidationError("extraction_dependency_stale", "前页上下文已变化，此次生成结果已过期未发布")
        for dep in list(dependency_versions) + list(expected_following or ()):
            d = conn.execute("SELECT page_id,identity_token,content_version,book_id,page_no FROM pages WHERE page_id=?", (dep["page_id"],)).fetchone()
            if d is None or _dependency_signature(dict(d)) != _dependency_signature(dep):
                raise BookValidationError("extraction_dependency_stale", "跨页依赖已变化，此次生成结果已过期未发布")
        rid = run_id or make_run_id(row["source_hash"] or page_id, "extract")
        stat = dict(run_id=rid, page_id=page_id, book_id=row["book_id"] or "", entities=0, triples=0, unresolved=0, content_version=current, extracted_content_version=current)
        conn.execute("INSERT OR IGNORE INTO runs(run_id,kind,note,created_at) VALUES(?,?,?,?)", (rid, "extract", page_id, _now()))
        for table in ("entities", "triples", "unresolved"):
            conn.execute(f"DELETE FROM {table} WHERE page_id=?", (page_id,))
        for e in entities:
            # 唯一键只由「页 + 内容」决定，与批次 / 来源指纹无关，重复跑不膨胀
            fp = (source_hash_of("entity-llm", page_id, e.entry_id, e.name, e.type, e.value)
                  if e.entry_id else source_hash_of("entity", page_id, e.name, e.type, e.value, e.quote))
            cur = conn.execute(
                "INSERT OR IGNORE INTO entities"
                "(page_id,name,etype,value,block_ref,bbox,line_id,quote,source_hash,extractor,is_demo,run_id,fingerprint,llm_metadata)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (page_id, e.name, e.type, e.value, e.block_ref, _bbox_json(e.bbox),
                 e.line_id, e.quote, e.source_hash, e.extractor, int(e.is_demo), rid, fp,
                 json.dumps({"entry_id": e.entry_id, "evidence": e.evidence}, ensure_ascii=False)))
            stat["entities"] += cur.rowcount

        for t in triples:
            fp = (source_hash_of("triple-llm", page_id, t.entry_id, t.head, t.relation, t.tail, t.qualifier)
                  if t.entry_id else source_hash_of("triple", page_id, t.head, t.relation, t.tail))
            cur = conn.execute(
                "INSERT OR IGNORE INTO triples"
                "(page_id,head,relation,tail,evidence_refs,bbox,line_id,quote,source_hash,is_demo,run_id,fingerprint,llm_metadata)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (page_id, t.head, t.relation, t.tail,
                 json.dumps(t.evidence_refs, ensure_ascii=False), _bbox_json(t.bbox),
                 t.line_id, t.quote, t.source_hash, int(t.is_demo), rid, fp,
                 json.dumps({"entry_id": t.entry_id, "qualifier": t.qualifier,
                             "subject_evidence": t.subject_evidence, "relation_evidence": t.relation_evidence,
                             "condition_evidence": t.condition_evidence}, ensure_ascii=False)))
            stat["triples"] += cur.rowcount

        if unresolved is not None:
            # 整页替换：避免同一页重跑后新旧两版审计记录并存
            conn.execute("DELETE FROM unresolved WHERE page_id=?", (page_id,))
            for u in unresolved:
                line_id = str(u.get("line_id") or "")
                relation = str(u.get("relation") or "")
                tail = str(u.get("tail") or "")
                metadata = {key: u[key] for key in AUDIT_EXTRA_FIELDS if key in u}
                fp = (source_hash_of("unresolved-llm", page_id, line_id, relation, tail,
                                     str(u.get("reason") or ""), json.dumps(metadata, ensure_ascii=False, sort_keys=True))
                      if metadata else source_hash_of("unresolved", page_id, line_id, relation, tail))
                cur = conn.execute(
                    "INSERT OR IGNORE INTO unresolved"
                    "(page_id,line_id,relation,tail,reason,bbox,quote,source_hash,"
                    "reading_order,run_id,created_at,fingerprint,llm_metadata)"
                    " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (page_id, line_id, relation, tail, str(u.get("reason") or ""),
                     _bbox_json(u.get("bbox")), str(u.get("quote") or ""),
                     str(u.get("source_hash") or ""), int(u.get("reading_order") or 0),
                     rid, _now(), fp, json.dumps(metadata, ensure_ascii=False)))
                stat["unresolved"] += cur.rowcount

        conn.execute("INSERT OR REPLACE INTO formula_extractions(page_id,payload) VALUES(?,?)", (page_id, json.dumps(formula_extraction, ensure_ascii=False)))
        _replace_text_blocks(conn, page_id, small_column_evidence or [], rid, evidence=True)
        meta = dict(extraction_meta)
        meta['dependency_snapshot'] = {'version': 1, 'check_preceding_context': bool(check_preceding_context),
            'max_leaves': int(max_preceding_leaves), 'book_id': row['book_id'] or '', 'page_no': row['page_no'],
            'preceding': [dict(p) for p in (expected_preceding or ())],
            'following': [dict(p) for p in (expected_following or ())]}
        conn.execute("UPDATE pages SET extraction_meta=?,extracted_content_version=?,extraction_deps=?,needs_recompute=0,recompute_reason='' WHERE page_id=?", (json.dumps(meta, ensure_ascii=False), current, json.dumps(list(dependency_versions), ensure_ascii=False), page_id))
        conn.execute("UPDATE collation_reviews SET status='pending',revision=revision+1 WHERE page_id=? AND scope='structure' AND status='confirmed'", (page_id,))
        _touch_books(conn, row["book_id"])
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    _sync_page_snapshot(page_id, rid)
    return stat


def save_graph(graph: GraphData) -> Path:
    """图谱 JSON 镜像（前端 /api/graph 也读它）。"""
    PATHS.ensure_dirs()
    out = PATHS.store_dir / "graph.json"
    out.write_text(json.dumps(graph.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def log_qa(question: str, answer: Answer) -> None:
    """问答日志入库，供拒答率 / 可溯源率审计使用。"""
    init_db()
    conn = connect()
    try:
        conn.execute(
            "INSERT INTO qa_logs(question,answer_text,refused,refuse_reason,evidence_n,backend,is_demo,created_at)"
            " VALUES(?,?,?,?,?,?,?,?)",
            (question, answer.text, int(answer.refused), answer.refuse_reason,
             len(answer.evidences), answer.backend, int(answer.is_demo), _now()))
        conn.commit()
    finally:
        conn.close()


class BookValidationError(ValueError):
    """书籍输入无效；code 可供存储调用方及 REST 层稳定区分错误。"""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def _import_job(conn: sqlite3.Connection, job_id: str, book_id: Optional[str] = None):
    row = conn.execute("SELECT * FROM book_import_jobs WHERE job_id=?", (job_id,)).fetchone()
    if row is None or (book_id is not None and row["book_id"] != book_id):
        raise BookValidationError("import_job_not_found", "导入批次不存在")
    return BookImportJob.from_dict(dict(row))


def _import_items(conn: sqlite3.Connection, job_id: str) -> List[BookImportItem]:
    return [BookImportItem.from_dict(dict(row)) for row in conn.execute(
        "SELECT * FROM book_import_items WHERE job_id=? ORDER BY item_index", (job_id,))]


def _recompute_import_job_counts(conn: sqlite3.Connection, job_id: str) -> None:
    counts = {row[0]: row[1] for row in conn.execute(
        "SELECT status,COUNT(*) FROM book_import_items WHERE job_id=? GROUP BY status", (job_id,))}
    conn.execute("UPDATE book_import_jobs SET succeeded_count=?,failed_count=?,pending_count=? WHERE job_id=?",
                 (counts.get('succeeded', 0), counts.get('failed', 0),
                  counts.get('pending', 0) + counts.get('processing', 0), job_id))


def _recover_stale_import_items(conn: sqlite3.Connection, job_id: Optional[str] = None,
                                timeout_seconds: int = 120) -> int:
    cutoff = (datetime.now() - timedelta(seconds=timeout_seconds)).strftime("%Y-%m-%d %H:%M:%S")
    where = "status='processing' AND updated_at<=?"
    args: List[Any] = [cutoff]
    if job_id is not None:
        where += " AND job_id=?"
        args.append(job_id)
    affected = [row[0] for row in conn.execute(
        "SELECT DISTINCT job_id FROM book_import_items WHERE " + where, args)]
    count = conn.execute("UPDATE book_import_items SET status='pending',updated_at=? WHERE " + where,
                         [_now(), *args]).rowcount
    for affected_id in affected:
        _recompute_import_job_counts(conn, affected_id)
        conn.execute("UPDATE book_import_jobs SET status='paused',updated_at=? "
                     "WHERE job_id=? AND status='running' AND NOT EXISTS "
                     "(SELECT 1 FROM book_import_items WHERE job_id=? AND status='processing')",
                     (_now(), affected_id, affected_id))
    return count


def _cleanup_import_path(storage_path: str) -> bool:
    if not storage_path:
        return False
    from .book_import import cleanup_dir
    return cleanup_dir(Path(storage_path).parent,
                       allowed_root=getattr(PATHS, "imports_dir", PATHS.store_dir / "imports"))


@_page_locked
def create_staged_import(*, source_kind: str, filename: str, storage_path: str,
                         total_source_pages: int, skipped_count: int = 0,
                         stage_items: Optional[List[Dict[str, Any]]] = None,
                         job_id: Optional[str] = None, stale_stage_hours: int = 24) -> BookImportJob:
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        cutoff = (datetime.now() - timedelta(hours=stale_stage_hours)).strftime("%Y-%m-%d %H:%M:%S")
        stale = conn.execute("SELECT job_id,storage_path FROM book_import_jobs "
                             "WHERE status='staged' AND updated_at<=? AND NOT EXISTS "
                             "(SELECT 1 FROM book_import_items WHERE job_id=book_import_jobs.job_id)",
                             (cutoff,)).fetchall()
        conn.executemany("DELETE FROM book_import_jobs WHERE job_id=?", [(row['job_id'],) for row in stale])
        job_id = job_id or "imp-" + secrets.token_hex(8)
        if conn.execute("SELECT 1 FROM book_import_jobs WHERE job_id=?", (job_id,)).fetchone():
            raise BookValidationError("import_job_exists", "导入批次已存在")
        now = _now()
        conn.execute("INSERT INTO book_import_jobs "
                     "(job_id,source_kind,filename,storage_path,total_source_pages,skipped_count,"
                     "stage_manifest,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
                     (job_id, source_kind, filename, storage_path, total_source_pages, skipped_count,
                      json.dumps(stage_items or [], ensure_ascii=False), now, now))
        job = _import_job(conn, job_id)
        conn.commit()
        for row in stale:
            _cleanup_import_path(row['storage_path'])
        return job
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_staged_import_manifest(job_id: str) -> Optional[Dict[str, Any]]:
    init_db()
    conn = connect()
    try:
        row = conn.execute("SELECT * FROM book_import_jobs WHERE job_id=? AND status='staged'", (job_id,)).fetchone()
        if row is None:
            return None
        items = json.loads(row['stage_manifest'])
        return {"job": BookImportJob.from_dict(dict(row)), "items": items}
    finally:
        conn.close()


@_page_locked
def activate_import_job(job_id: str, *, book_id: str, page_range: str, dpi: int,
                        selected_items: List[Dict[str, Any]], auto_extract: bool = True) -> Dict[str, Any]:
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        job = _import_job(conn, job_id)
        if job.status != 'staged':
            raise BookValidationError("import_job_invalid_state", "导入批次状态不允许启动")
        if not conn.execute("SELECT 1 FROM books WHERE book_id=?", (book_id,)).fetchone():
            raise BookValidationError("book_not_found", "书籍不存在")
        now = _now()
        conn.executemany("INSERT INTO book_import_items "
                         "(item_id,job_id,book_id,item_index,source_page_no,source_label,member_name,updated_at) "
                         "VALUES (?,?,?,?,?,?,?,?)",
                         [(f"{job_id}:{idx}", job_id, book_id, idx, item.get('source_page_no', 0),
                           item.get('source_label', ''), item.get('member_name', ''), now)
                          for idx, item in enumerate(selected_items, 1)])
        conn.execute("UPDATE book_import_jobs SET book_id=?,page_range=?,dpi=?,auto_extract=?,status='ready',"
                     "selected_count=?,succeeded_count=0,failed_count=0,pending_count=?,error='',updated_at=? "
                     "WHERE job_id=?", (book_id, page_range, dpi, int(auto_extract), len(selected_items), len(selected_items), now, job_id))
        result = {"job": _import_job(conn, job_id), "items": _import_items(conn, job_id)}
        conn.commit()
        return result
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@_page_locked
def list_book_imports(book_id: str, *, timeout_seconds: int = 120) -> List[BookImportJob]:
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        _recover_stale_import_items(conn, timeout_seconds=timeout_seconds)
        jobs = [BookImportJob.from_dict(dict(row)) for row in conn.execute(
            "SELECT * FROM book_import_jobs WHERE book_id=? AND status<>'staged' "
            "ORDER BY updated_at DESC,created_at DESC", (book_id,))]
        conn.commit()
        return jobs
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@_page_locked
def get_import_job(job_id: str, *, book_id: Optional[str] = None, include_items: bool = True,
                   timeout_seconds: int = 120) -> Optional[Dict[str, Any]]:
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        _recover_stale_import_items(conn, job_id, timeout_seconds)
        row = conn.execute("SELECT * FROM book_import_jobs WHERE job_id=?", (job_id,)).fetchone()
        result = None
        if row is not None and (book_id is None or row['book_id'] == book_id):
            result = {"job": BookImportJob.from_dict(dict(row)),
                      "items": _import_items(conn, job_id) if include_items else []}
        conn.commit()
        return result
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@_page_locked
def claim_next_import_item(job_id: str, *, book_id: Optional[str] = None, item_id: Optional[str] = None,
                           timeout_seconds: int = 120) -> Dict[str, Any]:
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        pre_status = _import_job(conn, job_id, book_id).status
        recovered = _recover_stale_import_items(conn, job_id, timeout_seconds)
        job = _import_job(conn, job_id, book_id)
        recovered_running = pre_status == 'running' and recovered > 0
        if job.status == 'cancelled':
            raise BookValidationError("import_job_cancelled", "导入批次已取消")
        if job.status == 'staged':
            raise BookValidationError("import_job_invalid_state", "导入批次尚未启动")
        if item_id is not None:
            row = conn.execute("SELECT * FROM book_import_items WHERE job_id=? AND item_id=?", (job_id, item_id)).fetchone()
            if row is None:
                raise BookValidationError("import_item_not_found", "导入页条目不存在")
            item = BookImportItem.from_dict(dict(row))
            if item.status == 'succeeded':
                conn.commit()
                return {"job": job, "item": item, "already_succeeded": True, "done": False}
            if item.status == 'processing':
                raise BookValidationError("import_item_busy", "该页面正在识别中，请稍候")
            if item.status == 'pending' and job.status == 'paused' and not recovered_running:
                raise BookValidationError("import_job_paused", "导入批次已暂停，请先点击继续")
            if item.status not in ('pending', 'failed'):
                raise BookValidationError("import_job_invalid_state", "导入页状态不允许处理")
        else:
            if job.status == 'paused' and not recovered_running:
                raise BookValidationError("import_job_paused", "导入批次已暂停，请先点击继续")
            if conn.execute("SELECT 1 FROM book_import_items WHERE job_id=? AND status='processing'", (job_id,)).fetchone():
                raise BookValidationError("import_item_busy", "当前已有页面正在识别中，请稍候")
            row = conn.execute("SELECT * FROM book_import_items WHERE job_id=? AND status='pending' "
                               "ORDER BY item_index LIMIT 1", (job_id,)).fetchone()
            if row is None:
                _recompute_import_job_counts(conn, job_id)
                job = _import_job(conn, job_id)
                conn.execute("UPDATE book_import_jobs SET status=?,updated_at=? WHERE job_id=?",
                             ('completed_with_errors' if job.failed_count else 'completed', _now(), job_id))
                result = {"job": _import_job(conn, job_id), "item": None, "already_succeeded": False, "done": True}
                conn.commit()
                return result
            item = BookImportItem.from_dict(dict(row))
        now = _now()
        conn.execute("UPDATE book_import_items SET status='processing',error='',updated_at=? WHERE item_id=?", (now, item.item_id))
        conn.execute("UPDATE book_import_jobs SET status='running',updated_at=? WHERE job_id=?", (now, job_id))
        _recompute_import_job_counts(conn, job_id)
        row = conn.execute("SELECT * FROM book_import_items WHERE item_id=?", (item.item_id,)).fetchone()
        result = {"job": _import_job(conn, job_id), "item": BookImportItem.from_dict(dict(row)),
                  "already_succeeded": False, "done": False}
        conn.commit()
        return result
    except BookValidationError:
        conn.commit()
        raise
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@_page_locked
def record_import_item_ocr_saved(job_id: str, item_id: str, *, page_id: str,
                                 target_page_no: int) -> Dict[str, Any]:
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        _import_job(conn, job_id)
        row = conn.execute("SELECT * FROM book_import_items WHERE job_id=? AND item_id=?",
                           (job_id, item_id)).fetchone()
        if row is None:
            raise BookValidationError("import_item_not_found", "导入页项目不存在")
        if row["status"] != "processing":
            raise BookValidationError("import_job_invalid_state", "导入页状态不允许保存")
        conn.execute("UPDATE book_import_items SET page_id=?,target_page_no=?,updated_at=? WHERE job_id=? AND item_id=?",
                     (page_id, target_page_no, _now(), job_id, item_id))
        item = conn.execute("SELECT * FROM book_import_items WHERE item_id=?", (item_id,)).fetchone()
        result = {"job": _import_job(conn, job_id), "item": BookImportItem.from_dict(dict(item))}
        conn.commit()
        return result
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@_page_locked
def release_import_item(job_id: str, item_id: str) -> None:
    """释放尚未执行 OCR 的导入项，以便恢复服务后重试。"""
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        job = _import_job(conn, job_id)
        conn.execute("UPDATE book_import_items SET status='pending',updated_at=? "
                     "WHERE job_id=? AND item_id=? AND status='processing'", (_now(), job_id, item_id))
        _recompute_import_job_counts(conn, job_id)
        active = conn.execute("SELECT 1 FROM book_import_items WHERE job_id=? AND status='processing'",
                              (job_id,)).fetchone()
        if job.status == 'running' and not active:
            conn.execute("UPDATE book_import_jobs SET status='ready',updated_at=? WHERE job_id=?", (_now(), job_id))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@_page_locked
def finish_import_item(job_id: str, item_id: str, *, succeeded: bool, page_id: str = "",
                       target_page_no: int = 0, error: str = "", failure_stage: str = "") -> Dict[str, Any]:
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        job = _import_job(conn, job_id)
        row = conn.execute("SELECT * FROM book_import_items WHERE job_id=? AND item_id=?", (job_id, item_id)).fetchone()
        if row is None:
            raise BookValidationError("import_item_not_found", "导入页条目不存在")
        if row['status'] != 'processing':
            raise BookValidationError("import_job_invalid_state", "导入页状态不允许完成")
        now = _now()
        conn.execute("UPDATE book_import_items SET status=?,page_id=?,target_page_no=?,error=?,failure_stage=?,updated_at=? "
                     "WHERE item_id=?", ('succeeded' if succeeded else 'failed', page_id or row['page_id'],
                                         target_page_no or row['target_page_no'], '' if succeeded else error,
                                         '' if succeeded else failure_stage, now, item_id))
        _recompute_import_job_counts(conn, job_id)
        job = _import_job(conn, job_id)
        if job.status not in ('paused', 'cancelled') and job.pending_count == 0:
            status = 'completed_with_errors' if job.failed_count else 'completed'
        else:
            status = job.status
        conn.execute("UPDATE book_import_jobs SET status=?,updated_at=? WHERE job_id=?", (status, now, job_id))
        item = conn.execute("SELECT * FROM book_import_items WHERE item_id=?", (item_id,)).fetchone()
        result = {"job": _import_job(conn, job_id), "item": BookImportItem.from_dict(dict(item))}
        conn.commit()
        return result
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@_page_locked
def update_import_job_action(job_id: str, action: str, *, book_id: Optional[str] = None) -> Dict[str, Any]:
    if action not in ('pause', 'resume', 'cancel', 'retry_failed'):
        raise BookValidationError("invalid_import_action", "无效的导入操作")
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        _recover_stale_import_items(conn, job_id)
        job = _import_job(conn, job_id, book_id)
        if job.status == 'staged':
            raise BookValidationError("import_job_invalid_state", "导入批次尚未启动")
        if job.status == 'cancelled':
            raise BookValidationError("import_job_cancelled", "导入批次已取消")
        now = _now()
        if action == 'pause':
            if job.status not in ('ready', 'running', 'paused'):
                raise BookValidationError("import_job_invalid_state", "导入批次状态不允许暂停")
            status = 'paused'
        elif action == 'resume':
            if job.status not in ('paused', 'ready', 'running'):
                raise BookValidationError("import_job_invalid_state", "导入批次状态不允许继续")
            _recompute_import_job_counts(conn, job_id)
            job = _import_job(conn, job_id)
            active = conn.execute("SELECT 1 FROM book_import_items WHERE job_id=? AND status='processing'", (job_id,)).fetchone()
            status = ('running' if active else 'ready') if job.pending_count else (
                'completed_with_errors' if job.failed_count else 'completed')
        elif action == 'cancel':
            skipped = conn.execute("UPDATE book_import_items SET status='skipped',updated_at=? "
                                   "WHERE job_id=? AND status='pending'", (now, job_id)).rowcount
            conn.execute("UPDATE book_import_jobs SET skipped_count=skipped_count+? WHERE job_id=?", (skipped, job_id))
            _recompute_import_job_counts(conn, job_id)
            status = 'cancelled'
        else:
            conn.execute("UPDATE book_import_items SET status='pending',error='',updated_at=? "
                         "WHERE job_id=? AND status='failed'", (now, job_id))
            _recompute_import_job_counts(conn, job_id)
            job = _import_job(conn, job_id)
            status = 'ready' if job.pending_count else ('completed_with_errors' if job.failed_count else 'completed')
        conn.execute("UPDATE book_import_jobs SET status=?,updated_at=? WHERE job_id=?", (status, now, job_id))
        result = {"job": _import_job(conn, job_id), "items": _import_items(conn, job_id)}
        conn.commit()
        if action == 'cancel':
            _cleanup_import_path(job.storage_path)
        return result
    except BookValidationError:
        conn.commit()
        raise
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


update_import_job = update_import_job_action


@_page_locked
def delete_import_job(job_id: str, *, book_id: Optional[str] = None) -> Dict[str, Any]:
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM book_import_jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None or (book_id is not None and row['book_id'] != book_id):
            conn.commit()
            return {"deleted": False, "job_id": job_id, "cleaned": False}
        conn.execute("DELETE FROM book_import_items WHERE job_id=?", (job_id,))
        conn.execute("DELETE FROM book_import_jobs WHERE job_id=?", (job_id,))
        conn.commit()
        return {"deleted": True, "job_id": job_id, "cleaned": _cleanup_import_path(row['storage_path'])}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _upload_receipt(conn, request_id: str, signature: str, *, legacy_signature: Optional[str] = None):
    row = conn.execute("SELECT signature,page_id,response,deleted,extract_status FROM upload_requests WHERE request_id=?",
                       (request_id,)).fetchone()
    if row is None:
        return None
    if row["signature"] == signature:
        legacy_receipt = False
    elif legacy_signature is not None and row["signature"] == legacy_signature:
        legacy_receipt = True
    else:
        raise BookValidationError("request_id_conflict", "请求 ID 已用于其他上传")
    page = conn.execute("SELECT book_id,page_no FROM pages WHERE page_id=?", (row["page_id"],)).fetchone()
    if row["deleted"] or page is None:
        raise BookValidationError("upload_deleted", "该请求对应的页面已删除，不能再次上传")
    return {**json.loads(row["response"]), "page_id": row["page_id"], "book_id": page["book_id"] or "", "page_no": page["page_no"], "extract_status": row["extract_status"], "_legacy_receipt": legacy_receipt}


def update_upload_receipt(request_id: str, *, extract_status: str, response: Optional[Dict[str, Any]] = None):
    if extract_status not in ("not_requested", "pending", "failed", "succeeded"):
        raise ValueError("invalid extract status")
    init_db()
    conn = connect()
    try:
        with conn:
            if response is None:
                conn.execute("UPDATE upload_requests SET extract_status=? WHERE request_id=?", (extract_status, request_id))
            else:
                conn.execute("UPDATE upload_requests SET extract_status=?,response=? WHERE request_id=?", (extract_status, json.dumps(response, ensure_ascii=False), request_id))
    finally:
        conn.close()


def is_page_extraction_current_for_snapshot(page_id: str, *, selected_backend: str = "auto", max_leaves: int = 3) -> bool:
    snap = get_page_extraction_snapshot(page_id, max_leaves=max_leaves)
    if not snap or snap["extracted_content_version"] is None or snap["extracted_content_version"] != snap["content_version"] or snap["needs_recompute"]:
        return False
    return True


def get_upload_receipt(request_id: str, signature: str, *, legacy_signature: Optional[str] = None):
    init_db()
    conn = connect()
    try:
        return _upload_receipt(conn, request_id, signature, legacy_signature=legacy_signature)
    finally:
        conn.close()


def image_is_referenced(image_path: str) -> bool:
    conn = connect()
    try:
        return conn.execute("SELECT 1 FROM pages WHERE image_path=? LIMIT 1", (image_path,)).fetchone() is not None
    finally:
        conn.close()


def _page_destination(conn: sqlite3.Connection, page_id: str, current: Any,
                      book_id: Optional[str], page_no: Optional[int]) -> tuple[str, int]:
    """在写事务中确定目标归属和页号。"""
    old_book = (current["book_id"] or "") if current else ""
    old_no = current["page_no"] if current else 0
    target = old_book if book_id is None else book_id
    if not isinstance(target, str):
        raise BookValidationError("invalid_book_id", "书籍 ID 必须是字符串")
    if target and conn.execute("SELECT 1 FROM books WHERE book_id=?", (target,)).fetchone() is None:
        raise BookValidationError("book_not_found", "目标书籍不存在")
    if page_no is not None and (isinstance(page_no, bool) or not isinstance(page_no, int) or page_no > 9223372036854775807):
        raise BookValidationError("invalid_page_no", "页号必须是整数")
    if page_no is None:
        if current and target == old_book and ((target and isinstance(old_no, int) and old_no > 0)
                                                or (not target and old_no == 0)):
            page_no = old_no
        elif target:
            page_no = conn.execute("SELECT COALESCE(MAX(page_no),0) FROM pages "
                                   "WHERE book_id=? AND typeof(page_no)='integer' AND page_no>0",
                                   (target,)).fetchone()[0] + 1
        else:
            page_no = 0
    if (target and (page_no <= 0 or page_no > 9223372036854775807)) or (not target and page_no != 0):
        raise BookValidationError("invalid_page_no", "书页页号必须为正整数，散页页号必须为零")
    if target and conn.execute("SELECT 1 FROM pages WHERE book_id=? AND page_no=? AND page_id<>?",
                               (target, page_no, page_id)).fetchone():
        raise BookValidationError("page_no_conflict", "目标页号已被占用")
    return target, page_no


def _touch_books(conn: sqlite3.Connection, *book_ids: Optional[str]) -> None:
    for book_id in set(book_ids) - {None, ""}:
        conn.execute("UPDATE books SET knowledge_revision=knowledge_revision+1,updated_at=? WHERE book_id=?",
                     (_now(), book_id))


def _decode_book_curation(row: sqlite3.Row) -> BookCuration:
    """解码数据库记录；也供持有快照事务的调用方使用。"""
    data = dict(row)
    for field in ("page_ids", "source_hashes", "payload"):
        data[field] = json.loads(data[field])
    return BookCuration.from_dict(data)


def _list_book_curations(conn: sqlite3.Connection, book_id: str, *,
                         status: Optional[str] = None,
                         kind: Optional[str] = None) -> List[BookCuration]:
    """在调用方的连接和事务中读取核定记录。"""
    sql = "SELECT * FROM book_curations WHERE book_id=?"
    args: List[Any] = [book_id]
    if status is not None:
        sql += " AND status=?"
        args.append(status)
    if kind is not None:
        sql += " AND kind=?"
        args.append(kind)
    sql += " ORDER BY created_at, curation_id"
    return [_decode_book_curation(row) for row in conn.execute(sql, args)]


def _stale_invalid_curations(conn: sqlite3.Connection, *book_ids: Optional[str]) -> None:
    """按事务内的当前页面事实失效核定；版本由页面操作的调用方更新。"""
    for book_id in set(book_ids) - {None, ""}:
        pages = {row["page_id"]: row for row in conn.execute(
            "SELECT page_id,page_no,source_hash FROM pages WHERE book_id=?", (book_id,))}
        for record in _list_book_curations(conn, book_id, status="active"):
            invalid = any(pid not in pages or pages[pid]["source_hash"] != record.source_hashes.get(pid)
                          for pid in record.page_ids)
            if not invalid and record.kind == "continuation_link":
                previous = pages.get(record.payload.get("previous_page_id"))
                following = pages.get(record.payload.get("next_page_id"))
                invalid = (previous is None or following is None or
                           not isinstance(previous["page_no"], int) or
                           not isinstance(following["page_no"], int) or
                           following["page_no"] != previous["page_no"] + 1)
            if invalid:
                conn.execute("UPDATE book_curations SET status='stale',updated_at=? "
                             "WHERE curation_id=? AND status='active'", (_now(), record.curation_id))


@_page_locked
def upsert_book_curation(book_id: str, kind: str, target_key: str, *,
                         page_ids: List[str], payload: Dict[str, Any], note: str = "",
                         curation_id: Optional[str] = None,
                         expected_revision: Optional[int] = None) -> BookCuration:
    """新增或更新同目标的生效核定，并记录事务内的页面来源哈希。"""
    if not isinstance(kind, str) or kind not in CURATION_KINDS:
        raise BookValidationError("invalid_curation_kind", "核定类型无效")
    if not isinstance(target_key, str) or not target_key.strip():
        raise BookValidationError("invalid_target_key", "核定目标不能为空")
    if (not isinstance(page_ids, list) or not page_ids or
            any(not isinstance(p, str) or not p.strip() for p in page_ids)):
        raise BookValidationError("invalid_page_ids", "依赖页必须是非空页面 ID 列表")
    if len(set(page_ids)) != len(page_ids):
        raise BookValidationError("duplicate_page", "依赖页含重复 ID")
    if not isinstance(payload, dict):
        raise BookValidationError("invalid_payload", "核定内容必须是字典")
    if not isinstance(note, str):
        raise BookValidationError("invalid_metadata", "note 必须是字符串")
    if curation_id is not None and (not isinstance(curation_id, str) or not curation_id.strip()):
        raise BookValidationError("invalid_curation_id", "核定 ID 必须是非空字符串")
    try:
        payload_json = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BookValidationError("invalid_payload", "核定内容必须可序列化为 JSON") from exc

    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        book_row = conn.execute("SELECT knowledge_revision FROM books WHERE book_id=?", (book_id,)).fetchone() if isinstance(book_id, str) else None
        if book_row is None:
            raise BookValidationError("book_not_found", "目标书籍不存在")
        if expected_revision is not None and book_row["knowledge_revision"] != expected_revision:
            raise BookValidationError("knowledge_revision_conflict", "书籍内容已变化，请重新载入后核定")
        pages = {}
        for page_id in page_ids:
            row = conn.execute("SELECT page_id,page_no,source_hash FROM pages WHERE book_id=? AND page_id=?",
                               (book_id, page_id)).fetchone()
            if row is None:
                raise BookValidationError("page_not_in_book", "页面不存在或不属于该书")
            if not isinstance(row["source_hash"], str) or not row["source_hash"].strip():
                raise BookValidationError("invalid_source_hash", "依赖页缺少可用的来源哈希")
            pages[page_id] = row
        if kind == "continuation_link":
            previous = payload.get("previous_page_id")
            following = payload.get("next_page_id")
            if (not isinstance(previous, str) or not isinstance(following, str) or
                    len(page_ids) != 2 or previous == following or
                    set(page_ids) != {previous, following}):
                raise BookValidationError("invalid_continuation_pages", "续接必须对应两个依赖页")
            prev_no, next_no = pages[previous]["page_no"], pages[following]["page_no"]
            if (not isinstance(prev_no, int) or isinstance(prev_no, bool) or prev_no <= 0 or
                    not isinstance(next_no, int) or isinstance(next_no, bool) or next_no != prev_no + 1):
                raise BookValidationError("invalid_continuation_pages", "续接页号必须是连续的正整数")
        active = conn.execute("SELECT * FROM book_curations WHERE book_id=? AND kind=? "
                              "AND target_key=? AND status='active'", (book_id, kind, target_key)).fetchone()
        if curation_id is not None:
            existing = conn.execute("SELECT * FROM book_curations WHERE curation_id=?", (curation_id,)).fetchone()
            if existing is not None and (active is None or existing["curation_id"] != active["curation_id"]):
                raise BookValidationError("curation_id_conflict", "核定 ID 已被其他记录使用")
            if active is not None and curation_id != active["curation_id"]:
                raise BookValidationError("curation_id_conflict", "目标已有不同 ID 的生效核定")
        if active is not None:
            record_id = active["curation_id"]
        elif curation_id is not None:
            record_id = curation_id
        else:
            while True:
                record_id = "c-" + secrets.token_hex(8)
                if not conn.execute("SELECT 1 FROM book_curations WHERE curation_id=?", (record_id,)).fetchone():
                    break
        now = _now()
        ids_json = json.dumps(page_ids, ensure_ascii=False)
        hashes_json = json.dumps({p: pages[p]["source_hash"] for p in page_ids}, ensure_ascii=False)
        if active is None:
            conn.execute("INSERT INTO book_curations "
                         "(curation_id,book_id,kind,target_key,page_ids,source_hashes,payload,note,status,created_at,updated_at) "
                         "VALUES (?,?,?,?,?,?,?,?,'active',?,?)",
                         (record_id, book_id, kind, target_key, ids_json, hashes_json, payload_json, note, now, now))
        else:
            conn.execute("UPDATE book_curations SET page_ids=?,source_hashes=?,payload=?,note=?,updated_at=? "
                         "WHERE curation_id=? AND status='active'",
                         (ids_json, hashes_json, payload_json, note, now, record_id))
        _touch_books(conn, book_id)
        result = _decode_book_curation(conn.execute(
            "SELECT * FROM book_curations WHERE curation_id=?", (record_id,)).fetchone())
        conn.commit()
        return result
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_book_curations(book_id: str, *, status: Optional[str] = None,
                        kind: Optional[str] = None) -> List[BookCuration]:
    init_db()
    conn = connect()
    try:
        return _list_book_curations(conn, book_id, status=status, kind=kind)
    finally:
        conn.close()


@_page_locked
def revoke_book_curation(book_id: str, curation_id: str) -> Optional[BookCuration]:
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM book_curations WHERE book_id=? AND curation_id=?",
                           (book_id, curation_id)).fetchone()
        if row is None:
            conn.rollback()
            return None
        if row["status"] in ("active", "stale"):
            conn.execute("UPDATE book_curations SET status='revoked',updated_at=? WHERE curation_id=?",
                         (_now(), curation_id))
            _touch_books(conn, book_id)
            row = conn.execute("SELECT * FROM book_curations WHERE curation_id=?", (curation_id,)).fetchone()
        result = _decode_book_curation(row)
        conn.commit()
        return result
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@_page_locked
def move_page(page_id: str, book_id: str, *, page_no: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """调整页面归属，保留页面内容；页面不存在时返回 None。"""
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        current = conn.execute("SELECT book_id,page_no,extraction_meta,extraction_deps FROM pages WHERE page_id=?", (page_id,)).fetchone()
        if current is None:
            conn.rollback()
            return None
        target, number = _page_destination(conn, page_id, current, book_id, page_no)
        if (current["book_id"] or "", current["page_no"]) != (target, number):
            conn.execute("UPDATE pages SET book_id=?,page_no=? WHERE page_id=?", (target, number, page_id))
            meta = json.loads(current['extraction_meta'] or '{}')
            deps = json.loads(current['extraction_deps'] or '[]')
            if deps or meta.get('mode') == 'formula_card':
                conn.execute("UPDATE pages SET needs_recompute=1,recompute_reason=? WHERE page_id=?",
                             ('页面归属或页序已变化', page_id))
            _stale_invalid_curations(conn, current["book_id"], target)
            _touch_books(conn, current["book_id"], target)
        conn.commit()
        return {"page_id": page_id, "book_id": target, "page_no": number,
                "previous_book_id": current["book_id"] or ""}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _book_row(conn: sqlite3.Connection, book_id: str) -> Optional[Book]:
    row = conn.execute(
        "SELECT b.*, (SELECT COUNT(*) FROM pages p WHERE p.book_id=b.book_id) AS page_count "
        "FROM books b WHERE b.book_id=?", (book_id,)).fetchone()
    return Book.from_dict(dict(row)) if row else None


def _title(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BookValidationError("invalid_title", "标题不能为空")
    return value.strip()


def _book_text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise BookValidationError("invalid_metadata", f"{field} 必须是字符串")
    return value


@_page_locked
def create_book(title: str, *, description: str = '', author: str = '', dynasty: str = '') -> Book:
    title = _title(title)
    values = [_book_text(v, k) for k, v in
              (("description", description), ("author", author), ("dynasty", dynasty))]
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        while True:
            book_id = "b-" + secrets.token_hex(8)
            if conn.execute("SELECT 1 FROM books WHERE book_id=?", (book_id,)).fetchone() is None:
                break
        now = _now()
        conn.execute("INSERT INTO books(book_id,title,description,author,dynasty,created_at,updated_at) "
                     "VALUES(?,?,?,?,?,?,?)", (book_id, title, *values, now, now))
        book = _book_row(conn, book_id)
        conn.commit()
        return book
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_books() -> List[Book]:
    init_db()
    conn = connect()
    try:
        rows = conn.execute("SELECT b.*, (SELECT COUNT(*) FROM pages p WHERE p.book_id=b.book_id) "
                            "AS page_count FROM books b ORDER BY b.created_at DESC, b.book_id DESC")
        return [Book.from_dict(dict(row)) for row in rows]
    finally:
        conn.close()


def get_book(book_id: str) -> Optional[Book]:
    init_db()
    conn = connect()
    try:
        return _book_row(conn, book_id)
    finally:
        conn.close()


@_page_locked
def update_book(book_id: str, *, title=None, description=None, author=None, dynasty=None,
                page_order=None) -> Optional[Book]:
    """原子更新书籍；page_order 必须是该书全部页面 ID 的排列。"""
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        current = conn.execute("SELECT * FROM books WHERE book_id=?", (book_id,)).fetchone()
        if current is None:
            conn.rollback()
            return None
        changes = {}
        for field, value in (("title", title), ("description", description),
                             ("author", author), ("dynasty", dynasty)):
            if value is not None:
                value = _title(value) if field == "title" else _book_text(value, field)
                if value != current[field]:
                    changes[field] = value
        order_changed = False
        if page_order is not None:
            if not isinstance(page_order, list) or any(not isinstance(p, str) for p in page_order):
                raise BookValidationError("invalid_page_order", "页面顺序必须是页面 ID 列表")
            if len(set(page_order)) != len(page_order):
                raise BookValidationError("duplicate_page", "页面顺序含重复 ID")
            pages = conn.execute("SELECT page_id,page_no FROM pages WHERE book_id=? "
                                 "ORDER BY page_no,created_at,page_id", (book_id,)).fetchall()
            existing = {row["page_id"] for row in pages}
            if set(page_order) - existing:
                raise BookValidationError("page_not_in_book", "页面不存在或不属于该书")
            if existing - set(page_order):
                raise BookValidationError("missing_page", "页面顺序遗漏了该书页面")
            if any(not isinstance(row["page_no"], int) or row["page_no"] <= 0 for row in pages):
                raise BookValidationError("invalid_page_numbers", "该书存在无效页号，无法调序")
            order_changed = page_order != [row["page_id"] for row in pages]
            if order_changed:
                # 临时置零避开正页号唯一索引，再按原占用页号写回。
                conn.execute("UPDATE pages SET page_no=0 WHERE book_id=?", (book_id,))
                conn.executemany("UPDATE pages SET page_no=? WHERE book_id=? AND page_id=?",
                                 [(row["page_no"], book_id, pid) for row, pid in zip(pages, page_order)])
                _stale_invalid_curations(conn, book_id)
        if changes:
            assignments = [f"{field}=?" for field in changes]
            conn.execute("UPDATE books SET " + ",".join(assignments) + " WHERE book_id=?",
                         (*changes.values(), book_id))
        if changes or order_changed:
            _touch_books(conn, book_id)
        book = _book_row(conn, book_id)
        conn.commit()
        return book
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def next_page_no(book_id: str) -> Optional[int]:
    """预览下一页号；书籍不存在时返回 None，不预留页号。"""
    init_db()
    conn = connect()
    try:
        row = conn.execute("SELECT (SELECT COALESCE(MAX(page_no),0) FROM pages "
                           "WHERE book_id=b.book_id AND typeof(page_no)='integer' AND page_no>0) "
                           "FROM books b WHERE book_id=?", (book_id,)).fetchone()
        return row[0] + 1 if row else None
    finally:
        conn.close()


def mark_pages_needs_recompute(page_ids: Sequence[str], reason: str = "") -> List[str]:
    """标记存在的页面需要重新抽取，并返回实际标记的页面编号。"""
    init_db()
    conn = connect()
    try:
        marked = []
        book_ids = []
        for page_id in dict.fromkeys(page_ids):
            cur = conn.execute("UPDATE pages SET needs_recompute=1,recompute_reason=? WHERE page_id=?", (reason, page_id))
            if cur.rowcount:
                marked.append(page_id)
                book_ids.append(conn.execute("SELECT book_id FROM pages WHERE page_id=?", (page_id,)).fetchone()[0])
        _touch_books(conn, *book_ids)
        conn.commit()
        return marked
    finally:
        conn.close()


def clear_page_needs_recompute(page_id: str) -> None:
    """清除指定页面的重算标记。"""
    init_db()
    conn = connect()
    try:
        conn.execute("UPDATE pages SET needs_recompute=0,recompute_reason='' WHERE page_id=?", (page_id,))
        row = conn.execute("SELECT book_id FROM pages WHERE page_id=?", (page_id,)).fetchone()
        if row:
            _touch_books(conn, row[0])
        conn.commit()
    finally:
        conn.close()


def get_page_metadata(page_id: str) -> Optional[Dict[str, Any]]:
    """按页面 ID 读取当前元数据，包括最新书籍归属和页号。"""
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN")
        row = conn.execute(
            "SELECT page_id,image_path,engine,model_loaded,is_demo,source_hash,run_id,created_at,"
            "book_id,page_no,needs_recompute,recompute_reason,identity_token,content_version,extracted_content_version,extraction_meta,extraction_deps FROM pages WHERE page_id=?", (page_id,)).fetchone()
        if not row:
            return None
        result = dict(row)
        result["content_version"] = int(row["content_version"] or 1)
        result.pop('extraction_meta')
        result.pop('extraction_deps')
        result["needs_recompute"], result["recompute_reason"] = _evaluate_page_dependency_state(conn, row)
        return result
    finally:
        conn.close()


def list_pages(book_id: Optional[str] = None) -> List[Dict[str, Any]]:
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN")
        sql = ("SELECT p.page_id,p.image_path,p.engine,p.model_loaded,p.is_demo,p.source_hash,p.run_id,p.created_at,"
               " p.book_id,p.page_no,p.needs_recompute,p.recompute_reason,COALESCE(p.content_version,1) AS content_version,p.extracted_content_version,p.extraction_meta,p.extraction_deps,"
               " COALESCE(b.total,0) AS review_total, COALESCE(b.checked,0) AS review_checked,"
               " COALESCE(b.pending,0) AS review_pending"
               " FROM pages p LEFT JOIN ("
               " SELECT b.page_id, COUNT(*) AS total, SUM(r.status='confirmed') AS checked,"
               " SUM(r.status='pending') AS pending FROM blocks b"
               " LEFT JOIN collation_columns c ON c.page_id=b.page_id AND c.block_ref=b.block_ref"
               " LEFT JOIN collation_reviews r ON r.page_id=b.page_id"
               " AND r.scope=CASE WHEN c.item_key IS NULL THEN 'block' ELSE 'column' END"
               " AND r.item_key=COALESCE(c.item_key,b.block_ref)"
               " GROUP BY b.page_id) b ON b.page_id=p.page_id")
        if book_id is None:
            rows = conn.execute(sql + " ORDER BY p.created_at DESC, p.page_id DESC").fetchall()
        elif book_id == "__unassigned__":
            rows = conn.execute(sql + " WHERE p.book_id IS NULL OR p.book_id='' "
                                "ORDER BY p.created_at DESC, p.page_id DESC").fetchall()
        else:
            rows = conn.execute(sql + " WHERE p.book_id=? ORDER BY p.page_no,p.created_at,p.page_id",
                                (book_id,)).fetchall()
        result = []
        protection_map = _pages_protection_map(conn, [r["page_id"] for r in rows])
        for r in rows:
            page = dict(r)
            page.pop('extraction_meta')
            page.pop('extraction_deps')
            page['needs_recompute'], page['recompute_reason'] = _evaluate_page_dependency_state(conn, r)
            reasons = protection_map.get(page['page_id'], [])
            page['delete_protected'] = bool(reasons)
            page['protection_reasons'] = reasons
            result.append(page)
        return result
    finally:
        conn.close()


def get_knowledge_revision(book_id: str) -> int | None:
    """读取已提交的书籍版本；书不存在时返回 None。"""
    init_db()
    conn = connect()
    try:
        row = conn.execute("SELECT knowledge_revision FROM books WHERE book_id=?", (book_id,)).fetchone()
        return int(row[0]) if row else None
    finally:
        conn.close()


def read_knowledge_snapshot(book_id: str | None = None, *, page_id: str | None = None) -> dict | None:
    """在同一 SQLite 读事务中读取相应范围的页面事实和校对记录。"""
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN")
        book_sql = ("SELECT b.*, (SELECT COUNT(*) FROM pages p WHERE p.book_id=b.book_id) "
                    "AS page_count FROM books b")
        if page_id is not None:
            row = conn.execute("SELECT * FROM pages WHERE page_id=?", (page_id,)).fetchone()
            if row is None:
                return None
            owner = row["book_id"]
            result = {"curations": _list_book_curations(conn, owner) if owner else []}
            pages = [row]
        elif book_id is None:
            rows = conn.execute(book_sql + " ORDER BY b.created_at DESC,b.book_id DESC").fetchall()
            result = {"books": [{"book": Book.from_dict(dict(row)),
                                 "knowledge_revision": int(row["knowledge_revision"])}
                                for row in rows],
                      "curations": [_decode_book_curation(row) for row in conn.execute(
                          "SELECT * FROM book_curations ORDER BY book_id,created_at,curation_id")]}
            pages = conn.execute("SELECT * FROM pages ORDER BY created_at DESC,page_id DESC").fetchall()
        elif book_id == "__unassigned__":
            result = {"curations": []}
            pages = conn.execute("SELECT * FROM pages WHERE book_id IS NULL OR book_id='' "
                                 "ORDER BY created_at DESC,page_id DESC").fetchall()
        else:
            row = conn.execute(book_sql + " WHERE b.book_id=?", (book_id,)).fetchone()
            if row is None:
                return None
            result = {"book": Book.from_dict(dict(row)),
                      "knowledge_revision": int(row["knowledge_revision"]),
                      "curations": _list_book_curations(conn, book_id)}
            pages = conn.execute("SELECT * FROM pages WHERE book_id=? "
                                 "ORDER BY page_no,created_at,page_id", (book_id,)).fetchall()
        result["pages"] = []
        for row in pages:
            page_id = row["page_id"]
            try:
                payload = json.loads(row["ocr_payload"] or "{}")
            except (TypeError, ValueError):
                payload = {}
            page = payload if isinstance(payload, dict) else {}
            for key in ("page_id", "book_id", "page_no", "source_hash", "image_path"):
                page[key] = row[key]
            page["is_demo"] = bool(row["is_demo"])
            page.update(content_version=int(row["content_version"] or 1),
                        extracted_content_version=row["extracted_content_version"],
                        needs_recompute=bool(row["needs_recompute"]),
                        recompute_reason=row["recompute_reason"] or "")
            formula_row = conn.execute("SELECT payload FROM formula_extractions WHERE page_id=?",
                                       (page_id,)).fetchone()
            try:
                formula = json.loads(formula_row[0]) if formula_row else None
            except (TypeError, ValueError):
                formula = None
            if not isinstance(formula, dict):
                formula = None
            page['needs_recompute'], page['recompute_reason'] = _evaluate_page_dependency_state(conn, row, formula_extraction=formula)
            if "tables" not in page and formula and isinstance(formula.get("_printed_tables"), list):
                page["tables"] = formula["_printed_tables"]
            result["pages"].append({
                "page": page,
                "extraction": json.loads(row["extraction_meta"]) if row["extraction_meta"] else None,
                "blocks": _page_blocks(conn, page_id, payload=_effective_ocr_payload(row)[0]),
                "entities": _decode_entities(conn.execute("SELECT * FROM entities WHERE page_id=? ORDER BY id", (page_id,)), page_id),
                "triples": _decode_triples(conn.execute("SELECT * FROM triples WHERE page_id=? ORDER BY id", (page_id,)), page_id),
                "formula_extraction": formula,
                "unresolved": _decode_unresolved(conn.execute("SELECT * FROM unresolved WHERE page_id=? ORDER BY reading_order,id", (page_id,)), page_id, include_fingerprint=True),
            })
        from .book_generation import project_snapshot
        project_snapshot(conn, result, single=len(pages) == 1 and "book" not in result and "books" not in result)
        return result
    finally:
        conn.close()


@_page_locked
def get_page(page_id: str) -> Optional[Dict[str, Any]]:
    """优先读 JSON 快照（结构完整），缺失时回退 SQLite 页面表。"""
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN")
        managed = conn.execute("SELECT * FROM pages WHERE page_id=?", (page_id,)).fetchone()
        if managed is None:
            return None
        payload, sidecar = _effective_ocr_payload(managed)
        if managed["extraction_meta"] or managed["ocr_payload"]:
            entities = []
            for row in conn.execute("SELECT * FROM entities WHERE page_id=? ORDER BY id", (page_id,)):
                data = dict(row)
                data.update(json.loads(data.get("llm_metadata") or "{}"))
                data["bbox"] = json.loads(data.get("bbox") or "[0,0,0,0]")
                data["type"] = data.pop("etype", "")
                data["is_demo"] = bool(data.get("is_demo", 1))
                entities.append(Entity.from_dict(data).to_dict())
            triples = []
            for row in conn.execute("SELECT * FROM triples WHERE page_id=? ORDER BY id", (page_id,)):
                data = dict(row)
                data.update(json.loads(data.get("llm_metadata") or "{}"))
                data["bbox"] = json.loads(data.get("bbox") or "[0,0,0,0]")
                data["evidence_refs"] = json.loads(data.get("evidence_refs") or "[]")
                data["is_demo"] = bool(data.get("is_demo", 1))
                triples.append(Triple.from_dict(data).to_dict())
            unresolved = []
            for row in conn.execute("SELECT * FROM unresolved WHERE page_id=? ORDER BY reading_order,id", (page_id,)):
                data = dict(row)
                data.update(json.loads(data.get("llm_metadata") or "{}"))
                data["bbox"] = json.loads(data.get("bbox") or "[0,0,0,0]")
                unresolved.append(_norm_audit(data, page_id))
            formula = conn.execute("SELECT payload FROM formula_extractions WHERE page_id=?", (page_id,)).fetchone()
            # 负载可能为空/损坏（历史页、手工清库）；退回页面列重建，保证双轨状态仍可读回
            page = dict(payload) if payload else {k: managed[k] for k in managed.keys()
                                                  if k not in ("extraction_meta", "ocr_payload")}
            # 旧页面的 payload 里没有双轨字段：用列值补齐，保持「None 与 [] 不同」的语义
            page.setdefault("dual_track_status", managed["dual_track_status"] or "not_run")
            if "dual_track_evidence" not in page:
                page["dual_track_evidence"] = _dual_evidence_from(managed["dual_track_evidence"])
            elif not isinstance(page["dual_track_evidence"], (list, type(None))):
                page["dual_track_evidence"] = _dual_evidence_from(page["dual_track_evidence"])
            if "dual_track_audit" not in page:
                page["dual_track_audit"] = _dual_evidence_from(managed["dual_track_audit"])
            elif not isinstance(page["dual_track_audit"], (list, type(None))):
                page["dual_track_audit"] = _dual_evidence_from(page["dual_track_audit"])
            # 「是否尝试过」以列为准（failed + None + run=true 不能靠 status 反推）
            page["dual_track_run"] = bool(page.get("dual_track_run",
                                                   managed["dual_track_run"]))
            page["book_id"], page["page_no"] = managed["book_id"], managed["page_no"]
            blocks = _page_blocks(conn, page_id, payload=payload)
            page["blocks"] = [block.to_dict() for block in blocks]
            versions = {"content_version": int(managed["content_version"] or 1),
                        "extracted_content_version": managed["extracted_content_version"],
                        "needs_recompute": bool(managed["needs_recompute"]),
                        "recompute_reason": managed["recompute_reason"] or ""}
            versions['needs_recompute'], versions['recompute_reason'] = _evaluate_page_dependency_state(conn, managed, formula_extraction=json.loads(formula[0]) if formula else None)
            page.update(versions)
            _project_page_review_audit(conn, page_id, page)
            return {"page": page, **versions, "extraction": json.loads(managed["extraction_meta"]) if managed["extraction_meta"] else None,
                    "entities": entities, "triples": triples, "unresolved": unresolved,
                    "formula_extraction": json.loads(formula[0]) if formula else None,
                    "is_demo": bool(managed["is_demo"])}
        if sidecar is not None:
            # Keep legacy page metadata, but never serve the file's block rows.
            payload["book_id"], payload["page_no"] = managed["book_id"], managed["page_no"]
            sidecar["content_version"] = payload["content_version"] = int(managed["content_version"] or 1)
            sidecar["extracted_content_version"] = payload["extracted_content_version"] = managed["extracted_content_version"]
            payload["blocks"] = [b.to_dict() for b in _page_blocks(conn, page_id, payload=payload)]
            _project_page_review_audit(conn, page_id, payload)
            return sidecar
        row = managed
        page = {k: row[k] for k in row.keys() if k not in ("extraction_meta", "ocr_payload")}
        page["blocks"] = [b.to_dict() for b in _page_blocks(conn, page_id, payload=payload)]
        # 无 payload 的旧页：双轨字段只可能来自列值；缺列（极旧库）同样是 not_run/None
        page["dual_track_status"] = page.get("dual_track_status") or "not_run"
        page["dual_track_evidence"] = _dual_evidence_from(page.get("dual_track_evidence"))
        page["dual_track_audit"] = _dual_evidence_from(page.get("dual_track_audit"))
        page["dual_track_run"] = bool(page.get("dual_track_run"))
        result = {"page": page, "entities": [], "triples": [], "is_demo": bool(page.get("is_demo", 1))}
        result.update(content_version=int(row["content_version"] or 1), extracted_content_version=row["extracted_content_version"])
        saved = conn.execute("SELECT payload FROM formula_extractions WHERE page_id=?", (page_id,)).fetchone()
        if saved:
            try:
                extraction = json.loads(saved[0])
            except (TypeError, ValueError):
                extraction = None
            if isinstance(extraction, dict):
                result["formula_extraction"] = extraction
                if isinstance(extraction.get("_printed_tables"), list):
                    page["tables"] = extraction["_printed_tables"]
        return result
    except (TypeError, ValueError):
        return None
    finally:
        conn.close()



def get_formula_extraction(page_id: str) -> Optional[Dict[str, Any]]:
    """读取入库的正文结果；None 表示旧页没有该字段，空结果与之不同。"""
    init_db()
    conn = connect()
    try:
        row = conn.execute("SELECT payload FROM formula_extractions WHERE page_id=?", (page_id,)).fetchone()
        if row is None:
            return None
        try:
            value = json.loads(row[0])
        except (TypeError, ValueError):
            return None
        return value if isinstance(value, dict) else None
    finally:
        conn.close()



def _parse_ocr_payload(value):
    try:
        parsed = json.loads(value or "{}")
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _effective_ocr_payload(row):
    """Return the current OCR evidence and, only for legacy rows, its sidecar."""
    if row is None:
        return {}, None
    stored = row["ocr_payload"]
    if stored:
        # Not just a nonempty blocks array: an explicit empty or corrupt SQL
        # payload is not permission to revive evidence from the previous disk file.
        return sanitize_ocr_containers(_parse_ocr_payload(stored)), None
    page_id = row["page_id"]
    try:
        path = _within_root(PATHS.store_dir / "pages", f"{page_id}.json")
        if path is None:
            return {}, None
        sidecar = _parse_ocr_payload(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RuntimeError):
        return {}, None
    page = sidecar.get("page")
    if not isinstance(page, dict) or page.get("page_id") != page_id:
        return {}, None
    version = int(row["content_version"] or 1)
    disk_versions = [part["content_version"] for part in (sidecar, page)
                     if part.get("content_version") is not None]
    if (any(type(value) is not int or value != version for value in disk_versions)
            or (version > 1 and not disk_versions)):
        return {}, None
    for part in (sidecar, page):
        if part.get("page_id") not in (None, "", page_id):
            return {}, None
        for key in ("identity_token", "source_hash", "image_path", "run_id"):
            value = part.get(key)
            if value not in (None, "") and (not isinstance(value, str) or value != row[key]):
                return {}, None
    # The sidecar supplies evidence only. _page_blocks still starts with live
    # SQLite rows and uses the same per-block identity/geometry/text guard.
    page = sanitize_ocr_containers(page)
    sidecar["page"] = page
    return page, sidecar


def _segment_box(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(type(coord) is not int for coord in value)):
        return None
    x1, y1, x2, y2 = value
    return tuple(value) if 0 <= x1 < x2 and 0 <= y1 < y2 else None


def _segment_list(value, text):
    if not isinstance(value, list) or not value:
        return []
    if any(not isinstance(seg, dict) or not isinstance(seg.get("text"), str)
           or _segment_box(seg.get("bbox")) is None for seg in value):
        return []
    if "".join(seg["text"] for seg in value) != text:
        return []
    return deepcopy(value)


def _merge_block_segments(blocks, payload):
    """Restore only evidence; all text, ordering and geometry come from SQLite."""
    raw = payload.get("blocks")
    if not isinstance(raw, list):
        return blocks
    by_ref, by_geometry = defaultdict(list), defaultdict(list)
    def geometry(line, bbox):
        box = _segment_box(bbox)
        return (line, box) if isinstance(line, str) and line and box else None
    for evidence in raw:
        if not isinstance(evidence, dict):
            continue
        ref = evidence.get("block_ref")
        if isinstance(ref, str) and ref:
            by_ref[ref].append(evidence)
        key = geometry(evidence.get("line_id"), evidence.get("bbox"))
        if key:
            by_geometry[key].append(evidence)
    ref_counts = Counter(b.block_ref for b in blocks if b.block_ref)
    geom_counts = Counter(geometry(b.line_id, b.bbox) for b in blocks)
    for block in blocks:
        key = geometry(block.line_id, block.bbox)
        if key is None or ref_counts[block.block_ref] != 1:
            continue
        options = by_ref.get(block.block_ref, ())
        if not options:
            alternatives = by_geometry.get(key, ())
            if (len(alternatives) != 1 or geom_counts[key] != 1
                    or alternatives[0].get("block_ref") not in (None, "")):
                continue
            legacy = alternatives[0]
            has_fingerprint = bool(block.source_hash and legacy.get("source_hash") == block.source_hash)
            if block.block_ref not in (block.line_id, f"{block.page_id}:{block.line_id}") and not has_fingerprint:
                continue
            options = alternatives
        if len(options) != 1:
            continue
        evidence = options[0]
        if (geometry(evidence.get("line_id"), evidence.get("bbox")) != key
                or evidence.get("page_id") not in (None, "", block.page_id)
                or evidence.get("text") != block.text
                or any(name in evidence and evidence[name] != getattr(block, name)
                       for name in ("kind", "col_id"))
                or (evidence.get("source_hash") and block.source_hash
                    and evidence["source_hash"] != block.source_hash)):
            continue
        block.segments = _segment_list(evidence.get("segments"), block.text)
    return blocks


def _page_blocks(conn, page_id, *, payload=None, body_only=False):
    if payload is None:
        row = conn.execute("SELECT * FROM pages WHERE page_id=?", (page_id,)).fetchone()
        payload, _ = _effective_ocr_payload(row)
    kind = " AND kind<>'small_column_evidence'" if body_only else ""
    rows = conn.execute("SELECT * FROM blocks WHERE page_id=?" + kind
                        + " ORDER BY reading_order,id", (page_id,))
    return _merge_block_segments(_decode_blocks(rows, page_id), payload)


def _preserve_written_segments(conn, page_id, blocks, payload, *, aligned_review=False):
    """Keep unchanged evidence on write; never revive diagnostics for edited text."""
    previous = {b.block_ref: b for b in _page_blocks(conn, page_id, payload=payload)}
    for block in blocks:
        old = previous.get(block.block_ref)
        if (old is None or (old.line_id, old.bbox, old.col_id, old.kind)
                != (block.line_id, block.bbox, block.col_id, block.kind)):
            block.segments = []
        elif old.text == block.text:
            block.segments = old.segments
        else:
            candidate = _segment_list(block.segments, block.text) if aligned_review else []
            def layouts(items):
                return [(s.get("bbox"), s.get("seg_type"), s.get("group_id")) for s in items]
            if candidate and layouts(candidate) == layouts(old.segments):
                for before, after in zip(old.segments, candidate):
                    if before["text"] != after["text"]:
                        after.pop("character_coverage", None)
                block.segments = candidate
            else:
                block.segments = []


def _decode_blocks(rows, page_id=None):
    out: List[Block] = []
    for r in rows:
        d = dict(r)
        try:
            d["bbox"] = json.loads(d.get("bbox") or "[0,0,0,0]")
        except json.JSONDecodeError:
            d["bbox"] = [0, 0, 0, 0]
        d["page_id"] = page_id
        out.append(Block.from_dict(d))
    return out

def get_blocks(page_id: str) -> List[Block]:
    """从 SQLite 还原 Block 对象（保证溯源字段完整）。"""
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN")
        return _page_blocks(conn, page_id)
    finally:
        conn.close()



def _decode_triples(rows, page_id=None):
    out: List[Triple] = []
    for r in rows:
        d = dict(r)
        try:
            d.update(json.loads(d.get("llm_metadata") or "{}"))
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
        try:
            d["evidence_refs"] = json.loads(d.get("evidence_refs") or "[]")
            d["bbox"] = json.loads(d.get("bbox") or "[0,0,0,0]")
        except json.JSONDecodeError:
            d["evidence_refs"], d["bbox"] = [], [0, 0, 0, 0]
        d["is_demo"] = bool(d.get("is_demo", 1))
        out.append(Triple.from_dict(d))
    return out

def get_triples(page_id: Optional[str] = None) -> List[Triple]:
    init_db()
    conn = connect()
    try:
        sql = "SELECT * FROM triples" + (" WHERE page_id=?" if page_id else "")
        rows = conn.execute(sql, (page_id,) if page_id else ()).fetchall()
        return _decode_triples(rows, page_id)
    finally:
        conn.close()



def _decode_entities(rows, page_id=None):
    out: List[Entity] = []
    for r in rows:
        d = dict(r)
        try:
            d.update(json.loads(d.get("llm_metadata") or "{}"))
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
        try:
            d["bbox"] = json.loads(d.get("bbox") or "[0,0,0,0]")
        except json.JSONDecodeError:
            d["bbox"] = [0, 0, 0, 0]
        d["page_id"] = page_id
        d["type"] = d.pop("etype", d.get("type", ""))
        d["is_demo"] = bool(d.get("is_demo", 1))
        out.append(Entity.from_dict(d))
    return out

def get_entities(page_id: str) -> List[Entity]:
    """从 SQLite 还原 Entity（JSON 快照缺失时的兜底；快照优先，见 get_page）。"""
    init_db()
    conn = connect()
    try:
        rows = conn.execute("SELECT * FROM entities WHERE page_id=? ORDER BY id",
                            (page_id,)).fetchall()
        return _decode_entities(rows, page_id)
    finally:
        conn.close()



def _decode_unresolved(rows, page_id=None, *, include_fingerprint=False):
    out: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        fingerprint = d.get("fingerprint")
        try:
            d.update(json.loads(d.get("llm_metadata") or "{}"))
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
        try:
            d["bbox"] = json.loads(d.get("bbox") or "[0,0,0,0]")
        except json.JSONDecodeError:
            d["bbox"] = [0, 0, 0, 0]
        decoded = _norm_audit(d, d.get("page_id") or page_id or "")
        if include_fingerprint:
            decoded["fingerprint"] = fingerprint
        out.append(decoded)
    return out

def get_unresolved(page_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """「未确认归属」审计记录：可按页过滤（不传则全库），按原文顺序返回。

    这些记录**不是**三元组，不参与图谱与问答；只用于上传后核查
    「这一行本来该归给谁、为什么没归」。
    """
    init_db()
    conn = connect()
    try:
        sql = ("SELECT page_id,line_id,relation,tail,reason,bbox,quote,source_hash,"
               "reading_order,llm_metadata FROM unresolved")
        if page_id:
            sql += " WHERE page_id=?"
        sql += " ORDER BY reading_order, id"
        rows = conn.execute(sql, (page_id,) if page_id else ()).fetchall()
        return _decode_unresolved(rows, page_id)
    finally:
        conn.close()


def _within_root(root: Path, relative: str) -> Optional[Path]:
    """解析受管路径，允许历史层级 ID，但不允许越出根目录。"""
    base = root.resolve()
    target = (base / relative).resolve()
    return target if base in target.parents else None


def _upload_path(image_path: str) -> Optional[Path]:
    if not image_path:
        return None
    candidate = Path(image_path)
    if not _is_managed_upload(candidate.name):
        return None
    # 路径本身必须指向 uploads，不能只凭同名文件判定。
    return _within_root(PATHS.uploads_dir, str(candidate.resolve()))


_PROTECTION_TABLES = (
    ("collation_drafts", "校勘草稿"),
    ("collation_revisions", "校勘修订记录"),
    ("collation_reviews", "校勘审核记录"),
    ("vlm_review_items", "大模型复核记录"),
)


def _page_protection_reasons(conn: sqlite3.Connection, page_id: str) -> List[str]:
    reasons: List[str] = []
    for table, label in _PROTECTION_TABLES:
        if conn.execute(f"SELECT 1 FROM {table} WHERE page_id=? LIMIT 1", (page_id,)).fetchone():
            reasons.append(label)
    return reasons


def _pages_protection_map(conn: sqlite3.Connection, page_ids: Sequence[str]) -> Dict[str, List[str]]:
    reasons_map: Dict[str, List[str]] = {}
    if not page_ids:
        return reasons_map
    wanted = set(page_ids)
    for table, label in _PROTECTION_TABLES:
        for row in conn.execute(f"SELECT DISTINCT page_id FROM {table}"):
            pid = row[0]
            if pid in wanted:
                reasons_map.setdefault(pid, []).append(label)
    return reasons_map


def _delete_page_sql(conn: sqlite3.Connection, page_id: str, *, force: bool = False) -> Optional[Dict[str, Any]]:
    """仅执行 SQL；事务由调用者负责。"""
    row = conn.execute("SELECT book_id,image_path FROM pages WHERE page_id=?", (page_id,)).fetchone()
    if row is None:
        return None
    _persist_legacy_reviews(conn, page_id)
    reasons = _page_protection_reasons(conn, page_id)
    if reasons and not force:
        raise BookValidationError("collation_protected", "页面有校勘草稿、审核或修订记录，无法永久删除")
    conn.execute("UPDATE upload_requests SET deleted=1 WHERE page_id=?", (page_id,))
    result: Dict[str, Any] = {"page_id": page_id, "book_id": row["book_id"] or "",
                              "deleted": True, "db": {}, "snapshot": False,
                              "image": "", "cleanup_errors": []}
    if force:
        for table in ("collation_drafts", "collation_revisions", "collation_reviews", "vlm_review_items", "page_layouts"):
            conn.execute(f"DELETE FROM {table} WHERE page_id=?", (page_id,))
    for table in ("blocks", "entities", "triples", "unresolved", "formula_extractions"):
        result["db"][table] = conn.execute(f"DELETE FROM {table} WHERE page_id=?", (page_id,)).rowcount
    conn.execute("DELETE FROM vlm_review_events WHERE page_id=?", (page_id,))
    conn.execute("DELETE FROM block_revisions WHERE page_id=?", (page_id,))
    conn.execute("DELETE FROM pages WHERE page_id=?", (page_id,))
    result["_image_path"] = row["image_path"] or ""
    return result


def _cleanup_file(path: Optional[Path], kind: str, errors: List[Dict[str, str]]) -> bool:
    if path is None:
        return False
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False
    except OSError as exc:
        error = {"kind": kind, "path": str(path), "error": str(exc)}
        errors.append(error)
        _LOG.warning("清理文件失败：%s", error, exc_info=True)
        return False


def _cleanup_page(result: Dict[str, Any], conn: sqlite3.Connection) -> None:
    image_path = result.pop("_image_path")
    errors = result["cleanup_errors"]
    try:
        snap = _within_root(PATHS.store_dir / "pages", f"{result['page_id']}.json")
        result["snapshot"] = _cleanup_file(snap, "snapshot", errors)
    except OSError as exc:
        errors.append({"kind": "snapshot", "path": result["page_id"], "error": str(exc)})
        _LOG.warning("解析页面镜像路径失败：%s", result["page_id"], exc_info=True)
    try:
        target = _upload_path(image_path)
        if target is not None:
            # 不删除其他页面引用的同一实际文件。
            referenced = any(_upload_path(row[0] or "") == target
                             for row in conn.execute("SELECT image_path FROM pages WHERE image_path IS NOT NULL"))
            if not referenced and _cleanup_file(target, "image", errors):
                result["image"] = target.name
    except OSError as exc:
        errors.append({"kind": "image", "path": image_path, "error": str(exc)})
        _LOG.warning("解析图片路径失败：%s", image_path, exc_info=True)


@_page_locked
def delete_page(page_id: str, *, force: bool = False) -> Dict[str, Any]:
    """原子删除页面及明细，提交后清理不再引用的受管文件。"""
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        result = _delete_page_sql(conn, page_id, force=force)
        if result is None:
            conn.rollback()
            return {"page_id": page_id, "book_id": "", "deleted": False,
                    "db": {}, "snapshot": False, "image": "", "cleanup_errors": []}
        _stale_invalid_curations(conn, result["book_id"])
        _touch_books(conn, result["book_id"])
        conn.commit()
        _cleanup_page(result, conn)
        return result
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@_page_locked
def delete_pages(page_ids: Sequence[str], *, force: bool = False) -> Dict[str, Any]:
    """批量删除多页及明细。force=False 时跳过受保护页面并返回跳过原因。"""
    init_db()
    ordered: List[str] = []
    seen = set()
    for raw in page_ids:
        pid = str(raw or "")
        if pid and pid not in seen:
            seen.add(pid)
            ordered.append(pid)
    summary: Dict[str, Any] = {
        "deleted": [],
        "deleted_count": 0,
        "protected": [],
        "protected_count": 0,
        "missing": [],
        "book_ids": [],
        "cleanup_errors": [],
    }
    if not ordered:
        return summary
    deleted_results: List[Dict[str, Any]] = []
    affected_books: List[str] = []
    affected_seen = set()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        for page_id in ordered:
            row = conn.execute("SELECT book_id FROM pages WHERE page_id=?", (page_id,)).fetchone()
            if row is None:
                summary["missing"].append(page_id)
                continue
            _persist_legacy_reviews(conn, page_id)
            if not force:
                reasons = _page_protection_reasons(conn, page_id)
                if reasons:
                    summary["protected"].append({"page_id": page_id, "reasons": reasons})
                    continue
            page_result = _delete_page_sql(conn, page_id, force=force)
            if page_result is None:
                summary["missing"].append(page_id)
                continue
            deleted_results.append(page_result)
            book_id = page_result["book_id"]
            if book_id and book_id not in affected_seen:
                affected_seen.add(book_id)
                affected_books.append(book_id)
        for book_id in affected_books:
            _stale_invalid_curations(conn, book_id)
            _touch_books(conn, book_id)
        conn.commit()
        for page_result in deleted_results:
            _cleanup_page(page_result, conn)
            summary["cleanup_errors"].extend(page_result["cleanup_errors"])
        summary["deleted"] = [item["page_id"] for item in deleted_results]
        summary["deleted_count"] = len(summary["deleted"])
        summary["protected_count"] = len(summary["protected"])
        summary["book_ids"] = affected_books
        return summary
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@_page_locked
def delete_book(book_id: str, *, delete_pages: bool = False, force: bool = False) -> Dict[str, Any]:
    """删除书；默认保留页面为散页，也可在同一事务删除全部页面。"""
    init_db()
    result: Dict[str, Any] = {"book_id": book_id, "deleted": False,
                              "delete_pages": delete_pages, "pages": [],
                              "detached_pages": 0, "cache": False, "cleanup_errors": []}
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        if conn.execute("SELECT 1 FROM books WHERE book_id=?", (book_id,)).fetchone() is None:
            conn.rollback()
            return result
        if delete_pages:
            ids = [row[0] for row in conn.execute("SELECT page_id FROM pages WHERE book_id=? ORDER BY page_id", (book_id,))]
            for page_id in ids:
                result["pages"].append(_delete_page_sql(conn, page_id, force=force))
        else:
            result["detached_pages"] = conn.execute(
                "UPDATE pages SET book_id='',page_no=0 WHERE book_id=?", (book_id,)).rowcount
        import_paths = [row[0] for row in conn.execute(
            "SELECT storage_path FROM book_import_jobs WHERE book_id=?", (book_id,))]
        conn.execute("DELETE FROM book_import_items WHERE job_id IN "
                     "(SELECT job_id FROM book_import_jobs WHERE book_id=?)", (book_id,))
        conn.execute("DELETE FROM book_import_jobs WHERE book_id=?", (book_id,))
        conn.execute("DELETE FROM book_curations WHERE book_id=?", (book_id,))
        conn.execute("DELETE FROM book_generations WHERE book_id=?", (book_id,))
        conn.execute("DELETE FROM books WHERE book_id=?", (book_id,))
        conn.commit()
        result["deleted"] = True
        for storage_path in import_paths:
            _cleanup_import_path(storage_path)
        for page in result["pages"]:
            _cleanup_page(page, conn)
            result["cleanup_errors"].extend(page["cleanup_errors"])
        try:
            cache = (_within_root(PATHS.store_dir / "books", f"{book_id}/knowledge.json")
                     if book_id not in ("", ".", "..") and Path(book_id).name == book_id
                     and "/" not in book_id and "\\" not in book_id else None)
            result["cache"] = _cleanup_file(cache, "book_cache", result["cleanup_errors"])
        except OSError as exc:
            result["cleanup_errors"].append({"kind": "book_cache", "path": book_id, "error": str(exc)})
            _LOG.warning("解析书籍缓存路径失败：%s", book_id, exc_info=True)
        return result
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _is_managed_upload(name: str) -> bool:
    """本系统命名的上传文件：P<14 位时间戳>-<6 位 hash>.<ext>。"""
    import re
    return bool(re.fullmatch(r"P\d{14}-[0-9a-f]{6}\.(png|jpg|jpeg|bmp|webp|tif|tiff)", name))


# ------------------------------------------------------------------
# 人工校勘：版本号 / 草稿 / 修订记录
#
# 三张表的分工：
#   pages.content_version  —— 已确认内容的版本（1 = 原始识别结果）
#   collation_drafts       —— 未确认草稿，**不进 blocks**，所以草稿不参与检索与图谱
#   collation_revisions    —— 只追加的修订记录（确认版 + 草稿快照），可回看每次改了什么
# ------------------------------------------------------------------

def content_version(page_id: str) -> int:
    """当前已确认的内容版本；页面不存在返回 0。"""
    init_db()
    conn = connect()
    try:
        row = conn.execute("SELECT content_version FROM pages WHERE page_id=?",
                           (page_id,)).fetchone()
        if row is None:
            return 0
        return int(row[0] or 1)
    finally:
        conn.close()


def page_ids_with_layouts() -> set[str]:
    init_db()
    conn = connect()
    try:
        return {row[0] for row in conn.execute("SELECT DISTINCT page_id FROM page_layouts")}
    finally:
        conn.close()


def page_layouts(page_id: str, version: int) -> tuple[list[dict], list[dict]]:
    """Current segments and the last punctuation version before this source revision."""
    init_db()
    conn = connect()
    try:
        rows = conn.execute(
            "SELECT p.content_version,p.line_ids,p.text,p.revision,p.previous_text FROM page_layouts p WHERE p.page_id=? "
            "AND p.content_version=(SELECT MAX(v.content_version) FROM page_layouts v "
            "WHERE v.page_id=p.page_id AND v.line_ids=p.line_ids AND v.content_version<=?) "
            "ORDER BY p.content_version DESC,p.rowid",
            (page_id, version),
        ).fetchall()
    finally:
        conn.close()
    current, stale = [], []
    for row in rows:
        item = {**dict(row), "line_ids": json.loads(row["line_ids"])}
        (current if row["content_version"] == version else stale).append(item)
    return current, stale


def save_page_layout(page_id: str, version: int, line_ids: list[str], text: str,
                     expected_revision: int, *, whole_page: bool = False) -> dict:
    """Save an exact span without overwriting another tab or a neighboring span."""
    init_db()
    conn = connect()
    key = json.dumps(line_ids, ensure_ascii=False, separators=(",", ":"))
    try:
        conn.execute("BEGIN IMMEDIATE")
        page = conn.execute("SELECT content_version FROM pages WHERE page_id=?", (page_id,)).fetchone()
        current = int(page[0] or 1) if page else 0
        if version != current:
            raise CollationConflict(version, current, "原文版本已更新，请刷新原文后重新断句。")
        rows = conn.execute(
            "SELECT line_ids,text,revision,previous_text FROM page_layouts WHERE page_id=? AND content_version=?",
            (page_id, version),
        ).fetchall()
        previous = next((row for row in rows if row["line_ids"] == key), None)
        revision = previous["revision"] if previous else 0
        if previous and previous["text"] == text:
            return {"line_ids": line_ids, "text": text, "revision": revision, "content_version": version,
                    "previous_text": previous["previous_text"]}
        if expected_revision != revision:
            raise CollationConflict(expected_revision, revision, "该选段已在其他窗口更新，请重新载入。")
        selected = set(line_ids)
        if whole_page:
            # A new full-page version takes precedence but retains previously saved spans.
            revision = max((row["revision"] for row in rows), default=0)
        elif any(row["line_ids"] != key and selected.intersection(json.loads(row["line_ids"])) for row in rows):
            raise CollationError("选段与已保存的断句有重叠，请打开对应选段继续编辑。")
        revision += 1
        previous_text = previous["text"] if previous else None
        conn.execute(
            "INSERT INTO page_layouts(page_id,content_version,line_ids,text,revision,previous_text) VALUES(?,?,?,?,?,?) "
            "ON CONFLICT(page_id,content_version,line_ids) DO UPDATE SET text=excluded.text,"
            "revision=excluded.revision,previous_text=excluded.previous_text",
            (page_id, version, key, text, revision, previous_text),
        )
        conn.commit()
        return {"line_ids": line_ids, "text": text, "revision": revision, "content_version": version,
                "previous_text": previous_text}
    finally:
        conn.close()


def _draft_row(page_id: str) -> Optional[Dict[str, Any]]:
    init_db()
    conn = connect()
    try:
        row = conn.execute(
            "SELECT base_version,draft_version,payload,updated_at FROM collation_drafts"
            " WHERE page_id=?", (page_id,)).fetchone()
        if row is None:
            return None
        try:
            payload = json.loads(row["payload"])
        except (TypeError, ValueError):
            payload = {}
        return {"base_version": int(row["base_version"] or 0),
                "draft_version": int(row["draft_version"] or 0),
                "updated_at": row["updated_at"],
                "payload": payload if isinstance(payload, dict) else {}}
    finally:
        conn.close()


def has_confirmed_collation(page_id: str) -> bool:
    conn = connect()
    try:
        return conn.execute("SELECT 1 FROM collation_revisions WHERE page_id=? AND kind='confirm' LIMIT 1",
                            (page_id,)).fetchone() is not None
    finally:
        conn.close()


def get_collation_draft(page_id: str) -> Optional[Dict[str, Any]]:
    """读取未确认草稿；没有草稿返回 None（与「空草稿」区分）。"""
    return _draft_row(page_id)


def _legacy_reviews(payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    marks = payload.get("marks")
    if not isinstance(marks, dict):
        return {}
    return {key: {"status": mark.get("status") or "", "note": str(mark.get("note") or "")[:120]}
            for key, mark in marks.items()
            if isinstance(mark, dict) and mark.get("status") in ("pending", "confirmed", "", None)}


def _persist_legacy_reviews(conn: sqlite3.Connection, page_id: str) -> None:
    row = conn.execute("SELECT payload FROM collation_drafts WHERE page_id=?", (page_id,)).fetchone()
    if row is None:
        return
    try:
        marks = _legacy_reviews(json.loads(row["payload"]))
    except (AttributeError, TypeError, ValueError):
        return
    refs = {r[0] for r in conn.execute("SELECT block_ref FROM blocks WHERE page_id=?", (page_id,))}
    conn.executemany(
        "INSERT OR IGNORE INTO collation_reviews VALUES (?,?,?,?,?,1)",
        [(page_id, "block" if key in refs else "structure", key, mark["status"], mark["note"])
         for key, mark in marks.items()])


def get_collation_reviews(page_id: str) -> Dict[str, Dict[str, Dict[str, Any]]]:
    conn = connect()
    try:
        rows = conn.execute("SELECT scope,item_key,status,note,revision FROM collation_reviews"
                            " WHERE page_id=?", (page_id,)).fetchall()
    finally:
        conn.close()
    reviews: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        reviews.setdefault(row["scope"], {})[row["item_key"]] = {
            "status": row["status"], "note": row["note"], "revision": row["revision"]}
    return reviews


def save_collation_review(page_id: str, scope: str, key: str, status: str, note: str,
                          base_version: int, expected_revision: int, *, column_units=None) -> Dict[str, Any]:
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        page = conn.execute("SELECT content_version FROM pages WHERE page_id=?", (page_id,)).fetchone()
        if page is None:
            raise CollationError("页面不存在")
        current = int(page[0] or 1)
        if current != base_version:
            raise CollationConflict(base_version, current)
        if scope == "block" and not conn.execute(
                "SELECT 1 FROM blocks WHERE page_id=? AND block_ref=?", (page_id, key)).fetchone():
            raise CollationError("找不到该文本块")
        row = conn.execute("SELECT revision,status FROM collation_reviews WHERE page_id=? AND scope=? AND item_key=?",
                           (page_id, scope, key)).fetchone()
        revision = row[0] if row else 0
        if revision != expected_revision:
            raise CollationConflict(expected_revision, revision, "该条核对记录已更新，请重新载入页面")
        if scope == "column":
            conn.execute("DELETE FROM collation_columns WHERE page_id=?", (page_id,))
            conn.executemany("INSERT INTO collation_columns(page_id,block_ref,item_key) VALUES(?,?,?)",
                             [(page_id, ref, unit) for ref, unit in column_units])
        conn.execute(
            "INSERT INTO collation_reviews VALUES (?,?,?,?,?,?)"
            " ON CONFLICT(page_id,scope,item_key) DO UPDATE SET"
            " status=excluded.status,note=excluded.note,revision=excluded.revision",
            (page_id, scope, key, status, note, revision + 1))
        if scope in ('block', 'column') and ((status == 'confirmed') != bool(row and row[1] == 'confirmed')):
            owner = conn.execute("SELECT book_id FROM pages WHERE page_id=?", (page_id,)).fetchone()[0]
            if owner and conn.execute("UPDATE book_generations SET manifest='[]' WHERE book_id=? AND generated_at<>''",
                                      (owner,)).rowcount:
                _touch_books(conn, owner)
        conn.commit()
        return {"status": status, "note": note, "revision": revision + 1}
    finally:
        conn.close()


def _append_revision(conn: sqlite3.Connection, page_id: str, kind: str,
                     base_version: int, content_version_value: int,
                     changes: List[Dict[str, Any]], summary: str, note: str) -> int:
    row = conn.execute("SELECT COALESCE(MAX(revision_no),0) FROM collation_revisions"
                       " WHERE page_id=?", (page_id,)).fetchone()
    revision_no = int((row[0] if row else 0) or 0) + 1
    conn.execute(
        "INSERT INTO collation_revisions"
        "(page_id,revision_no,kind,base_version,content_version,payload,summary,note,created_at)"
        " VALUES(?,?,?,?,?,?,?,?,?)",
        (page_id, revision_no, kind, int(base_version or 0), int(content_version_value or 0),
         json.dumps(changes, ensure_ascii=False), summary, note, _now()))
    return revision_no


def save_collation_draft(page_id: str, base_version: int,
                         changes: List[Dict[str, Any]], note: str = "",
                         expected_draft_version: int = 0,
                         marks: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """保存草稿（幂等覆盖）。草稿只写 collation_drafts，**不碰 blocks**。

    两道并发校验：
      base_version          —— 草稿所基于的已确认版本，页面被别处确认过就拒绝；
      expected_draft_version —— 草稿自身的版本，两个标签页同时存草稿时后到的那个收到冲突，
                                而不是静默覆盖别人的修改。
    """
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT content_version FROM pages WHERE page_id=?",
                           (page_id,)).fetchone()
        if row is None:
            raise CollationError("页面不存在")
        current = int(row[0] or 1)
        if int(base_version or 0) and int(base_version) != current:
            raise CollationConflict(base_version, current)
        prev = conn.execute("SELECT draft_version,base_version FROM collation_drafts WHERE page_id=?",
                            (page_id,)).fetchone()
        if prev and int(prev["base_version"] or 0) != current:
            raise CollationConflict(prev["base_version"], current, "草稿基于旧版正文，请先核对")
        prev_version = int(prev[0] or 0) if prev else 0
        if int(expected_draft_version or 0) != prev_version:
            raise CollationConflict(expected_draft_version, prev_version,
                                    f"草稿已被其它标签页修改（期望第 {int(expected_draft_version or 0)} 版，"
                                    f"当前第 {prev_version} 版），请刷新后再改")
        new_version = prev_version + 1
        payload = {"changes": changes, "marks": marks or {}, "note": note, "saved_at": _now()}
        conn.execute(
            "INSERT OR REPLACE INTO collation_drafts"
            "(page_id,base_version,draft_version,payload,updated_at) VALUES(?,?,?,?,?)",
            (page_id, current, new_version, json.dumps(payload, ensure_ascii=False), _now()))
        summary = f"草稿快照 · {len(changes)} 处改动"
        _append_revision(conn, page_id, "draft_snapshot", current, current, changes, summary, note)
        # 草稿快照只留最近 20 条，避免反复保存把库撑大（确认版记录永不删）
        conn.execute(
            "DELETE FROM collation_revisions WHERE page_id=? AND kind='draft_snapshot' AND id NOT IN"
            " (SELECT id FROM collation_revisions WHERE page_id=? AND kind='draft_snapshot'"
            "  ORDER BY id DESC LIMIT 20)", (page_id, page_id))
        conn.commit()
        return {"page_id": page_id, "base_version": current, "draft_version": new_version,
                "change_count": len(changes), "saved_at": payload["saved_at"],
                "summary": summary}
    finally:
        conn.close()


def delete_collation_draft(page_id: str, expected_draft_version: Optional[int] = None) -> bool:
    """丢弃草稿。带版本号时可防止把别的标签页刚存的草稿删掉。"""
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        prev = conn.execute("SELECT draft_version FROM collation_drafts WHERE page_id=?",
                            (page_id,)).fetchone()
        if prev is None:
            return False
        if expected_draft_version is not None and int(expected_draft_version) != int(prev[0] or 0):
            raise CollationConflict(expected_draft_version, int(prev[0] or 0), "草稿版本冲突，未删除")
        conn.execute("DELETE FROM collation_drafts WHERE page_id=?", (page_id,))
        conn.commit()
        return True
    finally:
        conn.close()


def list_collation_revisions(page_id: str, limit: int = 50,
                             kind: Optional[str] = None) -> List[Dict[str, Any]]:
    """修订记录（新→旧）。payload 里是逐条 before / after / reason。"""
    init_db()
    conn = connect()
    try:
        sql = ("SELECT revision_no,kind,base_version,content_version,payload,summary,note,created_at"
               " FROM collation_revisions WHERE page_id=?")
        args: List[Any] = [page_id]
        if kind:
            sql += " AND kind=?"
            args.append(kind)
        sql += " ORDER BY revision_no DESC LIMIT ?"
        args.append(max(1, int(limit)))
        out: List[Dict[str, Any]] = []
        for row in conn.execute(sql, tuple(args)).fetchall():
            data = dict(row)
            try:
                data["changes"] = json.loads(data.pop("payload") or "[]")
            except (TypeError, ValueError):
                data["changes"] = []
            out.append(data)
        return out
    finally:
        conn.close()


def get_collation_state(page_id: str) -> Dict[str, Any]:
    """校勘工作台首屏需要的全部状态：版本、草稿、修订记录。"""
    version = content_version(page_id)
    return {
        "page_id": page_id,
        "content_version": version,
        "confirmed": has_confirmed_collation(page_id),
        "draft": get_collation_draft(page_id),
        "revisions": list_collation_revisions(page_id, limit=30),
    }


def stats() -> Dict[str, Any]:
    init_db()
    conn = connect()
    try:
        out: Dict[str, Any] = {}
        for table in ("pages", "blocks", "entities", "triples", "unresolved",
                      "qa_logs", "runs"):
            out[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        out["db_path"] = str(PATHS.db_path)
        return out
    finally:
        conn.close()


def _main() -> None:
    ap = argparse.ArgumentParser(description="TCM 原型 · 本地 SQLite 存储")
    ap.add_argument("--init", action="store_true", help="幂等建表")
    ap.add_argument("--stats", action="store_true", help="库统计")
    ap.add_argument("--pages", action="store_true", help="页面清单")
    args = ap.parse_args()
    if args.stats:
        print(json.dumps(stats(), ensure_ascii=False, indent=2))
    elif args.pages:
        print(json.dumps(list_pages(), ensure_ascii=False, indent=2))
    else:
        print("已建库（幂等）:", init_db())
        print(json.dumps(stats(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _main()


def block_text_fingerprint(text: str) -> str:
    return source_hash_of("block-text", text or "")


def _insert_vlm_items(conn, page_id, ocr, version):
    round_id = "vrnd-" + secrets.token_hex(8)
    now = _now()
    for entry in ocr.vlm_review_audit or []:
        before = entry.get("before_ocr") or ""
        applied = entry.get("applied_ocr") if entry.get("applied_ocr") is not None else before
        proposed = entry.get("proposed_ocr") or ""
        if not proposed and (entry.get("applied") or entry.get("requires_manual_review")):
            proposed = entry.get("after_ocr") or ""
        if entry.get("applied"):
            proposed = applied
        gate = entry.get("fallback_reason") or ""
        status = ("failed" if gate.startswith("request_or_response_error:") or gate == "missing_or_invalid_configuration" else
                  "auto_applied" if entry.get("applied") else
                  "pending_manual" if entry.get("requires_manual_review") and proposed and proposed != before else "no_change")
        review_id = "vr-" + secrets.token_hex(8)
        crop = entry.get("padded_bbox") or entry.get("bbox") or []
        entry.update(review_id=review_id, round_id=round_id, decision_status=status,
                     auto_applied=bool(entry.get("applied")), auto_applied_ocr=applied,
                     gate_reason=gate, crop_bbox=crop)
        data = dict(review_id=review_id, page_id=page_id, round_id=round_id, block_ref=entry.get("block_ref") or "", line_id=entry.get("line_id") or "", col_id=int(entry.get("col_id") or 0), reading_order=int(entry.get("reading_order") or 0), bbox=json.dumps(entry.get("bbox") or []), crop_bbox=json.dumps(crop), focus_bbox=json.dumps(entry.get("focus_bbox")), before_text=before, before_hash=block_text_fingerprint(before), proposed_text=proposed, applied_text=applied, trigger_reasons=json.dumps(entry.get("trigger_reasons") or [], ensure_ascii=False), gate_reason=gate, dose_mutation=int(bool(entry.get("dose_mutation"))), requires_manual_review=int(bool(entry.get("requires_manual_review"))), confidence=entry.get("confidence"), dual_image=int(bool(entry.get("dual_image"))), cache_hit=int(bool(entry.get("cache_hit"))), has_writable_block=int(bool(entry.get("has_writable_block", True))), decision_status=status, content_version=version, result_text_hash=block_text_fingerprint(applied), created_at=now, updated_at=now)
        if data["has_writable_block"]:
            conn.execute("INSERT OR IGNORE INTO block_revisions(page_id,block_ref,revision,updated_at) VALUES(?,?,1,?)", (page_id, data["block_ref"], now))
        revision = conn.execute("SELECT revision FROM block_revisions WHERE page_id=? AND block_ref=?", (page_id, data["block_ref"])).fetchone()
        data["expected_block_revision"] = revision[0] if revision else None
        conn.execute("INSERT INTO vlm_review_items (" + ",".join(data) + ") VALUES (" + ",".join("?" for _ in data) + ")", tuple(data.values()))


def _evaluate_vlm_item_state(row, current_blocks, current_revs):
    writable = bool(row['has_writable_block'])
    legacy = writable and row['expected_block_revision'] is None
    ref = row['block_ref']
    current = current_blocks.get(ref)
    superseded = bool(writable and not legacy and (
        current is None or block_text_fingerprint(current) != row['result_text_hash'] or
        current_revs.get(ref) != row['expected_block_revision']))
    status = 'legacy_readonly' if legacy else 'superseded' if superseded else row['decision_status']
    return dict(has_writable_block=writable, legacy_readonly=legacy, superseded=superseded, effective_status=status,
                can_accept=bool(writable and status in ('pending_manual', 'reverted') and row['proposed_text'] and row['proposed_text'] != row['before_text']),
                can_revert=bool(writable and status in ('auto_applied', 'accepted')),
                readonly_reason='历史复核记录，请重新发起复核' if legacy else '')


def list_vlm_review_events(page_id: str, *, review_id: Optional[str] = None) -> List[Dict[str, Any]]:
    init_db(); conn = connect()
    try:
        sql = "SELECT * FROM vlm_review_events WHERE page_id=?"
        params = [page_id]
        if review_id is not None:
            sql += " AND review_id=?"; params.append(review_id)
        return [dict(r) for r in conn.execute(sql + " ORDER BY rowid ASC", params)]
    finally:
        conn.close()


def _effective_review_fields(row, current, state, events):
    from ocr.character_review import describe_operations
    auto = row["decision_status"] == "auto_applied" or bool(events and events[0]["action"] == "revert")
    before = row["before_text"] or ""
    proposed = row["proposed_text"] or ""
    effective = bool(proposed and current == proposed and
                     state["effective_status"] in ("accepted", "auto_applied"))
    source = "human" if events or row["decision_status"] in ("accepted", "reverted") else (
        "automatic" if auto else "none")
    operations = [{**op, "applied": auto, "effective_applied": effective}
                  for op in describe_operations(before, proposed)] if proposed else []
    return dict(auto_applied=auto, auto_applied_ocr=proposed if auto else before,
                effective_applied=effective, effective_text=current, decision_source=source,
                character_operations=operations)


def _project_page_review_audit(conn, page_id, payload):
    """Project final state onto the current round without changing original guard decisions."""
    trace = payload.get("vlm_review_audit")
    if not isinstance(trace, list):
        return
    linked = [entry for entry in trace if isinstance(entry, dict)
              and isinstance(entry.get("review_id"), str) and entry["review_id"]]
    if not linked:
        return
    items = {item["review_id"]:item for item in list_vlm_review_items(page_id, _conn=conn)}
    for entry in linked:
        row = items.get(entry["review_id"])
        if row is None:
            continue
        for key in ("auto_applied", "auto_applied_ocr"):
            entry.setdefault(key, row[key])
        for key in ("decision_status", "effective_status", "effective_applied", "effective_text", "decision_source"):
            entry[key] = row[key]
        entry["applied_ocr"] = row["applied_text"]  # Compatibility: last decision's result.
        effective_ops = row["character_operations"]
        actual_ops = entry.get("character_operations")
        def key(op):
            return tuple(op.get(k) for k in ("type", "start", "end", "original", "proposed"))
        if isinstance(actual_ops, list) and actual_ops:
            for op in actual_ops:
                if isinstance(op, dict):
                    op["effective_applied"] = any(x["effective_applied"] and key(x)==key(op) for x in effective_ops)
        else:
            entry["character_operations"] = effective_ops


def list_vlm_review_items(page_id: str, *, latest_round_only: bool = False,
                          _conn=None) -> List[Dict[str, Any]]:
    if _conn is None:
        init_db()
    conn = _conn if _conn is not None else connect()
    try:
        if _conn is None:
            conn.execute("BEGIN")
        rows = [dict(r) for r in conn.execute("SELECT rowid AS _seq,* FROM vlm_review_items WHERE page_id=? ORDER BY rowid DESC", (page_id,))]
        blocks = {r['block_ref']: r['text'] for r in conn.execute("SELECT block_ref,text FROM blocks WHERE page_id=? AND kind<>'small_column_evidence'", (page_id,))}
        revs = {r["block_ref"]: r["revision"] for r in conn.execute("SELECT block_ref,revision FROM block_revisions WHERE page_id=?", (page_id,))}
        events = [dict(r) for r in conn.execute("SELECT * FROM vlm_review_events WHERE page_id=? ORDER BY rowid", (page_id,))]
        latest = rows[0]['round_id'] if rows else None
        for item in rows:
            for key in ('bbox', 'crop_bbox', 'focus_bbox', 'trigger_reasons'):
                try:
                    value = json.loads(item[key])
                except (TypeError, ValueError):
                    value = None
                item[key] = value if isinstance(value,list) else (None if key == 'focus_bbox' else [])
            ref = item['block_ref']; current = blocks.get(ref)
            state = _evaluate_vlm_item_state(item, blocks, revs)
            item['events'] = [e for e in events if e['review_id'] == item['review_id']]
            item.update(current_text=current, **state,
                        **_effective_review_fields(item, current, state, item['events']),
                        crop_url=f"/api/pages/{page_id}/vlm-review/items/{item['review_id']}/crop")
            item.pop('_seq', None)
        round_order = {round_id: i for i, round_id in enumerate(dict.fromkeys(r['round_id'] for r in rows))}
        if latest_round_only:
            rows = [r for r in rows if r['round_id'] == latest]
        return sorted(rows, key=lambda r: (round_order[r['round_id']], r['reading_order'], r['review_id']))
    finally:
        if _conn is None:
            conn.close()


def get_vlm_review_item(page_id: str, review_id: str) -> Optional[Dict[str, Any]]:
    return next((r for r in list_vlm_review_items(page_id) if r['review_id'] == review_id), None)


def confirmed_blocks_in_snapshot(conn, page_id):
    """在调用方的读事务中比对最新正文，不把旧版校勘套用到新内容。"""
    approved = {r[0] for r in conn.execute(
        "SELECT item_key FROM collation_reviews WHERE page_id=? AND scope='block' AND status='confirmed'", (page_id,))}
    for ref, complete in conn.execute(
            "SELECT c.block_ref, COUNT(*)=SUM(CASE WHEN r.status='confirmed' THEN 1 ELSE 0 END) "
            "FROM collation_columns c LEFT JOIN collation_reviews r ON r.page_id=c.page_id "
            "AND r.scope='column' AND r.item_key=c.item_key WHERE c.page_id=? GROUP BY c.block_ref", (page_id,)):
        if complete:
            approved.add(ref)
        else:
            approved.discard(ref)
    decisions = {tuple(r) for r in conn.execute(
        "SELECT block_ref,result_text_hash FROM vlm_review_items WHERE page_id=? AND decision_status IN ('accepted','reverted')",
        (page_id,))}
    revisions = {(ch.get('block_ref'), block_text_fingerprint(ch.get('after') or ''))
                 for r in conn.execute("SELECT payload FROM collation_revisions WHERE page_id=? AND kind='confirm'", (page_id,))
                 for ch in json.loads(r[0] or '[]')}
    if not (approved or decisions or revisions):
        return {}
    result = {}
    for ref, text in conn.execute(
            "SELECT block_ref,text FROM blocks WHERE page_id=? AND kind<>'small_column_evidence'", (page_id,)):
        digest = block_text_fingerprint(text or '')
        if (ref, digest) in revisions:
            source = 'collation_revision'
        elif ref in approved:
            source = 'collation_review'
        elif (ref, digest) in decisions:
            source = 'vlm_review'
        else:
            continue
        result[ref] = dict(block_ref=ref, text=text or '', text_hash=digest, source=source)
    return result


def get_human_confirmed_block_fingerprints(page_id: str) -> Dict[str, Dict[str, Any]]:
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN")
        return confirmed_blocks_in_snapshot(conn, page_id)
    finally:
        conn.close()


@_page_locked
def decide_vlm_review_item(page_id: str, review_id: str, action: str, *, request_id: Optional[str] = None) -> Dict[str, Any]:
    from ocr.normalize import normalize_text
    if action not in ('accept', 'revert'):
        raise BookValidationError('vlm_review_invalid_action', '无效的复核操作')
    if request_id is not None and (not isinstance(request_id, str) or not request_id.strip() or len(request_id) > 128):
        raise BookValidationError('vlm_review_invalid_request_id', '请求 ID 必须为不超过 128 个字符的非空字符串')
    init_db(); conn = connect()
    try:
        conn.execute('BEGIN IMMEDIATE')
        page = conn.execute('SELECT * FROM pages WHERE page_id=?', (page_id,)).fetchone()
        row = conn.execute('SELECT rowid AS _seq,* FROM vlm_review_items WHERE page_id=? AND review_id=?', (page_id,review_id)).fetchone()
        if page is None or row is None: raise BookValidationError('vlm_review_not_found', '复核记录不存在')
        if row['has_writable_block'] and row['expected_block_revision'] is None:
            raise BookValidationError('vlm_review_legacy_readonly', '历史复核记录，请重新发起复核')
        if request_id is not None:
            event = conn.execute("SELECT * FROM vlm_review_events WHERE review_id=? AND request_id=?", (review_id,request_id)).fetchone()
            if event:
                if event['action'] != action:
                    raise BookValidationError('vlm_review_request_conflict', '同一请求 ID 不能切换为不同的复核动作')
                conn.commit()
                return dict(ok=True, changed=False, idempotent=True, content_version=int(page['content_version'] or 1), event=dict(event))
        blocks = _block_texts(conn, page_id)
        revs = {r['block_ref']: r['revision'] for r in conn.execute("SELECT block_ref,revision FROM block_revisions WHERE page_id=?", (page_id,))}
        state = _evaluate_vlm_item_state(row, blocks, revs)
        if state['superseded']:
            raise BookValidationError('vlm_review_stale', '该列已被后续编辑或复核修改，请核对最新正文')
        if not state['has_writable_block']: raise BookValidationError('vlm_review_not_writable', '该候选没有可写的正文块，请前往人工校勘工作台处理')
        block = conn.execute("SELECT * FROM blocks WHERE page_id=? AND block_ref=? AND kind<>'small_column_evidence'", (page_id,row['block_ref'])).fetchone()
        if block is None: raise BookValidationError('vlm_review_stale', '该列已被删除或修改，请核对最新正文')
        text = block['text'] or ''; current = int(page['content_version'] or 1)
        target = row['proposed_text'] if action == 'accept' else row['before_text']
        idempotent = request_id is None and row['decision_status'] == ('accepted' if action == 'accept' else 'reverted') and block_text_fingerprint(text) == block_text_fingerprint(target)
        if not idempotent:
            if block_text_fingerprint(text) != row['result_text_hash']: raise BookValidationError('vlm_review_stale', '该列已被后续校勘修改，请核对最新正文')
            if (action == 'accept' and (row['decision_status'] not in ('pending_manual','reverted') or not target or target == row['before_text'])) or (action == 'revert' and row['decision_status'] not in ('auto_applied','accepted')):
                raise BookValidationError('vlm_review_invalid_action', '当前状态不允许执行此操作')
            changed = target != text; version = current + int(changed); norm = normalize_text(target)
            bbox = json.loads(block['bbox'] or '[]'); digest = source_hash_of(page_id, block['line_id'], bbox, target)
            conn.execute('UPDATE blocks SET text=?,quote=?,text_norm=?,source_hash=? WHERE id=?', (target,target,norm,digest,block['id']))
            evidence, _ = _effective_ocr_payload(page)
            payload = dict(evidence)
            payload["page_id"], payload["image_path"] = page_id, page["image_path"]
            # After the SQL edit, only unchanged blocks can match old OCR
            # evidence; the manually changed block cannot retain stale spans.
            payload["blocks"] = [b.to_dict() for b in _page_blocks(conn, page_id, payload=evidence)]
            status = 'accepted' if action == 'accept' else 'reverted'
            page_hash = source_hash_of(page_id, page['image_path'] or '',
                                       *[b['source_hash'] for b in payload["blocks"]])
            payload['source_hash'] = page_hash
            now = _now()
            new_rev = revs.get(row['block_ref'], 1) + 1
            conn.execute("INSERT INTO block_revisions VALUES(?,?,?,?) ON CONFLICT(page_id,block_ref) DO UPDATE SET revision=excluded.revision,updated_at=excluded.updated_at", (page_id,row['block_ref'],new_rev,now))
            conn.execute('UPDATE vlm_review_items SET decision_status=?,applied_text=?,result_text_hash=?,expected_block_revision=?,content_version=?,decided_at=?,updated_at=? WHERE review_id=?', (status,target,block_text_fingerprint(target),new_rev,version,now,now,review_id))
            event_id = 'vre-' + secrets.token_hex(12)
            conn.execute("INSERT INTO vlm_review_events VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (event_id,page_id,review_id,row['block_ref'],row['line_id'],action,text,target,version,new_rev,request_id,now))
            _project_page_review_audit(conn, page_id, payload)
            conn.execute('UPDATE pages SET ocr_payload=?,source_hash=?,content_version=? WHERE page_id=?',
                         (json.dumps(payload,ensure_ascii=False),page_hash,version,page_id))
            _stale_invalid_curations(conn, page['book_id']); _touch_books(conn, page['book_id'])
        else:
            changed = False; version = current
        result = dict(ok=True, changed=changed, idempotent=idempotent, page_id=page_id, book_id=page['book_id'], block_ref=row['block_ref'], line_id=row['line_id'], before_text=text, after_text=target, content_version=version, extracted_content_version=page['extracted_content_version'])
        if not idempotent:
            result['event'] = dict(conn.execute('SELECT * FROM vlm_review_events WHERE event_id=?', (event_id,)).fetchone())
        conn.commit()
    except Exception:
        conn.rollback(); raise
    finally:
        conn.close()
    if not idempotent: _sync_page_snapshot(page_id)
    result['item'] = get_vlm_review_item(page_id, review_id)
    return result
