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
import json
import logging
import secrets
import sqlite3
import threading
from functools import wraps
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import CONFIG
from .schemas import (
    Answer, Block, Book, Entity, GraphData, OCRResult, Triple,
    source_hash_of,
)

PATHS = CONFIG.paths
_PAGE_LOCK = threading.RLock()
_LOG = logging.getLogger(__name__)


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


SCHEMA_VERSION = "5"

DDL = """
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
    deleted INTEGER NOT NULL DEFAULT 0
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
    dual_track_run      INTEGER DEFAULT 0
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
    return version is not None and version[0] == SCHEMA_VERSION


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
        # 阶段七：双轨状态与证据单独成列，便于不解析整份 payload 就能查「这页跑没跑、跑成什么」
        _ensure_column(conn, "pages", "dual_track_status", "TEXT DEFAULT 'not_run'")
        _ensure_column(conn, "pages", "dual_track_evidence", "TEXT DEFAULT ''")
        _ensure_column(conn, "pages", "dual_track_audit", "TEXT DEFAULT ''")
        # 「是否尝试过」必须独立成列：failed/skipped 也是有 run 状态的组合，
        # 只靠 status 反推会把 failed+run=true 读成 false（stage7-v2 修的缺陷）。
        _ensure_column(conn, "pages", "dual_track_run", "INTEGER DEFAULT 0")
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
    *, book_id: Optional[str] = None, page_no: Optional[int] = None,
    upload_request: Optional[Dict[str, Any]] = None,
    rerun_token: Optional[Dict[str, Any]] = None, legacy_upload: bool = False,
) -> Dict[str, Any]:
    """一个事务内写入 page / blocks / entities / triples，并返回写入统计。

    run_id 为空时按 source_hash 确定性生成；重复调用不会新增任何行。
    unresolved 为「未确认归属」审计记录：传入即整页替换（先删后插），
    保证同一页重复处理不堆积、也不会留下上一版 OCR 的旧记录；
    传 None 表示本次不涉及（例如早期调用方），表内容原样保留。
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
        if upload_request:
            previous = _upload_receipt(conn, upload_request["request_id"], upload_request["signature"])
            if previous is not None:
                conn.rollback()
                return {"upload_replay": previous}
        current = conn.execute("SELECT book_id,page_no,identity_token,success_generation,image_path FROM pages WHERE page_id=?",
                               (ocr.page_id,)).fetchone()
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
        stat["book_id"] = target_book or ""
        stat["page_no"] = target_no

        if extraction_meta is not None:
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
                "(page_id,block_ref,bbox,line_id,col_id,reading_order,text,text_norm,kind,conf,quote,source_hash,run_id,evidence_role,evidence_status,parent_block_ref,evidence_engine)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ocr.page_id, b.block_ref or b.line_id, _bbox_json(b.bbox), b.line_id,
                 b.col_id, b.reading_order, b.text, b.text_norm, b.kind, b.conf,
                 b.quote, b.source_hash, rid, b.evidence_role, b.evidence_status, b.parent_block_ref, b.evidence_engine))
            stat["blocks"] += cur.rowcount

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
        _touch_books(conn, current["book_id"] if current else None, target_book)
        if upload_request:
            response = dict(upload_request["response"], ingest=stat)
            conn.execute("INSERT INTO upload_requests(request_id,signature,page_id,response) VALUES(?,?,?,?)",
                         (upload_request["request_id"], upload_request["signature"], ocr.page_id,
                          json.dumps(response, ensure_ascii=False)))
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


def _upload_receipt(conn, request_id: str, signature: str):
    row = conn.execute("SELECT signature,page_id,response,deleted FROM upload_requests WHERE request_id=?",
                       (request_id,)).fetchone()
    if row is None:
        return None
    if row["signature"] != signature:
        raise BookValidationError("request_id_conflict", "请求 ID 已用于其他上传")
    page = conn.execute("SELECT book_id,page_no FROM pages WHERE page_id=?", (row["page_id"],)).fetchone()
    if row["deleted"] or page is None:
        raise BookValidationError("upload_deleted", "该请求对应的页面已删除，不能再次上传")
    return json.loads(row["response"])


def get_upload_receipt(request_id: str, signature: str):
    init_db()
    conn = connect()
    try:
        return _upload_receipt(conn, request_id, signature)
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


@_page_locked
def move_page(page_id: str, book_id: str, *, page_no: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """调整页面归属，保留页面内容；页面不存在时返回 None。"""
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        current = conn.execute("SELECT book_id,page_no FROM pages WHERE page_id=?", (page_id,)).fetchone()
        if current is None:
            conn.rollback()
            return None
        target, number = _page_destination(conn, page_id, current, book_id, page_no)
        if (current["book_id"] or "", current["page_no"]) != (target, number):
            conn.execute("UPDATE pages SET book_id=?,page_no=? WHERE page_id=?", (target, number, page_id))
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
        if changes or order_changed:
            assignments = [f"{field}=?" for field in changes]
            assignments.extend(["updated_at=?", "knowledge_revision=knowledge_revision+1"])
            conn.execute("UPDATE books SET " + ",".join(assignments) + " WHERE book_id=?",
                         (*changes.values(), _now(), book_id))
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


def get_page_metadata(page_id: str) -> Optional[Dict[str, Any]]:
    """按页面 ID 读取当前元数据，包括最新书籍归属和页号。"""
    init_db()
    conn = connect()
    try:
        row = conn.execute(
            "SELECT page_id,image_path,engine,model_loaded,is_demo,source_hash,run_id,created_at,"
            "book_id,page_no FROM pages WHERE page_id=?", (page_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_pages(book_id: Optional[str] = None) -> List[Dict[str, Any]]:
    init_db()
    conn = connect()
    try:
        sql = ("SELECT page_id,image_path,engine,model_loaded,is_demo,source_hash,run_id,created_at,"
               "book_id,page_no FROM pages")
        if book_id is None:
            rows = conn.execute(sql + " ORDER BY created_at DESC, page_id DESC").fetchall()
        elif book_id == "__unassigned__":
            rows = conn.execute(sql + " WHERE book_id IS NULL OR book_id='' "
                                "ORDER BY created_at DESC, page_id DESC").fetchall()
        else:
            rows = conn.execute(sql + " WHERE book_id=? ORDER BY page_no,created_at,page_id",
                                (book_id,)).fetchall()
        return [dict(r) for r in rows]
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


def read_knowledge_snapshot(book_id: str | None = None) -> dict | None:
    """在同一 SQLite 读事务中读取书籍、版本和页面事实。"""
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN")
        book_sql = ("SELECT b.*, (SELECT COUNT(*) FROM pages p WHERE p.book_id=b.book_id) "
                    "AS page_count FROM books b")
        if book_id is None:
            rows = conn.execute(book_sql + " ORDER BY b.created_at DESC,b.book_id DESC").fetchall()
            result = {"books": [{"book": Book.from_dict(dict(row)),
                                 "knowledge_revision": int(row["knowledge_revision"])}
                                for row in rows]}
            pages = conn.execute("SELECT * FROM pages ORDER BY created_at DESC,page_id DESC").fetchall()
        elif book_id == "__unassigned__":
            result = {}
            pages = conn.execute("SELECT * FROM pages WHERE book_id IS NULL OR book_id='' "
                                 "ORDER BY created_at DESC,page_id DESC").fetchall()
        else:
            row = conn.execute(book_sql + " WHERE b.book_id=?", (book_id,)).fetchone()
            if row is None:
                return None
            result = {"book": Book.from_dict(dict(row)),
                      "knowledge_revision": int(row["knowledge_revision"])}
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
            formula_row = conn.execute("SELECT payload FROM formula_extractions WHERE page_id=?",
                                       (page_id,)).fetchone()
            try:
                formula = json.loads(formula_row[0]) if formula_row else None
            except (TypeError, ValueError):
                formula = None
            if not isinstance(formula, dict):
                formula = None
            if "tables" not in page and formula and isinstance(formula.get("_printed_tables"), list):
                page["tables"] = formula["_printed_tables"]
            result["pages"].append({
                "page": page,
                "blocks": _decode_blocks(conn.execute("SELECT * FROM blocks WHERE page_id=? ORDER BY reading_order,id", (page_id,)), page_id),
                "entities": _decode_entities(conn.execute("SELECT * FROM entities WHERE page_id=? ORDER BY id", (page_id,)), page_id),
                "triples": _decode_triples(conn.execute("SELECT * FROM triples WHERE page_id=? ORDER BY id", (page_id,)), page_id),
                "formula_extraction": formula,
                "unresolved": _decode_unresolved(conn.execute("SELECT * FROM unresolved WHERE page_id=? ORDER BY reading_order,id", (page_id,)), page_id),
            })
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
        managed = conn.execute("SELECT extraction_meta,ocr_payload,is_demo,dual_track_status,dual_track_evidence,dual_track_audit,dual_track_run,book_id,page_no FROM pages WHERE page_id=?", (page_id,)).fetchone()
        if managed and managed["extraction_meta"]:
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
            page: Optional[Dict[str, Any]] = None
            if managed["ocr_payload"]:
                try:
                    parsed = json.loads(managed["ocr_payload"])
                    page = parsed if isinstance(parsed, dict) else None
                except (TypeError, ValueError):
                    page = None
            if page is None:
                row = conn.execute("SELECT * FROM pages WHERE page_id=?", (page_id,)).fetchone()
                page = {k: row[k] for k in row.keys()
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
            return {"page": page, "extraction": json.loads(managed["extraction_meta"]),
                    "entities": entities, "triples": triples, "unresolved": unresolved,
                    "formula_extraction": json.loads(formula[0]) if formula else None,
                    "is_demo": bool(managed["is_demo"])}
    except (TypeError, ValueError):
        return None
    finally:
        conn.close()
    if managed is None:
        return None
    snap = _within_root(PATHS.store_dir / "pages", f"{page_id}.json")
    if snap is not None and snap.exists():
        try:
            snapshot = json.loads(snap.read_text(encoding="utf-8"))
            if managed and isinstance(snapshot, dict) and isinstance(snapshot.get("page"), dict):
                snapshot["page"]["book_id"] = managed["book_id"]
                snapshot["page"]["page_no"] = managed["page_no"]
            return snapshot
        except (json.JSONDecodeError, OSError):
            pass
    conn = connect()
    try:
        row = conn.execute("SELECT * FROM pages WHERE page_id=?", (page_id,)).fetchone()
        if not row:
            return None
        page = dict(row)
        # 无 payload 的旧页：双轨字段只可能来自列值；缺列（极旧库）同样是 not_run/None
        page["dual_track_status"] = page.get("dual_track_status") or "not_run"
        page["dual_track_evidence"] = _dual_evidence_from(page.get("dual_track_evidence"))
        page["dual_track_audit"] = _dual_evidence_from(page.get("dual_track_audit"))
        page["dual_track_run"] = bool(page.get("dual_track_run"))
        result = {"page": page, "entities": [], "triples": [], "is_demo": bool(page.get("is_demo", 1))}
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
        rows = conn.execute("SELECT * FROM blocks WHERE page_id=? ORDER BY reading_order, id",
                            (page_id,)).fetchall()
        return _decode_blocks(rows, page_id)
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



def _decode_unresolved(rows, page_id=None):
    out: List[Dict[str, Any]] = []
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
        out.append(_norm_audit(d, d.get("page_id") or page_id or ""))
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


def _delete_page_sql(conn: sqlite3.Connection, page_id: str) -> Optional[Dict[str, Any]]:
    """仅执行 SQL；事务由调用者负责。"""
    row = conn.execute("SELECT book_id,image_path FROM pages WHERE page_id=?", (page_id,)).fetchone()
    if row is None:
        return None
    conn.execute("UPDATE upload_requests SET deleted=1 WHERE page_id=?", (page_id,))
    result: Dict[str, Any] = {"page_id": page_id, "book_id": row["book_id"] or "",
                              "deleted": True, "db": {}, "snapshot": False,
                              "image": "", "cleanup_errors": []}
    for table in ("blocks", "entities", "triples", "unresolved", "formula_extractions"):
        result["db"][table] = conn.execute(f"DELETE FROM {table} WHERE page_id=?", (page_id,)).rowcount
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
def delete_page(page_id: str) -> Dict[str, Any]:
    """原子删除页面及明细，提交后清理不再引用的受管文件。"""
    init_db()
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        result = _delete_page_sql(conn, page_id)
        if result is None:
            conn.rollback()
            return {"page_id": page_id, "book_id": "", "deleted": False,
                    "db": {}, "snapshot": False, "image": "", "cleanup_errors": []}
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
def delete_book(book_id: str, *, delete_pages: bool = False) -> Dict[str, Any]:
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
                result["pages"].append(_delete_page_sql(conn, page_id))
        else:
            result["detached_pages"] = conn.execute(
                "UPDATE pages SET book_id='',page_no=0 WHERE book_id=?", (book_id,)).rowcount
        conn.execute("DELETE FROM books WHERE book_id=?", (book_id,))
        conn.commit()
        result["deleted"] = True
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
