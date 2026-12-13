"""一次读取整书正文、原子发布全书结果。单页只读出对应的实体。"""
from collections import defaultdict
from contextlib import closing
import json

from app import store
from app.schemas import Entity, Triple
from extract.book_text import extract_book_text


def _manifest(conn, book_id):
    return [list(r) for r in conn.execute(
        "SELECT page_id,page_no,identity_token,content_version FROM pages WHERE book_id=? "
        "ORDER BY page_no,created_at,page_id", (book_id,))]


def read_body(book_id):
    store.init_db()
    with closing(store.connect()) as conn:
        conn.execute("BEGIN")
        book = conn.execute("SELECT knowledge_revision FROM books WHERE book_id=?", (book_id,)).fetchone()
        if not book:
            raise store.BookValidationError("book_not_found", "书籍不存在")
        manifest = _manifest(conn, book_id)
        pages = []
        for pid, number, _, version in manifest:
            row = conn.execute("SELECT is_demo,ocr_payload FROM pages WHERE page_id=?", (pid,)).fetchone()
            raw = json.loads(row["ocr_payload"] or "{}")
            blocks = store._decode_blocks(conn.execute(
                "SELECT * FROM blocks WHERE page_id=? ORDER BY reading_order,id", (pid,)), pid)
            # 原 OCR 载荷可包含双轨小字位置。只在文本完全一致时复用其定位信息。
            original = {b.get("block_ref"): b for b in raw.get("blocks", [])}
            confirmed = store.confirmed_blocks_in_snapshot(conn, pid)
            for block in blocks:
                source = original.get(block.block_ref)
                if source and source.get("text") == block.text:
                    block.segments = source.get("segments") or []
                if block.block_ref in confirmed:
                    # 只在抽取用的副本上信任已确认的文字，保留原始识别分值用于校勘。
                    block.conf = 1.0
                    block.segments = [dict(s, conf=1.0) for s in block.segments]
            pages.append(dict(page=dict(page_id=pid, page_no=number, book_id=book_id,
                is_demo=bool(row["is_demo"]), content_version=version,
                volume=raw.get("juan") or raw.get("volume") or raw.get("volume_no")), blocks=blocks))
        return book[0], manifest, pages


def require_multiple(pages):
    if len(pages) < 2:
        raise store.BookValidationError("book_requires_pages", "整书至少需要两页，单页请使用散页模式。")


def enable(book_id):
    """新书只接收正文，已有单页历史待整书生成成功再切换。"""
    with closing(store.connect()) as conn, conn:
        if conn.execute("INSERT OR IGNORE INTO book_generations VALUES(?, '[]', '', '{}')", (book_id,)).rowcount:
            store._touch_books(conn, book_id)


def generate(book_id, derive):
    revision, manifest, pages = read_body(book_id)
    require_multiple(pages)
    payload = extract_book_text(pages, derive)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    with closing(store.connect()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        latest = conn.execute("SELECT knowledge_revision FROM books WHERE book_id=?", (book_id,)).fetchone()
        if not latest or latest[0] != revision or _manifest(conn, book_id) != manifest:
            raise store.BookValidationError("book_changed", "生成期间书籍或正文已修改，请按最新版本重新生成。")
        now = store._now()
        conn.execute("INSERT OR REPLACE INTO book_generations(book_id,manifest,generated_at,payload) VALUES(?,?,?,?)",
                     (book_id, json.dumps(manifest), now, encoded))
        store._touch_books(conn, book_id)
    return dict(ok=True, book_id=book_id, generated_at=now, page_count=len(pages),
                formula_count=len(payload["formulas"]), entity_occurrences=len(payload["entities"]),
                triple_count=len(payload["triples"]))


def _current(conn, book_id, *, page_id=None):
    row = conn.execute("SELECT manifest, generated_at FROM book_generations WHERE book_id=?", (book_id,)).fetchone()
    if not row:
        return None, None
    if not row["generated_at"]:
        return dict(scope="book", state="not_generated"), None
    current = json.loads(row["manifest"]) == _manifest(conn, book_id)
    meta = dict(scope="book", generated_at=row["generated_at"], state="up_to_date" if current else "content_stale")
    if not current:
        return meta, None
    if page_id is not None:
        # 按页打开时只解码本页实体，不复制全书方表及全部引文。
        rows = conn.execute("""SELECT e.value FROM book_generations AS b,
            json_each(b.payload, '$.entities') AS e WHERE b.book_id=?
            AND json_extract(e.value, '$.page_id')=?""", (book_id, page_id))
        return meta, {"entities": [json.loads(r[0]) for r in rows]}
    data = conn.execute("SELECT payload FROM book_generations WHERE book_id=?", (book_id,)).fetchone()
    return meta, json.loads(data[0])


def has_generation(book_id):
    if not book_id:
        return False
    with closing(store.connect()) as conn:
        return bool(conn.execute("SELECT 1 FROM book_generations WHERE book_id=?", (book_id,)).fetchone())


def page_view(book_id, page_id, version):
    if not book_id:
        return None
    with closing(store.connect()) as conn:
        conn.execute("BEGIN")
        meta, payload = _current(conn, book_id, page_id=page_id)
        if not meta:
            return None
        current = conn.execute("SELECT content_version FROM pages WHERE book_id=? AND page_id=?", (book_id, page_id)).fetchone()
        if not current or current[0] != version:
            raise store.BookValidationError("book_changed", "正文已变化，请刷新页面")
        stale = meta["state"] == "content_stale"
        return dict(book_generation=meta, entities=(payload or {}).get("entities", []),
                    extracted_content_version=version if payload else None, needs_recompute=stale,
                    recompute_reason="整书正文或页序已变化" if stale else "",
                    triples=[], tables=[], tables_status="none",
                    tables_note="方剂和关系见整书总表", formula_extraction_status="book",
                    formula_continuation_hints=[], unresolved=[], unresolved_count=0,
                    extraction={"mode": "book", **meta}, extraction_state=meta["state"])


def project_snapshot(conn, snapshot, *, single):
    """复用汇总及导出器的读取结构。按方题索引总表，字段出处仍指向真实页面。"""
    groups = defaultdict(dict)
    for item in snapshot["pages"]:
        page = item["page"]
        if page["book_id"]:
            groups[page["book_id"]][page["page_id"]] = item
    for book_id, items in groups.items():
        meta, payload = _current(conn, book_id)
        if not meta:
            continue
        if "book" in snapshot:
            snapshot["book_generation"] = meta
        for item in items.values():
            page = item["page"]
            item.update(entities=[], triples=[], unresolved=[], formula_extraction=None,
                        extraction={"mode": "book", **meta}, book_scope=True)
            page.update(extracted_content_version=page["content_version"] if payload else None,
                        needs_recompute=meta["state"] == "content_stale",
                        recompute_reason="整书正文或页序已变化" if meta["state"] == "content_stale" else "")
        if not payload:
            continue
        for key in ("entities", "triples", "unresolved"):
            if single and key != "entities":
                continue
            for record in payload[key]:
                target = items.get(record.get("page_id"))
                if target:
                    cls = {"entities": Entity, "triples": Triple}.get(key)
                    target[key].append(cls.from_dict(record) if cls else record)
        if not single:
            for f in payload["formulas"]:
                target = items[f["page_id"]]
                if target["formula_extraction"] is None:
                    target["formula_extraction"] = {"formulas": []}
                target["formula_extraction"]["formulas"].append(f)
