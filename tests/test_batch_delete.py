# -*- coding: utf-8 -*-
"""批量删除与强制删除受保护页面的隔离集成测试。"""
import asyncio
from contextlib import closing
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from app import main, store
from app.schemas import Block, OCRResult


async def _request(method, path, payload=None, query=b""):
    body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else b""
    messages = []
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)

    from urllib.parse import unquote
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
             "http_version": "1.1", "method": method, "scheme": "http",
             "path": unquote(path), "raw_path": path.encode(), "query_string": query,
             "headers": [(b"content-type", b"application/json")],
             "server": ("test", 80), "client": ("test", 1), "root_path": ""}
    await main.app(scope, receive, send)
    return messages[0]["status"], json.loads(b"".join(m.get("body", b"") for m in messages))


class BatchDeleteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        uploads = root / "uploads"
        uploads.mkdir()
        (root / "pages").mkdir()
        self.root = root
        self.uploads = uploads
        paths = SimpleNamespace(
            store_dir=root,
            uploads_dir=uploads,
            db_path=root / "test.sqlite",
            ensure_dirs=lambda: None,
        )
        patcher = patch.object(store, "PATHS", paths)
        patcher.start()
        self.addCleanup(patcher.stop)
        state = patch.dict(main._STATE, {"page_id": None, "ocr": None, "graph": None,
                                          "last_ingest": None}, clear=False)
        state.start()
        self.addCleanup(state.stop)
        store.init_db()

    def request(self, method, path, payload=None, query=b""):
        return asyncio.run(_request(method, path, payload, query))

    def add_page(self, page_id, book_id="", page_no=0, *, image_name=None, protect=()):
        image_path = ""
        if image_name:
            img = self.uploads / image_name
            img.write_bytes(b"png-bytes")
            image_path = str(img)
        block = Block.from_dict({"page_id": page_id, "line_id": "L1", "text": "甘草三钱", "bbox": [1, 2, 10, 20]})
        store.save_page(OCRResult(page_id=page_id, image_path=image_path, is_demo=False, blocks=[block]),
                        book_id=book_id, page_no=page_no)
        if protect:
            with closing(store.connect()) as conn, conn:
                if "vlm" in protect:
                    conn.execute(
                        "INSERT INTO vlm_review_items(review_id,page_id,round_id,block_ref) VALUES(?,?,?,?)",
                        (f"rev-{page_id}", page_id, "r1", f"{page_id}:L1"),
                    )
                if "collation" in protect:
                    conn.execute(
                        "INSERT INTO collation_revisions(page_id,revision_no,kind,payload,created_at) VALUES(?,?,?,?,?)",
                        (page_id, 1, "confirm", "[]", "2026-12-13 10:00:00"),
                    )
                if "draft" in protect:
                    conn.execute(
                        "INSERT INTO collation_drafts(page_id,payload,updated_at) VALUES(?,?,?)",
                        (page_id, "{}", "2026-12-13 10:00:00"),
                    )
                if "review" in protect:
                    conn.execute(
                        "INSERT INTO collation_reviews(page_id,scope,item_key,status,note,revision) VALUES(?,?,?,?,?,?)",
                        (page_id, "block", f"{page_id}:L1", "confirmed", "", 1),
                    )
                if "layout" in protect:
                    conn.execute(
                        "INSERT INTO page_layouts(page_id,content_version,line_ids,text,revision) VALUES(?,?,?,?,?)",
                        (page_id, 1, '["L1"]', "甘草三钱。", 1),
                    )

    def test_list_pages_marks_protection_reasons(self):
        self.add_page("p-normal")
        self.add_page("p-vlm", protect=("vlm",))
        self.add_page("p-both", protect=("vlm", "collation"))
        by_id = {p["page_id"]: p for p in store.list_pages()}
        self.assertFalse(by_id["p-normal"]["delete_protected"])
        self.assertEqual(by_id["p-normal"]["protection_reasons"], [])
        self.assertTrue(by_id["p-vlm"]["delete_protected"])
        self.assertEqual(by_id["p-vlm"]["protection_reasons"], ["大模型复核记录"])
        self.assertTrue(by_id["p-both"]["delete_protected"])
        self.assertEqual(set(by_id["p-both"]["protection_reasons"]), {"大模型复核记录", "校勘修订记录"})

    def test_single_page_delete_default_protected_and_force_deletes(self):
        self.add_page("p1", image_name="P20261213100000-aaaaaa.png",
                      protect=("vlm", "collation", "draft", "review", "layout"))
        status, data = self.request("DELETE", "/api/pages/p1")
        self.assertEqual((status, data["code"]), (409, "collation_protected"))
        self.assertIsNotNone(store.get_page("p1"))

        status, data = self.request("DELETE", "/api/pages/p1", query=b"force=true")
        self.assertEqual(status, 200)
        self.assertTrue(data["deleted"])
        self.assertIsNone(store.get_page("p1"))
        self.assertFalse((self.uploads / "P20261213100000-aaaaaa.png").exists())
        self.assertFalse((self.root / "pages" / "p1.json").exists())
        with closing(store.connect()) as conn:
            for tbl in ("vlm_review_items", "collation_revisions", "collation_drafts", "collation_reviews", "page_layouts"):
                self.assertEqual(conn.execute(f"SELECT COUNT(*) FROM {tbl} WHERE page_id='p1'").fetchone()[0], 0)

    def test_batch_delete_skips_protected_unless_force(self):
        book = store.create_book("测试医书").book_id
        self.add_page("p1", book, 1, image_name="P20261213100001-111111.png")
        self.add_page("p2", book, 2, image_name="P20261213100002-222222.png", protect=("vlm",))
        self.add_page("p3", "", 0, image_name="P20261213100003-333333.png")
        main._STATE.update({"page_id": "p1", "last_ingest": "最近"})

        status, res = self.request("POST", "/api/pages/batch-delete",
                                   {"page_ids": ["p1", "p2", "p3", "p1", "missing-id"], "force": False})
        self.assertEqual(status, 200)
        self.assertEqual(res["deleted"], ["p1", "p3"])
        self.assertEqual(res["deleted_count"], 2)
        self.assertEqual(res["protected_count"], 1)
        self.assertEqual(res["protected"][0]["page_id"], "p2")
        self.assertEqual(res["protected"][0]["reasons"], ["大模型复核记录"])
        self.assertEqual(res["missing"], ["missing-id"])
        self.assertIsNone(main._STATE["page_id"])
        self.assertIsNone(store.get_page("p1"))
        self.assertIsNone(store.get_page("p3"))
        self.assertIsNotNone(store.get_page("p2"))
        self.assertFalse((self.uploads / "P20261213100001-111111.png").exists())
        self.assertFalse((self.uploads / "P20261213100003-333333.png").exists())
        self.assertTrue((self.uploads / "P20261213100002-222222.png").exists())

        status, res2 = self.request("POST", "/api/pages/batch-delete",
                                    {"page_ids": ["p2"], "force": True})
        self.assertEqual(status, 200)
        self.assertEqual(res2["deleted"], ["p2"])
        self.assertEqual(res2["protected_count"], 0)
        self.assertIsNone(store.get_page("p2"))
        self.assertFalse((self.uploads / "P20261213100002-222222.png").exists())

    def test_batch_delete_validation_and_force_book_delete(self):
        status, _ = self.request("POST", "/api/pages/batch-delete", {"page_ids": []})
        self.assertEqual(status, 400)
        status, _ = self.request("POST", "/api/pages/batch-delete", {"page_ids": ["p1"], "extra": 1})
        self.assertEqual(status, 422)

        book = store.create_book("受保护医书").book_id
        self.add_page("bp1", book, 1, protect=("vlm",))
        status, data = self.request("DELETE", f"/api/books/{book}", query=b"delete_pages=true")
        self.assertEqual((status, data["code"]), (409, "collation_protected"))
        self.assertIsNotNone(store.get_book(book))

        status, data = self.request("DELETE", f"/api/books/{book}", query=b"delete_pages=true&force=true")
        self.assertEqual(status, 200)
        self.assertTrue(data["deleted"])
        self.assertIsNone(store.get_book(book))
        self.assertIsNone(store.get_page("bp1"))


if __name__ == "__main__":
    unittest.main()
