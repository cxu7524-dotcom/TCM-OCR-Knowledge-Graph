# -*- coding: utf-8 -*-
"""书内上传和重试契约；测试数据库与上传文件均隔离。"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from app import main, store
from app.schemas import Block, OCRResult, TableStruct


async def request(path, fields=None, image=None):
    boundary = "upload-boundary"
    chunks = []
    for key, value in (fields or {}).items():
        chunks.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n".encode())
    if image is not None:
        chunks.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"page.png\"\r\nContent-Type: image/png\r\n\r\n".encode() + image + b"\r\n")
    body = b"".join(chunks) + f"--{boundary}--\r\n".encode()
    sent, messages = False, []
    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}
    async def send(message):
        messages.append(message)
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
             "http_version": "1.1", "method": "POST", "scheme": "http", "path": path,
             "raw_path": path.encode(), "query_string": b"", "headers": [
                 (b"content-type", f"multipart/form-data; boundary={boundary}".encode())],
             "server": ("test", 80), "client": ("test", 1), "root_path": ""}
    await main.app(scope, receive, send)
    return messages[0]["status"], json.loads(b"".join(m.get("body", b"") for m in messages))


class BookUploadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        uploads = root / "uploads"
        uploads.mkdir()
        paths = SimpleNamespace(store_dir=root, db_path=root / "test.sqlite",
                                uploads_dir=uploads, ensure_dirs=lambda: None)
        self.enterContext(patch.object(store, "PATHS", paths))
        config = replace(main.CONFIG, paths=replace(main.CONFIG.paths, uploads_dir=uploads))
        self.enterContext(patch.object(main, "CONFIG", config))
        self.enterContext(patch.object(main, "_check_image_bytes"))
        self.enterContext(patch.object(main, "_check_ocr_adapter"))
        self.enterContext(patch.object(main, "export_graph_json"))
        self.enterContext(patch.object(main, "kick_rebuild"))
        self.enterContext(patch.dict(main._STATE, dict(main._STATE), clear=True))
        store.init_db()
        self.book = store.create_book("上传测试").book_id
        self.path = f"/api/books/{self.book}/pages"

    def post(self, path, fields=None, image=None):
        return asyncio.run(request(path, fields, image))

    @staticmethod
    def ocr(path, page_id):
        page = main.run_demo(page_id)
        page.image_path, page.is_demo, page.model_loaded = path, False, True
        return page

    def test_three_pages_failure_retry_and_cleanup(self):
        calls = []
        def recognize(path, page_id):
            calls.append(path)
            if len(calls) == 2:
                raise RuntimeError("模拟识别失败")
            return self.ocr(path, page_id)
        with patch.object(main, "run_ocr", side_effect=recognize):
            self.assertEqual(self.post(self.path, {"request_id": "一", "page_no": "1"}, b"one")[0], 200)
            self.assertEqual(self.post(self.path, {"request_id": "二", "page_no": "2"}, b"two")[0], 500)
            self.assertEqual(self.post(self.path, {"request_id": "三", "page_no": "3"}, b"three")[0], 200)
            status, result = self.post(self.path, {"request_id": "二", "page_no": "2"}, b"two")
        self.assertEqual((status, result["book_summary"]["page_count"]), (200, 3))
        self.assertEqual([p["page_no"] for p in store.list_pages(self.book)], [1, 2, 3])
        self.assertFalse(Path(calls[1]).exists())
        self.assertTrue(all(Path(calls[i]).exists() for i in (0, 2, 3)))

    def test_concurrent_retries_conflicts_and_tombstone(self):
        gate = threading.Barrier(2)
        def recognize(path, page_id):
            gate.wait(timeout=10)
            return self.ocr(path, page_id)
        def upload():
            return self.post(self.path, {"request_id": "相同", "page_no": "1"}, b"same")
        with patch.object(main, "run_ocr", side_effect=recognize):
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda _: upload(), range(2)))
        self.assertEqual([r[0] for r in results], [200, 200])
        self.assertEqual(results[0][1]["page_id"], results[1][1]["page_id"])
        self.assertEqual(len(store.list_pages(self.book)), 1)
        images = list(store.PATHS.uploads_dir.glob("*.png"))
        self.assertEqual(len(images), 1)
        self.assertEqual(self.post(self.path, {"request_id": "相同", "page_no": "2"}, b"same")[0], 409)
        self.assertEqual(self.post(self.path, {"request_id": "相同", "page_no": "1"}, b"different")[0], 409)
        self.assertEqual(self.post(self.path, {"request_id": "不同", "page_no": "1", "demo": "1"})[0], 409)
        other = store.create_book("转移目标").book_id
        store.move_page(results[0][1]["page_id"], other, page_no=7)
        replay = self.post(self.path, {"request_id": "相同", "page_no": "1"}, b"same")
        self.assertEqual((replay[1]["book_id"], replay[1]["page_no"]), (other, 7))
        deleted = store.delete_page(results[0][1]["page_id"])
        self.assertEqual(deleted["image"], images[0].name)
        self.assertFalse(images[0].exists())
        self.assertEqual(list(store.PATHS.uploads_dir.glob("*.png")), [])
        self.assertEqual(self.post(self.path, {"request_id": "相同", "page_no": "1"}, b"same")[1]["code"], "upload_deleted")
        self.assertEqual(store.list_pages(self.book), [])

    def test_book_deleted_during_ocr(self):
        def recognize(path, page_id):
            store.delete_book(self.book)
            return self.ocr(path, page_id)
        with patch.object(main, "run_ocr", side_effect=recognize):
            self.assertEqual(self.post(self.path, {"request_id": "删除中"}, b"image")[0], 404)
        self.assertEqual(list(store.PATHS.uploads_dir.glob("*.png")), [])
        self.assertEqual(store.list_pages(), [])

    def test_demo_unique_compatibility_and_validation(self):
        a = self.post(self.path, {"demo": "1"})
        b = self.post("/api/pages", {"demo": "1", "book_id": self.book})
        self.assertEqual((a[0], b[0]), (200, 200))
        self.assertNotEqual(a[1]["page_id"], b[1]["page_id"])
        self.assertEqual(self.post(self.path)[0], 400)
        for value in ("", "0", "-1", "1.5", "9223372036854775808"):
            self.assertEqual(self.post(self.path, {"demo": "1", "page_no": value})[0], 400)
        status, old = self.post("/api/pages")
        self.assertEqual((status, old["page_id"]), (200, "DEMO-001"))
        self.assertNotIn("book_summary", old)

    def test_automatic_page_number_overflow(self):
        status, _ = self.post(self.path, {"demo": "1", "page_no": "9223372036854775807"})
        self.assertEqual(status, 200)
        status, result = self.post(self.path, {"demo": "1"})
        self.assertEqual((status, result["code"]), (400, "invalid_page_no"))

    def test_unassigned_upload_replay_conflicts_and_summary(self):
        with patch.object(main, "run_ocr", side_effect=self.ocr) as recognize:
            status, first = self.post("/api/pages", {"request_id": "loose"}, b"image")
            replay_status, replay = self.post("/api/pages", {"request_id": "loose", "page_no": "0"}, b"image")
            self.assertEqual((status, replay_status), (200, 200))
            self.assertEqual(first["page_id"], replay["page_id"])
            self.assertEqual(recognize.call_count, 1)
            self.assertEqual((first["book_id"], first["page_no"], first["book_summary"]), ("", 0, None))
            self.assertEqual(self.post("/api/pages", {"request_id": "loose"}, b"different")[0], 409)
            self.assertEqual(self.post("/api/pages", {"request_id": "loose", "demo": "1"})[0], 409)
            self.assertEqual(self.post(self.path, {"request_id": "loose"}, b"image")[0], 409)
        snap = store.get_page(first["page_id"])
        summary = first["page_summary"]
        self.assertEqual(summary["block_count"], len(snap["page"]["blocks"]))
        self.assertEqual(summary["entity_count"], first["entities"])
        self.assertEqual(summary["triple_count"], first["triples"])
        self.assertEqual(summary["unresolved_count"], first["unresolved"])
        self.assertIsNone(snap["formula_extraction"])
        self.assertEqual(summary["formula_count"], 0)
        self.assertEqual(replay["page_summary"], summary)
        self.assertEqual(len(list(store.PATHS.uploads_dir.glob("*.png"))), 1)
        self.assertEqual(self.post("/api/pages", {"request_id": "missing"})[0], 400)
        self.assertEqual(self.post("/api/pages", {"request_id": "bad", "page_no": "1", "demo": "1"})[0], 400)

    def test_page_summary_is_not_book_summary(self):
        first = self.post(self.path, {"request_id": "summary-1", "demo": "1"})[1]
        second = self.post(self.path, {"request_id": "summary-2", "demo": "1"})[1]
        self.assertEqual(second["book_summary"]["page_count"], 2)
        for result in (first, second):
            snap = store.get_page(result["page_id"])
            summary = result["page_summary"]
            self.assertEqual(summary["block_count"], len(snap["page"]["blocks"]))
            self.assertEqual(summary["entity_count"], result["entities"])
            self.assertEqual(summary["triple_count"], result["triples"])
            self.assertEqual(summary["unresolved_count"], result["unresolved"])
            self.assertIsNone(snap["formula_extraction"])
            self.assertEqual(summary["formula_count"], 0)
            self.assertNotIn("page_count", summary)

    def test_printed_table_formula_count_and_replay(self):
        def recognize(path, page_id):
            texts = ["方名", "药名", "剂量", "桂枝汤", "桂枝", "三两"]
            blocks = [Block(page_id=page_id, line_id=f"l{i}", block_ref=f"r{i}",
                            text=text, kind="table_cell", reading_order=i)
                      for i, text in enumerate(texts)]
            table = TableStruct(page_id=page_id, table_id="t1",
                                rows=[texts[:3], texts[3:]],
                                cell_refs=[[b.block_ref for b in blocks[:3]],
                                           [b.block_ref for b in blocks[3:]]])
            return OCRResult(page_id=page_id, image_path=path, blocks=blocks,
                             tables=[table], is_demo=False, model_loaded=True)

        with patch.object(main, "run_ocr", side_effect=recognize) as recognize_mock:
            status, first = self.post(self.path, {"request_id": "printed", "page_no": "1"}, b"image")
            replay_status, replay = self.post(self.path, {"request_id": "printed", "page_no": "1"}, b"image")
        self.assertEqual((status, replay_status), (200, 200))
        self.assertEqual(recognize_mock.call_count, 1)
        self.assertIsNone(store.get_page(first["page_id"])["formula_extraction"])
        self.assertEqual(first["page_summary"]["formula_count"], 0)
        self.assertEqual(first["book_summary"]["formula_count"], 0)
        self.assertEqual(asyncio.run(request(f"/api/pages/{first['page_id']}/extract"))[0], 200)
        self.assertEqual(main.get_book_knowledge(self.book)["stats"]["formula_count"], 1)
        self.assertEqual(replay["page_summary"], first["page_summary"])
