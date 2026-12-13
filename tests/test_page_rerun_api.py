# -*- coding: utf-8 -*-
"""单页重跑与原图接口的隔离测试；由监督者运行。"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import unittest
from uuid import uuid4
from unittest.mock import patch

from fastapi import HTTPException
from app import main, store
from tests.test_book_upload_api import BookUploadTests, request


class PageRerunTests(unittest.TestCase):
    setUp = BookUploadTests.setUp
    post = BookUploadTests.post
    ocr = staticmethod(BookUploadTests.ocr)

    def make_page(self):
        with patch.object(main, "run_ocr", side_effect=self.ocr):
            status, result = self.post(self.path, {"request_id": str(uuid4())}, b"image")
        self.assertEqual(status, 200)
        return result["page_id"]

    def rerun(self, pid):
        return asyncio.run(request(f"/api/pages/{pid}/rerun"))

    def test_success_empty_and_failure_preserve(self):
        pid = self.make_page()
        before = store.get_page(pid)
        image = before["page"]["image_path"]
        with patch.object(main, "run_ocr", side_effect=RuntimeError("失败")):
            self.assertEqual(self.rerun(pid)[0], 500)
        self.assertEqual(store.get_page(pid), before)
        with patch.object(main, "run_ocr", side_effect=self.ocr), \
             patch.object(main, "extract_all_audited", side_effect=RuntimeError("抽取失败")) as extract:
            self.assertEqual(self.rerun(pid)[0], 200)
            extract.assert_not_called()
        saved = store.get_page(pid)
        for key in ("entities", "triples", "formula_extraction", "extracted_content_version"):
            self.assertEqual(saved[key], before[key])
        with patch.object(main, "_derive_page_structure", side_effect=HTTPException(503, "抽取失败")):
            self.assertEqual(self.post(f"/api/pages/{pid}/extract")[0], 503)
        for key in ("entities", "triples", "formula_extraction", "extracted_content_version"):
            self.assertEqual(store.get_page(pid)[key], before[key])
        def empty(path, page_id):
            result = self.ocr(path, page_id)
            result.blocks, result.tables = [], []
            return result
        with patch.object(main, "run_ocr", side_effect=empty), \
             patch.object(main, "extract_all_audited", return_value=([], [], [])):
            status, result = self.rerun(pid)
        self.assertEqual(status, 200)
        self.assertEqual([result[k] for k in ("blocks", "entities", "triples", "unresolved")], [0, 0, 0, 0])
        after = store.get_page(pid)
        self.assertEqual(after["page"]["image_path"], image)
        self.assertEqual([store.get_blocks(pid), store.get_entities(pid), store.get_triples(pid), store.get_unresolved(pid)], [[], [], [], []])
        self.assertEqual(after["page"]["blocks"], [])
        self.assertTrue(Path(image).is_file())
        self.assertEqual(main.get_book_knowledge(self.book)["book"]["book_id"], self.book)

    def test_older_slow_result_cannot_replace_new_success(self):
        pid = self.make_page()
        started, release = threading.Event(), threading.Event()
        def slow(path, page_id):
            started.set()
            self.assertTrue(release.wait(10))
            page = self.ocr(path, page_id)
            page.notes.append("旧结果")
            return page
        with ThreadPoolExecutor(max_workers=2) as pool:
            with patch.object(main, "run_ocr", side_effect=slow):
                old = pool.submit(self.rerun, pid)
                self.assertTrue(started.wait(10))
                with patch.object(main, "run_ocr", side_effect=self.ocr):
                    self.assertEqual(self.rerun(pid)[0], 200)
                release.set()
                self.assertEqual(old.result(timeout=10)[0], 409)
        self.assertNotIn("旧结果", store.get_page(pid)["page"]["notes"])

    def test_newer_failure_does_not_supersede_old_success(self):
        pid = self.make_page()
        started, release = threading.Event(), threading.Event()
        def slow(path, page_id):
            started.set()
            self.assertTrue(release.wait(10))
            return self.ocr(path, page_id)
        with ThreadPoolExecutor(max_workers=2) as pool:
            with patch.object(main, "run_ocr", side_effect=slow):
                old = pool.submit(self.rerun, pid)
                self.assertTrue(started.wait(10))
                with patch.object(main, "run_ocr", side_effect=RuntimeError("失败")):
                    self.assertEqual(self.rerun(pid)[0], 500)
                release.set()
                self.assertEqual(old.result(timeout=10)[0], 200)

    def test_move_detach_and_delete_during_recognition(self):
        for operation in ("move", "detach", "delete_book_pages", "delete_page", "aba"):
            with self.subTest(operation=operation):
                if store.get_book(self.book) is None:
                    self.book = store.create_book("新书").book_id
                    self.path = f"/api/books/{self.book}/pages"
                pid = self.make_page()
                def recognize(path, page_id):
                    if operation == "move":
                        store.move_page(pid, self.book, page_no=9)
                    elif operation == "detach":
                        store.delete_book(self.book)
                    elif operation == "delete_book_pages":
                        store.delete_book(self.book, delete_pages=True)
                    else:
                        store.delete_page(pid)
                        if operation == "aba":
                            store.save_page(main.run_demo(pid), extraction_meta={"mode": "rules"})
                    return self.ocr(path, page_id)
                with patch.object(main, "run_ocr", side_effect=recognize):
                    status, _ = self.rerun(pid)
                if operation in ("move", "detach"):
                    self.assertEqual(status, 200)
                    page = store.get_page(pid)["page"]
                    self.assertEqual((page["book_id"], page["page_no"]), (self.book, 9) if operation == "move" else ("", 0))
                else:
                    self.assertEqual(status, 404)
                    if operation != "aba":
                        self.assertIsNone(store.get_page(pid))

    def test_image_reference_and_legacy_book_protection(self):
        pid = self.make_page()
        image = store.get_page(pid)["page"]["image_path"]
        self.assertEqual(Path(main.get_page_image(pid).path), Path(image))
        self.assertEqual(main.get_ocr(pid)["image_url"], f"/api/pages/{pid}/image")
        before = store.get_page(pid)
        status, result = self.post("/api/pages", {"demo": "1", "page_id": pid})
        self.assertEqual((status, result["code"]), (409, "book_page_requires_rerun"))
        self.assertEqual(store.get_page(pid), before)
        with patch.object(main, "run_ocr", side_effect=self.ocr):
            status, result = self.post("/api/pages", {"page_id": pid}, b"new")
        self.assertEqual((status, result["code"]), (409, "book_page_requires_rerun"))
        self.assertEqual(store.get_page(pid), before)
        sample = Path(__file__).resolve().parents[1] / "古籍评测集" / "双轨小字页" / "page_12.png"
        self.assertEqual(store.allowed_page_image(str(sample)), sample.resolve())
        conn = store.connect()
        try:
            conn.execute("UPDATE pages SET image_path=? WHERE page_id=?", (str(Path(image).parent / ".." / "outside.png"), pid))
            conn.commit()
        finally:
            conn.close()
        with self.assertRaises(HTTPException) as invalid:
            main.get_page_image(pid)
        self.assertEqual(invalid.exception.status_code, 422)
        conn = store.connect()
        try:
            conn.execute("UPDATE pages SET image_path=? WHERE page_id=?", (image, pid))
            conn.commit()
        finally:
            conn.close()
        Path(image).unlink()
        with self.assertRaises(HTTPException) as missing:
            main.get_page_image(pid)
        self.assertEqual(missing.exception.status_code, 404)
        self.assertEqual(self.rerun(pid)[0], 404)

    def test_explicit_demo_uses_stored_flag(self):
        status, uploaded = self.post(self.path, {"demo": "1"})
        self.assertEqual(status, 200)
        pid = uploaded["page_id"]
        with patch.object(main, "run_ocr", side_effect=AssertionError("示例页不应运行真实 OCR")):
            self.assertEqual(self.rerun(pid)[0], 200)
        self.assertTrue(store.get_page(pid)["is_demo"])
