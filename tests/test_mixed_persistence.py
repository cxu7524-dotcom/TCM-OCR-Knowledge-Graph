# -*- coding: utf-8 -*-
"""Mixed-column OCR evidence through the isolated book-page lifecycle."""
import asyncio
import csv
import io
import json
import unittest
from unittest.mock import patch

from app import main, store
from app.schemas import Block, LayoutResult, OCRResult, source_hash_of
from tests import test_book_upload_api as upload_tests


class MixedPersistenceTests(unittest.TestCase):
    setUp = upload_tests.BookUploadTests.setUp
    post = upload_tests.BookUploadTests.post

    @staticmethod
    def mixed_ocr(path, page_id):
        ref = f"{page_id}:L1"
        sources = [f"{page_id}:L1:original:0", f"{page_id}:L2:original:0"]
        segments = [
            dict(segment_id="large-1", seg_type="large", group_id=None, order=0,
                 bbox=[20, 0, 60, 20], text="甘草", parent_segment_ids=[sources[0]], parent_segment_id=sources[0]),
            dict(segment_id="right-1", seg_type="dual_right", group_id="g1", order=1,
                 bbox=[40, 20, 60, 50], text="味甘", parent_segment_ids=sources, parent_segment_id=None),
            dict(segment_id="left-1", seg_type="dual_left", group_id="g1", order=2,
                 bbox=[20, 20, 40, 50], text="性平", parent_segment_ids=sources, parent_segment_id=None),
        ]
        text = "".join(s["text"] for s in segments)
        block = Block(page_id=page_id, line_id="L1", block_ref=ref, bbox=[20, 0, 60, 50],
                      reading_order=0, text=text, quote=text, segments=segments,
                      source_hash=source_hash_of(page_id, "L1", [20, 0, 60, 50], text))
        audit = [dict(kind="mixed_columns", mode="on", detail=dict(type="transaction", adopted=True,
                      reason="committed", group_ids=["g1"], source_indices=[0, 1],
                      source_refs=[ref, f"{page_id}:L2"], target_ref=ref)),
                 dict(kind="mixed_columns", mode="on", status="committed")]
        return OCRResult(page_id=page_id, image_path=path, width=100, height=100,
                         engine="rapidocr", model_loaded=True, is_demo=False, blocks=[block],
                         layout=LayoutResult(page_id=page_id, is_demo=False,
                                             block_order=[ref], detail={"audit": audit}))

    def upload(self):
        with patch.object(main, "run_ocr", side_effect=self.mixed_ocr):
            status, result = self.post(self.path, {"page_no": "1"}, b"image")
        self.assertEqual(status, 200)
        return result["page_id"]

    def assert_mixed(self, page_id):
        expected = self.mixed_ocr("", page_id)
        payload = main.get_ocr(page_id)
        self.assertEqual(payload["page"]["layout"]["detail"]["audit"], expected.layout.detail["audit"])
        self.assertEqual(len(payload["blocks"]), 1)
        actual = payload["blocks"][0]
        self.assertEqual(actual["segments"], expected.blocks[0].segments)
        self.assertEqual([s["seg_type"] for s in actual["segments"]], ["large", "dual_right", "dual_left"])
        self.assertEqual([s["group_id"] for s in actual["segments"]], [None, "g1", "g1"])
        self.assertEqual([s["order"] for s in actual["segments"]], [0, 1, 2])
        self.assertEqual(actual["text"], "".join(s["text"] for s in actual["segments"]))
        self.assertEqual((actual["block_ref"], actual["quote"], actual["reading_order"]),
                         (f"{page_id}:L1", actual["text"], 0))
        self.assertEqual([b.to_dict() for b in store.get_blocks(page_id)], payload["blocks"])
        return actual

    def test_saved_ocr_collation_and_protected_rerun(self):
        page_id = self.upload()
        before = self.assert_mixed(page_id)
        audit_before = main.get_ocr(page_id)["page"]["layout"]["detail"]["audit"]
        state = main.get_collation(page_id)
        self.assertEqual(state["blocks"][0]["block_ref"], before["block_ref"])
        main.confirm_collation(page_id, {"base_version": state["content_version"],
            "changes": [{"block_ref": before["block_ref"], "text": "甘草味甘性微平"}]})
        corrected = main.get_ocr(page_id)
        block = corrected["blocks"][0]
        self.assertEqual((block["block_ref"], block["text"], block["text_original"], block["quote"]),
                         (before["block_ref"], "甘草味甘性微平", before["text"], "甘草味甘性微平"))
        # A whole-block edit cannot safely retain the original segment alignment.
        self.assertEqual(block["segments"], [])
        self.assertEqual(corrected["page"]["layout"]["detail"]["audit"],
                         audit_before)
        with patch.object(main, "run_ocr", side_effect=self.mixed_ocr):
            status, result = asyncio.run(upload_tests.request(f"/api/pages/{page_id}/rerun"))
        self.assertEqual((status, result["code"]), (409, "collation_protected"))
        self.assertEqual(main.get_ocr(page_id)["blocks"], corrected["blocks"])
        self.assertEqual(main.get_ocr(page_id)["page"]["layout"], corrected["page"]["layout"])
        self.assertEqual(json.loads(main.export_book_knowledge(self.book, "json").body),
                         main.get_book_knowledge(self.book))

    def test_book_knowledge_export_is_consistent_with_live_knowledge(self):
        page_id = self.upload()
        self.assert_mixed(page_id)
        knowledge = main.get_book_knowledge(self.book)
        exported = json.loads(main.export_book_knowledge(self.book, "json").body)
        self.assertEqual(exported, knowledge)
        self.assertEqual(exported["book"]["book_id"], self.book)
        self.assertEqual(exported["stats"]["page_count"], 1)
        # OCR-only upload has no generated formula entries; CSV is header-only.
        self.assertEqual(exported["formulas"], [])
        rows = list(csv.reader(io.StringIO(main.export_book_knowledge(self.book, "csv").body.decode("utf-8-sig"), newline="")))
        self.assertEqual(len(rows), 1)
