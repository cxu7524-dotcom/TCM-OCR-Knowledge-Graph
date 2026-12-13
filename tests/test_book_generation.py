"""整书入口与存储回归。隔离文件、模拟模型，不调用外部服务。"""
import json
import unittest
from contextlib import closing
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.responses import JSONResponse

from app import main, store, book_generation
from app.schemas import OCRResult
from tests import test_step4_full_acceptance as acceptance
from tests.test_rule_continuation import page


class BookGenerationTests(unittest.TestCase):
    setUp = acceptance.Step4FullAcceptanceTests.setUp
    request = acceptance.Step4FullAcceptanceTests.request
    post = acceptance.Step4FullAcceptanceTests.post
    confirm_text = acceptance.Step4FullAcceptanceTests.confirm_text
    upload_text = acceptance.Step4FullAcceptanceTests.upload_text

    def add(self, pid, number, *lines):
        store.save_ocr_page(OCRResult(page_id=pid, blocks=page(pid, *lines), is_demo=False),
                            book_id=self.book, page_no=number)

    def api(self, path, payload=None, method="POST"):
        return self.request(method, f"/api/books/{self.book}/{path}", payload)

    def published(self):
        with closing(store.connect()) as conn:
            return conn.execute("SELECT payload FROM book_generations WHERE book_id=?", (self.book,)).fetchone()[0]

    def test_one_click_whole_book_and_page_projection(self):
        self.book = main.create_book(main._BookCreate(title="一本书", whole_book=True))["book"]["book_id"]
        self.add("first", 1, "四物湯", "主治頭痛、發熱。", "當歸白芍")
        self.assertEqual(self.api("generate")[0], 400)
        self.assertEqual(self.request("POST", "/api/pages/first/extract")[0], 409)
        self.add("second", 2, "各二錢川芎一錢", "水煎服", "若腹痛加甘草一錢", "理中湯", "人參三錢")
        with patch.object(main, "review_candidates") as review, patch.object(main, "_extract_page_now") as old:
            status, body = self.api("extract", {"whole_book": True})
            self.assertEqual((status, body["formula_count"]), (200, 2))
            old.assert_not_called()
            review.assert_not_called()
        for pid in ("first", "second"):
            result = self.request("GET", f"/api/pages/{pid}/ocr")[1]
            self.assertEqual((result["tables"], result["triples"]), ([], []))
            self.assertTrue(result["entities"])
            self.assertTrue(all(e["page_id"] == pid and e["line_id"] for e in result["entities"]))
            self.assertIsNone(store.get_page(pid)["formula_extraction"])
        knowledge = self.api("knowledge", method="GET")[1]
        self.assertEqual(knowledge["stats"]["formula_count"], 2)
        self.assertEqual(knowledge["book_generation"]["state"], "up_to_date")
        self.assertIn("剂量", {e["type"] for e in knowledge["entities"]})
        first = next(g["entries"][0] for g in knowledge["formulas"] if g["name"] == "四物湯")
        self.assertEqual(len(first["composition"]), 4)
        self.assertEqual(first["composition"][3]["qualifier"], "若腹痛")
        for row in first["composition"][:2]:
            self.assertEqual(row["source_page_id"], "first")
            evidence = row["dose"]["evidences"][0]
            self.assertEqual((evidence["page_no"], evidence["line_id"]), (2, "L0"))
        self.assertEqual(sum(e["relation"] == "剂量" for e in knowledge["graph"]["links"]), 5)
        self.assertFalse(knowledge["cross_page_hints"])
        self.assertEqual(main.export_book_knowledge(self.book, format="csv").status_code, 200)

    def test_no_jump_across_missing_or_different_volume(self):
        self.add("a", 1, "四物湯", "白芍一錢")
        self.add("b", 3, "甘草二錢", "木香一錢", "水煎服", "理中湯")
        self.add("c", 4, "卷之三", "人參白芍各三錢")
        self.assertEqual(self.api("generate")[0], 200)
        result = json.loads(self.published())
        self.assertFalse(any(t["tail"] in {"甘草", "木香", "人参"} and t["relation"] == "组成"
                             for t in result["triples"]))

    def test_cross_page_closed_recipe_and_fixed_derivation(self):
        self.add("x", 1, "四物湯", "白芍當歸各一錢", "水煎温服")
        self.add("y", 2, "發熱無汗加葱白二寸", "遍身瘙癢加薄荷葉防風各一錢", "理中湯", "人參甘草各二錢", "水煎服", "附子理中湯")
        self.add("z", 3, "卽前方加川附子製一錢半")
        self.api("generate")
        forms = json.loads(self.published())["formulas"]
        self.assertEqual([len(f["rows"]) for f in forms], [5, 2, 1])
        row = forms[2]["rows"][0]
        self.assertEqual((row["role"], row["herb"]["value"], row["dose"]["value"]), ("addition", "川附子", "一錢半"))
        self.assertEqual(row["source_page_no"], 3)
        self.assertEqual(forms[2]["page_no"], 2)

    def test_after_text_change_old_generation_is_not_current(self):
        self.add("a", 1, "四物湯")
        self.add("b", 2, "甘草一錢白芍二錢")
        self.assertEqual(self.api("generate")[0], 200)
        self.confirm_text("b", {0: "甘草三錢白芍二錢"})
        data = self.api("text", method="GET")[1]
        self.assertEqual(data["pages"][1]["lines"][0]["text"], "甘草三錢白芍二錢")
        knowledge = self.api("knowledge", method="GET")[1]
        self.assertEqual(knowledge["book_generation"]["state"], "content_stale")
        self.assertFalse(knowledge["formulas"])
        self.api("generate")
        self.assertEqual(json.loads(self.published())["formulas"][0]["rows"][0]["dose"]["value"], "三錢")

    def test_concurrent_change_cannot_publish_mixed_versions(self):
        self.add("a", 1, "四物湯")
        self.add("b", 2, "甘草一錢白芍二錢")
        self.api("generate")
        saved = self.published()
        original = main._derive_page_structure
        def change(*args, **kw):
            self.confirm_text("b", {0: "甘草三錢白芍二錢"})
            return original(*args, **kw)
        with patch.object(main, "_derive_page_structure", side_effect=change):
            self.assertEqual(self.api("generate")[0], 409)
        self.assertEqual(self.published(), saved)

    def test_reorder_and_deletion_invalidate_whole_result(self):
        self.add("a", 1, "四物湯")
        self.add("b", 2, "甘草一錢白芍二錢")
        self.add("c", 3, "水煎服")
        self.api("generate")
        store.update_book(self.book, page_order=["a", "c", "b"])
        self.assertEqual(main.get_ocr("a")["extraction_state"], "content_stale")
        self.assertFalse(main.get_ocr("b")["entities"])
        self.api("generate")
        store.delete_page("c")
        self.assertEqual(main.get_ocr("b")["extraction_state"], "content_stale")
        self.assertFalse(self.api("knowledge", method="GET")[1]["formulas"])

    def test_confirmed_low_confidence_source_is_trusted_only_for_extraction(self):
        self.add("a", 1, "四物湯")
        bs = page("b", "甘草一錢白芍二錢")
        bs[0].conf = .3
        store.save_ocr_page(OCRResult(page_id="b", blocks=bs, is_demo=False), book_id=self.book, page_no=2)
        self.api("generate")
        self.assertEqual(json.loads(self.published())["formulas"][0]["rows"][0]["herb"]["status"], "待核")
        store.save_collation_review("b", "block", bs[0].block_ref, "confirmed", "", store.content_version("b"), 0)
        self.assertEqual(main.get_ocr("b")["extraction_state"], "content_stale")
        self.api("generate")
        self.assertEqual(json.loads(self.published())["formulas"][0]["rows"][0]["herb"]["value"], "甘草")
        self.assertAlmostEqual(store.get_blocks("b")[0].conf, .3)

    def test_optional_review_and_retry(self):
        self.add("a", 1, "四物湯")
        self.add("b", 2, "甘草一錢白芍二錢")
        calls = []
        async def review(pid):
            calls.append(pid)
            if pid == "a" and len(calls) == 1:
                raise HTTPException(502, "失败")
            return JSONResponse({"vlm_review": {"applied": 1, "pending_manual_review": 2}})
        with patch.object(main, "vlm_connection_status", return_value={"configured": True}), \
                patch.object(main, "vlm_review_page", side_effect=review):
            status, result = self.api("ocr-review", {})
            self.assertEqual((status, result["failed_page_ids"]), (200, ["a"]))
            self.assertEqual(result["pending_manual_review"], 2)
            self.assertEqual(self.api("ocr-review", {"page_ids": ["outside"]})[0], 400)
            self.assertEqual(self.api("ocr-review", {"page_ids": ["a"]})[1]["failed"], [])
        self.assertEqual(calls, ["a", "b", "a"])
        self.assertFalse(book_generation.has_generation(self.book))

    def test_legacy_single_page_data_survives_book_generation(self):
        self.add("a", 1, "四物湯", "甘草一錢白芍二錢")
        self.add("b", 2, "水煎服")
        main._extract_page_now("a")
        old = store.get_page("a")["formula_extraction"]
        self.assertTrue(old["formulas"])
        self.api("generate")
        self.assertEqual(store.get_page("a")["formula_extraction"], old)
        self.assertEqual(main.get_ocr("a")["tables"], [])
        store.move_page("a", book_id="", page_no=0)
        self.assertTrue(main.get_ocr("a")["tables"])
