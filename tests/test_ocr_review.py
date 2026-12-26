"""H1 review decisions use an isolated page store and a synthetic scan."""
from pathlib import Path
from unittest.mock import patch

from app import collation, main, store
from app.schemas import OCRResult
from tests.test_collation import IsolatedStoreCase
from tests.test_column_alignment import fixture


class OcrReviewTests(IsolatedStoreCase):
    def setUp(self):
        super().setUp()
        page, image = fixture()
        scan = Path(self.temp.name) / "uploads" / "test.png"
        scan.write_bytes(image)
        page["image_path"] = str(scan)
        page["layout"]["page_id"] = page["page_id"]
        detail = page["layout"]["detail"]
        # Duplicate geometry yields a mixture of ambiguous matches and unassigned ink.
        boxes = detail["raw_regions"][0]["column_boxes_deskew"]
        boxes.insert(1, boxes[1])
        detail["raw_regions"].append(dict(region_id="header", side="right", region_type="top_margin",
                                          parsed_text="經", source_bbox=[0, 0, 83, 20], evidence_state="pending"))
        detail["top_margin_pending"] = "經"
        self.page = OCRResult.from_dict(page)
        store.save_ocr_page(self.page)
        self.path = "/api/pages/test/ocr"
        self.before = main.get_ocr("test")

    def decide(self, item, status, **extra):
        return self.request("PUT", self.path + "/review", {
            "key": item["key"], "status": status, "expected_revision": item["revision"],
            "base_version": self.before["content_version"], **extra,
        })

    def test_confirm_column_restore_and_ignore_historical_pending_margin(self):
        items = self.before["ocr_review_items"]
        self.assertFalse([i for i in items if i["source"] != "columns"])
        self.assertEqual(self.before["page"]["layout"]["detail"]["top_margin_pending"], "經")
        target = next(i for i in items if i["can_locate"])
        status, decision = self.decide(target, "confirmed")
        self.assertEqual(status, 200)
        after = main.get_ocr("test")
        self.assertEqual(after["page"]["layout"], self.before["page"]["layout"])
        self.assertEqual(after["blocks"], self.before["blocks"])
        self.assertEqual(after["content_version"], self.before["content_version"])
        rows = after["column_alignment"]["columns"]
        self.assertEqual(rows[target["index"]], decision["column"])
        self.assertEqual(rows[target["index"]]["location_level"], "column")
        self.assertFalse(rows[target["index"]]["review_required"])
        self.assertEqual(after["column_alignment"]["review_count"],
                         self.before["column_alignment"]["review_count"] - 1)
        statuses = {item["key"]: item for item in after["ocr_review_items"]}
        self.assertEqual(self.decide(statuses[target["key"]], "pending")[0], 200)
        restored = main.get_ocr("test")
        self.assertTrue(all(i["status"] == "pending" for i in restored["ocr_review_items"]))
        self.assertEqual(restored["column_alignment"]["columns"], self.before["column_alignment"]["columns"])

    def test_unassigned_ink_and_dismissed_matches_never_gain_precision(self):
        items = self.before["ocr_review_items"]
        ink = next(i for i in items if i["source"] == "columns" and not i["can_locate"])
        target = next(i for i in items if i["can_locate"])
        self.assertEqual(self.decide(ink, "confirmed")[0], 200)
        self.assertEqual(self.decide(target, "dismissed")[0], 200)
        after = main.get_ocr("test")["column_alignment"]
        for item in (ink, target):
            self.assertNotEqual(after["columns"][item["index"]]["location_level"], "column")
        self.assertEqual(after["review_count"], self.before["column_alignment"]["review_count"] - 2)

    def test_decisions_follow_evidence_not_offsets(self):
        first, second = [i for i in self.before["ocr_review_items"] if i["can_locate"]][:2]
        self.assertEqual(self.decide(first, "confirmed")[0], 200)
        self.assertEqual(self.decide(second, "dismissed")[0], 200)
        block = self.page.blocks[0]
        self.page.blocks, changes = collation.apply_changes(
            [block], [dict(block_ref=block.block_ref, after="新增字" + block.text)])
        store.save_collation_text("test", self.page, {"base_version": 1, "changes": changes})
        after = main.get_ocr("test")
        items = {i["index"]: i for i in after["ocr_review_items"] if i["source"] == "columns"}
        self.assertNotEqual(items[first["index"]]["key"], first["key"])
        self.assertEqual(items[first["index"]]["status"], "pending")
        self.assertEqual(items[second["index"]]["key"], second["key"])
        self.assertEqual(items[second["index"]]["status"], "dismissed")
        self.assertEqual(self.decide(first, "dismissed", base_version=2)[0], 409)

    def test_pending_body_without_image_preserves_barrier_and_text(self):
        detail = self.page.layout.detail
        detail["raw_regions"].append(dict(region_id="left-body", side="left", region_type="body",
                                          parsed_text="候選", review_required=True))
        detail["body_barriers"] = [2]
        store.save_ocr_page(self.page)
        with patch.object(main, "_page_image_file", return_value=None):
            view = main.get_ocr("test")
            target = next(i for i in view["ocr_review_items"] if i["source"] == "raw_regions" and i["index"] == 2)
            self.assertEqual(self.decide(target, "confirmed")[0], 200)
            after = main.get_ocr("test")
        self.assertEqual(view["blocks"], after["blocks"])
        self.assertEqual(after["page"]["layout"]["detail"]["body_barriers"], [2])
        self.assertEqual(after["page"]["layout"]["detail"]["raw_regions"][2]["parsed_text"], "候選")
        self.assertEqual(next(i for i in after["ocr_review_items"] if i["key"] == target["key"])["status"], "confirmed")

    def test_stale_and_invalid_decisions(self):
        target = self.before["ocr_review_items"][0]
        self.assertEqual(self.decide(target, "invalid")[0], 400)
        self.assertEqual(self.decide(target, "confirmed", key="a" * 64)[0], 409)
        self.assertEqual(self.decide(target, "confirmed", base_version=2)[0], 409)
        self.assertEqual(self.decide(target, "dismissed")[0], 200)
        self.assertEqual(self.decide(target, "confirmed")[0], 409)
        self.assertEqual(store.get_collation_reviews("test")["ocr"][target["key"]]["status"], "dismissed")
