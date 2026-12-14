import copy
import os
import unittest
from unittest.mock import patch

from ocr.layout_v2.compat import adapt_layout, resolve_engine
from ocr.layout_v2.schema import LayoutResult, Region


def region(name, kind, parent=None, status="complete", order=None):
    return Region(region_id=name, region_type=kind, bbox=[1, 2, 10, 20],
                  parent_region_id=parent, status=status, reading_order=order)


class CompatTests(unittest.TestCase):
    def test_five_states_preserve_native_and_missing_readings(self):
        for status in ("not_run", "completed", "partial", "failed", "skipped"):
            with self.subTest(status=status):
                result = LayoutResult(page_id="p", image_sha256="sha", image_width=20,
                    image_height=30, status=status, regions=[region("a", "main")],
                    detections=[{"x": [1]}], audit={"a": [2]})
                before = copy.deepcopy(result.to_dict())
                adapted = adapt_layout(result)
                self.assertEqual(result.to_dict(), before)
                self.assertEqual(adapted["layout"].detail["native"], before)
                self.assertEqual(adapted["blocks"], [])
                self.assertIn("missing_or_invalid_confidence", adapted["layout"].detail["pending"][0]["reasons"])
                self.assertFalse(adapted["layout"].detail["production_ready"])
                adapted["layout"].detail["native"]["audit"]["a"].append(3)
                self.assertEqual(result.to_dict(), before)

    def test_hierarchy_native_order_and_real_readings(self):
        result = LayoutResult(page_id="p", image_sha256="sha", image_width=20,
            image_height=30, status="partial", regions=[region("d", "double"),
                region("r", "right", "d", order=8), region("l", "left", "d", order=2),
                region("u", "unknown"), region("m", "main", status="partial")],
            reading_order=["l", "r"])
        readings = {key: {"text": key, "conf": 0.7} for key in ("d", "r", "l", "u", "m")}
        original = copy.deepcopy(readings)
        adapted = adapt_layout(result, readings)
        blocks = adapted["blocks"]
        self.assertEqual([b.line_id for b in blocks], ["l", "r"])
        self.assertEqual([b.reading_order for b in blocks], [0, 1])
        self.assertEqual([b.parent_block_ref for b in blocks], ["", ""])
        self.assertEqual([b.block_ref for b in blocks], adapted["layout"].block_order)
        self.assertEqual(blocks[0].segments[0]["text"], "l")
        self.assertEqual(blocks[0].conf, 0.7)
        self.assertEqual(blocks[0].bbox, [1, 2, 10, 20])
        self.assertEqual(blocks[0].source_hash, adapt_layout(result, readings)["blocks"][0].source_hash)
        self.assertEqual(readings, original)
        self.assertFalse(adapted["layout"].detail["production_ready"])
        self.assertEqual([p["region_id"] for p in adapted["layout"].detail["pending"]], ["d", "u", "m"])

    def test_missing_text_or_confidence_is_pending(self):
        result = LayoutResult(page_id="p", image_sha256="sha", image_width=20, image_height=30,
            status="completed", regions=[region("a", "main"), region("b", "main"), region("c", "main")])
        adapted = adapt_layout(result, {"a": {"text": "真实"}, "b": {"conf": 0.0},
                                         "c": {"text": "真实", "conf": 0.0}})
        self.assertEqual([b.line_id for b in adapted["blocks"]], ["c"])
        self.assertEqual(adapted["blocks"][0].conf, 0.0)
        self.assertEqual(len(adapted["layout"].detail["pending"]), 2)

    def test_main_group_tracks_five_reading_states(self):
        cases = {
            "normal": {"text": "甘草", "conf": 0.9},
            "empty": {"text": "", "conf": 0.9},
            "low_confidence": {"text": "甘草", "conf": 0.01},
            "typo": {"text": "甘艹", "conf": 0.8},
            "no_reading": None,
        }
        for name, main_reading in cases.items():
            with self.subTest(name=name):
                result = LayoutResult(page_id="p", image_sha256="sha", image_width=20,
                    image_height=30, status="completed", regions=[
                        region("col", "column"), region("m", "main", "col", order=0),
                        region("g", "double", "m"), region("r", "right", "g", order=1),
                        region("l", "left", "g", order=2)], reading_order=["m", "l", "r"])
                for index, item in enumerate(result.regions):
                    item.bbox = [index, 2, index + 10, 20]
                    item.quad = [[index, 2], [index + 10, 2], [index + 10, 20], [index, 20]]
                before = copy.deepcopy(result.to_dict())
                readings = {"l": {"text": "左", "conf": 0.8},
                            "r": {"text": "右", "conf": 0.7}}
                if main_reading is not None:
                    readings["m"] = main_reading
                adapted = adapt_layout(result, readings)
                blocks = adapted["blocks"]
                has_main = name in {"normal", "low_confidence", "typo"}
                self.assertEqual([b.line_id for b in blocks], (["m"] if has_main else []) + ["l", "r"])
                self.assertEqual([b.parent_block_ref for b in blocks[-2:]],
                                 ["p:m" if has_main else ""] * 2)
                if has_main:
                    self.assertEqual(blocks[0].text, main_reading["text"])
                    self.assertEqual(blocks[0].conf, main_reading["conf"])
                else:
                    self.assertIn("m", [item["region_id"] for item in adapted["layout"].detail["pending"]])
                self.assertEqual([c["region_id"] for c in adapted["layout"].cols], ["col"])
                self.assertEqual(result.to_dict(), before)
                self.assertEqual(adapted["layout"].detail["native"], before)
                native_regions = {r["region_id"]: r for r in before["regions"]}
                for block in blocks:
                    self.assertEqual(block.bbox, native_regions[block.line_id]["bbox"])

    def test_invalid_order_and_parent_cycles(self):
        for order in (["a", "a"], ["missing"]):
            with self.subTest(order=order):
                result = LayoutResult(page_id="p", image_sha256="sha", image_width=20,
                    image_height=30, regions=[region("a", "main")], reading_order=order)
                with self.assertRaises(ValueError):
                    adapt_layout(result)
        result = LayoutResult(page_id="p", image_sha256="sha", image_width=20,
            image_height=30, regions=[region("a", "main", order=1), region("b", "main", order=1)])
        with self.assertRaises(ValueError):
            adapt_layout(result)
        for parents in (("a", None), ("b", "a")):
            result = LayoutResult(page_id="p", image_sha256="sha", image_width=20,
                image_height=30, regions=[region("a", "main", parents[0]),
                                          region("b", "double", parents[1])])
            with self.assertRaises(ValueError):
                adapt_layout(result)

    def test_fallback_region_order_and_missing_parent(self):
        result = LayoutResult(page_id="p", image_sha256="sha", image_width=20,
            image_height=30, regions=[region("a", "main", "missing", order=9),
                region("b", "main", order=1), region("c", "main")])
        adapted = adapt_layout(result, {key: {"text": key, "conf": 0.5} for key in "abc"})
        self.assertEqual([b.line_id for b in adapted["blocks"]], ["b", "a", "c"])
        self.assertEqual(adapted["blocks"][1].parent_block_ref, "")
        self.assertEqual(adapted["layout"].detail["native"]["regions"][0]["parent_region_id"], "missing")

    def test_engine_switch(self):
        for value, expected in ((None, "legacy"), ("", "legacy"), ("bad", "legacy"),
                                ("V2", "legacy"), (" v2 ", "legacy"), ("legacy", "legacy"), ("shadow", "shadow"), ("v2", "v2")):
            with self.subTest(value=value), patch.dict(os.environ, {}, clear=True):
                if value is not None:
                    os.environ["TCM_OCR_LAYOUT_ENGINE"] = value
                self.assertEqual(resolve_engine(), expected)


if __name__ == "__main__":
    unittest.main()
