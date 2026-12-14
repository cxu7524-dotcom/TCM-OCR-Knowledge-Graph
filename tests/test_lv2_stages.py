import unittest

from ocr.layout_v2.schema import Region, stable_id
from ocr.layout_v2.stages import (
    build_halves, build_structure, candidate_crop_index, segment_regions,
    stage8_candidates,
)


class StageAdaptersTest(unittest.TestCase):
    def test_halves_and_mapping(self):
        halves = build_halves("p", 101, 80, {"halves": [[51, 101], [0, 51]]})
        self.assertEqual([h.bbox for h in halves], [[51, 0, 101, 80], [0, 0, 51, 80]])
        right = halves[0]
        self.assertEqual(right.original_size, [101, 80])
        self.assertEqual(right.deskew_size, [50, 80])
        self.assertEqual(right.original_to_half, [[1, 0, -51], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(right.half_to_deskew, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(right.forward, right.original_to_half)
        self.assertEqual(right.inverse, [[1, 0, 51], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(right.padding, [0, 0, 0, 0])
        self.assertEqual(right.angle, 0)
        self.assertEqual(halves, build_halves("p", 101, 80, {"halves": [[51, 101], [0, 51]]}))

    def test_candidates_references_and_unequal_boxes(self):
        record = {"group_id": "g", "main_bbox": [0, 0, 30, 70],
                  "group_bbox": [2, 3, 28, 65], "right_bbox": [15, 5, 28, 60],
                  "left_bbox": [2, 7, 13, 65], "pending_reasons": ["review"]}
        candidates = stage8_candidates("p", {"records": [record]})
        by_role = {r.region_type: r for r in candidates}
        self.assertEqual(set(by_role), {"main", "double", "right", "left"})
        self.assertEqual(by_role["left"].bbox, record["left_bbox"])
        self.assertEqual(by_role["right"].bbox, record["right_bbox"])
        group = by_role["double"]
        self.assertEqual(group.region_id, stable_id("p", "g", "double"))
        self.assertEqual(group.group_id, group.region_id)
        self.assertEqual(group.parent_region_id, by_role["main"].region_id)
        for role in ("right", "left"):
            self.assertEqual(by_role[role].parent_region_id, group.region_id)
            self.assertEqual(by_role[role].group_id, group.region_id)
            self.assertEqual(getattr(group, role + "_id"), by_role[role].region_id)
        for region in candidates:
            self.assertEqual(region.status, "pending")
            self.assertEqual(region.pending_reasons, ["review"])
            self.assertEqual(region.evidence, {"stage8_id": "g", "source": "stage8"})
            self.assertEqual(region.layout_bbox, region.bbox)
            self.assertEqual(region.coordinate_space, {"bbox": "original", "layout_bbox": "original"})
            self.assertIsNone(region.geometry_confidence)
            self.assertIsNone(region.ink_bbox)
            self.assertIsNone(region.crop_bbox)
            self.assertIsNone(region.quad)
        self.assertEqual(candidates, stage8_candidates("p", {"records": [record]}))
        index = candidate_crop_index(candidates)
        self.assertEqual([item["region_type"] for item in index], ["main", "right", "left"])
        for item in index:
            region = by_role[item["region_type"]]
            self.assertEqual(item, {"region_id": region.region_id,
                                    "region_type": region.region_type,
                                    "bbox": region.bbox, "coordinate_space": "original",
                                    "crop_bbox": None, "status": "pending",
                                    "reason": "crop_not_performed"})

    def test_single_track_candidates_are_indexed(self):
        roles = ("single_right", "single_left", "single_unknown")
        candidates = [Region(region_id=role, region_type=role, bbox=[1, 2, 3, 4])
                      for role in roles]
        index = candidate_crop_index(candidates)
        self.assertEqual([item["region_type"] for item in index], list(roles))
        for item, region in zip(index, candidates):
            self.assertEqual(item["region_id"], region.region_id)
            self.assertEqual(item["bbox"], region.bbox)
            self.assertEqual(item["coordinate_space"], "original")
            self.assertIsNone(item["crop_bbox"])
            self.assertEqual(item["status"], "pending")
            self.assertEqual(item["reason"], "crop_not_performed")

    def test_no_main_and_empty_interfaces(self):
        records = [{"group_id": "g", "group_bbox": [0, 0, 8, 10],
                    "right_bbox": [4, 0, 8, 8], "left_bbox": [0, 1, 4, 10]}]
        candidates = stage8_candidates("p", {"records": records})
        self.assertEqual(len(candidates), 3)
        self.assertIsNone(candidates[0].parent_region_id)
        self.assertEqual(build_halves("p", 10, 10, {}), [])
        self.assertEqual(stage8_candidates("p", {}), [])
        self.assertEqual(candidate_crop_index([]), [])
        for result in (segment_regions(), build_structure()):
            self.assertEqual(result["status"], "not_implemented")
            self.assertEqual(result["regions"], [])
            self.assertTrue(result["reason"])


if __name__ == "__main__":
    unittest.main()
