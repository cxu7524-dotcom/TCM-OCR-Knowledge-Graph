import unittest

from ocr.layout_v2.schema import HalfPage, LayoutResult, Region, REGION_TYPES, stable_id


class SchemaTests(unittest.TestCase):
    def test_round_trip(self):
        matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        half = HalfPage("h1", "t1", [0.0, 0.0, 50.0, 100.0],
                        [100.0, 100.0], [50.0, 100.0], matrix, matrix,
                        matrix, matrix, angle=1.5, translation=[1.0, 2.0],
                        padding=[0.0, 1.0, 0.0, 1.0])
        region = Region("r1", "double", [1.0, 2.0, 20.0, 30.0],
                        quad=[[1.0, 2.0], [20.0, 2.0], [20.0, 30.0], [1.0, 30.0]],
                        deskew_bbox=[1.0, 2.0, 20.0, 30.0],
                        ink_bbox=[2.0, 3.0, 19.0, 29.0],
                        layout_bbox=[1.0, 2.0, 20.0, 30.0],
                        crop_bbox=[0.0, 1.0, 21.0, 31.0],
                        coordinate_space={"bbox": "original", "deskew_bbox": "deskew"},
                        transform_id="t1", half_page_id="h1", physical_column_id="c1",
                        parent_region_id="c1", group_id="g1", right_id="r2", left_id="r3",
                        reading_order=0, evidence={"score": 0.8}, geometry_confidence=0.9,
                        pending_reasons=["review"], text="")
        page = LayoutResult("p1", "abc", 100, 100, engine_version="v2",
                            config={"threshold": 0.5}, halves=[half],
                            detections=[{"bbox": [1.0, 2.0, 3.0, 4.0]}],
                            stage8={"enabled": True}, candidates=[region], regions=[region],
                            reading_order=["r1"], issues=["review"],
                            crop_index=[{"region_id": "r1"}], audit={"count": 1})
        for restored in (LayoutResult.from_dict(page.to_dict()),
                         LayoutResult.from_json(page.to_json())):
            self.assertEqual(restored, page)
            self.assertIsInstance(restored.halves[0], HalfPage)
            self.assertIsInstance(restored.regions[0], Region)
            self.assertEqual(restored.regions[0].text, "")
        self.assertEqual(Region.from_json(region.to_json()), region)
        self.assertEqual(HalfPage.from_json(half.to_json()), half)
        self.assertEqual(len(REGION_TYPES), 10)

    def test_defaults_do_not_infer_geometry(self):
        region = Region("r", "column", [1.0, 2.0, 3.0, 4.0])
        self.assertIsNone(region.ink_bbox)
        self.assertIsNone(region.crop_bbox)
        self.assertIsNone(region.text)
        self.assertIsNone(LayoutResult("p", "hash", 1, 1).regions or None)

    def test_stable_id(self):
        self.assertEqual(stable_id("页", {"b": 2, "a": 1}),
                         stable_id("页", {"a": 1, "b": 2}))
        self.assertNotEqual(stable_id("a|b", "c"), stable_id("a", "b|c"))
        self.assertNotEqual(stable_id(1), stable_id("1"))

    def test_nonfinite_rejected(self):
        page = LayoutResult("p", "hash", 1, 1, audit={"nested": [float("nan")]})
        for action in (page.to_dict, page.to_json,
                       lambda: LayoutResult.from_dict({"page_id": "p", "image_sha256": "h",
                                                       "image_width": 1, "image_height": 1,
                                                       "audit": {"x": float("inf")}}),
                       lambda: LayoutResult.from_json('{"audit": {"x": NaN}}'),
                       lambda: stable_id(float("nan"))):
            with self.assertRaises(ValueError):
                action()


if __name__ == "__main__":
    unittest.main()
