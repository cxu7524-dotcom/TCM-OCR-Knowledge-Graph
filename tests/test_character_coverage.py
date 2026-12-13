import unittest
from types import SimpleNamespace
import numpy as np
from ocr.character_coverage import estimate_vertical_glyphs, inspect_page_segments


class CharacterCoverageTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((162,70,3),245,np.uint8)
        for y in (10,90):
            self.image[y:y+53,15:29] = 25
            self.image[y:y+53,35:55] = 25
        self.segment = {"bbox":[0,0,70,162],"text":"甲","conf":.99,"seg_type":"dual_right"}
        self.block = SimpleNamespace(segments=[self.segment],text="甲")

    def test_high_confidence_short_read_is_flagged(self):
        self.assertEqual(inspect_page_segments(self.image,[self.block]),(1,0))
        d = self.segment["character_coverage"]
        self.assertEqual(d["expected_count_min"],2)
        self.assertEqual(d["recognized_char_count"],1)
        self.assertFalse(d["adopted"])

    def test_two_components_per_glyph_do_not_double_count(self):
        self.assertEqual(estimate_vertical_glyphs(self.image)["estimated_count"],2)

    def test_empty_and_a_vertical_ruling_abstain(self):
        self.image[:] = 255
        self.image[:,28:32] = 0
        self.assertIsNone(estimate_vertical_glyphs(self.image))

    def test_blank_and_already_complete_do_not_trigger(self):
        self.segment["text"] = "甲乙"
        self.assertEqual(inspect_page_segments(self.image,[self.block]),(0,0))
        self.assertNotIn("character_coverage",self.segment)

    def test_conflicting_or_same_model_results_never_change_text(self):
        reads = iter([("甲乙",.90),("甲丙",.99),("甲乙",.88)])
        self.assertEqual(inspect_page_segments(self.image,[self.block],reread=True,
                            recognize=lambda _: next(reads)),(1,3))
        d = self.segment["character_coverage"]
        self.assertEqual(len(d["candidates"]),2)
        self.assertEqual(d["candidates"][0]["independent_model_votes"],1)
        self.assertEqual(self.block.text,self.segment["text"])

    def test_budget_enforced(self):
        self.assertEqual(inspect_page_segments(self.image,[self.block],reread=True,
                           max_calls=1,recognize=lambda _: ("甲乙",.93)),(1,1))
