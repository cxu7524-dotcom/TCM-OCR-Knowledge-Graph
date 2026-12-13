import unittest

import numpy as np

from app.schemas import Block
from ocr.character_count import estimate_glyph_count
from ocr.character_coverage import inspect_character_regions
from ocr.character_regions import text_chars


class CharacterCountTests(unittest.TestCase):
    def test_disconnected_components_are_not_counted_as_independent_letters(self):
        image=np.full((150,70),240,np.uint8)
        for i in (10,83):
            image[i:i+21,16:51]=30
            image[i+28:i+50,10:58]=25
        r=estimate_glyph_count(image)
        self.assertEqual(r["estimated_count"],2)
        self.assertGreater(r["evidence"]["component_count"],r["estimated_count"])

    def test_single_horizontal_stroke_and_long_blank_are_not_extra_glyphs(self):
        image=np.full((230,70),245,np.uint8)
        image[14:20,11:57]=35
        image[171:220,10:57]=32
        r=estimate_glyph_count(image)
        self.assertEqual(r["estimated_count"],2)
        self.assertLess(r["boxes"][0][3],26)
        self.assertGreater(r["boxes"][1][1],165)

    def test_ruling_and_weak_or_blank_evidence_abstain(self):
        image=np.full((160,70),238,np.uint8)
        image[:,2:5]=15
        self.assertIsNone(estimate_glyph_count(image))
        image[:]=225
        image[10:79,12:50]=213
        self.assertIsNone(estimate_glyph_count(image))

    def test_count_is_independent_of_ocr_text_length_and_counts_unicode(self):
        image=np.full((145,68),240,np.uint8)
        image[12:61,12:54]=30
        image[78:129,12:54]=30
        rows=[]
        for t in ["甲","𠮷 ９，克"]:
            r=inspect_character_regions(image,[Block(bbox=[0,0,68,145],text=t)],"vertical-rtl",count=True)["regions"][0]
            rows.append(r)
        self.assertEqual([r["estimated_count"] for r in rows],[2,2])
        self.assertEqual(rows[0]["status"],"missing_risk")
        self.assertEqual(text_chars("𠮷 ９，克"),[(0,"𠮷"),(2,"９"),(4,"克")])

    def test_touching_ink_does_not_create_a_fabricated_certain_boundary(self):
        image=np.full((140,70),245,np.uint8)
        image[20:60,13:58]=25
        image[74:126,13:58]=25
        image[57:78,33:37]=25
        r=estimate_glyph_count(image)
        self.assertLessEqual(r["expected_count_min"],2)
        self.assertGreaterEqual(r["expected_count_max"],2)
