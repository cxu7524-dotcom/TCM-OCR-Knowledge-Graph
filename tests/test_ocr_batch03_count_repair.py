"""05-B synthetic replay: generic defects, no real sample IDs in production."""
import unittest

import cv2
import numpy as np

from ocr.character_count import estimate_glyph_count


class RepairGlyphCountTests(unittest.TestCase):
    def test_thin_parallel_parts_of_one_short_mark_are_not_three_glyphs(self):
        a=np.full((74,22),235,np.uint8)
        cv2.rectangle(a,(3,5),(16,26),55,2)
        for y,w in [(41,13),(49,10),(57,17)]:
            cv2.line(a,(2,y),(2+w,y),40,1)
        r=estimate_glyph_count(a,small=True)
        self.assertEqual(r["estimated_count"],2)
        self.assertLessEqual(r["expected_count_min"],2)

    def test_weak_terminal_mark_on_wide_line_is_retained(self):
        a=np.full((58,24),182,np.uint8)
        cv2.line(a,(4,6),(21,6),150,1)
        cv2.rectangle(a,(4,24),(21,54),72,3)
        r=estimate_glyph_count(a,small=True)
        self.assertEqual(r["estimated_count"],2)

    def test_two_short_glyph_sides_share_valley_not_single_character(self):
        a=np.full((71,44),246,np.uint8)
        cv2.rectangle(a,(9,7),(29,28),72,2)
        cv2.rectangle(a,(11,37),(30,58),72,2)
        cv2.line(a,(18,27),(18,39),95,2)
        cv2.line(a,(14,15),(25,20),64,1)
        cv2.line(a,(15,46),(25,48),64,1)
        r=estimate_glyph_count(a)
        self.assertEqual(r["estimated_count"],2)
