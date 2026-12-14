import json
import unittest

import cv2
import numpy as np

from ocr.layout_v2.ink import build_mask


class InkTest(unittest.TestCase):
    def test_blank_and_empty(self):
        for color in ((255, 255, 255), (170, 210, 235)):
            image = np.full((120, 100, 3), color, np.uint8)
            for frame in ([0, 0, 100, 120], None, [20, 20, 20, 30]):
                mask, evidence = build_mask(image, frame, [], [])
                self.assertEqual(mask.shape, (120, 100))
                self.assertEqual(mask.dtype, np.uint8)
                self.assertEqual(mask.sum(), 0)
                json.dumps(evidence, allow_nan=False)

    def test_faint_strokes_and_diffuse_stain(self):
        image = np.full((200, 160, 3), 230, np.uint8)
        cv2.circle(image, (80, 100), 45, (215, 215, 215), -1)
        cv2.line(image, (20, 50), (36, 50), (200, 200, 200), 2)
        mask, _ = build_mask(image, [0, 0, 160, 200], [], [])
        self.assertGreater(mask[49:52, 20:37].sum(), 10)
        self.assertLess(mask[60:140, 40:120].sum(), 100)

    def test_rules_and_crossing(self):
        for factor in (1, 2):
            image = np.full((200*factor, 120*factor, 3), 255, np.uint8)
            cv2.line(image, (10*factor, 2*factor), (110*factor, 2*factor), (0, 0, 0), 1)
            cv2.line(image, (60*factor, 10*factor), (60*factor, 190*factor), (0, 0, 0), 1)
            cv2.line(image, (54*factor, 90*factor), (66*factor, 90*factor), (0, 0, 0), 1)
            rule = {'x': 60*factor, 'y0': 10*factor, 'y1': 191*factor, 'slope': 0}
            mask, ev = build_mask(image, [0, 0, 120*factor, 200*factor], [rule], [])
            self.assertEqual(mask[40*factor, 60*factor], 0)
            self.assertEqual(mask[90*factor, 60*factor], 1)
            self.assertEqual(mask[10*factor, 60*factor], 1)
            self.assertEqual(mask[2*factor, 30*factor], 0)
            self.assertTrue(ev['removed_lines'])

    def test_false_line_and_broken_frame(self):
        image = np.full((160, 100, 3), 255, np.uint8)
        cv2.line(image, (50, 50), (50, 57), (0, 0, 0), 1)
        cv2.line(image, (47, 53), (53, 53), (0, 0, 0), 1)
        cv2.line(image, (5, 2), (30, 2), (0, 0, 0), 1)
        rule = {'x': 50, 'y0': 0, 'y1': 160}
        mask, ev = build_mask(image, [0, 0, 100, 160], [rule], [])
        self.assertEqual(mask[53, 50], 1)
        self.assertEqual(mask[50, 50], 1)
        self.assertEqual(mask[2, 10], 1)
        self.assertTrue(ev['suspect_lines'])


if __name__ == '__main__':
    unittest.main()
