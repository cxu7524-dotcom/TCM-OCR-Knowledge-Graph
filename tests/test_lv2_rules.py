import unittest

import cv2
import numpy as np

from ocr.layout_v2.rules import find_rules


class RulesTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((800, 600, 3), 245, np.uint8)
        self.frame = (50.5, 50.0, 550.0, 750.0)

    def line(self, x, slope=0, color=80, y0=55, y1=745, thickness=1):
        cv2.line(self.image, (round(x + slope * (y0 - 400)), y0),
                 (round(x + slope * (y1 - 400)), y1), (color,) * 3, thickness)

    def test_slanted_faint_broken_and_double(self):
        self.line(130, .018, 218)
        for a in range(55, 745, 100):
            self.line(260, -.012, 120, a, min(a + 75, 745))
        self.line(400, .006, 100)
        self.line(405, .006, 100)
        rules = find_rules(self.image, self.frame)
        self.assertEqual(len(rules), 3, rules)
        for rule, x in zip(rules, (130, 260, 402.5)):
            self.assertAlmostEqual(rule['x'], x, delta=4)
            self.assertGreater(rule['strength'], .4)
            self.assertLessEqual(rule['strength'], 1)
            self.assertLessEqual(rule['y0'], 80)
            self.assertGreaterEqual(rule['y1'], 700)
        self.assertAlmostEqual(rules[0]['slope'], .018, delta=.008)
        self.assertAlmostEqual(rules[1]['slope'], -.012, delta=.008)

    def test_text_strokes_and_blank(self):
        self.assertEqual(find_rules(self.image, self.frame), [])
        for y in range(70, 700, 65):
            cv2.line(self.image, (180, y), (180, y + 28), (20,)*3, 2)
            cv2.line(self.image, (170, y + 10), (200, y + 10), (20,)*3, 2)
        self.assertEqual(find_rules(self.image, self.frame), [])

    def test_dense_text_and_sparse_broken_rule(self):
        # Repeated character-like strokes populate several columns and bands.
        for x in (105, 165, 225, 345, 405, 465):
            for y in range(65, 725, 52):
                cv2.line(self.image, (x, y), (x, y + 25), (35,) * 3, 2)
                cv2.line(self.image, (x - 12, y + 8), (x + 12, y + 8), (35,) * 3, 2)
                cv2.line(self.image, (x - 8, y + 21), (x + 9, y + 21), (35,) * 3, 1)
        self.line(300, .01, 90)
        # Only three observed fragments: this is a weak, not extrapolated, rule.
        for y in (80, 330, 610):
            self.line(515, 0, 215, y, y + 46)
        rules = find_rules(self.image, self.frame)
        self.assertEqual(len(rules), 2, rules)
        self.assertAlmostEqual(rules[0]['x'], 300, delta=4)
        self.assertAlmostEqual(rules[1]['x'], 515, delta=4)
        self.assertGreater(rules[0]['strength'], .8)
        self.assertGreater(rules[1]['strength'], .15)
        self.assertLess(rules[1]['strength'], .3)
        self.assertGreaterEqual(rules[1]['y0'], 75)
        self.assertLessEqual(rules[1]['y1'], 660)

    def test_faint_broken_double_track(self):
        for x in (280, 285):
            for y in (90, 220, 355, 490, 625):
                self.line(x, .006, 216, y, y + 55)
        rules = find_rules(self.image, self.frame)
        self.assertEqual(len(rules), 1, rules)
        self.assertAlmostEqual(rules[0]['x'], 282.5, delta=4)
        self.assertGreater(rules[0]['strength'], .25)
        self.assertLess(rules[0]['strength'], .6)

    def test_short_strokes_alone_do_not_form_rules(self):
        for x in range(90, 510, 20):
            for y in range(65, 725, 48):
                cv2.line(self.image, (x, y), (x, y + 24), (30,) * 3, 1)
                cv2.line(self.image, (x - 5, y + 12), (x + 5, y + 12), (30,) * 3, 1)
        self.assertEqual(find_rules(self.image, self.frame), [])

    def test_search_margin_and_invalid_frame(self):
        self.line(45)
        rules = find_rules(self.image, self.frame)
        self.assertEqual(len(rules), 1)
        self.assertAlmostEqual(rules[0]['x'], 45, delta=2)
        self.assertEqual(find_rules(self.image, (1, 2, 1, 3)), [])


if __name__ == '__main__':
    unittest.main()
