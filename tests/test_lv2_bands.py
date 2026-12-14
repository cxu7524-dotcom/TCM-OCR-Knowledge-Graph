import json
import unittest

import numpy as np

from ocr.layout_v2.bands import classify_bands


class BandsTest(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((400, 100), np.uint8)
        self.column = [20, 10, 60, 390]

    def rect(self, x, y, w, h):
        self.mask[y:y+h, x:x+w] = 1

    def large(self, y):
        self.rect(23, y, 34, 30)

    def dual(self, y, n=3):
        for i in range(n):
            self.rect(23, y+i*17, 12, 12)
            self.rect(45, y+i*17, 12, 12)

    def classify(self, groups=None, detections=None):
        bands = classify_bands(self.mask, self.column, groups or [], detections or [])
        self.assertEqual(bands[0]['y0'], self.column[1])
        self.assertEqual(bands[-1]['y1'], self.column[3])
        for a, b in zip(bands, bands[1:]):
            self.assertEqual(a['y1'], b['y0'])
        self.assertTrue(all(b['y1'] > b['y0'] for b in bands))
        json.dumps(bands, allow_nan=False)
        return bands

    def test_empty(self):
        self.assertEqual([b['state'] for b in self.classify()], ['GAP'])

    def test_alternating_and_overlapping_groups(self):
        self.large(20)
        self.dual(65)
        self.large(135)
        self.dual(180)
        group = {'group_bbox': [20, 65, 60, 111]}
        duplicate = {'group_bbox': [20, 64, 60, 112]}
        bands = self.classify([group, duplicate, {'group_bbox': [20, 20, 60, 50]}])
        states = [b['state'] for b in bands if b['state'] != 'GAP']
        self.assertEqual(states, ['LARGE', 'SMALL', 'LARGE', 'SMALL'])
        self.assertIn(group, [b['seed'] for b in bands])
        self.assertEqual(bands, self.classify([group, duplicate, {'group_bbox': [20, 20, 60, 50]}]))

    def test_short_pair_and_unequal_tail(self):
        self.dual(40, 1)
        group = {'group_bbox': [20, 39, 60, 53]}
        bands = self.classify([group])
        self.assertTrue(any(b['state'] == 'SMALL' and b['seed'] == group for b in bands))
        self.dual(100, 3)
        self.rect(45, 151, 12, 12)
        self.rect(45, 168, 12, 12)
        bands = self.classify()
        self.assertTrue(any(b['state'] == 'SMALL' and b['y0'] <= 100 and b['y1'] >= 180 for b in bands))

    def test_group_cannot_force_large(self):
        self.large(30)
        group = {'group_bbox': [20, 25, 60, 65]}
        self.assertFalse(any(b['state'] == 'SMALL' for b in self.classify([group])))

    def test_separated_large_parts(self):
        self.rect(23, 40, 12, 30)
        self.rect(45, 40, 12, 30)
        self.assertFalse(any(b['state'] == 'SMALL' for b in self.classify([{'group_bbox': [20, 40, 60, 70]}])))

    def test_single_track(self):
        for y in (100, 117, 134, 151):
            self.rect(45, y, 12, 12)
        bands = self.classify()
        self.assertTrue(any(b['state'] == 'SMALL' and b['hint'] == 'single_right' for b in bands))

    def test_dual_without_seed_and_single_interjection(self):
        self.large(20)
        for y in (60, 77, 94):
            self.rect(23, y, 12, 12)
        self.large(125)
        self.dual(175, 3)
        bands = self.classify()
        self.assertEqual([b['state'] for b in bands if b['state'] != 'GAP'],
                         ['LARGE', 'SMALL', 'LARGE', 'SMALL'])
        self.assertTrue(any(b['hint'] == 'single_left' for b in bands))
        self.assertTrue(any(b['hint'] == 'dual' for b in bands))

    def test_overlong_seed_and_native_json(self):
        self.dual(40, 2)
        self.rect(23, 90, 12, 30)
        self.rect(45, 90, 12, 30)
        group = {'group_bbox': [20, 40, 60, 120], 'id': np.int64(2)}
        bands = self.classify([group])
        self.assertTrue(any(b['state'] == 'LARGE' and b['y0'] <= 90 < b['y1'] for b in bands))
        self.assertTrue(any(b['state'] == 'GAP' and b['y0'] >= 69 and b['y1'] <= 90 for b in bands))
        self.assertTrue(any(b['seed'] and b['seed']['id'] == 2 for b in bands))

    def test_detection_requires_ink_and_cross_seam_large(self):
        detections = [{'box': [23, 40, 35, 52], 'class_name': 'x'},
                      {'box': [45, 40, 57, 52], 'class_name': 'x'}]
        self.assertEqual([b['state'] for b in self.classify(detections=detections)], ['GAP'])
        self.dual(20, 2)
        self.large(55)
        self.dual(90, 2)
        groups = [{'group_bbox': [20, 20, 60, 49]},
                  {'group_bbox': [20, 90, 60, 119]}]
        bands = self.classify(groups)
        self.assertTrue(any(b['state'] == 'LARGE' and b['y0'] <= 55 and b['y1'] >= 85 for b in bands))
        self.assertEqual(sum(b['state'] == 'SMALL' for b in bands), 2)

    def test_scale_and_offset(self):
        self.dual(50, 3)
        base = classify_bands(self.mask, self.column, [], [])
        scaled = np.repeat(np.repeat(self.mask, 2, axis=0), 2, axis=1)
        other = classify_bands(scaled, [2*v for v in self.column], [], [])
        self.assertEqual([b['state'] for b in base], [b['state'] for b in other])
        self.assertEqual([(b['y0']*2, b['y1']*2) for b in base], [(b['y0'], b['y1']) for b in other])

    def test_fragmented_large_between_long_stage8_anchors(self):
        self.mask = np.zeros((850, 100), np.uint8)
        self.column = [20, 10, 70, 840]
        for start in (30, 390):
            for y in range(start, start + 240, 20):
                self.rect(24, y, 13, 14)
                self.rect(52, y, 13, 14)
        for base in (290, 330):
            for dy in (0, 9, 18, 27):
                for x in (24, 34, 44, 54):
                    self.rect(x, base + dy, 6, 5)
        groups = [
            {'group_bbox': [23, 30, 66, 264], 'main_bbox': [20, 20, 70, 650],
             'left_bbox': [23, 30, 38, 264], 'right_bbox': [51, 30, 66, 264]},
            {'group_bbox': [23, 390, 66, 624], 'main_bbox': [20, 20, 70, 650],
             'left_bbox': [23, 390, 38, 624], 'right_bbox': [51, 390, 66, 624]},
        ]
        bands = self.classify(groups)
        for y in (290, 330):
            self.assertEqual(next(b['state'] for b in bands if b['y0'] <= y < b['y1']), 'LARGE')
        for y, group in ((40, groups[0]), (400, groups[1])):
            band = next(b for b in bands if b['y0'] <= y < b['y1'])
            self.assertEqual((band['state'], band['seed']), ('SMALL', group))

    def test_fragmented_single_main_line_is_not_small(self):
        for base in (40, 85, 130):
            for dy in (0, 8, 16, 24):
                for x in (23, 31, 39, 47, 55):
                    self.rect(x, base + dy, 4, 5)
        self.assertFalse(any(b['state'] == 'SMALL' for b in self.classify()))

    def test_short_narrow_stage8_group_under_broad_main(self):
        self.mask = np.zeros((400, 100), np.uint8)
        self.column = [20, 10, 70, 390]
        self.rect(29, 100, 12, 26)
        self.rect(48, 100, 12, 26)
        group = {'group_bbox': [28, 100, 60, 126], 'main_bbox': [20, 50, 70, 200],
                 'left_bbox': [28, 100, 41, 126], 'right_bbox': [47, 100, 60, 126]}
        self.assertTrue(any(b['state'] == 'SMALL' and b['seed'] == group for b in self.classify([group])))

    def test_stage8_short_one_track_and_single_glyph_crossing(self):
        self.mask = np.zeros((400, 100), np.uint8)
        self.column = [20, 10, 70, 390]
        for y in (40, 60, 80, 100):
            self.rect(25, y, 12, 14)
        self.rect(52, 40, 12, 14)
        group = {'group_bbox': [24, 40, 65, 114], 'main_bbox': [20, 10, 70, 200],
                 'left_bbox': [24, 40, 38, 114], 'right_bbox': [51, 40, 65, 54]}
        bands = self.classify([group])
        self.assertTrue(any(b['state'] == 'SMALL' and b['seed'] == group and b['y1'] >= 114 for b in bands))
        self.mask[:] = 0
        self.rect(25, 200, 39, 25)
        short = {'group_bbox': [24, 200, 65, 225],
                 'left_bbox': [24, 200, 38, 225], 'right_bbox': [51, 200, 65, 225]}
        self.assertFalse(any(b['state'] == 'SMALL' for b in self.classify([short])))

    def test_dense_touching_large_and_overlapping_overflow_tracks(self):
        self.column = [20, 10, 68, 390]
        self.rect(22, 30, 44, 30)
        for y in range(60, 180, 15):
            self.rect(22, y, 17, 15)
            self.rect(49, y, 17, 15)
        self.rect(22, 180, 44, 30)
        group = {'group_bbox': [12, 60, 76, 180],
                 'left_bbox': [12, 60, 46, 180],
                 'right_bbox': [43, 60, 76, 180]}
        bands = self.classify([group])
        for y, expected in ((45, 'LARGE'), (90, 'SMALL'), (195, 'LARGE')):
            self.assertEqual(next(b['state'] for b in bands if b['y0'] <= y < b['y1']), expected)
        band = next(b for b in bands if b['seed'] == group)
        self.assertEqual(band['hint'], 'dual')
        self.assertTrue(band['evidence']['trusted_seed'])
        self.assertLessEqual(band['y0'], 62)
        self.assertGreaterEqual(band['y1'], 178)

    def test_multiple_dense_seed_groups_below_large(self):
        self.column = [20, 10, 68, 390]
        self.rect(22, 30, 44, 30)
        groups = []
        for start in (60, 180):
            for y in range(start, start + 75, 15):
                self.rect(23, y, 15, 15)
                self.rect(50, y, 15, 15)
            groups.append({'group_bbox': [20, start, 68, start + 75],
                           'left_bbox': [21, start, 40, start + 75],
                           'right_bbox': [48, start, 67, start + 75]})
        self.rect(22, 135, 44, 45)
        bands = self.classify(groups)
        self.assertEqual(next(b['state'] for b in bands if b['y0'] <= 150 < b['y1']), 'LARGE')
        for group in groups:
            self.assertTrue(any(b['seed'] == group and b['hint'] == 'dual' for b in bands))

    def test_dense_unequal_seed_keeps_dual_hint(self):
        self.column = [20, 10, 68, 390]
        self.rect(23, 60, 15, 120)
        self.rect(50, 60, 15, 12)
        group = {'group_bbox': [20, 60, 68, 180],
                 'left_bbox': [22, 60, 39, 180],
                 'right_bbox': [49, 60, 66, 72]}
        band = next(b for b in self.classify([group]) if b['seed'] == group)
        self.assertEqual(band['hint'], 'dual')
        self.assertGreaterEqual(band['y1'], 180)

    def test_wide_pseudo_seed_and_fragmented_large_remain_large(self):
        self.column = [20, 10, 68, 390]
        for base in (40, 88, 136):
            for dy in (0, 8, 16, 24, 32):
                for x in (22, 31, 40, 49, 58):
                    self.rect(x, base + dy, 5, 5)
        group = {'group_bbox': [20, 40, 68, 173],
                 'left_bbox': [20, 40, 60, 173],
                 'right_bbox': [28, 40, 68, 173]}
        self.assertFalse(any(b['state'] == 'SMALL' for b in self.classify([group])))

    def test_continuous_shifted_pair_below_large_with_weak_seed(self):
        self.mask = np.zeros((500, 160), np.uint8)
        self.column = [20, 10, 120, 490]
        self.rect(25, 20, 90, 90)
        self.rect(25, 110, 23, 250)
        self.rect(70, 110, 23, 250)
        detections = [{'box': [20, 110, 75, 360], 'class_name': 'line_main'},
                      {'box': [60, 110, 115, 360], 'class_name': 'line_main'},
                      {'box': [0, 10, 150, 400], 'class_name': 'line_main'}]
        weak = {'group_bbox': [20, 190, 120, 230]}
        bands = self.classify([weak], detections)
        self.assertEqual(next(b['state'] for b in bands if b['y0'] <= 50 < b['y1']), 'LARGE')
        band = next(b for b in bands if b['y0'] <= 200 < b['y1'])
        self.assertEqual((band['state'], band['hint']), ('SMALL', 'dual'))
        self.assertTrue(band['evidence']['local_windows'])
        self.assertGreaterEqual(band['y1'], 350)

    def test_single_note_and_broken_boundary(self):
        self.mask = np.zeros((500, 160), np.uint8)
        self.column = [20, 10, 120, 490]
        self.rect(25, 20, 90, 80)
        self.rect(82, 100, 25, 200)
        for y in range(310, 450, 20):
            self.rect(22, y, 2, 12)
        detections = [{'box': [75, 100, 110, 300], 'class_name': 'line_note'},
                      {'box': [20, 310, 35, 450], 'class_name': 'line_note'}]
        bands = self.classify(detections=detections)
        band = next(b for b in bands if b['y0'] <= 150 < b['y1'])
        self.assertEqual((band['state'], band['hint']), ('SMALL', 'single_right'))
        self.assertEqual(next(b['state'] for b in bands if b['y0'] <= 315 < b['y1']), 'LARGE')

    def test_long_pair_detection_cannot_split_crossing_large(self):
        self.mask = np.zeros((500, 160), np.uint8)
        self.column = [20, 10, 120, 490]
        for y in range(20, 380, 90):
            self.rect(25, y, 90, 85)
        detections = [{'box': [20, 20, 80, 380], 'class_name': 'line_main'},
                      {'box': [65, 20, 120, 380], 'class_name': 'line_main'}]
        bands = self.classify(detections=detections)
        self.assertFalse(any(b['state'] == 'SMALL' for b in bands))
        self.assertTrue(any(b['evidence']['local_crossing'] for b in bands))

    def test_short_pseudo_seed_inside_fragmented_large(self):
        self.column = [20, 10, 68, 390]
        for base in (40, 88, 136):
            for dy in (0, 8, 16, 24):
                for x in (22, 31, 40, 49, 58):
                    self.rect(x, base + dy, 5, 5)
        group = {'group_bbox': [20, 88, 68, 117],
                 'left_bbox': [21, 88, 40, 117],
                 'right_bbox': [48, 88, 67, 117]}
        self.assertFalse(any(b['state'] == 'SMALL' for b in self.classify([group])))


if __name__ == '__main__':
    unittest.main()
