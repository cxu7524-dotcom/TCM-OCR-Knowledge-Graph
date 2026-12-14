import json
import unittest
import numpy as np
from ocr.layout_v2.lanes import split_small


def band(h, hint='dual', seed=None):
    return {'state': 'SMALL', 'y0': 0, 'y1': h, 'hint': hint, 'seed': seed, 'reasons': [], 'evidence': {}}


class LaneTests(unittest.TestCase):
    def check_boxes(self, r, w, h):
        json.dumps(r, allow_nan=False)
        for side, t in r['tracks'].items():
            b, c = t['ink'], t['crop']
            self.assertTrue(0 <= c[0] <= b[0] < b[2] <= c[2] <= w)
            self.assertTrue(0 <= c[1] <= b[1] < b[3] <= c[3] <= h)
            self.assertTrue(c[2] <= r['seam'] if side == 'left' else c[0] >= r['seam'])

    def test_offset_uneven_two_scales(self):
        for s in (1, 2):
            a = np.zeros((120*s, 100*s), np.uint8)
            a[10*s:35*s, 8*s:20*s] = 1
            a[45*s:70*s, 9*s:20*s] = 1
            a[22*s:65*s, 46*s:60*s] = 1
            seed = {'left_bbox': [8*s, 10*s, 20*s, 70*s], 'right_bbox': [46*s, 22*s, 60*s, 65*s]}
            r = split_small(a, [0, 0, 100*s, 120*s], band(120*s, seed=seed))
            self.assertEqual(set(r['tracks']), {'left', 'right'})
            self.assertLess(r['seam'], 45*s)
            self.assertNotEqual(r['tracks']['left']['ink'][1], r['tracks']['right']['ink'][1])
            self.check_boxes(r, 100*s, 120*s)

    def test_dense_pair_cross_strokes_and_white_edges(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                a = np.zeros((140*scale, 120*scale), np.uint8)
                for y in (12, 38, 64, 90):
                    a[y*scale:(y+18)*scale, 25*scale:39*scale] = 1
                    a[y*scale:(y+18)*scale, 69*scale:83*scale] = 1
                for y in (20, 72):
                    a[y*scale:(y+2)*scale, 39*scale:69*scale] = 1
                seed = {'left_bbox': [25*scale, 12*scale, 39*scale, 108*scale],
                        'right_bbox': [69*scale, 12*scale, 83*scale, 108*scale]}
                r = split_small(a, [0, 0, 120*scale, 140*scale], band(140*scale, seed=seed))
                self.assertEqual(set(r['tracks']), {'left', 'right'})
                self.assertTrue(39*scale <= r['seam'] <= 69*scale)
                self.assertLessEqual(r['tracks']['left']['ink'][0], 25*scale)
                self.assertGreaterEqual(r['tracks']['left']['ink'][2], 39*scale)
                self.assertLessEqual(r['tracks']['right']['ink'][0], 69*scale)
                self.assertGreaterEqual(r['tracks']['right']['ink'][2], 83*scale)
                self.assertLessEqual(r['tracks']['left']['ink'][2], r['tracks']['right']['ink'][0])
                self.assertIn('shared_stroke_review', r['reasons'])
                self.check_boxes(r, 120*scale, 140*scale)

    def test_offset_pair_short_lane_and_bad_seeds(self):
        for scale in (1, 2):
            a = np.zeros((140*scale, 120*scale), np.uint8)
            for y in (10, 32, 54, 76, 98):
                a[y*scale:(y+15)*scale, 12*scale:24*scale] = 1
            a[48*scale:61*scale, 43*scale:54*scale] = 1
            a[53*scale:55*scale, 24*scale:43*scale] = 1
            for seed in (None, {'left_bbox': [-20, 0, 2, 10],
                                'right_bbox': [110*scale, 0, 130*scale, 10*scale]}):
                with self.subTest(scale=scale, seed=seed):
                    r = split_small(a, [0, 0, 120*scale, 140*scale], band(140*scale, seed=seed))
                    self.assertEqual(set(r['tracks']), {'left', 'right'})
                    self.assertTrue(24*scale <= r['seam'] <= 43*scale)
                    self.assertLessEqual(r['tracks']['left']['ink'][2], r['tracks']['right']['ink'][0])
                    self.assertLessEqual(r['tracks']['left']['ink'][0], 12*scale)
                    self.assertGreaterEqual(r['tracks']['left']['ink'][3], 113*scale)
                    self.assertLessEqual(r['tracks']['right']['ink'][1], 48*scale)
                    self.assertGreaterEqual(r['tracks']['right']['ink'][2], 54*scale)
                    self.assertGreaterEqual(r['tracks']['right']['ink'][3], 61*scale)
                    self.check_boxes(r, 120*scale, 140*scale)

    def test_single_empty_speck(self):
        a = np.zeros((80, 80), np.uint8)
        self.assertEqual(split_small(a, [0, 0, 80, 80], band(80))['tracks'], {})
        a[20:35, 8:20] = 1; a[70, 2] = 1
        r = split_small(a, [0, 0, 80, 80], band(80, 'single_left'))
        self.assertEqual(set(r['tracks']), {'left'})
        self.assertEqual(r['tracks']['left']['ink'], [8, 20, 20, 35])
        self.check_boxes(r, 80, 80)

    def test_endpoints(self):
        a = np.zeros((80, 80), np.uint8); a[20:35, 8:20] = 1
        a[17, 12] = a[37, 12] = 1
        on = split_small(a, [0, 0, 80, 80], band(80, 'single_left'))
        off = split_small(a, [0, 0, 80, 80], band(80, 'single_left'), False)
        self.assertEqual(on['tracks']['left']['ink'][1:4:2], [17, 38])
        self.assertEqual(off['tracks']['left']['ink'][1:4:2], [20, 35])

    def test_shared_clipping(self):
        a = np.ones((30, 40), np.uint8); b = band(25); b['y0'] = 5
        r = split_small(a, [0, 0, 40, 30], b)
        self.assertIn('shared_stroke_review', r['reasons'])
        self.check_boxes(r, 40, 30)
        for t in r['tracks'].values():
            self.assertGreaterEqual(t['crop'][1], 5)
            self.assertLessEqual(t['crop'][3], 25)

    def test_independent_seed_and_remote_contamination(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                a = np.zeros((160*scale, 100*scale), np.uint8)
                for y in (10, 30, 50, 70, 90, 110):
                    a[y*scale:(y+12)*scale, 12*scale:22*scale] = 1
                for y in (30, 50, 70):
                    a[y*scale:(y+12)*scale, 60*scale:70*scale] = 1
                a[135*scale:140*scale, 62*scale:67*scale] = 1
                seed = {'left_bbox': [12*scale, 10*scale, 22*scale, 122*scale],
                        'right_bbox': [60*scale, 30*scale, 70*scale, 140*scale]}
                r = split_small(a, [0, 0, 100*scale, 160*scale], band(160*scale, seed=seed))
                self.assertEqual(r['tracks']['left']['ink'][3], 122*scale)
                t = r['tracks']['right']
                self.assertEqual(t['ink'][1:4:2], [30*scale, 82*scale])
                self.assertIn('possible_contamination_excluded', t['reasons'])
                self.assertIn([62*scale, 135*scale, 67*scale, 140*scale], t['evidence']['discarded'])
                self.check_boxes(r, 100*scale, 160*scale)

    def test_four_way_marks_and_continuous_tail(self):
        a = np.zeros((100, 100), np.uint8)
        a[35:50, 15:28] = 1
        a[49:69, 21:23] = 1
        a[32, 20] = a[71, 22] = a[40, 12] = a[40, 30] = 1
        a[90, 22] = 1
        on = split_small(a, [0, 0, 100, 100], band(100, 'single_left'))['tracks']['left']
        off = split_small(a, [0, 0, 100, 100], band(100, 'single_left'), False)['tracks']['left']
        self.assertEqual(on['ink'], [12, 32, 31, 72])
        self.assertEqual(off['ink'], [15, 35, 28, 69])
        self.assertEqual(len(on['evidence']['extended']), 4)
        self.assertIn([22, 90, 23, 91], on['evidence']['discarded'])

    def test_single_character_and_safe_blank_padding(self):
        a = np.zeros((80, 100), np.uint8)
        a[20:35, 15:27] = 1
        a[19, 15:27] = 1  # continuous ink is part of the glyph
        a[38, 15:27] = 1  # close but unrelated; do not include in blank margin
        seed = {'left_bbox': [12, 14, 30, 43]}
        t = split_small(a, [0, 0, 100, 80], band(80, 'single_left', seed), False)['tracks']['left']
        self.assertEqual(t['ink'], [15, 19, 27, 35])
        self.assertNotEqual(t['layout'], t['crop'])
        self.assertLessEqual(t['crop'][3], 38)
        self.assertGreater(t['layout'][3], t['crop'][3])

    def test_empty_neighbor_and_state(self):
        a = np.zeros((60, 80), np.uint8); a[10:20, 5:16] = 1
        self.assertEqual(set(split_small(a, [0, 0, 80, 60], band(60))['tracks']), {'left'})
        b = band(60); b['state'] = 'GAP'; b['reasons'] = ['upstream']
        self.assertEqual(split_small(a, [0, 0, 80, 60], b)['reasons'], ['upstream', 'not_small'])
