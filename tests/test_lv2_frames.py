import json
import unittest

import cv2
import numpy as np

from ocr.layout_v2.frames import locate_frames


def canvas(w=1000, h=700):
    return np.full((h, w, 3), 255, np.uint8)


def box(im, x0, y0, x1, y1):
    cv2.rectangle(im, (x0, y0), (x1, y1), (0, 0, 0), 2)


def text_marks(im, x0, x1):
    for x in range(x0, x1, 24):
        for y in range(140, 540, 28):
            cv2.rectangle(im, (x, y), (x+9, y+12), (0, 0, 0), -1)


class FramesTest(unittest.TestCase):
    def check_geometry(self, result, w=1000, h=700):
        json.dumps(result, allow_nan=False)
        self.assertEqual(sum(p['bbox'][2]-p['bbox'][0] for p in result), w)
        for p in result:
            x0, y0, x1, y1 = p['bbox']
            self.assertEqual((y0, y1), (0, h))
            if p['frame'] is not None:
                l, t, r, b = p['frame']
                self.assertTrue(x0 <= l < r <= x1 and 0 <= t < b <= h)

    def test_off_center_spread(self):
        im = canvas()
        box(im, 40, 80, 350, 620)
        box(im, 390, 80, 950, 620)
        text_marks(im, 65, 320)
        text_marks(im, 420, 920)
        result = locate_frames(im)
        self.check_geometry(result)
        self.assertEqual([p['side'] for p in result], ['right', 'left'])
        self.assertAlmostEqual(result[0]['bbox'][0], 370, delta=5)
        self.assertTrue(all(p['frame'] for p in result))

    def test_single_frame_whitespace_and_ruling(self):
        im = canvas()
        box(im, 70, 80, 930, 620)
        text_marks(im, 100, 330)
        text_marks(im, 690, 900)
        cv2.line(im, (500, 80), (500, 620), (0, 0, 0), 2)
        result = locate_frames(im)
        self.check_geometry(result)
        self.assertEqual([p['side'] for p in result], ['single'])
        self.assertIsNotNone(result[0]['frame'])

    def test_single_leaf_and_blank(self):
        im = canvas(600, 700)
        box(im, 50, 80, 550, 620)
        text_marks(im, 90, 500)
        self.assertEqual(locate_frames(im)[0]['side'], 'single')
        result = locate_frames(canvas())
        self.check_geometry(result)
        self.assertEqual(result[0]['side'], 'single')
        self.assertIsNone(result[0]['frame'])

    def test_one_frame_and_spine_blank_other_side(self):
        im = canvas()
        box(im, 540, 100, 940, 600)
        cv2.line(im, (500, 20), (500, 680), (0, 0, 0), 2)
        result = locate_frames(im)
        self.check_geometry(result)
        self.assertEqual([p['side'] for p in result], ['right', 'left'])
        self.assertIsNotNone(result[0]['frame'])
        self.assertIsNone(result[1]['frame'])

    def test_two_empty_framed_pages(self):
        im = canvas()
        box(im, 45, 100, 460, 600)
        box(im, 540, 100, 955, 600)
        result = locate_frames(im)
        self.check_geometry(result)
        self.assertEqual(len(result), 2)
        self.assertTrue(all(p['frame'] is not None for p in result))

    def test_shadow_spine_and_unframed_white_page(self):
        im = canvas()
        box(im, 550, 100, 950, 600)
        cv2.rectangle(im, (490, 0), (510, 699), (110, 110, 110), -1)
        result = locate_frames(im)
        self.check_geometry(result)
        self.assertEqual([p['side'] for p in result], ['right', 'left'])
        self.assertAlmostEqual(result[0]['bbox'][0], 500, delta=5)
        self.assertIsNone(result[1]['frame'])

    def test_unframed_illustration_does_not_split(self):
        im = canvas()
        cv2.circle(im, (500, 350), 200, (0, 0, 0), 4)
        result = locate_frames(im)
        self.check_geometry(result)
        self.assertEqual([p['side'] for p in result], ['single'])

    def test_continuous_spine_broken_rules_and_dirty_edges(self):
        im = canvas()
        cv2.line(im, (390, 5), (390, 695), (0, 0, 0), 2)
        for a, b in ((35, 350), (430, 955)):
            for y in (105, 600):
                cv2.line(im, (a, y), (b, y+3), (0, 0, 0), 2)
            cv2.line(im, (a, 130), (a, 570), (0, 0, 0), 2)
        cv2.line(im, (0, 8), (999, 8), (0, 0, 0), 3)
        cv2.line(im, (0, 690), (999, 690), (0, 0, 0), 3)
        result = locate_frames(im)
        self.check_geometry(result)
        self.assertEqual([p['side'] for p in result], ['right', 'left'])
        self.assertAlmostEqual(result[0]['bbox'][0], 390, delta=5)
        for page in result:
            self.assertIsNotNone(page['frame'])
            self.assertAlmostEqual(page['frame'][1], 105, delta=10)
            self.assertAlmostEqual(page['frame'][3], 603, delta=10)

    def test_spine_without_frame_and_white_side(self):
        im = canvas()
        cv2.line(im, (430, 0), (430, 699), (0, 0, 0), 2)
        for y in (100, 600):
            cv2.line(im, (490, y), (950, y), (0, 0, 0), 2)
        result = locate_frames(im)
        self.check_geometry(result)
        self.assertEqual([p['side'] for p in result], ['right', 'left'])
        self.assertAlmostEqual(result[0]['bbox'][0], 430, delta=5)
        self.assertIsNotNone(result[0]['frame'])
        self.assertIsNone(result[1]['frame'])

    def test_inner_top_rule_after_extra_header_frame(self):
        im = canvas()
        cv2.line(im, (500, 0), (500, 699), (0, 0, 0), 2)
        for y in (65, 135, 610):
            cv2.line(im, (550, y), (950, y), (0, 0, 0), 2)
        cv2.line(im, (550, 65), (550, 610), (0, 0, 0), 2)
        cv2.line(im, (950, 65), (950, 610), (0, 0, 0), 2)
        result = locate_frames(im)
        self.check_geometry(result)
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result[0]['frame'][1], 135, delta=5)
        self.assertIsNone(result[1]['frame'])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            locate_frames(np.zeros((0, 0, 3), np.uint8))

    def test_slight_slant_and_double_top(self):
        im = canvas()
        for x in (45, 540):
            cv2.line(im, (x, 100), (x+410, 106), (0, 0, 0), 2)
            cv2.line(im, (x, 112), (x+410, 118), (0, 0, 0), 2)
            cv2.line(im, (x, 600), (x+410, 606), (0, 0, 0), 2)
            cv2.line(im, (x, 100), (x, 600), (0, 0, 0), 2)
            cv2.line(im, (x+410, 106), (x+410, 606), (0, 0, 0), 2)
        result = locate_frames(im)
        self.check_geometry(result)
        self.assertEqual(len(result), 2)
        for p in result:
            self.assertIsNotNone(p['frame'])
            self.assertGreaterEqual(p['frame'][1], 110)


        # Staggered openings in the rules must not reduce the body to their overlap.
        im = canvas()
        cv2.line(im, (500, 0), (500, 699), (0, 0, 0), 2)
        for x in (35, 535):
            for y, segments in ((100, ((0, 210), (250, 420))),
                                (112, ((0, 190), (230, 420))),
                                (600, ((0, 160), (200, 420)))):
                for a, b in segments:
                    cv2.line(im, (x+a, y), (x+b, y), (0, 0, 0), 2)
            text_marks(im, x+20, x+400)
        result = locate_frames(im)
        self.check_geometry(result)
        self.assertEqual(len(result), 2)
        for page in result:
            l, t, r, b = page['frame']
            self.assertGreater(r-l, 400)
            self.assertAlmostEqual(t, 112, delta=5)
            self.assertAlmostEqual(b, 601, delta=5)

        # Hough may bridge the narrow gap between almost flush leaf rules.
        im = canvas()
        cv2.line(im, (500, 0), (500, 699), (0, 0, 0), 2)
        for a, b in ((40, 496), (504, 960)):
            for y in (100, 600):
                cv2.line(im, (a, y), (b, y), (0, 0, 0), 1)
            text_marks(im, a+20, b-20)
        result = locate_frames(im)
        self.check_geometry(result)
        self.assertEqual([p['side'] for p in result], ['right', 'left'])

        im = canvas()
        box(im, 40, 100, 960, 600)
        cv2.line(im, (500, 100), (500, 600), (0, 0, 0), 2)
        text_marks(im, 60, 940)
        result = locate_frames(im)
        self.check_geometry(result)
        self.assertEqual([p['side'] for p in result], ['single'])


    def test_thin_slanted_spine(self):
        im = canvas()
        cv2.line(im, (497, 0), (503, 699), (0, 0, 0), 1)
        result = locate_frames(im)
        self.check_geometry(result)
        self.assertEqual([p['side'] for p in result], ['right', 'left'])
        self.assertAlmostEqual(result[0]['bbox'][0], 500, delta=5)

        im = canvas()
        box(im, 70, 80, 930, 620)
        cv2.line(im, (497, 80), (503, 620), (0, 0, 0), 1)
        self.assertEqual([p['side'] for p in locate_frames(im)], ['single'])

    def test_blank_leaf_watermark_and_unframed_text(self):
        im = canvas()
        cv2.line(im, (500, 0), (500, 699), (0, 0, 0), 2)
        for x in range(60, 450, 36):
            for y in range(150, 550, 40):
                cv2.circle(im, (x, y), 7, (225, 225, 225), 2)
        text_marks(im, 550, 940)
        result = locate_frames(im)
        self.check_geometry(result)
        self.assertEqual([p['side'] for p in result], ['right', 'left'])
        self.assertIsNotNone(result[0]['frame'])
        self.assertEqual(result[0]['evidence']['frame'], 'projection')
        self.assertIsNone(result[1]['frame'])
        self.assertEqual(result[1]['evidence']['frame'], 'low_contrast')

        im = canvas()
        for x in range(100, 900, 24):
            for y in range(140, 540, 28):
                cv2.rectangle(im, (x, y), (x+9, y+12), (210, 210, 210), -1)
        result = locate_frames(im)
        self.assertIsNotNone(result[0]['frame'])
        self.assertEqual(result[0]['evidence']['frame'], 'projection')

    def test_empty_ruled_column_and_tiny_input(self):
        im = canvas()
        box(im, 100, 100, 900, 600)
        cv2.line(im, (500, 100), (500, 600), (0, 0, 0), 2)
        result = locate_frames(im)
        self.check_geometry(result)
        self.assertEqual([p['side'] for p in result], ['single'])
        self.assertIsNotNone(result[0]['frame'])
        im = canvas()
        cv2.rectangle(im, (100, 100), (900, 600), (225, 225, 225), 2)
        result = locate_frames(im)
        self.assertIsNotNone(result[0]['frame'])
        self.assertEqual(result[0]['evidence']['frame'], 'rules')
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            tiny = locate_frames(canvas(4, 3))
        self.check_geometry(tiny, 4, 3)

    def test_projection_shallow_isolated_patch_and_repeated_faint_strokes(self):
        for shade in (217, 218, 219, 220):
            with self.subTest(shade=shade):
                im = canvas()
                cv2.rectangle(im, (350, 220), (649, 479), (shade,)*3, -1)
                result = locate_frames(im)
                self.check_geometry(result)
                self.assertIsNone(result[0]['frame'])
                self.assertEqual(result[0]['evidence']['frame'], 'low_contrast')

        im = canvas()
        for center, axes in (((260, 250), (100, 70)),
                             ((520, 300), (100, 70)),
                             ((730, 460), (120, 80))):
            cv2.ellipse(im, center, axes, 0, 0, 360, (219,)*3, -1)
        cv2.circle(im, (150, 500), 8, (219,)*3, -1)
        result = locate_frames(im)
        self.check_geometry(result)
        self.assertIsNone(result[0]['frame'])
        self.assertEqual(result[0]['evidence']['frame'], 'low_contrast')

        im = canvas()
        for x in range(100, 900, 24):
            for y in range(140, 540, 28):
                cv2.rectangle(im, (x, y), (x+9, y+12), (219,)*3, -1)
        result = locate_frames(im)
        self.check_geometry(result)
        self.assertIsNotNone(result[0]['frame'])
        self.assertEqual(result[0]['evidence']['frame'], 'projection')

if __name__ == '__main__':
    unittest.main()
