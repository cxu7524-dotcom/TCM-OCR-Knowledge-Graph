import unittest
import warnings
from unittest.mock import patch
import cv2
import numpy as np
from ocr.layout_v2.deskew import deskew_half, _projection, _components, _summary
from ocr.layout_v2.validation import project


def sample(degrees):
    image = np.full((600, 800, 3), 255, np.uint8)
    for x in (470, 540, 610, 680, 750):
        cv2.line(image, (x, 60), (x, 540), (0, 0, 0), 2)
    for y in (60, 540):
        cv2.line(image, (455, y), (765, y), (0, 0, 0), 2)
    return cv2.warpAffine(image, cv2.getRotationMatrix2D((600, 300), degrees, 1), (800, 600), borderValue=(255, 255, 255))


class DeskewTests(unittest.TestCase):
    leaf = {'side': 'right', 'bbox': [400, 0, 800, 600], 'frame': [440, 40, 780, 560]}

    def test_angles_geometry_and_residual(self):
        for degree in (0, -.5, .5, -1, 1, -2, 2, -3, 3):
            with self.subTest(degree=degree):
                image = sample(degree)
                half, result, ev = deskew_half(image, self.leaf, [], 'page')
                self.assertLess(abs(half.angle + degree), .25)
                self.assertEqual(result.shape[:2], (int(half.deskew_size[1]), int(half.deskew_size[0])))
                points = [[400, 0], [800, 0], [800, 600], [400, 600], [500, 230]]
                projected = project(points, half.forward)
                np.testing.assert_allclose(project(projected, half.inverse), points, atol=1e-7)
                self.assertTrue(all(-1e-8 <= x <= result.shape[1] + 1e-8 and -1e-8 <= y <= result.shape[0] + 1e-8 for x, y in projected))
                frame_points = project([[440, 40], [780, 40], [780, 560], [440, 560]], half.forward)
                np.testing.assert_allclose(ev['frame'], [min(p[0] for p in frame_points), min(p[1] for p in frame_points), max(p[0] for p in frame_points), max(p[1] for p in frame_points)])
                if degree:
                    self.assertEqual(ev['reason'], 'corrected')
                    _, _, remaining = deskew_half(result, {'side': 'right', 'bbox': [0, 0, result.shape[1], result.shape[0]], 'frame': None}, [], 'residual')
                    self.assertEqual(remaining['reason'], 'small_angle')
                    self.assertLess(abs(remaining['estimated_angle']), .3)
                else:
                    self.assertEqual(ev['reason'], 'small_angle')
                    np.testing.assert_array_equal(result, image[:, 400:])

    def test_blank_disabled_and_low_evidence(self):
        blank = np.full((600, 800, 3), 255, np.uint8)
        for image, enabled, reason in ((blank, True, 'blank'), (sample(2), False, 'disabled')):
            half, crop, evidence = deskew_half(image, self.leaf, [], 'p', enabled)
            self.assertEqual(evidence['reason'], reason)
            self.assertEqual(half.angle, 0)
            np.testing.assert_array_equal(crop, image[:, 400:])
        cv2.line(blank, (550, 100), (555, 300), (0, 0, 0), 2)
        half, _, evidence = deskew_half(blank, self.leaf, [], 'p')
        self.assertEqual(half.angle, 0)
        self.assertEqual(evidence['reason'], 'low_evidence')

    def test_fixed_detection_neighborhoods(self):
        image = np.full((600, 800, 3), 255, np.uint8)
        boxes = []
        for x in (465, 550, 635, 720):
            boxes.append({'box': [x-25, 60, x+30, 540], 'status': 'accepted', 'class_name': 'column'})
            for y in range(90, 511, 30):
                cx = round(x + .035 * (y-300))
                cv2.circle(image, (cx, y), 4, (0, 0, 0), -1)
        half, _, evidence = deskew_half(image, self.leaf, boxes, 'p')
        self.assertGreaterEqual(evidence['measurements']['component_centers']['count'], 2)
        self.assertGreaterEqual(evidence['measurements']['band_projection']['count'], 2)
        self.assertLess(abs(half.angle + 2), .5)
        empty = np.full_like(image, 255)
        half, crop, evidence = deskew_half(empty, self.leaf, boxes, 'p')
        self.assertEqual(evidence['reason'], 'blank')
        self.assertEqual(half.angle, 0)
        np.testing.assert_array_equal(crop, empty[:, 400:])

    def test_conflict_and_frame_none(self):
        image = np.full((600, 800, 3), 255, np.uint8)
        for x in (470, 550, 630, 710):
            cv2.line(image, (x, 80), (x+20, 520), (0, 0, 0), 2)
        for y in (90, 180, 420, 510):
            cv2.line(image, (450, y), (760, y+14), (0, 0, 0), 2)
        half, crop, evidence = deskew_half(image, dict(self.leaf, frame=None), [], 'p')
        self.assertEqual(evidence['reason'], 'direction_conflict')
        self.assertIsNone(evidence['frame'])
        self.assertEqual(half.angle, 0)
        np.testing.assert_array_equal(crop, image[:, 400:])


    def test_narrow_tall_boxes_no_warnings(self):
        ink = np.zeros((600, 120), np.uint8)
        boxes = [(x, 0, x + 20, 600) for x in range(0, 100, 20)]
        for x in range(0, 100, 20):
            for y in range(10, 590, 20):
                cv2.circle(ink, (x + 5 + (y // 100) % 5, y), 2, 255, -1)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            result = _projection(ink, boxes)
            image = cv2.cvtColor(255 - ink, cv2.COLOR_GRAY2BGR)
            half, _, evidence = deskew_half(image, {'side': 'left', 'bbox': [0, 0, 120, 600]},
                                            [{'box': boxes[0]}] * 5, 'narrow')
        self.assertTrue(result['angle'] is None or np.isfinite(result['angle']))
        self.assertEqual(evidence['measurements']['detection_count'], 1)
        self.assertEqual(half.angle, 0)

    def test_dense_components_and_summary(self):
        ink = np.zeros((600, 400), np.uint8)
        for y in range(5, 595, 8):
            for x in range(5, 395, 8):
                cv2.rectangle(ink, (x, y), (x + 2, y + 2), 255, -1)
        boxes = [(x, 0, x + 40, 600) for x in range(0, 360, 4)]
        self.assertEqual(_components(ink, boxes)['count'], 0)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            image = cv2.cvtColor(255 - ink, cv2.COLOR_GRAY2BGR)
            half, _, _ = deskew_half(image, {'side': 'left', 'bbox': [0, 0, 400, 600]},
                                      [{'box': box} for box in boxes], 'dense')
            self.assertEqual(half.angle, 0)
        values = [1.2, 0., .6, 2., 1.3, -.1]
        counts = [sum(abs(x - v) <= .65 for x in values) for v in values]
        cluster = [x for x in values if abs(x - values[np.argmax(counts)]) <= .65]
        self.assertEqual(_summary(values)['count'], len(cluster))
        self.assertEqual(_summary(values)['angle'], float(np.median(cluster)))

    def test_single_text_signal_cannot_rotate(self):
        image = np.full((100, 100, 3), 255, np.uint8)
        cv2.rectangle(image, (20, 20), (80, 80), (0, 0, 0), -1)
        empty = {'angle': None, 'count': 0, 'spread': None}
        signal = {'angle': 2., 'count': 4, 'spread': .1}
        with patch('ocr.layout_v2.deskew._lines', return_value={'vertical': empty, 'horizontal': empty}), \
             patch('ocr.layout_v2.deskew._components', return_value=signal), \
             patch('ocr.layout_v2.deskew._projection', return_value=empty):
            half, _, evidence = deskew_half(image, {'side': 'left', 'bbox': [0, 0, 100, 100]}, [], 'text')
        self.assertEqual(half.angle, 0)
        self.assertEqual(evidence['reason'], 'low_evidence')

    def test_tiny_images(self):
        for height, width in ((1, 1), (2, 3), (12, 4)):
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                image = np.zeros((height, width, 3), np.uint8)
                half, _, _ = deskew_half(image, {'side': 'left', 'bbox': [0, 0, width, height]}, [], 'tiny')
                self.assertEqual(half.angle, 0)

if __name__ == '__main__':
    unittest.main()
