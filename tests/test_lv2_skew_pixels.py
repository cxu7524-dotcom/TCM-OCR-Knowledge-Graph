import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ocr.layout_v2.deskew import deskew_half
from ocr.layout_v2.schema import LayoutResult, Region
from ocr.layout_v2.validation import project, validate_layout

ANGLES = (0, -.5, .5, -1, 1, -2, 2, -3, 3)
LEAF = {'side': 'right', 'bbox': [400, 0, 800, 600], 'frame': [440, 40, 780, 560]}
TRACKS = (570, 630)
MARKERS = (105, 495)
COLORS = ((20, 20, 200), (200, 20, 20))  # BGR


def mask(image, track):
    blue = image[:, :, 0].astype(np.int16)
    red = image[:, :, 2].astype(np.int16)
    return red - blue > 45 if track == 0 else blue - red > 45


def fixture(angle):
    image = np.full((600, 800, 3), 255, np.uint8)
    for x in (470, 540, 680, 750):
        cv2.line(image, (x, 60), (x, 540), (0, 0, 0), 2)
    for y in (60, 540):
        cv2.line(image, (455, y), (765, y), (0, 0, 0), 2)
    for x, color in zip(TRACKS, COLORS):
        for y in range(135, 466, 30):
            cv2.line(image, (x - 5, y - 5), (x + 5, y - 5), color, 2)
            cv2.line(image, (x, y - 5), (x, y + 5), color, 2)
            cv2.line(image, (x - 4, y + 5), (x + 4, y + 5), color, 2)
        for y in MARKERS:
            cv2.rectangle(image, (x - 5, y - 5), (x + 5, y + 5), color, -1)
    rotation = cv2.getRotationMatrix2D((600, 300), angle, 1)
    if angle:
        image = cv2.warpAffine(image, rotation, (800, 600), flags=cv2.INTER_LINEAR,
                               borderValue=(255, 255, 255))
    return image, np.vstack((rotation, [0, 0, 1]))


def envelope(points):
    return [min(p[0] for p in points), min(p[1] for p in points),
            max(p[0] for p in points), max(p[1] for p in points)]


class SkewPixelTests(unittest.TestCase):
    def test_pixels_geometry_and_json(self):
        for angle in ANGLES:
            with self.subTest(angle=angle):
                image, rotation = fixture(angle)
                warp = cv2.warpAffine
                with patch('ocr.layout_v2.deskew.cv2.warpAffine', wraps=warp) as spy:
                    half, output, evidence = deskew_half(image, LEAF, [], 'synthetic')
                self.assertEqual(spy.call_count, 0 if angle == 0 else 1)
                self.assertEqual(evidence['reason'], 'small_angle' if angle == 0 else 'corrected')
                self.assertLess(abs(half.angle + angle), .25)
                if angle == 0:
                    np.testing.assert_array_equal(output, image[:, 400:])
                else:
                    self.assertEqual(spy.call_args.kwargs['flags'], cv2.INTER_LINEAR)
                self.assertEqual(list(output.shape[1::-1]), list(map(int, half.deskew_size)))
                combined = np.asarray(half.forward) @ rotation
                boxes = []
                for track, x in enumerate(TRACKS):
                    centers = project([[x, MARKERS[0]], [x, MARKERS[1]]], combined.tolist())
                    left = int(np.floor(min(p[0] for p in centers))) - 13
                    right = int(np.ceil(max(p[0] for p in centers))) + 14
                    top = int(np.floor(min(p[1] for p in centers))) - 13
                    bottom = int(np.ceil(max(p[1] for p in centers))) + 14
                    self.assertTrue(0 <= left < right <= output.shape[1])
                    self.assertTrue(0 <= top < bottom <= output.shape[0])
                    boxes.append([left, top, right, bottom])
                    own, other = mask(output, track), mask(output, 1 - track)
                    band = own[top:bottom, left:right]
                    self.assertEqual(np.count_nonzero(other[top:bottom, left:right]), 0)
                    before = np.count_nonzero(mask(image[:, 400:], track))
                    # Tolerate pale interpolation edges while requiring most ink.
                    self.assertGreater(np.count_nonzero(band), .80 * before)
                    self.assertGreater(np.count_nonzero(band), .95 * np.count_nonzero(own))
                    for cx, cy in centers:
                        x0, y0 = int(round(cx)), int(round(cy))
                        self.assertGreater(np.count_nonzero(own[y0-7:y0+8, x0-7:x0+8]), 65)
                self.assertLess(boxes[0][2], boxes[1][0])
                original_corners = [[400, 0], [800, 0], [800, 600], [400, 600]]
                mapped = project(original_corners, half.forward)
                np.testing.assert_allclose(project(mapped, half.inverse), original_corners, atol=1e-7)
                self.assertTrue(all(-1e-7 <= x <= output.shape[1] + 1e-7 and
                                    -1e-7 <= y <= output.shape[0] + 1e-7 for x, y in mapped))
                regions = [Region('group', 'double', [540, 75, 660, 525],
                                  group_id='group', left_id='left', right_id='right')]
                for name, box in zip(('left', 'right'), boxes):
                    x0, y0, x1, y1 = box
                    corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                    quad = project(corners, half.inverse)
                    np.testing.assert_allclose(project(quad, half.forward), corners, atol=1e-7)
                    self.assertTrue(all(0 <= x <= 800 and 0 <= y <= 600 for x, y in quad))
                    regions.append(Region(name, name, envelope(quad), quad=quad,
                                          deskew_bbox=box, half_page_id=half.half_page_id,
                                          transform_id=half.transform_id,
                                          parent_region_id='group', group_id='group'))
                layout = LayoutResult('synthetic', 'synthetic', 800, 600,
                                      halves=[half], regions=regions)
                validate_layout(layout)
                serialized = layout.to_json()
                restored = LayoutResult.from_json(serialized)
                self.assertEqual(restored.to_dict(), layout.to_dict())
                self.assertEqual(json.loads(serialized), restored.to_dict())
                validate_layout(restored)
                swapped = restored.to_dict()
                for field in ('bbox', 'quad', 'deskew_bbox'):
                    swapped['regions'][1][field], swapped['regions'][2][field] = (
                        swapped['regions'][2][field], swapped['regions'][1][field])
                with self.assertRaises(ValueError):
                    validate_layout(swapped)
                outside = restored.to_dict()
                outside['regions'][1]['deskew_bbox'][0] = -1
                with self.assertRaises(ValueError):
                    validate_layout(outside)


if __name__ == '__main__':
    unittest.main()
