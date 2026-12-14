import copy
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ocr.layout_v2.crops import extract_crop
from ocr.layout_v2.schema import HalfPage


def fixture(angle):
    image = np.full((180, 240, 3), 255, np.uint8)
    image[:, :20] = (5, 70, 220)
    image[:, 220:] = (160, 20, 10)
    # Distinct tracks and asymmetric end marks make transposition visible.
    cv2.rectangle(image, (90, 36), (96, 142), (20, 50, 180), -1)
    cv2.rectangle(image, (120, 42), (128, 135), (170, 80, 10), -1)
    cv2.rectangle(image, (88, 34), (102, 39), (10, 180, 40), -1)
    cv2.rectangle(image, (117, 132), (130, 142), (100, 10, 160), -1)
    x0, y0, x1, y1 = 20, 0, 220, 180
    transform = np.eye(3)
    if angle:
        transform[:2] = cv2.getRotationMatrix2D((0, 0), angle, 1)
        pts = np.array([[0, 0, 1], [200, 0, 1], [200, 180, 1], [0, 180, 1]]) @ transform.T
        lo, hi = np.floor(pts[:, :2].min(axis=0)), np.ceil(pts[:, :2].max(axis=0))
        transform[:2, 2] -= lo
        size = (hi-lo).astype(int).tolist()
    else:
        size = [200, 180]
    original_to_half = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]])
    forward = transform @ original_to_half
    inverse = np.linalg.inv(forward)
    half = HalfPage('half', 'transform', [float(x0), float(y0), float(x1), float(y1)],
                    [240., 180.], list(map(float, size)), original_to_half.tolist(),
                    transform.tolist(), forward.tolist(), inverse.tolist(), angle)
    box = [58, 25, 119, 153]
    a, b, c, d = box
    quad = (np.array([[a,b,1], [c,b,1], [c,d,1], [a,d,1]]) @ inverse.T)[:, :2].tolist()
    entry = dict(region_id='track', half_page_id='half', region_type='right',
                 deskew_crop_bbox=box, crop_quad=quad, transform_id='transform')
    return image, half, entry


class CropTests(unittest.TestCase):
    def test_registered_crops(self):
        for angle in (0, .5, -.5, 1, -1, 2, -2, 3, -3):
            with self.subTest(angle=angle):
                image, half, entry = fixture(angle)
                before = image.copy()
                source = image[:, 20:220]
                if angle:
                    whole = cv2.warpAffine(source, np.array(half.half_to_deskew)[:2],
                                           tuple(map(int, half.deskew_size)), flags=cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255))
                else:
                    whole = source
                a, b, c, d = entry['deskew_crop_bbox']
                with patch('ocr.layout_v2.crops.cv2.warpAffine', wraps=cv2.warpAffine) as warp:
                    actual = extract_crop(image, half, entry)
                    self.assertEqual(warp.call_count, int(bool(angle)))
                difference = np.abs(actual.astype(np.int16) - whole[b:d, a:c].astype(np.int16))
                self.assertLessEqual(int(difference.max()), int(bool(angle)))
                self.assertLessEqual(np.count_nonzero(difference), 3)
                np.testing.assert_array_equal(image, before)
                self.assertFalse(np.any(np.all(actual == (5, 70, 220), axis=2)))
                self.assertFalse(np.any(np.all(actual == (160, 20, 10), axis=2)))
                self.assertTrue(np.any(np.all(actual == (10, 180, 40), axis=2)))
                self.assertTrue(np.any(np.all(actual == (100, 10, 160), axis=2)))

    def test_invalid_inputs(self):
        image, half, entry = fixture(2)
        variants = []
        for key, value in [('half_page_id', 'other'), ('transform_id', 'other'),
                           ('region_id', ''), ('region_type', 'wrong'),
                           ('deskew_crop_bbox', [58., 25, 119, 153]),
                           ('deskew_crop_bbox', [-1, 25, 119, 153]),
                           ('deskew_crop_bbox', [58, 25, 999, 153]),
                           ('crop_quad', [[0, 0]] * 4)]:
            changed = copy.deepcopy(entry)
            changed[key] = value
            variants.append((image, half, changed))
        bad_half = copy.deepcopy(half)
        bad_half.forward[0][2] += 1
        variants.append((image, bad_half, entry))
        variants.append((image[:, :-1], half, entry))
        variants.append((image.astype(float), half, entry))
        for args in variants:
            with self.subTest(args=str(args[2])):
                with self.assertRaises(ValueError):
                    extract_crop(*args)


if __name__ == '__main__':
    unittest.main()

