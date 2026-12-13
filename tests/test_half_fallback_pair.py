import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from app.schemas import Block
from ocr import deim_jiazhu_pair as pair, frame


def block(box):
    return Block(page_id="p", line_id=str(box[0]), bbox=box, kind="paragraph",
                 text="文", quote="文", text_norm="文", conf=.9)


def polygon(box):
    x1, y1, x2, y2 = box
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


class Raw(list):
    def __init__(self, rows, detections):
        super().__init__(rows)
        self.detections = detections


class HalfFallbackTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((500, 1000, 3), 255, np.uint8)
        self.halves = [(530, 1000), (0, 470)]

    def test_fallback_pairs_only_within_allowed_verified_half(self):
        blocks = [block(b) for b in ([600, 20, 650, 400], [652, 20, 702, 400],
                                     [750, 20, 850, 400], [150, 20, 200, 400],
                                     [202, 20, 252, 400], [300, 20, 400, 400],
                                     [455, 20, 535, 400])]
        with patch.object(pair, 'detect_body_frames', return_value=[]), \
             patch.object(frame, 'split_spread', return_value=self.halves):
            candidates = pair.find_deim_pair_candidates(self.image, blocks, allowed_halves={'R'})
            self.assertEqual([(c['half'], c['left_idx'], c['right_idx']) for c in candidates],
                             [('R', 0, 1)])
            candidates = pair.find_deim_pair_candidates(self.image, blocks)
            self.assertEqual({c['half'] for c in candidates}, {'R', 'L'})
            self.assertFalse(any(6 in (c['left_idx'], c['right_idx']) for c in candidates))
            self.assertEqual(pair.find_deim_pair_candidates(self.image, blocks, frames=[]), [])
        with patch.object(pair, 'detect_body_frames', return_value=[]), \
             patch.object(frame, 'split_spread', return_value=[(0, 1000)]):
            self.assertEqual(pair.find_deim_pair_candidates(self.image, blocks), [])

    def test_detection_offsets_and_successful_line_ids(self):
        rows = [Raw([(polygon([40, 20, 60, 100]), '甲', .9)], [
                    {'bbox': [10, 20, 30, 100], 'status': 'kept', 'parent_bbox': None},
                    {'bbox': [40, 20, 60, 100], 'status': 'kept', 'parent_bbox': None},
                    {'bbox': [41, 21, 59, 99], 'status': 'suppressed',
                     'parent_bbox': [40, 20, 60, 100]}]),
                Raw([(polygon([10, 30, 30, 110]), '乙', .9)], [
                    {'bbox': [10, 30, 30, 110], 'status': 'kept', 'parent_bbox': None}])]
        config = SimpleNamespace(ocr=SimpleNamespace(rotate_det=False, remove_grid=False, strip_kunten=False))
        with patch.object(frame, 'CONFIG', config), patch.object(frame, 'imread_unicode', return_value=self.image), \
             patch.object(frame, 'detect_body_frames', return_value=[]), \
             patch.object(frame, 'split_spread', return_value=self.halves), \
             patch.object(frame, 'det_backend_name', return_value='ndlocr_deimv2'), \
             patch.object(frame, '_infer_body_crop', side_effect=[(r, 'ndlocr_deimv2') for r in rows]), \
             patch.object(frame, 'resolve_rec_model', return_value=(None, 'rec', 'test')), \
             patch.object(frame, 'resolve_det_model', return_value=(None, 'det', 'test')), \
             patch.object(frame, 'RecognizeResult', side_effect=lambda **kw: SimpleNamespace(**kw)):
            result = frame.recognize_with_frame_isolation('unused', 'p', lambda image: [])
        det = result.detections
        self.assertEqual([d['half'] for d in det], ['R', 'R', 'R', 'L'])
        self.assertEqual(det[0]['bbox'], [540, 20, 560, 100])
        self.assertNotIn('line_id', det[0])
        self.assertEqual(det[1]['line_id'], 'R001')
        self.assertEqual(det[2]['parent_bbox'], [570, 20, 590, 100])
        self.assertEqual(det[3]['line_id'], 'R002')
        self.assertEqual(det[3]['bbox'], [10, 30, 30, 110])
        self.assertEqual(rows[0].detections[1]['bbox'], [40, 20, 60, 100])

    def test_frame_crop_offsets_both_axes(self):
        raw = Raw([(polygon([10, 20, 30, 100]), '文', .9)], [
            {'bbox': [10, 20, 30, 100], 'status': 'kept',
             'parent_bbox': [8, 18, 32, 102]}])
        config = SimpleNamespace(ocr=SimpleNamespace(rotate_det=False, remove_grid=False, strip_kunten=False))
        frames = [{'half': 'ALL', 'bbox': [50, 10, 400, 450], 'top_y': 10}]
        with patch.object(frame, 'CONFIG', config), patch.object(frame, 'imread_unicode', return_value=self.image), \
             patch.object(frame, 'detect_body_frames', return_value=frames), \
             patch.object(frame, '_infer_body_crop', return_value=(raw, 'ndlocr_deimv2')), \
             patch.object(frame, 'resolve_rec_model', return_value=(None, 'rec', 'test')), \
             patch.object(frame, 'resolve_det_model', return_value=(None, 'det', 'test')), \
             patch.object(frame, 'RecognizeResult', side_effect=lambda **kw: SimpleNamespace(**kw)):
            result = frame.recognize_with_frame_isolation('unused', 'p', lambda image: [])
        self.assertEqual(result.detections[0]['bbox'], [62, 32, 82, 112])
        self.assertEqual(result.detections[0]['parent_bbox'], [60, 30, 84, 114])
        self.assertEqual(result.detections[0]['line_id'], 'R001')


if __name__ == '__main__':
    unittest.main()
