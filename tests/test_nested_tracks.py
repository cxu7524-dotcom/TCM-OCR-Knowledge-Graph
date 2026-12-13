import unittest
from unittest.mock import patch

import numpy as np

from ocr.nested_tracks import read_nested


class NestedTracksTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((180, 100, 3), 255, dtype=np.uint8)
        self.bbox = [20, 10, 60, 160]
        self.left = [21, 60, 39, 140]
        self.right = [41, 60, 59, 140]
        self.image[20:45, 27:53] = 0
        for y in (68, 88, 108, 128):
            self.image[y:y + 7, 25:35] = 0
            self.image[y:y + 7, 45:55] = 0
        self.detections = [
            {'bbox': box, 'score': .9, 'status': 'suppressed', 'parent_bbox': self.bbox}
            for box in (self.left, self.right)
        ]

    def test_reads_original_crops_in_order_and_returns_global_segments(self):
        with patch('ocr.nested_tracks.recognize_crop', side_effect=[('甲', .9), ('乙丙', .8), ('丁戊', .85)]) as rec:
            result = read_nested(self.image, self.bbox, self.detections, 'line')
        self.assertEqual(result['text'], '甲乙丙丁戊')
        self.assertEqual(result['conf'], .84)
        segments = result['segments']
        self.assertEqual([s['seg_type'] for s in segments], ['large', 'dual_right', 'dual_left'])
        self.assertEqual([s['bbox'] for s in segments], [[20, 10, 60, 61], self.right, self.left])
        self.assertEqual([s['order'] for s in segments], [0, 1, 2])
        self.assertEqual(segments[1]['group_id'], segments[2]['group_id'])
        self.assertEqual([c.args[0].shape[:2] for c in rec.call_args_list], [(40, 51), (18, 80), (18, 80)])

    def test_score_and_overflow_boundaries_preserve_original_crops(self):
        self.detections[0].update(bbox=[18, 60, 39, 140], score=.25)
        self.detections[1].update(bbox=[41, 61, 62, 140], score=.286)
        with patch('ocr.nested_tracks.recognize_crop', side_effect=[('甲', .9), ('乙丙', .8), ('丁戊', .85)]) as rec:
            result = read_nested(self.image, self.bbox, self.detections, 'line')
        self.assertEqual([s['bbox'] for s in result['segments']],
                         [[20, 10, 60, 62], [41, 61, 62, 140], [18, 60, 39, 140]])
        self.assertEqual([c.args[0].shape[:2] for c in rec.call_args_list],
                         [(40, 52), (21, 79), (21, 80)])

    def test_rejects_score_or_overflow_outside_limits_without_ink(self):
        with patch('ocr.nested_tracks._ink') as ink:
            self.detections[0]['score'] = .249
            self.assertIsNone(read_nested(self.image, self.bbox, self.detections, 'line'))
            self.detections[0].update(score=.25, bbox=[17, 60, 39, 140])
            self.assertIsNone(read_nested(self.image, self.bbox, self.detections, 'line'))
            ink.assert_not_called()

    def test_split_ignores_edge_ink(self):
        self.image[60:62, 20:22] = 0
        with patch('ocr.nested_tracks.recognize_crop', side_effect=[('甲', .9), ('乙丙', .8), ('丁戊', .85)]):
            self.assertIsNotNone(read_nested(self.image, self.bbox, self.detections, 'line'))

    def test_rejects_uncovered_tail_before_recognition(self):
        self.image[148:157, 26:54] = 0
        with patch('ocr.nested_tracks.recognize_crop') as rec:
            self.assertIsNone(read_nested(self.image, self.bbox, self.detections, 'line'))
            rec.assert_not_called()

    def test_rejects_cut_through_large_character(self):
        self.image[50:65, 27:35] = 0
        with patch('ocr.nested_tracks.recognize_crop') as rec:
            self.assertIsNone(read_nested(self.image, self.bbox, self.detections, 'line'))
            rec.assert_not_called()

    def test_rejects_wrong_parent_and_unaligned_pair(self):
        self.detections[0]['parent_bbox'] = [0, 10, 40, 160]
        self.assertIsNone(read_nested(self.image, self.bbox, self.detections, 'line'))
        self.detections[0]['parent_bbox'] = self.bbox
        self.detections[0]['bbox'] = [21, 75, 39, 140]
        self.assertIsNone(read_nested(self.image, self.bbox, self.detections, 'line'))

    def test_rejects_missing_ink_and_low_quality_track(self):
        self.image[60:140, 21:39] = 255
        self.assertIsNone(read_nested(self.image, self.bbox, self.detections, 'line'))
        self.image[68:75, 25:35] = 0
        with patch('ocr.nested_tracks.recognize_crop', side_effect=[('甲', .9), ('乙丙', .8), ('丁', .9)]):
            self.assertIsNone(read_nested(self.image, self.bbox, self.detections, 'line'))


if __name__ == '__main__':
    unittest.main()
