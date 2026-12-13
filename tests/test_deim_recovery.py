import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from ocr import recognize


class Boxes(list):
    def __init__(self, values, detections):
        super().__init__(values)
        self.detections = detections


class Detector:
    def order_points_clockwise(self, box):
        return box

    def clip_det_res(self, box, height, width):
        return box


class Engine:
    use_cls = True
    text_det = Detector()

    def __init__(self, responses, flip=True):
        self.responses = iter(responses)
        self.flip = flip
        self.seen = []

    def get_crop_img_list(self, image, boxes):
        return [np.arange(60, dtype=np.uint8).reshape(6, 10) + i for i in range(len(boxes))]

    def text_cls(self, crops):
        if self.flip:
            for crop in crops:
                crop[:] = np.rot90(crop, 2).copy()
        return crops, None

    def text_rec(self, crops):
        self.seen.append([crop.copy() for crop in crops])
        return next(self.responses), None


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.box = [[2, 2], [12, 2], [12, 82], [2, 82]]
        self.image = np.zeros((100, 30), dtype=np.uint8)
        self.config = replace(recognize.CONFIG, ocr=replace(recognize.CONFIG.ocr, det_text_score=0.5))

    def run_boxes(self, engine, boxes):
        with patch.object(recognize, "_engine", return_value=engine), patch.object(recognize, "CONFIG", self.config):
            return recognize.RapidOcrAdapter().recognize_boxes(self.image, boxes)

    def test_flip_retry_restores_original_and_copies_diagnostics(self):
        diagnostics = [dict(bbox=[2, 2, 12, 82], score=.9, status="kept", role="line", parent_bbox=None),
                       dict(bbox=[2, 3, 12, 80], score=.7, status="suppressed", role="line", parent_bbox=None)]
        boxes = Boxes([self.box], diagnostics)
        engine = Engine([[('', 0.0)], [('天地玄黄', .8)]])
        result = self.run_boxes(engine, boxes)
        self.assertIsInstance(result, list)
        self.assertEqual(result[0][1:], ('天地玄黄', .8))
        self.assertTrue(result.detections[0]['flipped'])
        self.assertTrue(result.detections[0]['retried'])
        self.assertEqual(result.detections[0]['status'], 'kept')
        self.assertEqual(result.detections[1], diagnostics[1])
        self.assertNotIn('text', diagnostics[0])
        np.testing.assert_array_equal(engine.seen[1][0], np.arange(60, dtype=np.uint8).reshape(6, 10))

    def test_short_read_and_low_results(self):
        engine = Engine([[('甲', .8)], [('甲乙丙丁', .75)]])
        self.assertEqual(self.run_boxes(engine, [self.box])[0][1], '甲乙丙丁')
        boxes = Boxes([self.box], [dict(status='kept')])
        result = self.run_boxes(Engine([[('甲', .2)], [('乙', .3)]]), boxes)
        self.assertEqual(result, [])
        self.assertEqual(result.detections[0]['status'], 'low')
        self.assertEqual(result.detections[0]['text'], '乙')

    def test_no_flip_does_not_retry_and_empty_is_diagnosed(self):
        boxes = Boxes([self.box], [dict(status='kept')])
        engine = Engine([[('', 0.0)]], flip=False)
        result = self.run_boxes(engine, boxes)
        self.assertEqual(result, [])
        self.assertEqual(result.detections[0]['status'], 'empty')
        self.assertFalse(result.detections[0]['retried'])
        self.assertEqual(len(engine.seen), 1)

    def test_result_diagnostics_are_independent_and_propagated(self):
        first = recognize.RecognizeResult()
        first.detections.append({})
        self.assertEqual(recognize.RecognizeResult().detections, [])
        raw = recognize.BoxRecognizeList([dict(status='kept', bbox=[1, 2, 3, 4])])
        raw.append((self.box, '甲', .9))
        adapter = recognize.RapidOcrAdapter()
        with patch.object(adapter, '_infer_with_backend', return_value=(raw, 'ndlocr_deimv2')), \
             patch.object(recognize, '_image_size', return_value=(30, 100)):
            result = adapter.recognize('unused', 'page')
        self.assertEqual(result.detections, raw.detections)
        self.assertIsNot(result.detections[0], raw.detections[0])


if __name__ == '__main__':
    unittest.main()
