import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from ocr.layout_v2.detector import Detector, parse_outputs


def arrays(labels, boxes, scores, counts=None):
    return [np.array([labels]), np.array([boxes], dtype=float), np.array([scores]), np.array([counts if counts is not None else [0]*len(labels)])]


class ParseTests(unittest.TestCase):
    def test_evidence(self):
        data = arrays([2, 3, 2, 1, 2, 2, 0], [[10,10,30,30], [10,10,30,30], [12,12,28,28], [0,0,20,20], [40,40,50,50], [0,0,3,9], [1,1,8,8]], [.9,.8,.7,.95,.25,.6,.5], [3,4,5,6,7,8,9])
        rows = parse_outputs(data, 'p', (100,100), (100,100))
        self.assertEqual([r['raw_index'] for r in rows], list(range(7)))
        self.assertEqual([r['char_count'] for r in rows], list(range(3,10)))
        self.assertEqual((rows[0]['class_index'], rows[0]['class_name']), (1,'line_main'))
        self.assertEqual((rows[6]['class_index'], rows[6]['class_name']), (-1,'-1'))
        self.assertEqual([r['status'] for r in rows], ['kept','suppressed','suppressed','ineligible','ineligible','ineligible','ineligible'])
        self.assertEqual([rows[1]['relation'], rows[2]['relation']], ['exact_duplicate','nested'])
        self.assertEqual(rows[1]['role'], 'duplicate')
        self.assertEqual(rows[2]['parent_id'], rows[0]['detection_id'])
        self.assertIn('non_line', rows[3]['reasons'])
        self.assertIn('low_confidence', rows[4]['reasons'])
        self.assertIn('small_or_degenerate', rows[5]['reasons'])
        self.assertEqual(len({r['detection_id'] for r in rows}), 7)
        self.assertEqual(rows, parse_outputs(data, 'p', (100,100), (100,100)))

    def test_crop(self):
        data = arrays([2], [[-1.2,1.1,70.3,90]], [.9])
        row = parse_outputs(data, 'p', (200,300), (100,100), source='crop', window=(20,30,120,80))[0]
        self.assertEqual(row['model_box'], [-1.2,1.1,70.3,90.0])
        self.assertEqual(row['box'], [20.0,31.1,90.3,80.0])
        self.assertEqual(row['bbox'], [20,31,91,80])
        self.assertEqual(row['offset'], [20,30])
        other = parse_outputs(data, 'p', (200,300), (100,100), source='crop', window=(21,30,121,80))[0]
        self.assertNotEqual(row['detection_id'], other['detection_id'])

    def test_invalid(self):
        for data in (arrays([2], [[0,0,float('nan'),8]], [.9]), arrays([2], [[0,0,8,8]], [float('inf')]), arrays([2.5], [[0,0,8,8]], [.9]), [np.array([[2,3]]), np.zeros((1,1,4)), np.ones((1,2)), np.ones((1,2))]):
            with self.subTest(data=data), self.assertRaises(ValueError):
                parse_outputs(data, 'p', (100,100), (100,100))

    def test_nms_equality(self):
        rows = parse_outputs(arrays([2,3], [[0,0,10,10],[0,0,5,10]], [.8,.8]), 'p', (100,100), (100,100), iou=.5, overlap=1)
        self.assertEqual(rows[1]['status'], 'suppressed')
        self.assertEqual(rows[1]['parent_id'], rows[0]['detection_id'])
        self.assertEqual(rows[1]['role'], 'child')


class DetectorTests(unittest.TestCase):
    def test_one_run(self):
        def node(name, shape): return SimpleNamespace(name=name, shape=shape, type='tensor(float)')
        class Session:
            calls = 0
            def get_inputs(self): return [node('images',['N',3,100,100]), node('orig_target_sizes',['N',2])]
            def get_outputs(self): return [node(x,['N',1200]) for x in ('labels','boxes','scores','char_count')]
            def run(self, names, feeds):
                self.calls += 1
                self.names, self.feeds = names, feeds
                return arrays([2]*1200, [[0,0,10,10]]*1200, [.1]*1200)
        session = Session()
        class Legacy:
            def __init__(self, *args):
                self.session = session
                self.input_height = self.input_width = 100
            def preprocess(self, image): return np.zeros((1,3,100,100), dtype=np.float32),100,100,100
        with patch('ocr.layout_v2.detector.DeimV2Detector', Legacy), patch('pathlib.Path.open', return_value=io.BytesIO(b'model')):
            detector = Detector('fake.onnx')
        rows = detector.detect(np.zeros((100,100,3), dtype=np.uint8), 'page')
        self.assertEqual(len(rows), 1200)
        self.assertEqual(session.calls, 1)
        self.assertEqual(session.names, ['labels','boxes','scores','char_count'])
        self.assertEqual(session.feeds['orig_target_sizes'].tolist(), [[100,100]])
        self.assertEqual(detector.metadata['sha256'], '9372c470eeadd5ecd9c3c74c2b3cb633f8e2f2fad799250a0f70d652b6b825e4')
        self.assertEqual(detector.metadata['inputs'][0]['shape'], ['N',3,100,100])

    def test_bad_names(self):
        class Legacy:
            def __init__(self, *args): self.session = SimpleNamespace(get_inputs=lambda: [], get_outputs=lambda: [])
        with patch('ocr.layout_v2.detector.DeimV2Detector', Legacy), patch('pathlib.Path.open', return_value=io.BytesIO(b'model')):
            with self.assertRaises(ValueError): Detector('fake.onnx')

if __name__ == '__main__': unittest.main()
