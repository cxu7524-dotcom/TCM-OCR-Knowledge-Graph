import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from ocr.layout_v2 import LayoutConfig, LayoutResult, analyze_layout
from ocr.layout_v2.validation import validate_layout
from ocr.layout_v2.detector import Detector


class FakeDetector:
    metadata = {'classes': {1: 'line'}}

    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    def detect(self, image, page_id):
        self.calls += 1
        if self.fail:
            raise RuntimeError('detect failed')
        return [{'page_id': page_id, 'box': [1, 1, 9, 9]}]


def geometry(*args):
    return {'status': 'completed', 'errors': [], 'halves': [[0, 20]], 'records': [
        {'group_id': 'g', 'main_bbox': [1, 1, 19, 19], 'group_bbox': [2, 2, 18, 18],
         'right_bbox': [11, 2, 18, 18], 'left_bbox': [2, 2, 9, 18]}]}


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((20, 20, 3), dtype=np.uint8)

    @patch('ocr.layout_v2.engine.detect_stage8_geometry', side_effect=geometry)
    def test_candidates_roundtrip_and_determinism(self, stage8):
        detector = FakeDetector()
        a = analyze_layout(self.image, detector=detector)
        b = analyze_layout(self.image, detector=detector)
        self.assertEqual(detector.calls, 2)
        self.assertEqual(len(a.candidates), 4)
        self.assertTrue(all(item["crop_bbox"] is None for item in a.crop_index))
        self.assertEqual(a.regions, [])
        self.assertEqual(a.status, 'partial')
        self.assertEqual(a.engine_version, 'layout-v2/0.4.0')
        self.assertEqual((a.audit['counts']['image_read'], a.audit['counts']['image_decode']), (0, 0))
        self.assertEqual(a.audit['detector_metadata']['classes'], {'1': 'line'})
        self.assertEqual(a.to_dict(), LayoutResult.from_json(a.to_json()).to_dict())
        da, db = a.to_dict(), b.to_dict()
        da.pop('audit'); db.pop('audit')
        self.assertEqual(da, db)
        validate_layout(a)

    def test_path_and_invalid_input(self):
        with tempfile.TemporaryDirectory(dir='.') as folder:
            path = Path(folder) / '中文.png'
            ok, encoded = cv2.imencode('.png', self.image)
            self.assertTrue(ok)
            path.write_bytes(encoded.tobytes())
            result = analyze_layout(path, LayoutConfig(stage8_enabled=False), detector=FakeDetector())
            self.assertEqual(result.image_sha256, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(result.audit['image_hash_kind'], 'file_bytes_sha256')
            self.assertEqual((result.audit['counts']['image_read'], result.audit['counts']['image_decode']), (1, 1))
            path.write_bytes(b'bad')
            with self.assertRaises(ValueError):
                analyze_layout(path, detector=FakeDetector())
            path.write_bytes(b'')
            with self.assertRaises(ValueError):
                analyze_layout(path, detector=FakeDetector())
        for bad in (np.zeros((0, 2, 3), np.uint8), np.zeros((2, 2), np.uint8), np.zeros((2, 2, 3), np.float32)):
            with self.assertRaises(ValueError):
                analyze_layout(bad, detector=FakeDetector())

    @patch('ocr.layout_v2.engine.detect_stage8_geometry', side_effect=RuntimeError('stage failed'))
    def test_failures_are_visible(self, stage8):
        result = analyze_layout(self.image, detector=FakeDetector(fail=True))
        self.assertEqual(result.stage8['status'], 'failed')
        self.assertEqual(result.status, 'failed')
        self.assertEqual(len(result.audit['errors']), 2)
        self.assertIn('detector_failed', result.issues)
        self.assertIn('stage8_failed', result.issues)
        self.assertEqual(result.to_dict(), LayoutResult.from_json(result.to_json()).to_dict())

    @patch('ocr.layout_v2.engine.detect_stage8_geometry', return_value={'status': 'partial', 'errors': [{'reason': 'group'}], 'records': [], 'halves': []})
    def test_partial_stage8(self, stage8):
        result = analyze_layout(self.image, detector=FakeDetector())
        self.assertIn('stage8_partial', result.issues)
        self.assertEqual(result.stage8['errors'][0]['reason'], 'group')


    @patch('ocr.layout_v2.engine.detect_stage8_geometry')
    def test_failed_stage_with_valid_geometry_retains_partial(self, stage8):
        stage8.return_value = geometry()
        stage8.return_value.update(status='failed', errors=[{'stage': 'stage8', 'reason': 'incomplete'}])
        result = analyze_layout(self.image, detector=FakeDetector(fail=True))
        self.assertEqual(result.status, 'partial')
        self.assertEqual(len(result.candidates), 4)
        self.assertEqual(len(result.audit['errors']), 2)

    def test_disabled_stage_and_detector_failure(self):
        result = analyze_layout(self.image, LayoutConfig(stage8_enabled=False), detector=FakeDetector(fail=True))
        self.assertEqual(result.status, 'failed')
        self.assertEqual(result.audit['counts']['stage8_geometry'], 0)
        self.assertEqual(result.audit['errors'][0]['stage'], 'detector')

    @patch('ocr.layout_v2.engine.detect_stage8_geometry', side_effect=geometry)
    def test_detector_failure_with_geometry_is_partial(self, stage8):
        result = analyze_layout(self.image, detector=FakeDetector(fail=True))
        self.assertEqual(result.status, 'partial')
        self.assertEqual(len(result.candidates), 4)
        self.assertEqual(result.audit['errors'][0]['stage'], 'detector')

    @patch('ocr.layout_v2.engine.detect_stage8_geometry', side_effect=RuntimeError('stage failed'))
    def test_stage_failure_with_detector_is_partial(self, stage8):
        result = analyze_layout(self.image, detector=FakeDetector())
        self.assertEqual(result.status, 'partial')
        self.assertEqual(result.audit['errors'][0]['stage'], 'stage8')

    @patch('ocr.layout_v2.engine.detect_stage8_geometry')
    def test_invalid_region_raises(self, stage8):
        stage8.return_value = geometry()
        stage8.return_value['records'][0]['main_bbox'] = [-1, 1, 19, 19]
        with self.assertRaisesRegex(ValueError, 'box must'):
            analyze_layout(self.image, detector=FakeDetector())

    @patch('ocr.layout_v2.engine.validate_layout', side_effect=RuntimeError('validation failed'))
    def test_validation_exceptions_propagate(self, validation):
        with self.assertRaisesRegex(RuntimeError, 'validation failed'):
            analyze_layout(self.image, LayoutConfig(stage8_enabled=False), detector=FakeDetector())

    def test_invalid_configs(self):
        cases = [
            {'stage8_enabled': 1}, {'stage8_enabled': 'false'},
            {'confidence': float('nan')}, {'iou': float('inf')},
            {'overlap': -0.1}, {'confidence': 1.1}, {'iou': True},
            {'confidence': '0.2'}, {'stage8_config': []},
            {'stage8_config': {'x': float('nan')}}, {'stage8_config': {'x': object()}}, {'stage8_config': {object(): 1}},
            {'model_path': ''},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                analyze_layout(self.image, LayoutConfig(**kwargs), detector=FakeDetector())

    def test_injected_real_detector_must_match(self):
        detector = Detector.__new__(Detector)
        detector.confidence, detector.iou, detector.overlap = 0.25, 0.5, 0.85
        detector.metadata = {'model_path': str(Path('model.onnx').resolve()),
                             'thresholds': {'confidence': 0.25, 'iou': 0.5, 'overlap': 0.85}}
        config = LayoutConfig(model_path='other.onnx', stage8_enabled=False)
        with self.assertRaisesRegex(ValueError, 'do not match'):
            analyze_layout(self.image, config, detector=detector)
        config.model_path = 'model.onnx'
        config.iou = 0.4
        with self.assertRaisesRegex(ValueError, 'do not match'):
            analyze_layout(self.image, config, detector=detector)
        config.iou = 0.5
        with patch.object(Detector, 'detect', return_value=[]) as detect:
            result = analyze_layout(self.image, config, detector=detector)
        self.assertEqual(result.status, 'partial')
        self.assertEqual(detect.call_count, 1)
        detector.metadata['thresholds']['iou'] = 0.4
        with self.assertRaisesRegex(ValueError, 'do not match'):
            analyze_layout(self.image, config, detector=detector)


class GeometryIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((20, 20, 3), dtype=np.uint8)

    @patch('ocr.layout_v2.engine.detect_stage8_geometry', side_effect=geometry)
    @patch('ocr.layout_v2.engine.build_geometry')
    def test_geometry_once_and_json(self, build, stage8):
        from ocr.layout_v2.schema import Region
        from ocr.layout_v2.__main__ import _layer
        quad = [[1, 1], [9, 1], [9, 19], [1, 19]]
        from ocr.layout_v2.stages import build_halves
        half = build_halves('p', 20, 20, geometry())[0]
        column = Region(region_id='column', region_type='column', bbox=[1, 1, 9, 19], quad=quad,
                        deskew_bbox=[1, 1, 9, 19], half_page_id=half.half_page_id,
                        transform_id=half.transform_id, status='pending')
        build.return_value = ([half], [column], {'mode': 'deim', 'leaves': []})
        detector = FakeDetector()
        result = analyze_layout(self.image, detector=detector, page_id='p')
        self.assertEqual(detector.calls, 1)
        self.assertEqual(stage8.call_count, 1)
        self.assertEqual(build.call_count, 1)
        self.assertIs(build.call_args.args[0], self.image)
        self.assertEqual(build.call_args.args[1:], ('p', result.detections, result.stage8, 'deim'))
        self.assertEqual(result.stage8, geometry())
        self.assertEqual(len(result.candidates), 5)
        self.assertEqual(len(result.crop_index), 3)
        self.assertEqual(result.regions, [])
        self.assertEqual(result.reading_order, [])
        self.assertEqual(result.audit['counts']['build_geometry'], 1)
        self.assertEqual(result.audit['counts']['deskew_applied'], 0)
        self.assertGreaterEqual(result.audit['timings_s']['build_geometry'], 0)
        exported = _layer(result.to_dict()['candidates'])[-1]
        self.assertEqual(exported['polygon'], quad)
        self.assertEqual(exported['half_page_id'], half.half_page_id)
        self.assertEqual(LayoutResult.from_json(result.to_json()).geometry, result.geometry)
        old = result.to_dict()
        del old['geometry']
        self.assertEqual(LayoutResult.from_dict(old).geometry, {})

    @patch('ocr.layout_v2.engine.detect_stage8_geometry', side_effect=geometry)
    @patch('ocr.layout_v2.engine.build_geometry')
    def test_off(self, build, stage8):
        result = analyze_layout(self.image, LayoutConfig(geometry_mode='off'), detector=FakeDetector())
        build.assert_not_called()
        self.assertEqual(len(result.halves), 1)
        self.assertEqual(len(result.candidates), 4)
        self.assertEqual(len(result.crop_index), 3)
        self.assertEqual(result.geometry, {})
        self.assertEqual(result.audit['counts']['build_geometry'], 0)

    def test_modes_and_invalid_mode(self):
        for mode in ('half', 'deskew', 'rules', 'scale', 'deim'):
            with self.subTest(mode=mode), patch('ocr.layout_v2.engine.build_geometry', return_value=([], [], {'mode': mode})) as build:
                result = analyze_layout(self.image, LayoutConfig(geometry_mode=mode, stage8_enabled=False), detector=FakeDetector())
                self.assertEqual(build.call_args.args[-1], mode)
                self.assertEqual(result.geometry['mode'], mode)
        for mode in ('bad', '', None, 1):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                analyze_layout(self.image, LayoutConfig(geometry_mode=mode), detector=FakeDetector())

    @patch('ocr.layout_v2.engine.detect_stage8_geometry', side_effect=geometry)
    @patch('ocr.layout_v2.engine.build_geometry', side_effect=RuntimeError('geometry failed'))
    def test_geometry_failure(self, build, stage8):
        result = analyze_layout(self.image, detector=FakeDetector())
        self.assertIn('build_geometry_failed', result.issues)
        self.assertEqual(result.audit['errors'][-1]['stage'], 'build_geometry')
        self.assertIsNone(result.audit['counts']['deskew_applied'])
        self.assertEqual(len(result.candidates), 4)
        self.assertEqual(result.geometry, {})

    @patch('ocr.layout_v2.engine.detect_stage8_geometry', side_effect=RuntimeError('stage failed'))
    def test_real_geometry_does_not_rescue_failed_evidence(self, stage8):
        result = analyze_layout(self.image, LayoutConfig(geometry_mode='half'), detector=FakeDetector(fail=True))
        self.assertEqual(result.status, 'failed')
        self.assertEqual(result.geometry['mode'], 'half')
        self.assertEqual(result.audit['counts']['build_geometry'], 1)
        self.assertEqual(result.audit['counts']['deskew_applied'], 0)


if __name__ == '__main__':
    unittest.main()

