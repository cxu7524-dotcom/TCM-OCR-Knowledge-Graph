import sys
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ocr.layout_v2.engine import LayoutConfig, analyze_layout
from ocr.layout_v2.schema import LayoutResult, Region
from ocr.layout_v2.stages import build_halves


class Detector:
    metadata = {}
    def detect(self, image, page_id):
        return []


class SegmentationEngineTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((20, 20, 3), np.uint8)
        self.stage8 = {'status': 'completed', 'errors': [], 'halves': [[0, 20]],
                       'records': [{'group_id': 'g', 'main_bbox': [1, 1, 19, 19]}],
                       'extra_evidence': {'retained': True}}
        self.half = build_halves('p', 20, 20, self.stage8)[0]
        box = [1, 1, 9, 19]
        quad = [[1, 1], [9, 1], [9, 19], [1, 19]]
        common = dict(bbox=box, quad=quad, deskew_bbox=box, layout_bbox=box,
                      half_page_id=self.half.half_page_id, transform_id=self.half.transform_id)
        self.column = Region(region_id='column', region_type='column', **common)
        self.segment = Region(region_id='segment', region_type='main', ink_bbox=box, crop_bbox=box,
                              evidence={'deskew_ink_bbox': box, 'deskew_crop_bbox': box,
                                        'ink_quad': quad, 'crop_quad': quad}, **common)
        self.index = [{'region_id': 'segment', 'half_page_id': self.half.half_page_id,
                       'region_type': 'main', 'deskew_crop_bbox': box, 'crop_quad': quad,
                       'transform_id': self.half.transform_id}]

    def test_modes_and_cache(self):
        for mode in ('split', 'protect'):
            with self.subTest(mode=mode):
                corrected = np.ones((20, 20, 3), np.uint8)
                geometry = {'mode': 'deim', 'leaves': []}
                caches = []
                def build(*args, corrected_cache):
                    self.assertEqual(corrected_cache, {})
                    corrected_cache[self.half.half_page_id] = corrected
                    caches.append(corrected_cache)
                    return [self.half], [self.column], geometry
                segment = Mock(return_value=([self.segment], self.index, {'status': 'completed'}))
                module = types.ModuleType('ocr.layout_v2.segmentation')
                module.segment_page = segment
                with patch.dict(sys.modules, {'ocr.layout_v2.segmentation': module}), \
                     patch('ocr.layout_v2.engine.build_geometry', side_effect=build) as builder, \
                     patch('ocr.layout_v2.engine.detect_stage8_geometry', return_value=self.stage8):
                    result = analyze_layout(self.image, LayoutConfig(segmentation_mode=mode), detector=Detector(), page_id='p')
                builder.assert_called_once()
                segment.assert_called_once()
                args, kwargs = segment.call_args
                self.assertEqual(args[:4], ('p', [self.half], [self.column], geometry))
                self.assertIs(args[4], caches[0])
                self.assertIs(args[4][self.half.half_page_id], corrected)
                self.assertEqual(kwargs, {'protect': mode == 'protect'})
                self.assertEqual(result.stage8, self.stage8)
                self.assertEqual(result.candidates, [self.column, self.segment])
                self.assertEqual(result.crop_index, self.index)
                self.assertEqual(result.geometry['segmentation'], {'status': 'completed'})
                self.assertEqual((result.regions, result.reading_order, result.status), ([], [], 'partial'))
                self.assertEqual(result.engine_version, 'layout-v2/0.5.0')
                self.assertIn('structure_not_implemented', result.issues)
                self.assertNotIn('segmentation_not_implemented', result.issues)
                self.assertEqual(LayoutResult.from_json(result.to_json()).to_dict(), result.to_dict())
                self.assertNotIn('corrected_cache', result.to_json())

    def test_default_off(self):
        with patch('ocr.layout_v2.engine.build_geometry', return_value=([self.half], [self.column], {'mode': 'deim'})) as build, \
             patch('ocr.layout_v2.engine.detect_stage8_geometry', return_value=self.stage8):
            result = analyze_layout(self.image, detector=Detector(), page_id='p')
        self.assertEqual(build.call_args.kwargs, {})
        self.assertEqual(result.engine_version, 'layout-v2/0.4.0')
        self.assertNotIn('segmentation_mode', result.config)
        self.assertEqual([r.region_type for r in result.candidates], ['main', 'column'])
        self.assertIn('segmentation_not_implemented', result.issues)

    def test_invalid_configuration(self):
        for mode, geometry in [('bad', 'deim'), (None, 'deim'), ('split', 'half'), ('protect', 'off')]:
            with self.subTest(mode=mode, geometry=geometry), self.assertRaises(ValueError):
                analyze_layout(self.image, LayoutConfig(segmentation_mode=mode, geometry_mode=geometry), detector=Detector())

    def test_failures_do_not_fallback(self):
        module = types.ModuleType('ocr.layout_v2.segmentation')
        module.segment_page = Mock(side_effect=RuntimeError('segmentation error'))
        with patch.dict(sys.modules, {'ocr.layout_v2.segmentation': module}), \
             patch('ocr.layout_v2.engine.detect_stage8_geometry', return_value=self.stage8), \
             patch('ocr.layout_v2.engine.build_geometry', return_value=([self.half], [self.column], {'mode': 'deim'})):
            result = analyze_layout(self.image, LayoutConfig(segmentation_mode='split'), detector=Detector(), page_id='p')
        self.assertEqual(result.candidates, [self.column])
        self.assertEqual(result.crop_index, [])
        self.assertEqual(result.audit['segment_regions_status'], 'failed')
        self.assertEqual(result.audit['errors'][-1]['stage'], 'segment_regions')
        self.assertNotIn('segmentation', result.geometry)
        with patch('ocr.layout_v2.engine.detect_stage8_geometry', return_value=self.stage8), \
             patch('ocr.layout_v2.engine.build_geometry', side_effect=RuntimeError('geometry error')):
            result = analyze_layout(self.image, LayoutConfig(segmentation_mode='protect'), detector=Detector(), page_id='p')
        self.assertEqual(result.candidates, [])
        self.assertEqual(result.crop_index, [])
        self.assertEqual(result.audit['segment_regions_status'], 'skipped_geometry_failed')
        self.assertIn('build_geometry_failed', result.issues)
        self.assertEqual(result.audit['errors'][-1]['stage'], 'build_geometry')


if __name__ == '__main__':
    unittest.main()
