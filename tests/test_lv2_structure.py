"""Stage 6 contract tests. No external corpus is required for the unit suite."""
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ocr.layout_v2 import (LayoutConfig, LayoutResult, analyze_layout,
                           configured_engine, iter_reading_leaves, reading_plan)
from ocr.layout_v2.crops import extract_crop
from ocr.layout_v2.schema import Region
from ocr.layout_v2.stages import build_halves
from ocr.layout_v2.structure import build_structure
from ocr.layout_v2.validation import validate_layout


class StructureTests(unittest.TestCase):
    def sample(self):
        result = LayoutResult('p', 'hash', 200, 100)
        result.halves = build_halves('p', 200, 100, {'halves': [[0, 100], [100, 200]]})

        def add(key, kind, col, x, y, **kw):
            half = result.halves[int(x >= 100)]
            result.candidates.append(Region(
                key, kind, [x, y, x+10, y+10], half_page_id=half.half_page_id,
                transform_id=half.transform_id, physical_column_id=col,
                evidence={'column_y': [y, y+10]}, **kw))

        add('a', 'column', None, 180, 1)
        add('b', 'column', None, 120, 2)
        add('c', 'column', None, 80, 3)
        add('m', 'main', 'a', 180, 10)
        add('n', 'main', 'a', 180, 30)
        add('d', 'double', 'a', 180, 50, group_id='d', right_id='r', left_id='l')
        add('r', 'right', 'a', 185, 54, group_id='d', parent_region_id='d')
        add('l', 'left', 'a', 175, 50, group_id='d', parent_region_id='d')
        add('first', 'single_right', 'b', 120, 5)
        add('last', 'main', 'b', 120, 60)
        add('other', 'single_unknown', 'c', 80, 1)
        result.crop_index = [{'region_id': k} for k in ('m', 'n', 'r', 'l', 'first', 'last')]
        return result

    def test_order_ownership_stable_promotion(self):
        reference = None
        for i in range(12):
            page = self.sample()
            random.Random(i).shuffle(page.candidates)
            build_structure(page)
            validate_layout(page)
            validate_layout(LayoutResult.from_json(page.to_json()))
            self.assertFalse(page.candidates)
            self.assertEqual(page.reading_order, ['m', 'n', 'd', 'r', 'l', 'first', 'last', 'other'])
            by_id = {r.region_id: r for r in page.regions}
            self.assertEqual(by_id['d'].parent_region_id, 'n')
            self.assertIsNone(by_id['first'].parent_region_id)
            self.assertIn('leading_small_without_same_column_main', by_id['first'].pending_reasons)
            self.assertEqual(by_id['first'].evidence['previous_column_main_candidate'], 'n')
            self.assertNotIn('previous_column_main_candidate', by_id['other'].evidence)
            self.assertEqual([r.region_id for r in iter_reading_leaves(page)],
                             ['m', 'n', 'r', 'l', 'first', 'last'])
            self.assertEqual(list(reading_plan(page))[-1][1], 'direction_unknown')
            if reference is None:
                reference = page.to_json()
            self.assertEqual(page.to_json(), reference)

    def test_incomplete_and_unassigned(self):
        for remove, state in [('r', 'missing_right'), ('l', 'missing_left'), ('rl', 'missing_both')]:
            page = self.sample()
            page.candidates = [r for r in page.candidates if r.region_id not in set(remove)]
            page.crop_index = [e for e in page.crop_index if e['region_id'] not in set(remove)]
            idx = {r.region_id: r for r in page.candidates}
            idx['first'].physical_column_id = None
            for key in remove:
                setattr(idx['d'], idx[key].region_type + '_id' if key in idx else
                        ('right_id' if key == 'r' else 'left_id'), None)
            build_structure(page)
            validate_layout(page)
            self.assertIn('missing_reliable_track', idx['d'].pending_reasons)
            self.assertIn('unassigned_physical_column', idx['first'].pending_reasons)
            self.assertEqual(dict((r.region_id, s) for r, s in reading_plan(page))['d'], state)
            self.assertFalse({'d', 'l', 'r'} & {r.region_id for r in iter_reading_leaves(page)})

    def test_reject_duplicates_cycles_swaps_dangling_cross_set(self):
        for defect in range(5):
            page = self.sample()
            build_structure(page)
            idx = {r.region_id: r for r in page.regions}
            if defect == 0:
                page.candidates.append(idx['m'])
            elif defect == 1:
                idx['n'].parent_region_id = 'd'
            elif defect == 2:
                idx['l'].bbox, idx['r'].bbox = idx['r'].bbox, idx['l'].bbox
            elif defect == 3:
                idx['d'].right_id = 'unseen'
            else:
                page.candidates.append(Region('q', 'main', [0, 0, 5, 5], physical_column_id='a'))
            with self.assertRaises(ValueError):
                validate_layout(page)


class IntegrationTests(unittest.TestCase):
    def test_config_and_legacy_isolation(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(configured_engine(), 'legacy')
            os.environ['TCM_OCR_LAYOUT_ENGINE'] = 'v2'
            self.assertEqual(configured_engine(), 'v2')
            self.assertEqual(LayoutConfig().segmentation_mode, 'off')
            os.environ['TCM_OCR_LAYOUT_ENGINE'] = 'unknown'
            with self.assertRaises(ValueError):
                configured_engine()
        class Fake:
            def detect(self, *_):
                return []
        with patch('ocr.layout_v2.engine.build_geometry', return_value=([], [], {})), \
                patch('ocr.layout_v2.segmentation.segment_page', return_value=([], [], {})), \
                patch('ocr.layout_v2.m1.runtime.load') as load:
            for mode in ('off', 'split', 'protect'):
                config = LayoutConfig(segmentation_mode=mode, stage8_enabled=False, m1_model_path='absent')
                page = analyze_layout(np.zeros((18, 20, 3), np.uint8), config, detector=Fake())
                self.assertNotIn('m1_model_path', page.config)
                self.assertEqual(page.engine_version, 'layout-v2/0.4.0' if mode == 'off' else 'layout-v2/0.5.0')
            load.assert_not_called()

    def test_native_main_crop_half_edge_rounding(self):
        from ocr.layout_v2.m1.geometry import build
        image = np.arange(60*30*3, dtype=np.uint8).reshape(60, 30, 3)
        half = build_halves('x', 30, 60, {'halves': [[0, 30]]})[0]
        mask = np.ones(image.shape[:2], bool)
        col = dict(id='column', half=half.to_dict(), forward=half.forward, inverse=half.inverse,
                   width=30, height=60, image_width=30, image_height=60, valid=60, reject=False,
                   box=[0, 0, 30, 60])
        result = build(dict(page_id='x', image_sha256='x', image_width=30, image_height=60),
                       [col], {0: (mask, mask, ~mask)},
                       {0: [dict(type='main', y0=3, y1=52, confidence=1)]}, None)
        build_structure(result)
        validate_layout(result)
        np.testing.assert_array_equal(extract_crop(image, half, result.crop_index[0]), image[3:52])

    def test_guard_chunk_and_identity(self):
        from ocr.layout_v2.m1.guard import reject
        from ocr.layout_v2.m1.runtime import chunked, load, validate_input
        self.assertTrue(reject(1, 65, 100))
        self.assertTrue(reject(80, 126, 100))
        self.assertFalse(reject(1, 64, 100))
        x = np.zeros((1, 1, 3073, 64), np.float32)
        valid = np.ones((1, 3073), bool)
        x[0, 0, :, 0] = np.arange(3073)
        sizes = []
        def forward(a, v):
            sizes.append(a.shape[2])
            validate_input(a, v)
            return a[:, :, :, 0]
        np.testing.assert_array_equal(chunked(forward, x, valid), x[:, :, :, 0])
        self.assertEqual(sizes, [1152, 1280, 1153, 129])
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / 'fake.onnx'
            fake.write_bytes(b'not signed')
            with self.assertRaises(ValueError):
                load(fake)
        if Path(LayoutConfig().m1_model_path).exists():
            model, info = load(LayoutConfig().m1_model_path)
            self.assertEqual(info['fold'], 1)
            self.assertIs(model, load(LayoutConfig().m1_model_path)[0])
            x /= 3073
            np.testing.assert_allclose(model.run(x, valid), chunked(model.run, x, valid), atol=1e-4)

