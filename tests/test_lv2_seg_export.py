import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from ocr.layout_v2 import __main__ as cli
from ocr.layout_v2.schema import HalfPage, LayoutResult, Region


class SegExportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.image = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)
        ok, data = cv2.imencode('.png', self.image)
        self.assertTrue(ok)
        self.path = self.root / 'image.png'
        self.path.write_bytes(data.tobytes())
        self.digest = hashlib.sha256(data.tobytes()).hexdigest()
        identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        self.half = HalfPage('h', 't', [0, 0, 16, 12], [16, 12], [16, 12],
                             identity, identity, identity, identity)
        self.quad = [[2, 3], [8, 3], [8, 9], [2, 9]]
        self.region = Region('region-1', 'main', [2, 3, 8, 9], quad=self.quad,
                             layout_bbox=[2, 3, 8, 9], ink_bbox=[2, 3, 8, 9],
                             crop_bbox=[2, 3, 8, 9], deskew_bbox=[2, 3, 8, 9],
                             half_page_id='h', transform_id='t',
                             evidence={'deskew_ink_bbox': [2, 3, 8, 9],
                                       'deskew_crop_bbox': [2, 3, 8, 9],
                                       'ink_quad': self.quad, 'crop_quad': self.quad})
        self.entry = dict(region_id='region-1', half_page_id='h', transform_id='t',
                          region_type='main', deskew_crop_bbox=[2, 3, 8, 9], crop_quad=self.quad)

    def result(self):
        return LayoutResult('p', self.digest, 16, 12, halves=[self.half],
                            stage8={'evidence': {'preserved': [1, 2]}},
                            candidates=[self.region], regions=[], reading_order=[],
                            crop_index=[self.entry], audit={'errors': []})

    def test_layer_geometry_and_legacy(self):
        q = self.quad
        cq = [[1, 2], [9, 2], [9, 10], [1, 10]]
        items = [dict(region_id='c', region_type='column', bbox=[0, 0, 10, 10], quad=q, half_page_id='h'),
                 dict(region_id='m', region_type='main', bbox=[0, 0, 10, 10], quad=q),
                 dict(region_id='d', region_type='double', bbox=[0, 0, 10, 10], quad=q,
                      right_id='r', left_id='l', evidence={'stage8_id': 'old'}),
                 dict(region_id='r', region_type='right', bbox=[5, 0, 10, 10], crop_bbox=[4, 0, 10, 10], quad=q, evidence={'crop_quad': cq}),
                 dict(region_id='l', region_type='left', bbox=[0, 0, 5, 10], crop_bbox=[0, 0, 6, 10], quad=cq, evidence={'crop_quad': q}),
                 dict(region_id='b', region_type='blank', bbox=[0, 0, 1, 1]),
                 dict(region_id='u', region_type='unknown', bbox=[0, 0, 1, 1])]
        column, main, double = cli._layer(items)
        self.assertEqual((column['polygon'], column['half_page_id'], main['polygon']), (q, 'h', q))
        self.assertEqual((double['stage8_id'], double['right_bbox'], double['left_crop_bbox']),
                         ('old', [5, 0, 10, 10], [0, 0, 6, 10]))
        self.assertEqual((double['polygon'], double['right_polygon'], double['left_polygon'],
                          double['right_crop_polygon'], double['left_crop_polygon']), (q, q, cq, cq, q))

    def test_enabled_exports_registered_pixels_and_preserves_native(self):
        for mode in ('split', 'protect'):
            out = self.root / mode
            with patch.object(cli, 'LayoutConfig', side_effect=lambda **kw: SimpleNamespace(model_path='mock', **kw)) as config, \
                 patch.object(cli, 'create_detector', return_value=object()), \
                 patch.object(cli, 'analyze_layout', return_value=self.result()) as analyze:
                self.assertEqual(cli.main(['--image', str(self.path), '--out', str(out), '--segmentation-mode', mode]), 0)
            self.assertEqual(config.call_args.kwargs['segmentation_mode'], mode)
            self.assertEqual(analyze.call_count, 1)
            page = out / '0001'
            native = json.loads((page / 'layout.json').read_text(encoding='utf-8'))
            self.assertEqual(native, self.result().to_dict())
            self.assertEqual(json.loads((page / 'crops.json').read_text(encoding='utf-8')), [self.entry])
            exported = cv2.imdecode(np.frombuffer((page / 'crops' / 'region-1.png').read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(exported, self.image[3:9, 2:8])
            prediction = json.loads((out / 'predictions.json').read_text(encoding='utf-8'))['pages'][0]
            self.assertEqual(prediction['candidates'][0]['polygon'], self.quad)
            self.assertEqual(prediction['regions'], [])
            self.assertEqual(json.loads((out / 'summary.json').read_text(encoding='utf-8'))['visualization_image_reads'], 1)

    def test_crop_path_safety_and_exclusive_write(self):
        for bad in ('../escape', 'a/b', 'a\\b', 'CON', 'LPT1', 'a.png', ''):
            with self.subTest(bad=bad):
                result = self.result().to_dict()
                result['crop_index'][0]['region_id'] = bad
                with self.assertRaises(ValueError):
                    cli._visualizations(self.path, result, self.root / 'overlay.png', self.root / 'detector.png', 'split')
                (self.root / 'overlay.png').unlink()
                (self.root / 'detector.png').unlink()
        cropdir = self.root / 'crops'
        cropdir.mkdir()
        existing = cropdir / 'region-1.png'
        existing.write_bytes(b'keep')
        with self.assertRaises(FileExistsError):
            cli._visualizations(self.path, self.result().to_dict(), self.root / 'overlay.png', self.root / 'detector.png', 'protect')
        self.assertEqual(existing.read_bytes(), b'keep')

    def test_off_uses_legacy_constructor_and_no_crops(self):
        out = self.root / 'off'
        with patch.object(cli, 'LayoutConfig', side_effect=lambda **kw: SimpleNamespace(model_path='mock', **kw)) as config, \
             patch.object(cli, 'create_detector', return_value=object()), \
             patch.object(cli, 'analyze_layout', return_value=self.result()):
            self.assertEqual(cli.main(['--image', str(self.path), '--out', str(out)]), 0)
        self.assertNotIn('segmentation_mode', config.call_args.kwargs)
        self.assertFalse((out / '0001' / 'crops').exists())
        with self.assertRaises(SystemExit):
            cli.main(['--image', str(self.path), '--out', str(self.root / 'invalid'), '--geometry-mode', 'off', '--segmentation-mode', 'split'])
        self.assertFalse((self.root / 'invalid').exists())


if __name__ == '__main__':
    unittest.main()
