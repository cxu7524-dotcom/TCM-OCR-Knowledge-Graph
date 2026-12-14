import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from ocr.layout_v2 import __main__ as cli
from ocr.layout_v2.schema import LayoutResult, Region


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.image = self.root / '中文.png'
        _, data = cv2.imencode('.png', np.zeros((40, 60, 3), dtype=np.uint8))
        self.image.write_bytes(data.tobytes())
        self.digest = hashlib.sha256(data.tobytes()).hexdigest()
        self.detector = object()

    def result(self, image, config, *, detector, page_id):
        self.assertIs(detector, self.detector)
        return LayoutResult(page_id=page_id or 'auto', image_sha256=self.digest, image_width=60, image_height=40,
            candidates=[Region('m', 'main', [0, 0, 60, 40]),
                        Region('d', 'double', [0, 0, 60, 40], right_id='r', left_id='l', status='pending', evidence={'stage8_id': 's'}),
                        Region('r', 'right', [30, 0, 60, 40]), Region('l', 'left', [0, 0, 30, 40])],
            regions=[], detections=[{'status': 'ineligible', 'bbox': [2, 2, 10, 10], 'raw_index': 3, 'reasons': ['non_line']}],
            audit={'counts': {'page_detect': 1}, 'errors': []}, crop_index=[{'region_id': 'r'}])

    def run_cli(self, args, effect=None):
        with patch.object(cli, 'create_detector', return_value=self.detector) as create, patch.object(cli, 'analyze_layout', side_effect=effect or self.result) as analyze:
            code = cli.main(args)
        return code, create.call_count, analyze.call_count

    def test_batch(self):
        manifest = self.root / 'manifest.json'
        manifest.write_text(json.dumps({'pages': [dict(page_id=p, image_path=str(self.image), image_sha256=self.digest) for p in ('../a', 'b')]}), encoding='utf-8')
        out = self.root / 'out'
        self.assertEqual(self.run_cli(['--manifest', str(manifest), '--out', str(out)]), (0, 1, 2))
        page = json.loads((out / 'predictions.json').read_text(encoding='utf-8'))['pages'][0]
        self.assertEqual(page['regions'], [])
        self.assertEqual([r['region_type'] for r in page['candidates']], ['main', 'double'])
        double = page['candidates'][1]
        self.assertEqual((double['right_bbox'], double['left_bbox'], double['stage8_id'], double['status']), ([30, 0, 60, 40], [0, 0, 30, 40], 's', 'pending'))
        self.assertTrue((out / '0001' / 'overlay.png').is_file())
        self.assertTrue((out / '0001' / 'detector.png').is_file())
        native = json.loads((out / '0001' / 'layout.json').read_text(encoding='utf-8'))
        self.assertEqual(native['detections'][0]['reasons'], ['non_line'])
        self.assertEqual(native['detections'][0]['status'], 'ineligible')
        self.assertEqual(json.loads((out / '0001' / 'crops.json').read_text(encoding='utf-8')), [{'region_id': 'r'}])
        summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['visualization_image_reads'], 2)
        self.assertEqual(summary['model']['load_count'], 1)
        self.assertEqual(self.run_cli(['--image', str(self.image), '--out', str(out)])[0], 1)

    def test_visualizations_are_independent_and_filter_detections(self):
        result = {
            'halves': [],
            'candidates': [{'bbox': [5, 5, 15, 15], 'region_type': 'main', 'status': 'pending'}],
            'detections': [
                {'bbox': [25, 5, 35, 15], 'status': 'kept', 'class_name': 'line'},
                {'bbox': [45, 5, 55, 15], 'status': 'suppressed'},
                {'bbox': [45, 20, 55, 30], 'status': 'ineligible'},
                {'bbox': [25, 20, 35, 30]},
                {'bbox': [5, 20, 15, 30], 'status': 'Kept'},
                {'bbox': [38, 32, 44, 38], 'status': 'kept', 'raw_index': 7},
            ],
        }
        overlay, detector = self.root / 'overlay.png', self.root / 'detector.png'
        read_bytes = Path.read_bytes
        with patch.object(Path, 'read_bytes', autospec=True, side_effect=read_bytes) as read, \
             patch.object(cli.cv2, 'putText', wraps=cv2.putText) as text:
            cli._visualizations(self.image, result, overlay, detector)
        self.assertEqual(read.call_count, 1)
        labels = [call.args[1] for call in text.call_args_list]
        self.assertTrue(any('PENDING (not final)' in label for label in labels))
        self.assertTrue(any('line' in label for label in labels))
        self.assertTrue(any('raw 7' in label for label in labels))
        self.assertTrue(all(call.args[2][0] >= 60 for call in text.call_args_list))
        def load(path):
            return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        a, b = load(overlay), load(detector)
        self.assertTrue(a[5, 5].any())
        self.assertFalse(b[5, 5].any())
        self.assertTrue(b[5, 25].any())
        self.assertFalse(a[5, 25].any())
        for x, y in ((45, 5), (45, 20), (25, 20), (5, 20)):
            self.assertFalse(a[y, x].any())
            self.assertFalse(b[y, x].any())

    def test_errors(self):
        out = self.root / 'out'
        self.assertEqual(self.run_cli(['--image', str(self.image), '--out', str(out)], ValueError('bad image'))[0], 1)
        summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['pages'][0]['failure']['detail'], 'bad image')
        manifest = self.root / 'manifest.json'
        manifest.write_text(json.dumps({'pages': [dict(page_id='x', image_path=str(self.image), image_sha256='0'*64)]}), encoding='utf-8')
        out2 = self.root / 'out2'
        self.assertEqual(self.run_cli(['--manifest', str(manifest), '--out', str(out2)])[0], 1)
        self.assertEqual(json.loads((out2 / 'predictions.json').read_text(encoding='utf-8'))['pages'], [])
        with patch.object(cli, 'create_detector', side_effect=RuntimeError('load failed')):
            self.assertEqual(cli.main(['--image', str(self.image), '--out', str(self.root / 'out3')]), 1)

    def test_manifest_rejections(self):
        path = self.root / 'manifest.json'
        page = dict(page_id='x', image_path='a', image_sha256='0'*64)
        for content in ('{"pages": [], "extra": 1}', '{"pages": [], "pages": []}', json.dumps({'pages': [dict(page, extra=1)]}), json.dumps({'pages': [page, page]})):
            path.write_text(content, encoding='utf-8')
            self.assertEqual(cli.main(['--manifest', str(path), '--out', str(self.root / 'out')]), 1)
            self.assertFalse((self.root / 'out').exists())


if __name__ == '__main__':
    unittest.main()
