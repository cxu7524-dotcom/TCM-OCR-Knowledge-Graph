"""Layout-to-recognition contract, synthetic pixels only."""
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from app.schemas import OCRResult
from ocr import layout_v2_ocr as consumer, pipeline
from ocr.layout_v2 import LayoutResult
from ocr.layout_v2.schema import Region
from ocr.layout_v2.stages import build_halves
from ocr.layout_v2.structure import build_structure


class DispatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'crop.png'
        self.a = np.arange(120*80*3, dtype=np.uint8).reshape(120, 80, 3)
        data = cv2.imencode('.png', self.a)[1].tobytes()
        self.path.write_bytes(data)
        page = self.page = LayoutResult('p', hashlib.sha256(data).hexdigest(), 80, 120)
        page.halves = build_halves('p', 80, 120, {'halves': [[0, 80]]})
        h = page.halves[0]

        def add(key, kind, x, y, height=10, **kw):
            box = [x, y, x+10, y+height]
            refs = dict(half_page_id=h.half_page_id, transform_id=h.transform_id)
            page.candidates.append(Region(key, kind, box, **refs, **kw,
                physical_column_id='c' if key != 'c' else None, evidence={'column_y': [y, y+height]}))
            if kind not in ('double', 'column'):
                page.crop_index.append(dict(region_id=key, region_type=kind, **refs,
                    deskew_crop_bbox=box, crop_quad=[[x,y],[x+10,y],[x+10,y+height],[x,y+height]]))

        add('c', 'column', 30, 0)
        add('m', 'main', 30, 0, 25)
        add('d', 'double', 30, 26, group_id='d', right_id='r', left_id='l')
        add('r', 'right', 40, 26, group_id='d', parent_region_id='d')
        add('l', 'left', 30, 26, group_id='d', parent_region_id='d')
        add('s', 'single_left', 30, 40, pending_reasons=['check'])
        add('t', 'single_right', 40, 51, 24)
        add('u', 'single_unknown', 30, 76)
        add('z', 'double', 30, 88, group_id='z')
        build_structure(page)
        page.status = 'partial'
        self.enterContext(patch.dict(os.environ, TCM_OCR_LAYOUT_ENGINE='v2'))
        self.enterContext(patch.object(consumer, '_detector'))
        self.model = self.enterContext(patch.object(consumer, '_require_model', return_value='frozen'))
        self.enterContext(patch.object(consumer, 'analyze_layout', return_value=page))
        self.enterContext(patch.object(pipeline, '_write_review_queue', return_value='isolated'))
        self.rec = self.enterContext(patch.object(consumer.recognition, 'recognize_crop', return_value=('書', .99)))
        self.backend = self.enterContext(patch.object(consumer.recognition, 'get_adapter'))
        self.backend.return_value = (unittest.mock.Mock(), [])
        self.backend.return_value[0].name = 'rapidocr'

    def call_page(self):
        return pipeline.run_ocr(str(self.path), 'p', 'rapidocr')

    def test_consume_partial_orientation_and_refs(self):
        out = self.call_page()
        detail = out.layout.detail
        self.assertEqual(detail['status'], 'partial')
        self.assertEqual(detail['states'], dict(ready=4, review=1, direction_unknown=1, missing_both=1))
        self.assertEqual([b.evidence_role for b in out.blocks], ['main','right','left','single_left','single_right'])
        self.assertEqual(self.rec.call_count, 5)
        for call, expected in zip(self.rec.call_args_list, [
            np.rot90(self.a[:25,30:40]), self.a[26:36,40:50], self.a[26:36,30:40],
            self.a[40:50,30:40], np.rot90(self.a[51:75,40:50])]):
            np.testing.assert_array_equal(call.args[0], expected)
            self.assertTrue(call.args[0].flags.c_contiguous)
            self.assertEqual(call.kwargs['min_conf'], 0)
        self.assertEqual(out.blocks[1].parent_block_ref, out.blocks[0].block_ref)
        self.assertIsNone(out.dual_track_evidence)
        self.assertFalse(out.validate())
        data = json.loads(json.dumps(out.to_dict()))
        self.assertEqual(OCRResult.from_dict(data).to_dict(), data)

    def test_filtered_parent_no_dangling_reference(self):
        self.rec.side_effect = [('文', .05), ('甲', .9), ('',0), RuntimeError('failed'), ('乙',.9)]
        out = self.call_page()
        self.assertEqual([b.parent_block_ref for b in out.blocks], ['', ''])
        self.assertEqual(out.layout.detail['counts'], dict(low_conf=1,accepted=2,raw_empty=1,failed=1,skipped=2))

    def test_incomplete_and_missing_crop(self):
        parent = next(r for r in self.page.regions if r.region_id=='d')
        for side in ('left', 'right'):
            field = side+'_id'
            prev = getattr(parent, field)
            setattr(parent, field, None)
            self.page.crop_index = [e for e in self.page.crop_index if e['region_id']!='s']
            states = self.call_page().layout.detail['states']
            self.assertIn('missing_'+side, states)
            self.assertIn('incomplete_group', states)
            self.assertIn('missing_crop', states)
            setattr(parent, field, prev)
        self.page.crop_index.clear()
        self.assertEqual(self.call_page().layout.detail['status'], 'no_consumable_leaf')

    def test_explicit_failures(self):
        self.model.side_effect = RuntimeError('no model')
        self.assertEqual(self.call_page().layout.detail['status'], 'recognizer_load_failed')
        self.page.issues.append('detector_failed')
        self.assertEqual(self.call_page().layout.detail['status'], 'layout_failed')
        self.rec.assert_not_called()

    def test_masked_exception(self):
        def swallowed(*a, **k):
            logging.getLogger('ocr.recognize').warning('Crop OCR failed: synthetic')
            return '', 0.
        self.rec.side_effect = swallowed
        self.assertEqual(self.call_page().layout.detail['status'], 'inference_failed')

    def test_legacy_and_invalid(self):
        with patch.object(pipeline, '_legacy_ocr') as old:
            os.environ.pop('TCM_OCR_LAYOUT_ENGINE')
            self.call_page()
            old.assert_called_once()
            os.environ['TCM_OCR_LAYOUT_ENGINE'] = 'invalid'
            with self.assertRaises(ValueError):
                self.call_page()
            os.environ['TCM_OCR_LAYOUT_ENGINE'] = 'v2'
            with patch.object(pipeline, 'CONFIG') as conf:
                conf.ocr.backend = 'stub'
                pipeline.run_ocr(str(self.path))
            self.backend.assert_not_called()
            self.backend.return_value[0].available.return_value = False
            self.call_page()
            self.assertEqual(old.call_count, 3)
        self.rec.assert_not_called()

    def test_fresh_import_legacy(self):
        code = """import sys,os
os.environ.pop('TCM_OCR_LAYOUT_ENGINE',None)
from ocr.pipeline import run_ocr
run_ocr(backend='stub')
assert not any(k.startswith(('ocr.layout_v2.m1','ocr.layout_v2_ocr')) for k in sys.modules)
"""
        subprocess.run([sys.executable, '-B', '-c', code], check=True, cwd=Path(__file__).resolve().parents[1])

    def test_safe_cut(self):
        img = np.full((500,30,3),255,np.uint8)
        img[::2,8:20] = 0
        cuts = consumer._cuts(img,'main')
        self.assertGreater(len(cuts), 2)
        self.assertTrue(all(img[y].min()==255 for y in cuts[1:-1]))
        self.assertEqual(consumer._cuts(img,'left'), [0,500])
        img[1::2,3:6] = 0
        self.assertEqual(consumer._cuts(img,'main'), [0,500])

