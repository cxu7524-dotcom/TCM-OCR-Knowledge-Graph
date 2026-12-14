import json
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

from ocr.layout_v2 import stage8


class Stage8GeometryTests(unittest.TestCase):
    def test_blank_page_and_independence(self):
        result = stage8.detect_stage8_geometry(np.full((180, 160, 3), 255, np.uint8), 'blank')
        self.assertEqual(result['status'], 'completed', result['errors'])
        self.assertEqual(result['records'], [])
        self.assertEqual(result['all_proposals'], [])
        self.assertTrue(result['halves'])
        self.assertTrue(result['effective']['options']['auto_joint'])
        json.dumps(result, allow_nan=False)

    def test_import_independence_in_fresh_process(self):
        code = """\
import sys
import numpy as np
from ocr.layout_v2 import stage8
result = stage8.detect_stage8_geometry(np.full((180, 160, 3), 255, np.uint8), 'blank')
assert result['status'] == 'completed', result['errors']
forbidden = ('ocr.dual_track', 'ocr.pipeline', 'ocr.recognize', 'ocr.mixed')
assert not any(name in sys.modules for name in forbidden), [n for n in forbidden if n in sys.modules]
"""
        subprocess.run([sys.executable, '-B', '-X', 'utf8', '-c', code], check=True)

    def test_repeated_image_is_identical(self):
        image = np.full((180, 160, 3), 255, np.uint8)
        image[30:150, 50:55] = 0
        image[45:130, 90:96] = 0
        first = stage8.detect_stage8_geometry(image, 'p')
        second = stage8.detect_stage8_geometry(image, 'p')
        self.assertEqual(first['status'], 'completed', first['errors'])
        self.assertEqual(first, second)
        self.assertNotIn('timing_s', first['plan'])

    def test_plan_timing_does_not_affect_result(self):
        image = np.full((180, 160, 3), 255, np.uint8)
        original = stage8.plan_page
        timings = iter([1.0, 2.0])

        def plan_with_timing(*args, **kwargs):
            plan = original(*args, **kwargs)
            plan.timing_s = next(timings)
            return plan

        with patch.object(stage8, 'plan_page', side_effect=plan_with_timing):
            first = stage8.detect_stage8_geometry(image, 'p')
            second = stage8.detect_stage8_geometry(image, 'p')
        self.assertEqual(first['status'], 'completed', first['errors'])
        self.assertEqual(first, second)

    def test_pending_candidate_and_filtered_proposal(self):
        image = np.full((180, 160, 3), 255, np.uint8)
        group = {'group_id': 'p#g', 'page_id': 'p', 'region_id': 'p#slot',
                 'group_bbox': [40, 40, 70, 100], 'right_bbox': [56, 40, 70, 100],
                 'left_bbox': [40, 40, 54, 100], 'main_bbox': [43, 20, 67, 35],
                 'region_source': 'slot_split', 'evidence': {'valley_x': 55}}
        rejected = dict(group, group_id='p#rejected')
        detection = {'regions': [{'region_id': 'p#slot', 'bbox': [30, 50, 80, 180]}],
                     'groups': [group], 'all_proposals': [group, rejected], 'slot_audit': []}
        def select(d8, ink, components, H, gray, scale, audit):
            audit.append({'kind': 'insufficient_pair_shape_support', 'group_id': 'p#rejected'})
            group['scale_used'] = {'H': 20}
            return [group]
        with patch.object(stage8, 'detect', return_value=detection), patch.object(
                stage8.stage8_core, 'select_stage8_groups', side_effect=select):
            result = stage8.detect_stage8_geometry(image, 'p')
        self.assertEqual(result['status'], 'completed', result['errors'])
        self.assertEqual(len(result['all_proposals']), 2)
        self.assertEqual(result['audit'][0]['group_id'], 'p#rejected')
        rec = result['records'][0]
        self.assertTrue(rec['pending_reasons'])
        self.assertTrue(rec['low_confidence'])
        self.assertEqual(rec['main_bbox'], group['main_bbox'])
        self.assertEqual(rec['seam_x'], 55)
        self.assertEqual(rec['group_bbox'], rec['after']['group_bbox'])
        json.dumps(result, allow_nan=False)

    def test_failures_are_explicit(self):
        result = stage8.detect_stage8_geometry(np.zeros((5, 5), np.uint8), 'bad')
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['errors'][0]['stage'], 'input')
        for page_id in ('', '   '):
            with self.subTest(page_id=page_id):
                result = stage8.detect_stage8_geometry(np.full((5, 5, 3), 255, np.uint8), page_id)
                self.assertEqual(result['status'], 'failed')
                self.assertEqual(result['errors'][0]['stage'], 'input')
                self.assertEqual(result['errors'][0]['reason'], 'ValueError')
        with patch.object(stage8, 'detect', side_effect=RuntimeError('test failure')):
            result = stage8.detect_stage8_geometry(np.full((180, 160, 3), 255, np.uint8), 'p')
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['errors'][0]['stage'], 'detect')
        self.assertEqual(result['errors'][0]['detail'], 'test failure')


if __name__ == '__main__':
    unittest.main()

