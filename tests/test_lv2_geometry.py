import copy
import json
import unittest
from unittest.mock import patch

import numpy as np

from ocr.layout_v2 import geometry
from ocr.layout_v2.schema import HalfPage, LayoutResult
from ocr.layout_v2.validation import validate_layout


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((100, 200, 3), 255, np.uint8)
        self.leaves = [
            {'side': 'right', 'bbox': [100, 0, 200, 100], 'frame': [105, 5, 195, 95], 'evidence': {'frame': 'test'}},
            {'side': 'left', 'bbox': [0, 0, 100, 100], 'frame': None, 'evidence': {'frame': 'missing'}},
        ]
        self.detections = [
            {'detection_id': 'cross', 'raw_index': 7, 'status': 'kept', 'box': [90, 10, 110, 80],
             'class_id': 2, 'score': 0.9, 'extra': {'large': [1, 2, 3]}},
            {'detection_id': 'suppressed', 'raw_index': 8, 'status': 'suppressed', 'box': [120, 10, 130, 80]},
            {'detection_id': 'zero', 'status': 'ineligible', 'box': [1, 1, 1, 5]},
        ]
        self.stage8 = {'records': [{'group_id': 'g', 'group_bbox': [90, 20, 120, 70],
                                    'right_bbox': [105, 20, 120, 70], 'left_bbox': [90, 20, 100, 70],
                                    'main_bbox': None, 'other': {'keep': 1}}]}

    def rotated(self, image, leaf, detections, page_id, enabled=True):
        x = leaf['bbox'][0]
        # An affine rotation with padding; its inverse maps a corner of the
        # proposed rectangle beyond the original leaf.
        a = [[1, 0, -x], [0, 1, 0], [0, 0, 1]]
        b = [[0.8, -0.6, 60], [0.6, 0.8, 0], [0, 0, 1]]
        f = np.array(b) @ np.array(a)
        half = HalfPage(leaf['side'], 't-' + leaf['side'], leaf['bbox'], [200, 100], [140, 140],
                        a, b, f.tolist(), np.linalg.inv(f).tolist())
        return half, np.full((140, 140, 3), 255, np.uint8), {'frame': [0, 0, 140, 140] if leaf['frame'] else None, 'enabled': enabled}

    def test_projection_rotation_and_validation(self):
        original = copy.deepcopy((self.detections, self.stage8, self.leaves))
        model_evidence = {'mode': 'deim', 'detail': {'value': 3}}
        result = {'columns': [{'bbox': [40, 10, 120, 120], 'center': 80, 'width': 80,
                               'seam': 80, 'evidence': {'source': 'rules'}, 'uncertainty': ['empty']}],
                  'evidence': model_evidence}
        with patch.object(geometry.frames, 'locate_frames', return_value=self.leaves), \
             patch.object(geometry.deskew, 'deskew_half', side_effect=self.rotated), \
             patch.object(geometry.rules, 'find_rules', return_value=[]), \
             patch.object(geometry.columns, 'recover_columns', return_value=result):
            halves, cols, data = geometry.build_geometry(self.image, 'p', self.detections, self.stage8)
            again = geometry.build_geometry(self.image, 'p', self.detections, self.stage8)
        self.assertEqual((halves, cols, data), again)
        self.assertEqual(original, (self.detections, self.stage8, self.leaves))
        self.assertEqual(data['degenerate_detections'], 1)
        self.assertEqual([x['side'] for x in data['leaves']], ['right', 'left'])
        self.assertEqual(data['leaves'][0]['detections'][0]['clipped_original_box'], [100, 10, 110, 80])
        self.assertEqual(data['leaves'][1]['detections'][0]['clipped_original_box'], [90, 10, 100, 80])
        self.assertEqual(data['leaves'][0]['detections'][1]['detection_id'], 'suppressed')
        for leaf in data['leaves']:
            for projected in leaf['detections']:
                source = self.detections[projected['input_index']]
                self.assertEqual(projected['detection_id'], source['detection_id'])
                self.assertEqual(projected['status'], source['status'])
                self.assertNotIn('original', projected)
                self.assertNotIn('raw_index', projected)
                self.assertNotIn('extra', projected)
                self.assertEqual(len(projected['quad']), 4)
        self.assertEqual(data['leaves'][0]['detections'][0]['class_id'], 2)
        self.assertEqual(data['leaves'][0]['detections'][0]['score'], 0.9)
        for leaf in data['leaves']:
            group = leaf['groups'][0]
            self.assertEqual(group['original'], self.stage8['records'][group['input_index']])
            self.assertEqual(group['group_id'], 'g')
            self.assertNotIn('other', group)
            self.assertEqual(len(group['quads']['group_bbox']), 4)
        self.assertEqual(data['leaves'][0]['evidence'], model_evidence)
        box = cols[0].deskew_bbox
        evidence = cols[0].evidence
        shrink = evidence['geometry_shrink']
        self.assertLess(shrink['factor'], 1)
        self.assertEqual(shrink['reason'], 'outside_leaf')
        self.assertEqual(shrink['original_deskew_bbox'], result['columns'][0]['bbox'])
        self.assertAlmostEqual(evidence['center'], (box[0] + box[2]) / 2)
        self.assertAlmostEqual(evidence['width'], box[2] - box[0])
        self.assertAlmostEqual(evidence['seam'], box[0] + shrink['factor'] * (80 - 40))
        self.assertEqual(cols[0].pending_reasons, ['empty'])
        self.assertEqual(len(cols), 1)
        validate_layout(LayoutResult('p', 'sha', 200, 100, halves=halves, regions=cols))
        json.dumps(data, allow_nan=False)

    def test_mode_isolation(self):
        calls = []
        def recover(image, frame, rule_values, det, groups, mode, side=None):
            calls.append((mode, rule_values, det, groups, side))
            return {'columns': [], 'evidence': {'mode': mode}}
        with patch.object(geometry.frames, 'locate_frames', return_value=self.leaves), \
             patch.object(geometry.deskew, 'deskew_half', wraps=self.rotated) as ds, \
             patch.object(geometry.rules, 'find_rules', return_value=[{'x': 2}]) as fr, \
             patch.object(geometry.columns, 'recover_columns', side_effect=recover):
            for mode in ('half', 'deskew', 'rules', 'scale', 'deim'):
                geometry.build_geometry(self.image, 'p', self.detections, self.stage8, mode)
        self.assertEqual(fr.call_count, 3)
        for i, mode in enumerate(('half', 'deskew', 'rules', 'scale', 'deim')):
            self.assertEqual(ds.call_args_list[i*2].kwargs['enabled'], mode != 'half')
            self.assertEqual(len(ds.call_args_list[i*2].args[2]), 1 if mode == 'deim' else 0)
            _, rule_values, det, groups, side = calls[i]
            self.assertEqual(side, 'right')
            self.assertEqual(bool(rule_values), mode in ('rules', 'scale', 'deim'))
            self.assertEqual(bool(det), mode == 'deim')
            self.assertEqual(bool(groups), mode in ('scale', 'deim'))
        with self.assertRaises(ValueError):
            geometry.build_geometry(self.image, 'p', [], {}, 'bad')

    def test_corrected_cache_preserves_images_and_old_result(self):
        images = {}
        def deskew_once(image, leaf, detections, page_id, enabled=True):
            half, corrected, evidence = self.rotated(image, leaf, detections, page_id, enabled)
            images[half.half_page_id] = corrected
            return half, corrected, evidence

        with patch.object(geometry.frames, 'locate_frames', return_value=self.leaves), \
             patch.object(geometry.deskew, 'deskew_half', side_effect=deskew_once) as ds, \
             patch.object(geometry.rules, 'find_rules', return_value=[]), \
             patch.object(geometry.columns, 'recover_columns',
                          return_value={'columns': [], 'evidence': {}}):
            old = geometry.build_geometry(self.image, 'p', self.detections, self.stage8)
            ds.reset_mock()
            cache = {}
            result = geometry.build_geometry(self.image, 'p', self.detections, self.stage8,
                                             corrected_cache=cache)
        self.assertEqual(ds.call_count, 2)
        self.assertEqual(result, old)
        self.assertEqual(set(cache), {half.half_page_id for half in result[0]})
        self.assertEqual(set(cache), {leaf['half_page_id'] for leaf in result[2]['leaves']})
        for half in result[0]:
            self.assertIs(cache[half.half_page_id], images[half.half_page_id])
            self.assertEqual(cache[half.half_page_id].shape, (140, 140, 3))
        json.dumps(result[2], allow_nan=False)
        for half in result[0]:
            half.to_json()

    def test_corrected_cache_rejects_invalid_and_is_atomic_on_error(self):
        occupied = {'existing': object()}
        with self.assertRaises(ValueError):
            geometry.build_geometry(self.image, 'p', [], {}, corrected_cache=occupied)
        self.assertEqual(len(occupied), 1)
        with self.assertRaises(TypeError):
            geometry.build_geometry(self.image, 'p', [], {}, corrected_cache=[])

        def fail_second(image, leaf, detections, page_id, enabled=True):
            if leaf['side'] == 'left':
                raise RuntimeError('second leaf failed')
            return self.rotated(image, leaf, detections, page_id, enabled)

        cache = {}
        with patch.object(geometry.frames, 'locate_frames', return_value=self.leaves), \
             patch.object(geometry.deskew, 'deskew_half', side_effect=fail_second), \
             patch.object(geometry.rules, 'find_rules', return_value=[]), \
             patch.object(geometry.columns, 'recover_columns',
                          return_value={'columns': [], 'evidence': {}}):
            with self.assertRaises(RuntimeError):
                geometry.build_geometry(self.image, 'p', [], {}, corrected_cache=cache)
        self.assertEqual(cache, {})

        with patch.object(geometry.frames, 'locate_frames', return_value=self.leaves), \
             patch.object(geometry.deskew, 'deskew_half', side_effect=self.rotated), \
             patch.object(geometry.rules, 'find_rules', return_value=[]), \
             patch.object(geometry.columns, 'recover_columns',
                          return_value={'columns': [], 'evidence': {'invalid': float('nan')}}):
            with self.assertRaises(ValueError):
                geometry.build_geometry(self.image, 'p', [], {}, corrected_cache=cache)
        self.assertEqual(cache, {})

    def test_side_is_forwarded_for_all_leaf_types(self):
        leaves = [dict(side=side, bbox=[0, 0, 200, 100], frame=[0, 0, 200, 100], evidence={})
                  for side in ('left', 'right', 'single')]
        with patch.object(geometry.frames, 'locate_frames', return_value=leaves), \
             patch.object(geometry.deskew, 'deskew_half', side_effect=self.rotated), \
             patch.object(geometry.rules, 'find_rules', return_value=[]), \
             patch.object(geometry.columns, 'recover_columns',
                          return_value={'columns': [], 'evidence': {}}) as recover:
            geometry.build_geometry(self.image, 'p', [], {}, 'deim')
        self.assertEqual([call.kwargs['side'] for call in recover.call_args_list],
                         ['left', 'right', 'single'])

    def test_real_column_recovery_on_synthetic_ink(self):
        image = self.image.copy()
        for y in range(15, 85, 8):
            image[y:y+5, 130:136] = 0
            image[y:y+5, 160:166] = 0
        leaf = {'side': 'single', 'bbox': [0, 0, 200, 100],
                'frame': [10, 10, 190, 90], 'evidence': {'frame': 'synthetic'}}
        with patch.object(geometry.frames, 'locate_frames', return_value=[leaf]):
            halves, cols, data = geometry.build_geometry(image, 'p', [], {}, 'half')
        self.assertEqual(len(cols), 2)
        self.assertEqual(data['leaves'][0]['evidence']['projection_count'], 2)
        self.assertTrue(all(c.evidence['source'] == 'ink' for c in cols))
        validate_layout(LayoutResult('p', 'sha', 200, 100, halves=halves, regions=cols))

    def test_real_blank_leaf(self):
        halves, cols, data = geometry.build_geometry(self.image, 'p', [], {}, 'half')
        self.assertEqual(len(halves), 1)
        self.assertEqual(cols, [])
        self.assertIsNone(data['leaves'][0]['frame'])
        validate_layout(LayoutResult('p', 'sha', 200, 100, halves=halves, regions=cols))


if __name__ == '__main__':
    unittest.main()
