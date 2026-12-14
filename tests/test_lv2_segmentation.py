import copy
import json
import types
import unittest
from unittest.mock import patch

import numpy as np

import ocr.layout_v2 as layout_v2
from ocr.layout_v2.schema import HalfPage, LayoutResult, Region
from ocr.layout_v2.segmentation import segment_page
from ocr.layout_v2.validation import validate_layout, project


class SegmentationTest(unittest.TestCase):
    def setUp(self):
        identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        self.half = HalfPage('half', 'transform', [0, 0, 100, 100], [100, 100], [100, 100],
                             identity, identity, identity, identity)
        self.column = Region('column', 'column', [10, 0, 90, 100],
                             quad=[[10, 0], [90, 0], [90, 100], [10, 100]],
                             deskew_bbox=[10, 0, 90, 100], layout_bbox=[10, 0, 90, 100],
                             half_page_id='half', transform_id='transform')
        self.geometry = {'mode': 'deim', 'leaves': [{'half_page_id': 'half', 'frame': [0, 0, 100, 100],
            'rules': [], 'groups': [{'group_id': 'g', 'group_bbox': [15, 0, 85, 20],
            'main_bbox': None, 'right_bbox': [55, 0, 80, 20], 'left_bbox': [20, 0, 45, 20],
            'original': {'text': 'private'}}], 'detections': [
            {'detection_id': 'd', 'status': 'kept', 'class_name': 'line', 'box': [20, 1, 80, 10], 'score': .9},
            {'detection_id': 'away', 'status': 'kept', 'class_name': 'line', 'box': [0, 0, 2, 2]}]}]}
        self.image = np.zeros((100, 100, 3), np.uint8)
        self.calls = []
        def build(image, frame, rules, columns):
            self.assertEqual(columns, [[10, 0, 90, 100]])
            mask = np.zeros((100, 100), np.uint8)
            mask[2:10, 20:80] = 1
            mask[22:30, 20:80] = 1
            return mask, {'ok': True}
        def classify(mask, col, groups, detections):
            self.calls.append((groups, detections))
            return [self.band('SMALL', 0, 20, 'dual', groups[0]),
                    self.band('LARGE', 20, 40, 'unknown', None),
                    self.band('GAP', 40, 100, 'unknown', None)]
        def split(mask, col, band, protect):
            self.assertTrue(protect)
            return {'seam': 50, 'tracks': {
                'right': {'ink': [55, 2, 80, 10], 'layout': [50, 0, 85, 20], 'crop': [50, 0, 85, 20], 'reasons': []},
                'left': {'ink': [20, 2, 45, 10], 'layout': [15, 0, 50, 20], 'crop': [15, 0, 50, 20], 'reasons': []}},
                'reasons': [], 'evidence': {'protected': True}}
        self.ink = types.SimpleNamespace(build_mask=build)
        self.bands = types.SimpleNamespace(classify_bands=classify)
        self.lanes = types.SimpleNamespace(split_small=split)
        self.patches = patch.multiple(layout_v2, ink=self.ink, bands=self.bands,
                                      lanes=self.lanes, create=True)
        self.patches.start()
        self.addCleanup(self.patches.stop)

    @staticmethod
    def band(state, y0, y1, hint, seed):
        return {'state': state, 'y0': y0, 'y1': y1, 'hint': hint, 'seed': seed,
                'reasons': [], 'evidence': {}}

    def run_page(self):
        return segment_page('page', [self.half], [self.column], self.geometry, {'half': self.image})

    def test_native_geometry_json_and_evidence(self):
        before = copy.deepcopy(self.geometry)
        result, index, diagnostics = self.run_page()
        self.assertEqual(self.geometry, before)
        self.assertEqual([r.region_type for r in result], ['double', 'right', 'left', 'main', 'blank'])
        self.assertEqual([r.region_type for r in result if r.region_id in {i['region_id'] for i in index}], ['right', 'left', 'main'])
        self.assertEqual(diagnostics['leaves'][0]['unassigned']['detections'], ['away'])
        groups, detections = self.calls[0]
        self.assertEqual(set(groups[0]), {'group_id', 'group_bbox', 'main_bbox', 'right_bbox', 'left_bbox'})
        self.assertEqual(set(detections[0]), {'box', 'class_name'})
        page = LayoutResult('page', 'hash', 100, 100, halves=[self.half], candidates=[self.column] + result, crop_index=index)
        validate_layout(page)
        validate_layout(LayoutResult.from_json(page.to_json()))
        self.assertEqual([r.region_id for r in result], [r.region_id for r in self.run_page()[0]])
        for r in result:
            self.assertEqual(project(r.quad, self.half.forward), [[r.deskew_bbox[0], r.deskew_bbox[1]],
                [r.deskew_bbox[2], r.deskew_bbox[1]], [r.deskew_bbox[2], r.deskew_bbox[3]],
                [r.deskew_bbox[0], r.deskew_bbox[3]]])
            self.assertEqual(r.bbox, r.layout_bbox)
            if r.ink_bbox:
                self.assertEqual(r.ink_bbox, r.evidence['deskew_ink_bbox'])
            if r.crop_bbox:
                self.assertEqual(r.crop_bbox, r.evidence['deskew_crop_bbox'])
        json.dumps(diagnostics, allow_nan=False)

    def test_detection_classes_and_unique_assignment(self):
        other = copy.deepcopy(self.column)
        other.region_id = 'other'
        self.ink.build_mask = lambda *args: (np.zeros((100, 100), np.uint8), {})
        names = ['line', 'text_line', 'textline', 'row', 'line_main',
                 'line_note', 'LINE_NOTE_TOCHU']
        detections = [{'detection_id': name, 'status': 'kept', 'class_name': name,
                       'box': [20, 1, 40, 10]} for name in names]
        detections += [
            {'detection_id': name, 'status': status, 'class_name': name, 'box': [20, 1, 40, 10]}
            for name, status in [('line_ad', 'kept'), ('block', 'kept'),
                                 ('line_main', 'ineligible'), ('line_note', 'suppressed')]]
        self.geometry['leaves'][0]['detections'] = detections
        seen = []
        self.bands.classify_bands = lambda mask, col, groups, rows: seen.append(rows) or []
        _, _, diagnostics = segment_page('page', [self.half], [self.column, other],
                                          self.geometry, {'half': self.image})
        self.assertEqual([d['class_name'] for d in seen[0]], names)
        self.assertEqual(seen[1], [])
        self.assertEqual(diagnostics['leaves'][0]['unassigned']['detections'], [])

    def test_single_empty_and_no_seed(self):
        self.bands.classify_bands = lambda *args: [self.band('SMALL', 0, 20, 'single_right', None),
                                                   self.band('LARGE', 40, 50, 'unknown', None)]
        self.lanes.split_small = lambda *args: {'seam': None, 'tracks': {'right': {
            'ink': [55, 2, 80, 10], 'layout': [50, 0, 85, 20], 'crop': [50, 0, 85, 20], 'reasons': ['review']},
            'left': None}, 'reasons': [], 'evidence': {}}
        result, index, _ = self.run_page()
        self.assertEqual([r.region_type for r in result], ['single_right', 'unknown'])
        self.assertIsNone(result[0].evidence['seed_id'])
        self.assertEqual(result[0].evidence['track_evidence'], {})
        self.assertIn('review', result[0].pending_reasons)
        self.assertEqual(len(index), 1)

    def test_track_evidence_serialization_and_isolation(self):
        evidence = {'seed_used': True, 'discarded': [[1, 2, 3, 4]],
                    'touches': ['top'], 'extended': [[5, 6, 7, 8]]}
        expected = copy.deepcopy(evidence)
        for hint in ('dual', 'single_right', 'single_left'):
            with self.subTest(hint=hint):
                band = self.band('SMALL', 0, 20, hint, None)
                band['reasons'] = ['band', 'shared', 'band']
                self.bands.classify_bands = lambda *args: [band]
                tracks = {
                    'right': {'ink': [55, 2, 80, 10], 'layout': [50, 0, 85, 20],
                              'crop': [50, 0, 85, 20], 'reasons': ['shared', 'track', 'track'],
                              'evidence': evidence},
                    'left': {'ink': [20, 2, 45, 10], 'layout': [15, 0, 50, 20],
                             'crop': [15, 0, 50, 20], 'reasons': ['shared', 'track', 'track'],
                             'evidence': evidence}}
                self.lanes.split_small = lambda *args: {
                    'seam': 50, 'tracks': tracks, 'reasons': ['shared', 'split', 'split'],
                    'evidence': {}}
                result, _, _ = self.run_page()
                children = [r for r in result if r.region_type != 'double']
                self.assertEqual(len(children), 2 if hint == 'dual' else 1)
                for child in children:
                    self.assertEqual(child.evidence['track_evidence'], expected)
                    self.assertEqual(child.evidence['reasons'], ['band', 'shared', 'split', 'track'])
                    self.assertEqual(child.pending_reasons, child.evidence['reasons'])
                    self.assertEqual(json.loads(json.dumps(child.to_dict()))['evidence']['track_evidence'], expected)
                children[0].evidence['track_evidence']['discarded'][0][0] = 99
                self.assertEqual(evidence, expected)
                if len(children) == 2:
                    self.assertEqual(children[1].evidence['track_evidence'], expected)
                self.assertNotIn('track_evidence', result[0].evidence if hint == 'dual' else {})

    def test_translated_projection_and_crop(self):
        forward = [[1, 0, -5], [0, 1, -7], [0, 0, 1]]
        inverse = [[1, 0, 5], [0, 1, 7], [0, 0, 1]]
        self.half.bbox = [5, 7, 100, 100]
        self.half.original_to_half = forward
        self.half.forward, self.half.inverse = forward, inverse
        self.column.bbox = [15, 7, 95, 87]
        self.column.layout_bbox = self.column.bbox[:]
        self.column.deskew_bbox = [10, 0, 90, 80]
        self.column.quad = [[15, 7], [95, 7], [95, 87], [15, 87]]
        self.ink.build_mask = lambda *args: (np.pad(np.ones((8, 10), np.uint8), ((22, 70), (20, 70))), {})
        self.bands.classify_bands = lambda *args: [self.band('LARGE', 20, 40, 'unknown', None)]
        result, index, _ = self.run_page()
        r = result[0]
        self.assertEqual(r.bbox, [15, 27, 95, 47])
        self.assertEqual(r.ink_bbox, [25, 29, 35, 37])
        self.assertEqual(r.crop_bbox, [15, 27, 95, 47])
        self.assertEqual(index[0]['crop_quad'], r.evidence['crop_quad'])
        page = LayoutResult('page', 'hash', 100, 100, halves=[self.half], candidates=[self.column] + result)
        validate_layout(LayoutResult.from_json(page.to_json()))

    def test_overlap_unique_and_error_context(self):
        other = copy.deepcopy(self.column)
        other.region_id = 'other'
        other.deskew_bbox = [10, 0, 90, 100]
        self.ink.build_mask = lambda *args: (np.zeros((100, 100), np.uint8), {})
        seen = []
        self.bands.classify_bands = lambda mask, col, groups, detections: seen.append((groups, detections)) or []
        segment_page('page', [self.half], [self.column, other], self.geometry, {'half': self.image})
        self.assertEqual(sum(len(g) for g, _ in seen), 1)
        self.assertEqual(sum(len(d) for _, d in seen), 1)
        self.bands.classify_bands = lambda *args: [self.band('BAD', 0, 1, 'unknown', None)]
        with self.assertRaisesRegex(ValueError, 'column column'):
            self.run_page()


if __name__ == '__main__':
    unittest.main()
