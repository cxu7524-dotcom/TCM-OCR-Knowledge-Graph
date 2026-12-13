import unittest
from unittest.mock import patch

import numpy as np

from ocr.column_segments import ColumnSegment, ColumnSegmentAnalysis
from ocr.spaced_read import read_spaced


class SpacedReadTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((260, 100, 3), 255, dtype=np.uint8)
        self.bbox = [20, 10, 60, 230]

    def analysis(self):
        return ColumnSegmentAnalysis(
            40, 220, 0, 40, 40,
            [ColumnSegment('large', 0, 70, 0, 40),
             ColumnSegment('dual_track', 100, 150, 0, 40,
                           right_box=(20, 100, 40, 150),
                           left_box=(0, 100, 20, 150)),
             ColumnSegment('large', 180, 210, 0, 40)],
            np.zeros((220, 40), dtype=np.uint8))

    @patch('ocr.spaced_read._bands')
    @patch('ocr.spaced_read.recognize_crop')
    @patch('ocr.spaced_read.segment_column')
    def test_detection_prefix_and_dual_order(self, segment, recognize, bands):
        segment.return_value = self.analysis()
        bands.side_effect = [[(0, 70)], [(0, 30)]]
        # A confident single character cannot replace a two-character prefix.
        recognize.side_effect = [('甲', .99), ('甲乙', .82), ('丙', .9),
                                 ('丁', .8), ('戊', .7)]
        detections = [dict(bbox=[21, 10, 59, 80], score=.9, status='suppressed')]
        result = read_spaced(self.image, self.bbox, detections, 'line')
        self.assertEqual(result['text'], '甲乙丙丁戊')
        self.assertEqual([s['seg_type'] for s in result['segments']],
                         ['large', 'dual_right', 'dual_left', 'large'])
        self.assertEqual(result['segments'][0]['bbox'], [21, 10, 59, 80])
        self.assertEqual(result['segments'][1]['bbox'], [40, 110, 60, 160])
        self.assertEqual(result['segments'][1]['group_id'], result['segments'][2]['group_id'])
        self.assertEqual([s['order'] for s in result['segments']], list(range(4)))
        self.assertAlmostEqual(result['conf'], .808)

    def test_short_prefix_preserves_two_characters_only_with_corroboration(self):
        for initial, det_width, raw_text, raw_conf, expected in [
                ('甲乙', 38, '甲乙', .6675, '甲乙'),
                ('甲乙', 38, '甲乙', .60, '甲乙'),
                ('甲乙', 38, '甲乙', .599, '甲'),
                ('甲丙', 38, '甲乙', .6675, '甲'),
                (None, 38, '甲乙', .6675, '甲'),
                ('甲乙', 40, '甲乙', .6675, '甲')]:
            with self.subTest(initial=initial, width=det_width,
                              raw_text=raw_text, raw_conf=raw_conf):
                analysis = self.analysis()
                analysis.segments[0] = ColumnSegment('large', 0, 55, 0, 40)
                detection = dict(bbox=[20, 10, 20+det_width, 65], score=.9)
                if initial is not None:
                    detection['text'] = initial
                with patch('ocr.spaced_read.segment_column', return_value=analysis), \
                     patch('ocr.spaced_read._bands', side_effect=[[(0, 55)], [(0, 30)]]), \
                     patch('ocr.spaced_read.recognize_crop', side_effect=[
                         (raw_text, raw_conf), ('甲', .9813), ('丙', .8),
                         ('丁', .8), ('戊', .8)]):
                    result = read_spaced(self.image, self.bbox, [detection], 'line')
                self.assertEqual(result['segments'][0]['text'], expected)

    @patch('ocr.spaced_read._bands')
    @patch('ocr.spaced_read.recognize_crop')
    @patch('ocr.spaced_read.segment_column')
    def test_wrong_height_and_neighbor_detection_are_ignored(self, segment, recognize, bands):
        segment.return_value = self.analysis()
        bands.side_effect = [[(0, 70)], [(0, 30)]]
        recognize.side_effect = [('甲乙', .8), ('丙', .8), ('丁', .8), ('戊', .8)]
        detections = [dict(bbox=[20, 10, 60, 40], score=.99, status='kept'),
                      dict(bbox=[60, 10, 100, 80], score=.99, status='kept')]
        result = read_spaced(self.image, self.bbox, detections, 'line')
        self.assertEqual(result['segments'][0]['bbox'], [20, 10, 60, 80])
        self.assertEqual(recognize.call_count, 4)

    @patch('ocr.spaced_read.recognize_crop')
    @patch('ocr.spaced_read.segment_column')
    def test_requires_sparse_mixed_column(self, segment, recognize):
        analysis = self.analysis()
        analysis.segments = [ColumnSegment('large', 0, 40, 0, 40),
                             ColumnSegment('large', 80, 120, 0, 40)]
        segment.return_value = analysis
        self.assertIsNone(read_spaced(self.image, self.bbox, [], 'line'))
        recognize.assert_not_called()

    @patch('ocr.spaced_read._bands', return_value=[(0, 70)])
    @patch('ocr.spaced_read.recognize_crop', return_value=('甲', .99))
    @patch('ocr.spaced_read.segment_column')
    def test_incomplete_multichar_prefix_fails(self, segment, recognize, bands):
        segment.return_value = self.analysis()
        detections = [dict(bbox=[20, 10, 60, 80], score=.9, status='kept')]
        self.assertIsNone(read_spaced(self.image, self.bbox, detections, 'line'))

    @patch('ocr.spaced_read._bands')
    @patch('ocr.spaced_read.recognize_crop')
    @patch('ocr.spaced_read.segment_column')
    def test_separated_large_glyphs_are_read_individually(self, segment, recognize, bands):
        analysis = self.analysis()
        analysis.segments[0] = ColumnSegment('large', 0, 100, 0, 40)
        analysis.segments[1] = ColumnSegment('dual_track', 130, 170, 0, 40,
                                             right_box=(20, 130, 40, 170),
                                             left_box=(0, 130, 20, 170))
        segment.return_value = analysis
        bands.side_effect = [[(0, 35), (65, 100)], [(0, 30)]]
        recognize.side_effect = [('甲', .8), ('乙', .8), ('丙', .8), ('丁', .8), ('戊', .8)]
        result = read_spaced(self.image, self.bbox, [], 'line')
        self.assertEqual(result['text'], '甲乙丙丁戊')
        self.assertEqual(result['segments'][0]['bbox'], [20, 10, 60, 45])
        self.assertEqual(result['segments'][1]['bbox'], [20, 75, 60, 110])

    @patch('ocr.spaced_read._bands')
    @patch('ocr.spaced_read.recognize_crop')
    @patch('ocr.spaced_read.segment_column')
    def test_prefix_detection_overflow_is_clipped(self, segment, recognize, bands):
        segment.return_value = self.analysis()
        bands.side_effect = [[(0, 70)], [(0, 30)]]
        recognize.side_effect = [('甲乙', .9), ('甲乙', .8), ('丙', .8),
                                 ('丁', .8), ('戊', .8)]
        detections = [dict(bbox=[18, 8, 62, 80], score=.9)]
        result = read_spaced(self.image, self.bbox, detections, 'line')
        self.assertEqual(result['segments'][0]['bbox'], [20, 10, 60, 80])
        self.assertEqual(recognize.call_args_list[0].args[0].shape[:2], (40, 70))

    @patch('ocr.spaced_read._bands')
    @patch('ocr.spaced_read.recognize_crop')
    @patch('ocr.spaced_read.segment_column')
    def test_prefix_detection_excess_overflow_is_ignored(self, segment, recognize, bands):
        segment.return_value = self.analysis()
        bands.side_effect = [[(0, 70)], [(0, 30)]]
        recognize.side_effect = [('甲乙', .8), ('丙', .8), ('丁', .8), ('戊', .8)]
        result = read_spaced(self.image, self.bbox,
                             [dict(bbox=[20, 7, 60, 80], score=.9)], 'line')
        self.assertEqual(result['segments'][0]['bbox'], [20, 10, 60, 80])
        self.assertEqual(recognize.call_count, 4)

    @patch('ocr.spaced_read.prepare_track_crop', side_effect=lambda part, **kwargs: part)
    @patch('ocr.spaced_read._bands')
    @patch('ocr.spaced_read.recognize_crop')
    @patch('ocr.spaced_read.segment_column')
    def test_weak_ink_candidate_is_prepared_and_can_add_one_character(
            self, segment, recognize, bands, prepare):
        analysis = self.analysis()
        analysis.segments[-1] = ColumnSegment('large', 170, 250, 0, 40)
        analysis.clean_bw = np.zeros((250, 40), dtype=np.uint8)
        segment.return_value = analysis
        bands.side_effect = [[(0, 70)], [(0, 80)]]
        self.image[180:260, 20:60] = 240
        recognize.side_effect = [('甲乙', .8), ('丙', .8), ('丁', .8),
                                 ('戊己', .646), ('庚戊己', .640)]
        result = read_spaced(self.image, [20, 10, 60, 260], [], 'line')
        self.assertEqual(result['segments'][-1]['text'], '庚戊己')
        self.assertEqual(result['segments'][-1]['conf'], .640)
        self.assertTrue(np.all(prepare.call_args_list[-1].args[0] == 195))
        self.assertEqual(prepare.call_args_list[-1].kwargs,
                         {'is_small': False, 'thin_mode': 'none'})

    def test_weak_ink_candidate_guards(self):
        for base_conf, candidate, height in [
                (.646, ('庚戊己', .59), 80), (.8, ('庚戊己', .69), 80),
                (.646, ('庚戊辛', .7), 80), (.646, ('庚辛戊己', .7), 80),
                (.646, ('戊己!', .7), 80), (.646, ('庚戊己', .7), 60)]:
            with self.subTest(candidate=candidate, height=height, base_conf=base_conf):
                analysis = self.analysis()
                analysis.segments[-1] = ColumnSegment('large', 160, 160+height, 0, 40)
                analysis.clean_bw = np.zeros((250, 40), dtype=np.uint8)
                with patch('ocr.spaced_read.segment_column', return_value=analysis), \
                     patch('ocr.spaced_read._bands', side_effect=[[(0, 70)], [(0, height)]]), \
                     patch('ocr.spaced_read.recognize_crop', side_effect=[
                         ('甲乙', .8), ('丙', .8), ('丁', .8), ('戊己', base_conf), candidate]):
                    result = read_spaced(self.image, [20, 10, 60, 260], [], 'line')
                self.assertEqual(result['segments'][-1]['text'], '戊己')

    @patch('ocr.spaced_read._bands')
    @patch('ocr.spaced_read.recognize_crop')
    @patch('ocr.spaced_read.segment_column')
    def test_confident_complete_large_does_not_try_enhancement(self, segment, recognize, bands):
        segment.return_value = self.analysis()
        bands.side_effect = [[(0, 70)], [(0, 30)]]
        recognize.side_effect = [('甲乙', .8), ('丙', .8), ('丁', .8), ('戊', .8)]
        result = read_spaced(self.image, self.bbox, [], 'line')
        self.assertEqual(result['segments'][-1]['text'], '戊')
        self.assertEqual(recognize.call_count, 4)

    def _verified_prefix(self, whole=('甲丙', .799), last=('丙', .417),
                         base=('甲乙', .91), lexicon=(), long_changes=None,
                         prefix_box=None):
        prefix_box = prefix_box or [20, 10, 60, 80]
        long_det = dict(bbox=[20, 10, 60, 230], parent_bbox=prefix_box,
                        status='suppressed', role='long')
        if long_changes:
            long_det.update(long_changes)
        detections = [dict(bbox=prefix_box, score=.9), long_det]
        analysis = self.analysis()
        with patch('ocr.spaced_read.segment_column', return_value=analysis), \
             patch('ocr.spaced_read._bands', side_effect=[[(0, 70)], [(0, 30)]]), \
             patch('ocr.spaced_read.load_tcm_lexicon', return_value=frozenset(lexicon)), \
             patch('ocr.spaced_read.recognize_crop', side_effect=[
                 base, base, whole, last, ('丁', .8), ('戊', .8), ('己', .8)]) as rec:
            result = read_spaced(self.image, self.bbox, detections, 'line')
        return result, rec

    def test_recovered_prefix_last_character_requires_independent_agreement(self):
        result, rec = self._verified_prefix()
        prefix = result['segments'][0]
        self.assertEqual(prefix['text'], '甲丙')
        self.assertEqual(prefix['conf'], .799)
        self.assertEqual(prefix['bbox'], [20, 10, 60, 80])
        evidence = prefix['last_char_verification']
        self.assertEqual(evidence['original']['text'], '甲乙')
        self.assertEqual(evidence['inset']['bbox'], [23, 10, 57, 80])
        self.assertEqual(evidence['last_char']['bbox'], [20, 45, 60, 80])
        self.assertEqual(evidence['last_char']['conf'], .417)
        # The landscape single-character crop is padded without rotation.
        self.assertEqual(rec.call_args_list[3].args[0].shape[:2], (43, 48))

    def test_last_character_verification_guards(self):
        cases = [
            (('甲丙', .749), ('丙', .9)),
            (('甲丙', .759), ('丙', .9)),  # Difference exceeds .15.
            (('丁丙', .8), ('丙', .9)),
            (('甲乙', .8), ('乙', .9)),
            (('甲丙', .8), ('丁', .9)),
            (('甲丙', .8), ('丙丁', .9)),
        ]
        for whole, last in cases:
            with self.subTest(whole=whole, last=last):
                result, _ = self._verified_prefix(whole=whole, last=last)
                self.assertEqual(result['segments'][0]['text'], '甲乙')
                self.assertIn('last_char_verification', result['segments'][0])

    def test_last_character_verification_requires_recovery_and_no_exact_lexicon_hit(self):
        for changes, lexicon in [({'status': 'kept'}, ()),
                                 ({'role': 'duplicate'}, ()),
                                 ({'bbox': [60, 10, 100, 230]}, ()),
                                 ({'parent_bbox': [60, 10, 100, 80]}, ()),
                                 ({}, ('甲乙',))]:
            with self.subTest(changes=changes, lexicon=lexicon):
                # Without verification, the next two reads are the dual tracks.
                result, rec = self._verified_prefix(long_changes=changes, lexicon=lexicon)
                self.assertEqual(result['segments'][0]['text'], '甲乙')
                self.assertNotIn('last_char_verification', result['segments'][0])
                self.assertEqual(rec.call_count, 5)


if __name__ == '__main__':
    unittest.main()
