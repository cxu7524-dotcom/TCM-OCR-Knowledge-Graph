import copy
import json
import unittest
from unittest.mock import patch

import numpy as np
from ocr.character_local_read import reread_regions


def region():
    return {'region_id':'r', 'bbox':[0,0,30,40], 'source':'block_bbox',
            'region_type':'vertical_text', 'coordinate_basis':'page_pixels',
            'partial_ranges':[], 'local_gap_candidates':[
                {'bbox':[4,4,12,12], 'source':'raw_ctc_window_replay',
                 'source_region':'r', 'coordinate_basis':'page_pixels'}], 'alignment':[]}


def track(side, bbox, runs):
    return {'side':side, 'bbox':bbox, 'coordinate_basis':'page_pixels',
            'evidence':{'method':'tail_ink_projection_v1'}, 'ink_runs':runs}


class LocalReadTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((40,30,3), 255, np.uint8)
        self.image[4:12,4:12] = 0
        self.r = region()

    def test_default_and_immutable_and_serializable(self):
        before = copy.deepcopy(self.r)
        out = reread_regions(self.image, [self.r], recognize=lambda _: self.fail('called'))
        self.assertEqual(out['calls'], 0)
        self.assertEqual(out['items'][0]['skip_reason'], 'call_budget_exhausted')
        self.assertEqual(self.r, before)
        json.dumps(out, allow_nan=False)

    def test_results_conflict_rejection_and_budget(self):
        responses = iter([('甲',.9), ('乙',.1), ('甲乙',.8)])
        out = reread_regions(self.image,[self.r],max_calls=3,recognize=lambda _: next(responses))
        item = out['items'][0]
        self.assertEqual(out['calls'],3)
        self.assertEqual([v['text'] for v in item['variants']], ['甲','乙','甲乙'])
        self.assertTrue({'conflict','low_confidence','multiple_characters'} <= set(item['reasons']))
        self.assertTrue(item['requires_manual_review'])
        self.assertFalse(item['adopted'])
        self.assertFalse(item['independent_evidence'])

    def test_validation_and_track_mask(self):
        r = region()
        r['tail_tracks'] = [track('right',[5,20,18,30],[[22,12,14]]),
                            track('left',[10,20,22,30],[[22,16,18]])]
        r['local_gap_candidates'][0]['bbox'] = [10,20,18,25]
        self.image[22,12:14] = 10
        self.image[22,16:18] = 20
        crops = []
        with patch('ocr.character_local_read._variants', side_effect=lambda x: [('raw', x)]):
            out = reread_regions(self.image,[r],max_calls=5,recognize=lambda x: (crops.append(x.copy()) or ('甲',.9)))
        self.assertEqual(out['calls'],2)
        self.assertEqual(out['items'][0]['skip_reason'],'covered_by_tail_tracks')
        self.assertEqual([i['target_type'] for i in out['items'][1:]], ['tail_track','tail_track'])
        self.assertTrue(any((c == 10).any() and not (c == 20).any() for c in crops))
        self.assertTrue(any((c == 20).any() and not (c == 10).any() for c in crops))

    def test_source_partial_and_mixed_rejected(self):
        r = region()
        r['local_gap_candidates'] += [dict(r['local_gap_candidates'][0], bbox=[-1,2,4,5]),
                                      dict(r['local_gap_candidates'][0], source_region='other'),
                                      dict(r['local_gap_candidates'][0], bbox=[3,15,8,19])]
        r['partial_ranges'] = [[15,19]]
        out = reread_regions(self.image,[r],max_calls=10,recognize=lambda _: ('甲',.9))
        self.assertEqual(out['calls'],3)
        self.assertEqual([x['skip_reason'] for x in out['items'][1:]], ['invalid_bbox','invalid_source','partial'])
        r['region_type'] = 'mixed'
        out = reread_regions(self.image,[r],max_calls=10,recognize=lambda _: self.fail('mixed'))
        self.assertEqual(out['calls'],0)

    def test_context_and_missing_and_doubt(self):
        r = region(); r['local_gap_candidates'] = []
        r['text'] = '羌活'
        r['alignment'] = [dict(status='matched',char='羌',character_doubt='doubt',bbox=[4,4,12,12],source_region='r',coordinate_basis='page_pixels'),
                          dict(status='matched',char='活',bbox=[4,15,12,23],source_region='r',coordinate_basis='page_pixels'),
                          dict(status='missing_candidate',char=None,bbox=[4,28,12,35],source_region='r',coordinate_basis='page_pixels')]
        out = reread_regions(self.image,[r],max_calls=10,include_context=True,recognize=lambda _: ('羌',.9))
        self.assertEqual([i['target_type'] for i in out['items']], ['character_doubt','missing_candidate','context'])
        self.assertEqual(out['items'][-1]['bbox'],[4,4,12,35])

    def test_exception_timeout_and_cache(self):
        r = region(); r['local_gap_candidates'].append(dict(r['local_gap_candidates'][0]))
        out = reread_regions(self.image,[r],max_calls=8,recognize=lambda _: (_ for _ in ()).throw(RuntimeError('bad')))
        self.assertEqual(out['calls'],3)
        self.assertTrue(out['items'][1]['variants'][0]['cached'])
        self.assertIn('exception',out['items'][0]['reasons'])
        now = [0.0]
        def slow(_):
            now[0] += .02
            return '',0
        with patch('ocr.character_local_read.time.perf_counter', side_effect=lambda: now[0]):
            out = reread_regions(self.image,[r],max_calls=8,max_seconds=.005,recognize=slow)
        self.assertEqual(out['calls'],1)
        self.assertGreaterEqual(out['elapsed_seconds'],.02)
        self.assertIn('timeout',out['items'][0]['reasons'])

    def test_zero_budgets_do_no_image_work(self):
        r = region()
        r['tail_tracks'] = [track('right',[5,20,18,30],[[22,12,14]]),
                            track('left',[10,20,22,30],[[22,16,18]])]
        for kwargs, reason in [({'max_calls': 0}, 'call_budget_exhausted'),
                               ({'max_calls': 5, 'max_seconds': 0}, 'timeout')]:
            with self.subTest(kwargs=kwargs), \
                 patch('ocr.character_local_read.crop_tail_track') as crop, \
                 patch('ocr.character_local_read._variants') as variants:
                out = reread_regions(self.image, [r], recognize=lambda _: self.fail('called'), **kwargs)
                self.assertEqual(out['calls'], 0)
                self.assertEqual(len(out['items']), 3)
                self.assertEqual([i['skip_reason'] for i in out['items']], [reason] * 3)
                crop.assert_not_called()
                variants.assert_not_called()

    def test_invalid_budgets(self):
        for name, values in [('max_calls', [-1, 0.5, 1.0, True, '1', None]),
                             ('max_seconds', [-1, float('nan'), float('inf'),
                                              -float('inf'), True, '1', None])]:
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises((TypeError, ValueError)):
                    reread_regions(self.image, [self.r], **{name: value})

    def test_timeout_prevents_starting_next_crop(self):
        r = region()
        r['tail_tracks'] = [track('right',[5,20,18,30],[[22,12,14]])]
        now = [0.0]
        def slow(_):
            now[0] = .02
            return '甲', .9
        with patch('ocr.character_local_read.time.perf_counter', side_effect=lambda: now[0]), \
             patch('ocr.character_local_read.crop_tail_track') as crop:
            out = reread_regions(self.image, [r], max_calls=5, max_seconds=.01, recognize=slow)
        self.assertEqual(out['calls'], 1)
        self.assertEqual(out['items'][1]['skip_reason'], 'timeout')
        crop.assert_not_called()

    def test_timeout_during_preparation_prevents_inference(self):
        now = [0.0]
        def variants(crop):
            now[0] = .02
            yield 'raw', crop
        with patch('ocr.character_local_read.time.perf_counter', side_effect=lambda: now[0]), \
             patch('ocr.character_local_read._variants', side_effect=variants):
            out = reread_regions(self.image, [self.r], max_calls=1, max_seconds=.01,
                                 recognize=lambda _: self.fail('called'))
        self.assertEqual(out['calls'], 0)
        self.assertEqual(out['items'][0]['skip_reason'], 'timeout')

    def test_cached_pixels_after_call_budget_exhausted(self):
        r = region()
        r['local_gap_candidates'].append(dict(r['local_gap_candidates'][0]))
        with patch('ocr.character_local_read._variants', side_effect=lambda crop: [('raw', crop)]):
            out = reread_regions(self.image, [r], max_calls=1, recognize=lambda _: ('甲', .9))
        self.assertEqual(out['calls'], 1)
        self.assertTrue(out['items'][1]['variants'][0]['cached'])

    def test_shared_track_ink_and_missing_evidence_are_rejected(self):
        r = region(); r['local_gap_candidates'] = []
        r['tail_tracks'] = [track('right',[5,20,18,30],[[22,12,15]]),
                            track('left',[10,20,22,30],[[22,14,18]])]
        out = reread_regions(self.image,[r],max_calls=10,recognize=lambda _: self.fail('shared ink'))
        self.assertEqual([i['skip_reason'] for i in out['items']], ['overlapping_track_ink'] * 2)
        r['tail_tracks'][1].pop('evidence')
        out = reread_regions(self.image,[r],max_calls=10,recognize=lambda _: self.fail('shared ink'))
        self.assertEqual(out['calls'], 0)

    def test_empty_and_context_opt_in(self):
        r = region()
        out = reread_regions(self.image,[r],max_calls=1,recognize=lambda _: ('',0))
        self.assertIn('empty_result', out['items'][0]['reasons'])
        self.assertEqual(out['items'][0]['skip_reason'], 'call_budget_exhausted')
        r['local_gap_candidates'] = []
        r['text'] = '秦芃'
        r['alignment'] = [dict(status='matched',char=char,bbox=[4,y,12,y+7],
                               source_region='r',coordinate_basis='page_pixels')
                          for char,y in [('秦',4),('芃',15)]]
        self.assertEqual(reread_regions(self.image,[r],max_calls=5,recognize=lambda _: ('秦芃',.9))['calls'],0)
        out = reread_regions(self.image,[r],max_calls=3,include_context=True,recognize=lambda _: ('秦芃',.9))
        self.assertEqual(out['items'][0]['target_type'], 'context')
        self.assertNotIn('multiple_characters', out['items'][0]['reasons'])

if __name__ == '__main__':
    unittest.main()
