import copy
import unittest
from unittest.mock import patch

import numpy as np
from ocr.character_alignment import align_page_regions, align_region, _local_gap_candidates


def positive():
    # A long column with three recognized characters and four detached bands.
    bands = [[10, 20, 30, 40], [10, 50, 30, 70],
             [10, 80, 30, 100], [10, 110, 30, 130]]
    signals = [dict(char=char, page_y=y, ocr_confidence=.95, time_step=step,
                    source='raw_ctc_window_replay', window_index=0,
                    ink_band_index=band)
               for char, y, step, band in [('甲', 30, 1, 0), ('許', 60, 2, 1),
                                           ('風', 120, 3, 3)]]
    r = dict(region_id='synthetic', region_type='vertical_text', text='甲許風',
             bbox=[0, 0, 40, 400], bands=bands, source='formal_segment',
             status='missing_risk', recognized_char_count=3,
             expected_count_min=None, expected_count_max=None,
             windows=[[0, 150, 10, 140]],
             count_evidence=[dict(local_glyph_height_px=20, crop_page_y=[0, 150],
                                  geometry=dict(splits=[]))],
             local_ink_uncertainties=[],
             ctc_windows=[dict(window_index=0, ownership=[10, 140],
                               geometry=dict(page_bbox=[0, 0, 40, 150]),
                               called=True, signals=signals)])
    r['alignment'] = align_region(r, signals)
    return r


class LocalGap(unittest.TestCase):
    def test_real_record_and_single_region_replay(self):
        r = positive()
        saved = copy.deepcopy(r['ctc_windows'])
        original_alignment = copy.deepcopy(r['alignment'])
        image = np.full((r['bbox'][3], r['bbox'][2], 3), 255, np.uint8)
        for x, y, X, Y in r['bands']:
            image[y:Y, x:X] = 0
        def replay(raw, transform, owner, region, window_index):
            return copy.deepcopy(saved[window_index]['signals'])
        with patch('ocr.character_alignment._owned_window_signals', side_effect=replay):
            align_page_regions(image, [r], ctc_budget=1, recognize=lambda _: object())
        gaps = r['local_gap_candidates']
        self.assertEqual(len(gaps), 1)
        self.assertEqual(gaps[0]['bbox'], r['bands'][2])
        self.assertEqual([gaps[0]['left_anchor']['char'], gaps[0]['right_anchor']['char']], ['許', '風'])
        self.assertIsNone(gaps[0]['char'])
        self.assertTrue(gaps[0]['reason'])
        self.assertTrue(gaps[0]['source'])
        self.assertEqual(r['alignment'], original_alignment)
        align_page_regions(image, [r], ctc_budget=0)
        self.assertEqual(r['local_gap_candidates'], [])

    def test_real_negatives(self):
        mixed = positive()
        mixed['bands'][2][0:3:2] = [32, 52]  # A second track, not an intervening glyph.
        short = positive()
        short['bbox'][3] = 150
        short['bands'][2][0:3:2] = [32, 52]  # Mixed-track ink in a short crop.
        short['ctc_windows'][0]['window_index'] = None
        for signal in short['ctc_windows'][0]['signals']:
            signal.update(source='raw_ctc_crop_replay', window_index=None)
        for r in [mixed, short]:
            self.assertEqual(_local_gap_candidates(r), [])

    def test_reject_uncertain_evidence(self):
        base = positive()
        def check(edit):
            r = copy.deepcopy(base)
            edit(r)
            self.assertEqual(_local_gap_candidates(r), [])
        check(lambda r: r['ctc_windows'][0]['signals'][1].update(ocr_confidence=.69))
        check(lambda r: r['ctc_windows'][0]['signals'][2].update(window_index=1))
        check(lambda r: r['ctc_windows'][0]['signals'][1].update(page_y=r['bands'][2][1]))
        check(lambda r: r['ctc_windows'][0]['signals'].append(dict(r['ctc_windows'][0]['signals'][1], char='異')))
        check(lambda r: r['ctc_windows'][0]['signals'].append(dict(r['ctc_windows'][0]['signals'][1])))
        check(lambda r: r['bands'][2].__setitem__(1, r['bands'][1][3]))
        check(lambda r: r['local_ink_uncertainties'].append({'bbox':r['bands'][2], 'reason':'joined_ink_local_count_uncertain'}))
        check(lambda r: r['count_evidence'][0]['geometry']['splits'].append([50,70,100,.3,1,True]))
        check(lambda r: r['alignment'][-1].update(status='missing_candidate'))
        check(lambda r: r['alignment'].append(dict(r['alignment'][-1])))
        check(lambda r: r['alignment'].append({'status':'ambiguous','char':'甲','text_index':99,'bbox':None,'candidate_boxes':[r['bands'][2]]}))
        check(lambda r: r['ctc_windows'][0].update(ownership=[r['bands'][2][1], r['bbox'][3]]))
        check(lambda r: r['bands'][2].__setitem__(0, r['bands'][2][0]+30))


if __name__ == '__main__':
    unittest.main()
