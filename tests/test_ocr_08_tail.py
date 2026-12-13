import copy
import json
import unittest
from unittest.mock import patch
import numpy as np
from ocr.character_tail import add_tail_tracks, crop_tail_track
from ocr.character_coverage import inspect_character_regions

def fixture():
    image = np.full((260, 140), 255, np.uint8)
    image[12:55, 35:105] = 0
    image[65:110, 35:105] = 0
    for y in (130, 160, 190): image[y:y+20, 24:52] = 0
    for y in (127, 157): image[y:y+20, 82:111] = 0
    return image, {'source':'formal_segment', 'region_type':'large', 'bbox':[10,0,130,230],
                   'bands':[[35,12,105,55],[35,65,105,110],[24,127,111,210]]}

class TailTests(unittest.TestCase):
    def test_positive(self):
        image, r = fixture()
        add_tail_tracks(image, [r])
        tracks = r['tail_tracks']
        self.assertEqual([t['side'] for t in tracks], ['right','left'])
        self.assertEqual([t['bbox'] for t in tracks], [[82,127,111,177],[24,130,52,210]])
        self.assertTrue(all(t['requires_manual_review'] and t['evidence'] for t in tracks))

        # Different rows extend across the valley, so real boxes overlap.
        image[130:135, 52:70] = 0
        image[172:177, 54:82] = 0
        add_tail_tracks(image, [r])
        tracks = json.loads(json.dumps(r['tail_tracks']))
        self.assertGreater(tracks[1]['bbox'][2], tracks[0]['bbox'][0])
        masks = []
        for track in tracks:
            mask = np.zeros_like(image, dtype=bool)
            for y, x0, x1 in track['ink_runs']:
                mask[y, x0:x1] = True
            masks.append(mask)
            x0, y0, x1, y1 = track['bbox']
            crop = crop_tail_track(image, track)
            np.testing.assert_array_equal(crop == 0, mask[y0:y1, x0:x1])
        self.assertFalse(np.any(masks[0] & masks[1]))
        band = r['bands'][-1]
        expected = np.zeros_like(image, dtype=bool)
        expected[band[1]:band[3], band[0]:band[2]] = image[band[1]:band[3], band[0]:band[2]] == 0
        np.testing.assert_array_equal(masks[0] | masks[1], expected)
        for bad in ([-1, 0, 1], [tracks[0]['bbox'][1], -1, 1],
                    [tracks[0]['bbox'][1], tracks[0]['bbox'][0], image.shape[1] + 1],
                    [tracks[0]['bbox'][1], tracks[0]['bbox'][0], tracks[0]['bbox'][0]],
                    [1.5, 1, 2]):
            invalid = copy.deepcopy(tracks[0]); invalid['ink_runs'] = [bad]
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                crop_tail_track(image, invalid)

    def test_abstains(self):
        image, base = fixture()
        cases = []
        for key, value in [('source','uncovered_parent'),('region_type','single_track'),('region_type','dual_right')]:
            r=copy.deepcopy(base); r[key]=value; cases.append((image,r))
        r=copy.deepcopy(base); r['bands']=r['bands'][-1:]; cases.append((image,r))
        single=image.copy(); single[120:220,20:60]=255; cases.append((single,copy.deepcopy(base)))
        joined=image.copy(); joined[140:170,52:82]=0; cases.append((joined,copy.deepcopy(base)))
        large=image.copy(); large[120:220,20:120]=255; large[130:200,25:115]=0
        cases.append((large,copy.deepcopy(base)))
        for img, r in cases:
            with self.subTest(r=r, ink=int(img.sum())):
                add_tail_tracks(img,[r]); self.assertNotIn('tail_tracks',r)

    def test_off_center_valley_and_vertical_extents(self):
        image, r = fixture()
        image[120:220, :] = 255
        for y in (130, 160, 190): image[y:y+20, 24:42] = 0
        for y in (140, 170): image[y:y+20, 62:111] = 0
        add_tail_tracks(image, [r])
        self.assertEqual([t['bbox'] for t in r['tail_tracks']],
                         [[62,140,111,190], [24,130,42,210]])

    def test_rejects_large_component_crossing_valley(self):
        image, r = fixture()
        image[145:146, 52:82] = 0
        add_tail_tracks(image, [r])
        self.assertNotIn('tail_tracks', r)

    def test_blank_recomputation_clears_previous_tracks(self):
        image, r = fixture()
        add_tail_tracks(image, [r])
        self.assertIn('tail_tracks', r)
        add_tail_tracks(np.full_like(image, 255), [r])
        self.assertNotIn('tail_tracks', r)

    def test_preserves_short_component_at_track_start(self):
        image, r = fixture()
        image[120:220, :] = 255
        image[127:130, 25:46] = 0
        image[155:180, 24:52] = 0
        image[185:210, 24:52] = 0
        for y in (130, 160, 190): image[y:y+20, 82:111] = 0
        add_tail_tracks(image, [r])
        self.assertEqual(r['tail_tracks'][1]['bbox'], [24, 127, 52, 210])

    def test_integration_gate(self):
        image=np.full((20,20),255,np.uint8)
        for direction, align, expected in [('vertical-rtl',True,True),('vertical-ltr',True,False),('horizontal',True,False),('vertical-rtl',False,False)]:
            with self.subTest(direction=direction,align=align), patch('ocr.character_regions.build_character_regions',return_value=([],[])), patch('ocr.character_alignment.align_page_regions',return_value=0) as aligned, patch('ocr.character_tail.add_tail_tracks') as tail:
                tail.side_effect = lambda *args: aligned.assert_called_once()
                inspect_character_regions(image,[],direction,align=align)
                self.assertEqual(tail.called,expected)
                if expected: aligned.assert_called_once()
