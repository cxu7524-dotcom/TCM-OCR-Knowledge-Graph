"""No model or fixture files. Exercise marker, geometry and version safety."""
import copy
import itertools
import math
import unittest

import cv2
import numpy as np

from ocr.h1_v2._column_dp import DEFAULT, align, boundaries
from ocr.h1_v2._column_models import tracks
from ocr.h1_v2.column_alignment import RELATIONS, VERSION, _agree, offsets


def segment(token, length=5):
    return dict(relation=token, text="字"*length)


def evidence(source, start=0):
    return dict(parent_block_ref="p:a", half_id="h", source_index=source,
                original_quad=[[1,2],[2,2],[2,5],[1,5]], source_ranges=[[start,start+1]],
                fragments=[dict(start=start,end=start+1,raw_range=[start,start+1])],
                location_level="column", review_required=False, column_id="R01",
                alignment_status="aligned", alignment_reasons=["MATCH"])


class SecondOrderTests(unittest.TestCase):
    def test_all_pairs_including_unseen(self):
        for p,q in itertools.product(RELATIONS | {""},repeat=2):
            _,weights,_=boundaries([segment(p),segment(q)],DEFAULT)
            self.assertTrue(math.isfinite(weights[1]))
        with self.assertRaises(ValueError):
            offsets("甲<right|unknown>乙","甲\n乙","甲\n乙","甲\n乙")
        self.assertEqual(VERSION,"h1-columns-2")

    def test_previous_marker_context(self):
        for q in ["left|up","left","left|far_up"]:
            pair=[segment("right|down",12),segment(q,12)]
            self.assertLess(boundaries(pair,DEFAULT)[1][-1],0)
            pair[0]["relation"]="left|far_up"
            self.assertGreater(boundaries(pair,DEFAULT)[1][-1],0)

    def test_same_lengths_both_interpretations(self):
        pieces=[segment("right|down",11),segment("left|far_up",12)]
        for count in (1,2):
            cols=[dict(probe=[0,0,50,480],features=dict(clear=True,occupied=333)) for _ in range(count)]
            path=list(align(cols,pieces,dict(pitch=50)))
            self.assertEqual(sum(step[3]=='MATCH' for step in path),count)

    def test_following_direction_and_short_verse(self):
        seq=[segment("right|down",11),segment("left|far_up",12),segment("right|down",3)]
        self.assertGreater(boundaries(seq,DEFAULT)[1][1],0)
        self.assertLess(boundaries(seq[:-1],DEFAULT)[1][1],0)

    def test_local_ink_and_bridged_glyphs(self):
        split=np.zeros((250,55),np.uint8)
        for y in range(5,230,20):
            for x in [8,33]:
                cv2.rectangle(split,(x,y),(x+12,y+13),1,2)
        merged=split.copy()
        for y in range(5,230,20):
            cv2.line(merged,(8,y+6),(45,y+6),1,3)
        box=[0,0,55,250]
        a,b=[tracks(img,box,55)['score'] for img in (split,merged)]
        self.assertGreater(a,DEFAULT['track_gate'])
        self.assertGreater(a,b)
        self.assertEqual(tracks(np.zeros_like(split),box,55)['score'],0)

    def test_agreement_ignores_path_ordinal(self):
        first=evidence(1)
        other=dict(first,column_id="R55",physical_column_index=55)
        _agree([first],{"P2":[other]})
        self.assertEqual(first['location_level'],'column')

    def test_changed_range_geometry_or_parent_falls_back_locally(self):
        for key,value in [('half_id','x'),('parent_block_ref','other'),('original_quad',[]),
                          ('source_index',10),('source_ranges',[[2,3]]),('location_level','half')]:
            base=[evidence(0),evidence(1,1)]
            changed=copy.deepcopy(base)
            changed[1][key]=value
            _agree(base,{"P2":changed})
            self.assertEqual([r['location_level'] for r in base],['column','half'])

    def test_raw_range_change_is_not_agreement(self):
        first=evidence(1)
        second=copy.deepcopy(first)
        second['fragments'][0]['raw_range']=[7,8]
        _agree([first],{"P2":[second]})
        self.assertTrue(first["review_required"])
