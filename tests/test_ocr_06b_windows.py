import unittest
from types import SimpleNamespace

import numpy as np
from ocr.character_alignment import align_page_regions, align_region, _long_ctc_window
from tests.test_ocr_batch03_alignment import region


def observed(char, fraction, p=.96):
    step=round(100*fraction-.5)
    return SimpleNamespace(char=char, prob=p, timestep=step, content_steps=100,
                           total_steps=100,rel_pos=(step-.5)/100,rel_end=(step+1.5)/100)


def tall(y=0,x=0):
    a=region("甲重重乙",[(24,69),(181,229),(247,299),(500,553)])
    a.update(bbox=[x,y,x+50,y+580],bands=[[x+5,y+l,x+43,y+h] for l,h in
             [(24,69),(181,229),(247,299),(500,553)]],
             windows=[[y,y+270,y,y+240],[y+210,y+580,y+240,y+580]],
             source="block_bbox",region_type="vertical_text",expected_count_max=4)
    return a


class WindowEvidence(unittest.TestCase):
    def test_weak_connected_split_after_short_band_is_not_a_location_anchor(self):
        r=region("甲乙丙丁戊己庚辛",[(10,55),(65,75),(88,130),(135,180),
                                 (190,230),(235,290),(290,332),(340,385)])
        r.update(bbox=[0,0,50,400],windows=[[0,132,0,132],[132,400,132,400]],
                 count_evidence=[{"local_glyph_height_px":54,"crop_page_y":[0,132]},
                    {"local_glyph_height_px":54,"crop_page_y":[132,400],
                     "geometry":{"splits":[[103,158,200,.31,2.4,False]]}}])
        a=align_region(r)
        self.assertEqual([x["status"] for x in a[5:7]], ["ambiguous", "ambiguous"])
        self.assertEqual([x["bbox"] for x in a[5:7]],r["bands"][5:7])
        self.assertTrue(all(x["character_doubt"] for x in a[5:7]))

    def test_supported_split_and_independent_anchors_remain_locatable(self):
        r=region("甲乙丙丁戊己庚辛",[(10,55),(65,75),(88,130),(135,180),
                                 (190,230),(235,290),(290,332),(340,385)])
        r.update(bbox=[0,0,50,400],windows=[[0,132,0,132],[132,400,132,400]],
                 count_evidence=[{"local_glyph_height_px":54,"crop_page_y":[0,132]},
                    {"local_glyph_height_px":54,"crop_page_y":[132,400],
                     "geometry":{"splits":[[103,158,200,.31,2.4,False]]}}])
        anchored=align_region(r,[dict(char="己",page_y=260,ocr_confidence=.95),
                                 dict(char="庚",page_y=310,ocr_confidence=.95)])
        self.assertEqual([x["status"] for x in anchored[5:7]],["matched"]*2)
        weak=align_region(r,[dict(char="己",page_y=260,ocr_confidence=.4)])
        self.assertEqual(weak[5]["status"],"ambiguous")
        self.assertIn("joined_ink_split",weak[5])
        r["count_evidence"][1]["geometry"]["splits"][0][4]=0
        self.assertEqual([x["status"] for x in align_region(r)[5:7]],["matched"]*2)
        r["count_evidence"][1]["geometry"]["splits"][0][4]=2.4
        r["count_evidence"][1]["geometry"]["splits"][0][-1]=True
        self.assertEqual([x["status"] for x in align_region(r)[5:7]],["matched"]*2)

    def test_unanchored_mixed_size_next_to_unsplit_ink_is_locally_ambiguous(self):
        r=region("甲乙丙丁",[(200,250),(250,300),(306,350),(406,519)])
        r.update(bbox=[0,200,50,525],local_ink_uncertainties=[{
            "bbox":[3,406,45,519],"reason":"joined_ink_local_count_uncertain"}])
        r["count_evidence"][0]["local_glyph_height_px"]=65
        a=align_region(r)
        self.assertEqual([x["status"] for x in a], ["matched","matched","ambiguous","ambiguous"])
        self.assertEqual([x["bbox"] for x in a],r["bands"])
        self.assertTrue(all(x["reason"] for x in a[2:]))
        anchored=align_region(r,[dict(char="丙",page_y=325,ocr_confidence=.95),
                                 dict(char="丁",page_y=450,ocr_confidence=.95)])
        self.assertEqual([x["status"] for x in anchored], ["matched"]*4)

    def test_separated_bands_without_joined_evidence_remain_matched(self):
        r=region("甲乙丙丁",[(200,250),(250,300),(306,350),(406,456)])
        r.update(bbox=[0,200,50,525],local_ink_uncertainties=[])
        self.assertEqual([x["status"] for x in align_region(r)],["matched"]*4)

    def _competing_risks(self, count):
        im=np.full((580,60+55*count,3),245,np.uint8)
        long=tall()
        for _,l,_,h in long["bands"]:
            im[l:h,5:43]=20
        shorts=[]
        for i in range(count):
            x=60+55*i
            r=region("甲",[(30,70),(120,160)],"missing_risk")
            r.update(bbox=[x,0,x+50,190],
                     bands=[[x+3,30,x+45,70],[x+3,120,x+45,160]])
            im[30:70,x+3:x+45]=30+i*15
            im[120:160,x+3:x+45]=30+i*15
            shorts.append(r)
        return im,long,shorts

    def test_four_short_risks_precede_long_window_under_default_budget(self):
        im,long,shorts=self._competing_risks(4)
        calls=align_page_regions(im,[long,*shorts],ctc_budget=4,
                                 recognize=lambda _:SimpleNamespace(chars=[observed("甲",.26)]))
        self.assertEqual(calls,4)
        self.assertTrue(all(r["ctc_windows"][0]["called"] and r["ctc_signals"] for r in shorts))
        self.assertFalse(any(w["called"] for w in long["ctc_windows"]))

    def test_three_short_risks_leave_a_long_window_opportunity(self):
        im,long,shorts=self._competing_risks(3)
        calls=align_page_regions(im,[long,*shorts],ctc_budget=4,
                                 recognize=lambda _:SimpleNamespace(chars=[observed("甲",.26)]))
        self.assertEqual(calls,4)
        self.assertTrue(all(r["ctc_windows"][0]["called"] and r["ctc_signals"] for r in shorts))
        self.assertTrue(any(w["called"] for w in long["ctc_windows"]))

    def test_ownership_repeats_same_track_and_shifted_coordinates(self):
        im=np.full((610,90,3),240,np.uint8)
        a=tall(13,27)
        for k,(_,l,_,h) in enumerate(a["bands"]):
            im[l:h,32:70]=20+10*k
        ans=[SimpleNamespace(chars=[observed("甲",.18),observed("重",.75),observed("重",.96)]),
             SimpleNamespace(chars=[observed("重",.028),observed("重",.175),observed("乙",.84)])]
        result=align_page_regions(im,[a],ctc_budget=2,recognize=lambda z:ans.pop(0))
        self.assertEqual(result,2)
        self.assertEqual([i["char"] for i in a["ctc_signals"]],list("甲重重乙"))
        self.assertTrue(all(i["bbox"][0]==27 for i in a["ctc_signals"]))
        self.assertEqual([i["alignment_source"] for i in a["alignment"][:4]],["ctc_and_ink"]*4)
        self.assertEqual(len(set(i["bbox"][1] for i in a["alignment"][:4])),4)

    def test_actual_budget_not_geometry_and_no_provider_when_off(self):
        a=tall()
        im=np.full((580,50,3),255,np.uint8)
        for _,l,_,h in a["bands"]: im[l:h,5:43]=25
        self.assertEqual(align_page_regions(im,[a],ctc_budget=0,recognize=lambda _:self.fail()),0)
        self.assertEqual(a["ctc_reason"],"ctc_not_requested")
        n=align_page_regions(im,[a],ctc_budget=1,recognize=lambda _:SimpleNamespace(chars=[]))
        self.assertEqual(n,1)
        self.assertEqual({w["reason"] for w in a["ctc_windows"]},
                         {"ctc_no_usable_spatial_signal","ctc_budget_exhausted"})
        n=align_page_regions(im,[a],ctc_budget=2,ctc_seconds=0,recognize=lambda _:self.fail())
        self.assertEqual(n,0)
        self.assertEqual(a["ctc_reason"],"ctc_time_limit")

    def test_insufficient_window_geometry_and_absent_ink_are_distinct(self):
        a=tall()
        a["windows"]=[[0,580,0,580]]
        im=np.full((580,50,3),255,np.uint8)
        n=align_page_regions(im,[a],ctc_budget=3,recognize=lambda _:self.fail())
        self.assertEqual(n,0)
        self.assertEqual(a["ctc_reason"],"ctc_geometry_unsuitable")
        a["bands"]=[]
        self.assertEqual(align_page_regions(im,[a],ctc_budget=3,recognize=lambda _:self.fail()),0)
        self.assertEqual(a["ctc_reason"],"ctc_no_ink")


    def test_anchor_does_not_promote_unobserved_shifted_tail(self):
        a=tall()
        a["bands"].append([5,560,43,574])
        a["text"]="甲重乙"
        a["recognized_char_count"]=3
        a["expected_count_min"]=a["expected_count_max"]=4
        im=np.full((580,50,3),240,np.uint8)
        for k,(_,l,_,h) in enumerate(a["bands"]):
            im[l:h,5:43]=20+10*k
        ans=[SimpleNamespace(chars=[observed("甲",.18),observed("重",.75)]),
             SimpleNamespace(chars=[])]
        align_page_regions(im,[a],ctc_budget=2,recognize=lambda z:ans.pop(0))
        self.assertEqual(a["alignment"][0]["alignment_source"],"ctc_and_ink")
        self.assertNotEqual(a["alignment"][2]["status"],"matched")

    def test_cross_tracks_are_cropped_separately_and_cached_pixels_rebase(self):
        im=np.full((580,116,3),245,np.uint8)
        a,b,c=tall(),tall(x=57),tall()
        for _,l,_,h in a["bands"]:
            im[l:h,5:43]=(20,50,90)
        for _,l,_,h in b["bands"]:
            im[l:h,62:100]=(90,50,20)
        def stub(crop):
            char="甲" if crop[:,:,0].min()<crop[:,:,2].min() else "乙"
            return SimpleNamespace(chars=[observed(char,.18)])
        n=align_page_regions(im,[a,b,c],ctc_budget=2,recognize=stub)
        self.assertEqual(n,2)
        self.assertEqual(a["ctc_signals"][0]["char"],"甲")
        self.assertEqual(b["ctc_signals"][0]["char"],"乙")
        self.assertEqual(b["ctc_signals"][0]["bbox"][0],57)
        self.assertTrue(any(w.get("cache_hit") for w in c["ctc_windows"]))
        self.assertEqual(a["ctc_signals"],c["ctc_signals"])

    def test_overlong_overlap_trims_only_verified_paper_not_owned_ink(self):
        a=tall()
        a["bands"]=[[5,l,43,h] for l,h in [(65,100),(181,225),(247,290),(402,435)]]
        im=np.full((580,50,3),245,np.uint8)
        for _,l,_,h in a["bands"]: im[l:h,5:43]=15
        fit,reason=_long_ctc_window(im,a,[47,465,63,443])
        self.assertIsNone(reason)
        box,owner,_=fit
        self.assertEqual(owner,(63,443))
        self.assertLessEqual(box[3]-box[1],400)
        self.assertLessEqual(box[1],63)
        self.assertGreaterEqual(box[3],443)
        im[47:465,4:46]=15
        fit,reason=_long_ctc_window(im,a,[47,465,63,443])
        self.assertIsNone(fit)
        self.assertEqual(reason,"ctc_geometry_unsuitable")
