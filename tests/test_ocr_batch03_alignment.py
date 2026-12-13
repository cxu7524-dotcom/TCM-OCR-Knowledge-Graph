import unittest
from types import SimpleNamespace

import numpy as np

from ocr.character_alignment import CropTransform, align_page_regions, align_region, prepare_ctc_crop
from ocr.recognize import extract_spatial_ctc_chars


def region(text, ys, status="estimated"):
    return dict(text=text,bbox=[0,0,50,190],bands=[[3,a,45,b] for a,b in ys],
                count_evidence=[{"local_glyph_height_px":50}],
                expected_count_min=len(ys),status=status,region_id="R",source="formal_segment",
                region_type="dual_right",recognized_char_count=len(text))


def signal(text,y,p=.92):
    return dict(char=text,page_y=y,ocr_confidence=p)


class CharacterAlignmentTests(unittest.TestCase):
    def test_raw_ctc_repeats_keep_run_geometry_and_drop_model_padding(self):
        matrix=np.full((8,3),.025)
        for j,k in enumerate([1,1,0,1,2,0,2,2]): matrix[j,k]=.95
        r=extract_spatial_ctc_chars(matrix,["blank","重","字"],content_steps=5.5)
        self.assertEqual(r.text,"重重字")
        self.assertAlmostEqual(r.chars[0].rel_end,2/5.5)
        self.assertEqual(r.chars[2].timestep,4)
        self.assertAlmostEqual(r.chars[2].prob,.95)
        self.assertFalse(extract_spatial_ctc_chars(matrix*5,["blank","重","字"],content_steps=8).chars)

    def test_crop_transform_roundtrips_nonzero_page_offsets_both_directions(self):
        a=np.zeros((100,25,3),np.uint8)
        im,t=prepare_ctc_crop(a,[320,200,345,300],small=True)
        l,z,r,b=t.padding
        self.assertEqual(im.shape[:2],(50+l+r,200+z+b))
        self.assertAlmostEqual(t.y_for_model_fraction((z+150)/(200+z+b)),275)
        self.assertIsNone(t.y_for_model_fraction(0))
        cw=CropTransform((320,200,345,300),50,200,(4,8,11,12),"cw")
        self.assertAlmostEqual(cw.y_for_model_fraction(1-(8+150)/220),275)
        self.assertIsNone(CropTransform((320,200,345,300),50,200,(4,8,11,12),"180").y_for_model_fraction(.5))

    def test_head_missing_abstains_without_anchor_and_maps_with_one(self):
        r=region("泡",[(8,64),(87,152)],"missing_risk")
        ambiguous=align_region(r)
        self.assertEqual(ambiguous[0]["status"],"ambiguous")
        self.assertIsNone(ambiguous[0]["bbox"])
        exact=align_region(r,[signal("湯",31),signal("泡",120)])
        self.assertEqual(exact[0]["bbox"],[3,87,45,152])
        self.assertEqual(exact[0]["alignment_source"],"ctc_and_ink")
        self.assertEqual(exact[1]["status"],"missing_candidate")

    def test_tail_and_abstaining_on_repeated_character(self):
        r=region("明𠮷２",[(5,26),(36,63),(72,104),(121,153)],"missing_risk")
        a=align_region(r,[signal("明",14),signal("𠮷",49),signal("2",89)])
        self.assertEqual([v["status"] for v in a],["matched","matched","matched","missing_candidate"])
        rr=align_region(region("七",[(7,52),(91,142)],"missing_risk"),[signal("七",22),signal("七",122)])
        self.assertEqual(rr[0]["status"],"ambiguous")

    def test_gt_box_not_fabricated_for_touching_or_unassigned_ink(self):
        r=region("甲乙",[(9,101)])
        rows=align_region(r)
        self.assertEqual([v["status"] for v in rows],["merged_candidate","merged_candidate"])
        self.assertIsNone(rows[0]["ocr_confidence"])
        tail=region("",[(12,45)])
        tail["source"]="uncovered_parent"
        self.assertEqual(align_region(tail)[0]["status"],"ambiguous")

    def test_two_small_ink_pieces_one_character_reserves_both_bands(self):
        row=region("字",[(9,23),(27,55)],"uncertain")
        aligned=align_region(row)
        self.assertEqual(len(aligned),1)
        self.assertEqual(aligned[0]["status"],"split_candidate")
        self.assertEqual(aligned[0]["bbox"],[3,9,45,55])

    def test_budget_cache_and_empty_signal_fall_back_safely(self):
        image=np.zeros((190,50,3),np.uint8)
        a,b=region("甲",[(20,65)]),region("甲",[(20,65)])
        n=align_page_regions(image,[a,b],ctc_budget=1,recognize=lambda im:SimpleNamespace(chars=[]))
        self.assertEqual(n,1)
        self.assertEqual([r["ctc_reason"] for r in [a,b]],["ctc_no_usable_spatial_signal"]*2)
        self.assertIsNone(b["alignment"][0]["ocr_confidence"])
