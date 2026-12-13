import unittest

import numpy as np
from ocr.character_regions import analysis_windows, Region
from ocr.character_coverage import _count_region
from ocr.character_alignment import align_region
from tests.test_ocr_batch03_alignment import region, signal


class SeamEvidence(unittest.TestCase):
    def test_prefers_blank_seam_that_does_not_leave_tiny_tail(self):
        im=np.full((435,50),245,np.uint8)
        for j,(a,b) in enumerate([(3,105),(115,232),(238,324),(331,381),(391,434)]):
            x=5 if j%2 else 23
            im[a:b,x:x+15]=20
        win=analysis_windows(im)
        self.assertEqual(len(win),2)
        self.assertLessEqual(win[0][3],331)
        self.assertEqual(win[0][1],win[1][0])
        self.assertGreaterEqual(win[1][3]-win[1][2],95)

    def test_hard_seam_does_not_report_whole_count(self):
        im=np.full((200,45),245,np.uint8)
        for a,b in [(10,49),(63,106),(119,153),(164,197)]:
            im[a:b,5:38]=30
        r=Region("x","x","x",(20,50,65,250),"甲乙丙","block_bbox","vertical_text")
        v=_count_region(im,r,[(0,125,0,100),(75,200,100,200)],None)
        self.assertIsNone(v["estimated_count"])
        self.assertTrue(v["bands"])
        self.assertEqual(v["count_windows"][0]["owned_page_y"],[50,150])
        self.assertEqual(v["count_windows"][1]["owned_page_y"],[150,250])
        self.assertIn("hard_window_seam",{s["reason"] for s in v["partial_ranges"]})
        self.assertTrue(all(y["interval_scope"]=="diagnostic_window_only" for y in v["count_windows"]))

    def test_partial_allows_independent_away_from_seam_anchors(self):
        r=region("甲乙丙",[(9,43),(77,111),(134,176)])
        r.update(expected_count_min=None,status="unavailable",
                 partial_ranges=[dict(bbox=[0,72,50,116],reason="hard_window_seam")])
        signals=[{**signal(c,y), "source":"raw_ctc_window_replay"} for c,y in zip("甲乙丙",(22,90,150))]
        z=align_region(r,signals)
        self.assertEqual([a["status"] for a in z],["matched","ambiguous","matched"])
        self.assertEqual(z[0]["alignment_scope"],"local_only")
        self.assertEqual([u["status"] for u in align_region(r)],["ambiguous"]*3)
