import copy
import unittest

import numpy as np

from app.schemas import Block, OCRResult
from ocr.character_regions import analysis_windows, build_character_regions
from ocr.character_coverage import inspect_character_regions


class CharacterRegionTests(unittest.TestCase):
    def test_plain_long_column_and_short_character_enter_without_segments(self):
        image = np.full((840,135),245,np.uint8)
        for y in range(8,820,52):
            image[y:y+38,11:48] = 20
        image[45:75,90:115] = 20
        blocks=[Block(bbox=[0,0,64,840], text="甲"*16, line_id="R1"),
                Block(bbox=[85,40,120,80],text="一",line_id="R2")]
        before=copy.deepcopy(blocks)
        report=inspect_character_regions(image,blocks,"vertical-rtl")
        self.assertEqual([r["region_type"] for r in report["regions"]],["vertical_text","isolated_glyph"])
        self.assertTrue(all(r["entered"] for r in report["blocks"]))
        self.assertGreater(len(report["regions"][0]["windows"]),1)
        self.assertEqual(blocks,before)
        payload=OCRResult(blocks=blocks,character_analysis=report).to_dict()
        self.assertEqual(OCRResult.from_dict(payload).to_dict(),payload)
        self.assertNotIn("character_analysis",OCRResult().to_dict())

    def test_dual_tracks_keep_sequence_and_only_unassigned_vertical_gaps(self):
        block=Block(bbox=[0,0,100,400],text="甲湯泡七次",line_id="x",segments=[
            {"seg_type":"large","bbox":[0,0,100,80],"text":"甲"},
            {"seg_type":"dual_right","bbox":[50,180,100,340],"text":"湯泡","group_id":"g"},
            {"seg_type":"dual_left","bbox":[0,180,50,340],"text":"七次","group_id":"g"}])
        rows,audit=build_character_regions([block],(400,100),"vertical-rtl")
        self.assertEqual([r.text for r in rows if r.source=="formal_segment"],["甲","湯泡","七次"])
        self.assertEqual([r.bbox for r in rows if r.source=="uncovered_parent"],[(0,80,100,180),(0,340,100,400)])
        self.assertTrue(audit[0]["entered"])

    def test_invalid_nonbody_duplicate_and_direction_have_distinct_reasons(self):
        blocks=[Block(bbox=[0,0,40,100],text="一",line_id="a"),
                Block(bbox=[0,0,40,100],text="二",line_id="b"),
                Block(bbox=[0,0,40,100],text="三",line_id="c",kind="spine"),
                Block(bbox=[0,-1,40,100],text="四",line_id="d")]
        rows,audit=build_character_regions(blocks,(100,50),"vertical-rtl")
        self.assertEqual(len(rows),1)
        self.assertTrue(audit[1]["reasons"][0].startswith("overlapping_block_evidence"))
        self.assertEqual(audit[2]["reasons"],["non_body_or_evidence_block"])
        self.assertEqual(audit[3]["reasons"],["invalid_or_outside_page_bbox"])
        self.assertFalse(build_character_regions(blocks,(100,50),"horizontal-ltr")[0])

    def test_dense_window_boundary_has_overlap_and_nonoverlapping_ownership(self):
        image=np.full((800,50),230,np.uint8)
        for i in range(800):
            image[i,8+i%22:19+i%22]=30
        windows=analysis_windows(image)
        self.assertGreater(len(windows),1)
        self.assertEqual(windows[0][2],0)
        self.assertEqual(windows[-1][3],800)
        for left,right in zip(windows,windows[1:]):
            self.assertEqual(left[3],right[2])
            self.assertGreater(left[1],right[0])

class CharacterRegionPersistenceTests(unittest.TestCase):
    from tests.test_step2_vlm_review import Step2ReviewTests as _Fixture
    setUp = _Fixture.setUp

    def test_sqlite_disk_and_review_keep_initial_snapshot(self):
        import json
        from contextlib import closing
        from app import store

        pid="region-roundtrip"
        block=Block(page_id=pid,bbox=[0,0,40,90],text="甲",line_id="R1",block_ref=pid+":R1")
        img=np.full((90,40),245,np.uint8)
        img[15:42,8:30]=15
        report=inspect_character_regions(img,[block],"vertical-rtl")
        report["source"]="initial_ocr_snapshot"
        ocr=OCRResult(page_id=pid,width=40,height=90,blocks=[block],
                      character_analysis=report,is_demo=False)
        store.save_ocr_page(ocr)
        for _ in range(2):
            actual=store.get_page(pid)["page"]
            self.assertEqual(actual["character_analysis"],report)
            self.assertEqual(actual["blocks"][0]["segments"],[])
            store.save_vlm_review_text(pid,OCRResult.from_dict(actual))
        with closing(store.connect()) as db:
            raw=db.execute("SELECT ocr_payload FROM pages WHERE page_id=?",(pid,)).fetchone()[0]
        self.assertEqual(json.loads(raw)["character_analysis"],report)
        disk=json.loads((store.PATHS.store_dir/"pages"/(pid+".json")).read_text(encoding="utf-8"))
        self.assertEqual(disk["page"]["character_analysis"],report)
