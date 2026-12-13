import json
from tests.test_ocr_segment_persistence import OcrSegmentPersistenceTests, store, main

class DamagedOcrCases(OcrSegmentPersistenceTests):
    # Only the methods below are selected explicitly by the batch runner.
    def test_damaged_ocr_containers_keep_live_blocks_and_valid_evidence(self):
        pid, blocks = self.stored()
        f = self.disk_only(pid)
        page = json.loads(f.read_text(encoding="utf-8"))
        raw = page["page"]
        segment = raw["blocks"][0]["segments"][0]
        raw.update(tables=None, layout=42, detections=[None,{"line_id":"ok"}],
                   dual_track_evidence=[15,{"line_id":"ok"}],
                   dual_track_audit={"wrong":"object"}, vlm_review_audit=["bad",{"line_id":"ok"}])
        raw["blocks"].append(43)
        raw["blocks"][0]["segments"]=[None,segment]
        f.write_text(json.dumps(page),encoding="utf-8")
        result=main.get_ocr(pid)
        self.assertEqual(result["blocks"][0]["segments"],blocks[0].segments)
        self.assertEqual(result["page"]["tables"],[])
        self.assertEqual(result["page"]["layout"],{})
        self.assertEqual(result["page"]["detections"],[{"line_id":"ok"}])
        self.assertEqual(result["dual_track_evidence"],[{"line_id":"ok"}])
        self.assertIsNone(result["dual_track_audit"])
        self.assertEqual(result["vlm_review_audit"],[{"line_id":"ok"}])
        self.assertEqual(store.get_page_extraction_snapshot(pid)["ocr"].blocks[0].segments,blocks[0].segments)

    def test_damaged_blocks_do_not_hide_sql_body_in_either_source(self):
        pid, blocks = self.stored()
        f=self.disk_only(pid)
        side=json.loads(f.read_text(encoding="utf-8"))
        for value in (None, 42, {}, [False, "bad"]):
            with self.subTest(value=value):
                side["page"]["blocks"]=value
                f.write_text(json.dumps(side),encoding="utf-8")
                self.assert_read_evidence(pid,{blocks[0].block_ref:[]})
                self.sql("UPDATE pages SET ocr_payload=? WHERE page_id=?",(json.dumps(side["page"]),pid))
                self.assert_read_evidence(pid,{blocks[0].block_ref:[]})
                self.disk_only(pid)

# Do not discover the inherited 01 suite a second time.
import unittest
def load_tests(loader, tests, pattern):
    return unittest.TestSuite(DamagedOcrCases(name) for name in
        ("test_damaged_ocr_containers_keep_live_blocks_and_valid_evidence",
         "test_damaged_blocks_do_not_hide_sql_body_in_either_source"))
