import unittest
from ocr.character_review import describe_operations, render_operations, audit_operations
from ocr.vlm_review import apply_vlm_guard


class CharacterReviewTests(unittest.TestCase):
    def test_offsets_round_trip_non_bmp_char(self):
        before="甲𩽾乙"
        after="甲𩽾炒乙"
        ops=describe_operations(before,after)
        self.assertEqual(ops[0]["start"],2)
        self.assertEqual(render_operations(before,ops,focus_span=(2,3)),after)

    def test_conflict_or_wrong_original_cannot_render(self):
        op={"type":"insert","start":1,"end":1,"original":"","proposed":"乙"}
        for ops in ([op,op],[{**op,"original":"丙"}],[{**op,"end":99}]):
            with self.assertRaises(ValueError):
                render_operations("甲",ops)

    def test_proposed_drug_and_dose_edit_dont_become_applied(self):
        before="羌活二錢"
        outcome=apply_vlm_guard(before,{"after_ocr":"羌活三錢","changed":True,
                                "needs_review":False,"confidence":.99})
        self.assertEqual(outcome["applied_ocr"],before)
        self.assertTrue(all(not o["applied"] for o in audit_operations(before,"羌活三錢",outcome)))

    def test_local_character_review_is_a_proposal_not_a_write(self):
        import json
        from unittest.mock import patch
        from PIL import Image
        from tests.test_vlm_review import block, writable_tempdir, transport_result
        from ocr.vlm_review import run_vlm_review
        b=block()
        base=b.text
        b.segments=[{"text":base,"bbox":list(b.bbox),"seg_type":"large"}]
        draw={"block":b,"line_id":b.line_id,"block_ref":b.block_ref,"bbox":b.bbox,
              "trigger_reasons":["character_ink_underread"],"priority_score":200,
              "focus_span":(0,len(base)),"focus_bbox":b.bbox,
              "character_focus":{"expected_min":len(base)+1,"expected_max":len(base)+1,
                                 "candidates":[base+"炒"]}}
        def fake(payload):
            prompt=payload["messages"][1]["content"]
            self.assertIn("重点放大图",prompt[0]["text"])
            self.assertEqual(len(prompt),3)
            return transport_result({"changed":True,"needs_review":False,"confidence":.99,
                "operations":[{"type":"insert","start":len(base),"end":len(base),
                               "original":"","proposed":"炒"}]})
        with writable_tempdir() as tmp, patch("ocr.vlm_review.select_vlm_candidates",return_value=[draw]):
            status, audit=run_vlm_review(Image.new("RGB",(100,100)),[b],cache_dir=tmp,transport=fake)
        self.assertEqual(status,"completed",audit)
        row=audit[0]
        self.assertFalse(row["applied"])
        self.assertEqual(row["applied_ocr"],base)
        self.assertEqual(row["proposed_ocr"],base+"炒")
        self.assertFalse(row["character_operations"][0]["applied"])
