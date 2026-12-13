import unittest
from PIL import Image
from ocr.vlm_review import apply_vlm_guard, run_vlm_review
from tests import test_step2_vlm_review as base
from tests import test_vlm_review as vr

RISKS=(
    ("羌活款冬花桑白皮","活款冬花桑白皮"),
    ("羌活款冬花桑白皮","款冬花桑白皮"),
    ("款冬花明阿膠炒","款冬花明阿膠"),
    ("附子甘草人參","附子甘草"),
    ("半夏湯泡七次","半夏七次"),
    ("羌活款冬花桑白皮","款冬花桑白皮去蘆"),
    ("鼈甲去裙米醋炙黄一錢","鼈甲炙黃一錢去裙米醋"),
    ("甘草黃芩人參","甘草黃芪人參"),
    ("甘草三錢人參","甘草二錢人參"),
)

class ReviewGuardCases(unittest.TestCase):
    def test_risky_edits_across_segment_shapes(self):
        for before,after in RISKS:
            segment_shapes = (None,[],[{"text":before}],[{"text":"不匹配"}],
                              [{"text":before[:2]},{"text":before[2:]}],
                              [{"text":before[:2]},17,{"text":before[2:]}])
            for index,segments in enumerate(segment_shapes):
                with self.subTest(before=before,after=after,shape=index):
                    r=apply_vlm_guard(before,vr.response(after),segments=segments)
                    self.assertFalse(r["applied"])
                    self.assertEqual(r["applied_ocr"],before)
                    self.assertTrue(r["requires_manual_review"],r)
                    self.assertEqual(r["proposed_ocr"],after)

    def test_normal_correction_punctuation_and_known_glyphs(self):
        for before,after in (("凡例小見急驚門","凡例小兒急驚門"),
                             ("凡例，小見急驚門","凡例，小兒急驚門。"),
                             ("雨二","二兩"),("入各","各八")):
            with self.subTest(before=before):
                self.assertTrue(apply_vlm_guard(before,vr.response(after))["applied"])
        r=apply_vlm_guard("地骨皮三錢",vr.response("地骨皮三钱"))
        self.assertFalse(r["applied"])
        self.assertEqual(r["fallback_reason"],"variant_only")

    def test_mocked_review_and_protected_text_remain_safe(self):
        shot=Image.new("RGB",(100,100))
        b=vr.block(text="羌活款冬花桑白皮")
        with vr.writable_tempdir() as tmp:
            def bad(_): return vr.transport_result(vr.response("款冬花桑白皮"))
            status,rows=run_vlm_review(shot,[b],cache_dir=tmp,transport=bad)
            self.assertEqual(status,"completed")
            self.assertFalse(rows[0]["applied"])
            self.assertTrue(rows[0]["requires_manual_review"])
            self.assertTrue(rows[0]["character_operations"])
        ordinary=vr.block(text="凡例小見急驚門")
        with vr.writable_tempdir() as tmp:
            status,rows=run_vlm_review(shot,[ordinary],cache_dir=tmp,
                protected_block_refs={ordinary.block_ref},extra_line_ids={ordinary.line_id},
                transport=lambda _:vr.transport_result(vr.response("凡例小兒急驚門")))
            self.assertEqual(status,"completed")
            self.assertFalse(rows[0]["applied"])
            self.assertEqual(rows[0]["fallback_reason"],"human_confirmed_requires_review")

class ReviewGuardApiCases(unittest.TestCase):
    setUp=base.Step2ReviewTests.setUp
    post=base.Step2ReviewTests.post
    api=base.Step2ReviewTests.api
    upload=base.Step2ReviewTests.upload
    review=base.Step2ReviewTests.review
    env=base.Step2ReviewTests.env

    def test_no_segments_real_app_never_writes_rejected_deletion(self):
        text="羌活款冬花桑白皮"
        pid=self.upload([text])
        self.assertEqual(base.store.get_blocks(pid)[0].segments,[])
        status,out=self.review(pid,"款冬花桑白皮")
        self.assertEqual(status,200,out)
        audit=out["vlm_review"]["audit"][0]
        self.assertFalse(audit["applied"])
        self.assertEqual(audit["proposed_ocr"],"款冬花桑白皮")
        status,fresh=self.api("GET",f"/api/pages/{pid}/ocr")
        self.assertEqual(status,200)
        self.assertEqual(fresh["blocks"][0]["text"],text)
        self.assertEqual(base.store.get_blocks(pid)[0].text,text)
