"""Regression cases for sealed pre-upgrade jobs and original image receipts."""
import unittest

from app import store
from app.schemas import Block, OCRResult
from app.semantic_db import current, database
from app.semantic_jobs import materialize
from app.semantic_source import SourceError
from app.semantic_graph import current_graph
from app.semantic_publication import publication
from extract.deepseek_primary import replay, workbench_view
from extract.semantic_card.protocol import compact, fingerprint
from tests import test_semantic_workflow as workflow
from tests.primary_fixtures import card, drug, object_


class ReviewReplay(unittest.TestCase):
    def setUp(self):
        c = self.c = workflow.SemanticWorkflow()
        c.setUp()
        self.addCleanup(c.doCleanups)

    def legacy_job(self, compiler):
        c = self.c
        c.book = store.create_book("跨列引文").book_id
        for n,text in enumerate(["雲散治風\n","痺甲根二分"],1):
            pid = f"legacy-{n}"
            b = Block(page_id=pid,line_id="l",block_ref=pid+":c",bbox=[10,12,80,105],
                      text=text,conf=.99,reading_order=0,col_id=1)
            store.save_ocr_page(OCRResult(page_id=pid,image_path=str(c.paths[n-1]),blocks=[b],
                                is_demo=False,width=90,height=120,engine="rapidocr"),
                                book_id=c.book,page_no=n)
        c.doc=object_(card(drug("B2:甲根","B2:二分"),
                           a=[dict(k="主治",q="B1:治風|B2:痺",atoms=["風痺"])]))
        c.generate()
        with database(write=True) as con:
            job=current(con,c.book)
            payload,_=materialize(job)
            payload.pop("grounding_version")
            if compiler=="1.0":
                payload.pop("compiler_version")
            # H1 in the previous source adapter had no per-character score.
            for b in payload["item"]["blocks"]:
                b.update(conf=None,evidence_status="review")
                b["ocr"]=dict(engine="h1_v2",source_review=True,precision="block",evidence_status="")
            legacy=workbench_view(replay(payload["item"],payload["responses"],
                                         compiler_version=compiler,legacy_grounding=True))
            self.assertFalse(legacy["formulas"][0]["attributes"])
            payload.update({k:legacy[k] for k in ("source_version","dependency_version","review_digest")})
            digest=fingerprint(payload)
            con.execute("UPDATE semantic_jobs SET payload=?,digest=? WHERE job_id=?",
                        (compact(payload),digest,job["job_id"]))
        return payload,digest

    def assert_replay(self, compiler):
        c = self.c
        payload,digest=self.legacy_job(compiler)
        m=c.model()
        self.assertEqual(m["review_counts"]["pending"],0)
        self.assertGreater(m["review_counts"]["optional"],0)
        self.assertFalse(any(f["text_verified"] for f in m["facts"].values()))
        key=m["tables"]["formulas"][0]["attributes"][0]
        f=m["facts"][key]
        self.assertTrue(f["unscored_ocr"])
        self.assertEqual(f["value"],"風\n痺")
        self.assertEqual([p["quote"] for p in f["evidence"]],["風\n","痺"])
        self.assertTrue(any(e["subject"]==key for e in current_graph(c.book)["graph"]["links"]))
        self.assertFalse(publication(c.book)["formulas"])
        c.act(key,"confirm_field")
        self.assertTrue(c.model()["facts"][key]["semantic_verified"])
        self.assertFalse(publication(c.book)["formulas"])
        with database() as con:
            job = current(con,c.book)
            self.assertEqual(job["digest"],digest)
            self.assertEqual(materialize(job)[0],payload)
        bad = dict(payload,review_digest="changed")
        with self.assertRaises(SourceError):
            materialize(dict(job,payload=compact(bad),digest=fingerprint(bad)))

    def test_compiler_1_keeps_original_seal(self):
        self.assert_replay("1.0")

    def test_compiler_2_keeps_original_seal(self):
        self.assert_replay("2.0")

    def test_region_validation_matches_full_replay_with_bad_and_good_records(self):
        c=self.c
        c.generate()
        c.act(c.t,"text")
        with database() as con:
            p,v=materialize(current(con,c.book))
        b=p["item"]["blocks"][0]
        verified=dict(source="isolated_test",review_id="a",source_version=v["source_version"],
                      page_id=b["page_id"],block_ref=b["block_ref"],bbox=b["bbox"],
                      text="雲散",start=1,end=3)
        records=[verified,dict(verified,review_id="b",bbox=[1,1,4,4]),
                 dict(verified,review_id="c",source_version="stale"),
                 dict(verified,review_id="d",text="別方"),dict(verified,review_id="e",source="other")]
        args=dict(compiler_version="2.0",verified_regions=records,
                  verify_region=lambda r:r["source"]=="isolated_test")
        full=workbench_view(replay(p["item"],p["responses"],**args))
        fast=replay(p["item"],p["responses"],**args,regions_only=True)
        self.assertEqual(len(fast["verified_regions"]),1)
        self.assertEqual(len(fast["rejected_verifications"]),4)
        self.assertEqual(fast,{k:full[k] for k in fast})
        with self.assertRaises(ValueError):
            replay(p["item"],p["responses"],regions_only=True)
