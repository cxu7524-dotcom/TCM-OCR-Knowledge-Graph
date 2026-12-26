"""Offline contract tests. Invented text, generated pixels and injected replies only."""
from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException, Request
from PIL import Image
from pydantic import ValidationError

from app import main, store, semantic_auth as auth, semantic_jobs as jobs
from app import semantic_review as review, semantic_worker as worker
from app.schemas import Block, OCRResult
from app.semantic_db import current, database, latest
from app.semantic_facts import dose_parts
from app.semantic_publication import publication
from app.semantic_routes import Decision
from app.semantic_source import Locations, SourceError, adapt, snapshot
from extract.deepseek_primary.usage import PrimaryClient
from extract.semantic_card.protocol import compact, parse
from qa.approved import EMPTY
from tests.primary_fixtures import card, drug, group, object_, pairs


def request(**overrides):
    headers = {"host":"127.0.0.1:8100", "origin":"http://127.0.0.1:8100",
               "x-workbench-action":"semantic", **overrides}
    return Request(dict(type="http", server=("127.0.0.1",8100), client=("127.0.0.1",1234),
                        path="/api", scheme="http", query_string=b"", method="POST",
                        headers=[(k.encode(),v.encode()) for k,v in headers.items()]))


class SemanticWorkflow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        uploads = self.root/"uploads"
        uploads.mkdir()
        paths = SimpleNamespace(store_dir=self.root, db_path=self.root/"test.db",
                                uploads_dir=uploads, ensure_dirs=lambda: None)
        for p in [patch.object(store,"PATHS",paths), patch.dict(os.environ, {
                      "TCM_SEMANTIC_LIVE":"0","TCM_SEMANTIC_TEST":"1"})]:
            p.start()
            self.addCleanup(p.stop)
        self.operator = auth.configured()
        self.book = store.create_book("单元夹具").book_id
        self.paths = []
        self.text = ["𠀀雲散甲根炙五分半", "乙葉丙實各一錢"]
        self.doc = object_(card(drug(d="B1:五分半",p="B1:炙"),drug("B2:乙葉","@G1",2),
                                drug("B2:丙實","@G1",3),g=[group("23",q="B2:各一錢")]))
        for n, value in enumerate(self.text,1):
            pid = f"scan-{n}"
            path = uploads/f"P2026010100000{n}-abcdef.png"
            Image.new("RGB",(90,120),(n,100,8)).save(path)
            self.paths.append(path)
            b = Block(page_id=pid, line_id="line", block_ref=pid+":a", bbox=[10,12,80,105],
                      text=value, conf=.93, reading_order=0, col_id=1)
            store.save_ocr_page(OCRResult(page_id=pid, image_path=str(path), blocks=[b], is_demo=False,
                                width=90,height=120,engine="rapidocr"), book_id=self.book,page_no=n)

    def enter(self, **kw):
        with database() as con:
            stamp = snapshot(con,self.book)["stamp"]
        payload = dict(engine="deepseek_primary",whole_book=True,source_stamp=stamp)
        return main._BookExtractRequest(**{**payload, **kw})

    def start(self):
        with patch.object(jobs._pool,"submit") as submit:
            reply = jobs.start(self.book,self.enter(),request())
            self.assertIsNone(reply["reused"])
            submit.assert_called_once()
            return submit.call_args.args[1]

    def fake(self,job,item,info):
        replies = pairs(item,self.doc)
        replies[0][1].update(usable=True,schema_ok=True)
        return replies

    def generate(self, collector=None, status="complete"):
        job = self.start()
        with patch.object(jobs,"_collect",side_effect=collector or self.fake):
            jobs._run(job)
        with database() as conn:
            last = latest(conn,self.book)
            self.assertEqual(last["status"],status,last["info"])
        if status in ("complete","partial"):
            model = self.model()
            self.t = model["formulas"][0]["title"]
            self.rows = [r["fields"] for r in model["formulas"][0]["rows"]]
            self.h = self.rows[0]["owner"]
            self.d = self.rows[0]["dose"]
        return job

    def model(self):
        return jobs.read_state(self.book,None)["current"]

    def command(self,k,act,**kwargs):
        m = self.model()
        f = m["facts"][k]
        data = dict(subject=k,action=act,revision=m["job"]["revision"],request_id=secrets.token_hex(12),
                    job_id=m["job"]["job_id"],source_version=m["source_version"],
                    dependency_version=f["dependency_version"],members=f["members"])
        return Decision(**{**data,**kwargs})

    def act(self,*args,**kw):
        return review.decide(self.book,self.command(*args,**kw),self.operator)

    def approve(self,*keys):
        for k in keys:
            for action in ("text","semantic","publish"):
                self.act(k,action)

    def query(self,q="雲散中的甲根剂量是多少？"):
        return main.ask(dict(scope="approved", mode="expert",book_id=self.book,question=q,
                             history=[{"role":"assistant","content":"泄漏"}],web=True))

    def test_unicode_and_real_page_keys(self):
        with database() as conn:
            item = adapt(snapshot(conn,self.book,include_pages=True))
        self.assertEqual(item["source_type"],"ocr")
        self.assertEqual(len(item["scans"]),2)
        p = Locations(item).resolve("leaf-1-part-1",1,3)
        self.assertEqual((p["page_id"],p["quote"],p["precision"]),("scan-1","雲散","block"))
        with self.assertRaises(SourceError):
            Locations(item).resolve("leaf-1-part-1",1,200)
        self.assertEqual(dose_parts("五分半"),dict(dose="五分半",amount="五",unit="分",fraction="半"))

    def test_gate_and_independent_steps(self):
        self.generate()
        self.assertEqual(self.query()["answer"],EMPTY)
        for action in ("semantic","publish"):
            with self.assertRaises(SourceError):
                self.act(self.d,action)
        self.act(self.d,"text")
        with self.assertRaises(SourceError):
            self.act(self.d,"semantic")
        self.approve(self.t,self.h)
        self.act(self.d,"semantic")
        self.assertEqual(self.query()["answer"],EMPTY)
        self.act(self.d,"publish")
        out = self.query()
        self.assertIn("五分半",out["answer"])
        self.assertIn("不代表完整处方",out["answer"])
        self.assertEqual(len(out["evidence"]),3)
        self.assertTrue(all(e["approval_id"] and e["page_id"]=="scan-1" for e in out["evidence"]))
        for q in ["雲散中的甲根如何炮制？","雲散中乙葉的剂量是多少？","我能用雲散吗？","雲散治疗我的咳嗽吗？"]:
            self.assertEqual(self.query(q)["answer"],EMPTY)
        self.assertEqual(len(publication(self.book)["triples"]),2)

    def test_shared_group_is_one_review_and_cannot_invent_owners(self):
        self.generate()
        self.approve(self.t)
        group_key = self.rows[1]["dose"]
        self.assertEqual(group_key,self.rows[2]["dose"])
        self.assertTrue(self.model()["formulas"][0]["rows"][1]["cross"])
        fact = self.model()["facts"][group_key]
        self.assertEqual(fact["blocked"],"")
        self.assertEqual(len(fact["members"]),2)
        for forged in ([],fact["members"][:1],fact["members"][::-1]):
            with self.assertRaises(SourceError):
                self.act(group_key,"text",members=forged)
        self.act(group_key,"text")
        self.act(group_key,"semantic")
        with self.assertRaises(SourceError):
            self.act(group_key,"publish")
        self.approve(self.rows[1]["owner"],self.rows[2]["owner"])
        self.act(group_key,"publish")
        tree = publication(self.book)
        self.assertEqual(len(tree["graph"]["nodes"]),4)
        links = [e for e in tree["graph"]["links"] if e["subject"]==group_key]
        self.assertEqual(len(links),2)
        self.assertTrue(all(e["shared_members"]==fact["members"] for e in links))
        response = self.query("雲散中乙葉的剂量是多少？")
        self.assertIn("共享",response["answer"])
        self.assertEqual({e["page_id"] for e in response["evidence"]},{"scan-1","scan-2"})
        self.act(self.rows[2]["owner"],"reject")
        self.assertFalse(self.model()["facts"][group_key]["text_verified"])
        self.assertEqual(self.query("雲散中乙葉的剂量是多少？")["answer"],EMPTY)

    def test_revoke_defer_restore(self):
        self.generate()
        self.approve(self.t,self.h,self.d)
        self.assertEqual(self.act(self.h,"revoke")["invalidated"],[self.d])
        self.assertFalse(self.query()["answered"])
        self.act(self.h,"publish")
        self.assertFalse(self.query()["answered"])
        self.act(self.d,"publish")
        self.assertTrue(self.query()["answered"])
        self.act(self.t,"defer")
        self.assertEqual(publication(self.book)["formulas"],[])
        self.assertFalse(self.model()["facts"][self.h]["semantic_verified"])

    def test_request_id_and_revision(self):
        self.generate()
        command = self.command(self.t,"text")
        old = self.command(self.h,"text")
        first = review.decide(self.book,command,self.operator)
        again = review.decide(self.book,command,self.operator)
        self.assertTrue(again["reused"])
        self.assertEqual(again["review_id"],first["review_id"])
        with self.assertRaises(SourceError):
            review.decide(self.book,command.model_copy(update={"subject":self.h}),self.operator)
        with self.assertRaises(HTTPException):
            review.decide(self.book,old,self.operator)
        with self.assertRaises(SourceError):
            self.act(self.h,"text",dependency_version="wrong")
        self.assertEqual(len(self.model()["audit"]),1)

    def test_fake_booleans_and_origin(self):
        self.generate()
        with self.assertRaises(ValidationError):
            Decision(**self.command(self.t,"text").model_dump(),publish_approved=True)
        with self.assertRaises(ValidationError):
            self.enter(allow_cloud="true")
        for req in (request(origin="https://elsewhere.test"),request(**{"x-forwarded-for":"127.0.0.1"}),
                    request(host="elsewhere.test:8100"),request(**{"x-workbench-action":""})):
            with self.assertRaises(HTTPException):
                auth.local_operator(req)
        with patch.object(main.qa_web_rag,"web_supplement_answer") as fetch:
            with self.assertRaises(HTTPException):
                main.qa_web_supplement(dict(scope="approved",question="另查"))
            fetch.assert_not_called()
        self.assertEqual(auth.local_operator(request()), self.operator)
        with self.assertRaises(HTTPException):
            jobs.start(self.book,self.enter(allow_cloud=True,public_text=True),request())
        with self.assertRaises(HTTPException):
            review.decide(self.book,self.command(self.t,"text"),auth.Operator("正式操作员",False))

    def test_content_changes_during_collect_abort(self):
        def change(job,item,info):
            with database(write=True) as conn:
                conn.execute("UPDATE pages SET content_version=content_version+1 WHERE page_id='scan-1'")
            return self.fake(job,item,info)
        self.generate(change,"stale")
        self.assertIsNone(self.model())
        self.assertEqual(publication(self.book)["graph"]["nodes"],[])

    def test_page_order_aba_is_stale(self):
        self.generate()
        self.approve(self.t)
        pending = self.command(self.h,"text")
        with database(write=True) as con:
            for new in (10,1):
                con.execute("UPDATE pages SET page_no=? WHERE page_id='scan-1'",(new,))
        self.assertIsNone(self.model())
        self.assertTrue(publication(self.book)["stale"])
        with self.assertRaises(HTTPException):
            review.decide(self.book,pending,self.operator)

    def test_image_substitution_or_missing_pixels(self):
        self.generate()
        self.approve(self.t)
        Image.new("RGB",(90,120),"black").save(self.paths[0])
        self.assertEqual(publication(self.book)["formulas"],[])
        self.paths[1].unlink()
        self.generate()
        with self.assertRaises(SourceError):
            self.act(self.rows[1]["owner"],"text")

    def test_duplicate_job_and_stale_input(self):
        job = self.start()
        with patch.object(jobs._pool,"submit") as submit:
            duplicate = jobs.start(self.book,self.enter(),request())
            self.assertEqual(duplicate["reused"],"running")
            self.assertEqual(duplicate["job"]["job_id"],job["job_id"])
            with self.assertRaises(HTTPException):
                jobs.start(self.book,self.enter(source_stamp="old"),request())
            submit.assert_not_called()
        with patch.object(jobs,"_collect",side_effect=self.fake):
            jobs._run(job)
        self.assertEqual(jobs.start(self.book,self.enter(),request())["reused"],"saved")

    def test_sealed_payload_and_event_corruption(self):
        self.generate()
        self.approve(self.t)
        with database(write=True) as con:
            event = parse(con.execute("SELECT event FROM semantic_events ORDER BY seq").fetchone()[0])
            event["operator"] = "伪造"
            con.execute("UPDATE semantic_events SET event=? WHERE seq=1",(compact(event),))
        with self.assertRaises(SourceError):
            publication(self.book)
        self.assertEqual(self.query()["answer"],EMPTY)
        with database(write=True) as con:
            con.execute("UPDATE semantic_jobs SET payload='{}'")
        with self.assertRaises(SourceError):
            self.model()

    def test_canonical_verifier_rejects_modified_coordinates(self):
        self.generate()
        self.act(self.t,"text")
        captures = []
        def inspect(*args,**kwargs):
            record = kwargs["verified_regions"][0]
            verify = kwargs["verify_region"]
            self.assertTrue(verify(record))
            for key in ("bbox","text","start","review_id","source","image_version","scan_page_id","operator"):
                self.assertFalse(verify(dict(record,**{key:"untrusted"})))
            captures.append(record)
            return jobs.replay(*args,**kwargs)
        with patch.object(review,"replay",side_effect=inspect):
            self.model()
        self.assertEqual(len(captures),1)

    def test_uncertain_transport_never_sends_twice(self):
        transport = Mock(side_effect=TimeoutError)
        def fail(job,item,info):
            client = PrimaryClient(self.root/"requests",request_limit=4,offline=False,
                                   transport=transport,origin="test-no-network")
            raw = compact(item)
            for _ in range(2):
                result = worker.collect_book(item,"p1",client,info["attempts"].append)
            self.assertEqual(raw,compact(item))
            return result
        self.generate(fail,"failed")
        self.assertIsNone(self.model())
        transport.assert_called_once()
        body = transport.call_args.args[0].decode("utf8")
        wire = json.loads(json.loads(body)["messages"][-1]["content"])
        self.assertNotIn("hints",wire)
        self.assertEqual(set(wire),{"blocks","protocol"})
        for forbidden in [self.book,"scan-1",str(self.root),"identity_token","image_path","review_id"]:
            self.assertNotIn(forbidden,body)
        usage = json.loads((self.root/"requests/usage.json").read_text("utf8"))
        self.assertEqual(len(usage["requests"]),1)
        self.assertEqual(usage["requests"][0]["状态"],"timeout")
        with database() as con:
            self.assertIsNone(current(con,self.book))

    def test_correction_must_be_a_real_bound_interval_then_review_again(self):
        self.doc["formulas"][0]["rows"][0]["d"] = "B1:五分"
        self.generate()
        self.approve(self.t,self.h)
        edit = dict(page_id="scan-1",block_ref="scan-1:a",start=6,end=9,quote="五分半")
        for bad in (dict(edit,quote="六分半"),dict(edit,start=99),dict(edit,start=3,end=5,quote="甲根"),
                    dict(edit,start=5,end=6,quote="炙"),dict(edit,page_id="other")):
            with self.assertRaises(SourceError):
                self.act(self.d,"correct",edit=bad,note="单元测试")
        self.act(self.d,"correct",edit=edit,note="单元测试补全原文")
        after = self.model()["facts"][self.d]
        self.assertTrue(after["manual"])
        self.assertFalse(after["text_verified"])
        self.assertEqual(self.query()["answer"],EMPTY)
        self.approve(self.d)
        self.assertIn("五分半",self.query()["answer"])

    def test_same_names_do_not_merge_occurrences(self):
        with database(write=True) as con:
            con.execute("UPDATE pages SET page_no=3 WHERE page_id='scan-2'")
        pid = "scan-extra"
        b = Block(page_id=pid,line_id="a",block_ref="extra",text="雲散甲根二分",
                  conf=.98,bbox=[10,12,80,105],col_id=1)
        store.save_ocr_page(OCRResult(page_id=pid,image_path=str(self.paths[0]),blocks=[b],is_demo=False,
                            width=90,height=120,engine="rapidocr"),book_id=self.book,page_no=2)
        self.doc = object_(card(drug(d="B1:五分半")),card(drug("B2:甲根","B2:二分"),t="B2:雲散",fid="F2"))
        self.generate()
        forms = self.model()["formulas"]
        self.assertEqual(len(forms),2)
        for f in forms:
            fields = f["rows"][0]["fields"]
            self.approve(f["title"],fields["owner"],fields["dose"])
        graph = publication(self.book)["graph"]
        self.assertEqual(len(graph["nodes"]),6)
        self.assertEqual(len({n["id"] for n in graph["nodes"]}),6)
        answer = self.query()["answer"]
        self.assertTrue(all(v in answer for v in ("五分半","二分","第1页","第2页")))

    def test_recheck_before_serving_a_slow_projection(self):
        from app import semantic_publication as pub
        self.generate()
        self.approve(self.t,self.h,self.d)
        render = pub._formulas
        def interleaved(reviewed):
            projection = render(reviewed)
            self.assertTrue(projection)
            with database(write=True) as conn:
                conn.execute("UPDATE pages SET content_version=content_version+1 WHERE page_id='scan-2'")
            return projection
        with patch.object(pub,"_formulas",side_effect=interleaved):
            self.assertEqual(self.query()["answer"],EMPTY)
        self.assertTrue(publication(self.book)["stale"])

    def test_same_revision_race_confirms_one_event(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        self.generate()
        cmd1 = self.command(self.t,"text")
        cmd2 = self.command(self.t,"text")
        sync = Barrier(2)
        validate = review.Review.validate_regions
        def paused(instance):
            validate(instance)
            sync.wait(timeout=20)
        def submit(cmd):
            try:
                review.decide(self.book,cmd,self.operator)
                return 200
            except HTTPException as exc:
                return exc.status_code
        with patch.object(review.Review,"validate_regions",paused), ThreadPoolExecutor(2) as pool:
            result = list(pool.map(submit,[cmd1,cmd2]))
        self.assertEqual(sorted(result),[200,409])
        self.assertEqual(len(self.model()["audit"]),1)

    def test_unresolved_window_preserves_only_usable_candidates(self):
        def missing(job,item,info):
            return [((0,0,1,1),dict(usable=True,schema_ok=True,status="ok",request_id="synthetic",
                                   document=object_(card(drug(d="B1:五分半"))))),
                    ((1,1,2,2),dict(usable=False,reason="timeout",status="timeout",source="unresolved_window"))]
        self.generate(missing,"partial")
        model = self.model()
        self.assertEqual(model["job"]["failures"],["timeout"])
        self.assertEqual(model["job"]["usable"],1)
        self.assertTrue(any(t["kind"]=="coverage" for t in model["tickets"]))
        self.assertEqual(publication(self.book)["formulas"],[])
        self.assertEqual(self.query()["answer"],EMPTY)

    def test_missing_group_marker_is_not_verifiable(self):
        self.doc["formulas"][0]["g"][0]["m"] = ""
        self.generate()
        shared = self.rows[1]["dose"]
        self.assertTrue(self.model()["facts"][shared]["blocked"])
        with self.assertRaises(SourceError):
            self.act(shared,"text")

    def test_test_operator_cannot_be_used_on_default_project_path(self):
        from app.config import PathConfig
        with patch.object(store,"PATHS",PathConfig()):
            with self.assertRaises(HTTPException):
                auth.configured()

    def test_no_cross_book_review_or_answer(self):
        self.generate()
        other = store.create_book("不同书籍").book_id
        with self.assertRaises(HTTPException):
            review.decide(other,self.command(self.t,"text"),self.operator)
        self.approve(self.t,self.h,self.d)
        self.assertEqual(main.ask(dict(book_id=other,approved_only=True,
                                       question="雲散中的甲根剂量是多少？"))["answer"],EMPTY)
        self.assertFalse(publication(other)["formulas"])

    def test_interrupted_worker_late_commit_is_ignored(self):
        old = self.start()
        with database(write=True) as conn:
            conn.execute("UPDATE semantic_jobs SET updated='2000-01-01T00:00:00+00:00'")
        self.assertEqual(jobs.read_state(self.book,None)["last_job"]["status"],"interrupted")
        new = self.generate()
        self.assertFalse(jobs._step(old,{},final="complete",payload={"document":{}}))
        self.assertEqual(self.model()["job"]["job_id"],new["job_id"])

    def test_conditional_herb_needs_its_own_approved_modifiers(self):
        path = self.paths[0].parent/"P20260101000003-abcdef.png"
        Image.new("RGB",(90,120),(3,100,8)).save(path)
        block = Block(page_id="scan-3",line_id="line",block_ref="scan-3:a",bbox=[10,12,80,105],
                      text="月湯若寒加丁葉二分",conf=.93,reading_order=0,col_id=1)
        store.save_ocr_page(OCRResult(page_id="scan-3",image_path=str(path),blocks=[block],is_demo=False,
                            width=90,height=120,engine="rapidocr"),book_id=self.book,page_no=3)
        self.doc["formulas"].append(card(drug("B3:丁葉","B3:二分",op="加",c="B3:若寒"),
                                          fid="F2",t="B3:月湯"))
        self.generate()
        formula = self.model()["formulas"][1]
        keys = formula["rows"][0]["fields"]
        self.approve(formula["title"],keys["owner"])
        result = publication(self.book)
        row = result["formulas"][0]["rows"][0]
        self.assertEqual(row["relation"],"药味归属")
        self.assertEqual([t["relation"] for t in result["triples"]],["药味归属"])
        self.assertNotIn("operation",row)
        self.assertNotIn("condition",row)
        self.assertEqual(self.query("月湯由哪些药材组成？")["answer"],EMPTY)
        self.approve(keys["condition"],keys["operation"])
        approved = publication(self.book)
        self.assertEqual({t["relation"] for t in approved["triples"]},{"药味归属","加减","条件"})
        self.assertEqual(approved["formulas"][0]["rows"][0]["operation"]["value"],"加")
        self.act(keys["operation"],"revoke")
        self.assertEqual({t["relation"] for t in publication(self.book)["triples"]},{"药味归属","条件"})
