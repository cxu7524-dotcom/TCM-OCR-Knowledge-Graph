import json
from pathlib import Path
from dataclasses import replace
import shutil
import subprocess
import unittest
from unittest.mock import patch

from app import main, store
from app.schemas import OCRResult
from ocr import pipeline
from tests import test_ocr_segment_persistence as persistence
from tests import test_step2_vlm_review as base
from tests.test_vlm_review import transport_result


class ReviewStateCases(unittest.TestCase):
    setUp=base.Step2ReviewTests.setUp
    post=base.Step2ReviewTests.post
    api=base.Step2ReviewTests.api
    change=base.Step2ReviewTests.change
    upload_fixture=persistence.OcrSegmentPersistenceTests.upload_fixture
    snapshot=persistence.OcrSegmentPersistenceTests.snapshot
    env=base.Step2ReviewTests.env

    def block(self,pid,line="R001",x=6,text="明阿膠",order=1,col=2):
        return persistence.OcrSegmentPersistenceTests.block(self,pid,line,x,text,order,col)

    def make_page(self):
        pid,_=self.upload_fixture()
        page=OCRResult.from_dict(self.snapshot(pid))
        second=self.block(pid,line="R002",x=41,text="凡例",order=2,col=3)
        page.blocks.append(second)
        store.save_ocr_page(page)
        return pid,second

    def request_review(self,pid, *, include_confirmed=False, after=None):
        original=pipeline.review_ocr_with_vlm
        def send(payload):
            prompt=payload["messages"][1]["content"][0]["text"]
            if "明阿膠" in prompt and after is None:
                return transport_result({"changed":True,"needs_review":False,"confidence":.99,
                    "operations":[{"type":"insert","start":3,"end":3,"original":"","proposed":"炒"}]})
            if "明阿膠炒" in prompt and after:
                return transport_result({"changed":True,"needs_review":False,"confidence":.99,"after_ocr":after})
            return transport_result({"changed":False,"needs_review":True,"confidence":.8,"after_ocr":""})
        def run(page,path,**kw):
            return original(page,path,transport=send,**kw)
        cfg=replace(pipeline.CONFIG,ocr=replace(pipeline.CONFIG.ocr,vlm_review_cache_dir=str(Path(store.PATHS.store_dir)/"cache")))
        with patch.dict("os.environ",self.env),patch.object(pipeline,"CONFIG",cfg),patch.object(main,"review_ocr_with_vlm",side_effect=run):
            return self.api("POST",f"/api/pages/{pid}/vlm-review"+("?include_confirmed=true" if include_confirmed else ""))

    def decision(self,pid,rid,action,token):
        return self.api("POST",f"/api/pages/{pid}/vlm-review/items/{rid}/decision",
                        {"action":action,"request_id":token})

    def check_state(self,pid,rid,status,body,effective,non_target=None):
        code,r=self.api("GET",f"/api/pages/{pid}/ocr")
        self.assertEqual(code,200)
        full=[self.snapshot(pid),json.loads((Path(store.PATHS.store_dir)/"pages"/f"{pid}.json").read_text(encoding="utf-8"))["page"],r["page"]]
        for page in full:
            self.assertEqual(next(b for b in page["blocks"] if b["line_id"]=="R001")["text"],body)
            e=next(a for a in page["vlm_review_audit"] if a.get("review_id")==rid)
            self.assertEqual((e["auto_applied"],e["effective_applied"],e["effective_text"],e["effective_status"]),
                             (False,effective,body,status))
            self.assertFalse(e["applied"])
            self.assertEqual(e["after_ocr"],"明阿膠炒")
            self.assertTrue(e["fallback_reason"])
            op=e["character_operations"][0]
            self.assertFalse(op["applied"])
            self.assertEqual(op["effective_applied"],effective)
            if non_target is not None:
                self.assertEqual(next(b for b in page["blocks"] if b["line_id"]=="R002")["segments"],non_target.segments)
        item=next(x for x in r["vlm_review_items"] if x["review_id"]==rid)
        self.assertEqual(item["effective_status"],status)
        self.assertEqual(item["effective_applied"],effective)
        self.assertEqual(item["effective_text"],body)
        return r["content_version"],item

    def test_pending_accept_revert_reaccept_and_supersede_across_surfaces(self):
        pid,second=self.make_page()
        code,r=self.request_review(pid)
        self.assertEqual(code,200,r)
        rid=next(i["review_id"] for i in r["vlm_review_items"] if i["line_id"]=="R001")
        version,item=self.check_state(pid,rid,"pending_manual","明阿膠",False,second)
        for offset,(action,status,body,active) in enumerate(
                (("accept","accepted","明阿膠炒",True),("revert","reverted","明阿膠",False),
                 ("accept","accepted","明阿膠炒",True)),1):
            token=f"same-{offset}"
            self.assertEqual(self.decision(pid,rid,action,token)[0],200)
            self.assertTrue(self.decision(pid,rid,action,token)[1]["idempotent"])
            current,item=self.check_state(pid,rid,status,body,active,second)
            self.assertEqual(current,version+offset)
            self.assertEqual(item["decision_source"],"human")
            self.assertEqual(len(item["events"]),offset)
            self.assertEqual(store.get_blocks(pid)[0].segments,[])
        self.assertEqual(self.change(pid,item["block_ref"],"明膠校記")[0],200)
        self.check_state(pid,rid,"superseded","明膠校記",False,second)
        self.assertEqual(self.decision(pid,rid,"revert","stale")[0],409)

    def test_confirmed_text_survives_fresh_review_and_history_is_retained(self):
        pid,second=self.make_page()
        code,r=self.request_review(pid)
        self.assertEqual(code,200,r)
        original=next(i for i in r["vlm_review_items"] if i["line_id"]=="R001")
        self.assertEqual(self.decision(pid,original["review_id"],"accept","one")[0],200)
        code,updated=self.request_review(pid,include_confirmed=True,after="明阿膠焙")
        self.assertEqual(code,200,updated)
        self.assertEqual(store.get_blocks(pid)[0].text,"明阿膠炒")
        items={i["review_id"]:i for i in updated["vlm_review_items"]}
        self.assertTrue(items[original["review_id"]]["effective_applied"])
        newest=next(i for i in updated["vlm_review_items"]
                    if i["line_id"]=="R001" and i["review_id"]!=original["review_id"])
        self.assertFalse(newest["effective_applied"])
        self.assertEqual(newest["effective_text"],"明阿膠炒")

    @unittest.skipUnless(shutil.which("node"),"Node.js is required for workbench logic")
    def test_frontend_labels_effective_operations_not_historical_auto_flag(self):
        run=r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const src=fs.readFileSync('app/web/workbench.js','utf8');
const ctx={_VLM_FALLBACK_ZH:{}};
vm.createContext(ctx);
vm.runInContext(src.slice(src.indexOf('function validBox('),src.indexOf('\nfunction normalizePage(')),ctx);
for(const [status,effective,text,label] of [
  ['pending_manual',false,'明阿膠','待處理'],
  ['accepted',true,'明阿膠炒','人工已采纳'],
  ['reverted',false,'明阿膠','已撤销'],
  ['superseded',false,'校記','已被后续修改']
]){
 const a={applied:false,effective_status:status,effective_applied:effective,effective_text:text,
          character_operations:[{type:'insert',proposed:'炒',applied:false,effective_applied:effective}]};
 const d=Object.fromEntries(ctx.diagnosticDetails({kind:'review',audit:a}));
 if(status!=='pending_manual') assert.strictEqual(d['复核状态'],label);
 assert.strictEqual(d['采用文字'],text);
 assert.match(d['字符操作'], effective ? /已生效/ : /未生效/);
 assert.strictEqual(ctx.vlmEffectiveApplied(a),effective);
}
assert.strictEqual(ctx.vlmEffectiveApplied({applied:true}),true);
"""
        result=subprocess.run([shutil.which("node"),"-e",run],capture_output=True,text=True,encoding="utf-8")
        self.assertEqual(result.returncode,0,result.stderr)
