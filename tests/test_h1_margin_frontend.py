"""在 Node 中加载操作台的实际脚本，检查历史天头展示和上传完成后的请求顺序。"""
from pathlib import Path
import shutil
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
HARNESS = r"""
const fs = require("fs"), vm = require("vm"), assert = require("node:assert/strict");
const nodes = new Map();
const element = id => {
  if (!nodes.has(id)) nodes.set(id, {
    value:"", textContent:"", innerHTML:"", dataset:{},
    addEventListener(){}, removeAttribute(){}, setAttribute(){}, classList:{toggle(){}},
    querySelector(){return null;}, querySelectorAll(){return [];}
  });
  return nodes.get(id);
};
const document = {getElementById:element, querySelectorAll(){return [];}, addEventListener(){}};
const window = {addEventListener(){}};
const ctx = vm.createContext({window,document,assert,FormData:class {append(){}},console});
for (const file of ["column-evidence.js","workbench.js"]) {
  vm.runInContext(fs.readFileSync("app/web/"+file, "utf8"),ctx,{filename:file});
}
vm.runInContext(`
  const evidence = window.ColumnEvidence;
  const top = (side, parsed_text) => ({region_type:"top_margin", evidence_state:"verified",
    accepted_for_associated_text:true, side, parsed_text, reading_order:side==="right"?2:3});
  function show(raw_regions, extra={}, reviews=[]) {
    const page = {engine:"h1_v2",blocks:[{line_id:"a",text:"正文",block_ref:"b"}],
      layout:{detail:{raw_regions,...extra}}};
    S.page = normalizePage("page", {page,ocr_review_items:reviews});
    evidence.scan(S.page);
    renderTextTab();
    return $("lineList").innerHTML;
  }
`,ctx);
vm.runInContext(fs.readFileSync(0,"utf8"),ctx);
"""


@unittest.skipUnless(shutil.which("node"), "未安装 Node.js")
class MarginFrontendTests(unittest.TestCase):
    def check_script(self, script):
        result = subprocess.run(
            [shutil.which("node"), "-e", HARNESS], input=script, cwd=ROOT,
            capture_output=True, encoding="utf-8", timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_old_pending_rows_do_not_appear_in_count_history_or_text(self):
        self.check_script(r"""
const pending = {...top("right","卜"),evidence_state:"pending",accepted_for_associated_text:false,
  review_required:true,review_reason:"edge_or_binding_fragment"};
const raw = [pending, {...pending,side:"left",parsed_text:"·"}, {region_type:"body",parsed_text:"保留"}];
const items = raw.map((_,index)=>({index,source:"raw_regions",key:String(index),
  status:index===1?"dismissed":"pending"}));
items.push({index:0,source:"top_margin_pending",key:"3",status:"pending"});
const html = show(raw,{top_margin_pending:[{parsed_text:"疑"}]},items);
assert.match(html,/正文/);
assert.doesNotMatch(html,/眉批|卜|疑/);
const audit=evidence.audit(S.page);
assert.equal(audit.count,1);
assert.equal(audit.history,"");
assert.match(audit.html,/正文识别待核（1）/);
assert.match(audit.html,/保留/);
assert.doesNotMatch(audit.html,/眉批|天头|残片|卜|疑/);
assert.equal(items.length,4);
""")

    def test_only_accepted_text_in_both_reading_modes(self):
        self.check_script(r"""
const right=top("right","妙"), left=top("left","可用<原>");
const rows=[left,right], original=JSON.stringify(rows);
let html=show(rows);
assert.match(html,/天头及眉批.*右半叶.*妙.*左半叶.*可用&lt;原&gt;/);
assert.equal(JSON.stringify(rows),original);
assert.equal(S.page.blocks.length,1);
assert.equal($("cntText").textContent,1);
assert.equal(evidence.audit(S.page).count,0);
S.page.column_alignment={page_id:"page",content_version:1,review_count:0,
  columns:[{side:"right",physical_column_index:1,parent_block_ref:"b",original_range:[0,2],
    column_id:"a",fragments:[{start:0,text:"正文"}]}]};
highlightLines=()=>{};
renderScan=()=>{};
$("viewColumns").onclick();
assert.match($("lineList").innerHTML,/data-lane="0".*天头及眉批.*妙.*可用/);
assert.match(show([right,{...left,evidence_state:"blank"}]),/妙/);
assert.doesNotMatch($("lineList").innerHTML,/左半叶|可用/);
assert.doesNotMatch(show([{...right,recognition_scheduled:false},
  {...left,accepted_for_associated_text:false},top("right","。")]),/眉批/);
assert.match(show(undefined,{top_margin_verified:"甚效"}),/甚效/);
$("lineSearch").value="妙";
assert.match(show(rows),/妙/);
assert.doesNotMatch($("lineList").innerHTML,/可用|没有匹配/);
""")

    def test_upload_does_not_wait_for_catalog_or_replace_current_page(self):
        self.check_script(r"""
(async()=>{
  const opened=[];
  api=async()=>({page_id:"new"});
  selectPage=async id=>opened.push(id);
  let release;
  notifyBookChanged=()=>new Promise(resolve=>{release=resolve;});
  const entry={status:"waiting",bookId:"",selection:S.selection,demo:true};
  recognitionQueue.push({...entry});
  const run=processRecognitionQueue();
  await Promise.resolve();
  assert.deepEqual(opened,["new"]);
  release();
  await run;
  for (const other of [{existingPage:"old"},{selection:S.selection-1},{bookId:"elsewhere"}]) {
    recognitionQueue.push({...entry,...other});
    const next=processRecognitionQueue();
    await Promise.resolve();
    release();
    await next;
  }
  assert.deepEqual(opened,["new"]);
  assert.ok(recognitionQueue.every(i=>i.status==="success"));
})();
""")
