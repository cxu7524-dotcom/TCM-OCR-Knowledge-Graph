from pathlib import Path
import shutil
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]


class OcrOverlayTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "未安装 Node.js")
    def test_diagnostic_entries_and_details(self):
        script = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const source = fs.readFileSync('app/web/workbench.js', 'utf8');
const start = source.indexOf('function validBox(');
const end = source.indexOf('\nfunction normalizePage(', start);
assert.ok(start >= 0 && end > start);
const context = {_VLM_FALLBACK_ZH: {segment_alignment_failed: '分段未对齐'}};
vm.createContext(context);
vm.runInContext(source.slice(start, end), context);
assert.strictEqual(context.buildDiagnosticEntries({}).length, 0);
const covered = context.buildDiagnosticEntries({blocks: [{bbox: [0,0,10,90],
  segments: [{bbox: [0,0,10,80], seg_type:'dual_right', text:'乙', character_coverage: {
    needs_rerecognition: true, recognized_char_count:1, expected_count_min:2, expected_count_max:2,
    bands:[[0,0,10,40],[0,40,10,80]],
    candidates:[{text:'甲乙', reads:[{variant:'clahe_up2'}]}]
  }}]}]});
assert.deepStrictEqual(Array.from(covered,e=>e.kind),['normal','annotation','missing','character','character']);
assert.match(Object.fromEntries(context.diagnosticDetails(covered[2]))['局部重识别候选'], /甲乙/);
const page = {
  blocks: [{line_id: 'L1', bbox: [0, 0, 40, 100], text_original: '<img onerror=1>', text: '采用',
    segments: [{bbox: [1, 2, 10, 50], seg_type: 'dual_right', text: '分段'}]}],
  detections: [{line_id: 'L1', bbox: [0, 0, 40, 100], score: 0, status: 'kept', text: '初识'},
    {bbox: [2, 3, 15, 30], status: 'suppressed', parent_bbox: [0, 0, 40, 100]},
    {bbox: [50, 0, 60, 80], status: 'empty'}, {bbox: [0, 0, 0, 3], status: 'low'}],
  vlm_review_audit: [{line_id: 'L1', proposed_ocr: '建议', applied_ocr: '采用',
    fallback_reason: 'segment_alignment_failed'}]
};
const entries = context.buildDiagnosticEntries(page);
assert.deepStrictEqual(Array.from(entries, e => e.kind), ['normal', 'annotation', 'raw', 'raw', 'warning', 'review']);
const raw = entries.find(e => e.item.score === 0);
const detail = Object.fromEntries(context.diagnosticDetails(raw));
assert.strictEqual(detail['检测分数'], '0');
assert.strictEqual(detail['初识'], '<img onerror=1>');
assert.strictEqual(detail['分段'], '分段');
assert.strictEqual(detail['复核建议'], '建议');
assert.strictEqual(detail['复核状态'], '被拦截');
assert.strictEqual(detail['采用文字'], '采用');
assert.strictEqual(detail['未采用原因'], '分段未对齐');
assert.strictEqual(Object.fromEntries(context.diagnosticDetails(entries[3]))['未采用原因'], '检测框被抑制');
assert.deepStrictEqual(Array.from(entries[5].bbox), [0, 0, 40, 100]);
assert.strictEqual(context.buildDiagnosticEntries(null).length, 0);
for (const audit of [
  {applied: true}, {decision_status: 'accepted', requires_manual_review: true},
  {fallback_reason: 'unchanged_text'}, {fallback_reason: 'changed_not_true'},
  {fallback_reason: 'variant_only'}, {decision_status: 'failed'}
]) assert.strictEqual(context.buildDiagnosticEntries({vlm_review_audit: [{...audit, bbox: [0, 0, 1, 1]}]}).length, 0);
assert.strictEqual(context.diagnosticReviewStatus({decision_status: 'accepted'}), '人工已采纳');
assert.strictEqual(context.buildDiagnosticEntries({vlm_review_audit: [{review_id: 'r', bbox: [0, 0, 1, 1], requires_manual_review: true}],
  vlm_review_items: [{review_id: 'r', effective_status: 'accepted'}]}).length, 0);
assert.strictEqual(context.buildDiagnosticEntries({vlm_review_audit: [{bbox: [0, 0, 1, 1], requires_manual_review: true}]}).length, 1);
"""
        result = subprocess.run([shutil.which("node"), "-e", script], cwd=ROOT,
                                capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_interface_is_opt_in_and_uses_text_nodes(self):
        html = (ROOT / "app/web/index.html").read_text(encoding="utf-8")
        js = (ROOT / "app/web/workbench.js").read_text(encoding="utf-8")
        self.assertIn('id="btnDiagnostics" aria-pressed="false"', html)
        self.assertIn('id="diagnosticLayer" hidden', html)
        for category in ("normal", "raw", "warning", "annotation", "review"):
            self.assertIn('data-diagnostic-filter="' + category + '"', html)
        render = js[js.index("function renderDiagnostics()"):js.index('$("bboxLayer").onclick')]
        self.assertIn("text.textContent = value", render)
        self.assertNotIn("innerHTML", render)

    @unittest.skipUnless(shutil.which("node"), "未安装 Node.js")
    def test_render_clears_empty_page_and_orders_boxes(self):
        script = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const source = fs.readFileSync('app/web/workbench.js', 'utf8');
function element() { return {hidden: false, style: {}, children: [], textContent: '',
  replaceChildren() { this.children = []; }, appendChild(x) { this.children.push(x); },
  setAttribute() {}, classList: {toggle() {}}, append() {}}; }
const els = Object.fromEntries(['diagnosticPanel', 'diagnosticLayer', 'diagnosticDetail', 'bboxLayer', 'diagnosticHint', 'btnDiagnostics', 'diagnosticLegend'].map(x => [x, element()]));
const context = {$: id => els[id], document: {createElement: element},
  S: {diagnostics: true, pageId: '', diagnosticFilters: new Set(['normal']), diagnosticEntries: ['stale']},
  curPage: () => context.page, page: null, _VLM_FALLBACK_ZH: {}};
vm.createContext(context);
vm.runInContext(source.slice(source.indexOf('function validBox('), source.indexOf('\nfunction normalizePage(')) +
  source.slice(source.indexOf('function renderDiagnostics()'), source.indexOf('$("bboxLayer").onclick')), context);
context.renderDiagnostics();
assert.strictEqual(els.bboxLayer.hidden, true);
assert.strictEqual(els.diagnosticLayer.children.length, 0);
assert.strictEqual(context.S.diagnosticEntries.length, 0);
context.page = {id: 'page', width: 100, height: 100, blocks: [{bbox: [0, 0, 10, 10]}, {bbox: [0, 0, 90, 90]}]};
context.S.pageId = 'page'; context.renderDiagnostics();
assert.strictEqual(els.diagnosticLayer.children[0].style.width, '90%');
assert.strictEqual(els.diagnosticLayer.children[1].style.width, '10%');
context.S.pageId = ''; context.renderDiagnostics();
assert.strictEqual(els.diagnosticLayer.children.length, 0);
context.S.diagnostics = false; context.renderDiagnostics();
assert.strictEqual(els.bboxLayer.hidden, false);
assert.strictEqual(els.diagnosticLayer.hidden, true);
"""
        result = subprocess.run([shutil.which("node"), "-e", script], cwd=ROOT,
                                capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)
