from pathlib import Path
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "app" / "web"


class FrontendContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (WEB / "index.html").read_text(encoding="utf-8")
        cls.js = (WEB / "workbench.js").read_text(encoding="utf-8")
        cls.views = (WEB / "workbench-views.js").read_text(encoding="utf-8")
        cls.collate = (WEB / "collate.html").read_text(encoding="utf-8")

    def test_switches_and_action_bar(self):
        upload = re.search(r'<input\b[^>]*id="chkUploadAutoExtract"[^>]*>', self.html).group()
        self.assertNotIn("checked", upload)
        self.assertNotIn('id="importAutoExtract"', self.html)
        self.assertIn('whole_book: true, auto_extract: false', self.views)
        self.assertIn('!S.bookId && $("chkUploadAutoExtract").checked', self.js)
        for name in ("btnBookReview", "btnBookText", "btnBookExtractAll", "bookTotalTables"):
            self.assertIn('id="' + name + '"', self.html)
        bar = self.html.split('id="pageActionBar"', 1)[1].split('id="extractErrorBanner"', 1)[0]
        ids = [bar.index('id="' + name + '"') for name in ("btnVlmReview", "btnCollatePageAction", "btnExtractPage")]
        self.assertEqual(ids, sorted(ids))
        for label in ("大模型定点复核", "人工校勘工作台", "生成方剂表与图谱"):
            self.assertIn(label, bar)
        for name in ("tableExtractionBanner", "graphExtractionBanner"):
            self.assertIn('id="' + name + '"', self.html)

    def test_states_and_evidence(self):
        for text in ("正在生成…", "生成方剂表与图谱", "重新生成（已是最新）", "正文已修改，点击更新方剂表与图谱", "前页依赖已变化，点击更新方剂表与图谱", "生成失败："):
            self.assertIn(text, self.js)
        for text in ("not_generated", "up_to_date", "content_stale", "dependency_stale", "extractingPages", "extractErrors", '"/extract"', "resolveEvidenceLocation", "positions.length === 1", "该证据对应的原文块已不存在"):
            self.assertIn(text, self.js)
        for text in ("待生成", "待更新", "pending_generate_count", "pending_update_count", "auto_extract", "failure_stage"):
            self.assertIn(text, self.views)
        self.assertIn('data.append("auto_extract"', self.js)

    def test_collation_preview(self):
        for text in ("仅保存正文与修订记录", "旧方剂表与图谱已保留", "res.diff ? renderDiff(res.diff)", "affected.entities", "affected.triples", "affected.unresolved", "affected.table_cells", "res.note"):
            self.assertIn(text, self.collate)

    def test_evidence_location_depends_on_stale_state(self):
        script = r'''
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const elements = new Map();
const element = id => {
  if (!elements.has(id)) elements.set(id, { innerHTML: '', textContent: '', hidden: false,
    dataset: {}, classList: { add() {}, remove() {}, toggle() {} },
    addEventListener() {}, querySelector() { return null; } });
  return elements.get(id);
};
const document = { getElementById: element, querySelectorAll() { return []; }, addEventListener() {} };
const window = { addEventListener() {} };
vm.runInNewContext(fs.readFileSync('app/web/workbench.js', 'utf8') + `
  const source = { block_ref: 'p:a', text: 'quote', block_raw_range: [0, 4] };
  const page = { id: 'p', extraction_state: 'up_to_date', content_version: 1, extracted_content_version: 1,
    blocks: [{ page_id: 'p', block_ref: 'p:a', line_id: 'a', text: 'xxquoteyy', bbox: [0, 0, 10, 10] }] };
  const table = { field_details: [[{ source: { sources: [source] } }]],
    cell_refs_multi: [[['p:a']]], row_condition: [{ source: { sources: [source] } }] };
  const results = () => [fieldSources(page, table, 0, 0), conditionEvidence(page, table, 0)];
  for (const result of results()) assert.strictEqual(result.indices.length, 0);
  page.extraction_state = 'content_stale';
  for (const result of results()) {
    assert.strictEqual(result.indices[0], 0);
    assert.strictEqual(result.ranges[0].start, 2);
    assert.strictEqual(result.ranges[0].end, 7);
  }
  for (const text of ['no match', 'quote and quote']) {
    page.blocks[0].text = text;
    for (const result of results()) {
      assert.strictEqual(result.indices[0], 0);
      assert.strictEqual(result.ranges.length, 0);
      assert.ok(result.notes.length);
    }
  }
  page.blocks = [];
  for (const result of results()) {
    assert.strictEqual(result.indices.length, 0);
    assert.ok(result.notes[0].includes('原文块已不存在'));
  }
  assert.ok(isStalePage({ extraction_state: 'dependency_stale' }));
  assert.ok(isStalePage({ content_version: 2, extracted_content_version: 1 }));
  assert.ok(!isStalePage({ content_version: 2, extracted_content_version: null }));
`, { document, window, assert, console });
'''
        completed = subprocess.run(['node', '-e', script], text=True, encoding='utf-8',
                                   capture_output=True, cwd=ROOT)
        self.assertEqual(completed.returncode, 0, completed.stderr)
