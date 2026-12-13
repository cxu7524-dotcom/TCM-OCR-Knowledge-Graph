from pathlib import Path
import shutil
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / 'app' / 'web'


class Step2FrontendTests(unittest.TestCase):
    def test_review_card_contract(self):
        html = (WEB / 'index.html').read_text(encoding='utf-8')
        js = (WEB / 'workbench.js').read_text(encoding='utf-8')
        for name in ('vlm-card-grid', 'vlm-crop-img', 'vlm-card-main', 'vlm-gate-line',
                     'vlm-card-actions', 'vlm-superseded-note'):
            self.assertIn(name, html)
        for text in ('alt="复核原图裁片"', 'loading="lazy"', 'data-line=', 'data-review-id=',
                     'data-vlm-action="accept"', 'data-vlm-action="revert"', '复核前文本：',
                     '模型建议：', '当前生效文本：', '门禁原因：', '该列已被后续校勘修改，请核对最新正文',
                     'vlm_review_items', 'forceScan: true', '/decision'):
            self.assertIn(text, js)

    @unittest.skipUnless(shutil.which('node'), '未安装 Node.js')
    def test_button_states(self):
        script = r'''
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const source = fs.readFileSync('app/web/workbench.js', 'utf8');
const start = source.indexOf('function vlmItemButtonState(item) {');
const end = source.indexOf('\nasync function api(', start);
assert.ok(start >= 0 && end > start);
const context = {};
vm.runInNewContext(source.slice(start, end), context);
const check = (status, accept, revert, acceptLabel, label, extra = {}) => {
  const result = context.vlmItemButtonState({decision_status: status, before_text: '原文', proposed_text: '建议', ...extra});
  assert.strictEqual(result.acceptDisabled, accept);
  assert.strictEqual(result.revertDisabled, revert);
  assert.strictEqual(result.acceptLabel, acceptLabel);
  assert.strictEqual(result.revertLabel, '撤销');
  assert.strictEqual(result.statusLabel, label);
  return result;
};
check('auto_applied', true, false, '同意', '已自动采纳');
check('pending_manual', false, true, '同意', '待人工确认');
check('accepted', true, false, '同意', '人工已同意');
check('reverted', false, true, '重新同意', '人工已撤销');
check('no_change', true, true, '同意', '无需修改');
check('failed', true, true, '同意', '调用失败');
assert.strictEqual(check('accepted', true, true, '同意', '无对应正文块', {has_writable_block: false}).note, '该候选无对应正文块，请前往人工校勘工作台补录');
assert.strictEqual(check('accepted', true, true, '同意', '已被后续校勘修改', {effective_status: 'superseded'}).note, '该列已被后续校勘修改，请核对最新正文');
assert.strictEqual(check('pending_manual', true, true, '同意', '待人工确认', {proposed_text: '  '}).acceptDisabled, true);
check('pending_manual', true, true, '同意', '待人工确认', {can_accept: false});
check('accepted', true, true, '同意', '人工已同意', {can_revert: false});
'''
        result = subprocess.run([shutil.which('node'), '-e', script], cwd=ROOT, capture_output=True,
                                text=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stderr)
