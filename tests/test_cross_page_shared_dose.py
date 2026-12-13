"""跨页共享剂量记录的基础测试。"""
import unittest

from extract.formula_card_extraction import (
    EvidenceSpan, FormulaAttributeRecord, FormulaInstanceRecord, SharedHerbRecord,
    formula_record_from_dict, herb_record_from_dict,
)


class CrossPageSharedDoseTests(unittest.TestCase):
    def test_record_round_trip(self):
        span = EvidenceSpan('页一', '块一', '行一', 0, 2, '当归', [0, 0, 1, 1], '哈希')
        formula = FormulaInstanceRecord('方一', '示例汤', '示例汤', False, span,
            attributes=[FormulaAttributeRecord('方一', '主治', '示例', '示例', span)])
        herb = SharedHerbRecord('药一', '方一', '示例汤', '当归', '当归', span,
                                dose_evidence=span, shared_dose_evidence=span)
        self.assertEqual(formula.to_dict(), formula_record_from_dict(formula.to_dict()).to_dict())
        self.assertEqual(herb.to_dict(), herb_record_from_dict(herb.to_dict()).to_dict())


    def test_boundaries_and_occurrence_binding(self):
        from extract.formula_card_extraction import apply_cross_page_shared_dose, compile_formula_cards
        from extract.two_stage_continuation import HalfLeafContext, resolve_active_prior_anchor
        from tests.test_formula_card_extraction import block, card, payload
        prior = [block('q', 'x', '示例汤', 0), block('q', 'y', '当归、川芎', 1)]
        anchor = resolve_active_prior_anchor([HalfLeafContext('q', prior)], use_extended_formula_titles=True)
        stage = compile_formula_cards(payload(card('示例汤', 'x', True)), [block('p', 'd', '各二錢')], context_blocks=prior, allow_continuation=True)
        def herb(name, start, end, ident):
            return SharedHerbRecord(ident, stage.formula_records[0].entry_id, '示例汤', name, name,
                EvidenceSpan('q', prior[1].block_ref, prior[1].line_id, start, end, name, list(prior[1].bbox), prior[1].source_hash))
        herbs = [herb('当归', 0, 2, 'a'), herb('川芎', 3, 5, 'b')]
        dose = [block('p', 'd', '各二錢')]
        result = apply_cross_page_shared_dose(anchor, stage, dose, prior_herb_records=herbs)
        self.assertEqual(result[0]['prior_occurrence_ids'], ['a', 'b'])
        herbs[0].dose_status = '已识别'
        self.assertEqual(apply_cross_page_shared_dose(anchor, stage, dose, prior_herb_records=herbs)[0]['prior_occurrence_ids'], ['b'])
        anchor.tail_context_blocks = [block('q', 'y', '当归、川芎水煎服', 1)]
        self.assertFalse(apply_cross_page_shared_dose(anchor, stage, dose, prior_herb_records=herbs))
        anchor.closed_in_prior = True
        self.assertFalse(apply_cross_page_shared_dose(anchor, stage, dose, prior_herb_records=herbs))
        anchor.closed_in_prior = False
        anchor.distance_half_leaves = 2
        self.assertFalse(apply_cross_page_shared_dose(anchor, stage, dose, prior_herb_records=herbs))


    def test_candidate_rejects_text_drift_and_duplicates(self):
        from unittest.mock import patch
        from app import main
        from tests.test_formula_card_extraction import block
        prior = block('p1', 'a', '当归')
        later = block('p2', 'b', '各二錢')
        def span(b, start, end):
            return {'page_id': b.page_id, 'block_ref': b.block_ref, 'start': start, 'end': end, 'quote': b.text[start:end]}
        ev = span(prior, 0, 2)
        cand = {'candidate_id': 'c', 'prior_page_id': 'p1', 'target_page_id': 'p2', 'entry_id': 'f',
                'prior_occurrence_ids': ['h'], 'prior_herb_evidence': [ev],
                'shared_dose_evidence': span(later, 0, 3), 'dose_evidence': span(later, 1, 3)}
        snap = {'extraction': {'mode': 'formula_card', 'herb_records': [
            {'occurrence_id': 'h', 'entry_id': 'f', 'dose_status': '待核', 'herb_evidence': ev}]}}
        next_snap = {'extraction': {'cross_page_shared_doses': [cand]}}
        pages = [{'page_id': 'p2', 'page_no': 2}]
        with patch.object(main.store, 'get_page_metadata', return_value={'book_id': 'book', 'page_no': 1}), \
             patch.object(main.store, 'list_pages', return_value=pages), \
             patch.object(main.store, 'get_page', return_value=next_snap), \
             patch.object(main, '_collation_blocks_for', side_effect=lambda page, _: [prior] if page == 'p1' else [later]):
            self.assertEqual(main._cross_page_shared_dose_candidates_for('p1', snap), [cand])
            later.text = '各三錢'
            self.assertEqual(main._cross_page_shared_dose_candidates_for('p1', snap), [])
            later.text = '各二錢'
            pages.append({'page_id': 'p3', 'page_no': 2})
            self.assertEqual(main._cross_page_shared_dose_candidates_for('p1', snap), [])

    def test_collate_html_wires_cross_page_shared_dose_ui(self):
        import subprocess
        from pathlib import Path
        script = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const html = fs.readFileSync(process.argv[1], 'utf8');
const scripts = [...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/gi)].map(m => m[1]);
for (const script of scripts) new vm.Script(script);
const source = scripts.find(s => s.includes('function renderCrossPageSharedDoses()'));
assert(source);
const code = source.slice(source.indexOf('function renderCrossPageSharedDoses()'), source.indexOf('function renderRight()'));
const handler = source.match(/\$\("crossDoseBox"\)\.addEventListener\("click", ev => \{[\s\S]*?\n  \}\);/)[0];
const elements = Object.fromEntries(['crossDoseSection','nCrossDose','crossDoseBox'].map(id => [id, {addEventListener: function(_, fn) { this.click = fn; }}]));
const posts = [], state = {content_version: 2, draft: {draft_version: 4, base_version: 2}, blocks: [{block_ref: 'b', text: '草稿'}]};
const ctx = {S: {pageId: '页一', busy: false, draftVersion: 4, data: {content_version: 1, cross_page_shared_dose_candidates: [{candidate_id: 'c', formula_name: '示例方', shared_dose_expr: '各二錢', dose: '二錢', target_page_id: '页二', prior_herb_evidence: [{block_ref: 'b', quote: '甘草'}], shared_dose_evidence: {quote:'各二錢'}}]}, blocks: [{block_ref:'b', text:'本地修改', reason:'标点'}]},
  $: id => elements[id], esc: s => String(s), localChanges: () => ctx.S.blocks,
  updateChangeSummary: () => {}, renderAll: () => { ctx.rendered = true; }, drawBoxes: () => {ctx.drawn = true;}, toast: msg => {ctx.message = msg;}, showConflict: () => {throw Error('冲突');},
  applyState: s => {ctx.S.draftVersion = s.draft.draft_version; ctx.S.blocks = s.blocks.map(b => ({...b}));},
  api: async (url, opts) => { if (opts) {posts.push([url, JSON.parse(opts.body)]); return {content_version:2, updated_herbs:['甘草']};} return url.endsWith('/collation') ? state : {}; }};
vm.createContext(ctx); vm.runInContext(code + handler, ctx); ctx.renderCrossPageSharedDoses();
assert(!elements.crossDoseSection.hidden); assert(elements.crossDoseBox.innerHTML.includes('cross-dose-confirm'));
assert(elements.crossDoseBox.innerHTML.includes('甘草')); assert(elements.crossDoseBox.innerHTML.includes('各二錢 → 二錢'));
elements.crossDoseBox.click({target:{closest: () => ({dataset:{candidate:'c'}})}});
setImmediate(() => {assert(posts[0][0].endsWith('/cross-page-shared-dose/confirm')); assert.equal(posts[0][1].base_version, 1); assert.equal(posts[0][1].candidate_id, 'c'); assert.equal(ctx.S.draftVersion, 4); assert.equal(ctx.S.blocks[0].text, '本地修改'); assert(ctx.rendered && ctx.drawn); assert(ctx.message.includes('甘草'));});
"""
        result = subprocess.run(['node', '-e', script, str(Path('app/web/collate.html').resolve())],
                                capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_replay_requires_unchanged_evidence_and_respects_explicit_dose(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from app import main
        from tests.test_formula_card_extraction import block
        prior = block('p1', 'a', '麻黄。、甘草')
        later = block('p2', 'b', '各二錢')
        def evidence(b, start, end):
            return EvidenceSpan(b.page_id, b.block_ref, b.line_id, start, end, b.text[start:end], list(b.bbox), b.source_hash)
        title = evidence(prior, 0, 2)
        formula = FormulaInstanceRecord('新方', '示例汤', '示例汤', False, title)
        herbs = [SharedHerbRecord('新一', '新方', '示例汤', '麻黄', '麻黄', evidence(prior, 0, 2)),
                 SharedHerbRecord('新二', '新方', '示例汤', '甘草', '甘草', evidence(prior, 4, 6))]
        candidate = {'candidate_id': '共享', 'target_page_id': 'p2', 'entry_id': '旧方', 'formula_name': '示例汤',
            'prior_occurrence_ids': ['旧一', '旧二'], 'prior_herb_evidence': [
                {**herbs[0].herb_evidence.to_dict(), 'start': 0, 'end': 2},
                {**herbs[1].herb_evidence.to_dict(), 'start': 3, 'end': 5}],
            'dose': '二錢', 'shared_dose_expr': '各二錢',
            'shared_dose_evidence': evidence(later, 0, 3).to_dict(), 'dose_evidence': evidence(later, 1, 3).to_dict()}
        def make_derived():
            return {'extraction': {'mode': 'formula_card', 'formula_records': [formula.to_dict()],
                    'herb_records': [h.to_dict() for h in herbs]}, 'formula_extraction': {}}
        ocr = SimpleNamespace(blocks=[prior], tables=[])
        with patch.object(main.store, 'get_page_metadata', return_value={'book_id': '书', 'page_no': 1}), \
             patch.object(main.store, 'list_pages', return_value=[{'page_id': 'p2', 'page_no': 2}]), \
             patch.object(main.store, 'get_page', return_value={}), \
             patch.object(main, '_collation_blocks_for', return_value=[later]), \
             patch.object(main, '_rebuild_card_outputs', return_value=({}, [], [], {})), \
             patch.object(main, '_formula_card_ocr_suspects', return_value=[]):
            derived = make_derived()
            main._reapply_confirmed_cross_page_shared_doses('p1', ocr, derived, [candidate])
            self.assertEqual([h['resolved_dose'] for h in derived['extraction']['herb_records']], ['二錢', '二錢'])
            self.assertEqual(derived['extraction']['applied_cross_page_shared_doses'][0]['entry_id'], '新方')
            derived = make_derived()
            derived['extraction']['herb_records'][1]['dose_status'] = '已识别'
            derived['extraction']['herb_records'][1]['resolved_dose'] = '三錢'
            main._reapply_confirmed_cross_page_shared_doses('p1', ocr, derived, [candidate])
            self.assertEqual(derived['extraction']['herb_records'][1]['resolved_dose'], '三錢')
            self.assertNotIn('applied_cross_page_shared_doses', derived['extraction'])
            later.text = '各三錢'
            derived = make_derived()
            main._reapply_confirmed_cross_page_shared_doses('p1', ocr, derived, [candidate])
            self.assertNotIn('applied_cross_page_shared_doses', derived['extraction'])
