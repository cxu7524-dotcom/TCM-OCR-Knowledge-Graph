import json
from pathlib import Path
import shutil
import unittest
from types import SimpleNamespace
from uuid import uuid4

from app.schemas import Block
from extract.formula_card_extraction import compile_formula_cards, parse_formula_card_output, run_formula_card_two_stage_extraction
from extract.llm_local import ChatResult
from tools import eval_formula_card_ab as ab
from tools import eval_step3_d2 as d2


def block(text):
    return Block(page_id='测试页', line_id='a', text=text, source_hash='hash', bbox=[0, 0, 10, 10], reading_order=0)


def response(items):
    return {'formulas': [{'formula_name': '测试汤', 'is_continuation': False, 'name_line_id': 'a',
                          'indications': [], 'effects': [], 'contraindications': [], 'ingredients': items}],
            'non_formula_items': [], 'unresolved': []}


def ingredient(herb, dose='', **kw):
    return dict(herb=herb, dose=dose, shared_dose_expr='', line_id='a', dose_line_id='', condition='', **kw)


class D2Tests(unittest.TestCase):
    def test_defaults_and_candidate_guards(self):
        old = response([ingredient('甘草')])
        parsed = parse_formula_card_output(json.dumps(old, ensure_ascii=False))
        self.assertEqual(parsed['formulas'][0]['ingredients'][0]['canonical_herb_candidate'], '')
        parsed['formulas'][0]['ingredients'][0]['canonical_dose_candidate'] = None
        self.assertEqual(parse_formula_card_output(json.dumps(parsed))['formulas'][0]['ingredients'][0]['canonical_dose_candidate'], '')
        items = [ingredient('甘草', '五务', canonical_herb_candidate='人参', canonical_dose_candidate='五分')]
        result = compile_formula_cards(response(items), [block('测试汤甘草五务')])
        h = result.herb_records[0]
        self.assertEqual(h.raw_herb, '甘草')
        self.assertEqual(h.herb_evidence.quote, '甘草')
        self.assertEqual(h.canonical_herb_candidate, '')
        self.assertEqual(h.canonical_dose_candidate, '五分')
        self.assertEqual(h.dose_candidate_status, '待核')
        self.assertEqual(h.resolved_dose, '')
        self.assertFalse(any(t.relation == '剂量' for t in result.triples))
        self.assertIn('rejected_canonical_herb_candidate', [x['reason'] for x in result.unresolved])
        items[0]['canonical_dose_candidate'] = '无效'
        result = compile_formula_cards(response(items), [block('测试汤甘草五务')])
        self.assertIn('rejected_canonical_dose_candidate', [x['reason'] for x in result.unresolved])

    def test_herb_candidate_acceptance_and_boundaries(self):
        for raw, candidate, status, source in [('黃芩', '黄芩', 'auto_confirmed', 'variant_auto'),
                                                ('黄茶', '黄芩', '待核', 'model_d2')]:
            item = ingredient(raw, canonical_herb_candidate=candidate)
            result = compile_formula_cards(response([item]), [block('测试汤，' + raw)])
            record = result.herb_records[0]
            self.assertEqual((record.raw_herb, record.canonical_herb_candidate, record.herb_candidate_status, record.herb_candidate_source),
                             (raw, candidate, status, source))
            self.assertEqual(record.herb_evidence.quote, raw)
            self.assertTrue(record.herb_candidate_signals)
            self.assertNotEqual(result.triples[0].tail, candidate) if status == '待核' else None
        item = ingredient('黄茶', canonical_herb_candidate='不存在')
        result = compile_formula_cards(response([item]), [block('测试汤，黄茶')])
        self.assertIn('rejected_canonical_herb_candidate', [x['reason'] for x in result.unresolved])
        item = ingredient('甘草', canonical_dose_candidate='五分')
        result = compile_formula_cards(response([item]), [block('测试汤，甘草')])
        self.assertEqual(result.herb_records[0].canonical_dose_candidate, '')

    def test_offline_cache_reuse_and_report(self):
        step = ab._load('_d2_test_step3', ab.EVAL_DIR / 'exp_step3_formula_card/run_step3_ab.py')
        class Mock:
            cfg = SimpleNamespace(enabled=True, backend='mock', model='offline', response_format='json', temperature=0, max_tokens=1, timeout=1, thinking='', base_url='offline')
            calls = 0
            def chat_result(self, messages, schema=None):
                self.calls += 1
                return ChatResult(content=json.dumps(response([ingredient('甘草', '五务', canonical_herb_candidate='人参', canonical_dose_candidate='五分'), ingredient('不存在')]), ensure_ascii=False), status=200)
        folder = Path(__file__).resolve().parents[1] / ('d2_test_' + uuid4().hex)
        folder.mkdir()
        try:
            mock = Mock()
            first = step.CachedClient(mock, folder)
            result = run_formula_card_two_stage_extraction([block('测试汤甘草五务')], [], client=first, is_demo=False)
            self.assertEqual(mock.calls, 1)
            second = step.CachedClient(mock, folder)
            run_formula_card_two_stage_extraction([block('测试汤甘草五务')], [], client=second, is_demo=False)
            self.assertEqual(mock.calls, 1)
            self.assertEqual(first.hashes, second.hashes)
            replay = ab._replay([block('测试汤甘草五务')], [], first.hashes, folder)
            self.assertEqual(replay.herb_records[0].raw_herb, result['result'].herb_records[0].raw_herb)
            reasons = [x['reason'] for x in replay.unresolved]
            dataset = {'half_leaves': {'a': {'total_ingredients': 2, 'audit_counts': {'unanchored_herb': reasons.count('unanchored_herb')}}}}
            self.assertEqual(d2.anchor_stats(dataset)['rate'], .5)
            metric = {'TP': 1, '参考数': 2, 'R': .5}
            stage = {'rows': {x: metric for x in ('end_to_end', 'in_ocr')}, 'entities': {x: {'药材': metric, '剂量': metric} for x in ('end_to_end', 'in_ocr')}}
            cand = {'total': 0, 'gold_hits': 0, 'precision': 0, 'auto_confirmed': 0, 'variant_hits': 0, 'real_typo_hits': 0, 'dose_hits': 0}
            summary = {'datasets': {'测试': {'half_leaf_count': 1, 'metrics': {'C': stage, 'D1': {'before_collation': stage, 'after_collation': stage}, 'D2': {'before_collation': stage, 'after_collation': stage}}, 'raw_herb_anchor': {'C': d2.anchor_stats(dataset), 'D2': d2.anchor_stats(dataset), 'd2_higher': False}, 'candidate_comparison': {'D1': cand, 'D2': cand}, 'safety': {}}}}
            report = d2.render_report(summary)
            self.assertIn('D1', report)
            self.assertIn('D2', report)
            report_path = folder / 'd2_report.md'
            report_path.write_text(report, encoding='utf-8')
            self.assertIn('1/2', report_path.read_text(encoding='utf-8'))
        finally:
            shutil.rmtree(folder)


if __name__ == '__main__':
    unittest.main()
