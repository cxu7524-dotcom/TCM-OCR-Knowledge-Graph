"""验证候选评测的口径和安全审计。"""
import unittest
from types import SimpleNamespace
from tools.eval_step3_d1 import audit_span, evaluate_leaf, render_markdown_report


class D1EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.gold = {'relations': [
            {'entry_anchor_name': '测试汤', 'relation': '组成', 'tail': '黄芩'},
            {'entry_anchor_name': '测试汤', 'relation': '剂量', 'head': '黄芩', 'tail': '一钱'},
        ], 'entities': [{'type': '药材', 'name': '黄芩'}, {'type': '剂量', 'name': '一钱'}]}
        self.rows = [{'formula': '测试汤', 'herb': '黄茶', 'dose': '', 'condition': ''}]
        self.entities = {'药材': ['黄茶'], '剂量': []}

    def candidate(self, kind, value, status='待核'):
        return {'half_id': '测试页', 'formula': '测试汤', 'herb': '黄茶', 'condition': '',
                'row_index': 0, 'kind': kind, 'candidate': value, 'status': status, 'span': None}

    def test_before_and_after_collation(self):
        candidates = [self.candidate('herb_typo_candidates', '黄芩'),
                      self.candidate('dose_typo_candidates', '一钱')]
        result = evaluate_leaf('测试页', self.gold, '黄茶一钱', self.rows, self.entities, candidates)
        self.assertEqual(result['scores']['C']['rows']['end_to_end']['TP'], 0)
        self.assertEqual(result['scores']['before_collation']['rows']['end_to_end']['TP'], 0)
        self.assertEqual(result['scores']['after_collation']['rows']['end_to_end']['TP'], 1)
        self.assertEqual(result['scores']['after_collation']['entities']['end_to_end']['药材']['TP'], 1)
        self.assertEqual(result['scores']['after_collation']['entities']['end_to_end']['剂量']['TP'], 1)
        self.assertEqual(result['scores']['after_collation']['rows']['in_ocr']['参考数'], 0)

    def test_auto_miscorrection(self):
        rows = [dict(self.rows[0], herb='黄芩')]
        bad = self.candidate('herb_typo_candidates', '甘草', 'auto_confirmed')
        result = evaluate_leaf('测试页', self.gold, '黄芩一钱', rows, self.entities, [bad])
        self.assertEqual(len(result['auto_miscorrections']), 1)
        good = self.candidate('herb_typo_candidates', '黄芩', 'auto_confirmed')
        self.assertEqual(len(evaluate_leaf('测试页', self.gold, '黄芩一钱', rows, self.entities, [good])['auto_miscorrections']), 0)

    def test_candidate_cannot_steal_another_existing_herb(self):
        gold = {'relations': self.gold['relations'] + [
            {'entry_anchor_name': '测试汤', 'relation': '组成', 'tail': '甘草'}], 'entities': []}
        rows = [dict(self.rows[0], herb='黄芩'), dict(self.rows[0], herb='甘草')]
        candidate = self.candidate('herb_typo_candidates', '甘草')
        result = evaluate_leaf('测试页', gold, '黄芩甘草', rows, self.entities, [candidate])
        self.assertFalse(result['candidates'][0]['gold_hit'])
        self.assertEqual(result['rows']['after_collation'][0]['herb'], '黄芩')

    def test_boundary_audit(self):
        block = SimpleNamespace(block_ref='块一', text='黄芩甘草一钱')
        span = SimpleNamespace(block_ref='块一', start=0, end=2)
        self.assertFalse(audit_span([block], span, '黄芩')['unsafe'])
        span.end = 5
        self.assertTrue(audit_span([block], span, '黄芩甘草一')['unsafe'])
        span.end = 2
        self.assertTrue(audit_span([block], span, '错误')['unsafe'])

    def test_render(self):
        metric = {'TP': 0, '参考数': 1, 'R': 0.0}
        metrics = {s: {'rows': {t: metric for t in ('end_to_end', 'in_ocr')},
                       'entities': {t: {'药材': metric, '剂量': metric} for t in ('end_to_end', 'in_ocr')}}
                   for s in ('C', 'before_collation', 'after_collation')}
        data = {'datasets': {'测试集': {'half_leaf_count': 1, 'metrics': metrics, 'candidate_stats': {},
                                      'auto_miscorrection_count': 0, 'neighbor_swallowing_count': 0,
                                      'auto_miscorrections': [], 'candidate_cases': []}}}
        report = render_markdown_report(data)
        self.assertIn('测试集', report)
        self.assertIn('before_collation', report)
        self.assertIn('自动误改：0', report)


if __name__ == '__main__':
    unittest.main()
