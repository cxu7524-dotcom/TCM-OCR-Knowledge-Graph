"""离线对照辅助函数测试。"""
import unittest
from tools import eval_formula_card_abc as abc
from tools.eval_formula_card_abc import split_cross_formula
from tools import eval_formula_card_ab as ab
from unittest.mock import patch


class TestCrossFormulaSplit(unittest.TestCase):
    def test_split(self):
        gold = [{'formula': '甲方'}, {'formula': '乙方'}]
        errors = [{'formula': '乙方'}, {'formula': '错字方'}]
        result = split_cross_formula(gold, errors)
        self.assertEqual(result['真实跨方错挂'], errors[:1])
        self.assertEqual(result['OCR错字方题导致的方名不符'], errors[1:])


class TestAnchorAudit(unittest.TestCase):
    def test_same_name_instance_swap_audited_as_real_cross_formula(self):
        leaf = {'boundaries': [
            {'kind': 'new_formula', 'expected_formula': '示例汤', 'span_id': 's1', 'quote': '示例汤治疗甲症甘草'},
            {'kind': 'new_formula', 'expected_formula': '示例汤', 'span_id': 's2', 'quote': '示例汤治疗乙症人参'}],
            'relations': [{'relation': '组成', 'entry_anchor_name': '示例汤', 'tail': herb, 'span_id': inst}
                          for herb, inst in [('甘草', 's1'), ('人参', 's2')]]}
        blocks = [{'page_id': '页', 'block_ref': 'b1', 'text': '治疗甲症甘草'},
                  {'page_id': '页', 'block_ref': 'b2', 'text': '治疗乙症人参'}]
        errors = [{'formula': '示例汤', 'herb': herb, 'formula_evidence': {'page_id': '页', 'block_ref': ref}}
                  for herb, ref in [('人参', 'b1'), ('甘草', 'b2')]]
        result = abc.audit_cross_formula_errors('页', leaf, errors, blocks)
        self.assertEqual(len(result['真实跨方错挂']), 2)
        self.assertEqual(len(result[abc.CATEGORIES[0]]), 0)

    def test_four_categories_and_page_anchors(self):
        boundary = {'kind': 'new_formula', 'expected_formula': '梔子黃芩湯',
                    'quote': '梔子黃芩湯治發背癰潰後因飲食有傷調攝不到發熱不住用以退熱'}
        leaf = {'boundaries': [boundary], 'relations': [
            {'relation': '组成', 'entry_anchor_name': '梔子黃芩湯', 'tail': '甘草'},
            {'relation': '组成', 'entry_anchor_name': '別方湯', 'tail': '當歸'}]}
        blocks = [{'page_id': '前頁', 'block_ref': 'a', 'text': '無關內容'},
                  {'page_id': '本頁', 'block_ref': 'a', 'text': '拖于黄苓湯'},
                  {'page_id': '本頁', 'block_ref': 'b', 'text': '治發背潰後因飲食有傷調攝不到發熱不住用'}]
        def audit(name, herb='甘草', ev=None, gold=leaf, bs=blocks):
            row = {'formula': name, 'herb': herb, 'formula_evidence': ev or {}}
            result = abc.audit_cross_formula_errors('本頁', gold, [row], bs)
            return next(k for k, v in result.items() if v)
        ev = {'page_id': '本頁', 'block_ref': 'a'}
        self.assertEqual(audit('拖于黄苓湯', ev=ev), abc.CATEGORIES[0])
        self.assertEqual(audit('梔子黄苓湯', ev={'page_id': '本頁', 'block_ref': 'b'}), abc.CATEGORIES[0])
        self.assertEqual(audit('真麻油', ev=ev), abc.CATEGORIES[1])
        self.assertEqual(audit('梔子黄苓湯', herb='當歸', ev=ev), abc.CATEGORIES[2])
        self.assertEqual(audit('梔子黄苓湯'), abc.CATEGORIES[3])
        continuation = dict(leaf, boundaries=[dict(boundary, kind='continuation')])
        self.assertEqual(audit('拖于黄苓湯', ev=ev, gold=continuation), abc.CATEGORIES[3])
        self.assertEqual(audit('瞿麥白飲', ev={'page_id': '本頁', 'block_ref': 'b'}, gold=continuation), abc.CATEGORIES[1])
        self.assertEqual(audit('梔子黄苓湯', ev={'page_id': '前頁', 'block_ref': 'a'}, gold=continuation), abc.CATEGORIES[0])
        ambiguous = dict(leaf, boundaries=[boundary, dict(boundary)])
        self.assertEqual(audit('拖于黄苓湯', ev=ev, gold=ambiguous), abc.CATEGORIES[3])


class TestTypeStatistics(unittest.TestCase):
    def test_entities_and_relations_one_to_one(self):
        stats = abc.TypeStatistics()
        gold = {'entities': [{'type': '症状', 'name': '咳嗽'}, {'type': '药材', 'name': '甘草'}],
                'relations': [{'entry_anchor_name': '甲方', 'head': '甲方', 'relation': '组成', 'tail': '甘草'},
                              {'entry_anchor_name': '甲方', 'head': '甘草', 'relation': '剂量', 'tail': '一錢'}]}
        entities = [{'type': '主治', 'name': '咳嗽'}, {'type': '主治', 'name': '咳嗽'}]
        edges = [{'head': '甲方', 'relation': '组成', 'tail': '甘草'},
                 {'head': '甘草', 'relation': '剂量', 'tail': '一钱'}]
        output = {'entities': entities, 'triples': edges, 'formula_records': []}
        stats.observe('x', gold, entities, edges, output)
        data = stats.result()
        self.assertEqual((data['entities']['症状/主治']['A']['TP'], data['entities']['症状/主治']['A']['预测数']), (1, 2))
        self.assertEqual(data['relations']['组成']['C']['TP'], 1)
        self.assertEqual(data['relations']['剂量']['C']['TP'], 1)
        edges[1]['head'] = '白术'
        stats = abc.TypeStatistics()
        stats.observe('x', gold, entities, edges, output)
        self.assertEqual(stats.result()['relations']['剂量']['A']['TP'], 0)

    def test_ambiguous_dose_owner_is_not_guessed(self):
        edges = [{'head': '甲方', 'relation': '组成', 'tail': '甘草'},
                 {'head': '乙方', 'relation': '组成', 'tail': '甘草'},
                 {'head': '甘草', 'relation': '剂量', 'tail': '一钱'}]
        self.assertEqual(abc._relations_with_anchors(edges)[-1]['entry_anchor_name'], '')


class TestVerdictAndGates(unittest.TestCase):
    def test_41l_checks_real_output_and_missing_or_wrong_evidence(self):
        current = ab.diagnose_41l_conflict()
        frozen = {'merged': [{'dose_status': '待核', 'dose_conflict_reason': 'dose_conflict'}]}
        self.assertTrue(abc.verify_41l(frozen, current)['passed'])
        edge = next(t for t in current['triples'] if t['relation'] == '剂量')
        edge['relation_evidence'][0]['start'] += 1
        self.assertFalse(abc.verify_41l(frozen, current)['passed'])
        self.assertFalse(abc.verify_41l({}, {})['passed'])

    def test_regression_categories_are_actually_run(self):
        result = abc.run_regression_categories()
        self.assertEqual((result['passed_categories'], result['total_categories']), (5, 5))
        self.assertTrue(result['passed'])
        with patch.object(abc.unittest.defaultTestLoader, 'loadTestsFromName', return_value=unittest.TestSuite()):
            self.assertFalse(abc.run_regression_categories()['passed'])

    def test_gate_aggregation_rejects_failed_regression_or_other_gate(self):
        metrics = {'end_to_end': {'A': {'table': {'TP': 2, 'P': .5}},
                                  'C': {'table': {'TP': 3, 'P': .6}}}}
        errors = {arm: {'cross_formula': 0, 'administration_dose': 0} for arm in ('A', 'B', 'C')}
        splits = {arm: {'真实跨方错挂': []} for arm in ('A', 'B', 'C')}
        self.assertTrue(abc.evaluate_gates(metrics, errors, splits, {'passed': True})['all_gates_passed'])
        self.assertFalse(abc.evaluate_gates(metrics, errors, splits, {'passed': False})['all_gates_passed'])
        errors['C']['administration_dose'] = 1
        gates = abc.evaluate_gates(metrics, errors, splits, {'passed': True})
        self.assertFalse(gates['administration_dose_not_increased'])
        self.assertFalse(gates['all_gates_passed'])

    def test_each_non_ocr_category_must_not_increase(self):
        metrics = {'end_to_end': {'A': {'table': {'TP': 2, 'P': .5}}, 'C': {'table': {'TP': 3, 'P': .6}}}}
        errors = {arm: {'cross_formula': 3, 'administration_dose': 0} for arm in ('A', 'B', 'C')}
        for category in abc.CATEGORIES[1:]:
            with self.subTest(category=category):
                splits = {arm: {k: [] for k in abc.CATEGORIES} for arm in ('A', 'B', 'C')}
                other = next(k for k in abc.CATEGORIES[1:] if k != category)
                splits['A'][other] = [1]
                splits['C'][category] = [1]
                gates = abc.evaluate_gates(metrics, errors, splits, {'passed': True})
                self.assertFalse(gates['cross_formula_not_increased'])
                self.assertFalse(gates['all_gates_passed'])

    def test_report_renders_statistics_and_verdict(self):
        data = {'metrics': {}, 'type_statistics': abc.TypeStatistics().result(), 'gates': {'all_gates_passed': True},
                'regression_categories': {}, 'verdict_41l': {'passed': True}, 'deltas': {}, 'changes': {},
                'errors': {}, 'cross_formula_split': {}, 'consistency': {}, 'conflict_41l': {}}
        report = abc.render_report(data)
        for text in ('症状/主治', '组成', '41L 自动核验', '五类回归测试', 'all_gates_passed'):
            self.assertIn(text, report)


if __name__ == '__main__':
    unittest.main()
