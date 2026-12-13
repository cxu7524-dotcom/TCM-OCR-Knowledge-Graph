"""整行评分基础函数的纯内存测试。"""
import unittest
import hashlib
import json
from unittest.mock import patch
from types import SimpleNamespace

from tools.eval_formula_card_ab import (administration_dose_errors, cross_formula_errors,
                                        gold_rows, score_rows, OfflineCacheClient,
                                        diagnose_41l_conflict)


class FormulaCardABTests(unittest.TestCase):
    def test_same_name_gold_instances_score_and_swap_errors(self):
        anchors = [{'page_id': '页', 'block_ref': '标题一'}, {'page_id': '页', 'block_ref': '标题二'}]
        relations = []
        for inst, herb, dose, anchor in zip(('g1', 'g2'), ('甘草', '人参'), ('一钱', '二钱'), anchors):
            relations.extend([{'entry_anchor_name': '示例汤', 'relation': '组成', 'tail': herb,
                               'instance_id': inst, 'formula_evidence': anchor},
                              {'entry_anchor_name': '示例汤', 'relation': '剂量', 'head': herb,
                               'tail': dose, 'instance_id': inst}])
        gold = gold_rows(relations)
        self.assertEqual([(r['instance_id'], r['dose']) for r in gold], [('g1', '一钱'), ('g2', '二钱')])
        self.assertEqual([r['formula_evidence'] for r in gold], anchors)
        for mode in ('标识', '锚点', '匿名'):
            pred = []
            for i, row in enumerate(gold):
                item = {k: row[k] for k in ('formula', 'herb', 'dose', 'condition')}
                if mode == '标识': item['instance_id'] = row['instance_id']
                if mode == '锚点': item['formula_evidence'] = anchors[i]
                if mode == '匿名': item['entry_id'] = f'p{i + 1}'
                pred.append(item)
            with self.subTest(mode=mode):
                self.assertEqual(score_rows(gold, pred)['metrics']['TP'], 2)
                self.assertEqual(len(cross_formula_errors(gold, pred)), 0)
                if mode != '匿名':
                    swapped = [dict(pred[i], herb=pred[1-i]['herb'], dose=pred[1-i]['dose']) for i in range(2)]
                    self.assertEqual(score_rows(gold, swapped)['metrics']['TP'], 0)
                    self.assertEqual(len(cross_formula_errors(gold, swapped)), 2)
        merged = [dict(gold[0]), dict(gold[1], instance_id='g1', formula_evidence=anchors[0])]
        self.assertEqual(score_rows(gold, merged)['metrics']['TP'], 1)
        self.assertEqual(len(cross_formula_errors(gold, merged)), 1)
        mixed_gold = [{'formula': '示例汤', 'herb': h, 'instance_id': inst}
                      for inst, herbs in [('g1', ('甘草', '白术')), ('g2', ('人参', '黄芪'))] for h in herbs]
        mixed_pred = [{'formula': '示例汤', 'herb': h, 'entry_id': inst}
                      for inst, herbs in [('p1', ('甘草', '人参')), ('p2', ('白术', '黄芪'))] for h in herbs]
        self.assertEqual(score_rows(mixed_gold, mixed_pred)['metrics']['TP'], 2)
        self.assertEqual(len(cross_formula_errors(mixed_gold, mixed_pred)), 2)
        repeated = [{'entry_anchor_name': '示例汤', 'relation': '组成', 'tail': '甘草', 'span_id': i} for i in ('g1', 'g2')]
        repeated += [{'entry_anchor_name': '示例汤', 'relation': '剂量', 'head': '甘草', 'tail': d, 'span_id': i}
                     for i, d in [('g2', '二钱'), ('g1', '一钱')]]
        self.assertEqual([r['dose'] for r in gold_rows(repeated)], ['一钱', '二钱'])

    def test_same_name_instances_are_not_combined(self):
        gold = [{'formula': '示例汤', 'herb': '甘草'}, {'formula': '示例汤', 'herb': '人参'}]
        pred = [dict(gold[0], entry_id='甲'), dict(gold[1], entry_id='乙')]
        self.assertEqual(score_rows(gold, pred)['metrics']['TP'], 1)

    def test_duplicate_herbs_are_paired_once(self):
        relations = [
            {'entry_anchor_name': '甲方', 'relation': '组成', 'tail': '甘草'},
            {'entry_anchor_name': '甲方', 'relation': '组成', 'tail': '甘草'},
            {'entry_anchor_name': '甲方', 'relation': '剂量', 'head': '甘草', 'tail': '一錢'},
            {'entry_anchor_name': '甲方', 'relation': '剂量', 'head': '甘草', 'tail': '二錢'},
        ]
        rows = gold_rows(relations)
        self.assertEqual([row['dose'] for row in rows], ['一錢', '二錢'])
        result = score_rows(rows, [rows[0], rows[0]])['metrics']
        self.assertEqual((result['TP'], result['预测数'], result['参考数']), (1, 2, 2))

    def test_complete_row_and_condition(self):
        gold = [{'formula': '甲湯', 'herb': '黃芩', 'dose': '一錢', 'condition': '有熱'}]
        pred = [{'formula': '甲汤', 'herb': '黄芩', 'dose': '一钱', 'condition': '有热'},
                {'formula': '甲汤', 'herb': '黄芩', 'dose': '二钱', 'condition': '有热'}]
        self.assertEqual(score_rows(gold, pred)['metrics']['TP'], 1)
        pred[0]['condition'] = ''
        self.assertEqual(score_rows(gold, pred)['metrics']['TP'], 0)

    def test_cross_formula(self):
        gold = [{'formula': '甲方', 'herb': '甘草'}, {'formula': '乙方', 'herb': '人参'}]
        predictions = [{'formula': '乙方', 'herb': '甘草'}, {'formula': '甲方', 'herb': '未知'}]
        self.assertEqual(cross_formula_errors(gold, predictions), predictions[:1])

    def test_administration_context(self):
        text = '每服二钱，水煎服'
        block = SimpleNamespace(block_ref='一', text=text)
        rows = [{'dose': '二钱', 'dose_evidence': {'block_ref': '一', 'start': 2, 'end': 4}}]
        self.assertEqual(administration_dose_errors(rows, [block]), rows)

    def test_offline_cache_checks_request_and_completeness(self):
        payload = {'blocks': [{'text': '甘草'}], 'target_block_refs': ['b'], 'page_id': 'p'}
        request = {'messages': [{'content': json.dumps(payload, ensure_ascii=False)}]}
        encoded = json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
        sha = hashlib.sha256(encoded).hexdigest()
        cached = json.dumps({'request': request, 'request_sha256': sha,
                             'response': {'content': '{}', 'status': 200, 'attempts': 1}})
        with patch('pathlib.Path.is_file', return_value=True), patch('pathlib.Path.read_text', return_value=cached):
            current = dict(payload, prompt_version='新版本', protocol={})
            client = OfflineCacheClient('cache', [sha])
            self.assertEqual(client.chat_result([{'content': json.dumps(current)}]).content, '{}')
            client.assert_complete()
            client = OfflineCacheClient('cache', [sha])
            current['blocks'] = []
            with self.assertRaisesRegex(RuntimeError, 'blocks'):
                client.chat_result([{'content': json.dumps(current)}])
            with self.assertRaises(RuntimeError):
                client.assert_complete()
        with patch('pathlib.Path.is_file', return_value=False):
            with self.assertRaisesRegex(RuntimeError, '缺失'):
                OfflineCacheClient('cache', [sha]).chat_result([{'content': json.dumps(payload)}])

    def test_41l_conflict_diagnostic(self):
        result = diagnose_41l_conflict()
        self.assertEqual(result['stage1'][0]['resolved_dose'], '一錢半')
        self.assertEqual(result['stage1'][0]['processing'], '製')
        self.assertEqual(result['stage2'][0]['resolved_dose'], '一錢半')
        self.assertEqual(result['merged'][0]['dose_status'], '已识别')
        self.assertEqual(result['merged'][0]['dose_conflict_reason'], '')
        self.assertEqual(result['merged'][0]['processing'], '製')
        self.assertEqual(result['tables'][0]['cell_statuses'][1][2], '已识别')
        self.assertTrue(any(t['relation'] == '剂量' and t['tail'] == '一钱半' for t in result['triples']))


if __name__ == '__main__':
    unittest.main()

class FormulaCardOutputTests(unittest.TestCase):
    def test_table_to_rows_preserves_status_and_evidence(self):
        from tools.eval_formula_card_ab import table_to_rows
        tables = [{'rows': [['方名','药名','剂量'], ['甲方','甘草','一钱'], ['甲方','人参','待核']],
                   'cell_statuses': [['标题']*3, ['已识别']*3, ['已识别','已识别','待核']],
                   'field_details': [[None]*3, [None,None,{'source':{'sources':[{'block_ref':'b','block_raw_range':[2,4]}]}}], [None,None,None]]}]
        condition_source = {'block_ref': 'c', 'block_raw_range': [0, 2], 'text': '有汗'}
        tables[0]['entry_id'] = '实例一'
        tables[0]['row_condition'] = [None, {'value': '有汗', 'source': {'sources': [condition_source]}}, None]
        tables[0]['field_details'][1][0] = {'source': {'sources': [
            {'block_ref': 'a', 'block_raw_range': [0, 2], 'text': '甲方'}]}}
        rows = table_to_rows(tables)
        self.assertEqual(rows[0]['dose_evidence'], {'block_ref':'b','start':2,'end':4})
        self.assertEqual(rows[0]['condition'], '有汗')
        self.assertEqual(rows[0]['condition_evidence'], condition_source)
        self.assertEqual(rows[0]['entry_id'], '实例一')
        self.assertEqual({k: rows[0]['formula_evidence'][k] for k in ('block_ref', 'start', 'end', 'quote')},
                         {'block_ref': 'a', 'start': 0, 'end': 2, 'quote': '甲方'})
        self.assertEqual(rows[1]['dose'], '')
        del tables[0]['row_condition']
        extraction = {'formulas': [{'rows': [{'condition': {'value': '有汗'}}, {}]}]}
        self.assertEqual(table_to_rows(tables, extraction)[0]['condition'], '')
        self.assertEqual(table_to_rows(tables, extraction)[0]['condition_evidence'], {})

    def test_graph_join_consumes_dose_once_and_keeps_entry(self):
        from tools.eval_formula_card_ab import graph_to_rows
        triples = [{'entry_id':'a','head':'甲方','relation':'组成','tail':'甘草'},
                   {'entry_id':'a','head':'甲方','relation':'组成','tail':'甘草'},
                   {'entry_id':'b','head':'乙方','relation':'组成','tail':'甘草'},
                   {'entry_id':'a','head':'甘草','relation':'剂量','tail':'一钱'}]
        self.assertEqual([r['dose'] for r in graph_to_rows(triples)], ['一钱','',''])

    def test_consistency_detects_dose_edge_for_pending_row(self):
        from tools.eval_formula_card_ab import check_table_graph_consistency
        pending = {'formula':'甲方','herb':'甘草','dose':'','condition':'','dose_status':'待核'}
        self.assertTrue(check_table_graph_consistency([pending], [dict(pending)])['consistent'])
        graph = dict(pending, dose='一钱', dose_status='已识别')
        self.assertFalse(check_table_graph_consistency([pending], [graph])['consistent'])
        orphan = [{'relation': '剂量', 'head': '人参', 'tail': '二钱'}]
        self.assertFalse(check_table_graph_consistency([pending], [pending], orphan)['consistent'])

    def test_report_contains_metrics_and_actual_details(self):
        from tools.eval_formula_card_ab import render_markdown_report
        metric = {'TP':1,'预测数':2,'参考数':3,'P':.5,'R':1/3,'F1':.4}
        arms = {arm:{kind:metric for kind in ('table','graph')} for arm in ('A','B')}
        half = {'new_correct':[{'half_id':'h','formula':'甲方','herb':'甘草','dose':'一钱','condition':''}],
                'lost_correct':[], 'errors':{arm:{'cross_formula':[],'administration_dose':[]} for arm in ('A','B')},
                'consistency':{'consistent':True}}
        data = {'small_columns':'off','metrics':{'end_to_end':arms,'in_ocr':arms},'half_leaves':{'h':half},
                'dose_status':{},'dose_conflict_reason':{},'unresolved_reasons':{},'cached_41l':{},'conflict_41l':{}}
        report = render_markdown_report(data)
        self.assertIn('甲方 / 甘草 / 一钱', report)
        self.assertIn('| end_to_end | table | A | 1 | 2 | 3 |', report)
        self.assertIn('B 组表图一致：1/1', report)
