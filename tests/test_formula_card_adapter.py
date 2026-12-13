"""验证共用记录派生方剂表、图谱及小字回填。"""
import unittest
from copy import deepcopy
from types import SimpleNamespace

from extract.formula_card_adapter import (build_formula_extraction_from_records,
    derive_graph_from_records, derive_outputs_from_records)
from extract.formula_card_extraction import compile_formula_cards
from extract.formula_tables import text_formula_tables
from tests.test_formula_card_extraction import block, card, ingredient, payload


class FormulaCardAdapterTests(unittest.TestCase):
    """检查来源、状态和派生产物的一致性。"""

    def fixture(self):
        """构造带三种剂量状态和方剂属性的记录。"""
        blocks = [block('p', 'a', '示例汤'), block('p', 'b', '甘草一钱'),
                  block('p', 'c', '当归'), block('p', 'd', '川芎'),
                  block('p', 'e', '头痛 补气 忌生冷')]
        fields = dict(indications=[{'text': '头痛', 'line_id': 'e'}],
                      effects=[{'text': '补气', 'line_id': 'e'}],
                      contraindications=[{'text': '忌生冷', 'line_id': 'e'}])
        result = compile_formula_cards(payload(card(ingredients=[ingredient('甘草', '一钱'),
            ingredient('当归', line='c'), ingredient('川芎', line='d')], **fields)), blocks)
        result.herb_records[2].dose_status = '原文未载'
        return blocks, result.formula_records, result.herb_records

    def test_table_and_processing(self):
        blocks, formulas, herbs = self.fixture()
        herbs[0].processing = '炙'
        herbs[0].processing_evidence = herbs[0].herb_evidence
        extraction = build_formula_extraction_from_records('p', formulas, herbs, blocks)
        self.assertEqual(extraction['formulas'][0]['name_field']['value'], '示例汤')
        tables, suppressed = text_formula_tables(extraction, [], blocks, False)
        self.assertEqual(suppressed, 0)
        table = tables[0]
        self.assertEqual(table['rows'][1], ['示例汤', '甘草', '一钱'])
        self.assertEqual(table['cell_statuses'][1], ['已识别'] * 3)
        self.assertEqual(table['cell_refs'][1], ['p:a', 'p:b', 'p:b'])
        self.assertEqual(table['row_processing'][1]['value'], '炙')
        self.assertEqual(table['cell_statuses'][3][2], '原文未载')

    def test_printed_duplicate(self):
        blocks = [block('p', 'a', '示例汤'), block('p', 'b', '甘草'), block('p', 'c', '一钱')]
        item = ingredient('甘草', '一钱')
        item['dose_line_id'] = 'c'
        result = compile_formula_cards(payload(card(ingredients=[item])), blocks)
        extraction = build_formula_extraction_from_records('p', result.formula_records, result.herb_records, blocks)
        tables, suppressed = text_formula_tables(extraction, [{'rows': [['甘草', '一钱']],
            'cell_refs': [['p:b', 'p:c']]}], blocks, False)
        self.assertEqual((tables, suppressed), ([], 1))

    def test_condition_and_evidence_are_exposed_in_table(self):
        blocks = [block('p', 'a', '示例汤'), block('p', 'b', '若咳加甘草二钱')]
        item = ingredient('甘草', '二钱')
        item['condition'] = '若咳'
        result = compile_formula_cards(payload(card(ingredients=[item])), blocks)
        output = derive_outputs_from_records('p', result.formula_records, result.herb_records, blocks)
        table = output['tables'][0]
        condition = table['row_condition'][1]
        self.assertEqual(condition['value'], '若咳')
        source = condition['source']['sources'][0]
        self.assertEqual((source['block_ref'], source['block_raw_range'], source['text']),
                         ('p:b', [0, 2], '若咳'))
        self.assertEqual(table['row_roles'], ['标题', 'addition'])
        self.assertEqual(table['field_details'][1][1]['condition'], condition)
        self.assertEqual(table['field_details'][1][1]['role'], 'addition')
        self.assertEqual(table['entry_id'], result.formula_records[0].entry_id)
        extraction = output['formula_extraction']
        extraction['formulas'][0]['rows'][0]['condition']['source']['sources'][0]['segment_bbox'] = [1, 2, 3, 4]
        table = text_formula_tables(extraction, [], blocks, False)[0][0]
        self.assertEqual(table['row_condition'][1]['segment_bbox'], [1, 2, 3, 4])
        self.assertEqual(table['field_details'][1][1]['condition']['segment_bbox'], [1, 2, 3, 4])

    def test_graph_status_and_attributes(self):
        _, formulas, herbs = self.fixture()
        herbs[1].resolved_dose = '二钱'
        herbs[1].dose_evidence = herbs[0].dose_evidence
        entities, triples = derive_graph_from_records(formulas, herbs)
        self.assertEqual(len([t for t in triples if t.relation == '组成']), 3)
        self.assertEqual([(t.head, t.tail) for t in triples if t.relation == '剂量'], [('甘草', '一钱')])
        self.assertEqual({t.relation for t in triples if t.relation in ('主治', '功效', '禁忌')}, {'主治', '功效', '禁忌'})
        self.assertTrue(all(t.entry_id == formulas[0].entry_id for t in triples))
        self.assertTrue(all(not obj.validate() for obj in entities + triples))

    def test_small_column_round_trip(self):
        blocks, formulas, herbs = self.fixture()
        before = deepcopy((formulas, herbs))
        right = block('p', 'right', '二钱酒炒')
        right.kind = 'small_column_evidence'
        right.evidence_role = 'right'
        def attach(ocr, extraction, *, server_fallback=False):
            result = deepcopy(extraction)
            row = result['formulas'][0]['rows'][1]
            row['dose'] = {'value': '二钱', 'status': '已识别',
                'source': {'sources': [{'block_ref': right.block_ref, 'block_raw_range': [0, 2]}]},
                'processing_context': {'fragments': [{'text': '酒炒', 'status': '待核'}]}}
            row['small_column_evidence'] = {'right': right.block_ref}
            return [right], result, {'accepted': 1}
        output = derive_outputs_from_records('p', formulas, herbs, blocks, ocr=SimpleNamespace(page_id='p', blocks=blocks),
                                             enable_small_columns=True, attach_fn=attach)
        updated = output['herb_records'][1]
        self.assertEqual((updated.resolved_dose, updated.dose_status, updated.dose_evidence.quote), ('二钱', '已识别', '二钱'))
        self.assertEqual(updated.dose_evidence.source_hash, right.source_hash)
        self.assertEqual(updated.dose_candidates[-1]['reason'], 'small_column_processing_context')
        self.assertFalse(updated.processing)
        self.assertTrue(any(t.head == '当归' and t.relation == '剂量' and t.tail == '二钱' for t in output['triples']))
        self.assertEqual(output['tables'][0]['rows'][2][2], '二钱')
        self.assertEqual(output['tables'][0]['cell_statuses'][2][2], '已识别')
        self.assertEqual(output['tables'][0]['cell_refs'][2][2], right.block_ref)
        self.assertEqual((formulas, herbs), before)

    def test_multiple_formulas_have_distinct_identity(self):
        blocks = [block('p', 'a', '示例汤'), block('p', 'b', '甘草一钱'),
                  block('p', 'c', '另一汤'), block('p', 'd', '当归二钱')]
        result = compile_formula_cards(payload(card(ingredients=[ingredient('甘草', '一钱')]),
            card(name='另一汤', line='c', ingredients=[ingredient('当归', '二钱', line='d')])), blocks)
        output = derive_outputs_from_records('p', result.formula_records, result.herb_records, blocks)
        self.assertEqual(len(output['tables']), 2)
        self.assertEqual(len({t['table_id'] for t in output['tables']}), 2)
        self.assertEqual(len({t['source_hash'] for t in output['tables']}), 2)

    def test_attributes_remain_on_their_formula_instances(self):
        blocks = [block('p', 'a', '示例汤'), block('p', 'b', '头痛'),
                  block('p', 'c', '另一汤'), block('p', 'd', '补气')]
        result = compile_formula_cards(payload(
            card(indications=[{'text': '头痛', 'line_id': 'b'}]),
            card(name='另一汤', line='c', effects=[{'text': '补气', 'line_id': 'd'}])), blocks)
        _, triples = derive_graph_from_records(result.formula_records, [])
        actual = {(t.head, t.relation, t.tail, t.entry_id) for t in triples}
        self.assertEqual(actual, {('示例汤', '主治', '头痛', result.formula_records[0].entry_id),
                                  ('另一汤', '功效', '补气', result.formula_records[1].entry_id)})


if __name__ == '__main__':
    unittest.main()
