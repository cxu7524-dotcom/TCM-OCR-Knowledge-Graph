import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app import main
from app.config import CONFIG
from app.schemas import OCRResult
from extract.formula_card_extraction import apply_cross_page_shared_dose, compile_formula_cards
from extract.two_stage_continuation import HalfLeafContext, resolve_active_prior_anchor
from tests.test_formula_card_extraction import block, card, ingredient, payload


class 客户端:
    def __init__(self, outputs):
        self.outputs = list(outputs)

    def chat_result(self, messages, schema):
        return SimpleNamespace(error='', status='success', content=json.dumps(self.outputs.pop(0), ensure_ascii=False))


class FormulaCardBackendTests(unittest.TestCase):
    def test_default_and_rules(self):
        self.assertEqual(CONFIG.llm.extract_backend, 'auto')
        page = OCRResult(page_id='p', blocks=[block('p', 'a', '当归味甘')])
        with patch.object(main, 'run_formula_card_two_stage_extraction', side_effect=AssertionError):
            self.assertEqual(main._derive_page_structure(page, 'rules')['extraction']['mode'], 'rules')

    def test_prior_order_gap_volume_and_filter(self):
        pages = [{'page_id': 'p1', 'book_id': 'book', 'page_no': 1, 'volume': '一'},
                 {'page_id': 'p2', 'book_id': 'book', 'page_no': 2, 'volume': '一'},
                 {'page_id': 'p4', 'book_id': 'book', 'page_no': 4, 'volume': '二'}]
        blocks = {'p1': [block('p1', 'a', '示例汤')], 'p2': [block('p2', 'a', '当归')],
                  'p4': [block('p4', 'a', '卷之二')]}
        with patch.object(main.store, 'list_pages', return_value=pages), patch.object(main.store, 'get_blocks', side_effect=lambda p: blocks[p]), patch.object(main.store, 'get_page_metadata', return_value=None):
            leaves = main._build_preceding_half_leaves('p5', book_id='book', page_no=5)
            self.assertEqual([x.half_id for x in leaves], ['p1', 'p2', 'p4'])
            self.assertTrue(leaves[1].has_gap_after)
            self.assertTrue(leaves[1].has_juan_boundary_after)
            self.assertTrue(leaves[2].has_juan_boundary_after)
            self.assertEqual(main._build_preceding_half_leaves('p5'), [])

    def test_continuation_and_boundaries(self):
        prior = HalfLeafContext('q', [block('q','x','示例汤')])
        target = [block('p','a','当归三钱')]
        continuation = payload(card('示例汤','x',True,ingredients=[ingredient('当归','三钱',line='a')]))
        result = main._derive_page_structure(OCRResult(page_id='p', blocks=target), 'formula_card',
            preceding_half_leaves=[prior], card_client=客户端([payload(), continuation]))
        self.assertEqual(result['extraction']['continuation_sources'][0]['prior_page_id'], 'q')
        self.assertTrue(any(t.relation == '组成' for t in result['triples']))
        for leaf, target_blocks in [(HalfLeafContext('q', prior.blocks, has_gap_after=True), target),
                                    (HalfLeafContext('q', prior.blocks + [block('q','y','水煎服',1)]), [block('p','a','论曰药性各异')]),
                                    (prior, [block('p','a','另一汤')])]:
            output = main._derive_page_structure(OCRResult(page_id='p', blocks=target_blocks), 'formula_card',
                preceding_half_leaves=[leaf], card_client=客户端([payload()]))
            self.assertFalse(output['extraction']['continuation_sources'])

    def test_cross_page_shared_dose_guard(self):
        prior = [block('q','x','示例汤',0), block('q','y','当归、川芎',1)]
        anchor = resolve_active_prior_anchor([HalfLeafContext('q',prior)], use_extended_formula_titles=True)
        stage2 = compile_formula_cards(payload(card('示例汤','x',True)), [block('p','d','各二錢')], context_blocks=prior, allow_continuation=True)
        dose = [block('p','d','各二錢')]
        self.assertEqual(len(apply_cross_page_shared_dose(anchor, stage2, dose)), 1)
        anchor.closed_in_prior = True
        self.assertFalse(apply_cross_page_shared_dose(anchor, stage2, dose))
        anchor.closed_in_prior = False
        anchor.tail_context_blocks = [block('q','y','当归二錢')]
        self.assertFalse(apply_cross_page_shared_dose(anchor, stage2, dose))
        self.assertFalse(apply_cross_page_shared_dose(anchor, stage2, [block('p','d','每服各二錢')]))

    def test_cross_page_audit_is_exposed_by_backend(self):
        prior = HalfLeafContext('q', [block('q','x','示例汤',0), block('q','y','当归、川芎',1)])
        page = OCRResult(page_id='p', blocks=[block('p','d','各二錢')])
        continuation = payload(card('示例汤','x',True))
        result = main._derive_page_structure(page, 'formula_card', preceding_half_leaves=[prior],
                                             card_client=客户端([payload(), continuation]))
        self.assertEqual(len(result['extraction']['cross_page_shared_doses']), 1)
        self.assertFalse(any(t.relation == '剂量' for t in result['triples']))

    def test_card_shared_records_and_mixed_page(self):
        blocks = [block('p','a','示例汤',0), block('p','b','当归二錢',1),
                  block('p','c','甘草',2), block('p','d','味甘，归心经',3)]
        output = payload(card(ingredients=[ingredient('当归','二錢',line='b')]))
        with patch.object(main, 'extract_formula_rows', side_effect=AssertionError('不能覆盖卡片表')):
            result = main._derive_page_structure(OCRResult(page_id='p', blocks=blocks), 'formula_card', card_client=客户端([output]))
        self.assertEqual(result['formula_extraction']['formulas'][0]['name'], '示例汤')
        self.assertTrue(any(t.relation == '组成' and t.tail == '当归' for t in result['triples']))
        self.assertEqual(sum(t.relation == '组成' for t in result['triples']), 1)
        self.assertTrue(any(t.head == '甘草' and t.relation == '性味' for t in result['triples']))
        self.assertTrue(any(t.head == '甘草' and t.relation == '归经' for t in result['triples']))

    def test_pending_dose_has_no_graph_edge(self):
        blocks = [block('p','a','示例汤',0), block('p','b','当归',1)]
        data = payload(card(ingredients=[ingredient('当归',line='b')]))
        result = main._derive_page_structure(OCRResult(page_id='p', blocks=blocks), 'formula_card', card_client=客户端([data]))
        self.assertEqual(result['formula_extraction']['formulas'][0]['rows'][0]['dose']['status'], '待核')
        self.assertFalse(any(t.relation == '剂量' for t in result['triples']))


if __name__ == '__main__':
    unittest.main()
