import unittest
from copy import deepcopy

from extract.formula_card_extraction import compile_formula_cards, split_processing_from_dose
from extract.formula_card_adapter import derive_graph_from_records, build_formula_extraction_from_records
from extract.formula_tables import text_formula_tables
from extract.two_stage_continuation import merge_two_stage_results
from tests.test_formula_card_extraction import block, card, ingredient, payload


class DisambiguationTests(unittest.TestCase):
    def test_non_formula_ingredient_title_is_rejected(self):
        from extract.formula_card_extraction import _is_non_formula_title
        for name in ('真麻油', '甘草', '當歸'):
            with self.subTest(name=name):
                self.assertTrue(_is_non_formula_title(name))
                result = compile_formula_cards(payload(card(name=name, ingredients=[ingredient('甘草')])),
                                               [block('p', 'a', name), block('p', 'b', '甘草')])
                self.assertFalse(result.formula_records)
                self.assertFalse(any(t.relation == '组成' for t in result.triples))
                self.assertIn('invalid_formula_name', [u['reason'] for u in result.unresolved])
        for name in ('四君子湯', '十宣散', '內托黃芪圓', '忍冬酒'):
            with self.subTest(name=name):
                self.assertFalse(_is_non_formula_title(name))
                result = compile_formula_cards(payload(card(name=name)), [block('p', 'a', name)])
                self.assertEqual(len(result.formula_records), 1)

    def test_processing_split_and_41l_outputs(self):
        for value, expected in [('製一錢半', ('製', '一錢半')), ('酒洗二錢', ('酒洗', '二錢')),
                                ('一錢半', ('', '一錢半')), ('製不明', ('', '製不明')),
                                ('一錢去皮尖', ('去皮尖', '一錢'))]:
            self.assertEqual(split_processing_from_dose(value), expected)
        blocks = [block('p', 'a', '示例汤'), block('p', 'b', '即前方加川附子製一錢半')]
        result = compile_formula_cards(payload(card(ingredients=[ingredient('川附子', '製一錢半')])), blocks)
        record = result.herb_records[0]
        self.assertEqual((record.processing, record.processing_evidence.start, record.processing_evidence.end), ('製', 7, 8))
        self.assertEqual((record.resolved_dose, record.dose_evidence.start, record.dose_evidence.end), ('一錢半', 8, 11))
        _, triples = derive_graph_from_records(result.formula_records, result.herb_records)
        edge = next(t for t in triples if t.relation == '剂量')
        self.assertEqual((edge.head, edge.tail), ('川附子', '一钱半'))
        extraction = build_formula_extraction_from_records('p', result.formula_records, result.herb_records, blocks)
        table = text_formula_tables(extraction, [], blocks, False)[0][0]
        self.assertEqual(table['rows'][1][2], '一錢半')
        self.assertEqual(table['row_processing'][1]['value'], '製')
        self.assertEqual(table['field_details'][1][2]['source']['sources'][0]['block_raw_range'], [edge.relation_evidence[0]['start'], edge.relation_evidence[0]['end']])

    def test_old_dirty_stage_is_replaced_and_audited(self):
        blocks = [block('p', 'a', '示例汤'), block('p', 'b', '即前方加川附子製一錢半')]
        clean = compile_formula_cards(payload(card(ingredients=[ingredient('川附子', '一錢半')])), blocks)
        dirty = deepcopy(clean)
        record = dirty.herb_records[0]
        record.raw_dose = record.resolved_dose = '製一錢半'
        record.dose_evidence.start = 7
        record.dose_evidence.quote = '製一錢半'
        for entity in dirty.entities:
            if entity.type == '剂量':
                entity.name = '制一钱半'
                entity.evidence[0]['start'] = 7
                entity.evidence[0]['quote'] = '製一錢半'
        for triple in dirty.triples:
            if triple.relation == '剂量':
                triple.tail = '制一钱半'
                triple.relation_evidence[0]['start'] = 7
                triple.relation_evidence[0]['quote'] = '製一錢半'
        merged = merge_two_stage_results(dirty, clean, allowed_stage2_target_refs=[blocks[1].block_ref])
        record = merged.herb_records[0]
        self.assertEqual((record.resolved_dose, record.processing, record.dose_status), ('一錢半', '製', '已识别'))
        self.assertEqual((record.processing_evidence.start, record.dose_evidence.start), (7, 8))
        self.assertEqual({c['dose'] for c in record.dose_candidates}, {'製一錢半', '一錢半'})
        self.assertEqual([t.tail for t in merged.triples if t.relation == '剂量'], ['一钱半'])
        self.assertFalse(any(e.name == '制一钱半' for e in merged.entities))
        _, triples = derive_graph_from_records(merged.formula_records, merged.herb_records)
        extraction = build_formula_extraction_from_records('p', merged.formula_records, merged.herb_records, blocks)
        table = text_formula_tables(extraction, [], blocks, False)[0][0]
        edge = next(t for t in triples if t.relation == '剂量')
        self.assertEqual(table['row_processing'][1]['value'], '製')
        self.assertEqual(table['field_details'][1][2]['source']['sources'][0]['block_raw_range'], [edge.relation_evidence[0]['start'], edge.relation_evidence[0]['end']])

    def test_real_conflict_and_remainder(self):
        blocks = [block('p', 'a', '示例汤'), block('p', 'b', '甘草一錢二錢')]
        one = compile_formula_cards(payload(card(ingredients=[ingredient('甘草', '一錢')])), blocks)
        two = compile_formula_cards(payload(card(ingredients=[ingredient('甘草', '二錢')])), blocks)
        merged = merge_two_stage_results(one, two, allowed_stage2_target_refs=[blocks[1].block_ref])
        self.assertEqual((merged.herb_records[0].dose_status, merged.herb_records[0].dose_conflict_reason), ('待核', 'dose_conflict'))
        for text, expected in [('当归三钱，川芎，白芍，熟地黄二钱，甘草余各一钱', ['三钱', '一钱', '一钱', '二钱', '一钱']),
                               ('当归三钱，川芎水煎五盏，白芍，熟地黄二钱，甘草余各一钱', ['三钱', '', '一钱', '二钱', '一钱'])]:
            items = [ingredient('当归', '三钱'), ingredient('川芎'), ingredient('白芍'), ingredient('熟地黄', '二钱'), ingredient('甘草', expr='余各一钱')]
            result = compile_formula_cards(payload(card(ingredients=items)), [blocks[0], block('p', 'b', text)])
            self.assertEqual([r.resolved_dose for r in result.herb_records], expected)

    def test_processing_evidence_for_names_and_shared_doses(self):
        blocks = [block('p', 'a', '示例汤'), block('p', 'b', '当归去芦酒洗一钱，川芎，白芍各酒炒二錢')]
        items = [ingredient('当归去芦酒洗', '一钱'), ingredient('川芎'), ingredient('白芍', expr='各酒炒二錢')]
        result = compile_formula_cards(payload(card(ingredients=items)), blocks)
        first, second, third = result.herb_records
        self.assertEqual((first.processing, first.processing_evidence.quote), ('去芦酒洗', '去芦酒洗'))
        for record in (second, third):
            self.assertEqual((record.processing, record.resolved_dose), ('酒炒', '二錢'))
            self.assertEqual((record.processing_evidence.quote, record.dose_evidence.quote), ('酒炒', '二錢'))

    def test_cleaner_dose_requires_nested_evidence(self):
        blocks = [block('p', 'a', '示例汤'), block('p', 'b', '甘草製一錢，一錢')]
        first = compile_formula_cards(payload(card(ingredients=[ingredient('甘草', '製一錢')])), blocks)
        old = deepcopy(first.herb_records[0])
        old.raw_dose = old.resolved_dose = '製一錢'
        old.dose_evidence.start -= 1
        old.dose_evidence.quote = '製一錢'
        new = deepcopy(first.herb_records[0])
        new.dose_evidence.start, new.dose_evidence.end = 6, 8
        from extract.two_stage_continuation import merge_herb_records
        result = merge_herb_records([old], [new])[0]
        self.assertEqual((result.dose_status, result.dose_conflict_reason), ('待核', 'dose_conflict'))

    def test_independent_windows_and_ambiguity(self):
        blocks = [block('p', 'a', '示例方'), block('p', 'b', '甘草一錢白术一錢')]
        result = compile_formula_cards(payload(card(name='示例方', ingredients=[ingredient('甘草', '一錢'), ingredient('白术', '一錢')])), blocks)
        self.assertEqual([r.dose_evidence.start for r in result.herb_records], [2, 6])
        blocks[1] = block('p', 'b', '甘草一錢一錢')
        result = compile_formula_cards(payload(card(name='示例方', ingredients=[ingredient('甘草', '一錢')])), blocks)
        self.assertEqual(result.herb_records[0].dose_conflict_reason, 'ambiguous_dose_location')
        self.assertEqual(len(result.herb_records[0].dose_candidates), 2)

    def test_unanchored_condition(self):
        blocks = [block('p', 'a', '示例方'), block('p', 'b', '甘草一錢')]
        item = ingredient('甘草', '一錢')
        item['condition'] = '若咳'
        result = compile_formula_cards(payload(card(name='示例方', ingredients=[item])), blocks)
        self.assertEqual(result.herb_records[0].role, 'addition_pending')
        self.assertFalse(any(t.relation in ('组成', '剂量') for t in result.triples))
        _, triples = derive_graph_from_records(result.formula_records, result.herb_records)
        self.assertFalse(any(t.relation == '组成' for t in triples))
        extraction = build_formula_extraction_from_records('p', result.formula_records, result.herb_records)
        self.assertEqual(extraction['formulas'][0]['rows'], [])
        self.assertEqual(len(extraction['pending_additions']), 1)

    def test_identical_expressions_are_anchored_to_each_owner(self):
        items = [ingredient('甲'), ingredient('乙', expr='各一錢'),
                 ingredient('丙'), ingredient('丁', expr='各一錢')]
        result = compile_formula_cards(payload(card(ingredients=items)),
                                       [block('p', 'a', '示例汤'), block('p', 'b', '甲、乙各一錢，丙、丁各一錢')])
        a, b, c, d = result.herb_records
        self.assertTrue(all(r.resolved_dose == '一錢' for r in (a, b, c, d)))
        self.assertEqual(a.dose_evidence, b.dose_evidence)
        self.assertEqual(c.dose_evidence, d.dose_evidence)
        self.assertNotEqual(a.dose_evidence, c.dose_evidence)
        self.assertEqual(a.shared_group_id, b.shared_group_id)
        self.assertEqual(c.shared_group_id, d.shared_group_id)
        self.assertNotEqual(a.shared_group_id, c.shared_group_id)

    def test_preparation_boundaries_cut_shared_group(self):
        for text, herbs, expected in [
            ('当归水二鍾煎至八分，川芎白芍各二錢', ['当归', '川芎', '白芍'], ['', '二錢', '二錢']),
            ('当归川芎水二鍾煎，白芍各一錢', ['当归', '川芎', '白芍'], ['', '', '一錢']),
        ]:
            with self.subTest(text=text):
                items = [ingredient(h) for h in herbs]
                items[-1]['shared_dose_expr'] = '各' + expected[-1]
                result = compile_formula_cards(payload(card(ingredients=items)),
                    [block('p', 'a', '示例汤'), block('p', 'b', text)])
                self.assertEqual([r.resolved_dose for r in result.herb_records], expected)

    def test_administration_dose_after_owner_is_rejected(self):
        result = compile_formula_cards(payload(card(ingredients=[ingredient('当归', '二錢')])),
            [block('p', 'a', '示例汤'), block('p', 'b', '当归，右為細末每服二錢')])
        self.assertEqual(result.herb_records[0].resolved_dose, '')
        self.assertEqual(result.herb_records[0].dose_conflict_reason, 'administration_dose_not_ingredient')

    def test_new_title_blocks_separate_dose_line_and_propagation(self):
        items = [ingredient('当归', line='b'), ingredient('川芎', expr='各一錢', line='b')]
        items[-1]['dose_line_id'] = 'd'
        blocks = [block('p', 'a', '示例汤', 0), block('p', 'b', '当归川芎', 1),
                  block('p', 'c', '另方汤', 2), block('p', 'd', '各一錢', 3)]
        result = compile_formula_cards(payload(card(ingredients=items), card(name='另方汤', line='c')), blocks)
        self.assertTrue(all(not r.resolved_dose for r in result.herb_records))
        self.assertTrue(all(r.dose_conflict_reason == 'unanchored_dose' for r in result.herb_records))

        items = [ingredient('当归', line='b'), ingredient('川芎', expr='餘各一錢', line='d')]
        blocks[-1] = block('p', 'd', '川芎餘各一錢', 3)
        result = compile_formula_cards(payload(card(ingredients=items), card(name='另方汤', line='c')), blocks)
        self.assertEqual([r.resolved_dose for r in result.herb_records], ['', '一錢'])

    def test_duplicate_expression_in_owner_window_is_ambiguous(self):
        items = [ingredient('甲'), ingredient('乙', expr='各一錢')]
        result = compile_formula_cards(payload(card(ingredients=items)),
            [block('p', 'a', '示例汤'), block('p', 'b', '甲乙各一錢，各一錢')])
        for record in result.herb_records:
            self.assertEqual(record.dose_conflict_reason, 'ambiguous_shared_dose_location')
            self.assertEqual(len(record.dose_candidates), 2)
            self.assertFalse(record.resolved_dose)
            self.assertFalse(record.shared_group_id)
