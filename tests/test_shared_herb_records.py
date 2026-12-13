import json
import unittest
from copy import deepcopy
from extract.llm_validate import ValidationResult
from extract.formula_card_extraction import compile_formula_cards
from extract.two_stage_continuation import merge_two_stage_results
from tests.test_formula_card_extraction import block, card, ingredient, payload


class SharedHerbTests(unittest.TestCase):
    def test_defaults(self):
        first = ValidationResult('success_empty')
        first.formula_records.append(1)
        self.assertEqual(ValidationResult('success_empty').formula_records, [])
        self.assertEqual(first.herb_records, [])

    def test_doses_and_serialization(self):
        blocks = [block('p', 'a', '示例汤'), block('p', 'b', '当归川芎各二钱甘草一钱'), block('p', 'c', '人参')]
        items = [ingredient('当归'), ingredient('川芎', expr='各二钱'), ingredient('甘草', '一钱'), ingredient('人参', line='c')]
        result = compile_formula_cards(payload(card(ingredients=items)), blocks)
        a, b, c, d = result.herb_records
        self.assertEqual((a.dose_mode, b.dose_mode), ('shared', 'shared'))
        self.assertTrue(a.shared_group_id)
        self.assertEqual(a.shared_group_id, b.shared_group_id)
        self.assertEqual((c.dose_mode, c.dose_status, c.resolved_dose), ('independent', '已识别', '一钱'))
        self.assertEqual((d.dose_mode, d.dose_status), ('missing', '待核'))
        json.dumps([x.to_dict() for x in result.formula_records + result.herb_records], ensure_ascii=False)

    def test_rejected_dose(self):
        result = compile_formula_cards(payload(card(ingredients=[ingredient('甘草', '二钱')])), [block('p', 'a', '示例汤'), block('p', 'b', '甘草每服二钱')])
        herb = result.herb_records[0]
        self.assertEqual(herb.dose_status, '待核')
        self.assertTrue(herb.dose_candidates)
        self.assertTrue(result.triples)

    def test_continuation_and_merge_conflict(self):
        anchor = block('p1', 'a', '示例汤')
        target = block('p2', 'b', '甘草一钱二钱')
        def build(dose):
            return compile_formula_cards(payload(card(continuation=True, ingredients=[ingredient('甘草', dose)])), [target], context_blocks=[anchor], allow_continuation=True)
        one, two = build('一钱'), build('二钱')
        self.assertTrue(one.formula_records[0].is_continuation)
        self.assertEqual(one.formula_records[0].evidence.page_id, 'p1')
        merged = merge_two_stage_results(one, two, allowed_stage2_target_refs=[target.block_ref])
        self.assertEqual(len(merged.formula_records), 1)
        self.assertEqual(len(merged.herb_records), 1)
        herb = merged.herb_records[0]
        self.assertEqual((herb.dose_status, herb.resolved_dose, herb.dose_conflict_reason), ('待核', '', 'dose_conflict'))
        self.assertEqual(len(herb.dose_candidates), 2)
        self.assertTrue(all(x['evidence'] for x in herb.dose_candidates))
        ignored = merge_two_stage_results(ValidationResult('success_empty'), two, allowed_stage2_target_refs=[])
        self.assertEqual(ignored.herb_records, [])
        self.assertEqual(ignored.formula_records, [])

    def test_distinct_positions_and_conditions(self):
        one = compile_formula_cards(payload(card(ingredients=[ingredient('甘草', line='b'), ingredient('甘草', line='c')])), [block('p', 'a', '示例汤'), block('p', 'b', '甘草'), block('p', 'c', '甘草')])
        extra = deepcopy(one.herb_records[0])
        extra.condition = '发热'
        two = ValidationResult('success_with_results', herb_records=[extra])
        merged = merge_two_stage_results(one, two, allowed_stage2_target_refs=[extra.herb_evidence.block_ref])
        self.assertEqual(len(merged.herb_records), 3)

    def test_invalid_and_corrupted_doses_preserve_herbs(self):
        for text, item, reason, candidate in [
            ('甘草已上各五幾', ingredient('甘草', expr='已上各五幾'), 'invalid_shared_dose', '已上各五幾'),
            ('甘草入分', ingredient('甘草', '入分'), 'corrupted_dose_ocr_suspect', '入分'),
        ]:
            with self.subTest(reason=reason):
                result = compile_formula_cards(payload(card(ingredients=[item])), [block('p', 'a', '示例汤'), block('p', 'b', text)])
                herb = result.herb_records[0]
                self.assertEqual((herb.raw_herb, herb.dose_status, herb.dose_conflict_reason), ('甘草', '待核', reason))
                self.assertEqual(herb.dose_candidates[0]['dose'], candidate)
                self.assertEqual(herb.dose_candidates[0]['reason'], reason)

    def test_attributes_merge_across_stages_and_cards(self):
        blocks = [block('p', 'a', '示例汤'), block('p', 'b', '腹痛 清热 忌冷物')]
        fields = dict(indications=[{'text': '腹痛', 'line_id': 'b'}], effects=[{'text': '清热', 'line_id': 'b'}], contraindications=[{'text': '忌冷物', 'line_id': 'b'}])
        first = compile_formula_cards(payload(card(indications=fields['indications']), card(**fields)), blocks)
        self.assertEqual(len(first.formula_records), 1)
        self.assertEqual(len(first.formula_records[0].attributes), 3)
        second = compile_formula_cards(payload(card(**fields)), blocks)
        merged = merge_two_stage_results(first, second, allowed_stage2_target_refs=[blocks[1].block_ref])
        self.assertEqual({a.kind for a in merged.formula_records[0].attributes}, {'主治', '功效', '禁忌'})
        self.assertEqual(len(merged.formula_records[0].attributes), 3)

    def test_pending_dose_is_filled_from_second_stage(self):
        blocks = [block('p', 'a', '示例汤'), block('p', 'b', '甘草入分一钱')]
        pending = compile_formula_cards(payload(card(ingredients=[ingredient('甘草', '入分')])), blocks)
        identified = compile_formula_cards(payload(card(ingredients=[ingredient('甘草', '一钱')])), blocks)
        merged = merge_two_stage_results(pending, identified, allowed_stage2_target_refs=[blocks[1].block_ref])
        herb = merged.herb_records[0]
        self.assertEqual((herb.dose_status, herb.resolved_dose, herb.dose_conflict_reason), ('已识别', '一钱', ''))
        self.assertEqual({c['dose'] for c in herb.dose_candidates}, {'入分', '一钱'})

    def test_same_call_conflict_and_clean_herb_span(self):
        blocks = [block('p', 'a', '示例汤'), block('p', 'b', '甘草去皮一钱二钱')]
        result = compile_formula_cards(payload(card(ingredients=[ingredient('甘草去皮', '一钱'), ingredient('甘草', '二钱')])), blocks)
        self.assertEqual(len(result.herb_records), 1)
        herb = result.herb_records[0]
        self.assertEqual((herb.raw_herb, herb.herb_evidence.quote), ('甘草', '甘草'))
        self.assertEqual((herb.dose_status, herb.resolved_dose, herb.dose_conflict_reason), ('待核', '', 'dose_conflict'))
        self.assertEqual({c['dose'] for c in herb.dose_candidates}, {'一钱', '二钱'})
