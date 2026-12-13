"""本地候选的基础护栏测试。"""
import unittest

from extract.canonical_candidates import (evaluate_herb_candidate, evaluate_dose_candidate,
    apply_d1_local_candidates, _is_neighbor_safe)
from extract.formula_card_extraction import EvidenceSpan, FormulaInstanceRecord, SharedHerbRecord
from extract.formula_card_adapter import build_formula_extraction_from_records, derive_graph_from_records
from tests.test_formula_card_extraction import block


class CandidateGuardTests(unittest.TestCase):
    def test_valid_name_is_not_replaced(self):
        result = evaluate_herb_candidate('甘草', '甘遂', source='local_d1')
        self.assertFalse(result['accepted'])
        self.assertEqual(result['reason'], 'raw_already_valid_herb')

    def test_dose_is_never_automatic(self):
        for raw, candidate in [('半雨', '半两'), ('五务', '五分'), ('入分', '八分')]:
            with self.subTest(raw=raw):
                result = evaluate_dose_candidate(raw, candidate, source='local_d1')
                self.assertTrue(result['accepted'])
                self.assertEqual(result['status'], '待核')
                self.assertFalse(result['auto_confirm'])

    def test_unsafe_span_is_rejected(self):
        result = evaluate_herb_candidate('草一', '草乌', source='local_d1', block_text='甘草一钱', span=(1, 3))
        self.assertFalse(result['accepted'])

    def test_correct_names_and_variants(self):
        for name in ('甘草', '炙甘草', '当归尾', '白芍', '半夏', '五味子', '三七'):
            with self.subTest(name=name):
                self.assertFalse(evaluate_herb_candidate(name, '黄芩', source='test')['accepted'])
        for raw, canonical in [('當歸', '当归'), ('黃芩', '黄芩')]:
            result = evaluate_herb_candidate(raw, canonical, source='test')
            self.assertEqual((result['status'], result['source']), ('auto_confirmed', 'variant_auto'))

    def test_single_edit_and_boundary(self):
        for raw, canonical in [('黄茶', '黄芩'), ('官佳', '官桂'), ('防已', '防己'), ('半复', '半夏'), ('五昧子', '五味子')]:
            with self.subTest(raw=raw):
                result = evaluate_herb_candidate(raw, canonical, source='test', block_text=raw, span=(0, len(raw)))
                self.assertEqual(result['status'], '待核')
        for raw, canonical in [('黄某某', '黄芩'), ('某某', '黄芩'), ('黄茶', '不存在')]:
            self.assertFalse(evaluate_herb_candidate(raw, canonical, source='test')['accepted'])
        self.assertFalse(_is_neighbor_safe('甘草一钱', 1, 3, '草一'))
        self.assertFalse(_is_neighbor_safe('大黄芩', 0, 2, '大黄'))


class CandidateIntegrationTests(unittest.TestCase):
    def fixture(self, text, names):
        blocks = [block('p', 'a', '示例汤'), block('p', 'b', text)]
        def span(b, a, end):
            return EvidenceSpan(b.page_id, b.block_ref, b.line_id, a, end, b.text[a:end], list(b.bbox), b.source_hash)
        formula = FormulaInstanceRecord('entry', '示例汤', '示例汤', False, span(blocks[0], 0, 3))
        herbs = []
        for n, name in enumerate(names):
            a = text.index(name)
            herbs.append(SharedHerbRecord(str(n), 'entry', '示例汤', name, name, span(blocks[1], a, a + len(name))))
        return blocks, [formula], herbs

    def test_rejected_dose_candidates_and_graph(self):
        for raw, expected in [('五务', '五分'), ('入分', '八分'), ('半雨', '半两'), ('二畿', '二钱')]:
            with self.subTest(raw=raw):
                blocks, formulas, herbs = self.fixture('甘草' + raw, ['甘草'])
                herbs[0].dose_candidates = [{'dose': raw, 'reason': 'corrupted_dose_ocr_suspect'}]
                result = apply_d1_local_candidates(blocks, formulas, herbs)['herb_records'][0]
                self.assertEqual((result.canonical_dose_candidate, result.dose_candidate_status), (expected, '待核'))
                self.assertEqual((result.resolved_dose, result.dose_status), ('', '待核'))
                self.assertFalse([t for t in derive_graph_from_records(formulas, [result])[1] if t.relation == '剂量'])
        self.assertFalse(evaluate_dose_candidate('每服五务', '每服五分', source='test')['accepted'])
        blocks, formulas, herbs = self.fixture('甘草 每服五务', ['甘草'])
        herbs[0].dose_candidates = [{'dose': '五务', 'reason': 'unanchored_dose'}]
        self.assertFalse(apply_d1_local_candidates(blocks, formulas, herbs)['herb_records'][0].canonical_dose_candidate)

    def test_recovery_and_evidence(self):
        blocks, formulas, herbs = self.fixture('當歸 官佳二錢 甘草', ['當歸', '甘草'])
        output = apply_d1_local_candidates(blocks, formulas, herbs, book_herb_counts={'官桂': 10})
        recovered = output['recovered_candidates']
        item = next(x for x in recovered if x.raw_herb == '官佳')
        self.assertEqual((item.canonical_herb_candidate, item.candidate_kind, item.status), ('官桂', 'before_dose', '待核'))
        self.assertEqual(blocks[1].text[item.herb_evidence.start:item.herb_evidence.end], '官佳')
        blocks, formulas, herbs = self.fixture('當歸 官佳 甘草', ['當歸', '甘草'])
        item = next(x for x in apply_d1_local_candidates(blocks, formulas, herbs, book_herb_counts={'官桂': 1})['recovered_candidates'] if x.raw_herb == '官佳')
        self.assertEqual((item.candidate_kind, item.canonical_herb_candidate), ('between_herbs', '官桂'))

    def test_rule_agreement_ranking_and_closure(self):
        blocks, formulas, herbs = self.fixture('当归 白芍一钱 官佳二钱 甘草', ['当归', '甘草'])
        items = apply_d1_local_candidates(blocks, formulas, herbs, book_herb_counts={'官桂': 3})['recovered_candidates']
        self.assertEqual([x.raw_herb for x in items[:2]], ['官佳', '白芍'])
        self.assertTrue(all(x.rule_agreed for x in items[:2]))
        self.assertGreater(items[0].score, items[1].score)
        self.assertEqual(items[1].status, 'auto_confirmed')
        blocks, formulas, herbs = self.fixture('当归 甘草 水煎服 官佳二钱', ['当归', '甘草'])
        self.assertFalse(apply_d1_local_candidates(blocks, formulas, herbs)['recovered_candidates'])

    def test_adapter_preserves_raw_and_bbox(self):
        blocks, formulas, herbs = self.fixture('當歸五务', ['當歸'])
        herbs[0].dose_candidates = [{'dose': '五务', 'reason': 'unanchored_dose'}]
        result = apply_d1_local_candidates(blocks, formulas, herbs)['herb_records']
        row = build_formula_extraction_from_records('p', formulas, result, blocks)['formulas'][0]['rows'][0]
        self.assertEqual((row['herb']['value'], row['herb']['canonical_candidate'], row['herb']['canonical_status']), ('當歸', '当归', 'auto_confirmed'))
        self.assertEqual(row['herb']['source']['sources'][0]['bbox'], blocks[1].bbox)
        self.assertEqual(row['herb']['source']['text'], '當歸')
        self.assertEqual((row['dose']['value'], row['dose']['canonical_candidate'], row['dose']['canonical_status']), ('待核', '五分', '待核'))


if __name__ == '__main__':
    unittest.main()
