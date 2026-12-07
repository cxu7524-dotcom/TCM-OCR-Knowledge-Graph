import unittest
from unittest.mock import patch

from app.schemas import Block
from extract.llm_validate import ValidationResult
from extract.two_stage_continuation import (
    ActiveFormulaAnchor, HalfLeafContext, detect_page_top_continuation,
    resolve_active_prior_anchor, run_two_stage_extraction,
)


def blocks(page, *texts):
    return [Block(page_id=page, line_id=str(i), block_ref=f'{page}:{i}',
                  reading_order=i, text=text, kind='paragraph',
                  bbox=[0, 0, 1, 1], source_hash=f'{page}-{i}')
            for i, text in enumerate(texts)]


def resolve(*texts, **kwargs):
    return resolve_active_prior_anchor([HalfLeafContext('a', blocks('a', *texts))], **kwargs)


class ExtendedAnchorTests(unittest.TestCase):
    def test_default_opt_in_compatibility(self):
        leaf = HalfLeafContext('a', blocks('a', '遠志酒'))
        self.assertEqual(resolve_active_prior_anchor([leaf]), resolve_active_prior_anchor(
            [leaf], use_extended_formula_titles=False, block_closed_non_formula=False))
        target = blocks('b', '正文', '遠志酒')
        self.assertEqual(detect_page_top_continuation(target), detect_page_top_continuation(
            target, use_extended_formula_titles=False, block_closed_non_formula=False))
        self.assertFalse(ActiveFormulaAnchor('', '', [], [], 0, False).closed_in_prior)

    def test_titles_and_alias_as_boundaries(self):
        for title in ('遠志酒', '忍冬酒', '神仙截法', '内托黄民圆', '解毒圆', '烏龍膏一名烏金散'):
            with self.subTest(title=title):
                anchor = resolve(title, use_extended_formula_titles=True)
                self.assertTrue(anchor.active)
                self.assertEqual(anchor.title_text, title.split('一名')[0])
                target = blocks('b', '續文', title)
                d = detect_page_top_continuation(target, use_extended_formula_titles=True)
                self.assertEqual(d['leading_blocks'], target[:1])

    def test_leading_numerals_are_titles_and_boundaries(self):
        for title in ('三化湯', '四物湯', '五利大黄湯', '六君子湯', '六味地黃湯',
                      '八珍湯', '十全大補湯', '一粒金丹', '一字散'):
            with self.subTest(title=title):
                anchor = resolve(title, use_extended_formula_titles=True)
                self.assertTrue(anchor.active)
                self.assertEqual(anchor.title_text, title)
                target = blocks('b', '續文', title, '後文')
                detection = detect_page_top_continuation(target, use_extended_formula_titles=True)
                self.assertEqual(detection['first_entry_index'], 1)
                self.assertEqual(detection['leading_blocks'], target[:1])

    def test_nonleading_numerals_and_dose_units_are_rejected(self):
        for text in ('酒一盏', '化三汤', '水二鍾', '金錢散', '化3汤'):
            with self.subTest(text=text):
                self.assertFalse(resolve(text, use_extended_formula_titles=True).active)
                self.assertIsNone(detect_page_top_continuation(
                    blocks('b', text), use_extended_formula_titles=True)['first_entry_index'])

    def test_leading_numeral_alias(self):
        title = '烏龍膏一名三化湯'
        self.assertEqual(resolve(title, use_extended_formula_titles=True).title_text, '烏龍膏')

    def test_false_titles(self):
        for text in ('酒一盏', '法醋', '無灰酒', '煮糊圆', '此方', '又方', '灸法',
                     '麻油灌之', '每服三钱', '水煎服', '研为末', '生薑炙'):
            with self.subTest(text=text):
                self.assertFalse(resolve(text, use_extended_formula_titles=True).active)
        self.assertFalse(resolve('真麻油', '右用無灰酒調塗', use_extended_formula_titles=True).active)
        self.assertEqual(detect_page_top_continuation(blocks('b', '真麻油', '右用無灰酒調塗'),
                         use_extended_formula_titles=True)['first_entry_index'], None)

    def test_herbs_and_ocr_residue_are_not_weak_titles(self):
        for text, following in (('赤芍藥', '當歸'), ('金银花赤芍藥', '主治瘡腫'),
                                ('血竭线', '蟾酥三錢'), ('白芍藥', '治瘡腫'),
                                ('山药', '治瘡腫'), ('没药', '治瘡腫'), ('乌药', '治瘡腫')):
            with self.subTest(text=text):
                self.assertFalse(resolve(text, following, use_extended_formula_titles=True).active)
                self.assertIsNone(detect_page_top_continuation(
                    blocks('b', text, following), use_extended_formula_titles=True)['first_entry_index'])
        self.assertFalse(resolve('珍珠露', '其他藥材', use_extended_formula_titles=True).active)
        self.assertTrue(resolve('珍珠露', '', '主治瘡腫', use_extended_formula_titles=True).active)

    def test_prior_closure_then_section_or_discussion(self):
        for extra in [('灸法', '古人云此論議甚詳不可拘泥'),
                      ('醫家云此乃論述古今之義',)]:
            with self.subTest(extra=extra):
                anchor = resolve('桂枝汤', '水煎温服', *extra, block_closed_non_formula=True)
                self.assertFalse(anchor.active)
                self.assertEqual(anchor.truncation_reason, 'post_closure_non_formula')
        leaves = [HalfLeafContext('a', blocks('a', '桂枝汤', '水煎温服')),
                  HalfLeafContext('b', blocks('b', '灸法', '論述'))]
        self.assertFalse(resolve_active_prior_anchor(leaves, block_closed_non_formula=True).active)
        self.assertEqual(resolve('桂枝汤', '水煎温服。灸法', block_closed_non_formula=True).truncation_reason,
                         'post_closure_non_formula')

    def test_closures_and_cross_leaf_preparation(self):
        for closure in ('右為末', '右細末', '右作一服', '右吹咀水煎服', '水煎温服',
                        '食遠服', '乾即再上', '服之必愈', '立効', '効速', '無不驗'):
            with self.subTest(closure=closure):
                self.assertTrue(resolve('桂枝汤', closure, block_closed_non_formula=True).closed_in_prior)
        leaves = [HalfLeafContext('a', blocks('a', '桂枝汤', '右吹咀水煎')),
                  HalfLeafContext('b', blocks('b', '温服'))]
        self.assertTrue(resolve_active_prior_anchor(leaves, block_closed_non_formula=True).closed_in_prior)

    def test_closed_long_application_keeps_prior_anchor(self):
        anchor = resolve('桂枝汤', '右二味研末敷於患處', '如瘡已成重患須仔細調治',
                         '後用藥塗於紙', block_closed_non_formula=True)
        self.assertTrue(anchor.active)
        self.assertTrue(anchor.closed_in_prior)
        self.assertEqual(anchor.truncation_reason, '')
        # Pure application instructions remain subject to the page-top gate.
        d = detect_page_top_continuation(blocks('b', '如乾依前用淘米水润换一次'),
                                         anchor=anchor, block_closed_non_formula=True)
        self.assertEqual(d['trigger_reason'], 'blocked_post_closure_non_formula')

    def test_closed_page_top_gates(self):
        anchor = resolve('桂枝汤', '水煎温服', block_closed_non_formula=True)
        self.assertTrue(anchor.active and anchor.closed_in_prior)
        for text in ('本草考證其性味古今說法不同', '治一切瘡腫疼痛', '主治寒熱甘草三錢'):
            with self.subTest(text=text):
                d = detect_page_top_continuation(blocks('b', text), anchor=anchor,
                                                 block_closed_non_formula=True)
                self.assertFalse(d['should_trigger'])
                self.assertEqual(d['trigger_reason'], 'blocked_post_closure_non_formula')
        for text in ('發熱無汗加葱白二寸', '遍身瘙癢加薄荷葉防風各一錢', '甘草三錢',
                     '去廣皮半夏名四君子湯', '若寒加生薑', '即前方去半夏'):
            with self.subTest(text=text):
                self.assertTrue(detect_page_top_continuation(blocks('b', text), anchor=anchor,
                                block_closed_non_formula=True)['should_trigger'])

    def test_unclosed_continuations_are_preserved(self):
        cases = [('桂枝汤', '即前方加川附子製一錢半'),
                 ('桂枝汤|甘草三錢', '黃芩二錢'),
                 ('桂枝汤|右以水煎', '洗之忌風'),
                 ('桂枝汤', '治寒熱疼痛|甘草三錢')]
        for prior, target in cases:
            with self.subTest(prior=prior, target=target):
                anchor = resolve(*prior.split('|'), block_closed_non_formula=True)
                self.assertTrue(anchor.active)
                self.assertFalse(anchor.closed_in_prior)
                self.assertTrue(detect_page_top_continuation(blocks('b', *target.split('|')),
                                anchor=anchor, block_closed_non_formula=True)['should_trigger'])

    def test_run_does_not_attempt_blocked_stage2(self):
        leaf = HalfLeafContext('a', blocks('a', '桂枝汤', '水煎温服'))
        with patch('extract.two_stage_continuation.extract_candidates') as extract:
            result = run_two_stage_extraction(blocks('b', '治一切寒熱'), [leaf],
                     stage1_result=ValidationResult('success_empty'), block_closed_non_formula=True)
        self.assertFalse(result['stage2_attempted'])
        self.assertEqual(result['detection']['trigger_reason'], 'blocked_post_closure_non_formula')
        extract.assert_not_called()


if __name__ == '__main__':
    unittest.main()
