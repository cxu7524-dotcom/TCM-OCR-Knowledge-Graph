"""Evidence, scope and dose regression tests for local half-leaf continuation."""
import unittest

from app.schemas import Block, source_hash_of
from extract.rule_continuation import extract_rule_continuation, rule_continuation_records
from extract.two_stage_continuation import HalfLeafContext
from ocr.normalize import normalize_text


def page(page_id, *lines):
    return [Block(page_id=page_id, line_id=f'L{i}', reading_order=i, bbox=[5, 10, 20, 40],
                  text=text, text_norm=normalize_text(text), conf=1.0, source_hash='src')
            for i, text in enumerate(lines)]


class ContinuationTest(unittest.TestCase):
    def setUp(self):
        self.leaf = HalfLeafContext('a', page('a', '烏藥順氣湯', '甘草三分', '水煎溫服'))
        self.additions = [
            '發熱無汗加葱白二寸', '遍身瘙癢加薄荷葉防風各一錢',
            '手足拘攣加石斛木香各一錢', '濕氣加白术蒼术正檳榔各一錢打碎',
            '足浮腫加木瓜五加皮各一錢半獨活一錢', '遍身疼痛加當歸桂枝乳香沒藥各八分',
        ]

    def test_conditions_span_only_their_own_group(self):
        blocks = page('b', *self.additions, '四物湯', '當歸五錢')
        es, ts, _ = extract_rule_continuation(blocks, [self.leaf])
        self.assertTrue(all(e.page_id == 'b' and not e.validate() for e in es + ts))
        self.assertEqual(len(ts), 30)
        amounts = {(t.subject_evidence[0]['quote'], t.qualifier): t.relation_evidence[0]['quote']
                   for t in ts if t.relation == '剂量'}
        self.assertEqual(len(amounts), 15)
        self.assertEqual(amounts['薄荷葉', '遍身瘙癢'], '一錢')
        self.assertEqual(amounts['葱白', '發熱無汗'], '二寸')
        self.assertEqual(amounts['木瓜', '足浮腫'], '一錢半')
        self.assertEqual(amounts['五加皮', '足浮腫'], '一錢半')
        self.assertEqual(amounts['獨活', '足浮腫'], '一錢')
        self.assertEqual(amounts['正檳榔', '濕氣'], '一錢')
        self.assertEqual(amounts['沒藥', '遍身疼痛'], '八分')
        self.assertEqual(amounts['當歸', '遍身疼痛'], '八分')
        by_ref = {b.block_ref: b for b in self.leaf.blocks + blocks}
        for t in ts:
            self.assertEqual(t.condition_evidence[0]['quote'], t.qualifier)
            if t.relation == '组成':
                self.assertEqual(t.subject_evidence[0]['page_id'], 'a')
            for ev in t.subject_evidence + t.relation_evidence + t.condition_evidence:
                b = by_ref[ev['block_ref']]
                self.assertEqual(ev['page_id'], b.page_id)
                self.assertEqual(ev['quote'], b.text[ev['start']:ev['end']])

    def test_fixed_derivation_uses_last_title_in_prior_leaf(self):
        prior = HalfLeafContext('a', page('a', '理中湯', '人參二錢', '水煎熱服', '附子理中湯'))
        target = page('b', '即前方加川附子製一錢半', '程氏曰陽之動始於溫', '人參一錢', '生脈飲')
        fs, hs, _ = rule_continuation_records(target, [prior])
        self.assertEqual(len(hs), 1)
        self.assertEqual((hs[0].raw_herb, hs[0].processing, hs[0].resolved_dose), ('川附子', '製', '一錢半'))
        self.assertEqual(fs[0].raw_formula_name, '附子理中湯')
        self.assertEqual(fs[0].entry_id, 'entry-' + source_hash_of('a', normalize_text('附子理中湯'), 'a:L3:0:5'))
        es, ts, _ = extract_rule_continuation(target, [prior])
        self.assertEqual({v.entry_id for v in es + ts}, {fs[0].entry_id})
        self.assertEqual({v.qualifier for v in ts}, {''})
        self.assertEqual(len(ts), 2)

    def test_shared_dose_on_next_line_and_no_transfer_after_independent_dose(self):
        prior = HalfLeafContext('a', page('a', '桂枝湯', '桂枝三兩'))
        target = page('b', '白芍', '甘草各二錢人參一錢', '水煎服每服三錢', '防風一錢')
        _, hs, _ = rule_continuation_records(target, [prior])
        self.assertEqual([(h.raw_herb, h.resolved_dose) for h in hs],
                         [('白芍', '二錢'), ('甘草', '二錢'), ('人參', '一錢')])
        self.assertEqual(hs[0].shared_dose_evidence.quote, '各二錢')
        self.assertEqual(hs[0].shared_group_id, hs[1].shared_group_id)
        self.assertEqual(hs[2].dose_mode, 'independent')

    def test_uncertain_amount_never_assigned(self):
        target = page('b', '若腹痛加甘草入分')
        _, ts, audit = extract_rule_continuation(target, [self.leaf])
        self.assertFalse(any(t.relation == '剂量' for t in ts))
        self.assertTrue(audit)

    def test_processing_is_not_part_of_the_next_condition(self):
        _, herbs, _ = rule_continuation_records(page('b', '若腹痛加甘草二錢打碎足浮腫加木瓜一錢'), [self.leaf])
        self.assertEqual([(h.condition, h.processing) for h in herbs], [('若腹痛', '打碎'), ('足浮腫', '')])

    def test_damaged_group_does_not_consume_next_condition(self):
        target = page('b', '若發熱加防風疑字各一錢', '若腹痛加甘草白芍各二錢')
        _, herbs, audit = rule_continuation_records(target, [self.leaf])
        self.assertTrue(audit)
        self.assertEqual([h.raw_herb for h in herbs if h.dose_evidence], ['甘草', '白芍'])

    def test_ocr_fragment_never_receives_next_columns_dose(self):
        leaf = HalfLeafContext('a', page('a', '甲乙散'))
        target = page('b', '白芷线', '甘草三錢木香一錢', '右為細末')
        _, herbs, issues = rule_continuation_records(target, [leaf])
        self.assertTrue(issues)
        self.assertIsNone(herbs[0].dose_evidence)
        self.assertEqual([h.resolved_dose for h in herbs[1:]], ['三錢', '一錢'])

    def test_no_gap_or_juan_jump(self):
        for previous in ([], [HalfLeafContext('a', self.leaf.blocks, has_gap_after=True)],
                         [HalfLeafContext('a', self.leaf.blocks, has_juan_boundary_after=True)],
                         [self.leaf, HalfLeafContext('missing', [])]):
            self.assertFalse(extract_rule_continuation(page('b', *self.additions), previous)[1])
        for line in ('卷之三', '麻黃湯', '又一方', '論曰當歸一錢', '不加甘草一錢',
                     '每服二錢', '引加生薑一錢', '服後不可加甘草一錢'):
            with self.subTest(line=line):
                self.assertFalse(extract_rule_continuation(page('b', line, *self.additions), [self.leaf])[1])
        self.assertFalse(extract_rule_continuation(page('b', '當歸二錢'), [self.leaf])[1])

    def test_new_condition_does_not_absorb_earlier_undosed_herb(self):
        target = page('b', '若頭痛加白芷', '若腹痛加甘草白芍各一錢')
        _, ts, _ = extract_rule_continuation(target, [self.leaf])
        self.assertEqual({t.head for t in ts if t.relation == '剂量'}, {'甘草', '白芍'})
        self.assertEqual({t.qualifier for t in ts if t.relation == '剂量'}, {'若腹痛'})
