# -*- coding: utf-8 -*-
import unittest
from unittest.mock import patch

from tests.test_subject_switch import mk_blocks
from extract.rules import candidate_triples_audited, extract_all
from extract.segment_composition import extract_composition


class TestExtractV2(unittest.TestCase):
    def test_indication_before_composition(self):
        blocks = mk_blocks(["三化湯", "治小水赤澀脉來沉滑有力者服之", "羌活 枳實 厚朴 各二錢", "大黃一錢", "水煎服"])
        triples, _ = candidate_triples_audited(blocks, is_demo=False)
        self.assertEqual({t.tail for t in triples if t.relation == "组成"}, {"羌活", "枳实", "厚朴", "大黄"})
        self.assertEqual({t.head for t in triples if t.relation == "剂量" and t.tail == "二钱"}, {"羌活", "枳实", "厚朴"})
        self.assertIn(("大黄", "一钱"), {(t.head, t.tail) for t in triples if t.relation == "剂量"})

    def test_ocr_preparation_and_discussion(self):
        blocks = mk_blocks(["人参败毒散", "人參 茯苓 羌活 獨活 柴胡 各一錢", "前胡 枳殼 桔梗 川芎 甘草 生薑 各二錢", "木捣碎温服", "論曰羌活湯主寒邪傷榮", "本方用人參茯苓"])
        triples, _ = candidate_triples_audited(blocks, is_demo=False)
        composition = [t for t in triples if t.head == "人参败毒散" and t.relation == "组成"]
        self.assertEqual({t.tail for t in composition}, {"人参", "茯苓", "羌活", "独活", "柴胡", "前胡", "枳壳", "桔梗", "川芎", "甘草", "生姜"})
        self.assertEqual(len(composition), 11)
        self.assertEqual(len([t for t in triples if t.relation == "组成"]), 11)
        self.assertEqual(len({t.head for t in triples if t.relation == "剂量"}), 11)
        self.assertFalse(any(t.head == "人参败毒散" and t.relation == "主治" and "寒邪" in t.tail for t in triples))

    def test_disjoint_rows_reparse_authoritative_segment(self):
        from extract.formula_rows import extract_formula_rows
        from extract.formula_segments import _Stream

        blocks = mk_blocks(["人参败毒散", "人参 茯苓 羌活 各一钱", "木捣碎温服", "论曰用人参茯苓"])
        stream = _Stream(blocks)
        calls = []

        def shifted_rows(page, candidates, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                candidates = [dict(c) for c in candidates]
                start = stream.norm.index('人参', stream.norm.index('论曰'))
                candidates[0]['composition'] = stream.source(start, len(stream.norm))
            return extract_formula_rows(page, candidates, **kwargs)

        with patch('extract.formula_rows.extract_formula_rows', side_effect=shifted_rows):
            triples, _ = candidate_triples_audited(blocks, is_demo=False)
        self.assertGreaterEqual(len(calls), 2)
        composition = [t for t in triples if t.relation == '组成']
        self.assertEqual({t.tail for t in composition}, {'人参', '茯苓', '羌活'})
        self.assertEqual({t.head for t in triples if t.relation == '剂量'}, {'人参', '茯苓', '羌活'})
        self.assertTrue(all(t.subject_evidence and t.relation_evidence for t in composition))

    def test_zhuji_is_not_indication(self):
        entities, triples = extract_all(mk_blocks(["桂枝湯", "調血之主劑水火"]), is_demo=False)
        self.assertFalse(any(e.type == "主治" for e in entities))
        self.assertFalse(any(t.relation == "主治" for t in triples))

    def test_entity_denoising_and_doses(self):
        entities, _ = extract_all(mk_blocks(["桂枝湯", "桂枝一兩二錢 甘草自一錢可以加至二錢", "水煎服", "芍藥", "加煉蜜二兩", "牛红肉三枚"]), is_demo=False)
        herbs = {e.name for e in entities if e.type == "药材"}
        doses = {e.name for e in entities if e.type == "剂量"}
        self.assertIn("芍药", herbs)
        self.assertFalse(herbs & {"煉蜜", "炼蜜", "牛红肉", "水煎"})
        self.assertTrue({"一两二钱", "自一钱可以加至二钱"} <= doses)

    def test_mentions_do_not_replace_formula(self):
        blocks = mk_blocks(["桂枝汤", "桂枝 甘草 各二钱", "水煎服",
                            "如服麻黄汤不效", "此方主治风寒表证"])
        triples, _ = candidate_triples_audited(blocks, is_demo=False)
        self.assertIn(("桂枝汤", "主治", "formula_scope"),
                      {(t.head, t.relation, t.subject_rule) for t in triples})

    def test_continuation_is_not_attached_to_next_title(self):
        blocks = mk_blocks(["甘草一钱桂枝二钱", "水煎服", "桂枝汤", "主治风寒表证"])
        triples, skipped = candidate_triples_audited(blocks, is_demo=False)
        self.assertFalse(any(t.line_id == "L01" and t.relation in ("组成", "剂量") for t in triples))
        self.assertTrue(any(s["line_id"] == "L01" for s in skipped))

    def test_shared_dose_and_preparation_boundary(self):
        blocks = mk_blocks(["三化汤", "羌活 枳实 厚朴", "川大黄各三钱 芒硝一钱半",
                            "引加生姜水煎", "故败毒散中用人参茯苓"])
        triples, _ = candidate_triples_audited(blocks, is_demo=False)
        self.assertEqual({t.tail for t in triples if t.relation == "组成"},
                         {"羌活", "枳实", "厚朴", "川大黄", "芒硝"})
        self.assertEqual({t.head for t in triples if t.relation == "剂量" and t.tail == "三钱"},
                         {"羌活", "枳实", "厚朴", "川大黄"})

    def test_provenance_and_demo(self):
        blocks = mk_blocks(["桂枝湯", "桂枝三錢甘草二錢", "水煎服"])
        entities, triples = extract_all(blocks, is_demo=False)
        by_line = {b.line_id: b for b in blocks}
        for item in entities + triples:
            self.assertEqual(item.validate(), [])
            self.assertEqual(item.quote, by_line[item.line_id].text)
        for t in triples:
            for ev in t.subject_evidence + t.relation_evidence:
                self.assertEqual(by_line[ev["line_id"]].text[ev["start"]:ev["end"]], ev["quote"])
        result = extract_composition(blocks, is_demo=True)
        self.assertTrue(all(t.is_demo for t in result["relations"]))

    def test_derivative_not_a_segment(self):
        for line in ("即前方加桂枝", "照原方加桂枝", "麻黄汤加桂枝"):
            self.assertEqual(extract_composition(mk_blocks(["桂枝汤", line, "甘草二钱"]))["segments"], [])

    def test_pending_dose_does_not_receive_later_shared_dose(self):
        from extract.formula_rows import extract_formula_rows

        for line, pending_herbs, shared_dose in (
            ("人参白术五錢甘草廣皮製半夏各一錢", {"人参", "白术", "甘草"}, "一钱"),
            ("羌活三錢防風黃芩各一錢半", {"羌活", "防风"}, "一钱半"),
        ):
            with self.subTest(line=line):
                def pending_rows(*args, **kwargs):
                    result = extract_formula_rows(*args, **kwargs)
                    for formula in result['formulas']:
                        for row in formula['rows']:
                            if row['herb']['value'] in ("白术", "羌活", "甘草", "防風"):
                                row['dose']['status'] = "待核"
                    return result

                blocks = mk_blocks(["人参败毒散", line, "水煎服"])
                with patch('extract.formula_rows.extract_formula_rows', side_effect=pending_rows):
                    triples, _ = candidate_triples_audited(blocks, is_demo=False)
                doses = {(t.head, t.tail) for t in triples if t.relation == "剂量"}
                self.assertFalse(any((herb, shared_dose) in doses for herb in pending_herbs))
                self.assertIn(shared_dose, {dose for _, dose in doses})

    def test_derivative_after_indication_is_not_composition(self):
        for line in ("卽桂枝汤加麦芽山楂各二钱", "即前方加麦芽山楂各二钱"):
            with self.subTest(line=line):
                blocks = mk_blocks(["桂枝汤", "治感寒伤食者效", line, "水煎服"])
                result = extract_composition(blocks)
                self.assertEqual(result["segments"], [])
                self.assertEqual(result["relations"], [])

    def test_multiline_composition_does_not_extend_into_discussion(self):
        blocks = mk_blocks(["人参败毒散", "人参 茯苓 羌活 独活 柴胡",
                            "前胡 枳壳 桔梗 川芎 甘草 薄荷", "共为细末",
                            "故败毒散中用人参茯苓", "此方主治风寒表证"])
        triples, _ = candidate_triples_audited(blocks, is_demo=False)
        composition = [t for t in triples if t.relation == "组成"]
        self.assertEqual(len(composition), 11)
        self.assertTrue(all(t.line_id in ("L02", "L03") for t in composition))
        self.assertTrue(any(t.head == "人参败毒散" and t.relation == "主治" for t in triples))

    def test_no_formula_nature_and_no_contra_self_reference(self):
        blocks = mk_blocks(["桂枝汤", "桂枝 甘草 各二钱", "水煎服",
                            "味甘平 归心经", "忌海藻菘菜"])
        triples, _ = candidate_triples_audited(blocks, is_demo=False)
        self.assertFalse(any(t.head == "桂枝汤" and t.relation in ("性味", "归经") for t in triples))
        self.assertFalse(any(t.head in ("海藻", "菘菜") and t.relation == "禁忌" for t in triples))


if __name__ == "__main__":
    unittest.main()
