"""Same transcription, alternative OCR block boundaries. No model or database."""
import unittest

from extract.formula_segments import extract_entry_scopes, extract_formula_candidates
from extract.formula_rows import extract_formula_rows
from extract.segment_composition import extract_composition
from tests.test_formula_rows import blocks, values


def tables(*texts):
    return [(f["name_field"]["value"], values(f)) for f in
            extract_formula_rows(blocks(*texts))["formulas"]]


class RuleTextBoundaries(unittest.TestCase):
    def test_indication_and_preparation_in_one_block(self):
        title = "十氣散"
        for cue in ("專治", "专治", "主治"):
            indication, herbs = cue + "十般膈氣漸成翻胃", "人參白朮各二錢"
            for parts in [(title, indication, herbs, "水煎服"),
                          (title + indication, herbs, "水煎服"),
                          (title + indication + herbs + "水煎服",),
                          (title[:2], title[2:] + indication + herbs + "水煎服")]:
                with self.subTest(parts=parts):
                    self.assertEqual(tables(*parts), [(title, [("人參", "二錢"), ("白朮", "二錢")])])

    def test_first_alias_and_middle_variant_are_not_lost(self):
        parts = ("烏藥順氣湯", "治風氣攻注", "正嫩烏藥二錢打碎廣皮一錢半麻黃",
                 "川芎殭蠶枳殼", "桔梗各一錢乾薑五分甘草三分", "引加生薑一錢紅棗肉二枚水煎溫服")
        expected = [("正嫩烏藥", "二錢"), ("廣皮", "一錢半"), ("麻黃", "一錢"), ("川芎", "一錢"),
                    ("殭蠶", "一錢"), ("枳殼", "一錢"), ("桔梗", "一錢"), ("乾薑", "五分"), ("甘草", "三分")]
        for layout in [parts, ("".join(parts),), ("烏藥順氣湯治風氣攻注正嫩", "烏藥" + parts[2][4:], *parts[3:])]:
            with self.subTest(layout=layout):
                self.assertEqual(tables(*layout), [(parts[0], expected)])
                triples = extract_composition(blocks(*layout))["relations"]
                self.assertEqual(["".join(s["quote"] for s in t.relation_evidence) for t in triples],
                                 [h for h, _ in expected])
                self.assertIn("枳壳", {t.tail for t in triples})

    def test_inline_headers_after_dose_and_closure(self):
        self.assertEqual(tables("遍身疼痛加當歸桂枝乳香沒藥各八分四物湯當歸五錢揀芍二錢半酒炒大熟地三錢川芎一錢半"),
                         [("四物湯", [("當歸", "五錢"), ("揀芍", "二錢半"), ("大熟地", "三錢"), ("川芎", "一錢半")])])
        text = "壯水制火特其一端耳理中湯治中氣不運人參白朮土炒干薑各二錢炙草一錢半水煎熱服附子理中湯"
        self.assertEqual(tables(text), [("理中湯", [("人參", "二錢"), ("白朮", "二錢"),
                                                ("干薑", "二錢"), ("炙草", "一錢半")])])
        self.assertEqual([s["text"] for s in extract_entry_scopes(blocks(text))["entries"]],
                         ["理中湯", "附子理中湯"])
        self.assertEqual([s["text"] for s in extract_entry_scopes(
            blocks("即前方加川附子製一錢半飲食培化矣生脈飲治熱傷元氣"))["entries"]], ["生脈飲"])

    def test_two_formulas_and_split_title_preserve_evidence(self):
        for sep in ("。", ""):
            page = blocks("桂枝湯桂枝三錢甘草一錢水煎服" + sep + "四物", "湯當歸二錢川芎一錢水煎服")
            out = extract_formula_candidates(page)
            self.assertEqual([c["name"]["text"] for c in out["candidates"]], ["桂枝湯", "四物湯"])
            result = extract_composition(page)["relations"]
            self.assertEqual([(t.head, t.tail) for t in result],
                             [("桂枝湯", "桂枝"), ("桂枝湯", "甘草"), ("四物湯", "当归"), ("四物湯", "川芎")])
            for t in result:
                self.assertEqual("".join(s["quote"] for s in t.subject_evidence), t.head)
                for s in t.subject_evidence + t.relation_evidence:
                    b = next(x for x in page if x.block_ref == s["block_ref"])
                    self.assertEqual(b.text[s["start"]:s["end"]], s["quote"])

    def test_references_and_preparations_do_not_start_formulas(self):
        for text in ("論曰桂枝湯治風寒宜用桂枝甘草各二錢", "去廣皮半夏名四君子湯治脾虛人參白术各一錢",
                     "宜用四物湯當歸川芎各一錢", "桂枝湯即前方加桂枝甘草各二錢",
                     "桂枝湯每服二錢入生薑甘草各一錢", "方見桂枝湯加人參白朮各一錢"):
            with self.subTest(text=text):
                self.assertEqual(tables(text), [])

    def test_shared_dose_stays_in_its_group(self):
        self.assertEqual(tables("四物湯", "川芎白芍俱一錢當歸甘草以上各二錢", "水煎服"),
                         [("四物湯", [("川芎", "一錢"), ("白芍", "一錢"), ("當歸", "二錢"), ("甘草", "二錢")])])
