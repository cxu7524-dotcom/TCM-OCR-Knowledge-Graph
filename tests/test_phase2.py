"""药材身份、原始证据及各生产出口的联合验证。"""

import unittest

from extract.herb_match import key, matches
from tests.test_phase1 import book, layout, page, run, verse
from ocr.normalize import normalize_text


class Matching(unittest.TestCase):
    def test_original_form_and_occurrence(self):
        text = normalize_text("梹榔一錢檳榔二錢蓽撥三錢")
        self.assertEqual(len(key(text)), len(text))
        self.assertEqual([p for p, _ in matches(text)], [0, 4, 8])
        (f,) = run("四物湯", "梹榔一錢檳榔二錢蓽撥三錢", "水煎服")["formulas"]
        self.assertEqual([r["herb"]["source"]["text"] for r in f["rows"]], ["梹榔", "檳榔", "蓽撥"])
        self.assertEqual(f["rows"][-1]["herb"]["match"]["canonical_candidate"], "荜茇")
        self.assertEqual(len({r["occurrence_id"] for r in f["rows"]}), 3)

    def test_entity_overlap_and_processing(self):
        r = run("四物湯", "白礬生用一分甘草二錢", "水煎服")
        self.assertFalse(any(e["name"] == "白礬生" for e in r["entities"]))
        first = r["formulas"][0]["rows"][0]
        self.assertEqual(first["herb"]["value"], "白礬")
        self.assertEqual(first["processing"]["value"], "生用")
        self.assertEqual(first["dose"]["value"], "一分")


class Lexicon(unittest.TestCase):
    def test_catalog_long_form(self):
        self.assertEqual(matches("曼陀罗子铁皮石斛"), [(0, "曼陀罗子"), (4, "铁皮石斛")])


class ScopedTerms(unittest.TestCase):
    def test_structure_first(self):
        for title, comp, names in [
            ("青金散", "銅綠砒各等分製", ["銅綠", "砒"]),
            ("四物湯", "人言一錢粉霜二錢", ["人言", "粉霜"]),
        ]:
            r = run(title, "治風寒", comp, "右研細每服一錢")
            self.assertEqual([row["herb"]["value"] for row in r["formulas"][0]["rows"]], names)
            self.assertCountEqual([t["tail"] for t in r["triples"] if t["relation"] == "组成"], names)

    def test_prose_and_title(self):
        self.assertEqual(matches("人言可畏砒"), [])
        self.assertEqual(matches("人言可畏", composition=True), [])
        r = run("銅綠散", "治患處人言可畏", "當歸一錢黃耆二錢", "水煎服")
        self.assertFalse(any(t["tail"] in ("人言", "銅綠") for t in r["triples"]))

    def test_no_dictionary_hit(self):
        (f,) = run("益氣散", "治風寒", "甲乙丙丁各等分", "右研細每服一錢")["formulas"]
        self.assertEqual(f["parse_status"], "配伍原文待解析")
        self.assertEqual(f["rows"], [])

    def test_addition(self):
        r = run("四物湯", "當歸一錢甘草二錢", "若痛加粉霜一分", "水煎服")
        self.assertTrue(any(t["tail"] == "粉霜" and t["relation"] == "组成" for t in r["triples"]))


class Unknown(unittest.TestCase):
    def test_ext_han_two_tracks(self):
        r = layout(
            "四物湯", "治風寒", [("large", "𠮷甲"), ("dual_right", "三"), ("dual_left", "錢")], "水煎服"
        )
        (item,) = [x for x in r["unresolved"] if x["kind"] == "未知药材"]
        self.assertEqual(item["source"]["text"], "𠮷甲")
        self.assertEqual(item["dose_candidate"]["text"], "三錢")
        self.assertEqual(item["entry_id"], r["formulas"][0]["entry_id"])
        self.assertFalse(any(t["relation"] in ("组成", "剂量") for t in r["triples"]))

    def test_unknown_material_after_preparation(self):
        r = layout("四物湯", "當歸一錢甘草二錢", "右研細", [("large", "𠮷甲"), ("single_track", "一錢")])
        self.assertFalse(any(x.get("kind") == "未知药材" for x in r["unresolved"]))

    def test_between_two_known(self):
        r = run("四物湯", "當歸一錢𠮷甲二錢甘草三錢", "水煎服")
        self.assertTrue(any(x.get("kind") == "未知药材" and x["quote"] == "𠮷甲" for x in r["unresolved"]))
        self.assertFalse(any("𠮷" in t["tail"] for t in r["triples"]))


class Boundary(unittest.TestCase):
    def test_specific_parts(self):
        for name in ["薄荷葉", "梔子仁", "當歸身", "當歸尾", "甘草梢", "歸身"]:
            (f,) = run("四物湯", name + "一錢甘草二錢", "水煎服")["formulas"]
            self.assertEqual(f["rows"][0]["herb"]["value"], name)
            self.assertEqual(f["rows"][0]["herb"]["match"]["part"], name[-1])

    def test_long_forms_and_parts(self):
        (f,) = run("四物湯", "當歸身一錢當歸尾二錢草龍膽一分川大黄二分", "水煎服")["formulas"]
        self.assertEqual([x["herb"]["value"] for x in f["rows"]], ["當歸身", "當歸尾", "草龍膽", "川大黄"])

    def test_no_arbitrary_part_or_color(self):
        self.assertEqual(matches("人参仁白术"), [(0, "人参"), (3, "白术")])
        self.assertEqual(matches("南甘草"), [(1, "甘草")])

    def test_direction_needs_slot(self):
        r = layout(
            "四物湯",
            [("large", "南滑石"), ("single_track", "一錢"), ("large", "甘草"), ("single_track", "二錢")],
            "水煎服",
        )
        herb = r["formulas"][0]["rows"][0]["herb"]
        self.assertEqual(herb["value"], "南滑石")
        self.assertFalse(herb["match"]["canonical_candidate"])
        self.assertEqual(matches("南滑石"), [(1, "滑石")])


class Processing(unittest.TestCase):
    def test_fields_and_offsets(self):
        for herb, proc, dose in [
            ("白礬", "生用", "一分"),
            ("白礬", "枯", "一分"),
            ("山甲", "炒末", "一錢"),
            ("滑石", "水飛", "二錢"),
            ("石膏", "煅", "三分"),
            ("石膏", "煆", "二錢"),
            ("鸎粟殻", "去筋膜蜜炒", "二錢"),
            ("當歸", "酒洗", "三錢"),
        ]:
            (f,) = run("四物湯", herb + proc + dose + "甘草二錢", "水煎服")["formulas"]
            row = f["rows"][0]
            for k, v in zip(["herb", "processing", "dose"], [herb, proc, dose]):
                self.assertEqual(row[k]["value"], v)
                self.assertEqual("".join(s["text"] for s in row[k]["source"]["sources"]), v)

    def test_tracks(self):
        for prev_proc in ["製", "炒"]:
            r = layout(
                "四物湯",
                [
                    ("large", "人參川附子"),
                    ("dual_right", "各二錢"),
                    ("dual_left", prev_proc),
                    ("large", "白朮"),
                    ("dual_right", "四錢黃土"),
                    ("dual_left", "拌炒"),
                ],
                "水煎服",
            )
            _, prev, last = r["formulas"][0]["rows"]
            self.assertEqual(prev["processing"]["value"], prev_proc)
            self.assertEqual(last["herb"]["value"], "白朮")
            self.assertEqual(last["processing"]["value"], "黃土拌炒")
            self.assertFalse(any(e["name"] in ("炒白术", "制白术") for e in r["entities"]))

    def test_explicit_prefix(self):
        r = layout(
            "四物湯",
            [("large", "人參"), ("single_track", "一錢"), ("large", "炒白朮"), ("single_track", "二錢")],
            "水煎服",
        )
        self.assertEqual(r["formulas"][0]["rows"][1]["herb"]["value"], "炒白朮")

    def test_ambiguous_prefix(self):
        r = run("四物湯", "人參一錢製白朮二錢", "水煎服")
        self.assertTrue(any(x.get("kind") == "炮制归属待核" for x in r["unresolved"]))

    def test_after_dose_across_columns(self):
        (f,) = run("四物湯", "滑石二錢黃土", "拌炒甘草一錢", "右研細每服一錢")["formulas"]
        proc = f["rows"][0]["processing"]
        self.assertEqual(proc["value"], "黃土拌炒")
        self.assertEqual(len(proc["source"]["sources"]), 2)
        self.assertIsNone(f["rows"][-1]["processing"])

    def test_after_dose_and_administration(self):
        (f,) = run("四物湯", "滑石二錢飛净甘草一錢", "右研細每服三錢")["formulas"]
        self.assertEqual(f["rows"][0]["processing"]["value"], "飛净")
        self.assertEqual(f["rows"][-1]["dose"]["value"], "一錢")


class LocalDose(unittest.TestCase):
    @staticmethod
    def series(next_word, next_dose, first="升麻", qty="四錢"):
        return layout(
            "四物湯",
            [
                ("large", first),
                ("single_track", qty),
                ("large", next_word),
                ("dual_right", next_dose[:-1]),
                ("dual_left", next_dose[-1]),
                ("large", "甘草"),
                ("single_track", "二錢"),
            ],
            "水煎服",
        )

    def test_independent_and_shared_unknown(self):
        for word, dose in [("𠮷甲", "一兩"), ("𠮷甲羌活", "各一兩")]:
            r = self.series(word, dose)
            rows = r["formulas"][0]["rows"]
            self.assertEqual(rows[0]["dose"]["value"], "四錢")
            self.assertEqual(rows[-1]["dose"]["value"], "二錢")
            (pending,) = [u for u in r["unresolved"] if u.get("kind") == "未知药材"]
            self.assertEqual(pending["quote"], "𠮷甲")
            self.assertEqual(pending["dose_candidate"]["text"], dose)
            self.assertFalse(any("𠮷" in t["head"] + t["tail"] for t in r["triples"]))

    def test_no_layout(self):
        r = run("四物湯", "升麻四錢𠮷甲羌活各一兩甘草二錢", "水煎服")
        self.assertEqual(r["formulas"][0]["rows"][0]["dose"]["status"], "待核")

    def test_remaining_fraction(self):
        for tail in ["半", "一分", "三厘"]:
            r = self.series(tail + "羌活", "各一兩")
            self.assertEqual(r["formulas"][0]["rows"][0]["dose"]["value"], "四錢" + tail)
        self.assertEqual(self.series("分羌活", "各一兩")["formulas"][0]["rows"][0]["dose"]["status"], "待核")

    def test_no_multi_herb_cut(self):
        r = self.series("𠮷甲羌活", "各一兩", "升麻當歸", "各四錢")
        self.assertTrue(all(row["dose"]["status"] == "待核" for row in r["formulas"][0]["rows"][:2]))

    def test_shared_across_columns(self):
        r = run("四物湯", "升麻羌活", "當歸各三", "錢甘草二錢", "水煎服")
        rows = r["formulas"][0]["rows"]
        self.assertEqual([row["dose"]["value"] for row in rows], ["三錢"] * 3 + ["二錢"])
        self.assertEqual(len(rows[0]["dose"]["source"]["sources"]), 2)

    def test_only_partial_unit(self):
        r = self.series("𠮷甲羌活", "各一兩", qty="四")
        self.assertEqual(r["formulas"][0]["rows"][0]["dose"]["status"], "待核")


class Consistency(unittest.TestCase):
    def test_negative_dose_and_indication(self):
        for clause in ["禁服人言一錢", "慎勿用砒一錢", "治人言一錢", "治誤服曼陀羅子中毒", "忌用砒一錢"]:
            r = run("四物湯", clause, "當歸一錢甘草二錢", "水煎服")
            self.assertEqual([x["herb"]["value"] for x in r["formulas"][0]["rows"]], ["當歸", "甘草"])
            self.assertEqual(sum(x["relation"] == "组成" for x in r["triples"]), 2)
        for clause in ["治誤服曼陀羅子中毒", "治誤服當歸尾中毒", "治誤服蓖麻子者"]:
            r = run("四物湯", clause, "水煎服")
            self.assertFalse(any(x["relation"] == "组成" for x in r["triples"]))

    def test_unassigned_processing_not_in_graph(self):
        r = run("四物湯", "人參一錢製白朮二錢", "水煎服")
        (p,) = [x for x in r["unresolved"] if x.get("kind") == "炮制归属待核"]
        self.assertEqual(p["source"]["text"], "製")
        self.assertFalse(any(x["head"] == "制白术" or x["tail"] == "制白术" for x in r["triples"]))
        self.assertTrue(all(row["processing"] is None for row in r["formulas"][0]["rows"]))

    def test_same_physical_dose_and_condition(self):
        r = run("四物湯", "當歸一錢甘草二錢", "若痛加白朮川芎各二錢打碎", "水煎服")
        add = [x for x in r["formulas"][0]["rows"] if x["role"] == "addition"]
        self.assertEqual(len(add), 2)
        for row in add:
            self.assertTrue(row["dose"]["shared"])
            self.assertEqual(row["dose"]["shared_evidence"]["text"], "各二錢")
        self.assertIsNone(add[0]["processing"])
        self.assertEqual(add[1]["processing"]["source"]["text"], "打碎")

    def test_distinct_repeated_amount(self):
        (f,) = run("四物湯", "當歸一錢甘草一錢", "若痛加甘草二錢", "水煎服")["formulas"]
        self.assertEqual(len({r["occurrence_id"] for r in f["rows"]}), 3)
        self.assertFalse(any(r["dose"]["shared"] for r in f["rows"]))
        self.assertEqual(f["rows"][-1]["condition"]["value"], "若痛")

    def test_alias_and_comment(self):
        r = run("四物湯", "一名人言散", "治風寒", "當歸一錢甘草二錢", "水煎服", "按曰人言一錢銅綠二分")
        self.assertFalse(
            any(t["tail"] in ("人言", "铜绿", "銅綠") and t["relation"] == "组成" for t in r["triples"])
        )

    def test_verse_is_not_a_list(self):
        r = layout(
            verse("四物湯", "四物湯中人言存", "配以銅綠粉霜勻"), "治風寒", "甘草一錢川芎二錢", "水煎服"
        )
        self.assertEqual([r["herb"]["value"] for r in r["formulas"][0]["rows"]], ["甘草", "川芎"])


class SingleHerb(unittest.TestCase):
    def test_single_processed_amount(self):
        (f,) = run("四物湯", "山甲炒末一錢", "水煎服")["formulas"]
        (row,) = f["rows"]
        self.assertEqual([row[k]["value"] for k in ("herb", "processing", "dose")], ["山甲", "炒末", "一錢"])

    def test_catalog_scope_and_alignment(self):
        from extract.herb_match import WORDS

        self.assertTrue(all(key(normalize_text(v["form"])) == k and v["source"] for k, v in WORDS.items()))
        for h in ["砒", "粉霜", "人言", "歸頭"]:
            self.assertFalse(matches(normalize_text(h)))
        (f,) = run("四物湯", "歸頭一錢人參二錢", "水煎服")["formulas"]
        x, y = f["rows"]
        self.assertEqual(x["herb"]["match"]["canonical_candidate"], "当归头")
        self.assertEqual(x["herb"]["source"]["text"], "歸頭")
        self.assertEqual(y["herb"]["source"]["sources"][0]["block_raw_range"], [4, 6])


class QualifiedTerm(unittest.TestCase):
    def test_qualified_word_preserves_source(self):
        f, = run("四物湯", "正梹榔二錢人參三錢", "水煎服")["formulas"]
        herb = f["rows"][0]["herb"]
        info = herb["match"]
        self.assertEqual(herb["source"]["text"], "正梹榔")
        self.assertEqual(info["modifier"], "正")
        self.assertEqual(info["form"], "梹榔")
        self.assertEqual(info["canonical_candidate"], "槟榔")
        self.assertTrue(info["source"].startswith("https://"))
