"""Compiler 2 regression snippets. Never use a live model or application store here."""
from copy import deepcopy
import unittest

from app.semantic_jobs import materialize
from app.semantic_source import SourceError
from extract.deepseek_primary import replay, workbench_view
from extract.semantic_card.protocol import compact, fingerprint
from tests.primary_fixtures import card, drug, group, item, object_, pairs


def compile_view(src, replies, version="2.0"):
    return workbench_view(replay(src, replies, compiler_version=version))


class CompilerVersionTests(unittest.TestCase):
    def setUp(self):
        self.src = dict(item("雲散甲根一錢"), book_id="invented-book")
        self.replies = pairs(self.src, object_(card(drug())))

    def job(self, view, **kw):
        payload = dict(item=self.src, responses=self.replies, **kw)
        for k in ("review_digest", "source_version", "dependency_version"):
            payload[k] = view[k]
        return dict(book_id=self.src["book_id"], payload=compact(payload), digest=fingerprint(payload))

    def test_legacy_missing_version_keeps_both_digests_and_new_version_is_sealed(self):
        old = workbench_view(replay(self.src, self.replies))
        self.assertEqual(compile_view(self.src, self.replies, "1.0"), old)
        self.assertEqual(materialize(self.job(old))[1], old)
        new = compile_view(self.src, self.replies)
        self.assertEqual(new["compiler_version"], "2.0")
        self.assertEqual(old["source_version"], new["source_version"])
        for key in ("review_digest", "dependency_version"):
            self.assertNotEqual(old[key], new[key])
        self.assertEqual(new, materialize(self.job(new, compiler_version="2.0"))[1])
        self.assertEqual(new, compile_view(self.src, deepcopy(self.replies)))
        with self.assertRaises(SourceError):
            materialize(self.job(new))
        with self.assertRaises(SourceError):
            materialize(self.job(old, compiler_version="3.0"))
        document = replay(self.src, self.replies, compiler_version="2.0")
        document["compiler_version"] = "1.0"
        with self.assertRaises(ValueError):
            workbench_view(document)


class VerbatimWhitespaceTests(unittest.TestCase):
    def view(self, text, *rows, g=None, version="2.0"):
        src = item(text, ocr=True)
        doc = object_(card(*rows, g=g or []))
        return compile_view(src, pairs(src, doc), version)

    def test_reversible_linebreaks_and_raw_proof_without_changing_title_or_herb(self):
        raw = "雲散𠀀甲根湯泡七\r\n次一\n錢"
        row = drug(p="B1.S1:湯泡七次")
        view = self.view(raw, row)
        old = self.view(raw, row, version="1.0")
        self.assertIn("quote_absent", old["formulas"][0]["rows"][0]["field_reasons"]["processing"])
        entry = view["formulas"][0]["rows"][0]
        for key, value in (("processing","湯泡七\r\n次"), ("dose","一\n錢")):
            result = entry["located_fields"][key]
            self.assertEqual(result["value"], value)
            ev, = result["evidence"]
            self.assertEqual(ev["quote"], raw[ev["start"]:ev["end"]])
            self.assertEqual(result["match_method"], "layout_whitespace")
            self.assertNotIn("not_verbatim", entry["field_reasons"].get(key, []))
        self.assertEqual(len(self.view("雲散甲\n根一錢", drug())["unplaced"]), 1)

    def test_segment_and_window_boundaries_missing_glyphs_and_occurrence(self):
        from extract.semantic_card.layout import GroundingError, Layout
        src = item([("large","雲散各\n一錢各\t一錢"),("large","各#一錢")], "各 一錢")
        layout = Layout(src, compiler_version="2.0")
        def look(q):
            return layout.matches(q, visible=layout.bounds((0,1)), allow_space=True)
        found = look("B1.S1:各一錢")
        self.assertEqual(len(found),2)
        self.assertEqual(look("B1.S1#2:各一錢"),found[1:])
        for q in ("B1.S1#3:各一錢","B1.S2:各一錢","B2:各一錢","B1.S1:　", "B1.S1:各|B1.S2:一錢"):
            with self.subTest(q=q), self.assertRaises(GroundingError):
                look(q)
        for gap in ("，", "#", "?", "□", "炙", "\u200b"):
            r = self.view("雲散甲根一"+gap+"錢",drug())["formulas"][0]["rows"][0]
            self.assertFalse(r["located_fields"]["dose"]["evidence"])

    def test_prefix_and_full_amount_resolve_by_group_end_even_on_unverified_ocr(self):
        text = "雲散甲根乙葉各一\n錢半\n丙實丁枝炙各\n一錢"
        src = item(text,ocr=True)
        src["blocks"][0]["evidence_status"]="review"
        doc = object_(card(drug(d="@G1"),drug("B1:乙葉","@G1",2),
                           drug("B1:丙實","@G2",3),drug("B1:丁枝","@G2",4,p="B1:炙"),
                           g=[group(q="B1:各一錢半",v="一錢半"), group("34",i="G2")]))
        view = compile_view(src, pairs(src,doc))
        rows = view["formulas"][0]["rows"]
        proofs = [r["located_fields"]["shared"]["value"] for r in rows]
        self.assertEqual(proofs, ["各一\n錢半"]*2+["各\n一錢"]*2)
        self.assertIn("group_source_review",rows[-1]["field_reasons"]["members"])
        self.assertNotEqual(rows[0]["candidate_group_id"],rows[-1]["candidate_group_id"])
        self.assertTrue(all("ambiguous" not in r["field_reasons"].get("dose",[]) for r in rows))

    def test_publication_of_a_group_with_tabs_and_a_newline_in_value(self):
        from app import store
        from app.schemas import Block, OCRResult
        from app.semantic_publication import publication
        from tests.test_semantic_workflow import SemanticWorkflow
        case = SemanticWorkflow()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.book = store.create_book("换行共享范围").book_id
        text = "雲散甲根乙葉炒黄各\t一\n銭右作一服"
        block = Block(page_id="wrap",line_id="1",block_ref="wrap:a",bbox=[10,12,80,108],
                      text=text,conf=.94,reading_order=0,col_id=1)
        store.save_ocr_page(OCRResult(page_id="wrap",image_path=str(case.paths[0]),blocks=[block],
                            is_demo=False,width=90,height=120,engine="rapidocr"),book_id=case.book,page_no=1)
        case.doc = object_(card(drug(d="@G1"),drug("B1:乙葉","@G1",2,p="B1:炒黄"),
                                g=[group(q="B1:各一銭",v="一銭")]))
        case.generate()
        key = case.rows[0]["dose"]
        fact = case.model()["facts"][key]
        self.assertTrue(fact["can_confirm_group"],fact["confirm_blocked"])
        self.assertEqual(fact["evidence"][0]["quote"],"各\t一\n銭")
        case.act(key,"confirm_group")
        self.assertFalse(publication(case.book)["triples"])
        for k in (case.t,case.rows[0]["owner"],case.rows[1]["owner"],key):
            case.act(k,"publish")
        self.assertTrue(case.model()["facts"][key]["publish_approved"])
        self.assertTrue(publication(case.book)["triples"])


class DoseGuardTests(unittest.TestCase):
    def check_group(self, raw, value, marker="各", middle="", *, cite=None):
        from app.semantic_facts import catalog
        src = item("雲散甲根"+middle+"乙葉"+raw+"右作一服", ocr=True)
        b = src["blocks"][0]
        b["reading_order"] = 0
        b["segments"][0]["range"] = [0,len(b["text"])]
        src["origins"] = {b["block_ref"]: dict(page_id="scan",page_no=1,block_ref="line",
            start=0,side="right",line_id="line",content_version=1,image_version="image",
            geometry=dict(precision="column",bbox=b["bbox"]))}
        doc = object_(card(drug(d="@G1"), drug("B1:乙葉","@G1",2),
                           g=[group(q="B1:"+(cite or marker+value),m=marker,v=value)]))
        view = compile_view(src,pairs(src,doc))
        facts,forms,_ = catalog(src,view)
        return facts[forms[0]["rows"][0]["fields"]["dose"]]

    def test_unit_without_silent_glyph_correction_and_hard_conflicts(self):
        from app.semantic_facts import dose_parts
        self.assertEqual(dose_parts("一\n銭半",compiler_version="2.0"),
                         dict(dose="一\n銭半",amount="一",unit="銭",fraction="半"))
        self.assertEqual(dose_parts("一銭",compiler_version="1.0")["unit"],"")
        clean = self.check_group("巳上各\n一銭","一銭",cite="巳上各一銭")
        self.assertFalse(clean["blocked"] or clean.get("image_only"))
        self.assertEqual(clean["evidence"][0]["quote"],"巳上各\n一銭")
        corrected = self.check_group("名半\n銭","半銭","名")
        self.assertEqual((corrected["ocr_marker"],corrected["marker"]),("名","各"))
        self.assertEqual(corrected["evidence"][0]["quote"],"名半\n銭")
        self.assertFalse(corrected["blocked"] or corrected["text_verified"])
        for case in [("名一銭二分","一銭","名"),("各一\n銭半","一銭"),("各一銭二分","一銭"),
                     ("各一銭","一銭","各","去\n醋\n#"),("各一銭","一銭","各","半銭"),
                     ("共一銭","一銭","共"),("各一銭","一銭","各","若寒加")]:
            with self.subTest(case=case):
                group_fact = self.check_group(*case)
                self.assertTrue(group_fact["blocked"])
                self.assertFalse(group_fact.get("image_only"))

    def test_full_quote_must_not_validate_only_a_prefix_of_the_amount(self):
        for marker in ("各","俱","均"):
            for tail in ("半","二分"):
                with self.subTest(marker=marker, tail=tail):
                    raw = marker+"一\n銭"+tail
                    fact = self.check_group(raw,"一銭",marker,cite=raw.replace("\n",""))
                    self.assertTrue(fact["blocked"])
                    self.assertFalse(fact.get("image_only"))


class RoleBoundaryTests(unittest.TestCase):
    def risks(self, text, rows, attrs=(), version="2.0"):
        src = item(text)
        doc = object_(card(*rows, a=list(attrs)))
        entries = compile_view(src, pairs(src,doc), version)["formulas"][0]["rows"]
        return {r["candidate"]["h"]:r["field_reasons"].get("role",[]) for r in entries}

    def test_prior_indication_and_preparation_do_not_form_an_operation(self):
        text = "雲散治咳嗽有血黄蓍蜜炙鼈甲\n去\n醋\n#桑白皮半夏\n湯泡\n七次"
        rows = [drug("B1:黄蓍","?",p="B1:蜜炙"),drug("B1:鼈甲","?",2,p="B1:去醋"),
                drug("B1:桑白皮","?",3),drug("B1:半夏","?",4,p="B1:湯泡七次")]
        attrs = [dict(k="主治",q="B1:治咳嗽有血")]
        self.assertTrue(self.risks(text,rows,attrs,"1.0")["B1:桑白皮"])
        self.assertFalse(any(self.risks(text,rows,attrs).values()))
        self.assertFalse(any(self.risks("雲散有血去皮甲根",[drug(d="?")]).values()))

    def test_conditional_chain_until_dose_or_sentence_regardless_of_model_order(self):
        rows = [drug("B1:乙葉","?",2),drug("B1:甲根","?",1),drug("B1:丙實","?",3)]
        for sep in ("。", "二銭", "一\n錢"):
            with self.subTest(sep=sep):
                marks = self.risks("雲散若口渴加甲根乙葉"+sep+"丙實",rows)
                self.assertTrue(marks["B1:甲根"] and marks["B1:乙葉"])
                self.assertFalse(marks["B1:丙實"])
        rows[1].update(c="B1:虗極",op="加")
        self.assertTrue(self.risks("雲散虗極加甲根乙葉。丙實",rows)["B1:乙葉"])

    def test_after_administration_additions_are_never_base_ingredients(self):
        text = "雲散右作一服水三鍾食後服如\n嗽加阿膠虗極胷滿加木香濕紙褁煨加沉香亦可如不\n思飲食加扁豆"
        rows = [drug("B1:"+name,"-",i,op="加") for i,name in enumerate(("阿膠","木香","沉香","扁豆"),1)]
        self.assertTrue(all(self.risks(text,rows).values()))
        self.assertTrue(self.risks("雲散有熱去甲根",[drug(d="?")])["B1:甲根"])


class ExistingProbeBankV2(unittest.TestCase):
    """The legacy public suite still exercises the default, version 1.0."""
    def test_frozen_synthetic_injections_and_controls_on_modern_path(self):
        from tests.primary_fixtures import cases, controls
        from tests.test_deepseek_primary import rows, edges
        injections, originals = list(cases()), list(controls())
        self.assertEqual((len(injections), len(originals)), (30,30))
        for probe in injections + originals:
            with self.subTest(probe=probe["id"]):
                src = probe["item"]
                out = replay(src, pairs(src,probe["reply"]), compiler_version="2.0")
                found = rows(out)
                if probe in originals:
                    self.assertEqual(found[0]["dose"]["value"],probe["accept"])
                    for label in ("组成","剂量"):
                        self.assertEqual(len(edges(out,label)),len(found))
                    continue
                hit = next((r for r in found if r["raw_index"] == probe["focus"]),{})
                if probe["id"] == "S24":
                    self.assertTrue(out["image_review_required"])
                    self.assertEqual(hit["dose"]["value"],"一錢")
                elif probe["expected"] == "correct":
                    self.assertEqual(hit[probe["field"]]["value"],probe["accept"])
                else:
                    self.assertNotEqual(hit.get("field_states",{}).get(probe["field"]),"confirmed")
