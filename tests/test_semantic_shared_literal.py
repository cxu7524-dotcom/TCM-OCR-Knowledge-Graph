"""Recreate unresolved group citations with constructed OCR and local A6 replay."""
from __future__ import annotations

from copy import deepcopy
import unittest

from app.semantic_facts import catalog
from app.semantic_tables import build_tables
from extract.deepseek_primary import replay, workbench_view
from tests.primary_fixtures import card, drug, group, item, object_, pairs


def _fixture(*, cite="B1:各一錢", literal="各 一錢", marker="各", amount="一錢",
             middle="去蘆", ids=None, split=False, single=False):
    herbs = "前胡 細辛 當歸 白芍藥 人參 橘皮 桂心 麥門冬 黃耆 茯苓 甘草".split()
    processing = ["去蘆","去葉","去土","",middle,"去白","去皮","去心","蜜炙","去皮","炙"]
    text = "樂令建中湯治臟腑身體消瘦潮熱自汗將成癆瘵此藥大能退虛熱生血氣"
    rows = []
    for i,(name,prep) in enumerate(zip(herbs,processing),1):
        text += name + prep
        props = dict(p="B1:"+prep) if prep else {}
        rows.append(drug("B1:"+name,None if single else "@G1",i,**props))
    g = group([r["i"] for r in rows] if ids is None else ids,q=cite,m=marker,v=amount)
    if single:
        del g["i"]
    tail = " 半夏湯泡七次八分右作一服水"
    texts = [text+literal[:1],literal[1:]+tail] if split else [text+literal+tail]
    col = "B2:" if split else "B1:"
    rows.append(drug(col+"半夏",col+"八分",12,p=col+"湯泡七次"))
    document = object_(card(*rows,t="B1:樂令建中湯",g=[g]))
    return _project(texts,document,single)


def _project(texts,document,single=False):
    src = item(*texts,ocr=True)
    src["origins"] = {}
    for i,b in enumerate(src["blocks"]):
        b["segments"][0]["range"] = [0,len(b["text"])]
        b.update(reading_order=i,evidence_status="review")
        src["origins"][b["block_ref"]] = dict(
            page_id="scan",page_no=5,block_ref="col-"+str(i),start=6,side="right",
            line_id="line",content_version=7,image_version="sample",
            geometry=dict(precision="column",bbox=b["bbox"]))
    view = workbench_view(replay(src,pairs(src,document),stage="A6",single=single))
    return src,view


def _table(src,view,**options):
    facts,forms,tickets = catalog(src,view,**options)
    model = dict(facts=facts,formulas=forms,tickets=[dict(t,resolved=False) for t in tickets])
    table = build_tables(model,view)["formulas"][0]
    gid = view["formulas"][0]["rows"][0]["candidate_group_id"]
    return facts[gid],table["rows"],model


class LiteralRecovery(unittest.TestCase):
    def test_missed_quote_with_preparations_reuses_original_subject(self):
        src,view = _fixture()
        sealed = deepcopy(view)
        first = view["formulas"][0]["rows"][0]
        self.assertIn("group_quote_absent",first["field_reasons"]["members"])
        self.assertEqual(first["located_fields"]["shared"]["evidence"],[])
        g,rows,model = _table(src,view)
        self.assertEqual(view,sealed)
        self.assertEqual(g["id"],first["candidate_group_id"])
        self.assertEqual(g["value"],"一錢")
        self.assertFalse(g["blocked"] or g["text_verified"] or g["publish_approved"])
        self.assertTrue(g["trace"]["recovered"])
        self.assertEqual(g["members"],[r["id"] for r in rows[:11]])
        self.assertEqual([r["states"]["dose"] for r in rows],["scope"]*11+["located"])
        self.assertTrue(all(r["fields"]["dose"]==g["id"] for r in rows[:11]))
        self.assertEqual(model["facts"][rows[11]["fields"]["dose"]]["value"],"八分")
        ev, = g["evidence"]
        self.assertEqual(ev["quote"],"各 一錢")
        self.assertEqual(ev["start"],6+src["blocks"][0]["text"].index("各"))
        self.assertEqual(ev["page_no"],5)
        tickets = [t for t in model["tickets"] if g["id"] in t["keys"]]
        self.assertEqual(len(tickets),1)
        self.assertEqual(tickets[0]["evidence"],[ev])
        self.assertEqual(tickets[0]["count"],11)
        self.assertNotIn("共享引文缺失",tickets[0]["reasons"] + g["risks"])

    def test_literal_crosses_columns_and_preserves_original_whitespace(self):
        for gap in (""," ","　","\n"):
            with self.subTest(gap=gap):
                g,rows,_ = _table(*_fixture(split=True,literal="各"+gap+"一 錢"))
                self.assertEqual(g["value"],"一 錢")
                self.assertEqual([e["quote"] for e in g["evidence"]],["各",gap+"一 錢"])
                self.assertEqual([e["block_ref"] for e in g["evidence"]],["col-0","col-1"])
                self.assertEqual(rows[10]["states"]["dose"],"scope")
                self.assertEqual(rows[11]["states"]["dose"],"located")

    def test_local_amount_only_or_incorrect_column_reference(self):
        for cite in ("B1:一錢","B2:各一錢","B1.S2:各一錢"):
            with self.subTest(cite=cite):
                g,_,_ = _table(*_fixture(cite=cite))
                self.assertEqual([e["quote"] for e in g["evidence"]],["各 一錢"])
                self.assertFalse(g["blocked"])

    def test_model_omits_reverse_reference_in_single_declaration_schema(self):
        g,rows,_ = _table(*_fixture(single=True))
        self.assertFalse(g["blocked"])
        self.assertEqual(len(g["members"]),11)
        self.assertEqual(rows[0]["states"]["dose"],"scope")

    def test_preserve_prior_reviewed_subject(self):
        src,view = _fixture()
        gid = view["formulas"][0]["rows"][0]["candidate_group_id"]
        for kw in ({"protected":{gid}},{"preserve_groups":{gid}}):
            g,rows,_ = _table(src,view,**kw)
            self.assertTrue(g["blocked"])
            self.assertEqual(g["evidence"],[])
            self.assertNotIn("trace",g)
            self.assertEqual(rows[0]["states"]["dose"],"conflict")

    def test_previously_recovered_individual_keeps_its_evidence(self):
        doc = object_(card(drug(d="?"),drug("B1:乙葉","?",2),drug("B1:丙實","B1:八分",3)))
        for prep in ("去皮","去土"):
            src,view = _project(["雲散甲根"+prep+"一錢乙葉丙實各八分"],doc)
            key = view["formulas"][0]["rows"][0]["candidate_edges"]["dose"]
            facts,_,_ = catalog(src,view,preserve_groups={key})
            # 去皮 already bridged the dose in v1. 去土 only does so in v2.
            self.assertEqual(facts[key]["value"],"一錢" if prep=="去皮" else "")
            current,_,_ = catalog(src,view)
            self.assertEqual(current[key]["value"],"一錢")

    def test_do_not_override_members_missing_marker_or_independent_dose(self):
        for kw in (dict(literal="一錢"), dict(literal="共 一錢"), dict(marker=""),
                   dict(amount="二錢"), dict(literal="各 一錢各 一錢"), dict(literal="各 一錢□"),
                   dict(literal="以上三味各 一錢"), dict(middle="去蘆二分"),
                   dict(middle="去葉若寒加"), dict(middle="去□"),
                   dict(ids=[str(n) for n in reversed(range(1,12))])):
            with self.subTest(kw=kw):
                g,_,_ = _table(*_fixture(**kw))
                self.assertTrue(g["blocked"])
                self.assertNotIn("trace",g)

    def test_ocr_preparation_variant_keeps_the_original_glyph(self):
        doc = object_(card(drug(d="@G1",p="B1:蜜灸"),drug("B1:乙葉","@G1",2),
                           g=[group()]))
        src,view = _project(["雲散甲根蜜灸乙葉灸各 一錢"],doc)
        g,rows,m = _table(src,view)
        self.assertTrue(g["trace"]["recovered"])
        self.assertEqual([r["states"]["dose"] for r in rows],["scope","scope"])
        prep = m["facts"][rows[0]["fields"]["processing"]]
        self.assertEqual(prep["value"],"蜜灸")
        self.assertFalse(prep["text_verified"])

    def test_no_image_anchor_means_no_recovery(self):
        src,view = _fixture(split=True)
        src["origins"][src["blocks"][1]["block_ref"]]["image_version"] = ""
        g,_,_ = _table(src,view)
        self.assertTrue(g["blocked"])
        self.assertNotIn("trace",g)
