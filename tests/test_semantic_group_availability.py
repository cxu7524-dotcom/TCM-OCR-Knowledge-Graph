"""Real review actions on synthetic scan text, including unlocated group citations."""
import unittest
from fastapi import HTTPException
from app import store, semantic_review as review
from app.schemas import Block, OCRResult
from app.semantic_publication import publication
from app.semantic_source import SourceError
from tests import test_semantic_workflow as workflow
from tests.primary_fixtures import card, drug, group, object_
from tests.test_semantic_tables import projection


def formula(gap, *, cite="各半兩", amount="半兩", marker="各", middle="", split=False):
    text = "當歸地黃湯黃藥子"+middle+"槐子 "+gap+"生地黃白龍骨 茯苓去皮黃芩甘草各八分"
    lines = [text] if not split else [text[:text.index("半兩")+1],text[text.index("半兩")+1:]]
    n = len(lines)
    b = "B"+str(n)+":"
    more = [drug(b+h,"@G2",i) for i,h in enumerate(["生地黃","白龍骨","茯苓","黃芩","甘草"],3)]
    doc = object_(card(drug("B1:黃藥子","@G1",1), drug("B1:槐子","@G1",2),
        *more, t="B1:當歸地黃湯", g=[group("12","B1:"+cite,amount,marker),
        group("34567",b+"各八分","八分",i="G2")]))
    return lines,doc


class GroupAvailability(unittest.TestCase):
    def setUp(self):
        self.c = c = workflow.SemanticWorkflow()
        c.setUp()
        self.addCleanup(c.doCleanups)

    def load(self,gap="已上 半兩 各",**kw):
        c = self.c
        c.book = store.create_book("测试用共享剂量").book_id
        lines,c.doc = formula(gap,**kw)
        for i,text in enumerate(lines,1):
            pid = "scan-new-"+str(i)
            block = Block(page_id=pid,line_id="1",block_ref=pid+":a",bbox=[10,12,80,108],
                          text=text,conf=.94,reading_order=0,col_id=1)
            store.save_ocr_page(OCRResult(page_id=pid,image_path=str(c.paths[i-1]),blocks=[block],
                    is_demo=False,width=90,height=120,engine="rapidocr"),book_id=c.book,page_no=i)
        c.generate()
        return c.rows[0]["dose"],c.rows[2]["dose"]

    def test_postposed_marker_one_click_with_prior_title(self):
        c = self.c
        k,other = self.load()
        c.act(c.t,"text")
        old = c.model()["facts"][c.t]["text_review"]
        m = c.model()
        f = m["facts"][k]
        self.assertTrue(f["can_confirm_group"],f["confirm_blocked"])
        self.assertEqual([e["quote"] for e in f["evidence"]],["已上 半兩 各"])
        self.assertEqual(f["members"],[r["owner"].removesuffix("/owner") for r in c.rows[:2]])
        c.act(k,"confirm_group")
        saved = c.model()
        self.assertTrue(saved["facts"][k]["semantic_verified"])
        self.assertEqual(saved["facts"][c.t]["text_review"],old)
        self.assertFalse(saved["facts"][other]["text_verified"])
        self.assertEqual([r["states"]["dose"] for r in saved["tables"]["formulas"][0]["rows"]],
                         ["verified"]*2+["scope"]*5)
        self.assertFalse(publication(c.book)["triples"])
        self.assertTrue(all(t["resolved"] for t in saved["tickets"] if t["kind"]=="shared_dose" and k in t["keys"]))

    def test_split_amount_and_formula_batch(self):
        c = self.c
        k,other = self.load(split=True)
        f = c.model()["facts"][k]
        self.assertEqual([e["quote"] for e in f["evidence"]],["已上 半","兩 各"])
        self.assertTrue(f["can_confirm_group"])
        c.act(other,"confirm_formula_groups")
        self.assertTrue(all(c.model()["facts"][key]["semantic_verified"] for key in [k,other]))
        self.assertEqual(len(c.model()["audit"]),20)

    def test_declarations_have_literal_offsets_in_both_orders(self):
        for gap in ["半兩各","已上 半兩 各","己上 半兩 各","以上二味 半兩 各","以上 各 半兩",
                    "右二味各 半兩","已上 各 半 兩","以上二味，半兩， 各"]:
            with self.subTest(gap=gap):
                lines,doc = formula(gap)
                model,_ = projection(lines,doc,ocr=True)
                f = model["facts"][model["formulas"][0]["rows"][0]["fields"]["dose"]]
                self.assertFalse(f["blocked"],gap)
                self.assertEqual("".join(f["value"].split()),"半兩")
                quote = "".join(e["quote"] for e in f["evidence"])
                self.assertIn(quote,gap)
                self.assertIn("各",quote)
                self.assertEqual(len(f["members"]),2)

    def test_visual_confirmation_when_quote_unavailable_is_not_publishable(self):
        c = self.c
        k,other = self.load("已上 半兩 ")
        f=c.model()["facts"][k]
        self.assertTrue(f["can_confirm_group"])
        self.assertEqual(f["confirm_mode"],"image")
        self.assertFalse(f["evidence"])
        cmd = c.command(k,"confirm_group")
        self.assertFalse(review.decide(c.book,cmd,c.operator)["reused"])
        self.assertTrue(review.decide(c.book,cmd,c.operator)["reused"])
        m = c.model()
        g = m["facts"][k]
        self.assertTrue(g["image_review"])
        self.assertFalse(g["text_verified"] or g["publish_approved"] or g["evidence"])
        self.assertFalse(g["can_confirm_group"])
        self.assertTrue(all(m["facts"][key]["semantic_verified"] for key in g["dependencies"]))
        self.assertTrue(any(t["resolved"] for t in m["tickets"] if k in t["keys"] and t["kind"]=="shared_dose"))
        self.assertEqual([r["states"]["dose"] for r in m["tables"]["formulas"][0]["rows"]][:2],["image_checked"]*2)
        self.assertFalse(m["facts"][other]["text_verified"])
        self.assertFalse(publication(c.book)["triples"])
        for action in ("text","semantic","publish","confirm_group"):
            with self.assertRaises(SourceError):
                c.act(k,action)
        c.act(k,"reset_image")
        self.assertFalse(c.model()["facts"][k].get("image_review"))
        self.assertTrue(c.model()["facts"][k]["can_confirm_group"])

    def test_image_does_not_silently_join_another_group(self):
        c = self.c
        k,other = self.load("各□兩")
        c.act(other,"confirm_formula_groups")
        self.assertFalse(c.model()["facts"][k].get("image_review"))
        self.assertTrue(c.model()["facts"][k]["can_confirm_group"])
        c.act(k,"confirm_group")
        c.act(c.rows[1]["owner"],"reject")
        f = c.model()["facts"][k]
        self.assertFalse(f.get("image_review") or f["can_confirm_group"])

    def test_explicit_conflicts_are_reported_without_overwriting_anything(self):
        c = self.c
        for gap,kw in [("共半兩",{}),("已上 半兩 各二錢",{}),("三兩各",{}),
                       ("以上三味 半兩各",{}),("半兩各",{"middle":"一錢"}),
                       ("半兩各",{"middle":"若寒加"}),("半兩各",{"marker":"共"})]:
            with self.subTest(gap=gap,kw=kw):
                k,other = self.load(gap,**kw)
                g = c.model()["facts"][k]
                self.assertFalse(g["can_confirm_group"])
                self.assertTrue(g["confirm_blocked"])
                with self.assertRaises(SourceError):
                    c.act(k,"confirm_group")
                self.assertEqual(c.model()["audit"],[])

    def test_two_unlocated_declarations_without_group_numbers_do_not_merge(self):
        from copy import deepcopy
        from app.semantic_facts import catalog
        from extract.deepseek_primary import replay,workbench_view
        from tests.primary_fixtures import pairs
        lines,doc=formula("已上 半兩 各")
        lines[0]=lines[0].replace("各八分","各 八分")
        for r in doc["formulas"][0]["rows"]:
            del r["d"]
        for g in doc["formulas"][0]["g"]:
            del g["i"]
        from tests.primary_fixtures import item
        src=item(*lines,ocr=True)
        b=src["blocks"][0]
        b["segments"][0]["range"]=[0,len(b["text"])]
        src["origins"]={b["block_ref"]:dict(page_id="p",page_no=1,block_ref="col",line_id="a",
            start=0,side="right",content_version=1,image_version="test",geometry=dict(precision="column",bbox=b["bbox"]))}
        view=workbench_view(replay(src,pairs(src,doc),stage="A6",single=True))
        original=deepcopy(view)
        key,={r["candidate_group_id"] for r in view["formulas"][0]["rows"]}
        facts,forms,tickets=catalog(src,view)
        self.assertEqual(view,original)
        a,b=sorted((f for f in facts.values() if f["kind"]=="shared"),key=lambda f:f["group_number"])
        self.assertEqual((a["value"],len(a["members"]),b["value"],len(b["members"])),("半兩",2,"八分",5))
        self.assertNotEqual(a["id"],b["id"])
        self.assertFalse(a["blocked"] or b["blocked"])
        self.assertEqual([r["fields"]["dose"] for r in forms[0]["rows"]],[a["id"]]*2+[b["id"]]*5)
        self.assertEqual(sorted(t["count"] for t in tickets if t["kind"]=="shared_dose"),[2,5])
        old,_,_=catalog(src,view,reviewed_groups={key})
        self.assertTrue(old[key]["blocked"])

    def test_extended_marker_and_simplified_amount_keep_actual_spelling(self):
        for marker in ("已上","已上各","以上二味各","各"):
            with self.subTest(marker=marker):
                lines,doc=formula("已上 半兩 各",marker=marker,amount="半两")
                m,_=projection(lines,doc,ocr=True)
                g=m["facts"][m["formulas"][0]["rows"][0]["fields"]["dose"]]
                self.assertEqual(g["value"],"半兩")
                self.assertEqual(g["marker"],"各")
                self.assertFalse(g["blocked"])

    def test_image_still_requires_exact_members_and_current_version(self):
        c = self.c
        k,other = self.load("已上 半兩 ")
        for bad in [[],[c.rows[0]["owner"]],["invented","invented"]]:
            with self.assertRaises(SourceError):
                c.act(k,"confirm_group",members=bad)
        cmd=c.command(k,"confirm_group")
        c.act(c.t,"text")
        with self.assertRaises(HTTPException):
            review.decide(c.book,cmd,c.operator)
        self.assertEqual(len(c.model()["audit"]),1)
