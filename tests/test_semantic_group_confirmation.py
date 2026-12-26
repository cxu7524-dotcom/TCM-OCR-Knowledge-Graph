"""End-to-end local group confirmation over isolated OCR fixtures."""
import unittest
from unittest.mock import patch
from fastapi import HTTPException

from app import semantic_review as review, store
from app.schemas import Block, OCRResult
from app.semantic_publication import publication
from app.semantic_routes import review as post_review
from app.semantic_source import SourceError
from tests import test_semantic_workflow as workflow
from tests.primary_fixtures import card, drug, group, object_


class ConfirmGroup(unittest.TestCase):
    def setUp(self):
        self.c = c = workflow.SemanticWorkflow()
        c.setUp()
        self.addCleanup(c.doCleanups)

    def two_groups(self):
        c = self.c
        c.book = store.create_book("两方三组隔离样例").book_id
        block = Block(page_id="test", line_id="1", block_ref="test:a", bbox=[10,12,80,108],
                      text="雲散甲根乙葉各一錢丙實丁枝各八分月湯戊果己花各五分",
                      conf=.94, reading_order=0, col_id=1)
        store.save_ocr_page(OCRResult(page_id="test", image_path=str(c.paths[0]), blocks=[block],
                            is_demo=False, width=90, height=120, engine="rapidocr"), book_id=c.book, page_no=1)
        c.doc = object_(card(drug(d="@G1"), drug("B1:乙葉","@G1",2), drug("B1:丙實","@G2",3),
                             drug("B1:丁枝","@G2",4), g=[group(), group("34","B1:各八分","八分",i="G2")]),
                        card(drug("B1:戊果","@G3",5),drug("B1:己花","@G3",6),t="B1:月湯",fid="F2",
                             g=[group("56","B1:各五分","五分",i="G3")]))
        c.generate()
        return c.rows[0]["dose"], c.rows[2]["dose"]

    def test_one_click_no_login_replays_and_only_covers_group(self):
        c = self.c
        c.generate()
        key = c.rows[1]["dose"]
        cmd = c.command(key, "confirm_group")
        result = post_review(c.book, cmd, workflow.request())
        self.assertFalse(result["reused"])
        self.assertTrue(post_review(c.book, cmd, workflow.request())["reused"])
        m = c.model()
        selected = {c.t, c.rows[1]["owner"], c.rows[2]["owner"], key}
        self.assertEqual({k for k,f in m["facts"].items() if f["semantic_verified"]},selected)
        self.assertEqual({k for k,f in m["facts"].items() if f["text_verified"]},selected)
        self.assertEqual(len(m["audit"]),2*len(selected))
        self.assertTrue(all(e["action"] in ("text","semantic") for e in m["audit"]))
        self.assertFalse(m["facts"][key]["can_confirm_group"])
        self.assertTrue(all(t["resolved"] for t in m["tickets"] if key in t["keys"] and t["kind"]=="shared_dose"))
        self.assertEqual([r["states"]["dose"] for r in m["tables"]["formulas"][0]["rows"]][1:],
                         ["verified","verified"])
        self.assertFalse(publication(c.book)["triples"])
        for k in (c.t,c.rows[1]["owner"],c.rows[2]["owner"],key):
            c.act(k,"publish")
        self.assertTrue(c.query("雲散中乙葉的剂量是多少？")["answered"])

    def test_partial_review_and_repeated_click(self):
        c = self.c
        c.generate()
        k = c.rows[1]["dose"]
        c.approve(c.t)
        c.act(c.rows[1]["owner"],"text")
        c.act(k,"text")
        before = c.model()
        c.act(k,"confirm_group")
        after = c.model()
        for name in (c.t, c.rows[1]["owner"], k):
            self.assertEqual(before["facts"][name]["text_review"],after["facts"][name]["text_review"])
        self.assertEqual(after["facts"][c.t]["approval"],before["facts"][c.t]["approval"])
        with self.assertRaises(SourceError):
            c.act(k,"confirm_group")
        self.assertEqual(c.model()["audit"],after["audit"])

    def test_all_groups_in_one_formula_without_crossing_title(self):
        c = self.c
        g1, g2 = self.two_groups()
        stale = c.command(g2, "confirm_group")
        c.act(g1,"confirm_formula_groups")
        m = c.model()
        self.assertEqual({k for k,f in m["facts"].items() if f["kind"]=="shared" and f["semantic_verified"]},
                         {g1,g2})
        self.assertTrue(all(not f["text_verified"] for f in m["facts"].values()
                            if f["formula_id"]==m["formulas"][1]["id"]))
        self.assertEqual(len(m["audit"]),14)
        with self.assertRaises(HTTPException) as exc:
            review.decide(c.book,stale,c.operator)
        self.assertEqual(exc.exception.status_code,409)

    def test_single_group_skips_other_group_and_honors_individual_decisions(self):
        c = self.c
        g1, g2 = self.two_groups()
        c.act(g1,"confirm_group")
        self.assertFalse(c.model()["facts"][g2]["text_verified"])
        c.act(c.rows[2]["owner"],"reject")
        self.assertFalse(c.model()["facts"][g2]["can_confirm_group"])
        with self.assertRaises(SourceError):
            c.act(g2,"confirm_group")
        self.assertFalse(c.model()["facts"][c.rows[3]["owner"]]["text_verified"])

    def test_all_or_nothing_bad_members_version_and_failed_region_check(self):
        c = self.c
        c.generate()
        key = c.rows[1]["dose"]
        for k, kw in [(c.h,{}), (key,{"members":[]}), (key,{"dependency_version":"stale"})]:
            with self.assertRaises(SourceError):
                c.act(k,"confirm_group",**kw)
        request = c.command(key,"confirm_group")
        with patch.object(review.Review, "validate_regions",side_effect=SourceError("测试取消")):
            with self.assertRaises(SourceError):
                review.decide(c.book,request,c.operator)
        self.assertEqual(c.model()["audit"],[])
        self.assertTrue(c.model()["facts"][key]["can_confirm_group"])
