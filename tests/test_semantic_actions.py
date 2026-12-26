"""Auditable shortcuts and source-anchored corrections, with isolated SQLite books."""
import unittest
from unittest.mock import patch

from app import store, semantic_review as review
from app.schemas import Block, OCRResult
from app.semantic_source import SourceError
from app.semantic_publication import publication
from app.semantic_graph import current_graph
from tests import test_semantic_workflow as workflow
from tests.primary_fixtures import card, drug, object_


class SemanticActions(unittest.TestCase):
    def setUp(self):
        c = self.c = workflow.SemanticWorkflow()
        c.setUp()
        self.addCleanup(c.doCleanups)

    def example(self):
        c = self.c
        c.book = store.create_book("药味校正样例").book_id
        self.text = "雲散治風甲根一錢乙葉炒二分丙實三分月湯甲根五分"
        b = Block(page_id="edit", line_id="line", block_ref="edit:body", bbox=[10,10,80,107],
                  text=self.text, conf=.98, col_id=1, reading_order=0)
        store.save_ocr_page(OCRResult(page_id="edit", image_path=str(c.paths[0]), blocks=[b],
                            is_demo=False, width=90,height=120,engine="rapidocr"),book_id=c.book,page_no=1)
        c.doc = object_(card(drug("B1#1:甲根","B1:一錢"),drug("B1:丙實","B1:三分",2)),
                        card(drug("B1#2:甲根","B1:五分"),t="B1:月湯",fid="F2"))
        c.generate()

    def interval(self,text):
        a = self.text.index(text)
        return dict(page_id="edit",block_ref="edit:body",start=a,end=a+len(text),quote=text)

    def graph(self,**kwargs):
        return current_graph(self.c.book,**kwargs)["graph"]

    def test_field_and_formula_confirm_do_not_publish_by_default(self):
        c = self.c
        c.generate()
        cmd=c.command(c.d, "confirm_field")
        first=review.decide(c.book,cmd,c.operator)
        self.assertTrue(review.decide(c.book,cmd,c.operator)["reused"])
        self.assertEqual(first["revision"],6)
        self.assertFalse(publication(c.book)["triples"])
        self.assertTrue(c.model()["facts"][c.d]["semantic_verified"])
        self.assertFalse(c.query()["answered"])
        c.act(c.t, "confirm_formula")
        self.assertTrue(all(w["states"]["dose"]=="verified" for w in c.model()["tables"]["formulas"][0]["rows"]))
        self.assertFalse(publication(c.book)["triples"])
        c.act(c.t, "confirm_formula", also_publish=True)
        m = c.model()
        self.assertTrue(all(w["states"]["dose"]=="published" for w in m["tables"]["formulas"][0]["rows"]))
        self.assertTrue(c.query()["answered"])
        self.assertEqual(len(publication(c.book)["triples"]),7)

    def test_no_partial_confirmation_or_implicit_reactivation(self):
        c = self.c
        c.generate()
        with patch.object(review.Review,"validate_regions",side_effect=SourceError("拒绝")):
            with self.assertRaises(SourceError):
                c.act(c.t,"confirm_formula",also_publish=True)
        self.assertFalse(c.model()["audit"])
        c.act(c.d,"defer")
        with self.assertRaises(SourceError):
            c.act(c.d,"confirm_field",also_publish=True)
        c.act(c.t,"confirm_formula")
        self.assertEqual(c.model()["facts"][c.d]["decision"],"defer")
        self.assertFalse(c.model()["facts"][c.d]["semantic_verified"])
        self.assertFalse(publication(c.book)["triples"])
        with self.assertRaises(SourceError):
            c.act(c.d,"text")
        c.act(c.d,"restore")
        c.act(c.h,"delete_row")
        with self.assertRaises(SourceError):
            c.act(c.h,"text")
        with self.assertRaises(SourceError):
            c.act(c.d,"text")
        self.assertFalse(publication(c.book)["triples"])

    def test_add_correct_delete_restore_update_same_graph(self):
        self.example()
        c = self.c
        before=self.graph()
        c.act(c.t,"add_row",edit=self.interval("乙葉"),note="漏药")
        row=c.model()["tables"]["formulas"][0]["rows"][1]
        owner=row["fields"]["owner"]
        self.assertEqual(c.model()["facts"][owner]["value"],"乙葉")
        self.assertEqual(len(self.graph()["links"]),len(before["links"])+1)
        c.act(owner,"add_processing",edit=self.interval("炒"),note="补炮制")
        c.act(row["fields"]["dose"],"correct",edit=self.interval("二分"),note="补剂量")
        c.act(c.t,"add_attribute",label="主治",edit=self.interval("治風"),note="补属性")
        edited=self.graph()
        self.assertEqual(len(edited["links"]),len(before["links"])+4)
        self.assertEqual(edited["stats"]["relations"]["剂量"],4)
        self.assertFalse(publication(c.book)["triples"])
        c.act(row["fields"]["dose"],"confirm_field",also_publish=True)
        self.assertEqual(len(publication(c.book)["triples"]),2)
        c.act(owner,"delete_row",note="移除本味")
        smaller=self.graph()
        self.assertEqual(len(smaller["links"]),len(edited["links"])-3)
        self.assertFalse(any(e["occurrence_id"] == row["id"] for e in smaller["links"]))
        self.assertFalse(publication(c.book)["triples"])
        c.act(owner,"restore")
        self.assertEqual(len(self.graph()["links"]),len(edited["links"]))
        self.assertFalse(publication(c.book)["triples"])

    def test_cannot_add_outside_formula_over_other_text_or_with_forged_quote(self):
        self.example()
        c=self.c
        for edit in (self.interval("甲根"),self.interval("五分"), self.interval("月湯"),
                     dict(self.interval("乙葉"),quote="人參"),dict(self.interval("乙葉"),page_id="other")):
            with self.subTest(edit=edit), self.assertRaises(SourceError):
                c.act(c.t,"add_row",edit=edit,note="补药")
        self.assertFalse(c.model()["audit"])

    def test_aggregation_preserves_occurrences_and_raw_citations(self):
        self.example()
        c=self.c
        result=self.graph(mode="canonical")
        self.assertEqual(len([n for n in result["nodes"] if n["type"]=="药材"]),2)
        self.assertEqual(len({e["occurrence_id"] for e in result["links"] if e["relation"]=="剂量"}),3)
        c.act(c.h,"canonical",canonical="甲根甲",note="规范名")
        aggregated=self.graph(mode="canonical")
        self.assertEqual(len([n for n in aggregated["nodes"] if n["type"]=="药材"]),3)
        n=next(n for n in aggregated["nodes"] if n["label"]=="甲根甲")
        self.assertEqual(n["evidences"][0]["quote"],"甲根")
        self.assertEqual(c.model()["facts"][c.h]["value"],"甲根")
        self.assertFalse(any(n["label"]=="甲根甲" for n in self.graph()["nodes"]))
        c.act(c.h,"canonical",canonical="",note="清除")
        self.assertEqual(len(self.graph(mode="canonical")["nodes"]),len(result["nodes"]))

    def test_removing_a_row_closes_its_checks_until_restored(self):
        self.example()
        c = self.c
        c.act(c.t,"add_row",edit=self.interval("乙葉"),note="漏药")
        row=c.model()["tables"]["formulas"][0]["rows"][1]["fields"]
        key=row["owner"]
        c.act(key,"add_processing",edit=self.interval("炒"),note="补炮制")
        c.act(row["dose"],"correct",edit=self.interval("二分"),note="补剂量")
        from app.semantic_risks import _finalize
        ticket=dict(level="high",keys=[key,row["dose"],key.removesuffix("owner")+"processing"])
        c.act(key,"delete_row")
        _finalize(ticket,c.model()["facts"])
        self.assertEqual(ticket["bucket"],"resolved")
        c.act(key,"restore")
        _finalize(ticket,c.model()["facts"])
        self.assertEqual(ticket["bucket"],"high")

    def test_shared_group_is_not_automatically_resolved_when_one_member_is_removed(self):
        c=self.c
        c.generate()
        group=c.rows[1]["dose"]
        c.act(c.rows[1]["owner"],"delete_row")
        model=c.model()
        checks=[t for t in model["tickets"] if group in t["keys"]]
        self.assertEqual([t["bucket"] for t in checks],["high"])
        self.assertFalse(any(e["subject"]==group for e in self.graph()["links"]))

    def test_unlocated_owner_stays_an_issue_after_restoration(self):
        c=self.c
        c.doc=object_(card(drug(d="B1:五分半"),drug("B1:佚名",None,2)))
        c.generate()
        key=next(k for k,f in c.model()["facts"].items() if f["kind"]=="issue" and f["hint"]=="佚名")
        c.act(key,"reject")
        c.act(key,"restore")
        self.assertEqual(c.model()["facts"][key]["decision"],"pending")
        self.assertNotIn("佚名",{n["label"] for n in self.graph()["nodes"]})

    def test_replacing_removed_row_can_reuse_its_fields_but_not_its_approval(self):
        self.example()
        c=self.c
        original=c.rows[1]
        c.act(original["dose"],"confirm_field",also_publish=True)
        c.act(original["owner"],"delete_row")
        c.act(c.t,"add_row",edit=self.interval("丙實"),note="按原文重录")
        row=c.model()["tables"]["formulas"][0]["rows"][1]["fields"]
        c.act(row["dose"],"correct",edit=self.interval("三分"),note="重录剂量")
        with self.assertRaises(SourceError):
            c.act(original["owner"],"restore")
        self.assertFalse(publication(c.book)["triples"])
        c.act(row["owner"],"delete_row")
        c.act(original["owner"],"restore")
        self.assertFalse(publication(c.book)["triples"])
        self.assertEqual(self.graph()["stats"]["relations"]["剂量"],3)

    def test_restoring_a_row_does_not_reclaim_an_interval_now_in_use(self):
        self.example()
        c=self.c
        original=c.rows[1]
        c.act(original["owner"],"delete_row")
        c.act(c.t,"add_attribute",label="其他",edit=self.interval("三分"),note="已重分类")
        with self.assertRaises(SourceError):
            c.act(original["owner"],"restore")
        self.assertNotIn(original["owner"],[n["subject"] for n in self.graph()["nodes"]])
