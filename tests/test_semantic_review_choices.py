"""Review priorities never decide what a user is allowed to inspect or acknowledge."""
from __future__ import annotations

import unittest

from app import store
from app.schemas import Block, OCRResult
from app.semantic_graph import current_graph
from app.semantic_publication import publication
from app.semantic_source import SourceError
from tests import test_semantic_workflow as workflow
from tests.primary_fixtures import card, drug, group, object_


class ReviewChoices(unittest.TestCase):
    def setUp(self):
        self.c = workflow.SemanticWorkflow()
        self.c.setUp()
        self.addCleanup(self.c.doCleanups)

    def load(self, lines, doc):
        c = self.c
        c.book = store.create_book("跨页共享剂量").book_id
        for i, text in enumerate(lines, 1):
            pid = "test-scope-" + str(i)
            block = Block(page_id=pid, line_id="line", block_ref=pid+":a", text=text,
                          bbox=[10, 12, 80, 105], conf=.98, col_id=1, reading_order=0)
            store.save_ocr_page(OCRResult(page_id=pid, image_path=str(c.paths[i-1]), blocks=[block],
                                is_demo=False, width=90, height=120, engine="rapidocr"),
                                book_id=c.book, page_no=i)
        c.doc = object_(doc)
        c.generate()
        return c.model()

    def test_complete_two_trailing_groups_across_scan_boundary(self):
        first = ["人參", "北五味子", "杏仁", "防風"]
        a = ["羗活", "欵冬花", "桑白皮"]
        b = ["明阿膠", "茈胡", "白茯苓", "黄蓍", "紫菀茸", "當歸", "川芎", "半夏", "貝母"]
        last = ["枳殻", "秦艽", "桔梗", "甘草"]
        rows = []
        for i, name in enumerate(first+a+b+last, 1):
            dose = "@G1" if name in a else "@G2" if name in last else "-"
            rows.append(drug(("B1:" if i <= 4 else "B2:")+name, dose, i))
        rows.append(drug("B2:鼈甲", "B2:一錢", 21))
        doc = card(*rows, g=[group("567", q="B2:桑白皮炒各半錢", v="半錢"),
            group(["17","18","19","20"], i="G2", q="B2:甘草𬉹各八分", v="八分")])
        m = self.load(["雲散人參北五味子杏仁去皮\n尖防風",
                       "羗活欵冬花桑白皮炒各半錢明阿膠炒茈胡白茯苓黄蓍蜜𬉹紫菀茸當歸川芎半夏製貝母去心"
                       "枳殻麩炒秦艽洗桔梗甘草𬉹各八分鼈甲一錢"], doc)
        c = self.c
        for start, end, value in [(0,7,"半錢"), (7,20,"八分")]:
            key = c.rows[end-1]["dose"]
            f = m["facts"][key]
            self.assertEqual(len(f["members"]), end-start)
            self.assertEqual([row["dose"] for row in c.rows[start:end]], [key]*(end-start))
            self.assertEqual("".join(e["quote"] for e in f["evidence"]), "各"+value)
            self.assertTrue(f["can_confirm_group"] and f["trace"]["inferred"])
            self.assertFalse(f["semantic_verified"])
        self.assertEqual(m["facts"][c.rows[-1]["dose"]]["value"], "一錢")
        graph = current_graph(c.book)["graph"]
        self.assertEqual(graph["stats"]["relations"]["剂量"], 21)
        self.assertEqual(graph["stats"]["states"]["shared_candidate"], 20)
        c.act(c.rows[0]["dose"], "confirm_group")
        self.assertEqual(current_graph(c.book)["graph"]["stats"]["states"]["shared_candidate"], 13)
        self.assertFalse(publication(c.book)["formulas"])

    def test_misread_each_across_columns_keeps_original_and_reversible_scope(self):
        names = "阿膠 生地黄 卷栢葉 大薊根 五味子 雞蘇葉 山藥 栢子仁 麥門冬 人參 防風".split()
        rows = [drug(("B1:" if i<=4 else "B2:")+name,
                     "@G1" if 5<=i<=7 else "@G2" if i>=9 else "-",i)
                for i,name in enumerate(names,1)]
        doc = card(*rows,g=[group("567",q="B2:山藥名一兩",m="名",v="一兩"),
                            group(["9","10","11"],i="G2",q="B2:防風各半兩",v="半兩")])
        m = self.load(["雲散阿膠蛤粉炒生地黄洗卷栢葉大薊根",
                       "五味子雞蘇葉山藥\n名一\n兩\n栢子仁炒另研麥門冬去心人參防風各半兩"],doc)
        c = self.c
        key, other = c.rows[0]["dose"], c.rows[-1]["dose"]
        self.assertEqual([r["dose"] for r in c.rows], [key]*7+[other]*4)
        f = m["facts"][key]
        self.assertEqual((f["ocr_marker"], f["marker"], f["value"]), ("名","各","一兩"))
        self.assertEqual(f["original"], "名一\n兩")
        self.assertEqual(f["trace"]["declared_count"],3)
        self.assertTrue(f["can_confirm_group"], f["confirm_blocked"])
        self.assertNotIn(key, m["tables"]["formulas"][0]["confirmable"])
        t, = [t for t in m["tickets"] if key in t["keys"]]
        self.assertEqual((t["bucket"], t["count"]), ("high",7))
        self.assertIn("ocr_dose_marker", t["codes"])
        self.assertFalse(m["facts"][other].get("ocr_marker"))
        def edges():
            return [e for e in current_graph(c.book)["graph"]["links"] if e["relation"]=="剂量"]
        self.assertEqual([(e["marker"], e["quote"], e["state"]) for e in edges()[:7]],
                         [("各","名一\n兩","shared_candidate")]*7)
        with self.assertRaises(SourceError):
            c.act(key,"reject",members=f["members"][1:])
        with self.assertRaises(SourceError):
            c.act(key,"confirm_formula_groups")
        c.act(other,"confirm_formula_groups")
        self.assertFalse(c.model()["facts"][key]["semantic_verified"])
        c.act(key,"reject")
        after = c.model()
        self.assertEqual(after["facts"][key]["marker"], "名")
        self.assertEqual([r["states"]["dose"] for r in after["tables"]["formulas"][0]["rows"]],
                         ["unresolved"]*7+["verified"]*4)
        self.assertEqual([e["subject"] for e in edges()], [other]*4)
        self.assertEqual(next(x for x in after["tickets"] if x["id"]==t["id"])["bucket"],"resolved")
        c.act(key,"restore")
        restored = c.model()
        self.assertEqual(restored["facts"][key]["marker"],"各")
        self.assertEqual(next(x for x in restored["tickets"] if x["id"]==t["id"])["bucket"],"high")
        self.assertEqual(len(edges()),11)
        c.act(key,"confirm_group")
        checked = c.model()
        self.assertTrue(checked["facts"][key]["semantic_verified"])
        self.assertEqual(checked["facts"][key]["original"],"名一\n兩")
        self.assertFalse(publication(c.book)["formulas"])
        self.assertTrue(all(e["state"]=="verified" for e in edges()))
        c.act(key,"reject")
        self.assertEqual([e["subject"] for e in edges()], [other]*4)
        self.assertFalse(c.model()["facts"][key]["text_verified"])

    def test_ocr_each_is_local_to_the_marker_and_respects_quantity_boundaries(self):
        doc = card(drug(d="B1:一錢"),drug("B1:乙葉","?",2),drug("B1:丙實","?",3))
        m = self.load(["雲散甲根一錢乙葉丙實以上二味名 半\n兩右作一服"], doc)
        first,second,last = self.c.rows
        self.assertNotEqual(first["dose"], last["dose"])
        self.assertEqual(second["dose"], last["dose"])
        f = m["facts"][last["dose"]]
        self.assertTrue(f["trace"]["fixed"])
        self.assertEqual(f["value"],"半兩")
        self.assertEqual(f["evidence"][0]["quote"],"以上二味名 半\n兩")
        for tail in ("一名一錢散", "別名一錢", "右作一服每服名一錢", "名半", "名□錢",
                     "名一錢□", "名一錢二□", "名一錢二兩□", "名一錢共二錢"):
            with self.subTest(tail=tail):
                m = self.load(["雲散甲根一錢乙葉丙實"+tail], doc)
                self.assertFalse(any(f.get("ocr_marker") for f in m["facts"].values()))

    def test_ming_when_only_one_herb_is_anchored_never_assigns_a_scalar(self):
        m = self.load(["雲散甲根名八分"], card(drug(d="B1:八分")))
        c, k = self.c, self.c.d
        self.assertEqual(m["facts"][k]["marker"], "各")
        t, = [t for t in m["tickets"] if k in t["keys"]]
        self.assertEqual(t["bucket"], "high")
        self.assertTrue(m["facts"][k]["blocked"])
        self.assertFalse([e for e in current_graph(c.book)["graph"]["links"] if e["subject"]==k])
        c.act(k,"confirm_review",ticket_id=t["id"])
        self.assertFalse(c.model()["facts"][k]["semantic_verified"])
        c.act(k,"reject")
        self.assertEqual(c.model()["facts"][k]["marker"],"名")
        c.act(k,"restore")
        self.assertEqual(c.model()["facts"][k]["risk_level"],"high")

    def test_ming_does_not_replace_a_previously_reviewed_dose(self):
        from app.semantic_facts import catalog
        src,view = self.fixture("雲散甲根乙葉名一錢",card(
            drug(d="@G1"), drug("B1:乙葉","@G1",2), g=[group(q="B1:名一錢",m="名")]))
        key = view["formulas"][0]["rows"][0]["candidate_group_id"]
        facts,_,_ = catalog(src,view,prior_reviews={key})
        self.assertNotIn("ocr_marker",facts[key])
        self.assertEqual(facts[key]["marker"],"名")

    def test_each_reading_keeps_raw_approval_and_does_not_affect_the_same_text_elsewhere(self):
        m = self.load(["雲散甲根乙葉名八分丙花丁實名八分"],card(drug(d="-"),
            drug("B1:乙葉","-",2),drug("B1:丙花","-",3),drug("B1:丁實","-",4)))
        c = self.c
        first,second = c.rows[0]["dose"],c.rows[-1]["dose"]
        self.assertNotEqual(first,second)
        self.assertEqual([t["count"] for t in m["tickets"] if t["bucket"]=="high"],[2,2])
        c.act(first,"confirm_group")
        for key in (c.t,c.rows[0]["owner"],c.rows[1]["owner"],first):
            c.act(key,"publish")
        published = publication(c.book)["formulas"][0]["rows"][0]["dose"]
        self.assertEqual((published["ocr_marker"],published["marker"]),("名","各"))
        self.assertEqual(published["evidence"][0]["quote"],"名八分")
        c.act(first,"reject")
        self.assertTrue(all("dose" not in row for row in publication(c.book)["formulas"][0]["rows"]))
        self.assertEqual(c.model()["facts"][second]["marker"],"各")
        self.assertEqual(c.model()["facts"][second]["risk_level"],"high")
        c.act(first,"restore")
        self.assertFalse(c.model()["facts"][first]["publish_approved"])

    def test_damage_between_anchored_members_needs_no_collation(self):
        m = self.load(["雲散甲根去醋#乙葉丙實巳上各一銭"], card(
            drug(d="@G1"), drug("B1:乙葉","@G1",2), drug("B1:丙實","@G1",3),
            g=[group("123",q="B1:巳上各一銭",v="一銭")]))
        c = self.c
        key = c.rows[0]["dose"]
        f = m["facts"][key]
        self.assertEqual(f["risk_level"],"high")
        self.assertTrue(f["can_confirm_group"], f.get("confirm_blocked"))
        self.assertEqual(len(current_graph(c.book)["graph"]["held"]), 1)
        with self.assertRaises(SourceError):
            c.act(key,"confirm_group",members=f["members"][:-1])
        c.act(key,"confirm_group")
        after = c.model()
        self.assertTrue(after["facts"][key]["semantic_verified"])
        self.assertTrue(all(t["resolved"] for t in after["tickets"] if key in t["keys"]))
        graph = current_graph(c.book)["graph"]
        self.assertEqual([e["state"] for e in graph["links"] if e["target"]==key],["verified"]*3)
        self.assertFalse(publication(c.book)["formulas"])
        c.act(c.rows[0]["owner"],"reject")
        self.assertFalse(c.model()["facts"][key]["semantic_verified"])
        self.assertFalse([e for e in current_graph(c.book)["graph"]["links"] if e["target"]==key])

    def test_conflict_is_directly_confirmable_without_approving_a_false_claim(self):
        m = self.load(["雲散甲根一錢乙葉各八分"], card(drug(d="@G1"), drug("B1:乙葉","@G1",2),
                      g=[group(q="B1:各八分", v="八分")]))
        c = self.c
        key = c.rows[0]["dose"]
        t = next(t for t in m["tickets"] if key in t["keys"])
        self.assertEqual(t["bucket"], "high")
        self.assertFalse(m["facts"][key]["can_confirm_group"])
        with self.assertRaises(SourceError):
            c.act(key,"confirm_review",ticket_id=t["id"],also_publish=True)
        with self.assertRaises(SourceError):
            c.act(c.t,"confirm_review",ticket_id=t["id"])
        cmd=c.command(key,"confirm_review",ticket_id=t["id"])
        from app.semantic_review import decide
        result=decide(c.book,cmd,c.operator)
        self.assertTrue(decide(c.book,cmd,c.operator)["reused"])
        saved=c.model()
        self.assertEqual(saved["review_counts"]["pending"], m["review_counts"]["pending"]-1)
        after=next(x for x in saved["tickets"] if x["id"]==t["id"])
        self.assertEqual((after["bucket"],after["confirmed_review"]), ("resolved",result["review_id"]))
        self.assertEqual(saved["audit"][-1]["action"],"confirm_review")
        self.assertFalse(saved["facts"][key]["semantic_verified"])
        self.assertNotIn(key, {e["target"] for e in current_graph(c.book)["graph"]["links"]})
        self.assertFalse(publication(c.book)["formulas"])
        c.act(key,"reopen_review",ticket_id=t["id"])
        self.assertEqual(c.model()["review_counts"], m["review_counts"])
        c.act(key,"confirm_review",ticket_id=t["id"])
        c.act(c.rows[1]["owner"],"delete_row")
        self.assertFalse(c.model()["facts"][key].get("confirmed_reviews"))

    def test_missing_quote_and_ordinary_ticket_both_accept_review(self):
        c=self.c
        m=self.load(["雲散甲根乙葉"],card(drug(d="?"),drug("B1:乙葉","?",2),
                    a=[dict(k="主治",q="B1:失落引文")]))
        todos=[(t["id"],t["keys"][0]) for t in m["tickets"] if not t["resolved"]]
        self.assertTrue(any(not m["facts"][k]["evidence"] for _,k in todos))
        for tid,k in todos:
            c.act(k,"confirm_review",ticket_id=tid)
        after=c.model()
        self.assertEqual(after["review_counts"]["resolved"],len(todos))
        self.assertFalse(after["review_counts"]["pending"])
        self.assertFalse(any(f["publish_approved"] for f in after["facts"].values()))

    def test_unbacked_group_reference_needs_complete_literal_members(self):
        doc = card(drug(d="@G1"),drug("B1:乙葉","@G1",2))
        m = self.load(["雲散甲根乙葉巳上各八分"], doc)
        f = m["facts"][self.c.rows[0]["dose"]]
        self.assertEqual(f["value"], "八分")
        self.assertEqual(f["evidence"][0]["quote"], "巳上各八分")
        self.assertTrue(f["can_confirm_group"])
        self.assertFalse(f["semantic_verified"])

    @staticmethod
    def fixture(text, doc):
        from tests.primary_fixtures import item, pairs
        from extract.deepseek_primary import replay, workbench_view

        src = item(text, ocr=True)
        b = src["blocks"][0]
        b["reading_order"] = 1
        b["segments"][0]["range"] = [0,len(b["text"])]
        src["origins"] = {b["block_ref"]:dict(page_id="scan",page_no=1,block_ref="line",
            start=0,side="right",line_id="line",content_version=1,image_version="image",
            geometry=dict(precision="column",bbox=b["bbox"]))}
        return src, workbench_view(replay(src,pairs(src,object_(doc)),compiler_version="2.0"))

    def test_orphan_warning_is_folded_only_at_the_same_literal(self):
        from app.semantic_facts import catalog
        from app.semantic_dose_scope import proof
        from extract.semantic_card.layout import Layout

        doc = card(drug(d="@G1"),drug("B1#1:乙葉","@G1",2))
        text = "雲散甲根乙葉巳上各八分右用水煎另入乙葉巳上各八分"
        src,view = self.fixture(text,doc)
        layout = Layout(src,compiler_version="2.0")
        template = next(t for t in view["review_tickets"] if t["risk_type"]=="shared_dose")
        for key, start, codes in (("duplicate",text.index("乙葉"),["group_source_review"]),
                                  ("elsewhere",text.rindex("乙葉"),["group_source_review"]),
                                  ("conflict",text.index("乙葉"),["scope_order_conflict"])):
            evidence = proof(layout,(start,start+len("乙葉巳上各八分")))
            view["review_tickets"].append(dict(template,ticket_id=key,group_id="orphan-"+key,
                affected_rows=[],affected_edges=[],affected_count=0,evidence=evidence,risk_reasons=codes))
        _,_,tickets=catalog(src,view)
        keys={t["id"] for t in tickets}
        self.assertNotIn("duplicate",keys)
        self.assertTrue({"elsewhere","conflict",template["ticket_id"]} <= keys)

    def test_missing_declaration_preserves_postposed_marker_and_next_group(self):
        doc = card(drug(d="@G1"), drug("B1:乙葉","@G1",2), drug("B1:丙花","@G2",3),
                   drug("B1:丁實","@G2",4))
        m = self.load(["雲散甲根乙葉巳上半两各丙花丁實巳上各八分"], doc)
        a,b,c,d = (m["facts"][r["dose"]] for r in self.c.rows)
        self.assertIs(a,b)
        self.assertIs(c,d)
        self.assertNotEqual(a["id"],c["id"])
        self.assertEqual(a["evidence"][0]["quote"],"巳上半两各")
        self.assertEqual(c["value"],"八分")
        self.assertTrue(a["can_confirm_group"] and c["can_confirm_group"])
        self.c.act(a["id"], "confirm_group")
        self.assertEqual(current_graph(self.c.book)["graph"]["stats"]["states"]["shared_candidate"],2)

    def test_preceding_explicit_handful_is_a_boundary(self):
        doc = card(drug(d="B1:一小\n握"),drug("B1:乙葉","@G1",2),drug("B1:丙花","@G1",3))
        m = self.load(["雲散甲根一小\n握乙葉丙花巳上各半两右用水煎另入安息香阿魏各一分"],doc)
        a,b,c = (m["facts"][r["dose"]] for r in self.c.rows)
        self.assertEqual(a["value"],"一小\n握")
        self.assertEqual(b["value"],"半两")
        self.assertEqual(b["id"],c["id"])
        self.assertTrue(b["can_confirm_group"])

    def test_window_split_requires_one_complete_list_and_the_same_dose_anchor(self):
        from app.semantic_facts import catalog
        doc = card(drug(d="@G1"),drug("B1:乙葉","@G1",2),drug("B1:丙花","@G1",3),
                   drug("B1:丁實","@G1",4),g=[group("1234",q="B1:各八分",v="八分")])
        for defect in ("", "different_members", "different_value", "missing_anchor", "reviewed"):
            with self.subTest(defect=defect):
                src,view = self.fixture("雲散甲根乙葉丙花丁實各八分",doc)
                rows = view["formulas"][0]["rows"]
                head,second,missing,tail = rows
                gid = head["candidate_group_id"]
                for row in (head,second,tail):
                    row["field_reasons"]["dose"] = ["same_amount_different_relations"]
                if defect=="different_members":
                    for row in (head,second):
                        row["group"]=dict(row["group"],ids=["1","2"])
                missing.update(group=None,candidate_group_id=None)
                missing["candidate"]["d"]="-"
                missing["located_fields"].pop("dose",None)
                missing["field_reasons"]={"dose":["ocr_not_observed"]}
                tail.update(group=dict(tail["group"],ids=["4"]),candidate_group_id="share-overlap")
                tail["field_reasons"]["members"]=["invalid_group_schema","group_member_ids"]
                if defect=="different_value":
                    tail["group"]["v"]="一錢"
                elif defect=="missing_anchor":
                    tail["located_fields"].pop("dose",None)
                if view["review_tickets"]:
                    orig = next(t for t in view["review_tickets"] if t.get("group_id")==gid)
                    view["review_tickets"].append(dict(orig,ticket_id="overlap",group_id="share-overlap"))
                facts,forms,tickets=catalog(src,view,pinned_scopes={gid} if defect=="reviewed" else set())
                groups = [f for f in facts.values() if f["kind"]=="shared"]
                self.assertTrue(all(key in facts for t in tickets for key in t["keys"]))
                if defect:
                    self.assertGreater(len(groups),1)
                else:
                    self.assertEqual(len(groups),1)
                    self.assertEqual([r["fields"]["dose"] for r in forms[0]["rows"]],[gid]*4)
                    self.assertTrue(groups[0]["trace"]["merged_windows"])
                    self.assertFalse(groups[0]["blocked"] or groups[0]["semantic_verified"])
                    self.assertEqual(len([t for t in tickets if t["kind"]=="shared_dose"]),1)

    def test_declaration_does_not_cross_unknowns_or_explicit_alternatives(self):
        from app.semantic_facts import catalog
        doc = card(drug(d="@G1"),drug("B1:乙葉","@G1",2))
        for gap in ("二錢", "若寒加", "右作一服", "未知文字", "#", "加減", "一小握"):
            with self.subTest(gap=gap):
                src,view = self.fixture("雲散甲根"+gap+"乙葉各八分",doc)
                facts,_,_=catalog(src,view)
                self.assertFalse(any(f["kind"]=="shared" and not f["blocked"] for f in facts.values()))
