"""Offline shared-dose proposals. Constructed transcriptions, no provider or production DB."""
from __future__ import annotations

import unittest

from app import store
from app.schemas import Block, OCRResult
from app.semantic_publication import publication
from app.semantic_source import SourceError
from tests import test_semantic_workflow as workflow
from tests.primary_fixtures import card, drug, group, object_
from tests.test_semantic_tables import projection, build_tables

HERBS = "前胡 細辛 當歸 白芍藥 人參 橘皮 桂心 麥門冬 黃耆 茯苓 甘草 半夏".split()


def sample(infix="", dose="B1:八分", tail="各八分", prefix_dose="?", herbs=HERBS):
    text = "雲散" + "".join(h + (infix if i == 4 else "") for i,h in enumerate(herbs)) + tail
    rows = [drug("B1:"+h, dose if i==len(herbs)-1 else prefix_dose if i==4 else "?", i+1)
            for i,h in enumerate(herbs)]
    return text, object_(card(*rows))


def read(lines, doc):
    model, view = projection([lines] if isinstance(lines,str) else lines, doc, ocr=True)
    table = build_tables(model, view)["formulas"][0]
    amounts = [model["facts"][r["fields"]["dose"]] for r in table["rows"]]
    shared = [f for f in model["facts"].values() if f["kind"]=="shared" and f.get("trace")]
    return model, table["rows"], amounts, shared


class SharedTrace(unittest.TestCase):
    def test_suffix_or_unassigned_amount_one_ticket_twelve_members(self):
        for dose in ("B1:八分","B1:各八分","?","-",None):
            with self.subTest(dose=dose):
                m,rows,doses,groups = read(*sample(dose=dose))
                self.assertEqual(len(rows),12)
                self.assertEqual(len(groups),1)
                g, = groups
                self.assertEqual(g["value"],"八分")
                self.assertEqual(g["members"],[r["id"] for r in rows])
                self.assertTrue(all(d is g for d in doses))
                self.assertTrue(all(r["states"]["dose"]=="scope" for r in rows))
                self.assertFalse(g["text_verified"] or g["semantic_verified"] or g["publish_approved"])
                self.assertEqual("".join(p["quote"] for p in g["evidence"]),"各八分")
                self.assertEqual([t["count"] for t in m["tickets"] if g["id"] in t["keys"]],[12])
                self.assertFalse([t for t in m["tickets"] if t["kind"]=="unassigned_amount"])
                self.assertTrue(all(m["facts"][r["id"]+"/dose"]["blocked"] for r in rows))

    def test_previous_single_dose_even_when_not_returned_by_model(self):
        for prefix in ("B1:一錢","?"):
            m,rows,values,groups = read(*sample("一錢",prefix_dose=prefix))
            self.assertEqual([r["states"]["dose"] for r in rows[:4]],["unresolved"]*4)
            self.assertTrue(all(not f["value"] for f in values[:4]))
            self.assertEqual(values[4]["value"],"一錢")
            self.assertEqual(values[4]["kind"],"dose")
            g, = groups
            self.assertEqual(g["members"],[r["id"] for r in rows[5:]])
            self.assertTrue(all(v is g for v in values[5:]))
            self.assertIn("一錢",g["trace"]["boundary"])

    def test_previous_shared_dose_is_its_own_group(self):
        _,rows,values,groups = read(*sample("各一錢",prefix_dose="B1:一錢"))
        self.assertEqual([len(g["members"]) for g in groups],[5,7])
        self.assertEqual([v["value"] for v in values],["一錢"]*5+["八分"]*7)
        self.assertNotEqual(values[4]["id"],values[5]["id"])

    def test_count_and_complete_literal(self):
        for literal in ("五分半","一錢二分","一錢\n二分","八分"):
            _,rows,values,groups = read(*sample(dose="?",tail="以上三味各"+literal))
            g, = groups
            self.assertEqual(g["members"],[r["id"] for r in rows[-3:]])
            self.assertTrue(g["trace"]["fixed"])
            self.assertEqual(g["value"],literal)
            self.assertIn("三味","".join(p["quote"] for p in g["evidence"]))
            self.assertTrue(all(not f["value"] for f in values[:-3]))

    def test_refuse_missing_marker_collective_count_conflict_and_unsafe_gaps(self):
        for tail in ("八分","共八分","合八分","各□分","以上十三味各八分","各八分□","每服各八分",
                     "各一錢二分□","各一錢二□"):
            with self.subTest(tail=tail):
                _,_,doses,groups=read(*sample(tail=tail))
                self.assertFalse(groups)
                if tail in ("共八分","合八分","以上十三味各八分"):
                    self.assertTrue(doses[-1]["blocked"])
        for gap in ("□","若寒加","另方","右爲末每服","生藥未定位"):
            with self.subTest(gap=gap):
                _,_,values,groups=read(*sample(gap))
                self.assertFalse(any(len(g["members"])>7 for g in groups))
                self.assertFalse(any(f["kind"]=="shared" for f in values[:5]))

    def test_ordinary_preparation_is_not_a_dose_or_a_new_member(self):
        for word in ("（去皮）","去穰","去蘆頭","生姜汁製炒","炙","炒黃"):
            _,_,_,groups=read(*sample(infix=word))
            self.assertEqual(len(groups[0]["members"]),12,word)

    def test_exact_processing_and_cross_leaf_proof(self):
        lines = ["𠀀雲散甲根去皮乙葉炒","丙實各","八分"]
        doc = object_(card(drug(d="?",p="B1:去皮"),drug("B1:乙葉","?",2,p="B1:炒"),
                           drug("B2:丙實","B3:八分",3)))
        m,rows,_,groups=read(lines,doc)
        g,=groups
        self.assertEqual([p["quote"] for p in g["evidence"]],["各","八分"])
        self.assertEqual([p["page_no"] for p in g["scope"]],[1,1,2])
        self.assertEqual(g["scope"][0]["start"],3)
        self.assertEqual(len(g["members"]),3)

    def test_no_merge_across_formulas_or_with_variant(self):
        doc = object_(card(drug(d="?")),card(drug("B1:乙葉","?",2),drug("B1:丙實","B1:八分",3),
                        fid="F2",t="B1:月湯"))
        _,_,_,groups = read("雲散甲根月湯乙葉丙實各八分",doc)
        self.assertEqual([p["quote"] for p in groups[0]["scope"]],["乙葉","丙實"])
        doc = object_(card(drug(d="?",op="加",c="B1:若寒"),drug("B1:乙葉","B1:八分",2)))
        self.assertFalse(read("雲散若寒加甲根乙葉各八分",doc)[3])

    def test_model_subset_valid_and_invalid(self):
        for marker in ("各",""):
            doc = object_(card(drug(d="?"),drug("B1:乙葉","@G1",2),drug("B1:丙實","@G1",3),
                               g=[group("23",m=marker)]))
            m,rows,_,groups=read("雲散甲根乙葉丙實各一錢",doc)
            if marker:
                self.assertEqual(len(groups[0]["members"]),3)
                self.assertEqual(len([t for t in m["tickets"] if t["kind"]=="shared_dose"]),1)
            else:
                self.assertFalse(groups)
                self.assertEqual(rows[-1]["states"]["dose"],"conflict")


    def test_terminal_he_and_compound_quantity(self):
        _,_,values,groups = read(*sample("一錢",prefix_dose="B1:一錢",
                                        herbs=["甲根","乙葉","丙實","丁枝","百合","橘皮","半夏"]))
        self.assertEqual(values[4]["blocked"],"")
        self.assertEqual(values[4]["value"],"一錢")
        self.assertEqual(len(groups[0]["members"]),2)
        # A model quote stopping at the first unit is never a stand-alone dose.
        _,_,_,groups=read(*sample(dose="B1:一錢",tail="各一錢二分"))
        self.assertEqual(groups[0]["value"],"一錢二分")

    def test_wrong_model_group_cannot_swallow_independent_dose_or_be_a_total(self):
        for text,marker in (("雲散甲根一錢乙葉丙實各八分","各"),("雲散甲根乙葉丙實共八分","共"),
                            ("雲散甲根乙葉丙實以上二味各八分","各")):
            with self.subTest(text=text):
                doc = object_(card(drug(d="@G1"),drug("B1:乙葉","@G1",2),drug("B1:丙實","@G1",3),
                                   g=[group("123",q="B1:"+marker+"八分",m=marker,v="八分")]))
                _,_,values,groups=read(text,doc)
                self.assertFalse(any(f["kind"]=="shared" and not f["blocked"] and
                                     len(f["members"])==3 for f in values))

    def test_ordered_members_only_and_identical_literals_do_not_join(self):
        doc=object_(card(drug(d="?"),drug("B1:乙葉","B1#1:八分",2),drug("B1:丙實","?",3),
                         drug("B1:丁枝","B1#2:八分",4)))
        _,_,values,groups=read("雲散甲根乙葉各八分丙實丁枝各八分",doc)
        self.assertEqual(len(groups),2)
        self.assertNotEqual(values[0]["id"],values[-1]["id"])
        self.assertEqual([g["trace"]["number"] for g in groups],[1,2])

    def test_layer_preserves_legacy_scalar_history(self):
        from app.semantic_facts import catalog
        from tests.primary_fixtures import item, pairs
        from extract.deepseek_primary import workbench_view, replay
        text,doc = sample()
        src = item(text,ocr=True)
        b = src["blocks"][0]
        b["segments"][0]["range"]=[0,len(text)]
        src["origins"]={b["block_ref"]:dict(page_id="p1",page_no=1,block_ref=b["block_ref"],start=0,
            side="unknown",line_id="legacy",content_version=1,image_version="img",
            geometry=dict(precision="block",bbox=b["bbox"]))}
        view = workbench_view(replay(src,pairs(src,doc),stage="A6"))
        key=view["formulas"][0]["rows"][-1]["candidate_edges"]["dose"]
        facts,forms,_=catalog(src,view,protected={key})
        self.assertEqual(forms[0]["rows"][-1]["fields"]["dose"],key)
        self.assertEqual(facts[key]["value"],"八分")
        self.assertFalse(facts[key]["blocked"])
        self.assertFalse(any(f.get("trace") for f in facts.values()))


class ScopeReview(unittest.TestCase):
    def prepare(self,tail="各八分"):
        c = workflow.SemanticWorkflow()
        c.setUp()
        self.addCleanup(c.doCleanups)
        c.book = store.create_book("离线构造样例").book_id
        text,c.doc = sample(tail=tail,herbs=["甲根","乙葉","丙實","丁枝"])
        block=Block(page_id="scope",line_id="1",block_ref="scope:a",bbox=[10,12,80,105],text=text,
                    conf=.94,reading_order=0,col_id=1)
        store.save_ocr_page(OCRResult(page_id="scope",image_path=str(c.paths[0]),blocks=[block],is_demo=False,
                            width=90,height=120,engine="rapidocr"),book_id=c.book,page_no=1)
        c.generate()
        key=c.rows[-1]["dose"]
        self.assertEqual(c.model()["facts"][key]["kind"],"shared")
        return c,key,c.model()["facts"][key]["members"]

    def test_scope_change_replays_and_withdraws_only_group(self):
        c,k,ids=self.prepare()
        c.approve(c.t,*(r["owner"] for r in c.rows),k)
        self.assertIn("八分",c.query()["answer"])
        self.assertEqual(len(publication(c.book)["triples"]),8)
        c.act(k,"scope",members=ids[1:],note="首味不在本组")
        state=c.model()
        self.assertFalse(c.query()["answered"])
        self.assertEqual(len(publication(c.book)["triples"]),4)
        self.assertFalse(state["facts"][k]["text_verified"])
        self.assertEqual(state["audit"][-1]["before"]["members"],ids)
        self.assertEqual(state["audit"][-1]["after"]["members"],ids[1:])
        self.assertEqual(state["tables"]["formulas"][0]["rows"][0]["states"]["dose"],"unresolved")
        self.assertEqual([t["count"] for t in state["tickets"] if k in t["keys"]],[3])
        c.approve(k)
        self.assertFalse(c.query()["answered"])
        self.assertIn("共享",c.query("雲散中乙葉的剂量是多少？")["answer"])
        c.act(k,"scope",members=ids,note="核图恢复四味")
        self.assertFalse(c.query("雲散中乙葉的剂量是多少？")["answered"])

    def test_reject_bad_scope_or_scalar_bypass(self):
        c,k,ids=self.prepare()
        for members in ([],ids,ids[:-1],ids[-1:],ids[::-1],ids[::2],ids+[ids[0]],["invented",ids[-1]]):
            with self.assertRaises(SourceError):
                c.act(k,"scope",members=members,note="构造非法范围")
        with self.assertRaises(SourceError):
            c.act(k,"scope",members=ids[1:])
        with self.assertRaises(SourceError):
            c.act(k,"text",members=ids[1:])
        with self.assertRaises(SourceError):
            c.act(ids[-1]+"/dose","text")
        self.assertFalse(c.model()["audit"])

    def test_individual_edit_cannot_claim_collective_literal(self):
        c=workflow.SemanticWorkflow()
        c.setUp()
        self.addCleanup(c.doCleanups)
        c.doc=object_(card(drug(d="B1:五分半"),drug("B2:丙實","?",2)))
        c.generate()
        k=c.rows[-1]["dose"]
        # Only the last owner was returned. The quantity is not free for manual assignment.
        with self.assertRaises(SourceError):
            c.act(k,"correct",edit=dict(page_id="scan-2",block_ref="scan-2:a",start=5,end=7,quote="一錢"),
                  note="构造越过各字的单味修订")
        self.assertFalse(c.model()["audit"])

    def test_declared_number_cannot_be_overridden(self):
        c,k,ids=self.prepare("以上三味各八分")
        with self.assertRaises(SourceError):
            c.act(k,"scope",members=ids[1:],note="试图改变明示味数")
