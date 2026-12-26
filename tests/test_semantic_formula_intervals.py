"""Offline assertions for post-model intervals and guarded overlap reconciliation."""
from copy import deepcopy
import unittest

from extract.deepseek_primary import replay, workbench_view
from extract.deepseek_primary.validate import adjudicate
from extract.semantic_card.layout import Layout
from tests.primary_fixtures import item, drug, card, group, object_, pairs


def results(src, replies):
    return replay(src, replies, compiler_version="2.0")


def reply(request, *cards, status="ok", usable=True):
    return dict(request_id=request, status=status, usable=usable, document=object_(*cards))


class FormulaIntervals(unittest.TestCase):
    def test_two_formulas_sharing_two_names_and_a_substring_of_the_title(self):
        src = item("雲散甲根乙葉各一錢甲根湯甲根乙葉各二銭")
        names = (drug(d="@G1"), drug("B1:乙葉","@G1",2))
        doc = object_(card(*names,g=[group()]),card(*names,t="B1:甲根湯",fid="F2",
                                                  g=[group(q="B1:各二銭",v="二銭")]))
        replies = pairs(src,doc)
        frozen = deepcopy(replies)
        self.assertEqual(len(replay(src,replies)["unplaced"]),4)
        result = results(src,replies)
        self.assertEqual(replies,frozen)
        view = workbench_view(result)
        self.assertEqual(view["unplaced"],[])
        self.assertEqual(len(view["formula_intervals"]),2)
        self.assertEqual([len(f["rows"]) for f in view["formulas"]],[2,2])
        self.assertEqual([r["located_fields"]["herb"]["evidence"][0]["start"]
                          for f in view["formulas"] for r in f["rows"]],[2,4,12,14])
        for f in view["formulas"]:
            for row in f["rows"]:
                self.assertFalse(row["semantic_verified"] or row["publish_approved"])
                self.assertTrue(any(c["rule"]=="unique_herb_in_formula" for c in row["changes"]))
                self.assertNotIn("group_unplaced_member",row["field_reasons"].get("members",[]))
        result["formula_intervals"][0]["end"] += 1
        with self.assertRaises(ValueError):
            workbench_view(result)

    def test_heading_correction_precedes_limit_and_prior_next(self):
        text = "第十一雲散甲根第十二月湯治心痛甲根乙葉"
        src = item(text)
        cards = [card(drug(d="?"), t="B1:第十一雲散"),
                 card(drug(d="?"),drug("B1:乙葉","?",2),fid="F2",
                      t="B1:第十二月湯治心痛",a=[dict(k="主治",q="B1:治心痛")])]
        res = adjudicate(Layout(src,compiler_version="2.0"), pairs(src,object_(*cards)))
        first,second = res
        self.assertEqual(first["limit"], text.index("月湯"))
        self.assertEqual(first["rows"][0]["next"],first["limit"])
        self.assertEqual(second["title"]["value"],"月湯")
        self.assertEqual(second["rows"][0]["prior"],text.index("治心痛"))
        self.assertEqual(second["rows"][0]["next"],text.index("乙葉"))
        self.assertEqual(second["rows"][1]["prior"],text.index("乙葉"))
        self.assertFalse(second.get("title_risk",{}).get("high"))

    def test_risk_pass_is_pure_and_a_high_title_cannot_resolve_a_substring(self):
        from extract.deepseek_primary.decode import decode
        from extract.deepseek_primary.title_review import title_risks
        src = item("甲根雲散甲根")
        replies = pairs(src,object_(card(drug(d="?"),t="B1:甲根雲散",a=[dict(k="功效",q="B1:根雲")])))
        layout = Layout(src,compiler_version="2.0")
        cards = decode(layout,replies)
        unchanged = deepcopy(cards)
        risks = title_risks(layout,cards)
        self.assertEqual(cards,unchanged)
        self.assertTrue(risks[(0,4)]["high"])
        view = workbench_view(results(src,replies))
        self.assertEqual(len(view["unplaced"]),1)
        self.assertTrue(view["formula_intervals"][0]["risks"])

    def test_ambiguous_same_formula_requires_independent_evidence(self):
        src = item("雲散甲根乙葉甲根丙實")
        doc = object_(card(drug(d="?")))
        self.assertEqual(len(results(src,pairs(src,doc))["unplaced"]),1)
        doc = object_(card(drug("B1:乙葉","?",1),drug("B1:甲根","?",2),drug("B1:丙實","?",3)))
        view = workbench_view(results(src,pairs(src,doc)))
        self.assertEqual(view["unplaced"],[])
        self.assertEqual(view["formulas"][0]["rows"][1]["located_fields"]["herb"]["evidence"][0]["start"],6)

    def test_role_zones_exclude_preposed_indications_and_mention_does_not_cut(self):
        text = "雲散引月湯甲根治甲根痛春丸丙實"
        src = item(text)
        doc = object_(card(drug(d="?")),card(fid="F2",kind="mention",t="B1:月湯"),
                      card(drug("B1:丙實","?"),t="B1:春丸",fid="F3",a=[dict(k="主治",q="B1:治甲根痛")]))
        view = workbench_view(results(src,pairs(src,doc)))
        self.assertEqual(len(view["formula_intervals"]),2)
        self.assertEqual(view["formula_intervals"][0]["end"],text.index("春丸"))
        self.assertEqual(view["formulas"][0]["rows"][0]["located_fields"]["herb"]["evidence"][0]["start"],text.index("甲根"))

    def test_late_context_boundary_limits_but_does_not_create_target_formula(self):
        src = dict(item("雲散甲根","月湯甲根"),open_end=True)
        windows = [((0,0,1,2),reply("a",card(drug(d="?")),card(t="B2:月湯",fid="F2"))),
                   ((0,1,2,2),reply("b"))]
        view = workbench_view(results(src,windows))
        self.assertEqual(len(view["formulas"]),1)
        self.assertEqual(view["formula_intervals"][0]["end"],4)
        self.assertTrue(view["formula_intervals"][1]["open_end"])
        self.assertIn("context_only",view["formula_intervals"][1]["risks"])


class CrossWindowOwners(unittest.TestCase):
    @staticmethod
    def overlap(*,source_status="ok",target_status="ok",target_rows=(),other=(),attrs=(),
                extra="",second="乙葉丙實各一錢",herb_options=None,only=False):
        src = item("雲散甲根",extra+second,"月湯丁枝二分",ocr=True)
        for i,b in enumerate(src["blocks"]):
            b["reading_order"]=i
            b["segments"][0]["range"]=[0,len(b["text"])]
            b["evidence_status"]="review"
        src["origins"] = {b["block_ref"]: dict(page_id="scan",page_no=i+1,block_ref=str(i),
            start=0,side="right",line_id="line",content_version=1,image_version="image",
            geometry=dict(precision="column",bbox=b["bbox"])) for i,b in enumerate(src["blocks"])}
        head = drug("B1:甲根","?",1)
        continuation = [] if only else [card(head,*target_rows)]
        next_card = card(drug("B3:丁枝","B3:二分"),t="B3:月湯",fid="F2")
        first = card(head,drug("B2:乙葉","@G1",2,**(herb_options or {})),drug("B2:丙實","@G1",3),
                     g=[group("23",q="B2:各一錢")],a=list(attrs))
        replies = [((0,0,1,3),reply("left",first,deepcopy(next_card),status=source_status)),
                   ((0,1,3,3),reply("right",*continuation,next_card,*other,status=target_status,
                                    usable=target_status in ("ok","schema_error")))]
        return src,replies

    def test_only_owner_candidates_have_evidence_and_a_single_review_issue(self):
        from app.semantic_facts import catalog
        from app.semantic_tables import build_tables
        for status in ("ok","schema_error","failed"):
            with self.subTest(status=status):
                src,inputs = self.overlap(target_status=status)
                original = deepcopy(inputs)
                doc = results(src,inputs)
                view = workbench_view(doc)
                self.assertEqual(view,workbench_view(results(src,inputs)))
                self.assertEqual(original,inputs)
                found = view["owner_candidates"]
                self.assertEqual([r["herb"] for r in found],["乙葉","丙實"])
                self.assertEqual(len(view["formulas"][0]["rows"]),1)
                self.assertEqual(len(view["formulas"]), 1 if status=="failed" else 2)
                for r in found:
                    self.assertEqual(r["field"],"owner")
                    self.assertEqual(r["status"],"pending")
                    self.assertEqual(r["sources"][0]["request_id"],"left")
                    self.assertEqual(r["target"]["request_id"],"right")
                    self.assertEqual(r["target"]["status"],status)
                    self.assertEqual(r["evidence"][0]["quote"],r["herb"])
                    self.assertFalse(r["semantic_verified"] or r["publish_approved"])
                    self.assertFalse({"d","g","p","dose","group","processing","members"} & r.keys())
                facts,forms,tickets = catalog(src,view)
                issue, = [t for t in tickets if t["kind"]=="owner_candidate"]
                self.assertEqual(issue["count"],2)
                self.assertTrue(facts[issue["keys"][0]]["blocked"])
                self.assertFalse(any(f["kind"]=="owner" and f["value"] in ("乙葉","丙實") for f in facts.values()))
                self.assertFalse(any(f["kind"]=="shared" for f in facts.values()))
                model = dict(facts=facts,formulas=forms,tickets=[dict(t,resolved=False) for t in tickets])
                self.assertEqual(len(build_tables(model,view)["formulas"][0]["rows"]),1)
                doc["owner_candidates"][0]["herb"]="篡改"
                with self.assertRaises(ValueError):
                    workbench_view(doc)

    def test_known_target_is_never_augmented_even_when_schema_fails(self):
        for status in ("ok","schema_error"):
            src,inputs=self.overlap(target_status=status,target_rows=(drug("B2:乙葉","?",2),))
            view=workbench_view(results(src,inputs))
            self.assertEqual(view["owner_candidates"],[])
            self.assertIn("partial_target",{g["reason"] for g in view["ownership_gaps"]})
        src,inputs=self.overlap(target_rows=(drug("B2:乙葉","?",2),drug("B2:丙實","?",3)))
        view=workbench_view(results(src,inputs))
        self.assertEqual(view["owner_candidates"],[])
        self.assertFalse(view["ownership_gaps"])

    def test_bad_source_competing_owner_ambiguous_conditional_and_service_exclusions(self):
        other = card(drug("B2:乙葉","?"),t="B3:月湯",fid="F3")
        for kw, excluded in [
            (dict(source_status="schema_error"), {"乙葉","丙實"}),
            (dict(other=(other,)),{"乙葉"}),
            (dict(herb_options=dict(c="B2:若渴",op="加"),extra="若渴加"),{"乙葉","丙實"}),
            (dict(extra="右作一服"), {"乙葉","丙實"}),
            (dict(attrs=(dict(k="服法",q="B2:乙葉丙實"),)),{"乙葉","丙實"}),
            (dict(second="乙葉乙葉丙實各一錢"),{"乙葉"}),
            (dict(target_rows=(drug("B2:乙葉","?",2),),second="乙葉乙葉丙實各一錢"),{"乙葉","丙實"}),
        ]:
            with self.subTest(kw=kw):
                src,inputs=self.overlap(**kw)
                view=workbench_view(results(src,inputs))
                self.assertFalse({x["herb"] for x in view["owner_candidates"]}&excluded)
                self.assertTrue(view["ownership_gaps"])

    def test_truncated_group_is_not_a_publishable_claim(self):
        from app.semantic_facts import catalog
        src,inputs=self.overlap()
        head = inputs[0][1]["document"]["formulas"][0]
        head["g"][0]["ids"].insert(0,"1")
        head["rows"][0]["d"]="@G1"
        view = workbench_view(results(src,inputs))
        facts,_,_ = catalog(src,view)
        g, = [x for x in facts.values() if x["kind"]=="shared"]
        self.assertTrue(g["blocked"])
        self.assertFalse(g.get("image_only") or g["publish_approved"])
        self.assertEqual(len(view["owner_candidates"]),2)

    def test_incomplete_local_group_cannot_use_visual_approval_across_pending_owner(self):
        from app.semantic_facts import catalog
        src,inputs=self.overlap()
        block = src["blocks"][0]
        block["text"] = "雲散甲根戊果"
        block["segments"][0].update(text=block["text"],range=[0,len(block["text"])])
        head = inputs[0][1]["document"]["formulas"][0]
        head["rows"][:1] = [drug(d="@G0"),drug("B1:戊果","@G0",4)]
        head["g"].insert(0,group("14",q="B1:各一錢",i="G0"))
        view = workbench_view(results(src,inputs))
        facts,_,_ = catalog(src,view)
        g, = [x for x in facts.values() if x["kind"]=="shared"]
        self.assertEqual(len(view["owner_candidates"]),2)
        self.assertTrue(g["blocked"])
        self.assertFalse(g.get("image_only") or g["publish_approved"])
        self.assertEqual(g["pending_owner_ids"],[x["id"] for x in view["owner_candidates"]])
        # An independently proved group ending before the gap stays available.
        block["text"] += "各一錢"
        block["segments"][0].update(text=block["text"],range=[0,len(block["text"])])
        fixed = workbench_view(results(src,inputs))
        facts,_,_ = catalog(src,fixed)
        g, = [x for x in facts.values() if x["kind"]=="shared"]
        self.assertFalse(g["blocked"] or g.get("pending_owner_ids"))

    def test_no_false_column_precision_in_fallback_half(self):
        src, inputs = self.overlap()
        src["blocks"][1]["ocr"] = {"precision":"half"}
        found = workbench_view(results(src,inputs))["owner_candidates"]
        self.assertEqual(found[0]["evidence"][0]["precision"],"half")

    def test_unknown_heading_cannot_lend_its_boundary_to_another_title(self):
        src = item("雲散甲根春丸甲根")
        unsafe = card(t="B1:春丸",fid="F2",a=[dict(k="功效",q="B1:春丸")])
        view = workbench_view(results(src,pairs(src,object_(card(drug(d="?")),unsafe))))
        self.assertEqual(len(view["unplaced"]),1)
        self.assertEqual(view["formula_intervals"][0]["right_boundary"],"review")

    def test_response_failure_does_not_let_admin_drugs_leak_back_and_no_duplicated_source(self):
        src, inputs = self.overlap(target_status="failed")
        inputs[0][1]["document"]["formulas"][0]["rows"][2].update(op="加",c="B2:乙葉")
        view = workbench_view(results(src,inputs))
        self.assertNotIn("丙實",[x["herb"] for x in view["owner_candidates"]])
        self.assertLessEqual(len(view["owner_candidates"]),1)

    def test_continuation_needs_a_matching_previous_entry_or_literal(self):
        # A title repeated in context cannot authenticate an arbitrary pre id.
        for ref,allowed in [("",False), ("F8",False), ("B3:月湯",False),
                            ("F0",True), ("B1:雲散",True)]:
            with self.subTest(pre=ref):
                src, inputs = self.overlap(only=True)
                cards = inputs[0][1]["document"]["formulas"]
                cards[0].update(kind="continuation",pre=ref)
                cards.insert(0,card(fid="F0"))
                view = workbench_view(results(src,inputs))
                self.assertEqual(len(view["owner_candidates"]), 2 if allowed else 0)
                if not allowed:
                    self.assertTrue(view["ownership_gaps"])

    def test_overlapping_competing_herb_cannot_resolve_a_substring(self):
        src = item("雲散甲根皮月湯甲根")
        # An incompatible assignment already claims the longer expression.
        doc = object_(card(drug(d="?")),card(drug("B1:甲根皮","?"),t="B1:月湯",fid="F2"))
        view = workbench_view(results(src,pairs(src,doc)))
        self.assertEqual(len(view["unplaced"]),1)
        self.assertFalse(view["formulas"][0]["rows"])

    def test_context_combining_two_names_cannot_override_target_segmentation(self):
        src = item("雲散甲根","甲根乙葉湯甲根乙葉")
        joined = card(drug("B2:甲根乙葉","?"),t="B2:甲根乙葉湯")
        split = card(drug("B2:甲根","?"),drug("B2:乙葉","?",2),t="B2:甲根乙葉湯")
        windows = [((0,0,1,2),reply("a",joined)),((0,1,2,2),reply("b",split))]
        view = workbench_view(results(src,windows))
        self.assertFalse(view["unplaced"] or view["owner_candidates"])
        self.assertEqual([r["located_fields"]["herb"]["value"] for r in view["formulas"][0]["rows"]],
                         ["甲根","乙葉"])
        self.assertEqual(view["ownership_gaps"][0]["reason"],"partial_target")
