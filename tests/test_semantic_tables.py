"""Display-only regressions with invented text, isolated events and no network."""
from __future__ import annotations

import unittest

from app.semantic_facts import catalog
from app.semantic_tables import build_tables
from extract.deepseek_primary import replay, workbench_view
from tests import test_semantic_workflow as workflow
from tests.primary_fixtures import card, drug, group, item, object_, pairs


def projection(lines, doc, *, ocr=False):
    src = item(*lines, ocr=ocr)
    for b in src["blocks"]:
        b["segments"][0]["range"] = [0, len(b["text"])]
    src["origins"] = {b["block_ref"]: dict(
        page_id=b["page_id"], page_no=b["page_no"], block_ref=b["block_ref"], start=0,
        side="unknown", line_id="synthetic", content_version=1, image_version="synthetic",
        geometry=dict(precision="block", bbox=b["bbox"])) for b in src["blocks"]}
    view = workbench_view(replay(src, pairs(src, doc), stage="A6"))
    facts, forms, tickets = catalog(src, view)
    model = dict(facts=facts, formulas=forms, tickets=[dict(t, resolved=False) for t in tickets])
    return model, view


def tables(lines, doc, *, ocr=False):
    model, view = projection(lines, doc, ocr=ocr)
    return build_tables(model, view), model["facts"]


class FormulaTables(unittest.TestCase):
    def test_instances_keep_same_names_and_source_spelling(self):
        result, facts = tables(
            ["雲散甲根炙五分半", "雲散甲根二分"],
            object_(card(drug(d="B1:五分半", p="B1:炙")),
                    card(drug("B2:甲根", "B2:二分"), t="B2:雲散", fid="F2")))
        a, b = result["formulas"]
        self.assertNotEqual(a["id"], b["id"])
        self.assertEqual((a["pages"], b["pages"]), ([1],[2]))
        ra, rb = a["rows"][0], b["rows"][0]
        self.assertEqual(ra["states"]["dose"], "located")
        self.assertEqual(facts[ra["fields"]["dose"]]["value"], "五分半")
        self.assertEqual(facts[rb["fields"]["dose"]]["value"], "二分")
        self.assertEqual(facts[ra["fields"]["processing"]]["value"], "炙")
        self.assertNotIn("processing", rb["fields"])
        self.assertNotEqual(ra["fields"]["owner"], rb["fields"]["owner"])

    def test_repeat_within_one_formula_retains_both_doses(self):
        result, facts = tables(["雲散甲根五分半","甲根二分"],
                               object_(card(drug(d="B1:五分半"), drug("B2:甲根", "B2:二分", 2))))
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["formulas"][0]["pages"], [1,2])
        self.assertEqual([facts[r["fields"]["dose"]]["value"] for r in result["formulas"][0]["rows"]],
                         ["五分半","二分"])

    def test_closed_absence_and_unknown_are_distinct(self):
        doc = object_(card(drug(d="-")))
        for ocr, expected in [(False,"absent"),(True,"pending")]:
            result, _ = tables(["雲散甲根右為末"], doc, ocr=ocr)
            self.assertEqual(result["formulas"][0]["rows"][0]["states"]["dose"], expected)
        result, _ = tables(["雲散甲根右為末"], object_(card(drug(d="?"))))
        self.assertEqual(result["formulas"][0]["rows"][0]["states"]["dose"], "pending")

    def test_unknown_heading_is_retained_only_for_review(self):
        model, view = projection(["#散甲根一錢"], object_(card(drug(), t="B1:#散")), ocr=True)
        result = build_tables(model, view)
        self.assertEqual(result["count"], 0)
        title = model["formulas"][0]["title"]
        self.assertEqual(model["facts"][title]["value"], "#散")
        build_tables(model, view)
        self.assertEqual(sum(title in t["keys"] for t in model["tickets"]), 1)

    def test_passage_excluded_and_modifiers_separate(self):
        result, _ = tables(["雲散右為末用甲根一錢"],
                           object_(card(drug(), a=[dict(k="制法", q="B1:右為末用甲根一錢")])))
        self.assertEqual(result["herbs"], 0)
        result, facts = tables(["雲散若寒加丁葉二分"],
                               object_(card(drug("B1:丁葉","B1:二分",op="加",c="B1:若寒"))))
        row = result["formulas"][0]["rows"][0]
        self.assertTrue(row["variant"])
        self.assertEqual([facts[row["fields"][k]]["value"] for k in ("condition","operation")], ["若寒","加"])

    def test_shared_processing_and_bad_group_are_not_scalar_values(self):
        result, _ = tables(["雲散甲根乙葉俱炙各一錢"], object_(card(
            drug(d="@G1", p="B1:俱炙"), drug("B1:乙葉", "@G1", 2, p="B1:俱炙"), g=[group(m="")])))
        rows = result["formulas"][0]["rows"]
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["states"]["dose"] for r in rows}, {"conflict"})
        self.assertEqual({r["states"]["processing"] for r in rows}, {"conflict"})

    def test_approval_shared_scope_and_revocation_use_live_overlay(self):
        case = workflow.SemanticWorkflow()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.generate()

        def states():
            rows = case.model()["tables"]["formulas"][0]["rows"]
            return [r["states"]["dose"] for r in rows]

        a, b = case.rows[1:]
        self.assertEqual(states(), ["located","scope","scope"])
        case.approve(case.t,case.h,case.d)
        shared = a["dose"]
        case.act(shared,"text")
        case.act(shared,"semantic")
        self.assertEqual(states(), ["published","scope","scope"])
        case.approve(a["owner"],b["owner"])
        self.assertEqual(states(), ["published","verified","verified"])
        case.act(shared,"publish")
        self.assertEqual(states(), ["published","published","published"])
        case.act(a["owner"],"revoke")
        self.assertEqual(states(), ["published","verified","verified"])
        case.act(a["owner"],"reject")
        self.assertEqual(states(), ["published","conflict"])
        self.assertFalse(case.query("雲散中乙葉的剂量是多少？")["answered"])
