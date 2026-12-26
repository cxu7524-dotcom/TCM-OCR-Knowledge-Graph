"""Offline regressions for evidence boundaries and H1 uncertainty."""
from __future__ import annotations

import unittest

from tests.primary_fixtures import item, card, drug, object_, pairs
from extract.deepseek_primary import replay, workbench_view
from extract.semantic_card.layout import Layout, GroundingError
from app.semantic_source import source_flags


class ColumnCitations(unittest.TestCase):
    def test_h1_missing_score_does_not_erase_other_risks(self):
        base = dict(engine="h1_v2",conf=None,text="甲根",edited=False,digest="scan",
                    status="verified",geometry=dict(bbox=[1,1,2,2],alignment="aligned"))
        self.assertEqual(source_flags(**base),[])
        for override, reason in [
                (dict(conf=.89),"low_confidence"),(dict(engine="rapidocr"),"low_confidence"),
                (dict(digest=""),"missing_image"),(dict(edited=True),"edited"),
                (dict(geometry=dict(bbox=[1,1,2,2],alignment="alignment_review")),"alignment_review"),
                (dict(status="uncertain"),"evidence_review"),
                *[(dict(text="甲"+v),"damaged") for v in "#□■?"]]:
            with self.subTest(override=override):
                self.assertIn(reason,source_flags(**{**base,**override}))
        self.assertFalse(source_flags(**{**base,"conf":.90}))

    def test_cross_column_including_atom_on_both_sides(self):
        src = item("雲散治勞咳食\r\n", "　少甲根一錢\n右作一服水\n", "煎取半盞")
        model = object_(card(drug("B2:甲根", "B2:一錢"), a=[
            dict(k="主治", q="B1:治勞咳食|B2:少", atoms=["勞咳", "食少"]),
            dict(k="服法", q="B2:右作一服水|B3:煎取半盞")]))
        view = workbench_view(replay(src, pairs(src, model), compiler_version="2.0"))
        attrs = view["formulas"][0]["attributes"]
        self.assertEqual([f["value"] for f in attrs], ["勞咳", "食\r\n　少", "右作一服水\n煎取半盞"])
        for attr in attrs:
            self.assertEqual("".join(e["quote"] for e in attr["locations"]), attr["value"])
        self.assertFalse(any(t["risk_type"] == "unassigned_amount" for t in view["review_tickets"]))

    def test_never_skip_content_or_reorder_and_keep_legacy_contract(self):
        for mark in ("，", "#", "?", "□", "\u200b", "甲"):
            index = Layout(item("有\n"+mark, "水"), compiler_version="2.0")
            with self.subTest(mark=mark), self.assertRaises(GroundingError):
                index.matches("B1:有|B2:水", allow_space=True)
        index = Layout(item("上\n", "下"), compiler_version="2.0")
        self.assertEqual(index.matches("B1:上|B2:下", allow_space=True), [(0,3)])
        for q in ("B2:下|B1:上", "B1:上|B1:上"):
            with self.assertRaises(GroundingError):
                index.matches(q, allow_space=True)
        with self.assertRaises(GroundingError):
            Layout(item("上\n", "下")).matches("B1:上|B2:下", allow_space=True)
        with self.assertRaises(GroundingError):
            index.matches("B1:上|B2:下", visible=(0,2), allow_space=True)

    def test_serving_and_yield_are_not_drug_amounts(self):
        src = item("雲散甲根二升乙葉一盞丙實長四寸#右用童子小便一升半"
                   "煎至一盞調辰砂末半\n錢分作二服調下五更初一服五\n更三㸃一服")
        model = object_(card(drug(d="?")))
        view = workbench_view(replay(src, pairs(src, model), compiler_version="2.0"))
        amounts = sorted("".join(e["quote"] for e in t["evidence"])
                         for t in view["review_tickets"] if t["risk_type"]=="unassigned_amount")
        self.assertEqual(amounts, sorted(["二升","一盞","四寸","半\n錢"]))

    def test_preserve_opaque_jumps_in_long_quotes(self):
        src = item("雲散甲根一錢治風\n", "咳另有他文\n", "熱")
        model = object_(card(drug(), a=[dict(k="主治",q="B1:治風|B2:咳|B3:熱")]))
        v = workbench_view(replay(src, pairs(src, model), compiler_version="2.0"))
        self.assertFalse(v["formulas"][0]["attributes"])
        self.assertTrue(any(t["risk_type"] == "attribute" for t in v["review_tickets"]))
