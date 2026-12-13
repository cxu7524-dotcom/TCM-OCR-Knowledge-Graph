"""End-to-end checks on the workbench's non-card extraction paths."""
import unittest
from dataclasses import replace
from unittest.mock import patch

from app import main, store
from app.schemas import OCRResult
from extract.llm_review import build_review_input, REVIEW_OUTPUT_SCHEMA
from extract.rules import extract_all_audited
from tests.test_subject_switch import mk_blocks
from tests import test_step4_full_acceptance as acceptance
from tests.test_rule_continuation import HalfLeafContext, page


def derive(lines, response=None, *, prior=None):
    bs = mk_blocks(lines)
    for b in bs:
        b.conf = .99
    ocr = OCRResult(page_id=bs[0].page_id, blocks=bs, is_demo=False)

    def review(blocks, entities, triples, skipped):
        payload = build_review_input(blocks, entities, triples, skipped)
        output = {k: [] for k in REVIEW_OUTPUT_SCHEMA["required"]}
        output.update(response(payload))
        return dict(output=output, id_to_original_index=payload["id_to_original_index"],
                    target_block_refs=payload["target_block_refs"])

    cfg = replace(main.CONFIG, llm=replace(main.CONFIG.llm, backend="ollama", base_url="http://localhost:11434/v1"),
                  ocr=replace(main.CONFIG.ocr, small_columns_enabled=False))
    with patch.object(main, "CONFIG", cfg), patch.object(main, "review_candidates", side_effect=review):
        return main._derive_page_structure(ocr, "hybrid" if response else "rules", preceding_half_leaves=prior)


class ProjectionTests(unittest.TestCase):
    def test_repeated_herb_same_column_keeps_both_occurrences(self):
        result = derive(["甲乙湯", "甘草一錢白芍三錢甘草二錢", "水煎服"])
        rows = result["formula_extraction"]["formulas"][0]["rows"]
        self.assertEqual([r["dose"]["value"] for r in rows if r["herb"]["value"] == "甘草"], ["一錢", "二錢"])
        self.assertEqual(len({r["occurrence_id"] for r in rows}), 3)
        self.assertEqual(sum(t.tail == "甘草" for t in result["triples"]), 2)

    def test_uncertain_relation_is_audited_and_not_asserted(self):
        def uncertain(p):
            r = next(x for x in p["rule_relations"] if x["relation"] == "组成" and x["tail"] == "甘草")
            return {"rule_relation_reviews": [dict(rule_id=r["rule_id"], verdict="uncertain", reason="位置存疑",
                    evidence=[dict(block_ref=r["block_ref"], quote="甘草")])]}
        result = derive(["甲乙湯", "甘草二錢白芍三錢", "水煎服"], uncertain)
        self.assertTrue(any(x["reason"] == "llm_uncertain_rule_item" for x in result["unresolved"]))
        self.assertFalse(any(t.head == "甘草" or t.tail == "甘草" for t in result["triples"]))
        self.assertEqual(result["formula_extraction"]["formulas"][0]["rows"][0]["herb"]["value"], "白芍")

    def test_low_confidence_title_is_not_published_as_confirmed(self):
        bs = mk_blocks(["甲乙湯", "甘草二錢白芍三錢", "水煎服"])
        for i, block in enumerate(bs):
            block.conf = .4 if i == 0 else 1
        cfg = replace(main.CONFIG, ocr=replace(main.CONFIG.ocr, small_columns_enabled=False))
        with patch.object(main, "CONFIG", cfg):
            result = main._derive_page_structure(OCRResult(page_id=bs[0].page_id, blocks=bs), "rules")
        self.assertFalse(any(t.relation in ("组成", "剂量") for t in result["triples"]))
        self.assertEqual(result["extraction"]["ocr_suspects"][0]["quote"], "甲乙湯")
        self.assertEqual(result["formula_extraction"]["formulas"][0]["name_field"]["status"], "待核")

    def test_reject_dose_does_not_restore_seed(self):
        def reject(payload):
            dose = next(t for t in payload["rule_relations"] if t["relation"] == "剂量" and t["head"] == "甘草")
            return {"rule_relation_reviews": [dict(rule_id=dose["rule_id"], verdict="reject", reason="误读",
                    evidence=[dict(block_ref=dose["block_ref"], quote="二錢")])]}
        result = derive(["甲乙湯", "甘草二錢白芍三錢", "水煎服"], reject)
        self.assertEqual(result["formula_extraction"]["formulas"][0]["rows"][0]["dose"]["status"], "待核")
        self.assertFalse(any(t.head == "甘草" and t.relation == "剂量" for t in result["triples"]))

    def test_conditional_doses_before_and_after_preparation(self):
        for lines in (["四物湯", "當歸一錢白芍二錢", "若腹痛加甘草二錢", "若頭痛加甘草一錢", "水煎服"],
                      ["四物湯當歸一錢白芍二錢水煎服若腹痛加甘草二錢若頭痛加甘草一錢"]):
            result = derive(lines)
            rows = result["formula_extraction"]["formulas"][0]["rows"]
            self.assertEqual([(r["herb"]["value"], r["dose"]["value"], r.get("condition", {}).get("value"))
                              for r in rows], [("當歸", "一錢", None), ("白芍", "二錢", None),
                                               ("甘草", "二錢", "若腹痛"), ("甘草", "一錢", "若頭痛")])
            self.assertEqual(sum(e.name == "当归" for e in result["entities"]), 1)
            self.assertEqual([t.qualifier for t in result["triples"] if t.tail == "甘草"], ["若腹痛", "若頭痛"])

    def test_fallback_only_attaches_consecutive_prefix_to_previous_title(self):
        def offline(_payload):
            raise TimeoutError()
        for gap in (False, True):
            prior = [HalfLeafContext('prior', page('prior', '理中湯', '人參三錢', '水煎服'), has_gap_after=gap)]
            result = derive(["若腹痛加甘草二錢", "四物湯", "當歸五錢白芍二錢"], offline, prior=prior)
            self.assertEqual(result["extraction"]["mode"], "hybrid_fallback")
            self.assertEqual(len(result["formula_extraction"]["formulas"]), 1 if gap else 2)
            self.assertEqual([t.head for t in result["triples"] if t.tail == "甘草"], [] if gap else ["理中汤"])

    def test_same_ingredient_dose_in_two_formulas(self):
        result = derive(["四物湯", "當歸二錢白芍三錢", "水煎服", "理中湯", "當歸二錢人參三錢", "水煎服"])
        doses = [t for t in result["triples"] if t.head == "当归" and t.relation == "剂量"]
        self.assertEqual(len(doses), 2)
        ids = {t.entry_id for t in doses}
        self.assertNotIn("", ids)
        self.assertEqual(len(ids), 2)
        self.assertEqual(ids, {f["entry_id"] for f in result["formula_extraction"]["formulas"]})
        self.assertEqual(ids, {e.entry_id for e in result["entities"] if e.name == "当归"})

    def test_rejected_composition_removes_its_dose_and_row(self):
        def reject(p):
            r = next(x for x in p["rule_relations"] if x["relation"] == "组成" and x["tail"] == "甘草")
            return {"rule_relation_reviews": [dict(rule_id=r["rule_id"], verdict="reject", reason="角色不是组成",
                    evidence=[dict(block_ref=r["block_ref"], quote="甘草")])]}
        result = derive(["甲乙湯", "甘草二錢白芍三錢", "水煎服"], reject)
        self.assertEqual(result["extraction"]["mode"], "hybrid")
        rows = result["formula_extraction"]["formulas"][0]["rows"]
        self.assertEqual([r["herb"]["value"] for r in rows], ["白芍"])
        self.assertFalse(any(t.head == "甘草" or t.tail == "甘草" for t in result["triples"]))

    def test_review_can_restore_unlisted_ingredient(self):
        def add(p):
            ref = p["blocks"][1]["block_ref"]
            title = next(x for x in p["rule_entities"] if x["type"] == "方剂")
            anchor = title["rule_id"]
            herb = [dict(block_ref=ref, quote="青雲根")]
            return {"missing_entities": [dict(id="ME-1", name="青雲根", type="药材", evidence=herb)],
                    "missing_relations": [dict(subject_id=anchor, object_id="ME-1", type="组成",
                           entry_anchor_id=anchor, subject_evidence=[dict(block_ref=title["block_ref"], quote="甲乙湯")],
                           relation_evidence=herb, qualifier="")]}
        result = derive(["甲乙湯", "甘草二錢青雲根白芍三錢", "水煎服"], add)
        self.assertEqual(result["extraction"]["review_stats"]["relations_added"], 1)
        rows = result["formula_extraction"]["formulas"][0]["rows"]
        self.assertEqual([r["herb"]["value"] for r in rows], ["甘草", "青雲根", "白芍"])
        self.assertEqual(rows[1]["dose"]["status"], "待核")
        self.assertEqual(len({r["occurrence_id"] for r in rows}), 3)

    def test_atomic_indications_keep_split_evidence(self):
        bs = mk_blocks(["甲乙湯", "主治頭痛、手足", "麻木、發熱。", "甘草二錢白芍三錢", "水煎服"])
        es, ts, _ = extract_all_audited(bs, is_demo=False)
        indications = [t for t in ts if t.relation == "主治"]
        self.assertEqual(len(indications), 3)
        for t in indications:
            self.assertTrue(t.entry_id)
            self.assertIn(t.tail, [e.name for e in es if e.type == "主治" and e.entry_id == t.entry_id])
        split = next(t for t in indications if t.tail == "手足麻木")
        self.assertEqual([s["quote"] for s in split.relation_evidence], ["手足", "麻木"])


class SavedScopeTests(unittest.TestCase):
    setUp = acceptance.Step4FullAcceptanceTests.setUp
    post = acceptance.Step4FullAcceptanceTests.post
    request = acceptance.Step4FullAcceptanceTests.request
    upload_text = acceptance.Step4FullAcceptanceTests.upload_text
    confirm_text = acceptance.Step4FullAcceptanceTests.confirm_text

    def test_prior_title_edit_invalidates_and_rebinds_saved_table_and_graph(self):
        cfg = replace(main.CONFIG, llm=replace(main.CONFIG.llm, extract_backend="rules"),
                      ocr=replace(main.CONFIG.ocr, small_columns_enabled=False))
        with patch.object(main, "CONFIG", cfg):
            first = self.upload_text(1, ["理中湯", "人參三錢", "水煎服"])
            second = self.upload_text(2, ["若腹痛加甘草二錢", "四物湯", "當歸五錢白芍二錢"])
            for expected in ("理中湯", "桂枝湯"):
                if expected == "桂枝湯":
                    self.confirm_text(first, {0: expected})
                    self.assertEqual(main._state_fields(store.get_page(second))["extraction_state"], "dependency_stale")
                main._extract_page_now(second)
                saved = store.get_page(second)
                self.assertEqual(main._state_fields(saved)["extraction_state"], "up_to_date")
                f = saved["formula_extraction"]["formulas"][0]
                self.assertEqual(f["name_field"]["value"], expected)
                edge = next(t for t in store.get_triples(second) if t.tail == "甘草")
                self.assertEqual(edge.entry_id, f["entry_id"])
                self.assertEqual(edge.subject_evidence[0]["page_id"], first)
                self.assertEqual(edge.qualifier, "若腹痛")
