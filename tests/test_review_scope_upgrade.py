"""二审输入、方题归属与逐项证据的离线回归。"""
import json
import unittest

from app.store import _norm_audit
from extract.llm_review import (REVIEW_SYSTEM_PROMPT, _compact_wire_payload, build_review_input)
from tests.test_llm_entry_scope import candidate, evidence, make_blocks, relation
from tests.test_llm_review_merge import output, rule_entity, rule_triple, run


class ReviewScopeUpgradeTests(unittest.TestCase):
    def test_unclassified_herb_cannot_attach_to_later_title(self):
        # This single drug does not meet the continuation detector's density threshold.
        before, title, after = blocks = make_blocks("檳榔", "四物湯", "當歸二錢")
        f = rule_entity(title, "四物汤", entry="page-entry")
        for block, drug, expected in [(before, "檳榔", False), (after, "當歸", True)]:
            with self.subTest(drug=drug):
                data = output()
                data["missing_entities"] = [candidate("h", drug, "药材", evidence(block, drug))]
                data["missing_relations"] = [relation("RE-001", "h", "RE-001", "组成",
                                                       evidence(title, title.text), evidence(block, drug))]
                result = run(blocks, [f], [], data)
                self.assertEqual(bool(result.triples), expected)
                if expected:
                    self.assertEqual(result.triples[0].entry_id, f.entry_id)
                else:
                    self.assertIn("relation_entry_scope_mismatch", [u["reason"] for u in result.unresolved])

    def test_full_line_proof_does_not_allow_backward_binding(self):
        b, = blocks = make_blocks("檳榔四物湯當歸二錢")
        data = output()
        data["missing_entities"] = [candidate("f", "四物湯", "方剂", evidence(b, b.text)),
                                    candidate("h", "檳榔", "药材", evidence(b, b.text)),
                                    candidate("d", "二錢", "剂量", evidence(b, b.text))]
        data["missing_relations"] = [relation("f", "h", "f", "组成", evidence(b, b.text), evidence(b, b.text)),
                                     relation("h", "d", "f", "剂量", evidence(b, b.text), evidence(b, b.text))]
        result = run(blocks, [], [], data)
        self.assertFalse(result.triples)
        self.assertEqual(sum(u["reason"] == "relation_entry_scope_mismatch" for u in result.unresolved), 2)

    def test_same_herb_different_occurrence_and_same_dose_in_next_entry(self):
        title, h1, other, h2 = blocks = make_blocks("四物湯", "當歸二錢", "理中湯", "當歸二錢")
        data = output()
        data["missing_entities"] = [candidate("f", title.text, "方剂", evidence(title, title.text)),
                                    candidate("h", "當歸", "药材", evidence(h1, "當歸")),
                                    candidate("d", "二錢", "剂量", evidence(h1, "二錢"))]
        data["missing_relations"] = [relation("h", "d", "f", "剂量", evidence(h2, "當歸"), evidence(h1, "二錢"))]
        stale = run(blocks, [], [], data)
        self.assertFalse(stale.triples)
        self.assertIn("subject_not_in_evidence", [u["reason"] for u in stale.unresolved])
        data["missing_entities"][1]["evidence"] = evidence(h2, "當歸")
        data["missing_entities"][2]["evidence"] = evidence(h2, "二錢")
        data["missing_relations"][0]["relation_evidence"] = evidence(h2, "二錢")
        self.assertFalse(run(blocks, [], [], data).triples)

    def test_multiblock_symptom_keeps_all_proof(self):
        title, first, second = blocks = make_blocks("四物湯", "治手", "足拘攣")
        data = output()
        ev = evidence(first, "手") + evidence(second, "足拘攣")
        data["missing_entities"] = [candidate("s", "手足拘攣", "主治", ev)]
        data["missing_relations"] = [relation("RE-001", "s", "RE-001", "主治",
                                               evidence(title, title.text), ev)]
        result = run(blocks, [rule_entity(title, title.text)], [], data)
        self.assertEqual([t.tail for t in result.triples], ["手足拘攣"])
        self.assertEqual([e["quote"] for e in result.triples[0].relation_evidence], ["手", "足拘攣"])

    def test_orphan_is_independently_verified_and_staged(self):
        title, b = blocks = make_blocks("四物湯", "甘草二錢")
        data = output()
        data["missing_entities"] = [candidate("h", "甘草", "药材", evidence(b, "甘草"))]
        data["missing_relations"] = [relation("RE-001", "h", "RE-001", "组成",
                                               evidence(title, title.text), evidence(b, "二錢"))]
        f = rule_entity(title, title.text)
        result = run(blocks, [f], [], data)
        self.assertFalse(result.triples)
        self.assertEqual(result.entities, [f])
        pending = next(_norm_audit(u, "p") for u in result.unresolved if u.get("proposal_kind") == "entity")
        self.assertEqual(pending["candidate_anchor"]["review"]["verified_entity"]["name"], "甘草")
        self.assertEqual(pending["evidence"][0]["start"], 0)
        self.assertEqual(pending["quote"], "甘草")
        data["missing_entities"][0]["name"] = "人參"
        invalid = run(blocks, [f], [], data)
        self.assertTrue(all("verified_entity" not in u["candidate_anchor"]["review"] for u in invalid.unresolved))

    def test_uncertain_entity_and_relation_have_separate_localized_audits(self):
        title, body = blocks = make_blocks("桂枝汤", "治风寒")
        data = output()
        data["rule_entity_reviews"] = [dict(rule_id="RE-001", verdict="uncertain", reason="题名存疑",
                                               evidence=evidence(title, title.text))]
        data["rule_relation_reviews"] = [dict(rule_id="RR-001", verdict="uncertain", reason="主治存疑",
                                                 evidence=evidence(body, "风寒"))]
        result = run(blocks, [rule_entity(title, title.text)], [rule_triple(body)], data)
        audits = [_norm_audit(u, "p") for u in result.unresolved if u["reason"] == "llm_uncertain_rule_item"]
        self.assertEqual({(u["quote"], u["reason_detail"]) for u in audits},
                         {("桂枝汤", "题名存疑"), ("风寒", "主治存疑")})

    def test_wire_ranges_and_entry_order(self):
        title, body, title2, body2 = blocks = make_blocks("四物湯", "治风寒", "桂枝湯", "桂枝甘草各二錢")
        f = rule_entity(title, title.text)
        t = rule_triple(body, head=title.text)
        t.qualifier = "外感"
        t.subject_evidence = [dict(block_ref=title.block_ref, quote=title.text, start=0, end=3)]
        t.relation_evidence = [dict(block_ref=body.block_ref, quote="风寒", start=1, end=3)]
        wire = _compact_wire_payload(build_review_input(blocks, [f], [t]))
        self.assertEqual([h["text"] for h in wire["entry_hints"]], [title.text, title2.text])
        self.assertEqual(wire["rule_entities"][0]["entry_id"], f.entry_id)
        self.assertEqual(wire["rule_entities"][0]["spans"], [[title.block_ref, 0, 3]])
        rr = wire["rule_relations"][0]
        self.assertEqual(rr["qualifier"], t.qualifier)
        self.assertEqual(rr["subject_spans"], [[title.block_ref, 0, 3]])
        self.assertEqual(rr["object_spans"], [[body.block_ref, 1, 3]])
        self.assertNotIn("source_hash", json.dumps(wire))

    def test_prompt_example_passes_real_merger(self):
        title, b = blocks = make_blocks("甲乙湯", "白芍甘草各二錢")
        title.block_ref, b.block_ref = "test:R1", "test:R2"
        data = json.loads(REVIEW_SYSTEM_PROMPT.strip().splitlines()[-1])
        es = [rule_entity(title, "甲乙汤"), rule_entity(b, "二钱", "剂量"), rule_entity(b, "甘草", "药材")]
        result = run(blocks, es, [], data)
        self.assertEqual({(t.head, t.relation, t.tail) for t in result.triples},
                         {("甲乙汤", "组成", "白芍"), ("白芍", "剂量", "二钱")})
        self.assertEqual({t.entry_id for t in result.triples}, {"entry1"})
