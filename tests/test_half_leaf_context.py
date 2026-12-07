import unittest

from app.schemas import Block
from extract.llm_extraction import build_input
from extract.llm_validate import validate_candidates


def block(page, line, order, text, kind="paragraph"):
    return Block(
        page_id=page, line_id=line, block_ref=f"{page}:{line}",
        reading_order=order, text=text, kind=kind,
        bbox=[order, 0, order + 1, 20], source_hash=f"{page}-{line}",
    )


def evidence(item, quote):
    return [{"block_ref": item.block_ref, "quote": quote}]


def entity(ident, name, kind, item):
    return {"id": ident, "name": name, "type": kind,
            "evidence": evidence(item, name)}


def composition(formula, herb, title, body):
    return {
        "subject_id": formula, "object_id": herb, "entry_anchor_id": formula,
        "type": "组成", "subject_evidence": evidence(title, "桂枝汤"),
        "relation_evidence": evidence(body, body.text), "qualifier": "基础配伍",
    }


def call(entities, relations):
    return {"error": "", "output": {
        "entities": entities, "relations": relations, "unresolved": [],
    }}


class HalfLeafContextTests(unittest.TestCase):
    def setUp(self):
        self.context = block("page-001", "L1", 1, "桂枝汤", "title")
        self.body = block("page-002", "L1", 2, "甘草三钱")
        self.targets = [self.body.block_ref]
        self.entities = [
            entity("f", "桂枝汤", "方剂", self.context),
            entity("h", "甘草", "药材", self.body),
        ]
        self.rel = composition("f", "h", self.context, self.body)

    def validate(self, targets, output):
        return validate_candidates(
            [self.body], targets, output,
            context_blocks=[self.context], target_page_id=self.body.page_id,
        )

    def test_two_pages_keep_identity_and_context_subject(self):
        payload = build_input(
            [self.body], self.targets,
            context_blocks=[self.context], target_page_id=self.body.page_id,
        )
        self.assertEqual(payload["page_id"], self.body.page_id)
        self.assertEqual(payload["target_block_refs"], self.targets)
        by_ref = {item["block_ref"]: item for item in payload["blocks"]}
        self.assertEqual(set(by_ref), {self.context.block_ref, self.body.block_ref})
        self.assertEqual(
            (by_ref[self.context.block_ref]["page_id"],
             by_ref[self.context.block_ref]["line_id"],
             by_ref[self.context.block_ref]["scope"]),
            ("page-001", "L1", "context"),
        )
        self.assertEqual(
            (by_ref[self.body.block_ref]["page_id"],
             by_ref[self.body.block_ref]["line_id"],
             by_ref[self.body.block_ref]["scope"]),
            ("page-002", "L1", "target"),
        )
        result = self.validate(self.targets, call(self.entities, [self.rel]))
        self.assertEqual(result.status, "success_with_results")
        self.assertFalse(result.unresolved)
        self.assertEqual(len(result.triples), 1)
        triple = result.triples[0]
        self.assertEqual((triple.head, triple.relation, triple.tail),
                         ("桂枝汤", "组成", "甘草"))
        self.assertEqual(triple.page_id, self.body.page_id)
        self.assertEqual(triple.subject_evidence[0]["block_ref"], self.context.block_ref)
        self.assertEqual(triple.subject_evidence[0]["page_id"], self.context.page_id)
        self.assertEqual(triple.relation_evidence[0]["block_ref"], self.body.block_ref)
        self.assertEqual(triple.relation_evidence[0]["page_id"], self.body.page_id)

    def test_relation_evidence_must_be_in_target(self):
        bad = dict(self.rel, relation_evidence=evidence(self.context, "桂枝汤"))
        result = self.validate(self.targets, call(self.entities, [bad]))
        self.assertFalse(result.triples)
        self.assertIn("outside_target", [item["reason"] for item in result.unresolved])

    def test_target_refs_cannot_select_context_or_unknown_blocks(self):
        for refs in ([self.context.block_ref], ["page-002:missing"],
                     [self.body.block_ref, self.context.block_ref]):
            with self.subTest(refs=refs):
                with self.assertRaises(ValueError):
                    build_input(
                        [self.body], refs, context_blocks=[self.context],
                        target_page_id=self.body.page_id,
                    )
                result = self.validate(refs, call([], []))
                self.assertEqual((result.status, result.error), ("failure", "invalid_input"))

    def test_legacy_single_page_call(self):
        title = block("page-002", "L2", 1, "桂枝汤", "title")
        body = block("page-002", "L3", 2, "甘草三钱")
        entities = [entity("f", "桂枝汤", "方剂", title),
                    entity("h", "甘草", "药材", body)]
        rel = composition("f", "h", title, body)
        payload = build_input([title, body], [body.block_ref])
        self.assertEqual(payload["page_id"], body.page_id)
        self.assertEqual([item["scope"] for item in payload["blocks"]],
                         ["context", "target"])
        result = validate_candidates([title, body], [body.block_ref], call(entities, [rel]))
        self.assertEqual(len(result.triples), 1)
        self.assertFalse(result.unresolved)

    def test_same_named_formulas_across_boundary_have_distinct_entries(self):
        next_title = block("page-002", "L2", 3, "桂枝汤", "title")
        next_body = block("page-002", "L3", 4, "芍药二钱")
        targets = [self.body, next_title, next_body]
        entities = self.entities + [
            entity("f2", "桂枝汤", "方剂", next_title),
            entity("h2", "芍药", "药材", next_body),
        ]
        relations = [self.rel, composition("f2", "h2", next_title, next_body)]
        result = validate_candidates(
            targets, [item.block_ref for item in targets], call(entities, relations),
            context_blocks=[self.context], target_page_id=self.body.page_id,
        )
        self.assertFalse(result.unresolved)
        by_tail = {item.tail: item for item in result.triples}
        self.assertEqual(set(by_tail), {"甘草", "芍药"})
        self.assertTrue(by_tail["甘草"].entry_id)
        self.assertTrue(by_tail["芍药"].entry_id)
        self.assertNotEqual(by_tail["甘草"].entry_id, by_tail["芍药"].entry_id)
        self.assertEqual(by_tail["甘草"].subject_evidence[0]["block_ref"],
                         self.context.block_ref)
        self.assertEqual(by_tail["芍药"].subject_evidence[0]["block_ref"],
                         next_title.block_ref)


if __name__ == "__main__":
    unittest.main()
