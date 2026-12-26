"""The candidate projection is useful immediately but grants no publication rights."""
import unittest
from unittest.mock import patch

from app.semantic_source import SourceError
from app.semantic_publication import publication
from app.semantic_graph import current_graph
from tests import test_semantic_workflow as fixtures
from tests.primary_fixtures import card, drug, group, object_


class CandidateGraph(unittest.TestCase):
    def setUp(self):
        case = self.case = fixtures.SemanticWorkflow()
        case.setUp()
        self.addCleanup(case.doCleanups)

    def graph(self, **args):
        return current_graph(self.case.book, **args)["graph"]

    def test_unreviewed_graph_shared_scope_and_approval_isolation(self):
        case = self.case
        case.generate()
        data = current_graph(case.book)
        graph = data["graph"]
        self.assertEqual(data["scope"], "semantic")
        self.assertEqual(graph["source"], "semantic")
        self.assertEqual(graph["stats"]["relations"], {"组成":3,"剂量":3,"炮制":1})
        nodes = {n["id"]:n for n in graph["nodes"]}
        self.assertEqual(len(nodes),7)
        key = case.rows[1]["dose"]
        links = [e for e in graph["links"] if e["target"]==key]
        self.assertEqual(len(links),2)
        self.assertTrue(all(e["state"] == "shared_candidate" for e in links))
        for e in graph["links"]:
            self.assertIn(e["source"],nodes)
            self.assertIn(e["target"],nodes)
            self.assertTrue(e["evidences"] and all(p["subject"] and p["bbox"] for p in e["evidences"]))
            self.assertFalse(e.get("curated"))
        self.assertFalse(self.graph(visibility="verified")["nodes"])
        self.assertFalse(publication(case.book)["formulas"])
        self.assertFalse(case.query()["answered"])
        case.act(key,"confirm_group")
        after = self.graph()
        self.assertNotEqual(graph["version"],after["version"])
        self.assertEqual(["verified"]*2,[e["state"] for e in after["links"] if e["target"]==key])
        self.assertEqual(len(self.graph(visibility="verified")["links"]),4)
        self.assertFalse(publication(case.book)["formulas"])
        case.act(case.rows[1]["owner"],"reject")
        self.assertNotIn(key,{e["target"] for e in self.graph()["links"]})
        self.assertFalse(case.query()["answered"])

    def test_literal_group_label_does_not_repeat_its_marker(self):
        from graph.semantic_book import build_semantic_graph
        case = self.case
        case.generate()
        model = case.model()
        key = case.rows[1]["dose"]
        shared = model["facts"][key]
        self.assertEqual(shared["marker"], "各")
        for value in ("一錢", "各一錢"):
            shared["value"] = value
            g = build_semantic_graph(model, case.book)
            label = next(n["label"] for n in g["nodes"] if n["id"] == key)
            self.assertEqual(label, "各一錢")
            self.assertEqual(shared["value"], value)

    def test_incomplete_group_does_not_leak_dose(self):
        c = self.case
        c.doc=object_(card(drug(d="B1:五分半"),drug("B2:乙葉","@G1",2),
                           drug("B2:丙實","@G1",3),g=[group("23",q="B2:各一錢",m="共")]))
        c.generate()
        g = self.graph()
        self.assertTrue(g["held"])
        self.assertFalse([e for e in g["links"] if e.get("shared_members")])

    def test_recheck_live_revision_and_empty_book(self):
        self.assertFalse(self.graph()["nodes"])
        self.case.generate()
        with patch("app.semantic_graph.live_version",return_value={"version":"other"}):
            with self.assertRaises(SourceError):
                self.graph()
            from fastapi import Response
            from app.semantic_routes import semantic_graph
            response=semantic_graph(self.case.book,Response())
            self.assertEqual(response.status_code,409)
            self.assertEqual(response.headers["cache-control"],"no-store")
            self.assertIn(b'semantic_version_changed',response.body)
            self.assertNotIn(b'"links"',response.body)

    def test_preparation_mention_is_not_a_base_ingredient_or_a_dose(self):
        c = self.case
        c.doc = object_(card(drug(d="B1:五分半"),drug("B2:乙葉",None,2),
                             a=[dict(k="制法",q="B2:乙葉丙實各一錢")]))
        c.generate()
        g = self.graph()
        formula = c.model()["tables"]["formulas"][0]
        self.assertEqual(len(formula["mentions"]),1)
        mention = formula["mentions"][0]
        edges = [e for e in g["links"] if e["occurrence_id"] == mention["id"]]
        self.assertEqual([e["relation"] for e in edges],["制法提及"])
        self.assertEqual(edges[0]["state"],"review")
        self.assertEqual(edges[0]["source"],formula["attributes"][0])
        self.assertEqual(edges[0]["evidences"][0]["quote"],"乙葉")
        self.assertEqual(edges[0]["evidences"][1]["field"],"制法")
        for vis in ("clear", "verified"):
            self.assertNotIn(mention["id"],{n["id"] for n in self.graph(visibility=vis)["nodes"]})
        self.assertFalse(publication(c.book)["formulas"])
        c.act(mention["owner"],"delete_row")
        self.assertNotIn(mention["id"],{n["id"] for n in self.graph()["nodes"]})
        self.assertTrue(all(t["resolved"] for t in c.model()["tickets"] if mention["owner"] in t["keys"]))

    def test_source_changes_suspend_the_graph_and_approved_data(self):
        c = self.case
        c.generate()
        c.act(c.h,"confirm_field",also_publish=True)
        first = self.graph()
        self.assertTrue(publication(c.book)["formulas"])
        c.paths[0].write_bytes(b"new scan")
        result = self.graph()
        self.assertNotEqual(result["version"],first["version"])
        self.assertTrue(result["stale"])
        self.assertFalse(result["links"] or result["nodes"])
        self.assertFalse(publication(c.book)["formulas"])
        self.assertFalse(c.query()["answered"])
