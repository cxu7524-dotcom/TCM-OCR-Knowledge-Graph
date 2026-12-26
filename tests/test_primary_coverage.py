"""Coverage review is independent of clinical meaning and semantic validation."""
import unittest
from copy import deepcopy

from extract.deepseek_primary.coverage import inspect_targets, inspect_window
from extract.semantic_card.layout import Layout
from tests.primary_fixtures import card, drug, item, object_


class TargetCoverageTests(unittest.TestCase):
    def setUp(self):
        self.item = item("雲散甲根一錢", "乙葉乙葉", "石丸附記")
        self.layout = Layout(self.item)
        self.win = (0, 1, 2, 3)

    def check(self, *cards, **attrs):
        response = dict(status="schema_error", document=object_(*cards, **attrs))
        before = deepcopy(response)
        out = inspect_window(self.layout, self.win, response)
        self.assertEqual(response, before)
        return out

    def test_context_is_not_target(self):
        out = self.check(card(drug()))
        self.assertEqual((out["state"], out["priority"]), ("context_only", "high"))
        self.assertEqual(out["counts"]["context"], 3)

    def test_after_is_context_too(self):
        self.assertEqual(self.check(card(t="B3:石丸"))["state"], "context_only")

    def test_continuation_with_title_in_context(self):
        out = self.check(card(drug("B2:乙葉", "?")))
        self.assertFalse(out["review"])
        self.assertEqual(out["counts"]["ambiguous"], 1)
        self.assertEqual(out["counts"]["herbs"], 1)

    def test_mixed_reference_is_contact(self):
        out = self.check(card(drug("B1:錢|B2:乙", "@G1")))
        self.assertFalse(out["review"])
        self.assertNotIn("unlocated", out["counts"])

    def test_group_or_attribute_is_contact(self):
        for name in ("g", "a"):
            with self.subTest(name):
                out = self.check(card(**{name: [dict(q="B2:乙葉")]}))
                self.assertFalse(out["review"])
                self.assertEqual(out["counts"].get("herbs", 0), 0)

    def test_unresolved_text_does_not_count(self):
        out = self.check(unresolved=["B2:乙葉"])
        self.assertEqual(out["state"], "no_citation")
        self.assertEqual(out["priority"], "normal")

    def test_invented_location_does_not_count(self):
        self.assertEqual(self.check(card(t="B2:雲散"))["state"], "no_grounded_citation")
        out = self.check(card(t="B999:乙葉"), notes=[None])
        self.assertTrue(out["review"])

    def test_unusable_has_no_effect(self):
        for response in (None, {}, dict(status="timeout", document=object_(card(t="B2:乙葉"))),
                         dict(usable=False, document=object_())):
            out = inspect_window(self.layout, self.win, response)
            self.assertEqual(out["state"], "failed")

    def test_empty_and_overlap(self):
        for win in ((0, 1, 1, 3), (0, 0, 4, 4)):
            with self.assertRaises(ValueError):
                inspect_window(self.layout, win, {})
        with self.assertRaises(ValueError):
            inspect_targets(self.item, [(self.win, {})])

    def test_multiple_independent_windows(self):
        result = inspect_targets(self.item, [
            ((0, 0, 1, 2), {"document": object_(card(drug()))}),
            ((0, 1, 3, 3), {"document": object_(card(drug()))})])
        self.assertEqual([x["state"] for x in result], ["target_contact", "context_only"])
