"""Synthetic checks only. No evaluation data, external models or images."""
from collections import Counter
import unittest

from tests.test_phase1 import book, page, run, layout
from ocr.normalize import normalize_text


def fields(result):
    """Separate literal word, amount, processing, shared marker and role."""
    f, = result["formulas"]
    rows = f["rows"]
    assert len({row["occurrence_id"] for row in rows}) == len(rows)
    summary = []
    for row in rows:
        herb, dose = row["herb"], row["dose"]
        assert herb["status"] == dose["status"] == "已识别"
        proc = (row.get("processing") or {}).get("value", "")
        cond = (row.get("condition") or {}).get("value", "")
        summary.append((herb["value"], dose["value"], proc, dose["shared"], row["role"], cond))
    actual = Counter()
    for t in result["triples"]:
        if t["relation"] == "剂量":
            assert t["entry_id"] == f["entry_id"]
            actual[normalize_text(t["head"]), normalize_text(t["tail"])] += 1
    assert actual == Counter((normalize_text(row[0]), normalize_text(row[1])) for row in summary)
    def row_position(row):
        return tuple(tuple((p["page_id"], p["block_ref"], *p["block_raw_range"])
                           for p in (row.get(k) or {}).get("source", {}).get("sources", []))
                     for k in ("herb", "dose", "condition"))

    def edge_position(t):
        return tuple(tuple((p["page_id"], p["block_ref"], p["start"], p["end"])
                           for p in t.get(k, []))
                     for k in ("subject_evidence", "relation_evidence", "condition_evidence"))

    assert Counter(row_position(row) for row in rows) == Counter(
        edge_position(t) for t in result["triples"] if t["relation"] == "剂量")
    return summary


def base(name, amount, proc="", *, shared=False):
    return name, amount, proc, shared, "base", ""


class DoseRegression(unittest.TestCase):
    def test_repeat_amounts(self):
        r = run("理中湯", "甘草一錢人參二錢甘草三錢", "水煎服")
        self.assertEqual(fields(r), [base("甘草", "一錢"), base("人參", "二錢"), base("甘草", "三錢")])

    def test_multiple_shared_groups(self):
        r = run("理中湯", "白朮人參各二錢甘草川芎各一錢", "水煎服")
        self.assertEqual(fields(r), [base("白朮", "二錢", shared=True), base("人參", "二錢", shared=True),
                                     base("甘草", "一錢", shared=True), base("川芎", "一錢", shared=True)])

    def test_same_herb_in_addition(self):
        r = run("理中湯", "甘草一錢人參二錢", "若寒加甘草三錢", "水煎服")
        self.assertEqual(fields(r), [base("甘草", "一錢"), base("人參", "二錢"),
                                     ("甘草", "三錢", "", False, "addition", "若寒")])
        self.assertFalse(any(t["relation"] == "主治" for t in r["triples"]))

    def test_multicolumn_amount(self):
        r = run("理中湯", "甘草三", "錢人參二錢", "水煎服")
        self.assertEqual(fields(r), [base("甘草", "三錢"), base("人參", "二錢")])
        parts = r["formulas"][0]["rows"][0]["dose"]["source"]["sources"]
        self.assertEqual([p["text"] for p in parts], ["三", "錢"])

    def test_shared_amount_across_leaves(self):
        r = book((1, 1, page("a", "理中湯", "甘草人參各三")),
                 (2, 1, page("b", "錢白朮二錢", "水煎服")))
        self.assertEqual(fields(r), [base("甘草", "三錢", shared=True), base("人參", "三錢", shared=True),
                                     base("白朮", "二錢")])
        for row in r["formulas"][0]["rows"][:2]:
            self.assertEqual([p["page_id"] for p in row["dose"]["source"]["sources"]], ["a", "b"])

    def test_per_use_amount(self):
        r = run("理中湯", "甘草一錢人參二錢", "右研細每服三錢")
        self.assertEqual(fields(r), [base("甘草", "一錢"), base("人參", "二錢")])

    def test_processing_and_shared(self):
        r = run("理中湯", "甘草酒洗人參各二錢川芎一錢", "水煎服")
        self.assertEqual(fields(r), [base("甘草", "二錢", "酒洗", shared=True),
                                     base("人參", "二錢", shared=True), base("川芎", "一錢")])

    def test_unknown_between_independent(self):
        r = layout("理中湯", [("large", "人參"), ("single_track", "三錢"),
                            ("large", "𠮷乙"), ("dual_right", "一"), ("dual_left", "兩"),
                            ("large", "白朮"), ("single_track", "二錢")], "水煎服")
        self.assertEqual(fields(r), [base("人參", "三錢"), base("白朮", "二錢")])
        self.assertFalse(any("𠮷" in t["head"] + t["tail"] for t in r["triples"]))
        self.assertTrue(any(u.get("kind") == "未知药材" and u.get("quote") == "𠮷乙" for u in r["unresolved"]))


def layouts(title, before, composition, preparation, after=""):
    """Each variant preserves character order. A slash indicates a leaf boundary."""
    end = [preparation] + ([after] if after else [])
    yield "原列", [[title, before, composition, *end]]
    yield "正文合列", [[title, before + composition + preparation + after]]
    yield "方题正文合列", [[title + before + composition + preparation + after]]
    yield "中段换列", [[title, before[:4], before[4:] + composition, *end]] if len(before) > 4 else [
        [title, before, composition, preparation + after[:4], after[4:]]]
    if after:
        yield "后置跨半叶", [[title, before, composition, preparation, after[:-1]], [after[-1:]]]
    else:
        yield "属性跨半叶", [[title, before[:-1]], [before[-1:], composition, *end]]


def signature(leaves):
    """Convert evidence to original stream positions so only legal column breaks can differ."""
    pages, blocks, starts = [], {}, {}
    pos = 0
    for n, lines in enumerate(leaves, 1):
        columns = page(str(n), *lines)
        pages.append((n, 1, columns))
        for col in columns:
            k = col.block_ref
            starts[k] = pos
            blocks[k] = col.text
            pos += len(col.text)
    result = book(*pages)
    f, = result["formulas"]
    attrs = []
    for t in result["triples"]:
        if t["relation"] not in ("主治", "功效"):
            continue
        assert t["entry_id"] == f["entry_id"]
        assert t["subject_evidence"] and t["relation_evidence"]
        for group in ("subject_evidence", "relation_evidence"):
            for e in t[group]:
                assert blocks[e["block_ref"]][e["start"]:e["end"]] == e["quote"]
        raw = "".join(e["quote"] for e in t["relation_evidence"])
        evidence = t["relation_evidence"]
        spans = [(starts[e["block_ref"]] + e["start"], starts[e["block_ref"]] + e["end"]) for e in evidence]
        assert all(x[1] == y[0] for x, y in zip(spans, spans[1:]))
        attrs.append((t["relation"], raw, spans[0][0], spans[-1][1]))
    return sorted(attrs), fields(result)


SAMPLES = {
    "连续主治": (("理中湯", "治風寒頭痛脈沉細", "人參二錢白朮三錢", "水煎服"),
              {"主治": ["風寒", "頭痛", "脈沉細"]}),
    "主治功效": (("理中湯", "治腹痛功在清熱解毒", "人參二錢白朮三錢", "水煎服"),
              {"主治": ["腹痛"], "功效": ["清熱解毒"]}),
    "后置补充": (("理中湯", "治頭痛", "人參二錢白朮三錢", "水煎服", "此方亦治腹痛"),
              {"主治": ["頭痛", "腹痛"]}),
}


def evaluate(topic, chunks, expected, label, leaves, ref):
    original = "".join(chunks)
    assert "".join("".join(page_) for page_ in leaves) == original
    target = {(kind, i) for kind, words in expected.items() for w in words
              for i in range(original.index(w), original.index(w) + len(w))}
    attrs, composition = signature(leaves)
    actual = {(kind, i) for kind, _, a, b in attrs for i in range(a, b)}
    assert all(original[a:b] == w for _, w, a, b in attrs)
    return dict(topic=topic, label=label, raw=original, leaves=leaves, attrs=attrs,
                scope=target == actual, stable=ref == attrs,
                composition=composition == [base("人參", "二錢"), base("白朮", "三錢")])


def scenarios():
    for topic, (chunks, expected) in SAMPLES.items():
        variants = list(layouts(*chunks))
        ref, _ = signature(variants[0][1])
        for label, leaves in variants:
            yield evaluate(topic, chunks, expected, label, leaves, ref)


class AttributeLayouts(unittest.TestCase):
    """Register every topic and layout separately so unittest reports all 15 results."""


def layout_case(topic, label, leaves):
    def test(self):
        chunks, expected = SAMPLES[topic]
        _, original = next(layouts(*chunks))
        ref, _ = signature(original)
        result = evaluate(topic, chunks, expected, label, leaves, ref)
        self.assertTrue(result["scope"], result)
        self.assertTrue(result["stable"], result)
        self.assertTrue(result["composition"], result)
    return test


for _topic, (_chunks, _) in SAMPLES.items():
    for _label, _leaves in layouts(*_chunks):
        setattr(AttributeLayouts, f"test_{_topic}_{_label}", layout_case(_topic, _label, _leaves))
