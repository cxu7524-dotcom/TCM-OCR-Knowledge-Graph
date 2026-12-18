"""整书已确认条目可单独保留，历史散页仍按原方式处理。"""
import unittest

from graph.book_aggregate import aggregate_formulas, aggregate_graph
from tests.test_book_aggregate import page


def span(item, start, end):
    block = item['blocks'][0]
    return dict(page_id=block.page_id, block_ref=block.block_ref, line_id=block.line_id,
                start=start, end=end, quote=block.text[start:end])


def field(item, start, end):
    proof = span(item, start, end)
    return dict(value=proof['quote'], status='已识别',
                source=dict(sources=[dict(proof, block_raw_range=[start, end])]))


def entry(item, eid, start):
    return dict(entry_id=eid, entry_status='已确认', parse_status='配伍原文待解析',
                name_field=field(item, start, start + 3), rows=[])


class BookEntryTests(unittest.TestCase):
    def test_anchor_is_kept_without_manufacturing_ingredients(self):
        item = page('p1', 1, texts=['甲乙湯'])
        formula = entry(item, 'entry-one', 0)
        item.update(book_scope=True, formula_extraction=dict(formulas=[formula]))
        snapshot = dict(pages=[item])
        groups = aggregate_formulas(snapshot)
        saved, = groups[0]['entries']
        self.assertEqual((saved['entry_id'], saved['parse_status']), ('entry-one', '配伍原文待解析'))
        self.assertEqual(saved['composition'], [])
        self.assertFalse(aggregate_graph(snapshot, groups)['links'])
        item['book_scope'] = False
        self.assertFalse(aggregate_formulas(snapshot))
        item['book_scope'] = True
        formula['entry_status'] = '待核'
        self.assertFalse(aggregate_formulas(snapshot))
        formula.update(entry_status='已确认')
        formula['name_field']['value'] = '丙丁湯'
        self.assertFalse(aggregate_formulas(snapshot))
