"""整书作用域下，按方题位置和关系证据聚合，不把同名方或跨页客体合并错挂。"""
import unittest

from graph.book_aggregate import aggregate_formulas, aggregate_graph
from tests.test_book_aggregate import page
from tests.test_stage1_book_entries import entry, field, span


class BookFactTests(unittest.TestCase):
    def test_same_block_same_name_and_cross_page_split_fact(self):
        a = page('a', 1, texts=['甲乙湯治頭痛甲乙湯治手足'])
        b = page('b', 2, texts=['麻木甘草一錢'])
        first, second = entry(a, 'first', 0), entry(a, 'second', 6)
        first['entry_source'] = field(a, 0, 6)['source']
        second['entry_source'] = {'sources': [*field(a, 6, 12)['source']['sources'],
                                               *field(b, 0, 6)['source']['sources']]}
        second['rows'] = [dict(herb=field(b, 2, 4), dose=field(b, 4, 6), source_page_id='b',
                               occurrence_id='one', role='base')]
        a.update(book_scope=True, formula_extraction=dict(formulas=[first, second]))
        b.update(book_scope=True)
        one = dict(head='甲乙湯', relation='主治', tail='頭痛', entry_id='first',
                   subject_evidence=[span(a, 0, 3)], relation_evidence=[span(a, 4, 6)])
        two = dict(head='甲乙湯', relation='主治', tail='手足麻木', entry_id='second',
                   subject_evidence=[span(a, 6, 9)], relation_evidence=[span(a, 10, 12), span(b, 0, 2)])
        a['triples'] = [one, dict(one, entry_id='second'), dict(two, subject_evidence=one['subject_evidence']),
                        dict(one, tail='手足麻木', relation_evidence=two['relation_evidence'])]
        b['triples'] = [two, dict(two, tail='手足不仁')]
        snapshot = dict(pages=[a, b])
        groups = aggregate_formulas(snapshot)
        entries = groups[0]['entries']
        self.assertEqual([(e['entry_id'], [f['value'] for f in e['facts']]) for e in entries],
                         [('first', ['頭痛']), ('second', ['手足麻木'])])
        edges = aggregate_graph(snapshot, groups)['links']
        self.assertCountEqual([(link['entry_id'], link['relation'], link['weight']) for link in edges],
                              [('first', '主治', 1), ('second', '主治', 1),
                               ('second', '组成', 1), ('second', '剂量', 1)])
        self.assertEqual(len({link['scope'] for link in edges if link['entry_id'] == 'second'}), 1)
        self.assertEqual([e['page_id'] for e in entries[1]['facts'][0]['evidences']], ['a', 'b'])

    def test_pending_herb_dose_and_unproven_condition_do_not_create_facts(self):
        item = page('a', 1, texts=['甲乙湯甘草一錢白芍二錢當歸三錢'])
        form = entry(item, 'test', 0)
        form['rows'] = [dict(herb=field(item, n, n+2), dose=field(item, n+2, n+4),
                             occurrence_id=str(n)) for n in (3, 7, 11)]
        form['rows'][0]['herb']['status'] = '待核'
        form['rows'][1]['dose']['status'] = '待核'
        form['rows'][2]['condition'] = dict(field(item, 0, 3), status='待核')
        item.update(book_scope=True, formula_extraction=dict(formulas=[form]))
        edge, = aggregate_graph(dict(pages=[item]))['links']
        self.assertEqual((edge['entry_id'], edge['relation']), ('test', '组成'))
        self.assertEqual(edge['records'][0]['occurrence_id'], '7')
