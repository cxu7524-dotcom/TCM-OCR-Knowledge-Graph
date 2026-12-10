import copy
import unittest

from app.schemas import Block
from graph.book_aggregate import (ProvenanceResolver, aggregate_continuations,
                                  aggregate_unresolved, resolve_page_sources)


def page(pid, no, book='b', texts=(), extraction=None, audits=None):
    blocks = [Block(page_id=pid, line_id='l' + str(i), block_ref='shared' if i == 0 else 'r' + str(i),
                    bbox=[i * 10, 1, i * 10 + 8, 9], text=text,
                    reading_order=i, source_hash=pid + '-hash')
              for i, text in enumerate(texts)]
    return {'page': {'page_id': pid, 'page_no': no, 'book_id': book,
                     'is_demo': False, 'source_hash': pid + '-page'},
            'blocks': blocks, 'formula_extraction': extraction, 'unresolved': audits or []}


def hint(reason, ref='shared', text='原文'):
    return {'reason': reason, 'passage': {'sources': [{'block_ref': ref, 'text': text}]}}


class BookAggregateTests(unittest.TestCase):
    def test_page_isolation_and_segment_context(self):
        a, b = page('a', 1, texts=['甲原文', '乙原文']), page('b', 2, texts=['别页'])
        snap = {'pages': [a, b]}
        field = {'source': {'sources': [{'block_ref': 'shared', 'text': '甲', 'block_raw_range': [0, 1]},
                                        {'block_ref': 'r1', 'bbox': [20, 2, 24, 8], 'text': '乙'}]},
                 'evidence_context': {'sources': [{'block_ref': 'r1', 'text': '乙原文', 'normalized_range': [1, 4]}]}}
        ev = resolve_page_sources(snap, 'a', field)
        self.assertEqual([x['quote'] for x in ev], ['甲', '乙', '乙原文'])
        self.assertEqual([x['scope'] for x in ev], ['field', 'field', 'context'])
        self.assertEqual(ev[1]['bbox'], [20, 2, 24, 8])
        self.assertEqual(ev[2]['normalized_range'], [1, 4])
        self.assertEqual(ev[0]['source_hash'], 'a-hash')
        self.assertEqual(resolve_page_sources(snap, 'b', {'block_ref': 'shared'})[0]['quote'], '别页')
        missing = resolve_page_sources(snap, 'a', {'block_ref': 'only-b'})[0]
        self.assertEqual((missing['bbox'], missing['location_status']), (None, 'page'))
        foreign = {'page_id': 'b', 'block_ref': 'shared', 'line_id': 'l0', 'bbox': [1, 1, 2, 2]}
        self.assertEqual(resolve_page_sources(snap, 'a', foreign), [])
        self.assertEqual(resolve_page_sources(snap, 'a', {'page_id': 'b', 'sources': [foreign]}), [])
        self.assertEqual(resolve_page_sources(snap, 'a', {'line_id': 'l1'})[0]['quote'], '乙原文')
        a['blocks'][0].bbox = [0, 0, 0, 0]
        self.assertEqual(resolve_page_sources(snap, 'a', {'block_ref': 'shared'})[0]['location_status'], 'page')

    def test_segment_box_takes_precedence_and_preserves_ranges(self):
        snap = {'pages': [page('a', 1, texts=['甲乙丙丁'])]}
        source = {'block_ref': 'shared', 'bbox': [0, 1, 8, 9],
                  'segment_bbox': [2, 2, 4, 8], 'block_raw_range': [1, 3],
                  'normalized_range': [1, 3]}
        result = resolve_page_sources(snap, 'a', source)[0]
        self.assertEqual(result['bbox'], [2, 2, 4, 8])
        self.assertEqual(result['quote'], '乙丙')
        self.assertEqual(result['block_raw_range'], [1, 3])
        self.assertEqual(result['normalized_range'], [1, 3])
        source['segment_bbox'] = [2, 2, 2, 8]
        self.assertEqual(resolve_page_sources(snap, 'a', source)[0]['bbox'], [0, 1, 8, 9])

    def test_audit_order_and_original_evidence(self):
        evidence = [{'block_ref': 'shared', 'quote': '字'}, {'block_ref': 'r1', 'quote': '文'}]
        a = page('a', 1, texts=['字', '文'], audits=[{'reason': '一', 'evidence': evidence}, {'reason': '二', 'line_id': 'l1'}])
        b = page('b', 2, texts=['别'], audits=[{'reason': '三', 'line_id': 'l0'}])
        snap = {'pages': [b, a]}
        original = copy.deepcopy(snap)
        rows = aggregate_unresolved(snap)
        self.assertEqual([r['reason'] for r in rows], ['三', '一', '二'])
        self.assertEqual(rows[1]['evidence'], evidence)
        self.assertEqual([e['quote'] for e in rows[1]['evidences']], ['字', '文'])
        self.assertEqual(snap, original)

    def test_continuation_only_adjacent_current_order_same_book(self):
        a = page('a', 1, texts=['方名'], extraction={'continuation_hints': [hint('页尾有方名但尚未看到组方')]})
        b = page('b', 2, texts=['药味'], extraction={'continuation_hints': [hint('页首有配伍文字但没有本页起方')]})
        snap = {'pages': [a, b]}
        self.assertEqual(len(aggregate_continuations(snap)), 1)
        for pages in ([b, a], [a, page('gap', 3, texts=['药'], extraction=b['formula_extraction'])],
                      [a, page('other', 2, book='other', texts=['药'], extraction=b['formula_extraction'])],
                      [a, page('middle', 5), b]):
            self.assertEqual(aggregate_continuations({'pages': pages}), [])
        b['formula_extraction'] = {'continuation_hints': []}
        self.assertEqual(aggregate_continuations(snap), [])

    def test_historical_fallback_and_head_audit(self):
        a = page('a', 1, texts=['桂枝湯'])
        b = page('b', 2, texts=['甘草一錢桂枝二錢'])
        snap = {'pages': [a, b]}
        original = copy.deepcopy(snap)
        result = aggregate_continuations(snap)
        self.assertTrue(result)
        self.assertEqual(result[0]['previous_evidences'][0]['quote'], '桂枝湯')
        self.assertEqual(result[0]['next_evidences'][0]['quote'], '甘草一錢桂枝二錢')
        self.assertEqual(snap, original)
        b['blocks'][0].text_norm = ''
        self.assertTrue(aggregate_continuations(snap))
        self.assertEqual(b['blocks'][0].text_norm, '')
        b['blocks'][0].text_norm = '无关正文'
        self.assertFalse(aggregate_continuations(snap))
        b['formula_extraction'] = {'continuation_hints': []}
        b['unresolved'] = [{'reason': '本页此前没有主体（疑似跨页续文），不强行归属', 'line_id': 'l0'}]
        self.assertTrue(aggregate_continuations({'pages': [a, b]}))
        b['blocks'] = page('b', 2, texts=['一', '二', '三'])['blocks']
        b['unresolved'][0]['line_id'] = 'l2'
        self.assertFalse(aggregate_continuations({'pages': [a, b]}))

    def test_formula_tail_and_explicit_empty_hints(self):
        a = page('a', 1, texts=['方'], extraction={'continuation_hints': [], 'formulas': [
            {'continuation': '可能续页', 'context': {'sources': [{'block_ref': 'shared', 'text': '方'}]}}]})
        b = page('b', 2, texts=['药'], extraction={'continuation_hints': [hint('页首有配伍文字')]})
        self.assertTrue(aggregate_continuations({'pages': [a, b]}))
        a['formula_extraction']['formulas'][0]['continuation'] = '未见续页迹象'
        self.assertFalse(aggregate_continuations({'pages': [a, b]}))


if __name__ == '__main__':
    unittest.main()

class FormulaAggregateTests(unittest.TestCase):
    @staticmethod
    def field(value, ref, length=None, status='已识别'):
        return {'value': value, 'status': status, 'source': {'sources': [
            {'block_ref': ref, 'block_raw_range': [0, len(value) if length is None else length]}]}}

    def test_groups_independent_unnamed_and_differences(self):
        from graph.book_aggregate import aggregate_formulas
        a = page('a', 1, texts=['桂枝湯', '桂枝', '三两', '桂枝汤', '桂枝', '二两'])
        def formula(name, herb, dose):
            return {'name_field': self.field(a['blocks'][name].text, a['blocks'][name].block_ref),
                    'rows': [{'herb': self.field(a['blocks'][herb].text, a['blocks'][herb].block_ref),
                              'dose': self.field(a['blocks'][dose].text, a['blocks'][dose].block_ref)}]}
        a['formula_extraction'] = {'formulas': [formula(0, 1, 2), formula(3, 4, 5),
            {'name_field': {'value': '无名方', 'status': '无名方'}, 'rows': formula(0, 1, 2)['rows']},
            {'name_field': {'value': '无名方', 'status': '无名方'}, 'rows': formula(3, 4, 5)['rows']}]}
        snap = {'pages': [a]}
        before = copy.deepcopy(snap)
        groups = aggregate_formulas(snap)
        self.assertEqual(len(groups), 3)
        self.assertEqual(groups[0]['aliases'], ['桂枝湯', '桂枝汤'])
        self.assertEqual(len(groups[0]['entries']), 2)
        self.assertEqual(groups[0]['differences'][0]['type'], 'composition')
        self.assertTrue(groups[0]['has_conflict'])
        self.assertEqual([d['type'] for d in groups[0]['differences']], ['composition'])
        self.assertNotEqual(groups[1]['entries'][0]['entry_id'], groups[2]['entries'][0]['entry_id'])
        self.assertEqual(groups, aggregate_formulas(snap))
        self.assertEqual(before, snap)

    def test_printed_text_strict_duplicate_and_context(self):
        from graph.book_aggregate import aggregate_formulas
        a = page('a', 1, texts=['方名', '药名', '剂量', '桂枝汤', '桂枝', '三两'])
        refs = [b.block_ref for b in a['blocks']]
        a['page']['tables'] = [{'table_id': 't', 'rows': [['方名', '药名', '剂量'], ['桂枝汤', '桂枝', '三两']],
                                'cell_refs': [refs[:3], refs[3:]]}]
        f = {'name_field': self.field('桂枝汤', refs[3]), 'rows': [
            {'herb': self.field('桂枝', refs[4]), 'dose': self.field('三两', refs[5])}]}
        a['formula_extraction'] = {'formulas': [f]}
        result = aggregate_formulas({'pages': [a]})
        self.assertEqual(len(result[0]['entries']), 1)
        self.assertEqual(len(result[0]['entries'][0]['raw_records']), 2)
        f['rows'][0]['dose'] = {'value': '三两', 'status': '已识别', 'evidence_context': {'sources': [{'block_ref': refs[5]}]}}
        result = aggregate_formulas({'pages': [a]})
        self.assertEqual(len(result[0]['entries']), 2)
        self.assertEqual(result[0]['entries'][1]['composition'][0]['dose']['scope'], 'context')

    def test_processing_and_fact_evidence_mismatch(self):
        from app.schemas import Entity, Triple
        from graph.book_aggregate import aggregate_formulas
        a = page('a', 1, texts=['桂枝汤', '桂枝', '三两', '炙', '治伤寒'])
        refs = [b.block_ref for b in a['blocks']]
        a['formula_extraction'] = {'formulas': [{'name_field': self.field('桂枝汤', refs[0]),
            'rows': [{'herb': self.field('桂枝', refs[1]), 'dose': self.field('三两', refs[2]),
                      'processing': self.field('炙', refs[3])}]}]}
        a['entities'] = [Entity(page_id='a', type='方剂', name='桂枝汤', entry_id='anchor', block_ref=refs[0])]
        a['triples'] = [Triple(page_id='a', head='桂枝汤', relation='主治', tail='伤寒', entry_id='anchor',
                               qualifier='外感', relation_evidence=[{'block_ref': refs[4], 'quote': '治伤寒'}]),
                        Triple(page_id='a', head='桂枝汤', relation='禁忌', tail='虚寒', entry_id='anchor',
                               relation_evidence=[{'block_ref': refs[4], 'quote': '虚寒'}])]
        entry = aggregate_formulas({'pages': [a]})[0]['entries'][0]
        self.assertEqual(entry['composition'][0]['processing']['value'], '炙')
        self.assertEqual([f['value'] for f in entry['facts']], ['伤寒'])
        self.assertEqual(entry['facts'][0]['qualifier'], '外感')

    def test_dose_normalization_conditions_and_conflict(self):
        from graph.book_aggregate import aggregate_formulas
        a = page('a', 1, texts=['桂枝汤', '桂枝', '三两', '三兩', '二两', '发热', '恶寒'])
        refs = [b.block_ref for b in a['blocks']]
        def row(dose, condition=None):
            result = {'herb': self.field('桂枝', refs[1]), 'dose': self.field(dose, refs[{'三两': 2, '三兩': 3, '二两': 4}[dose]])}
            if condition:
                result['qualifier'] = self.field(condition, refs[5 if condition == '发热' else 6])
            return result
        formula = {'name_field': self.field('桂枝汤', refs[0]), 'rows': [row('三两'), row('三兩')]}
        a['formula_extraction'] = {'formulas': [formula]}
        self.assertFalse(aggregate_formulas({'pages': [a]})[0]['has_conflict'])
        formula['rows'] = [row('三两', '发热'), row('二两', '恶寒')]
        group = aggregate_formulas({'pages': [a]})[0]
        self.assertFalse(group['has_conflict'])
        self.assertEqual(group['entries'][0]['composition'][0]['qualifier_evidences'][0]['quote'], '发热')
        formula['rows'] = [row('三两'), row('二两')]
        group = aggregate_formulas({'pages': [a]})[0]
        self.assertTrue(group['has_conflict'])
        self.assertEqual([d['type'] for d in group['differences']], ['dose_conflict'])

    def test_multisegment_name_and_trusted_composition(self):
        from graph.book_aggregate import aggregate_formulas
        a = page('a', 1, texts=['桂枝', '汤', '桂枝湯', '桂枝', '三两', '甘草', '二两', '各三两'])
        refs = [b.block_ref for b in a['blocks']]
        name = {'value': '桂枝汤', 'status': '已识别', 'source': {'sources': [
            {'block_ref': refs[0]}, {'block_ref': refs[1]}]}}
        def row(herb, dose):
            return {'herb': self.field(a['blocks'][herb].text, refs[herb]),
                    'dose': self.field(a['blocks'][dose].text, refs[dose])}
        first = {'name_field': name, 'rows': [row(3, 4), row(5, 6)]}
        second = {'name_field': self.field('桂枝湯', refs[2]), 'rows': [row(5, 6), row(3, 4)]}
        a['formula_extraction'] = {'formulas': [first, second]}
        group = aggregate_formulas({'pages': [a]})[0]
        self.assertEqual(len(group['entries']), 2)
        self.assertFalse(group['has_conflict'])
        self.assertEqual(group['differences'], [])
        first['rows'][0]['dose'] = {'value': '三两', 'status': '已识别', 'shared': True,
                                    'source': {'sources': [{'block_ref': refs[7]}]}}
        self.assertFalse(aggregate_formulas({'pages': [a]})[0]['has_conflict'])
        name['source']['sources'][1]['block_ref'] = 'missing'
        self.assertEqual(len(aggregate_formulas({'pages': [a]})), 2)

    def test_untrusted_composition_does_not_create_difference(self):
        from graph.book_aggregate import aggregate_formulas
        a = page('a', 1, texts=['桂枝汤', '桂枝', '三两', '二两'])
        refs = [b.block_ref for b in a['blocks']]
        def formula(dose):
            return {'name_field': self.field('桂枝汤', refs[0]), 'rows': [
                {'herb': self.field('桂枝', refs[1]), 'dose': dose}]}
        bad = self.field('二两', refs[2])
        a['formula_extraction'] = {'formulas': [formula(self.field('三两', refs[2])), formula(bad)]}
        group = aggregate_formulas({'pages': [a]})[0]
        self.assertFalse(group['has_conflict'])
        self.assertEqual(group['differences'], [])
        bad['source']['sources'] = [{'block_ref': refs[3]}, {'block_ref': 'missing'}]
        group = aggregate_formulas({'pages': [a]})[0]
        self.assertFalse(group['has_conflict'])
        self.assertEqual(group['differences'], [])

    def test_printed_condition_column(self):
        from graph.book_aggregate import aggregate_formulas
        a = page('a', 1, texts=['方名', '药名', '剂量', '条件', '桂枝汤', '桂枝', '三两', '发热',
                               '桂枝', '二两', '恶寒'])
        refs = [b.block_ref for b in a['blocks']]
        a['page']['tables'] = [{'table_id': 't',
            'rows': [['方名', '药名', '剂量', '条件'], ['桂枝汤', '桂枝', '三两', '发热'], ['', '桂枝', '二两', '恶寒']],
            'cell_refs': [refs[:4], refs[4:8], ['', *refs[8:11]]]}]
        group = aggregate_formulas({'pages': [a]})[0]
        self.assertFalse(group['has_conflict'])
        self.assertEqual(group['entries'][0]['composition'][1]['qualifier'], '恶寒')
        self.assertEqual(group['entries'][0]['composition'][1]['qualifier_evidences'][0]['quote'], '恶寒')


class BookGraphTests(unittest.TestCase):
    def test_original_spellings_and_mixed_provenance(self):
        from app.schemas import Entity
        from graph.book_aggregate import aggregate_entities, aggregate_graph
        a = page('a', 1, texts=['當歸', '当归'])
        b = page('b', 1, book=None, texts=['當歸'])
        b['page']['is_demo'] = True
        for item in (a, b):
            item['entities'] = [Entity(page_id=item['page']['page_id'], type='药材', name='当归',
                                       block_ref=block.block_ref) for block in item['blocks']]
        snap = {'pages': [a, b]}
        before = copy.deepcopy(snap)
        entities = aggregate_entities(snap)
        self.assertEqual(len(entities), 1)
        self.assertEqual((entities[0]['name'], entities[0]['weight']), ('當歸', 3))
        self.assertEqual(set(entities[0]['aliases']), {'當歸', '当归'})
        self.assertEqual([e['is_demo'] for e in entities[0]['evidences']], [False, False, True])
        graph = aggregate_graph(snap)
        self.assertEqual(graph['page_ids'], ['a', 'b'])
        self.assertFalse(graph['is_demo'])
        self.assertEqual(snap, before)

    def test_dose_scope_conflicts_and_conditions(self):
        from graph.book_aggregate import aggregate_graph
        a = page('a', 1, texts=['桂枝汤', '桂枝', '三两', '二两', '甘草', '一两', '日', '夜'])
        refs = [b.block_ref for b in a['blocks']]
        f = FormulaAggregateTests.field
        def row(herb, dose, condition=''):
            result = {'herb': f(a['blocks'][herb].text, refs[herb]),
                      'dose': f(a['blocks'][dose].text, refs[dose])}
            if condition:
                i = 6 if condition == '日' else 7
                result['qualifier'] = f(condition, refs[i])
            return result
        def formula(rows):
            return {'name_field': f('桂枝汤', refs[0]), 'rows': rows}
        a['formula_extraction'] = {'formulas': [formula([row(1, 2), row(4, 5)]), formula([row(1, 3)])]}
        graph = aggregate_graph({'pages': [a]})
        dose_links = [l for l in graph['links'] if l['relation'] == '剂量']
        self.assertEqual(len(dose_links), 3)
        self.assertEqual(len({l['scope'] for l in dose_links}), 2)
        self.assertFalse(graph['stats']['conflicts'])
        a['formula_extraction']['formulas'] = [formula([row(1, 2), row(1, 3), row(4, 5)])]
        graph = aggregate_graph({'pages': [a]})
        self.assertEqual(len(graph['stats']['conflicts']), 1)
        self.assertEqual(len(graph['stats']['conflicts'][0]['rows']), 2)
        a['formula_extraction']['formulas'] = [formula([row(1, 2, '日'), row(1, 3, '夜')])]
        self.assertFalse(aggregate_graph({'pages': [a]})['stats']['conflicts'])

    def test_triples_scope_and_multiple_evidence(self):
        from app.schemas import Triple
        from graph.book_aggregate import aggregate_graph
        a = page('a', 1, texts=['桂枝三两', '桂枝二两'])
        b = page('b', 1, book='other', texts=['桂枝三两'])
        def triple(item, ref, entry='same', qualifier=''):
            return Triple(page_id=item['page']['page_id'], head='桂枝', relation='剂量', tail='三两',
                          entry_id=entry, qualifier=qualifier, relation_evidence=[{'block_ref': ref}])
        a['triples'] = [triple(a, 'shared'), triple(a, 'r1'), triple(a, 'shared', qualifier='日'),
                        triple(a, 'shared', entry=''), triple(a, 'shared', entry='')]
        b['triples'] = [triple(b, 'shared')]
        graph = aggregate_graph({'pages': [a, b]}, formulas=[])
        self.assertEqual(sorted(l['weight'] for l in graph['links']), [1, 1, 1, 1, 2])
        merged = next(l for l in graph['links'] if l['weight'] == 2)
        self.assertEqual(len(merged['evidences']), 2)
        self.assertEqual(len(merged['records']), 2)
        self.assertFalse(graph['stats']['conflicts'])


    def test_vocabulary_nodes_are_connected_and_scopes_are_preserved(self):
        from graph.book_aggregate import aggregate_graph
        a = page('a', 7, texts=['甲方', '乙方', '甘草', '一钱', '二钱'])
        refs = [b.block_ref for b in a['blocks']]
        f = FormulaAggregateTests.field
        a['entities'] = [{'name': '甘草', 'type': '药材', 'block_ref': refs[2]},
                         {'name': '甘草', 'type': '方剂', 'block_ref': refs[2]}]
        a['formula_extraction'] = {'formulas': [
            {'name_field': f(a['blocks'][i].text, refs[i]), 'rows': [
                {'herb': f('甘草', refs[2]), 'dose': f(a['blocks'][i + 3].text, refs[i + 3])}]}
            for i in (0, 1)]}
        a['triples'] = [{'head': '甲方', 'relation': '组成', 'tail': '甘草',
                          'entry_id': 'x', 'relation_evidence': [{'block_ref': refs[2]}]}]
        graph = aggregate_graph({'pages': [a]})
        herbs = [n for n in graph['nodes'] if n['label'] == '甘草' and n['type'] == '药材']
        self.assertEqual(len(herbs), 1)
        herb = herbs[0]
        self.assertEqual(len([l for l in graph['links'] if l['relation'] == '组成' and l['target'] == herb['id']]), 3)
        doses = [l for l in graph['links'] if l['relation'] == '剂量']
        self.assertEqual(len({l['scope'] for l in doses}), 2)
        self.assertTrue(all(l['source'] == herb['id'] and l['page_nos'] == [7] for l in doses))
        self.assertEqual(herb['page_nos'], [7])
        self.assertFalse(any(n['label'] == '甘草' and n['type'] == '实体' for n in graph['nodes']))

    def test_historical_unlocated_dose_keeps_page_evidence(self):
        from graph.book_aggregate import aggregate_graph
        a = page('a', 9)
        a['triples'] = [{'head': '甘草', 'relation': '剂量', 'tail': '一钱',
                          'quote': '甘草一钱', 'source_hash': 'original-hash', 'is_demo': True}]
        graph = aggregate_graph({'pages': [a]}, formulas=[])
        link = graph['links'][0]
        self.assertEqual(link['page_nos'], [9])
        ev = link['evidences'][0]
        self.assertEqual((ev['quote'], ev['source_hash'], ev['location_status']),
                         ('甘草一钱', 'original-hash', 'page'))
        self.assertTrue(ev['record_is_demo'])
        self.assertFalse(ev['page_is_demo'])
        self.assertFalse(graph['stats']['conflicts'])

    def test_explicit_triple_dose_conflicts_require_supported_conditions(self):
        from graph.book_aggregate import aggregate_graph
        a = page('a', 4, texts=['甘草一钱', '甘草二钱', '日服', '夜服'])
        def triple(ref, tail, condition='', cond_ref=''):
            return {'head': '甘草', 'relation': '剂量', 'tail': tail, 'entry_id': 'entry',
                    'qualifier': condition, 'relation_evidence': [{'block_ref': ref}],
                    'condition_evidence': [{'block_ref': cond_ref}] if cond_ref else []}
        a['triples'] = [triple('shared', '一钱'), triple('r1', '二钱')]
        graph = aggregate_graph({'pages': [a]}, formulas=[])
        conflict = graph['stats']['conflicts'][0]
        self.assertEqual(len(conflict['rows']), 2)
        self.assertEqual(len(conflict['evidences']), 2)
        a['triples'] = [triple('shared', '一钱', '日服', 'r2'), triple('r1', '二钱', '夜服', 'r3')]
        self.assertFalse(aggregate_graph({'pages': [a]}, formulas=[])['stats']['conflicts'])
        a['triples'][1]['qualifier'] = '日服'
        self.assertFalse(aggregate_graph({'pages': [a]}, formulas=[])['stats']['conflicts'])
        a['triples'][1]['entry_id'] = ''
        self.assertFalse(aggregate_graph({'pages': [a]}, formulas=[])['stats']['conflicts'])
