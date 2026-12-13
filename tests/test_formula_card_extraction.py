import json
import unittest
from types import SimpleNamespace

from app.schemas import Block
from extract.formula_card_extraction import (clean_herb_name, clean_shared_dose_expr, split_atomic_clauses,
    expand_shared_doses, compile_formula_cards, parse_formula_card_output, run_formula_card_two_stage_extraction)
from extract.two_stage_continuation import HalfLeafContext


def block(page, line, text, order=0):
    return Block(page_id=page, line_id=line, text=text, source_hash='hash', bbox=[0,0,10,10], reading_order=order)

def card(name='示例汤', line='a', continuation=False, **kw):
    return dict(formula_name=name, name_line_id=line, is_continuation=continuation,
                indications=kw.get('indications', []), effects=kw.get('effects', []),
                contraindications=kw.get('contraindications', []), ingredients=kw.get('ingredients', []))

def ingredient(herb, dose='', expr='', line='b'):
    return dict(herb=herb, dose=dose, shared_dose_expr=expr, line_id=line, dose_line_id='', condition='', canonical_herb_candidate='', canonical_dose_candidate='')

def payload(*cards):
    return dict(formulas=list(cards), non_formula_items=[], unresolved=[])

class FormulaCardTest(unittest.TestCase):
    def test_grouped_doses_and_cross_line_condition(self):
        for text, items in [
            ('甲、乙各二錢，丙一錢', [ingredient('甲'), ingredient('乙', expr='各二錢'), ingredient('丙', '一錢')]),
            ('甲、乙各二錢，丙、丁各一錢', [ingredient('甲'), ingredient('乙', expr='各二錢'), ingredient('丙'), ingredient('丁', expr='各一錢')]),
        ]:
            result = compile_formula_cards(payload(card(ingredients=items)), [block('p','a','示例汤'), block('p','b',text)])
            doses = {t.head: t for t in result.triples if t.relation == '剂量'}
            self.assertEqual(doses['甲'].relation_evidence, doses['乙'].relation_evidence)
            self.assertEqual(doses['甲'].tail, '二钱')
            self.assertEqual(doses['丙'].tail, '一钱')
            self.assertNotEqual(doses['甲'].relation_evidence, doses['丙'].relation_evidence)
            if '丁' in doses: self.assertEqual(doses['丙'].relation_evidence, doses['丁'].relation_evidence)
        item = ingredient('甘草', '二錢'); item.update(dose_line_id='c', condition='若咳')
        result = compile_formula_cards(payload(card(ingredients=[item])), [block('p','a','示例汤'), block('p','b','若咳加甘草'), block('p','c','二錢')])
        for triple in result.triples:
            self.assertEqual(triple.qualifier, '若咳')
            self.assertEqual(triple.condition_evidence[0]['quote'], '若咳')
        self.assertEqual(result.triples[-1].line_id, 'c')

    def test_reject_administration_and_corruption(self):
        for text, dose, reason in [('甘草每服二錢','二錢','administration_dose_not_ingredient'), ('甘草每服一二錢','一二錢','administration_dose_not_ingredient'), ('甘草吹鼻些須','些須','administration_dose_not_ingredient'), ('甘草入分','入分','corrupted_dose_ocr_suspect'), ('甘草五务','五务','corrupted_dose_ocr_suspect')]:
            with self.subTest(text=text):
                result = compile_formula_cards(payload(card(ingredients=[ingredient('甘草',dose)])), [block('p','a','示例汤'), block('p','b',text)])
                self.assertFalse(any(t.relation == '剂量' for t in result.triples))
                self.assertIn(reason, [u['reason'] for u in result.unresolved])
        result = compile_formula_cards(payload(card(ingredients=[ingredient('甘草','二錢')])), [block('p','a','示例汤'), block('p','b','甘草二錢，每服三錢')])
        self.assertTrue(any(t.relation == '剂量' for t in result.triples))
    def test_ocr_equal_parts_and_source_evidence(self):
        for expr in ['务等分', '名等分', '甲乙丙丁等分', ' 各务等分，']:
            with self.subTest(expr=expr):
                self.assertEqual(clean_shared_dose_expr(expr), '等分')
        for expr in ['甲乙丙丁戊等分', '一兩等分', '各二钱等分']:
            with self.subTest(expr=expr):
                self.assertEqual(clean_shared_dose_expr(expr), '')
        blocks = [block('p', 'a', '示例汤'), block('p', 'b', '当归务等分')]
        result = compile_formula_cards(payload(card(ingredients=[ingredient('当归', expr='务等分')])), blocks)
        dose = next(t for t in result.triples if t.relation == '剂量')
        self.assertEqual(dose.tail, '等分')
        evidence = dose.relation_evidence[0]
        self.assertEqual(blocks[1].text[evidence['start']:evidence['end']], evidence['quote'])
        self.assertIn('等分', evidence['quote'])

    def test_backtrack_stops_at_invalid_shared_expr(self):
        xs = expand_shared_doses([ingredient('当归'), ingredient('川芎', expr='已上各五幾'),
                                  ingredient('白芍'), ingredient('甘草', expr='各一兩')])
        self.assertEqual([x['dose'] for x in xs], ['', '', '一兩', '一兩'])
        self.assertEqual(xs[1]['_invalid_shared_dose_expr'], '已上各五幾')
        self.assertEqual(xs[2]['_dose_quote_expr'], '各一兩')

    def test_backtrack_stops(self):
        xs = expand_shared_doses([ingredient('当归','三钱'), ingredient('川芎'), ingredient('白芍',expr='各二钱')])
        self.assertEqual([x['dose'] for x in xs], ['三钱','二钱','二钱'])
        self.assertEqual(xs[1]['_dose_quote_expr'], '各二钱')

    def test_multiple_backtrack_stops(self):
        xs = expand_shared_doses([ingredient('人参','一钱'), ingredient('白术'), ingredient('茯苓','二钱'), ingredient('甘草'), ingredient('陈皮',dose='各五分')])
        self.assertEqual([x['dose'] for x in xs], ['一钱','','二钱','五分','五分'])

    def test_remaining_and_separate_formulas(self):
        xs = expand_shared_doses([ingredient('当归','三钱'), ingredient('川芎'), ingredient('白芍'), ingredient('熟地黄','二钱'), ingredient('甘草',expr='余各一钱')])
        self.assertEqual([x['dose'] for x in xs], ['三钱','一钱','一钱','二钱','一钱'])
        blocks = [block('p','a','示例汤'),block('p','b','当归'),block('p','c','另一汤'),block('p','d','川芎余各一钱'),block('p','e','白芍已上各五钱')]
        result = compile_formula_cards(payload(card(ingredients=[ingredient('当归',line='b')]), card('另一汤','c',ingredients=[ingredient('川芎',expr='余各一钱',line='d'),ingredient('白芍',expr='已上各五钱',line='e')])), blocks)
        self.assertEqual([(t.head,t.tail) for t in result.triples if t.relation=='剂量'], [('川芎','一钱'),('白芍','五钱')])

    def test_clean_and_invalid_shared(self):
        self.assertEqual(clean_shared_dose_expr('各等分'), '等分')
        self.assertEqual(clean_shared_dose_expr('已上各一钱'), '一钱')
        self.assertEqual(clean_shared_dose_expr('一钱'), '一钱')
        b = [block('p','a','示例汤'),block('p','b','当归各')]
        result = compile_formula_cards(payload(card(ingredients=[ingredient('当归',expr='各')])),b)
        self.assertFalse(any(t.relation=='剂量' for t in result.triples))
        self.assertTrue(any(x['reason']=='invalid_shared_dose' for x in result.unresolved))

    def test_herbs_and_clauses(self):
        for x in ['炙甘草','熟地黄','川附子','生黄芪','生甘草','制半夏','炒白术']:
            self.assertEqual(clean_herb_name(x), x)
        for x, expected in [('当归去芦酒洗','当归'),('白芍炒','白芍'),('黄芩(去朽)','黄芩')]: self.assertEqual(clean_herb_name(x), expected)
        text='治痈疽发背、肿毒疼痛兼治疮口不敛'
        self.assertEqual(split_atomic_clauses(text), ['痈疽发背','肿毒疼痛','疮口不敛'])
        blocks=[block('p','a','示例汤'),block('p','b',text)]
        result=compile_formula_cards(payload(card(indications=[{'text':text,'line_id':'b'}])), blocks)
        self.assertEqual(len(result.triples), 3)
        for t in result.triples:
            e=t.relation_evidence[0]; self.assertEqual(blocks[1].text[e['start']:e['end']],e['quote'])

    def test_empty_pronouns_and_isolation(self):
        blocks=[block('p','a','示例汤'),block('p','b','当归三钱，川芎二钱'),block('p','c','此方前方')]
        d=payload(); d['non_formula_items']=[{'text':'论述','kind':'treatise','line_id':'b'}]
        self.assertEqual(compile_formula_cards(d,blocks).status,'success_empty')
        result=compile_formula_cards(payload(card('此方','c'),card('前方','c'),card(ingredients=[ingredient('当归','三钱'),ingredient('川芎','二钱'),ingredient('白芍',line='b'),ingredient('当归',line='invalid')])),blocks)
        self.assertEqual(len(result.unresolved),4)
        self.assertEqual(len(result.triples),4)
        for obj in result.entities+result.triples: self.assertEqual(obj.validate(), [])
        ids={e.entry_id for e in result.entities}; self.assertEqual(ids,{t.entry_id for t in result.triples})

    def test_continuation_gates_and_fenced_json(self):
        data=payload(card('示例汤','a',True,ingredients=[ingredient('当归','三钱')]))
        self.assertEqual(parse_formula_card_output('```json\n'+json.dumps(data,ensure_ascii=False)+'\n```'),data)
        target=[block('p','b','当归三钱')]; context=[block('q','a','示例汤')]
        self.assertEqual(compile_formula_cards(data,target,context_blocks=context).status,'success_empty')
        result=compile_formula_cards(data,target,context_blocks=context,allow_continuation=True)
        self.assertEqual(len(result.triples),2)
        self.assertTrue(all(t.relation_evidence[0]['page_id']=='p' for t in result.triples))
        self.assertEqual(result.triples[0].subject_evidence[0]['page_id'],'q')

    def test_parse_missing_defaults_and_unresolved_objects(self):
        data = {'formulas': [{'formula_name': '示例汤', 'name_line_id': 'a',
                              'ingredients': [{'herb': '当归', 'line_id': 'b'}]}],
                'unresolved': ['待核', {'reason': '待核', 'line_id': 'b'}]}
        parsed = parse_formula_card_output(json.dumps(data, ensure_ascii=False))
        self.assertEqual(parsed['non_formula_items'], [])
        self.assertEqual(parsed['unresolved'], data['unresolved'])
        self.assertEqual(parsed['formulas'][0], card(ingredients=[ingredient('当归')]))
        self.assertEqual(parse_formula_card_output('{}'), payload())
        for bad in [
            {'formulas': None},
            {'unresolved': [42]},
            {'formulas': [{'formula_name': '示例汤', 'name_line_id': 'a', 'is_continuation': 'false'}]},
            {'formulas': [{'formula_name': '示例汤', 'name_line_id': 'a', 'indications': None}]},
            [],
            {'formulas': [None]},
            {'formulas': [{'name_line_id': 'a'}]},
            {'formulas': [{'formula_name': '示例汤'}]},
            {'formulas': [{'formula_name': '示例汤', 'name_line_id': 'a', 'ingredients': [{}]}]},
            {'formulas': [{'formula_name': '示例汤', 'name_line_id': 'a', 'ingredients': [{'herb': '当归'}]}]},
            {'formulas': [{'formula_name': '示例汤', 'name_line_id': 'a', 'ingredients': [{'herb': '当归', 'line_id': 'b', 'dose': 1}]}]},
            {'non_formula_items': [{'text': '论述', 'kind': 'note'}]},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_formula_card_output(json.dumps(bad, ensure_ascii=False))

    def test_parse_ignores_metadata_and_normalizes_optional_values(self):
        data = {'type': 'json_object', 'formulas': [{
            'formula_name': '示例汤', 'name_line_id': 'a', 'metadata': 1,
            'ingredients': [{'herb': '当归', 'line_id': 'b', 'dose': None,
                             'shared_dose_expr': None, 'extra': True}],
            'indications': [{'text': '病证', 'line_id': 'c', 'extra': 'ignored'}],
        }], 'non_formula_items': [
            {'text': '论述', 'line_id': 'd'},
            {'text': '其他', 'kind': 'unknown', 'line_id': 'e', 'extra': 1},
            {'text': '正文', 'kind': 'treatise', 'line_id': 'f'},
        ]}
        parsed = parse_formula_card_output(json.dumps(data, ensure_ascii=False))
        expected = payload(card(ingredients=[ingredient('当归')],
                                indications=[{'text': '病证', 'line_id': 'c'}]))
        expected['non_formula_items'] = [
            {'text': '论述', 'kind': 'note', 'line_id': 'd'},
            {'text': '其他', 'kind': 'note', 'line_id': 'e'},
            {'text': '正文', 'kind': 'treatise', 'line_id': 'f'},
        ]
        self.assertEqual(parsed, expected)

    def test_two_stage_mock_and_closed_non_formula(self):
        class Client:
            def __init__(self, outputs): self.outputs=list(outputs); self.calls=[]
            def chat_result(self,messages,schema):
                self.calls.append(messages)
                return SimpleNamespace(error='',status='success',content=json.dumps(self.outputs.pop(0),ensure_ascii=False))
        prior=[HalfLeafContext('prior',[block('q','x','示例汤')])]
        target=[block('p','a','当归三钱',0),block('p','b','另一汤',1),block('p','c','川芎二钱',2)]
        first=payload(card('另一汤','b',ingredients=[ingredient('川芎','二钱',line='c')]))
        second=payload(card('示例汤','x',True,ingredients=[ingredient('当归','三钱',line='a')]))
        client=Client([first,second])
        result=run_formula_card_two_stage_extraction(target,prior,client=client)
        self.assertTrue(result['stage2_attempted'])
        self.assertEqual(len(result['result'].triples),4)
        self.assertEqual(result['result'].triples[:2],result['stage1_result'].triples)
        self.assertEqual({t.head for t in result['result'].triples if t.relation=='组成'},{'示例汤','另一汤'})
        closed=[HalfLeafContext('prior',[block('q','x','示例汤',0),block('q','y','水煎服',1)])]
        nonformula=[block('p','a','论曰药性各异')]
        empty=payload(); empty['non_formula_items']=[{'text':'论曰药性各异','kind':'treatise','line_id':'a'}]
        client=Client([empty])
        result=run_formula_card_two_stage_extraction(nonformula,closed,client=client)
        self.assertFalse(result['stage2_attempted']); self.assertEqual(result['result'].status,'success_empty')
        self.assertEqual(len(client.calls),1)

    def test_two_stage_preserves_string_unresolved(self):
        outputs = [payload(), payload()]
        for output in outputs:
            output['unresolved'] = ['ocr noise']
        class Client:
            def chat_result(self, messages, schema):
                return SimpleNamespace(error='', status='success',
                                       content=json.dumps(outputs.pop(0)))
        prior = [HalfLeafContext('prior', [block('q', 'x', '示例汤')])]
        target = [block('p', 'a', '当归三钱')]
        result = run_formula_card_two_stage_extraction(target, prior, client=Client())
        expected = {'reason': 'ocr noise', 'block_ref': '', 'evidence': []}
        self.assertTrue(result['stage2_attempted'])
        self.assertEqual(result['stage1_result'].unresolved, [expected])
        self.assertEqual(result['stage2_result'].unresolved, [expected])
        self.assertEqual(result['result'].unresolved, [expected, {**expected, 'stage': 'stage2'}])

    def test_compile_normalizes_unresolved_values(self):
        original = {'evidence': [{'block_ref': 'b'}], 'extra': ['kept']}
        data = payload()
        data['unresolved'] = [original, {'reason': 'existing'}, 42, None]
        result = compile_formula_cards(data, [])
        self.assertEqual(result.unresolved, [
            {**original, 'reason': ''}, {'reason': 'existing'},
            {'reason': '42', 'block_ref': '', 'evidence': []},
            {'reason': 'None', 'block_ref': '', 'evidence': []},
        ])
        result.unresolved[0]['evidence'][0]['block_ref'] = 'changed'
        self.assertEqual(original['evidence'][0]['block_ref'], 'b')
        self.assertNotIn('reason', original)


class EdgeCases(unittest.TestCase):
    def test_shared_dose_uses_occurrence_inside_expression(self):
        blocks=[block('p','a','示例汤'),block('p','b','当归一钱，川芎白芍各一钱')]
        result=compile_formula_cards(payload(card(ingredients=[ingredient('当归','一钱'),ingredient('川芎'),ingredient('白芍',expr='各一钱')])),blocks)
        self.assertEqual(len([t for t in result.triples if t.relation=='剂量']),3)

    def test_continuation_retains_additions_and_contraindications_after_closure(self):
        blocks = [block('p', 'b', '当归三钱水煎服如痛甚加细辛一钱', 0),
                  block('p', 'c', '忌冷物', 1)]
        prior = [block('q', 'a', '示例汤')]
        result = compile_formula_cards(payload(card('示例汤', 'a', True,
            ingredients=[ingredient('当归', '三钱', line='b'), ingredient('细辛', '一钱', line='b')],
            contraindications=[{'text': '忌冷物', 'line_id': 'c'}])),
            blocks, context_blocks=prior, allow_continuation=True)
        self.assertTrue({('组成', '细辛'), ('剂量', '一钱'), ('禁忌', '忌冷物')}
                        <= {(t.relation, t.tail) for t in result.triples})
        self.assertEqual(result.unresolved, [])

    def test_continuation_blocks_new_indication_after_closure(self):
        for text in ['主治新病白芍五钱', '專治新病白芍五钱', '治新病白芍五钱']:
            with self.subTest(text=text):
                blocks = [block('p', 'b', '当归三钱水煎服', 0), block('p', 'c', text, 1)]
                prior = [block('q', 'a', '示例汤')]
                result = compile_formula_cards(payload(card('示例汤', 'a', True,
                    indications=[{'text': '新病', 'line_id': 'c'}],
                    ingredients=[ingredient('当归', '三钱', line='b'), ingredient('白芍', '五钱', line='c')])),
                    blocks, context_blocks=prior, allow_continuation=True)
                self.assertEqual({t.tail for t in result.triples}, {'当归', '三钱'})
                self.assertEqual(len(result.unresolved), 2)

if __name__ == '__main__': unittest.main()
