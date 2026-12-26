"""Field dependency, absence, projection and ambiguity regressions."""
import unittest
from tests.test_semantic_card import layout,row,doc,table,compile_cards
from tests.test_semantic_card_evidence import group, two, run


def links(a):
    return [(t['relation'],t['tail']) for t in a['triples']]


class Fields(unittest.TestCase):
    def test_uncertain_processing_does_not_demote_independently_closed_quantity(self):
        for change in (dict(p='B2:未見之文'),dict(p='B2:酒洗'),dict(why='炮製文字存疑')):
            d=two(p='B2:酒洗')
            d['formulas'][0]['rows'][0].update(change)
            a=run(layout('流光散','青砂銀根酒洗各一錢'),d)
            self.assertEqual([r['dose']['status'] for r in table(a)],['已识别','已识别'])
            self.assertEqual(table(a)[0]['processing']['status'],'待核')
            self.assertEqual(table(a)[1]['processing']['value'],'酒洗')
            self.assertEqual(sum(t['relation']=='剂量' for t in a['triples']),2)
            self.assertEqual(sum(t['relation']=='炮制' for t in a['triples']),1)

    def test_unknown_printed_gap_still_blocks_group(self):
        d=two()
        d['formulas'][0]['rows'][0].update(p='B2:未見之文')
        a=run(layout('流光散','青砂另藥銀根各一錢'),d)
        self.assertEqual([r['dose']['status'] for r in table(a)],['待核','待核'])

    def test_only_dose(self):
        a=run(layout('流光散','碧梗蜜炙難辨'),doc(row(d='?',p='B2:蜜炙')))
        h=table(a)[0]
        self.assertEqual(h['dose']['status'],'待核')
        self.assertEqual(h['field_states']['dose'],'review')
        self.assertEqual(h['field_states']['composition'],'confirmed')
        self.assertEqual(h['field_states']['processing'],'confirmed')
        self.assertEqual([t[0] for t in links(a)],['组成','炮制'])
        self.assertEqual(len(a['graph']['edges']),2)
        self.assertEqual(a['tables'][0]['rows'][1][2],'待核')
        self.assertEqual(a['records']['fields'][h['occurrence_id']]['field_states'],h['field_states'])
        self.assertEqual(h['field_states']['canonical'],'unknown')

    def test_rejected_herb(self):
        a=run(layout('流光散','銀根一錢'),doc(row()))
        self.assertFalse(table(a))
        self.assertFalse(links(a))
        self.assertFalse(any(x['type']=='药材' for x in a['entities']))
        self.assertTrue(a['unresolved'])

    def test_only_processing(self):
        a=run(layout('流光散','碧梗一錢'),doc(row(p='B2:蜜炙')))
        h=table(a)[0]
        self.assertEqual(h['processing']['status'],'待核')
        self.assertEqual(h['field_states']['dose'],'confirmed')
        self.assertEqual([t[0] for t in links(a)],['组成','剂量'])
        self.assertTrue(h['field_reasons']['processing'])

    def test_invalid_local_schema_keeps_herb(self):
        for key in ('d','p','c','op'):
            r=row()
            r[key]=['invalid']
            a=run(layout('流光散','碧梗一錢'),doc(r))
            self.assertEqual(table(a)[0]['herb']['value'],'碧梗')
            self.assertTrue(table(a)[0]['review_fields'])
            if key in ('op','c'): self.assertFalse(links(a))

    def test_doubt_about_dose_keeps_composition(self):
        a=run(layout('流光散','碧梗一錢'),doc(row(why='劑量歸屬存疑')))
        self.assertEqual([t[0] for t in links(a)],['组成'])
        self.assertEqual(table(a)[0]['dose']['status'],'待核')

    def test_operation_not_base(self):
        for op in ('去','換','減','加','下'):
            a=run(layout('流光散','如熱去碧梗一錢'),doc(row(op=op,c='B2:熱')))
            self.assertFalse(links(a))
            self.assertTrue(any(x['type']=='药材' for x in a['entities']))
            self.assertEqual(table(a)[0]['role'],'review')
            self.assertEqual(table(a)[0]['field_states']['composition'],'review')
            self.assertTrue(any(x['type']=='药材' for x in a['graph']['nodes']))

    def test_broken_group_retains_composition(self):
        bad=two()
        bad['formulas'][0]['g'][0]['ids'].append('missing')
        out=run(layout('流光散','青砂銀根各一錢'),bad)
        self.assertEqual([r['dose']['status'] for r in table(out)],['待核']*2)
        self.assertEqual([t[0] for t in links(out)],['组成']*2)

    def test_no_fictitious_processing_or_missing_dose(self):
        a=run(layout('流光散','碧梗三分'),doc(row(d='B2:二兩')))
        self.assertEqual(table(a)[0]['dose']['status'],'待核')
        self.assertFalse(any(t['relation']=='剂量' for t in a['graph']['edges']))

    def test_schema_bad_card_sibling_and_blocked_subject(self):
        d=doc(row(),row('B4:玉砂','B4:三分','2'))
        d['formulas'].append(dict(id='wrong',t='B3:新晴丸',rows='invalid'))
        a=run(layout('流光散','碧梗一錢','新晴丸','玉砂三分'),d)
        self.assertEqual(sum(t['relation']=='组成' for t in a['triples']),1)

class Absence(unittest.TestCase):
    def test_hard_negative(self):
        for text in ('碧梗每服一錢','碧梗右為末每服二錢','碧梗水一盞煎服'):
            a=run(layout('流光散',text),doc(row(d='-')))
            self.assertEqual(table(a)[0]['dose']['status'],'原文未载')
            self.assertEqual(table(a)[0]['field_states']['dose'],'not_recorded')

    def test_tail_disproves_absence(self):
        d=doc(row(d='-'),row('B2:青石','-','2'),row('B3:銀根','B3:各一錢','3'))
        a=run(layout('流光散','碧梗青石','銀根各一錢'),d)
        self.assertTrue(all(r['dose']['status']=='待核' for r in table(a)))
        self.assertEqual(sum(t['relation']=='组成' for t in a['graph']['edges']),3)

    def test_why_overrides_not_recorded(self):
        a=run(layout('流光散','碧梗'),doc(row(d='-',why='用量存疑')))
        self.assertEqual(table(a)[0]['dose']['status'],'待核')
        self.assertEqual(len(links(a)),1)

    def test_unresolved_does_not_spread(self):
        for structured in (False,True):
            d=doc(row(d='-'))
            d['formulas'].append(dict(id='F2',t='B3:新晴散',rows=[row('B4:碧梗','-')]))
            if structured:
                d['uncertainty']=[dict(formula_id='F1',ingredient_id='1',field='dose',reason='unclear',evidence='B2:碧梗')]
            else: d['unresolved']=['B2:碧梗劑量歸屬不明']
            a=run(layout('流光散','碧梗每服二錢','新晴散','碧梗每服三錢'),d)
            self.assertEqual([r['dose']['status'] for r in table(a)],['待核','原文未载'])

    def test_unbound_generic_note_does_not_spread(self):
        d=doc(row(d='-'),row('B2:青石','-','2'))
        d['unresolved']=['卷首殘缺劑量不明']
        a=run(layout('流光散','碧梗青石每服三分'),d)
        self.assertEqual([r['dose']['status'] for r in table(a)],['原文未载']*2)

    def test_structured_group_warning(self):
        d=two()
        d['uncertainty']=[dict(formula_id='F1',group_id='g',field='members',reason='unclear')]
        a=run(layout('流光散','青砂銀根各一錢'),d)
        self.assertTrue(all(r['dose']['status']=='待核' for r in table(a)))
        self.assertEqual([t[0] for t in links(a)],['组成']*2)

    def test_no_open_suffix_claim(self):
        from extract.semantic_card.compiler import Compiler
        c=Compiler(layout('流光散','碧梗','青石各三分'),version='v4')
        c.ingest(doc(row(d='-')),(0,0,2,2))
        self.assertEqual(table(c.finish())[0]['dose']['status'],'待核')


class ClosedEvidence(unittest.TestCase):
    def test_schema_does_not_swallow_uncertainty(self):
        d=doc(row(d='-'))
        d['unresolved']='B2:碧梗劑量存疑'
        self.assertEqual(table(run(layout('流光散','碧梗'),d))[0]['dose']['status'],'待核')
        d=doc(row(d='-',uncertainty={'field':'dose'}))
        self.assertEqual(table(run(layout('流光散','碧梗'),d))[0]['dose']['status'],'待核')

    def test_literal_negative_consistency(self):
        for suffix in ('未載','未载','原文未註'):
            d=doc(row(d='-'))
            d['unresolved']=['B2:碧梗劑量'+suffix]
            self.assertEqual(table(run(layout('流光散','碧梗每服三錢'),d))[0]['dose']['status'],'原文未载')
            d['unresolved']=['B2:碧梗劑量存疑或原文未載']
            self.assertEqual(table(run(layout('流光散','碧梗每服三錢'),d))[0]['dose']['status'],'待核')

    def test_repair_exact_positive(self):
        for text in ('碧梗一錢','碧梗一錢每服五分'):
            a=run(layout('流光散',text),doc(row(d='-')))
            self.assertEqual(table(a)[0]['dose']['value'],'一錢')
            self.assertFalse(a['records']['herbs'][0]['absence_evidence'])
            self.assertTrue(any(x['change']=='adjacent_verbatim_amount' for x in a['amendments']))

    def test_unclear_is_not_positive_or_absent(self):
        for text in ('碧梗一錢','碧梗'):
            d=doc(row(d='-'))
            d['unresolved']=['B2:碧梗劑量未明']
            self.assertEqual(table(run(layout('流光散',text),d))[0]['dose']['status'],'待核')
        for text in ('碧梗各二分','碧梗三分又二分','碧梗青石各一錢','碧梗半錢或三分'):
            self.assertEqual(table(run(layout('流光散',text),doc(row(d='-'))))[0]['dose']['status'],'待核')

    def test_explicit_doubt_dominates_annotation(self):
        l=layout('流光散',[('large','青砂銀根'),('dual_right','各一'),('dual_left','錢')])
        for suffix in ('疑','不確定','待核','可能','或為前味','未明'):
            d=two()
            d['unresolved']=['B2:銀根劑量歸屬'+suffix]
            self.assertTrue(all(h['dose']['status']=='待核' for h in table(run(l,d))))

    def test_bare_scope_question_requires_closed_tracks(self):
        d=two()
        d['unresolved']=['B2:銀根劑量歸屬']
        for l in [layout('流光散','青砂銀根各一錢'),
                  layout('流光散',[('large','紫枝青砂銀根'),('dual_right','各一'),('dual_left','錢')])]:
            self.assertTrue(all(h['dose']['status']=='待核' for h in table(run(l,d))))
        l=layout('流光散',[('large','青砂銀根'),('dual_right','各一'),('dual_left','錢')])
        out=run(l,d)
        self.assertTrue(all(h['dose']['status']=='已识别' for h in table(out)))
        self.assertEqual(table(out)[1]['resolved_checks'][0]['scope'],(7,10))

