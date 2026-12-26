"""Evidence first: verify positive repairs and near misses on synthetic material."""
from copy import deepcopy
import unittest
from tests.test_semantic_card import compile_cards, Compiler, layout, doc, row, table
from extract.semantic_card.fusion import combine, rules_to_cards, facts, disagreement


def third(l,d):
    return compile_cards(l,d,version='v3')

def merged(l,model,rule,policy='guard'):
    c=Compiler(l,version='v3')
    c.ingest(model)
    return combine(c,rule,policy).finish()

def group(rows=('2','3'),q='B2:各一錢'):
    return [dict(i='g',q=q,m='各',v='一錢',ids=list(rows))]

class Boundaries(unittest.TestCase):
    def test_statement_for_herb_outside_lexicon(self):
        a=third(layout('流光散','碧梗一錢'),doc(row()))
        self.assertEqual(a['records']['herbs'][0]['raw_herb'],'碧梗')
        self.assertFalse(a['records']['herbs'][0]['canonical_herb_candidate'])
    def test_track_crossing(self):
        a=third(layout('流光散',[('large','碧梗'),('dual_right','一'),('dual_left','錢')]),doc(row(d='B2.S2:一錢')))
        self.assertEqual(len(table(a)[0]['dose']['source']['sources']),2)
    def test_wrong_track_unrepaired(self):
        a=third(layout('流光散',[('large','碧梗'),('dual_right','一'),('dual_left','錢')]),doc(row(d='B2.S1:一錢')))
        self.assertFalse(table(a))
    def test_part(self):
        a=third(layout('流光散',[('large','青子'),('dual_right','肉'),('dual_left','煨一錢')]),
                doc(row('B2:青子',p='B2:肉煨')))
        self.assertEqual([(x['herb']['value'],x['processing']['value']) for x in table(a)],[('青子肉','煨')])
    def test_long_annotation_gap(self):
        x=doc(row(p='B2:洗淨|B3:焙乾',d='B3:一錢'))
        for inner,kind,ok in [('文火慢烘','dual_left',True),('銀葉','large',False),('銀葉二錢','dual_left',False)]:
            a=third(layout('流光散',[('large','碧梗'),('dual_right','洗淨'),(kind,inner)],[('single_track','焙乾一錢')]),x)
            self.assertEqual(bool(table(a)),ok)
            if ok:self.assertEqual(table(a)[0]['processing']['value'],'洗淨文火慢烘焙乾')
    def test_condition(self):
        a=third(layout('流光散','如寒加碧梗等','分'),doc(row(c='B2:如寒|B3:分',op='加',d='-')))
        self.assertEqual(table(a)[0]['condition']['value'],'寒')
        self.assertEqual(table(a)[0]['dose']['value'],'等分')
    def test_abstention_preserved(self):
        a=third(layout('流光散','如寒加碧梗等分'),doc(row(c='B2:如寒',op='加',d='?')))
        self.assertFalse(table(a))
    def test_only_supported_atoms(self):
        a=third(layout('流光散治寒熱有奇功身痛','碧梗一錢'),
                doc(row(),a=[dict(k='主治',q='B1:寒熱|B1:身痛',atoms=['寒熱','身痛','無原文'])]))
        self.assertEqual([x['value'] for x in a['formulas'][0]['attributes']],['寒熱','身痛'])
        self.assertTrue(any(v['reason']=='unassigned_atom' for v in a['audit']))
    def test_malformed_annotation_retains_exclusion(self):
        d=doc(row())
        d['notes']=[dict(k='引用',q='B2:碧梗一錢',comment='foreign_key'),dict(k=[],q='')]
        self.assertFalse(table(third(layout('流光散','碧梗一錢'),d)))
        self.assertEqual(len(table(third(layout('流光散','碧梗一錢'),dict(d,notes=[d['notes'][1]])))),1)
    def test_title_is_a_serving(self):
        x=third(layout('每服二三丸白湯送下','碧梗一錢'),doc(row(),t='B1:三丸白湯'))
        self.assertFalse(x['formulas'])
    def test_enlarge_only_gapless_group(self):
        d=doc(row(d='-'),row('B2:銀葉','@g','2'),row('B2:紅根','@g','3'),g=group())
        for gap,n in [('',3),('右件',2),('二兩',2)]:
            a=third(layout('流光散','碧梗'+gap+'銀葉紅根各一錢'),d)
            self.assertEqual(sum(bool(x['dose']['shared']) for x in table(a)),n if gap!='右件' else 0)
    def test_split_unit_requires_single_paired_track(self):
        g=group(q='B2.S2:各一')
        g[0]['v']='一'
        d=doc(row('B2:銀葉','@g','2'),row('B2:紅根','@g','3'),g=g)
        for kind,text,accept in [('dual_left','錢',True),('dual_left','錢服',False),('large','錢',False)]:
            l=layout('流光散',[('large','銀葉紅根'),('dual_right','各一'),(kind,text)])
            x=third(l,d)
            self.assertEqual(bool(table(x)),accept)
            if accept:self.assertEqual(table(x)[0]['dose']['value'],'一錢')
    def test_malformed_amount(self):
        self.assertFalse(table(third(layout('流光散','碧梗細研一錢'),doc(row(d='B2:細研一錢')))))
    def test_unconfirmed_conditional_operation(self):
        self.assertFalse(table(third(layout('流光散','如寒去碧梗一錢'),doc(row(c='B2:寒',op='加')))))
    def test_partial_group_never_becomes_singleton(self):
        c=Compiler(layout('流光散','銀葉','紅根各一錢'),version='v3')
        c.ingest(doc(row('B2:銀葉','@g','2'),row('B3:紅根','@g','3'),g=group(q='B3:各一錢')),(0,0,2,3))
        self.assertFalse(table(c.finish()))
    def test_group_wrong_order(self):
        d=doc(row('B2:銀葉','@g','2'),row('B2:紅根','@g','3'),g=group())
        for text in ['紅根銀葉各一錢','銀葉三分紅根各一錢']:
            self.assertFalse(table(third(layout('流光散',text),d)))


class Fusion(unittest.TestCase):
    def setUp(self):
        self.l=layout('流光散','碧梗一錢銀葉二錢')
        self.first=row()
        self.second=row('B2:銀葉','B2:二錢','2')
        self.rule=third(self.l,doc(self.first))
    def test_agree(self):
        a=merged(self.l,doc(self.first,self.second),self.rule,'agreement')
        self.assertEqual([x['origin'] for x in table(a)],['rules_model_agreement'])
    def test_discovery(self):
        a=merged(self.l,doc(self.first,self.second),self.rule)
        self.assertEqual([x['origin'] for x in table(a)],['rules_model_agreement','model_recovered'])
    def test_fill(self):
        a=merged(self.l,doc(self.second),self.rule,'fill')
        self.assertEqual([x['origin'] for x in table(a)],['rule_recovered','model_recovered'])
    def test_unresolved_not_filled(self):
        a=merged(self.l,doc(row(d='?')),self.rule,'fill')
        self.assertFalse(table(a))
    def test_different_owner_rejected(self):
        l=layout('流光散新晴飲','碧梗一錢')
        result=merged(l,doc(row()),third(l,doc(row(),t='B1:新晴飲')))
        self.assertFalse(table(result))
        self.assertTrue(any(x['reason']=='owner_conflict' for x in result['audit']))
    def test_conflict_reasons(self):
        base=facts(rules_to_cards(self.l,self.rule,'v3'))[0][1]
        for key,why in [('owner','owner'),('h','boundary'),('d','dose'),('scope','scope'),('members','membership'),
                        ('c','condition'),('p','processing')]:
            self.assertEqual(disagreement(base,dict(base,**{key:(12,20)})),why+'_conflict')
    def test_boundary_conflict_entire_group_blocked(self):
        l=layout('流光散','銀葉紅根各一錢')
        d=doc(row('B2:銀葉','@g','2'),row('B2:紅根','@g','3'),g=group())
        r=third(l,d)
        m=deepcopy(d);m['formulas'][0]['rows'][0]['h']='B2:葉'
        result=merged(l,m,r)
        self.assertFalse(table(result))
        self.assertFalse(result['graph']['edges'])
    def test_invalid_rule_evidence(self):
        self.rule['formulas'][0]['rows'][0]['herb']['source']['sources'][0]['quote']='無'
        result=merged(self.l,doc(self.second),self.rule,'fill')
        self.assertEqual([x['herb']['value'] for x in table(result)],['銀葉'])
    def test_unconfirmed_never_missing(self):
        self.rule['formulas'][0]['rows'][0]['dose']['status']='待核'
        result=merged(self.l,doc(self.second),self.rule,'fill')
        self.assertEqual(len(table(result)),1)
    def test_local_without_model(self):
        result=merged(self.l,{'formulas':[]},self.rule,'local')
        self.assertEqual(table(result)[0]['origin'],'rules')
    def test_no_matching_id(self):
        self.rule['id']='elsewhere'
        with self.assertRaises(ValueError):merged(self.l,doc(row()),self.rule)
