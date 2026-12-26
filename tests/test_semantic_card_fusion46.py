"""Conservative arbitration and delayed group closure across disjoint targets."""
import unittest
from copy import deepcopy
from tests.test_semantic_card import row, doc, layout, table, compile_cards
from tests.test_semantic_card_evidence import two, values, group
from extract.semantic_card.compiler import Compiler
from extract.semantic_card.fusion import arbitrate


def merged(l,d,r,policy='F2'):
    c=Compiler(l,version='v4')
    c.ingest(d)
    return arbitrate(c,compile_cards(l,r,version='v3'),policy).finish()


class Fusion(unittest.TestCase):
    def test_anchor_conflict_review_only(self):
        l=layout('流光散新晴飲','碧梗一錢')
        out=merged(l,doc(row()),doc(row(),t='B1:新晴飲'))
        self.assertEqual(table(out)[0]['herb']['status'],'已识别')
        self.assertEqual(table(out)[0]['ownership_status'],'待核')
        self.assertFalse(out['triples'])

    def test_past_heading_not_a_veto(self):
        l=layout('流光散','新晴飲','青砂銀根各一錢')
        old=doc(row('B3:青砂','@g'),row('B3:銀根','@g','2'),g=[group('B3:各一錢')])
        model=deepcopy(old)
        model['formulas'][0]['t']='B2:新晴飲'
        out=merged(l,model,old)
        self.assertEqual(values(out),['一錢']*2)
        self.assertTrue(all((t['head']=='新晴饮' and t['subject_evidence'][0]['quote']=='新晴飲')
                            or t['relation']=='剂量' for t in out['triples']))

    def test_boundary_ambiguity_does_not_delete_other_members(self):
        l=layout('流光散','青砂銀根各一錢')
        bad=two()
        bad['formulas'][0]['rows'][0]['h']='B2:砂'
        out=merged(l,bad,two())
        self.assertEqual(len(table(out)),2)
        self.assertEqual(table(out)[1]['composition_status'],'已识别')
        self.assertFalse(values(out))
        self.assertFalse(any(t['relation']=='剂量' for t in out['triples']))

    def test_processing_extension(self):
        l=layout('流光散','碧梗酒洗一錢')
        out=merged(l,doc(row(p='B2:酒洗')),doc(row()))
        self.assertEqual([t['relation'] for t in out['triples']],['组成','剂量','炮制'])

    def test_model_abstention_is_not_rule_override(self):
        l=layout('流光散','碧梗一錢')
        out=merged(l,doc(row(d='?')),doc(row()))
        self.assertEqual(table(out)[0]['dose']['status'],'待核')
        self.assertEqual(len(out['graph']['edges']),1)

    def test_condition_is_not_disagreement_on_herb(self):
        l=layout('流光散','若寒身痛加碧梗一錢')
        out=merged(l,doc(row(c='B2:寒',op='加')),doc(row(c='B2:身痛',op='加')))
        self.assertFalse(out['triples'])
        self.assertEqual(table(out)[0]['herb']['status'],'已识别')

    def test_single_member_doubt_blocks_scope_not_entity(self):
        l=layout('流光散','青砂銀根各一錢')
        d=two()
        d['uncertainty']=[dict(formula_id='F1',ingredient_id='2',field='dose',reason='conflict')]
        out=merged(l,d,two())
        self.assertFalse(values(out))
        self.assertEqual([t['relation'] for t in out['triples']],['组成','组成'])


class CrossWindow(unittest.TestCase):
    def setUp(self):
        self.l=layout('流光散','青砂','銀根各一錢')
        self.d=doc(row('B2:青砂','@g'),row('B3:銀根','@g','2'),g=[group('B3:各一錢')])

    def collect(self,second):
        c=Compiler(self.l,version='v4')
        c.ingest(self.d,(0,0,2,3))
        if second: c.ingest(second,(0,2,3,3))
        return c.finish()

    def test_exact_across_targets(self):
        out=self.collect(self.d)
        self.assertEqual(values(out),['一錢']*2)
        self.assertEqual(len({h['shared_group_id'] for h in table(out)}),1)
        self.assertEqual(len(out['graph']['edges']),4)

    def test_unpaired_tail(self):
        out=self.collect(None)
        self.assertFalse(values(out))
        self.assertEqual([h['herb']['value'] for h in table(out)],['青砂'])
        self.assertEqual(len(out['triples']),1)

    def test_contradictory_tail(self):
        out=self.collect(doc(row('B3:銀根','?','2')))
        self.assertFalse(values(out))
        self.assertEqual(len(table(out)),2)

    def test_pre_links_exact_title(self):
        d=deepcopy(self.d)
        d['formulas'][0].update(id='F2',kind='continuation',pre='F1')
        self.assertEqual(values(self.collect(d)),['一錢']*2)

    def test_unlisted_internal_member(self):
        d=doc(row('B2:青砂','@g'),row('B2:銀根','@g','2'),g=[group()])
        x=compile_cards(layout('流光散','青砂紫枝銀根各一錢'),d,version='v4')
        self.assertFalse(values(x))


class RepeatedClaim(unittest.TestCase):
    def test_duplicated_model_window(self):
        c=Compiler(layout('流光散','碧梗一錢'),version='v4')
        for _ in range(2): c.ingest(doc(row()))
        out=c.finish()
        self.assertEqual(len(table(out)),1)
        self.assertEqual(len(out['graph']['edges']),2)
        self.assertTrue(any(e['reason']=='deduplicated' for e in out['audit']))

    def test_disputed_dose_in_duplicate(self):
        c=Compiler(layout('流光散','碧梗一錢'),version='v4')
        c.ingest(doc(row()))
        c.ingest(doc(row(d='?')))
        out=c.finish()
        self.assertEqual(len(table(out)),1)
        self.assertEqual(table(out)[0]['dose']['status'],'待核')
        self.assertEqual([x['relation'] for x in out['triples']],['组成'])

    def test_two_owners_leave_one_isolated_mention(self):
        c=Compiler(layout('流光散','新晴湯','碧梗一錢'),version='v4')
        c.ingest(doc(row('B3:碧梗','B3:一錢')))
        c.ingest(doc(row('B3:碧梗','B3:一錢'),t='B2:新晴湯'))
        out=c.finish()
        self.assertEqual(len(table(out)),1)
        self.assertEqual(table(out)[0]['ownership_status'],'待核')
        self.assertFalse(out['triples'])
        self.assertEqual(sum(e['type']=='药材' for e in out['entities']),1)

    def test_context_variant_does_not_split_one_heading(self):
        l=layout('玉明飲','十五流光散','十六新晴散','碧梗一錢')
        c=Compiler(l,version='v4')
        c.ingest(doc(row('B4:碧梗','B4:一錢'),t='B3:十六新晴散'),(0,0,1,4))
        d=doc(t='B2:十五流光散')
        d['formulas'].append(dict(id='F2',t='B3:十六新晴散',rows=[row('B4:碧梗','B4:一錢')]))
        c.ingest(d,(0,1,4,4))
        r=compile_cards(l,doc(row('B4:碧梗','B4:一錢'),t='B3:十六新晴散'),version='v3')
        out=arbitrate(c,r,'F2').finish()
        self.assertEqual(table(out)[0]['ownership_status'],'已识别')
        self.assertEqual(sum(t['relation']=='组成' for t in out['triples']),1)

