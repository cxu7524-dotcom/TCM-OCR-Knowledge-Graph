"""Checks for bounded segmentation, visibility and the legacy one-shot entry point."""
from tests.test_semantic_card import layout, doc, row, normal, table
from tests.test_semantic_card_resilience import message
from extract.semantic_card.autodl import Client
from extract.semantic_card.execution import collect_resilient, RecoveryPlan
from extract.semantic_card.planning import WindowPlanner
from extract.semantic_card.pipeline import replay
from extract.semantic_card.compiler import compile_cards
from pathlib import Path
import tempfile
import unittest

class Windows(unittest.TestCase):
    def test_long_formula_gets_a_read_only_heading(self):
        l=layout('流光散',*(['青砂一錢碧梗二分']*40))
        p=WindowPlanner(l,context=16,max_chars=180)
        dynamic=list(p.plan('W3'))
        self.assertGreater(len(dynamic),1)
        self.assertEqual(dynamic[1][0],0)
        self.assertGreater(dynamic[1][1],0)
        view=l.wire(dynamic[1])
        self.assertEqual(view['blocks'][0]['scope'],'context')
        self.assertEqual(sum(x['scope']=='target' for x in view['blocks']),dynamic[1][2]-dynamic[1][1])
        self.assertNotEqual(list(p.plan('W0'))[1][0],0)

    def test_dynamic_total_cover(self):
        l=layout(*(['霜海散','青石三分石花各一錢','每服二分']*32))
        p=WindowPlanner(l,max_tokens=960,context=22)
        self.assertGreater(len(list(p.plan())),len(list(p.plan('W0'))))
        for mode in ('W0','W1','W2','W3'):
            wins=list(p.plan(mode))
            self.assertEqual([x for _,i,j,_ in wins for x in range(i,j)],list(range(len(l.blocks))))
            for a,i,j,b in wins:
                if i: self.assertLess(a,i)
                if j<len(l.blocks): self.assertGreater(b,j)
        self.assertEqual(list(p.plan('W0')),list(l.windows(1200,22)))

    def test_split_natural(self):
        l=layout('流光散','朱草青','砂各一','錢每服二錢','新霜飲','松枝三分','每服五分')
        p=WindowPlanner(l)
        self.assertEqual(p.split(next(p.plan()),minimum=3)[0][2],4)

    def test_very_long_single_column(self):
        l=layout('星石湯'+'一錢'*999)
        p=WindowPlanner(l,max_chars=50)
        self.assertEqual(list(p.plan()),[(0,0,1,1)])
        self.assertFalse(p.split(next(p.plan())))

    def test_split_subtree_partial_failure(self):
        l=layout('流光散','碧梗一錢','新霜飲','青石三分')
        q=[message('{'),message('{'),message(doc(row())),message('{'),message('{')]
        with tempfile.TemporaryDirectory() as path:
            c=Client(Path(path)/'ledger.csv',Path(path)/'cache',lambda *_:q.pop(0),sleeper=lambda _:None)
            batch=collect_resilient(c,l,plan=RecoveryPlan(minimum=3,depth=1))
            self.assertEqual(len(batch.trace),5)
            self.assertEqual([r['source'] for w,r in batch.leaves],['model_split_recovered','unresolved_window'])
            self.assertEqual(batch.roots[0]['state'],'partially_recovered')

    def test_call_bound_and_early_abort(self):
        l=layout(*(['流光散','碧梗一錢','新霜飲','青石三分']*10))
        for status,limit in (('authentication',1),('invalid_json',4)):
            with tempfile.TemporaryDirectory() as path:
                c=Client(Path(path)/'ledger.csv',Path(path)/'cache',
                         lambda *_:dict(message('{'),status=status),sleeper=lambda _:None)
                run=collect_resilient(c,l,plan=RecoveryPlan(minimum=2,requests=4))
                self.assertLessEqual(len(run.trace),limit)
                self.assertTrue(all(not r['usable'] for _,r in run.leaves))

    def test_no_whole_document_replacement(self):
        item={'id':'sample','blocks':[
              dict(page_id='p',page_no=1,col_id=i,block_ref='r'+str(i),text=s,bbox=[1,2,3,4])
              for i,s in enumerate(['流光散','碧梗一錢','新霜飲','青石三分'],1)]}
        from extract.semantic_card.layout import Layout
        l=Layout(item)
        rule=compile_cards(l,doc(row('B4:青石','B4:三分'),t='B3:新霜飲'),version='v3')
        pairs=[((0,0,2,4),message(doc(row()))),((0,2,4,4),dict(status='timeout'))]
        out=replay(item,pairs,version='v4',fallback=rule)
        self.assertEqual([r['herb']['value'] for r in table(out)],['碧梗','青石'])
        self.assertEqual([r['source'] for r in table(out)],['model_first_pass','rules_fallback'])
        self.assertTrue(out['failures'])

    def test_model_unavailable_midway(self):
        l=layout('流光散','碧梗一錢','新霜飲','青石三分')
        responses=[message(doc(row())),{'status':'model_unavailable'}]
        with tempfile.TemporaryDirectory() as path:
            c=Client(Path(path)/'ledger.csv',Path(path)/'cache',lambda *_:responses.pop(0),sleeper=lambda _:None)
            batch=collect_resilient(c,l,plan=RecoveryPlan(mode='W2'))
            self.assertEqual(len(batch.trace),2)
            self.assertEqual(len(batch.leaves),4)
            self.assertTrue(batch.leaves[0][1]['usable'])
            self.assertEqual(batch.stopped,'model_unavailable')
