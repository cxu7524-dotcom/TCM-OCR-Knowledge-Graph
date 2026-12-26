"""Regression cases for offline scope experiments. Synthetic glyph sequences only."""
import unittest
from copy import deepcopy
from tests.primary_fixtures import card, drug, item, group, object_, pairs, cases, controls
from extract.deepseek_primary.analysis_scope import replay_scope
from extract.deepseek_primary import replay


def formulas():
    return item('治甲候雲散甲根一錢','治乙候石散乙葉二錢'), object_(
        card(drug(), a=[dict(k='主治',q='B1:治甲候',atoms=['甲候'])]),
        card(drug('B2:乙葉','B2:二錢'),t='B2:石散',fid='F2',
             a=[dict(k='主治',q='B2:治乙候',atoms=['乙候'])]))


def count(doc):
    return sum(len(f['attributes']) for f in doc['formulas'])


class ScopeTests(unittest.TestCase):
    def test_frozen_control(self):
        for c in [*cases(),*controls()]:
            with self.subTest(c['id']):
                s = c['item']
                a = replay(s,pairs(s,c['reply']))
                b = replay_scope(s,pairs(s,c['reply']),policy='')
                self.assertEqual(set(b)-set(a),{'scope_experiment'})
                for k in set(a)-{'status','strategy'}:
                    self.assertEqual(a[k],b[k],k)

    def test_invalid_policy(self):
        s,d = formulas()
        for p in ('X','PP','W'):
            with self.assertRaises(ValueError):
                replay_scope(s,pairs(s,d),policy=p)

    def test_pretitle_requires_repetition(self):
        s,d = formulas()
        self.assertEqual(count(replay_scope(s,pairs(s,d),policy='T')),0)
        b = replay_scope(s,pairs(s,d),policy='P')
        self.assertEqual(count(b),2)
        self.assertEqual(len(b['scope_experiment']['admitted']),2)
        d['formulas'].pop()
        self.assertEqual(count(replay_scope(s,pairs(s,d),policy='P')),0)

    def test_no_bad_anchor(self):
        s,d = formulas()
        d['formulas'][0]['a'][0]['q']='B2:治甲候'
        self.assertEqual(count(replay_scope(s,pairs(s,d),policy='TPU')),0)

    def test_not_inside_composition(self):
        s,d = formulas()
        d['formulas'][0]['rows'].append(drug('B2:乙候','?',i='2'))
        self.assertEqual(count(replay_scope(s,pairs(s,d),policy='P')),0)

    def test_intervening_text(self):
        s,d = formulas()
        s['blocks'][1]['text']='治乙候附石散乙葉二錢'
        s['blocks'][1]['segments'][0]['text']=s['blocks'][1]['text']
        self.assertEqual(count(replay_scope(s,pairs(s,d),policy='P')),0)

    def test_overlap_hypothesis_records_all_proof(self):
        s,d = formulas()
        for f,w in zip(d['formulas'],('甲','乙')):
            f['a'][0].update(k='功效',atoms=['治',w+'候'])
            f['t'] = f['a'][0]['q']+f['t'].split(':')[-1]
        pristine=deepcopy(d)
        result=replay_scope(s,pairs(s,d),policy='TPU')
        self.assertEqual(d,pristine)
        self.assertEqual(result['raw_responses'][0]['document'],d)
        self.assertEqual(len(result['changes']),2)
        self.assertEqual(count(result),4)
        self.assertEqual([a['atom'][0]['quote'] for a in result['scope_experiment']['admitted']],
                         ['治','甲候','治','乙候'])
        for v in result['changes']:
            self.assertTrue(v['basis']['requires_review'])
            self.assertTrue(v['evidence'] and v['original_evidence'])
        d['formulas'][0]['a'][0]['atoms']=['甲候']
        self.assertFalse(replay_scope(s,pairs(s,d),policy='U')['changes'])

    def test_context_conflict(self):
        s = item('雲散甲根乙葉各一錢','石散丙子二錢')
        common = card(drug(d='@G1'),drug('B1:乙葉','@G1','2'),g=[group()])
        damaged = deepcopy(common)
        damaged['g'][0]['ids']=['1']
        right = card(drug('B2:丙子','B2:二錢'),t='B2:石散',fid='F2')
        a = [((0,0,1,2),dict(status='ok',request_id='a',document=object_(common))),
             ((0,1,2,2),dict(status='ok',request_id='b',document=object_(damaged,right)))]
        before=replay_scope(s,a,policy='')
        after=replay_scope(s,a,policy='T')
        self.assertEqual(before['input_row_count'],after['input_row_count'])
        self.assertEqual(after['input_row_count'],3)
        self.assertEqual(len(after['scope_experiment']['excluded']),1)
        self.assertEqual(before['raw_responses'],after['raw_responses'])
        self.assertLess(sum(e['relation']=='剂量' for e in before['graph']['edges']),
                        sum(e['relation']=='剂量' for e in after['graph']['edges']))

    def test_empty_windows(self):
        s,d = formulas()
        a = [((0,0,1,1),dict(status='timeout',usable=False,document=d)),
             ((0,1,2,2),dict(status='timeout',usable=False))]
        b=replay_scope(s,a,policy='TPU')
        self.assertEqual(len(b['degraded']),2)
        self.assertFalse(b['graph']['edges'])
        self.assertEqual(b['raw_responses'][0]['document'],d)
