"""Regression fixtures unrelated to the historic or acceptance data."""
import unittest
from tests.test_semantic_card import compile_cards, layout, doc, row, table

class Reconcile(unittest.TestCase):
    def test_unambiguous_numbers(self):
        kinds=['二十八九霞丸','二十九十晴湯','三十四時散','附方新散']
        l=layout(*[x+'碧梗一錢' for x in kinds])
        forms=[dict(id=str(i),t=f'B{i}:'+v,rows=[row(f'B{i}:碧梗',f'B{i}:一錢')]) for i,v in enumerate(kinds,1)]
        out=compile_cards(l,{'formulas':forms},version='v2')
        self.assertEqual([r['name_field']['value'] for r in out['formulas']],['九霞丸','十晴湯','四時散','新散'])
        self.assertEqual(len(out['amendments']),4)
    def test_single_title_numeral(self):
        r=compile_cards(layout('十二風湯','碧梗一錢'),doc(row(),t='B1:十二風湯'),version='v2')
        self.assertEqual(r['formulas'][0]['name_field']['value'],'十二風湯')
    def test_two_short_numeral_titles(self):
        f=[dict(t='B1:四時散',id='a',rows=[]),dict(t='B2:五雲散',id='b',rows=[])]
        self.assertFalse(compile_cards(layout('四時散','五雲散'),{'formulas':f},version='v2')['amendments'])
    def test_same_occurrence(self):
        x=compile_cards(layout('流光散','碧梗銀葉各一錢'),doc(row(),row('B2:銀葉',i='2')),version='v2')
        self.assertEqual(len(table(x)),2)
        self.assertTrue(all(h['dose']['shared'] for h in table(x)))
    def test_dont_bridge_uncovered_herb(self):
        x=compile_cards(layout('流光散','碧梗星子銀葉各一錢'),doc(row(),row('B2:銀葉',i='2')),version='v2')
        self.assertFalse(x['amendments'])
    def test_ambiguous_not_group(self):
        x=compile_cards(layout('流光散','碧梗一錢銀葉一錢'),doc(row(),row('B2:銀葉',i='2')),version='v2')
        self.assertFalse(x['amendments'])
        self.assertNotEqual(table(x)[0]['dose']['source']['sources'][0]['start'],table(x)[1]['dose']['source']['sources'][0]['start'])
    def test_sparse_value(self):
        for value in ['少許','錢半','分半']:
            x=compile_cards(layout('流光散','碧梗'+value),doc(row(d='B2:'+value)),version='v2')
            self.assertEqual(table(x)[0]['dose']['value'],value)
