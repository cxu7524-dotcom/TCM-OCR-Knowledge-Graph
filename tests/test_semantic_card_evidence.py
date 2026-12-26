"""Original-coordinate checks for repeated shared values and exact prefix amendments."""
import unittest
from tests.test_semantic_card import layout, row, doc, table, compile_cards

def group(q='B2:各一錢',m='各',v='一錢',i='g',ids=('1','2')):
    return dict(i=i,q=q,m=m,v=v,ids=list(ids))

def two(q='B2:各一錢',p='',m='各',v='一錢'):
    return doc(row('B2:青砂','@g'),row('B2:銀根','@g','2',p=p),g=[group(q,m,v)])

def run(l,d):
    return compile_cards(l,d,version='v4')

def values(out):
    return [r['dose']['value'] for r in table(out) if r['dose']['status']=='已识别']

class Repeated(unittest.TestCase):
    def test_multiple_groups_same_column(self):
        for expr,m,v in [('等分','等分','等分'),('各一錢','各','一錢'),('各等分','等分','等分')]:
            s='青砂銀根'+expr+'朱花木葉'+expr
            # Deliberately over-wide quote. Only the expression in its own structural gap fits.
            d=doc(*[row('B2:'+h,'@'+g,str(i)) for i,(h,g) in enumerate(zip(('青砂','銀根','朱花','木葉'),'gghh'),1)],
                  g=[group('B2:'+s,m,v),group('B2:'+s,m,v,'h',('3','4'))])
            out=run(layout('流光散',s),d)
            self.assertEqual(values(out),[v]*4)
            self.assertEqual(len({r['shared_group_id'] for r in table(out)}),2)
            self.assertEqual([r['dose']['source']['sources'][0]['start'] for r in table(out)],
                             [4+len(expr)-len(v)]*2+[8+2*len(expr)-len(v)]*2)

    def test_serving_is_not_the_amount(self):
        d=two('B2:各一錢每服一錢')
        out=run(layout('流光散','青砂銀根各一錢每服一錢'),d)
        self.assertEqual(values(out),['一錢']*2)
        self.assertEqual(table(out)[0]['shared_source']['text'],'各一錢')
        self.assertFalse(values(run(layout('流光散','青砂銀根每服各一錢'),two())))

    def test_multiple_viable_in_same_gap(self):
        for expr in ('各一錢又各一錢','各一錢各一錢'):
            self.assertFalse(values(run(layout('流光散','青砂銀根'+expr),two('B2:'+expr))))

    def test_ordinal_does_not_override_wrong_scope(self):
        out=run(layout('流光散','青砂銀根各一錢每服各一錢'),two('B2#2:各一錢'))
        self.assertFalse(values(out))

    def test_cross_leaf_tracks(self):
        d=two('B2.S2:各一|B3.S1:錢')
        out=run(layout('流光散',[('large','青砂銀根'),('dual_right','各一')],[('dual_left','錢')]),d)
        self.assertEqual(values(out),['一錢']*2)
        self.assertEqual(len(table(out)[0]['dose']['source']['sources']),2)

    def test_not_shorter_than_amount(self):
        self.assertFalse(values(run(layout('流光散','青砂銀根各一錢半'),two())))

    def test_other_independent_amount_blocks_group(self):
        self.assertFalse(values(run(layout('流光散','青砂三分銀根各一錢'),two())))

class ProcessingPrefix(unittest.TestCase):
    def test_exact_prefix(self):
        q='B2.S2:蜜炙|B2.S3:各一錢'
        d=two(q,'B2.S2:蜜炙')
        l=layout('流光散',[('large','青砂銀根'),('dual_right','蜜炙'),('dual_left','各一錢')])
        out=run(l,d)
        self.assertEqual(values(out),['一錢']*2)
        self.assertEqual(table(out)[1]['processing']['value'],'蜜炙')
        log=next(x for x in out['amendments'] if x['change']=='shared_processing_prefix')
        for field in ('raw_quote','raw_span','resolved_quote','resolved_span','processing_span',
                      'shared_expression_span','dose_value_span','amendment_reason'):
            self.assertTrue(log[field])
        self.assertEqual(l.raw[slice(*log['resolved_span'])],'各一錢')
        self.assertEqual(l.raw[slice(*log['processing_span'])],'蜜炙')
        self.assertEqual(l.raw[slice(*log['dose_value_span'])],'一錢')

    def test_no_improvised_crop(self):
        for prep in ('','B2:蜜','B2:炙','B2:銀根蜜炙'):
            with self.subTest(prep=prep):
                self.assertFalse(values(run(layout('流光散','青砂銀根蜜炙各一錢'),two('B2:蜜炙各一錢',prep))))

    def test_not_any_processing_prefix(self):
        for prefix in ('若熱加','每服','一分','新晴散','青石','加減','水二盞煎'):
            with self.subTest(prefix=prefix):
                self.assertFalse(values(run(layout('流光散','青砂銀根'+prefix+'各一錢'),
                                             two('B2:'+prefix+'各一錢','B2:'+prefix))))


class AmountGuards(unittest.TestCase):
    def test_short_marker_across_repeated_scopes(self):
        text='青砂銀根各等分朱花木葉各等分'
        d=doc(*[row('B2:'+h,'@'+g,str(i)) for i,(h,g) in enumerate(zip(('青砂','銀根','朱花','木葉'),'gghh'),1)],
              g=[group('B2:等分','等分','等分'),group('B2:等分','等分','等分','h',('3','4'))])
        result=run(layout('流光散',text),d)
        self.assertEqual(values(result),['等分']*4)
        self.assertTrue(all(h['shared_source']['text']=='各等分' for h in table(result)))

    def test_prefix_without_track(self):
        l=layout('流光散',[('large','青砂銀根'),('unknown','蜜炙各一錢')])
        self.assertFalse(values(run(l,two('B2:蜜炙各一錢','B2:蜜炙'))))

    def test_amount_is_not_processing(self):
        result=run(layout('流光散','碧梗二錢'),doc(row(d='-',p='B2:二錢')))
        self.assertEqual(table(result)[0]['dose']['status'],'待核')
        self.assertEqual(table(result)[0]['processing']['status'],'待核')
        self.assertEqual([t['relation'] for t in result['triples']],['组成'])

    def test_cannot_cherry_pick_between_competing_quantities(self):
        for text in ('碧梗二分或一錢','碧梗一錢或二分'):
            self.assertFalse(values(run(layout('流光散',text),doc(row()))))
        self.assertEqual(values(run(layout('流光散','碧梗一錢每服二分'),doc(row()))),['一錢'])

