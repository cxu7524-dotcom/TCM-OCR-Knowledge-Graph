"""A public OCR view is a positional projection, never a rewrite of the source."""
import unittest
from tests.test_semantic_card import layout, row, doc, table, compile_cards
from extract.semantic_card.layout import Layout
from extract.semantic_card.protocol import compact

def ocr(conf=.57,segments=None):
    blocks=[b.to_dict() for b in layout('流光散','碧梗一錢').app_blocks]
    for i,b in enumerate(blocks):
        b.update(page_no=i+1,conf=conf,segments=[],ocr=dict(raw_ref='one',source_order=i))
    blocks[1].update(segments=segments or [],text_original='碧梗一鈛')
    return dict(id='fixture',source_type='ocr',blocks=blocks)

class OCRBridge(unittest.TestCase):
    def test_preserves_real_confidence(self):
        item=ocr(segments=[dict(text='碧梗',seg_type='large',group_id=2),
                           dict(text='一錢',seg_type='single_track',group_id=3,confidence=.42,bbox=[3,2,9,7])])
        source=compact(item)
        l=Layout(item)
        self.assertEqual([b.conf for b in l.app_blocks],[.57,.57])
        self.assertEqual(l.app_blocks[1].text_original,'碧梗一鈛')
        self.assertEqual(l.app_blocks[1].text,'碧梗一錢')
        result=compile_cards(l,doc(row()),version='v4')
        ev=table(result)[0]['dose']['source']['sources'][0]
        self.assertEqual((ev['conf'],ev['segment_conf'],ev['group_id'],ev['segment_bbox']),(.57,.42,3,[3,2,9,7]))
        self.assertEqual(ev['raw_range'],[5,7])
        self.assertTrue(ev['ocr_baseline_differs'])
        self.assertEqual(source,compact(item))
        self.assertIn('ocr_sources',result['records'])
        self.assertNotIn('碧梗一鈛',compact(l.wire()))
        self.assertNotIn('one',compact(l.wire()))

    def test_missing_is_unknown(self):
        l=Layout(ocr(None))
        self.assertTrue(l.blocks[1]['unknown_confidence'])
        self.assertIsNone(l.blocks[1]['conf'])
        self.assertEqual(l.app_blocks[1].conf,0.)
        self.assertEqual(l.wire()['blocks'][1]['segments'][0]['seg_type'],'unknown')
        self.assertFalse(Layout(ocr(0.)).blocks[1]['unknown_confidence'])
        self.assertNotEqual(l.layout_hash,Layout(ocr(0.)).layout_hash)

    def test_malformed_provenance(self):
        for val in (1.1,True,float('nan'),'0.2',-1):
            with self.assertRaises(ValueError): Layout(ocr(val))
        with self.assertRaises(ValueError): Layout(ocr(segments=[dict(text='碧梗')]))

    def test_open_excerpt_never_supports_missing(self):
        item=ocr()
        item.update(open_end=True)
        item['blocks'][1].update(text='碧梗')
        self.assertEqual(table(compile_cards(Layout(item),doc(row(d='-')),version='v4'))[0]['dose']['status'],'待核')


    def test_source_review_dose_only(self):
        item=ocr(segments=[dict(text='碧梗',seg_type='large',status='ready'),
                           dict(text='一錢',seg_type='single_track',status='review')])
        out=compile_cards(Layout(item),doc(row()),version='v4')
        self.assertEqual(table(out)[0]['field_states']['composition'],'confirmed')
        self.assertEqual(table(out)[0]['dose']['status'],'待核')
        self.assertEqual([e['relation'] for e in out['graph']['edges']],['组成'])

    def test_ocr_review_title_has_no_graph_anchor(self):
        item=ocr()
        item['blocks'][0]['evidence_status']='review'
        out=compile_cards(Layout(item),doc(row()),version='v4')
        self.assertEqual(table(out)[0]['ownership_status'],'待核')
        self.assertFalse(out['graph']['edges'])
        self.assertFalse(any(e['type']=='方剂' for e in out['entities']))
        self.assertEqual(sum(e['type']=='药材' for e in out['entities']),1)

    def test_group_review_leaves_other_members(self):
        from tests.test_semantic_card_evidence import two
        item=ocr(segments=[dict(text='青砂',seg_type='large',status='review'),
                           dict(text='銀根',seg_type='large'),dict(text='各一錢',seg_type='single_track')])
        item['blocks'][1].update(text='青砂銀根各一錢')
        out=compile_cards(Layout(item),two(),version='v4')
        self.assertEqual([x['dose']['status'] for x in table(out)],['待核','待核'])
        self.assertEqual([e['relation'] for e in out['graph']['edges']],['组成'])

    def test_low_certainty_cannot_shrink_rule_fallback(self):
        from tests.test_semantic_card_evidence import two
        from extract.semantic_card.pipeline import replay
        item=ocr(segments=[dict(text='青砂',seg_type='large',status='review'),
                           dict(text='銀根',seg_type='large'),dict(text='各一錢',seg_type='single_track')])
        item['blocks'][1].update(text='青砂銀根各一錢')
        r=compile_cards(Layout(item),two(),version='v3')
        out=replay(item,[((0,0,2,2),dict(status='timeout'))],version='v4',fallback=r)
        self.assertFalse(out['triples'])
        self.assertEqual(out['failures'][0]['source'],'unresolved_window')

