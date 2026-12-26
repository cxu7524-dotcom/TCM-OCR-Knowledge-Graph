"""Offline regression tests for the opt-in extraction and evidence path."""
from __future__ import annotations

import json
import tempfile
from copy import deepcopy
from pathlib import Path
import unittest

from extract.deepseek_primary import execute,replay,RequestSettings,SingleCards,for_scoring
from extract.deepseek_primary import prepare_review,execute_review
from extract.deepseek_primary.anchors import quantity_count
from extract.deepseek_primary.decode import scan
from extract.deepseek_primary.requests import check_windows,split_physical
from extract.deepseek_primary.runs import adapt_response,RunCards
from extract.deepseek_primary.risk import tickets,question,local_item
from extract.semantic_card.layout import Layout
from extract.semantic_card.autodl import Client,Settings,FLASH
from extract.semantic_card.execution import RecoveryPlan
from extract.semantic_card.protocol import parse,fingerprint
from tests.primary_fixtures import item,drug,card,object_,pairs,group,cases,controls


def compile_one(source,doc,stage='A6',single=False):
    return replay(source,pairs(source,doc),stage=stage,single=single)


def rows(doc):
    return [v for f in doc['formulas'] for v in f['rows']]


def edges(doc,k):
    return [t for t in doc['graph']['edges'] if t['relation']==k]


class Evidence(unittest.TestCase):
    def setUp(self):
        self.src=item('雲散甲根酒洗一錢')
        self.doc=object_(card(drug(p='B1:酒洗')))

    def test_verbatim(self):
        l=Layout(self.src)
        w=(0,0,1,1)
        for bad in ['B1:甲根一錢','B2:甲根','B1.S9:甲根','B1:一钱','B1:甲根|B1:一錢','B1#2:甲根']:
            with self.subTest(bad=bad):self.assertIsNone(scan(l,w,bad)['pos'])
        self.assertEqual(scan(l,w,'B1.S1:甲根')['pos'],(2,4))

    def test_repeated_distinct_titles_and_herbs(self):
        src=item('雲散甲根一錢雲散甲根一錢')
        doc=object_(*(card(drug(f'B1#{j}:甲根',f'B1#{j}:一錢'),t=f'B1#{j}:雲散',fid='F'+str(j)) for j in (1,2)))
        out=compile_one(src,doc)
        self.assertEqual(len(set(f['entry_id'] for f in out['formulas'])),2)
        self.assertEqual(len(edges(out,'组成')),2)
        self.assertEqual(len(edges(out,'剂量')),2)
        self.assertEqual(len(out['records']['herbs']),2)

    def test_cross_page_and_column(self):
        src=item('雲散甲','根酒洗一','錢')
        doc=object_(card(drug('B1:甲|B2:根','B2:一|B3:錢',p='B2:酒洗')))
        for same_page in (False,True):
            if same_page:
                for j,b in enumerate(src['blocks'],1):
                    b.update(page_no=1,page_id='P',col_id=j)
            out=compile_one(src,doc)
            l=Layout(src)
            for k in ('herb','dose'):
                parts=rows(out)[0][k]['source']['sources']
                self.assertEqual(len(parts),2)
                self.assertEqual(l.point(parts[0])[1],l.point(parts[1])[0])
            self.assertEqual(len(edges(out,'组成')[0]['relation_evidence']),2)
            self.assertEqual(len(edges(out,'剂量')[0]['relation_evidence']),2)
            self.assertEqual(len(edges(out,'炮制')),1)

    def test_exact_shorthand(self):
        src=item([('large','雲散甲根'),('dual_right','一'),('dual_left','錢')])
        out=compile_one(src,object_(card(drug(d='B1.S2|B1.S3:一錢'))))
        self.assertEqual(rows(out)[0]['dose']['value'],'一錢')
        self.assertEqual(out['changes'][0]['reason'],'full_segments_shorthand')
        bad=compile_one(src,object_(card(drug(d='B1.S3|B1.S2:一錢'))))
        self.assertFalse(edges(bad,'剂量'))

    def test_dose_unknown_and_rare_herb(self):
        src=item('雲散𠮷霞蕊麻豆大許')
        out=compile_one(src,object_(card(drug('B1:𠮷霞蕊','B1:麻豆大許'))))
        row=rows(out)[0]
        self.assertIn('unfamiliar_dose_form',row['warnings'])
        self.assertEqual(row['dose']['value'],'麻豆大許')
        self.assertEqual(row['herb']['value'],'𠮷霞蕊')
        self.assertEqual(len(edges(out,'剂量')),1)

    def test_unlocated_not_deleted(self):
        doc=object_(card(drug('B1:記憶補藥','B1:酒洗')))
        out=compile_one(self.src,doc)
        self.assertEqual(out['input_row_count'],1)
        self.assertEqual(out['unplaced'][0]['candidate'],doc['formulas'][0]['rows'][0])
        self.assertEqual(len(rows(for_scoring(out))),1)
        self.assertFalse(edges(out,'组成'))
        self.assertEqual(len(out['records']['herbs']),0)
        self.assertEqual(out['raw_responses'][0]['document'],doc)

    def test_localized_field_loss(self):
        for bad,expected,k in [(dict(d='B1:二兩'),'processing','炮制'),(dict(p='B1:炮'),'dose','剂量')]:
            doc=deepcopy(self.doc)
            doc['formulas'][0]['rows'][0].update(bad)
            out=compile_one(self.src,doc)
            self.assertEqual(rows(out)[0][expected]['status'],'已识别')
            self.assertEqual(len(edges(out,k)),1)
            self.assertEqual(len(edges(out,'组成')),1)
            self.assertTrue(rows(out)[0]['review_fields'])

    def test_no_cascade(self):
        doc=object_(card(drug(d='@G2'),drug('B1:乙葉','@G2','2'),drug('B1:丙實','B1:二錢','3')))
        out=compile_one(item('雲散甲根乙葉各一錢丙實二錢'),doc)
        self.assertEqual([h['dose']['status'] for h in rows(out)],['待核','待核','已识别'])
        self.assertEqual(len(edges(out,'组成')),3)
        self.assertEqual(len(edges(out,'剂量')),1)
        self.assertEqual(len(out['tables'][0]['rows']),4)

    def test_reserved_and_duplicate_ids(self):
        for doc in [object_(card(drug(d='@G1'),drug('B1:乙葉','@G1',2),g=[group(),group()])),
                    object_(card(drug(d='@G1'),drug('B1:乙葉','@G1',1),g=[group()])),
                    object_(card(drug(d='@G1'),drug('B1:乙葉','@G1',2),g=[group('13')]))]:
            with self.subTest(doc=doc):
                self.assertFalse(edges(compile_one(item('雲散甲根乙葉各一錢'),doc),'剂量'))

    def test_conflicting_direct_not_rewritten(self):
        doc=object_(card(drug(d='B1:半兩'),drug('B1:乙葉','@G1',2),g=[group()]))
        out=compile_one(item('雲散甲根半兩乙葉各一錢'),doc)
        self.assertFalse(edges(out,'剂量'))
        self.assertFalse(out['changes'])

    def test_count_terms(self):
        for s,n in [('以上九味各三分',9),('已上五味各三兩',5),('七味各一兩',7),('二味各半兩',2),('十一味俱二錢',11)]:
            self.assertEqual(quantity_count(s),n)

    def test_two_single_groups_record_each_redundant_claim(self):
        src=item('雲散甲根乙葉各一錢丙花丁實各二分')
        g1=dict(q='B1:各一錢',m='各',v='一錢',ids=['1','2'])
        g2=dict(q='B1:各二分',m='各',v='二分',ids=['3','4'])
        doc=object_(card(drug(),drug('B1:乙葉',None,2),drug('B1:丙花','B1:二分',3),
                         drug('B1:丁實',None,4),g=[g1,g2]))
        out=compile_one(src,doc,single=True)
        self.assertEqual(len(edges(out,'剂量')),4)
        self.assertEqual([x['row'] for x in out['changes']],[0,2])
        self.assertEqual([x['reason'] for x in out['changes']],['identical_dose_redeclared']*2)

    def test_group_across_targets(self):
        src=item('雲散甲根','乙葉各一錢')
        one=object_(card(drug(d='@G1'),drug('B2:乙葉','@G1',2),g=[group(q='B2:各一錢')]))
        def join(right):
            return replay(src,[((0,0,1,2),dict(document=one,request_id='left')),
                               ((0,1,2,2),dict(document=right,request_id='right'))])
        self.assertEqual(len(edges(join(one),'剂量')),2)
        out=join(object_(card(drug('B2:乙葉','?'))))
        self.assertFalse(edges(out,'剂量'))
        self.assertEqual(len(edges(out,'组成')),2)
        self.assertIn('incomplete_or_conflicting_group_across_targets',str(rows(out)[0]['field_reasons']))

    def test_uncertainty_malformed_or_on_neighbor(self):
        for why in ['剂量存疑',[dict(h='甲根',reason='疑')]]:
            doc=object_(card(drug(d='-')),unresolved=why)
            out=compile_one(item('雲散甲根右為末'),doc)
            self.assertEqual(rows(out)[0]['dose']['status'],'待核')
        doc=object_(card(drug(d='-'),drug('B1:乙葉','B1:一錢',2,why='甲根剂量待核')))
        out=compile_one(item('雲散甲根乙葉一錢右為末'),doc)
        self.assertEqual(rows(out)[0]['dose']['status'],'待核')

    def test_malformed_members_do_not_break_valid_rows(self):
        for bad in [None,4,[],{'d':{},'h':['?'],'i':[]}]:
            out=compile_one(self.src,object_(card(drug(),bad)))
            self.assertEqual(len(edges(out,'组成')),1)
            self.assertEqual(len(rows(for_scoring(out))),2)

    def test_operation_requires_real_characters(self):
        doc=object_(card(drug(c='B1:若渴',op='加')))
        for stage in ('A4','A5','A6'):
            self.assertFalse(edges(compile_one(item('雲散若渴甲根一錢'),doc,stage),'组成'))
        self.assertFalse(edges(compile_one(item('雲散加甲根一錢'),
            object_(card(drug(c='B1:加',op='加')))),'组成'))

    def test_absence_and_counterevidence(self):
        for text,ocr,notes,expected in [('雲散甲根右為末',False,[],'原文未载'),
              ('雲散甲根右為末',False,['F1 甲根剂量未明'],'待核'),
              ('雲散甲根右為末',True,[],'待核'),('雲散甲根二兩右為末',False,[],'待核'),
              ('雲散甲根□右為末',False,[],'待核'),('雲散甲根各等分',False,[],'待核')]:
            with self.subTest(text=text,ocr=ocr):
                out=compile_one(item(text,ocr=ocr),object_(card(drug(d='-')),unresolved=notes))
                self.assertEqual(rows(out)[0]['dose']['status'],expected)
                if expected=='原文未载':
                    self.assertTrue(rows(out)[0]['dose']['absence_evidence']['sources'])
                self.assertFalse(edges(out,'剂量'))

    def test_ocr_not_observed(self):
        for code in ('-','!','?','~'):
            doc=object_(card(drug(d=code)))
            out=compile_one(item('雲散甲根右為末',ocr=True),doc)
            self.assertEqual(rows(out)[0]['dose']['status'],'待核')
            self.assertTrue(out['image_review_required'])
            self.assertFalse(edges(out,'剂量'))

    def test_ocr_diagnostic_separate(self):
        src=item('雲散甲根一錢',ocr=True)
        src['blocks'][0]['segments']=[dict(seg_type='large',text='雲散甲根'),
                                      dict(seg_type='single_track',text='一錢',status='review')]
        out=compile_one(src,object_(card(drug())))
        self.assertFalse(edges(out,'剂量'))
        diagnostic=compile_one(src,object_(card(drug())),'A6T')
        self.assertTrue(edges(diagnostic,'剂量'))
        self.assertIn('unverified_ocr_d',rows(diagnostic)[0]['warnings'])
        self.assertEqual(diagnostic['status'],'diagnostic_text_only')

    def test_quote_scoped_and_full(self):
        src=item('雲散甲根一錢乙葉一錢')
        doc=object_(card(drug(),drug('B1:乙葉','B1:一錢','2')))
        out=compile_one(src,doc,'A5')
        self.assertEqual(len(out['changes']),2)
        self.assertEqual(len(edges(out,'剂量')),2)
        self.assertFalse(edges(compile_one(src,doc,'A4'),'剂量'))
        for ch in out['changes']:
            self.assertTrue(ch['evidence'])
            self.assertIn('old_position',ch)
            self.assertTrue(ch['request_id'])

    def test_true_ambiguity(self):
        out=compile_one(item('雲散甲根一錢一錢'),object_(card(drug())))
        self.assertFalse(edges(out,'剂量'))

    def test_condition(self):
        src=item('雲散若渴加甲根一錢')
        doc=object_(card(drug(c='B1:若渴',op='加')))
        out=compile_one(src,doc)
        self.assertEqual(rows(out)[0]['role'],'addition')
        self.assertEqual(rows(out)[0]['operation_evidence'][0]['quote'],'加')
        self.assertEqual(edges(out,'组成')[0]['qualifier'],'若渴')
        self.assertFalse(edges(compile_one(src,object_(card(drug()))),'组成'))

    def test_attribute_source(self):
        src=item('雲散治身熱甲根一錢')
        doc=object_(card(drug(),a=[dict(k='主治',q='B1:治身熱',atoms=['身熱','頭痛'])]))
        out=compile_one(src,doc)
        self.assertEqual(len(edges(out,'主治')),1)
        self.assertEqual(edges(out,'主治')[0]['relation_evidence'][0]['quote'],'身熱')
        self.assertTrue(any(x['kind']=='attribute' for x in out['unresolved']))

    def test_heading_requires_literal_indication(self):
        src=item('雲散治身熱甲根一錢')
        f=card(drug(),t='B1:雲散治身熱')
        out=compile_one(src,object_(f))
        self.assertEqual(out['formulas'][0]['name_field']['value'],'雲散治身熱')
        f['a']=[dict(k='主治',q='B1:治身熱',atoms=['身熱'])]
        out=compile_one(src,object_(f))
        self.assertEqual(out['formulas'][0]['name_field']['value'],'雲散')
        self.assertEqual(out['changes'][0]['basis']['indication'][0]['quote'],'治身熱')
        self.assertEqual(len(edges(out,'主治')),1)

    def test_generic_modifiers_are_not_stripped(self):
        src=item('雲散加減治身熱甲根一錢')
        f=card(drug(),t='B1:雲散加減',a=[dict(k='主治',q='B1:治身熱')])
        out=compile_one(src,object_(f))
        self.assertEqual(out['formulas'][0]['name_field']['value'],'雲散加減')
        self.assertIn('check_title_qualifier',str(out['formula_sources']))

    def test_adjacent_predicate_requires_corroboration(self):
        f=card(drug(),t='B1:雲散主之',a=[dict(k='主治',q='B1:治身熱')])
        g=card(drug(h='B2:乙葉',d='B2:二分'),t='B2:月丸主之',fid='F2',
               a=[dict(k='主治',q='B2:治勞倦')])
        src=item('雲散主之治身熱甲根一錢','月丸主之治勞倦乙葉二分')
        a=compile_one(src,object_(f))
        self.assertEqual(a['formulas'][0]['name_field']['value'],'雲散主之')
        b=compile_one(src,object_(f,g))
        self.assertEqual([v['name_field']['value'] for v in b['formulas']],['雲散','月丸'])


class Requests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name)
        self.count=0
        self.views=[]
        self.replies=[]
        def send(payload,timeout):
            self.views.append(json.loads(json.loads(payload)['messages'][1]['content']))
            self.count+=1
            reply=self.replies.pop(0)
            return dict(model=FLASH,usage={'input':120,'output':80,'cached':0},
                        **(reply if 'status' in reply else dict(status='ok',document=reply)))
        self.client=Client(root/'ledger.csv',root/'cache',transport=send,sleeper=lambda s:None)

    def test_no_hints_and_cache(self):
        src=item('雲散甲根一錢')
        src.update(hints=['do not send'],rules=['do not send'],private='do not send')
        self.replies=[object_(card(drug()))]
        a=execute(self.client,src,settings=Settings(),stage='A4')
        b=execute(self.client,src,settings=Settings(),stage='A6')
        self.assertEqual(a['raw_responses'],b['raw_responses'])
        self.assertTrue(b['run']['trace'][0]['cache_hit'])
        self.assertEqual(self.count,1)
        self.assertEqual(set(self.views[0]),{'protocol','blocks'})
        self.assertNotIn('do not send',str(self.views[0]))
        self.assertEqual(len(edges(b,'剂量')),1)

    def test_protocols(self):
        src=item('雲散甲根乙葉各一錢')
        raw=object_(card(drug(d=None),drug('B1:乙葉',None,'2'),g=[
            dict(q='B1:各一錢',v='一錢',m='各',ids=['1','2'])]))
        SingleCards.model_validate(raw)
        self.replies=[raw]
        out=execute(self.client,src,settings=RequestSettings(FLASH))
        self.assertEqual(len(edges(out,'剂量')),2)
        with self.assertRaises(ValueError):
            RequestSettings(FLASH).body(dict(hints=[]))
        with self.assertRaises(ValueError):
            parse('{"formulas":[],"formulas":[]}')

    def test_metered_scoped_review(self):
        source=item('序文','雲散甲根一錢')
        original=pairs(source,object_(card(drug('B2:甲根','?'),t='B2:雲散')))
        t=tickets(source,original)[0]
        bad=dict(t,topics=['forged'])
        with self.assertRaises(ValueError):
            prepare_review(source,original,bad)
        for choices in (False,True):
            self.replies=[object_(card(drug('B2:甲根','B2:一錢'),t='B2:雲散'))]
            bundle=execute_review(self.client,source,original,t,model=FLASH,choices=choices)
            self.assertEqual('bindings' in self.views[-1]['review'],choices)
            self.assertEqual(self.views[-1]['blocks'][0]['scope'],'context')
            self.assertEqual(self.views[-1]['blocks'][1]['scope'],'target')
            out=replay(source,original,reviews=[bundle])
            self.assertEqual(rows(out)[0]['dose']['value'],'一錢')
            self.assertEqual(out['review_fields'],['dose'])
            self.assertEqual(len(edges(out,'剂量')),1)
        self.assertEqual(self.count,2)

    def test_nested(self):
        src=item('雲散甲根乙葉各一錢')
        raw=object_(dict(id='F1',t='B1:雲散',doses=[dict(q='B1:各一錢',v='一錢',m='各',
                              rows=[drug(d=None),drug('B1:乙葉',None,'2')])]))
        RunCards.model_validate(raw)
        self.replies=[raw]
        out=execute(self.client,src,settings=RequestSettings(FLASH,prompt='runs'))
        self.assertEqual(len(edges(out,'剂量')),2)
        self.assertEqual(out['raw_responses'][0]['wire_document'],raw)
        self.assertEqual(out['raw_responses'][0]['lineage'],[[0,0,0,0],[0,1,0,1]])

    def test_partial_failure(self):
        src=item('雲散甲根一錢','月丸乙葉二分')
        self.replies=[object_(card(drug())),dict(status='connection')]
        called=[]
        def fallback(section):
            called.append(section)
            return [section['blocks'][0]['text']]
        plan=RecoveryPlan(mode='W0',max_chars=6,context_chars=0,retries=0,depth=0)
        out=execute(self.client,src,settings=Settings(),plan=plan,fallback=fallback)
        self.assertEqual(self.count,2)
        self.assertEqual(len(edges(out,'剂量')),1)
        self.assertEqual([b['text'] for b in called[0]['blocks']],['月丸乙葉二分'])
        self.assertEqual(out['degraded'][0]['source'],'independent_fallback')
        self.assertNotIn('乙葉',str(out['graph']))

    def test_physical_split_and_retry(self):
        src=item('雲散甲根一錢','月丸乙葉二分')
        self.replies=[dict(status='invalid_json'),dict(status='invalid_json'),
                    object_(card(drug())),object_(card(drug('B2:乙葉','B2:二分'),t='B2:月丸'))]
        plan=RecoveryPlan(mode='W0',minimum=1,context_chars=0)
        out=execute(self.client,src,settings=Settings(),plan=plan)
        self.assertEqual(self.count,4)
        self.assertEqual(len(rows(out)),2)
        self.assertEqual(out['run']['roots'][0]['state'],'recovered')
        for v in self.views:self.assertNotIn('hints',v)
        l=Layout(src)
        with self.assertRaises(ValueError):check_windows(l,[(0,1,2,2)])
        self.assertEqual(split_physical(l,(0,0,2,2),plan),[(0,0,1,1),(1,1,2,2)])

    def test_provider_mismatch(self):
        src=item('雲散甲根一錢')
        self.client.transport=lambda payload,timeout:dict(status='ok',model='other',document=object_(card(drug())))
        out=execute(self.client,src,settings=Settings())
        self.assertEqual(out['run']['stopped'],'model_mismatch')
        self.assertFalse(out['graph']['edges'])

    def test_no_client(self):
        out=execute(None,item('雲散甲根一錢'),settings=None,fallback=lambda x:['local candidate'])
        self.assertFalse(out['triples'])
        self.assertEqual(out['degraded'][0]['suggestions'],['local candidate'])
        self.assertEqual(out['degraded'][0]['status'],'review')

    def test_partial_does_not_destroy_another_formula(self):
        self.replies=[object_(card(drug()),card(dict(i='2',h=None,d='?'),t='B1:月丸',fid='F2'))]
        out=execute(self.client,item('雲散甲根一錢月丸乙葉'),settings=Settings())
        self.assertEqual(len(rows(for_scoring(out))),2)
        self.assertEqual(len(edges(out,'组成')),1)
        self.assertEqual(out['run']['trace'][0]['status'],'schema_error')


class Review(unittest.TestCase):
    def test_only_pending_quantities_are_changed(self):
        src=item('雲散甲根酒洗一錢二分')
        for initial,expected in [('?','二分'),('B1:一錢','一錢')]:
            orig=pairs(src,object_(card(drug(d=initial,p='B1:缺文'))))
            t=tickets(src,orig)[0]
            sub=local_item(src,t)
            other=object_(card(drug(d='B1:二分',p='B1:酒洗')))
            out=replay(src,orig,reviews=[dict(ticket=t,item=sub,key='q',responses=pairs(sub,other))])
            self.assertEqual(rows(out)[0]['processing']['status'],'待核')
            # The second reading crosses a real intervening quantity.
            self.assertEqual(rows(out)[0]['dose']['value'],'待核' if initial=='?' else expected)

    def test_rebase_scoped_review(self):
        src=item('前文非方','再前文','雲散甲根一錢')
        doc=object_(card(drug('B3:甲根','?'),t='B3:雲散'))
        original=pairs(src,doc)
        ticket=tickets(src,original)[0]
        sub=local_item(src,ticket)
        simple=question(src,ticket)
        self.assertNotIn('bindings',simple)
        self.assertNotIn('一錢',str(simple))
        choice=question(src,ticket,choices=True)
        self.assertIn('一錢',str(choice['bindings']))
        review=object_(card(drug('B2:甲根','B2:一錢'),t='B2:雲散'))
        bundle=dict(ticket=ticket,key='q',item=sub,responses=pairs(sub,review))
        out=replay(src,original,reviews=[bundle])
        self.assertEqual(rows(out)[0]['dose']['value'],'一錢')
        self.assertEqual(rows(out)[0]['candidate']['d'],'?')
        original_text='前文非方再前文雲散甲根一錢'
        self.assertEqual(Layout(src).raw,original_text)
        start=original_text.index('一錢')
        self.assertEqual(out['changes'][0]['new_position'],(start,start+len('一錢')))
        self.assertEqual(original_text[slice(*out['changes'][0]['new_position'])],'一錢')
        self.assertEqual(out['changes'][0]['evidence'][0]['page_id'],'p3')
        self.assertEqual(out['raw_responses'][0]['document'],doc)
        self.assertEqual(out['review_log'][0]['status'],'updated')

    def test_review_never_creates_negative(self):
        src=item('雲散甲根右為末')
        orig=pairs(src,object_(card(drug(d='?'))))
        t=tickets(src,orig)[0]
        sub=local_item(src,t)
        rev=object_(card(drug(d='-')))
        out=replay(src,orig,reviews=[dict(ticket=t,item=sub,key='q',responses=pairs(sub,rev))])
        self.assertEqual(rows(out)[0]['dose']['status'],'待核')
        self.assertFalse(edges(out,'剂量'))

    def test_review_tamper(self):
        src=item('雲散甲根一錢')
        orig=pairs(src,object_(card(drug(d='?'))))
        t=tickets(src,orig)[0]
        sub=local_item(src,t)
        sub['blocks'][0]['text']='變更'
        with self.assertRaises(ValueError):
            replay(src,orig,reviews=[dict(ticket=t,item=sub,key='q',responses=[])])


class Adversarial(unittest.TestCase):
    def test_thirty_injections_and_known_limit(self):
        probes=list(cases())
        self.assertEqual(len(probes),30)
        for probe in probes:
            with self.subTest(probe=probe['id']):
                out=compile_one(probe['item'],probe['reply'])
                row=next((r for r in rows(out) if r['raw_index']==probe['focus']),{})
                if probe['id']=='S24':
                    self.assertTrue(out['image_review_required'])
                    # Perfect text alignment cannot detect this image-side substitution.
                    self.assertEqual(row['dose']['value'],'一錢')
                    continue
                if probe['expected']=='correct':
                    self.assertEqual(row[probe['field']]['value'],probe['accept'])
                else:
                    self.assertNotEqual(row.get('field_states',{}).get(probe['field']),'confirmed')

    def test_thirty_controls(self):
        bank=list(controls())
        self.assertEqual(len(bank),30)
        for probe in bank:
            with self.subTest(probe=probe['id']):
                out=compile_one(probe['item'],probe['reply'])
                self.assertEqual(rows(out)[0]['dose']['value'],probe['accept'])
                self.assertEqual(len(edges(out,'组成')),len(rows(out)))
                self.assertEqual(len(edges(out,'剂量')),len(rows(out)))


if __name__=='__main__':
    unittest.main()
