"""These tests use only invented, local fixtures and stubbed HTTP responses."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib import error

from extract.semantic_card.autodl import Client, Settings, response, http_once, BASE
from extract.semantic_card.budget import Ledger, BudgetStop, FLASH, PRO, ceiling, price, CN
from extract.semantic_card.compiler import compile_cards, Compiler
from extract.semantic_card.protocol import Cards, parse_content, system_prompt
from extract.semantic_card.pipeline import replay
from extract.semantic_card.layout import Layout, GroundingError


def layout(*lines):
    blocks=[]
    for i,line in enumerate(lines):
        pg=i+1
        if isinstance(line,str): line=[('large',line)]
        blocks.append(dict(page_id='p'+str(pg),page_no=pg,col_id=1,block_ref='p'+str(pg)+':1',
                           text=''.join(t for k,t in line),bbox=[0,0,10,40],
                           segments=[dict(seg_type=k,text=t,group_id=1) for k,t in line]))
    return Layout(dict(id='sample',blocks=blocks))


def row(h='B2:碧梗',d='B2:一錢',i='1',**kw):
    return dict(i=i,h=h,d=d,**kw)


def doc(*rows,t='B1:流光散',**extra):
    return dict(formulas=[dict(id='F1',t=t,rows=list(rows),**extra)])


def table(res):
    return [r for f in res['formulas'] for r in f['rows']]


def normal(content='{"formulas":[]}',finish='stop'):
    return dict(model=FLASH,choices=[dict(finish_reason=finish,message=dict(content=content))],
                usage=dict(prompt_tokens=150,completion_tokens=40,prompt_cache_hit_tokens=50,
                           completion_tokens_details=dict(reasoning_tokens=10)))


class Semantics(unittest.TestCase):
    def test_unknown(self):
        r=compile_cards(layout('流光散','碧梗一錢'),doc(row()))
        self.assertEqual(table(r)[0]['herb']['value'],'碧梗')
        self.assertEqual(len(r['graph']['edges']),2)

    def test_compound_across_columns(self):
        r=compile_cards(layout('流光散','青木','芽二分'),doc(row('B2:青木|B3:芽','B3:二分')))
        self.assertEqual(len(table(r)[0]['herb']['source']['sources']),2)
        self.assertEqual(len(r['triples'][0]['relation_evidence']),2)

    def test_preparation(self):
        r=compile_cards(layout('流光散','碧梗蜜炙一錢'),doc(row(p='B2:蜜炙')))
        self.assertEqual(table(r)[0]['processing']['value'],'蜜炙')
        self.assertIn('炮制',[x['relation'] for x in r['graph']['edges']])

    def test_long_processing(self):
        r=compile_cards(layout('流光散','碧梗去皮酒浸','一宿晒乾炒焦一錢'),doc(row(
            d='B3:一錢',p='B2:去皮酒浸|B3:一宿晒乾炒焦')))
        self.assertEqual(len(r['triples'][-1]['relation_evidence']),2)

    def test_prefix(self):
        r=compile_cards(layout('流光散','酒洗碧梗一錢'),doc(row(p='B2:酒洗')))
        self.assertEqual(table(r)[0]['processing']['value'],'酒洗')

    def test_equal_doses(self):
        r=compile_cards(layout('流光散','碧梗一錢銀葉一錢'),doc(row(),row(h='B2:銀葉',i='2')))
        self.assertEqual([x['dose']['source']['sources'][0]['block_raw_range'] for x in table(r)],[[2,4],[6,8]])

    def test_unresolved_duplicate(self):
        r=compile_cards(layout('流光散','碧梗一錢又一錢'),doc(row()))
        self.assertFalse(table(r))
        self.assertEqual(r['unresolved'][0]['reason'],'ambiguous')

    def test_segment_disambiguates(self):
        l=layout('流光散',[('large','碧梗'),('dual_right','一錢'),('dual_left','一錢')])
        self.assertEqual(l.matches('B2.S3:一錢'),[(7,9)])
        self.assertEqual(l.matches('B2#2:一錢'),[(7,9)])

    def test_shared_groups(self):
        herbs=[row('B2:'+h,'@'+g,str(i)) for i,(h,g) in enumerate(zip('甲乙丙丁','AABB'))]
        groups=[dict(i='A',q='B2:各二錢',v='二錢',m='各',ids=['0','1']),
                dict(i='B',q='B2:各三分',v='三分',m='各',ids=['2','3'])]
        r=compile_cards(layout('流光散','甲乙各二錢丙丁各三分'),doc(*herbs,g=groups))
        self.assertEqual([h['dose']['value'] for h in table(r)],['二錢','二錢','三分','三分'])
        self.assertEqual(len(set(h['shared_group_id'] for h in table(r))),2)

    def test_cross_page_group(self):
        l=layout('流光散','碧梗','銀葉各一','錢')
        g=dict(i='A',q='B3:各一|B4:錢',m='各',v='一錢',ids=['1','2'])
        r=compile_cards(l,doc(row(d='@A'),row('B3:銀葉','@A','2'),g=[g]))
        self.assertEqual(len(table(r)),2)
        self.assertEqual(len(table(r)[0]['dose']['source']['sources']),2)
        self.assertEqual(table(r)[0]['source_page_id'],'p2')

    def test_broken_shared_group(self):
        g=dict(i='A',q='B3:各一錢',m='各',v='一錢',ids=['1','3'])
        r=compile_cards(layout('流光散','碧梗','銀葉各一錢'),doc(row(d='@A'),row('B3:銀葉','@A','2'),g=[g]))
        self.assertFalse(table(r))
        self.assertEqual(r['unresolved'][0]['reason'],'dangling_reference')

    def test_schema_quarantine(self):
        g=dict(i='A',q='B2:各一錢',m='各',v='一錢',ids=['1'])
        doc1=doc(row(d='@A'),row('B2:銀葉','B2:三分','2'),g=[g])
        self.assertEqual(parse_content(json.dumps(doc1))[0],'schema_error')
        r=compile_cards(layout('流光散','碧梗各一錢銀葉三分'),doc1)
        self.assertEqual([x['herb']['value'] for x in table(r)],['銀葉'])
        self.assertIn('schema',[x['reason'] for x in r['unresolved']])

    def test_song_does_not_close_composition(self):
        l=layout('流光散歌曰碧梗煎湯服','銀葉三分')
        d=doc(row('B2:銀葉','B2:三分'),a=[dict(k='方歌',q='B1:歌曰碧梗煎湯服')])
        self.assertEqual(len(table(compile_cards(l,d))),1)

    def test_verse(self):
        l=layout([('large','流光散'),('dual_right','碧梗一錢'),('dual_left','銀葉入煎')],'山花五分')
        r=compile_cards(l,doc(row('B1:碧梗','B1:一錢'),row('B2:山花','B2:五分','2')))
        self.assertEqual([x['herb']['value'] for x in table(r)],['山花'])

    def test_comment(self):
        self.assertFalse(table(compile_cards(layout('流光散','張氏曰碧梗一錢'),doc(row()))))

    def test_quoted_formula(self):
        self.assertFalse(compile_cards(layout('另用流光散','碧梗一錢'),doc(row()))['formulas'])

    def test_modification(self):
        r=compile_cards(layout('流光散','若咳加碧梗一錢'),doc(row(c='B2:若咳',op='加')))
        self.assertEqual(table(r)[0]['role'],'addition')
        self.assertEqual(r['triples'][0]['qualifier'],'若咳')
        self.assertTrue(r['triples'][0]['condition_evidence'])

    def test_modification_not_base(self):
        self.assertFalse(table(compile_cards(layout('流光散','若咳加碧梗一錢'),doc(row()))))

    def test_administration(self):
        self.assertFalse(table(compile_cards(layout('流光散','碧梗每服一錢'),doc(row()))))

    def test_absence_vs_uncertainty(self):
        l=layout('流光散','碧梗每服一錢')
        self.assertEqual(table(compile_cards(l,doc(row(d='-'))))[0]['dose']['status'],'原文未载')
        self.assertFalse(table(compile_cards(l,doc(row(d='?')))))
        self.assertFalse(table(compile_cards(layout('流光散','碧梗一錢'),doc(row(d='-')))))

    def test_indications(self):
        r=compile_cards(layout('流光散治腹脹身痛','碧梗一錢'),doc(row(),a=[dict(k='主治',q='B1:治腹脹身痛',atoms=['腹脹','身痛'])]))
        self.assertEqual([e['value'] for e in r['entities'] if e['type']=='主治'],['腹脹','身痛'])

    def test_invention(self):
        r=compile_cards(layout('流光散','銀葉一錢'),doc(row()))
        self.assertFalse(table(r))
        self.assertEqual(r['unresolved'][0]['reason'],'quote_absent')

    def test_rewrite(self):
        self.assertFalse(table(compile_cards(layout('流光散','碧梗一錢'),doc(row(d='B2:一钱')))))

    def test_real_word_wrong_subject(self):
        d=doc(row('B4:銀葉','B4:一錢'))
        d['formulas'].append(dict(id='F2',t='B3:明溪丸',rows=[]))
        r=compile_cards(layout('流光散','碧梗一錢','明溪丸','銀葉一錢'),d)
        self.assertFalse(table(r))
        self.assertFalse(r['graph']['edges'])

    def test_illegal_references(self):
        l=layout('流光散','碧梗一錢','銀葉三分')
        for q in ('B8:銀葉','B2.S3:碧梗','B3:銀葉|B2:碧梗','B2:碧梗|B3:銀葉','B2#3:碧梗'):
            with self.subTest(q=q), self.assertRaises(GroundingError): l.matches(q)

    def test_duplicate_ids(self):
        self.assertFalse(table(compile_cards(layout('流光散','碧梗一錢'),doc(row(),row()))))

    def test_continuation_needs_anchor(self):
        r=compile_cards(layout('流光散','碧梗一錢'),doc(row(),kind='continuation',pre='absent'))
        self.assertFalse(r['formulas'])

    def test_windows(self):
        l=layout('流光散','碧梗一錢','銀葉三分')
        windows=list(l.windows(4,12))
        c=Compiler(l)
        for w in windows: c.ingest(doc(row(),row('B3:銀葉','B3:三分','2')),w)
        res=c.finish()
        self.assertEqual(len(table(res)),2)
        self.assertEqual(len(res['formulas']),1)
        self.assertIn('context',[b['scope'] for b in l.wire(windows[0])['blocks']])

    def test_ablation(self):
        l=layout('流光散','碧梗一錢')
        self.assertFalse('segments' in l.wire(level=1)['blocks'][0])
        self.assertEqual(l.wire(level=0)['blocks'][0]['text'],'流光散碧梗一錢')
        self.assertEqual(l.matches('B1:碧梗',level=0),[(3,5)])
        self.assertNotIn('hints',l.wire())

    def test_strict_prompt_examples(self):
        samples=[line for line in system_prompt().splitlines() if line.startswith('{')]
        self.assertGreaterEqual(len(samples),2)
        for s in samples: self.assertEqual(parse_content(s)[0],'ok')

    def test_fallback_label(self):
        w=dict(id='sample',blocks=[dict(page_id='p',page_no=1,col_id=1,text='例',block_ref='b')])
        p=replay(w,[(None,dict(status='timeout'))],fallback={'id':'sample','formulas':[]})
        self.assertEqual(p['mode'],'rules_fallback')
        self.assertEqual(replay(w,[(None,dict(status='timeout'))])['mode'],'incomplete')


class Transport(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.p=Path(d.name)
        self.ledger=self.p/'ledger.csv'
        self.calls=[]
        self.l=layout('流光散','碧梗一錢')

    def client(self,results):
        def send(blob,timeout):
            self.calls.append(blob)
            return results.pop(0)
        return Client(self.ledger,self.p/'cache',send,sleeper=lambda _:None)

    def test_invalid_content(self):
        for s,status in [('', 'empty'),(' \n ', 'whitespace'),('x','invalid_json'),('{}','schema_error'),
                         ('{"a":1,"a":2}','invalid_json'),('{"formulas":null}','schema_error')]:
            self.assertEqual(response(normal(s))['status'],status)
        self.assertEqual(response(normal(finish='length'))['status'],'truncated')
        self.assertEqual(response({'choices':[]})['status'],'invalid_response')

    def test_no_reasoning_recorded(self):
        d=normal()
        d['choices'][0]['message']['reasoning_content']='discarded'
        a=response(d)
        self.assertNotIn('discarded',json.dumps(a))
        self.assertEqual(a['usage']['reasoning'],10)
        self.assertEqual(a['usage']['cached'],50)

    def test_cache(self):
        c=self.client([response(normal()),response(normal())])
        r1=c.extract(self.l)
        r2=self.client([]).extract(self.l)
        self.assertFalse(r1['cache_hit'])
        self.assertTrue(r2['cache_hit'])
        self.assertEqual(r1['cache_key'],r2['cache_key'])
        r3=c.extract(self.l,level=1)
        self.assertNotEqual(r1['cache_key'],r3['cache_key'])
        self.assertEqual(len(self.calls),2)

    def test_offline_never_sends(self):
        c=self.client([])
        c.offline=True
        with self.assertRaises(BudgetStop): c.extract(self.l)
        self.assertFalse(self.calls)

    def test_exact_endpoint(self):
        with patch.dict(os.environ,{'TCM_LLM_BASE_URL':BASE+'.example','TCM_LLM_BACKEND':'cloud'}):
            with self.assertRaises(BudgetStop): http_once(None,1)

    def test_retry_bounded(self):
        c=self.client([{'status':'rate_limit'},response(normal())])
        self.assertEqual(c.extract(self.l)['status'],'ok')
        self.assertEqual(len(self.calls),2)
        self.assertLess(c.ledger.total(),1)

    def test_credential_failure_single(self):
        c=self.client([{'status':'authentication'}])
        self.assertEqual(c.extract(self.l)['status'],'authentication')
        self.assertEqual(len(self.calls),1)

    def test_errors_hold_funds(self):
        c=self.client([{'status':'timeout'},{'status':'server_error'}])
        self.assertEqual(c.extract(self.l)['status'],'server_error')
        self.assertEqual(c.ledger.total(),ceiling(FLASH)*2)

    def test_single_formal_call(self):
        c=self.client([{'status':'timeout'}])
        c.extract(self.l,formal=True,retries=0)
        self.assertEqual(len(self.calls),1)
        with self.assertRaises(ValueError): c.extract(self.l,formal=True,retries=1)

    def test_budget_restart(self):
        c=Ledger(self.ledger)
        def reserve(i):
            try:
                return Ledger(self.ledger).reserve(experiment='test',sample='s',model=PRO,prompt='p1',thinking='disabled',key=str(i))
            except BudgetStop:
                return None
        with ThreadPoolExecutor(max_workers=4) as pool:
            r=list(pool.map(reserve,range(10)))
        self.assertEqual(len([s for s in r if s]),2)
        self.assertEqual(c.total(),ceiling(PRO)*2)
        self.assertLessEqual(c.total(),100)

    def test_pending_request_no_duplicate(self):
        c=Ledger(self.ledger)
        c.reserve(experiment='test',sample='s',model=FLASH,prompt='p1',thinking='disabled',key='k')
        with self.assertRaises(BudgetStop):
            Ledger(self.ledger).reserve(experiment='test',sample='s',model=FLASH,prompt='p1',thinking='disabled',key='k')

    def test_calendar_and_discount(self):
        f=datetime(2026,12,18,10,tzinfo=CN)
        s=datetime(2026,12,19,10,tzinfo=CN)
        self.assertEqual(float(price(FLASH,1000000,1000000,0,f,f)[0]),10)
        self.assertEqual(float(price(FLASH,1000000,1000000,1000000,s,s)[0]),4.02)

    def test_headers_not_forwarded(self):
        from extract.llm_local import _NoRedirect
        self.assertIsNone(_NoRedirect().redirect_request(None,None,302,'',{},'https://example.invalid'))

    def test_wire_has_no_local_fields(self):
        c=self.client([response(normal())])
        c.extract(self.l)
        model_json=json.loads(self.calls[0])
        user=json.loads(model_json['messages'][1]['content'])
        self.assertNotIn('hints',user)
        self.assertNotIn('bbox',user['blocks'][0])
        self.assertNotIn('sample',model_json['messages'][1]['content'])
        self.assertEqual(user['blocks'][1]['segments'][0]['seg_type'],'large')
        self.assertEqual(user['blocks'][1]['segments'][0]['text'],'碧梗一錢')
