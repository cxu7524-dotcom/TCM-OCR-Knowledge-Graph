"""Reliability tests. No network, patient records, real API keys or project data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests.test_semantic_card import layout, row, doc, normal, table
from extract.semantic_card.autodl import Client, response, Settings
from extract.semantic_card.budget import Ledger, BudgetStop, FLASH, ceiling
from extract.semantic_card.protocol import parse_content


class ParserTests(unittest.TestCase):
    def test_invalid_content_has_safe_diagnostics(self):
        cases=[('','empty'),('  ','whitespace'),('{"x": ','syntax'),
               ('{"x":0,"x":2}','duplicate_json_key'),('{"x":NaN}','invalid_number'),
               ('{"x":-Infinity}','invalid_number'),('{"x":1e999}','invalid_number'),
               ('['*90+']'*90,'excessive_depth'),('{"x":"\\ud800"}','invalid_unicode')]
        for raw,why in cases:
            with self.subTest(why=why):
                value=response(normal(raw))
                self.assertEqual(value['diagnostic']['reason'],why)
                self.assertNotIn('document',value)
                self.assertEqual(value['diagnostic']['chars'],len(raw))
                if why=='syntax': self.assertEqual(value['diagnostic']['position'],6)
        self.assertEqual(parse_content('{"a":1,"a":0}'),('invalid_json',None))

    def test_schema_paths_are_sanitized(self):
        v=response(normal('{"formulas":[{"id": 3,"weird_secret": 1}]}'))
        self.assertEqual(v['status'],'schema_error')
        err=v['diagnostic']['schema']
        self.assertTrue({'missing','extra_forbidden','string_type'}<={x['type'] for x in err})
        self.assertNotIn('weird_secret',str(err))

    def test_rejects_protected_content(self):
        for s in ['{"x":"<think>hidden"}','{"x":"\\u003cthink>secret"}','{"x":"Bearer foo"}',
                  '{"reasoning_content":"hidden"}','{"x":"authorization:abc"}']:
            a=response(normal(s))
            self.assertEqual(a['status'],'unsafe_response')
            self.assertNotIn('document',a)

    def test_no_unsafe_metadata(self):
        model=normal()
        model['choices'][0]['message']['reasoning_content']='forbidden-string'
        model['id']='forbidden-string'
        self.assertNotIn('forbidden-string',str(response(model)))
        self.assertEqual(response(normal('abcd',finish='length'))['diagnostic']['chars'],4)


def message(d):
    x=response(normal(json.dumps(d,ensure_ascii=False) if isinstance(d,dict) else d))
    x.update(http=200)
    return x


class ResilienceTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)
        self.l=layout('流光散','碧梗一錢')
        self.good=message(doc(row()))
        self.sent=[]
        self.queue=[]

    def client(self):
        def send(payload,timeout):
            self.sent.append(json.loads(payload))
            value=self.queue.pop(0)
            if isinstance(value,BaseException): raise value
            return dict(value)
        return Client(self.path/'ledger.csv',self.path/'cache',send,sleeper=lambda _:None)

    def execute(self,queue,**opts):
        from extract.semantic_card.execution import collect_resilient, RecoveryPlan
        client=self.client()
        self.queue=list(queue)
        plan=opts.pop('plan',RecoveryPlan())
        return collect_resilient(client,self.l,plan=plan,experiment='test',formal=True,**opts)

    def test_recover_json(self):
        result=self.execute([message('{'),self.good])
        self.assertEqual([x['status'] for x in result.trace],['invalid_json','ok'])
        self.assertEqual(result.leaves[0][1]['source'],'model_retry')
        self.assertEqual(result.trace[1]['parent'],result.trace[0]['request_id'])
        self.assertEqual(len(self.sent),2)
        again=self.execute([])
        self.assertEqual(len(self.sent),2)
        self.assertEqual(again.leaves[0][1]['request_id'],result.leaves[0][1]['request_id'])
        self.assertTrue(all(x['cache_hit'] for x in again.trace))

    def test_timeout_rate_server_whitespace(self):
        for j,error in enumerate([TimeoutError(),dict(status='rate_limit'),dict(status='server_error'),message('  '),message('')]):
            with self.subTest(error=j):
                result=self.execute([error,self.good],trial='stress'+str(j))
                self.assertEqual(len(result.trace),2)
                self.assertEqual(result.leaves[0][1]['status'],'ok')
        self.assertGreaterEqual(self.client().ledger.total(),2*ceiling(FLASH))

    def test_invalid_then_unresolved(self):
        out=self.execute([message('{'),message('no')])
        self.assertEqual(len(self.sent),2)
        self.assertEqual(out.leaves[0][1]['source'],'unresolved_window')
        self.assertEqual(out.trace[-1]['state'],'recoverable_failure')

    def test_credential_or_model_stops(self):
        for status in ('authentication','model_unavailable','redirect','unsafe_response'):
            out=self.execute([dict(status=status)],trial=status)
            self.assertEqual(len(out.trace),1)
            self.assertEqual(out.trace[0]['state'],'permanent_failure')

    def test_truncation_budget_grows(self):
        self.execute([response(normal(finish='length')),self.good])
        self.assertEqual([b['max_tokens'] for b in self.sent],[8192,16384])

    def test_partial_schema(self):
        bad=doc(row(),row(i='x',h=4))
        bad['formulas']+=[{},dict(id=12)]
        bad['private_extra']=5
        out=self.execute([message(bad)])
        self.assertEqual(len(self.sent),1)
        self.assertEqual(out.leaves[0][1]['source'],'model_partial_salvage')
        self.assertTrue(out.trace[0]['usable'])
        self.assertFalse(out.trace[0]['schema_ok'])

    def test_unrecoverable_schema_then_good(self):
        out=self.execute([message({'formulas':[{}]}),self.good])
        self.assertEqual(len(out.trace),2)
        self.assertEqual(out.trace[0]['reason'],'no_valid_cards')

    def test_bad_citation_protocol_retries(self):
        out=self.execute([message(doc(row(),t='流光散')),self.good])
        self.assertEqual(len(out.trace),2)
        self.assertEqual(out.trace[0]['reason'],'citation_protocol')

    def test_interruption_after_receipt(self):
        # An immutable receipt must settle the prior reservation without re-sending.
        with patch.object(Ledger,'settle',side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.execute([self.good])
        self.assertEqual(self.client().ledger.total(),ceiling(FLASH))
        out=self.execute([])
        self.assertEqual(len(self.sent),1)
        self.assertTrue(out.trace[0]['cache_hit'])
        self.assertLess(self.client().ledger.total(),1)

    def test_interruption_in_transport_is_uncertain(self):
        with self.assertRaises(KeyboardInterrupt): self.execute([KeyboardInterrupt()])
        out=self.execute([])
        self.assertEqual(len(self.sent),1)
        self.assertEqual(out.trace[0]['state'],'uncertain')
        self.assertEqual(out.leaves[0][1]['source'],'unresolved_window')
        self.assertEqual(self.client().ledger.total(),ceiling(FLASH))

    def test_corrupt_primary_recovered_from_receipt(self):
        out=self.execute([self.good])
        key=out.trace[0]['cache_key']
        (self.path/'cache'/(key+'.json')).write_text('!',encoding='utf8')
        out=self.execute([])
        self.assertTrue(out.trace[0]['cache_hit'])
        self.assertEqual(len(self.sent),1)
        self.assertEqual(out.leaves[0][1]['status'],'ok')

    def test_missing_journal_keeps_unknown(self):
        out=self.execute([self.good])
        for path in (self.path/'cache').rglob('*.json'): path.write_text('{}',encoding='utf8')
        out=self.execute([])
        self.assertEqual(out.trace[0]['state'],'uncertain')
        self.assertEqual(len(self.sent),1)

    def test_insufficient_budget(self):
        for i in range(9):
            self.client().ledger.reserve(experiment='prior',sample='s',model=FLASH,prompt='p1',thinking='disabled',
                                         key=str(i),strategy='resilient')
        out=self.execute([])
        self.assertFalse(self.sent)
        self.assertEqual(out.trace[0]['status'],'budget_limit')

    def test_identity_separates_trials_and_layout(self):
        self.execute([self.good])
        self.execute([self.good],trial='2')
        self.l=layout('流光散',[('large','碧梗'),('single_track','一錢')])
        self.execute([self.good])
        self.assertEqual(len(self.sent),3)
