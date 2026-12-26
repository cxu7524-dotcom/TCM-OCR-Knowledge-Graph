"""Synthetic release regressions. No historical answers, provider or live credentials."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from unittest import TestCase
from unittest.mock import patch

from extract.deepseek_primary import (PrimaryClient, RequestSettings, execute, replay,
                                       workbench_view)
from extract.deepseek_primary.requests import collect
from extract.deepseek_primary.verification import revision
from extract.semantic_card.autodl import FLASH, Settings, response
from extract.semantic_card.budget import BudgetStop
from extract.semantic_card.layout import Layout
from extract.semantic_card.protocol import parse
from tests.primary_fixtures import card, drug, group, item, object_, pairs


def run(source, document, **kw):
    return replay(source,pairs(source,document),**kw)


def grouped():
    return card(drug(d='@G1'),drug('B1:乙葉','@G1','2'),g=[group()])


def first(doc):
    return doc['formulas'][0]['rows'][0]


def receipts(doc,kind):
    return [x for x in doc['review_tickets'] if x['risk_type']==kind]


def confirmed(source,a,b):
    layout = Layout(source)
    block = source['blocks'][0]
    return dict(page_id=block['page_id'],block_ref=block['block_ref'],start=a,end=b,
                bbox=block['bbox'],text=block['text'][a:b],source_version=revision(layout,source),
                source='synthetic-test-only',review_id='fixture-1')


class ScopeAndTickets(TestCase):
    def test_context_duplicate_does_not_poison_targets(self):
        source = item('雲散甲根乙葉各一錢','石丸丙子二錢')
        damaged = grouped()
        damaged['g'][0]['ids'] = ['1']
        other = card(drug('B2:丙子','B2:二錢'),t='B2:石丸',fid='F2')
        data = [((0,0,1,2),dict(request_id='a',status='ok',document=object_(grouped()))),
                ((0,1,2,2),dict(request_id='b',status='ok',document=object_(damaged,other)))]
        doc = replay(source,data)
        self.assertEqual(doc['input_row_count'],3)
        self.assertEqual(doc['raw_responses'][1]['document'],data[1][1]['document'])
        self.assertEqual(sum(e['relation']=='剂量' for e in doc['graph']['edges']),3)

    def test_context_heading_is_still_a_boundary(self):
        src = item('雲散甲根','石丸二錢')
        a = object_(card(drug(d='B2:二錢')),card(t='B2:石丸',fid='F2'))
        doc = replay(src,[((0,0,1,2),dict(status='ok',document=a)),
                          ((1,1,2,2),dict(status='ok',document=object_()))])
        self.assertIn('dose_outside_card',first(doc)['field_reasons']['dose'])

    def test_continuation_and_target_attributes(self):
        src = item('雲散','甲根一錢治甲候')
        f = card(drug('B2:甲根','B2:一錢'),kind='continuation',pre='B1:雲散',
                 a=[dict(k='主治',q='B2:治甲候',atoms=['甲候'])])
        win = [((0,0,1,1),dict(status='ok',document=object_(card()))),
               ((0,1,2,2),dict(status='ok',document=object_(f)))]
        doc = replay(src,win)
        self.assertTrue(first(doc)['cross_half_leaf'])
        self.assertEqual(first(doc)['dose']['status'],'已识别')
        self.assertEqual(first(doc)['located_fields']['title']['evidence'][0]['page_id'],'p1')
        f['rows'] = []
        self.assertEqual(replay(src,win)['formulas'][0]['attributes'][0]['value'],'甲候')

    def test_preposed_must_be_repeated_adjacent_and_uncontested(self):
        source = item('治甲候雲散甲根一錢','舒乙石丸乙葉二錢')
        raw = object_(card(drug(),a=[dict(k='主治',q='B1:治甲候',atoms=['甲候'])]),
                      card(drug('B2:乙葉','B2:二錢'),t='B2:石丸',fid='F2',
                           a=[dict(k='功效',q='B2:舒乙')]))
        doc = run(source,raw)
        self.assertEqual([f['attributes'][0]['kind'] for f in doc['formulas']],['主治','功效'])
        self.assertTrue(all(f['auxiliary'][0]['quote_evidence'] for f in doc['formulas']))
        for prefix,q in [('舒乙附','舒乙'),('二分舒乙','二分舒乙'),('又方舒乙','又方舒乙')]:
            different = deepcopy(raw)
            different['formulas'][1]['a'][0]['q']='B2:'+q
            s = item('治甲候雲散甲根一錢',prefix+'石丸乙葉二錢')
            review = run(s,different)
            self.assertFalse(any(f['attributes'] for f in review['formulas']))
            self.assertEqual(len(review['formulas'][1]['pending_attributes']),1)
            self.assertTrue(receipts(review,'attribute'))
        raw['formulas'][0]['a'].append(dict(k='功效',q='B2:舒乙'))
        self.assertFalse(run(source,raw)['formulas'][1]['attributes'])

    def test_one_conflict_one_title_ticket_preserves_rows(self):
        entry = grouped()
        entry.update(t='B1:舒甲雲散',a=[dict(k='功效',q='B1:舒甲')])
        s = item('舒甲雲散甲根乙葉各一錢')
        doc = run(s,object_(entry))
        f, = doc['formulas']
        ticket, = receipts(doc,'title_boundary')
        self.assertEqual(f['name_field']['value'],'舒甲雲散')
        self.assertEqual(ticket['affected_count'],2)
        self.assertEqual(ticket['evidence'][0]['quote'],'舒甲雲散')
        self.assertEqual(set(ticket['affected_rows']),{x['occurrence_id'] for x in f['rows']})
        for r in f['rows']:
            self.assertEqual(r['ownership_status'],'待核')
            self.assertIn(r['candidate_edges']['owner'],ticket['affected_edges'])
            self.assertEqual(r['located_fields']['dose']['value'],'一錢')
            self.assertFalse(r['publish_approved'])
        self.assertFalse(doc['graph']['edges'])
        self.assertFalse(doc['publication']['graph']['edges'])
        self.assertNotIn('graph',workbench_view(doc))
        self.assertEqual(doc['review_tickets'],run(s,object_(entry))['review_tickets'])

    def test_length_warning_alone_keeps_local_ownership(self):
        names = ['雲散']*7+['流光九色上元連枝雲散']
        s = item(*(t+'甲根一錢' for t in names))
        raw = object_(*(card(drug(f'B{i}:甲根',f'B{i}:一錢'),t=f'B{i}:'+t,fid=f'F{i}')
                        for i,t in enumerate(names,1)))
        doc = run(s,raw)
        t, = receipts(doc,'title_boundary')
        self.assertEqual(t['risk_reason'],'volume_length_outlier')
        self.assertEqual(t['priority'],'normal')
        self.assertEqual(doc['formulas'][-1]['rows'][0]['ownership_status'],'已识别')

    def test_missing_box_and_unplaced_do_not_disappear(self):
        s = item('雲散甲根')
        s['blocks'][0].pop('bbox')
        doc = run(s,object_(card(drug(d='?'),drug('B1:無字','?','2'))))
        self.assertEqual(doc['input_row_count'],2)
        self.assertTrue(receipts(doc,'unplaced'))
        for t in doc['review_tickets']:
            self.assertIsNone(t['bbox'])
            self.assertFalse(t['location_available'])
        self.assertEqual(doc['unplaced'][0]['candidate']['h'],'B1:無字')
        self.assertFalse(doc['publication']['triples'])

    def test_disjoint_fragments_can_be_located_but_do_not_form_one_claim(self):
        s = item('雲散甲根一錢治甲另乙')
        d = run(s,object_(card(drug(),a=[dict(k='主治',q='B1:治甲|B1:乙')])))
        f, = d['formulas']
        self.assertFalse(f['attributes'])
        pending, = f['pending_attributes']
        self.assertFalse(pending['locations'])
        self.assertEqual([x['quote'] for x in pending['context_locations']],['治甲','乙'])
        t, = receipts(d,'attribute')
        self.assertTrue(all(x['role']=='context_fragment' for x in t['evidence']))
        self.assertFalse(t['semantic_verified'])

    def test_edited_projection_requires_replay(self):
        d = run(item('雲散甲根一錢'),object_(card(drug())))
        workbench_view(d)
        for changed in ('field','group','publish','response'):
            with self.subTest(changed):
                edit = deepcopy(d)
                if changed=='field':
                    first(edit)['located_fields']['herb']['value']='改'
                elif changed=='group':
                    first(edit)['candidate_group_id']='forged'
                elif changed=='publish':
                    edit['publication']['graph']['edges'].append({})
                else:
                    edit['raw_responses'][0]['document']['formulas'].clear()
                with self.assertRaises(ValueError):
                    workbench_view(edit)


class Verification(TestCase):
    def test_partial_glyph_verification_and_locality(self):
        s = item([('large','雲散甲根'),('single_track','一錢'),
                  ('large','乙葉二錢')],ocr=True)
        s['blocks'][0]['segments'][1]['status']='review'
        raw = object_(card(drug(),drug('B1:乙葉','B1:二錢','2')))
        left = confirmed(s,4,5)
        before = run(s,raw,verified_regions=[left],verify_region=lambda r:r==left)
        self.assertEqual(before['unverified_regions'],[(5,6)])
        self.assertEqual(first(before)['dose']['status'],'待核')
        self.assertEqual(before['formulas'][0]['rows'][1]['dose']['status'],'已识别')
        right = dict(confirmed(s,5,6),review_id='fixture-2')
        doc = run(s,raw,verified_regions=[left,right],verify_region=lambda r:r in (left,right))
        self.assertFalse(doc['unverified_regions'])
        self.assertTrue(first(doc)['located_fields']['dose']['text_verified'])
        self.assertFalse(first(doc)['located_fields']['herb']['text_verified'])
        self.assertFalse(first(doc)['semantic_verified'])
        self.assertEqual(first(doc)['dose']['status'],'已识别')
        self.assertNotEqual(first(doc)['dependency_version'],first(before)['dependency_version'])

    def test_shared_scope_glyphs_are_not_semantic_confirmation(self):
        s = item([('large','雲散甲根乙葉'),('single_track','各一錢')],ocr=True)
        s['blocks'][0]['segments'][1]['status']='review'
        record = confirmed(s,0,9)
        doc = run(s,object_(grouped()),verified_regions=[record],verify_region=lambda r:r==record)
        self.assertTrue(doc['text_verified'])
        self.assertFalse(doc['semantic_verified'])
        self.assertFalse(doc['publish_approved'])
        self.assertFalse(doc['publication']['graph']['edges'])
        self.assertFalse(any(e['relation']=='剂量' for e in doc['graph']['edges']))
        t, = receipts(doc,'shared_dose')
        self.assertEqual(t['affected_count'],2)
        self.assertTrue(t['text_verified'])
        self.assertFalse(t['semantic_verified'])
        for r in doc['formulas'][0]['rows']:
            self.assertIn(r['occurrence_id'],t['affected_rows'])
            self.assertIn(r['candidate_edges']['dose'],t['affected_edges'])
            self.assertEqual(t['group_id'],r['candidate_group_id'])
            self.assertEqual(r['dose']['status'],'待核')

    def test_membership_gap_and_title_are_not_cleared_by_glyphs(self):
        for flag in (0,2):
            s = item([('large','雲散'),('large','甲根'),('single_track','疑'),
                      ('large','乙葉各一錢')],ocr=True)
            s['blocks'][0]['segments'][flag]['status']='review'
            record = confirmed(s,0,10)
            doc = run(s,object_(grouped()),verified_regions=[record],verify_region=lambda r:r==record)
            self.assertTrue(all(r['dose']['status']=='待核' for r in doc['formulas'][0]['rows']))
            if flag==0:
                self.assertEqual(receipts(doc,'title_boundary')[0]['affected_count'],2)

    def test_glyph_source_and_old_revision_are_never_inferred(self):
        s = item('雲散甲根一錢',ocr=True)
        s['blocks'][0]['evidence_status']='review'
        record = confirmed(s,0,6)
        raw = object_(card(drug()))
        s.update(verified_regions=[record],semantic_verified=True,publish_approved=True)
        self.assertFalse(run(s,raw)['text_verified'])
        for r,verifier in [(record,None),(record,lambda x:False),(dict(record,bbox=[0,0,1,1]),lambda x:True),
                           (dict(record,start=True),lambda x:True),(dict(record,source=''),lambda x:True)]:
            d = run(s,raw,verified_regions=[r],verify_region=verifier)
            self.assertFalse(d['verified_regions'])
            self.assertTrue(d['rejected_verifications'])
        for changed in [item('雲散甲根一錢又',ocr=True),dict(s,image_versions={'p1':'replacement'})]:
            changed['blocks'][0]['evidence_status']='review'
            d = run(changed,raw,verified_regions=[record],verify_region=lambda x:x==record)
            self.assertEqual(d['rejected_verifications'][0]['reason'],'stale_source')
            self.assertEqual(first(d)['dose']['status'],'待核')

    def test_ocr_cannot_claim_absence_after_check(self):
        s = item('雲散甲根右為末',ocr=True)
        record = confirmed(s,0,7)
        d = run(s,object_(card(drug(d='-'))),verified_regions=[record],verify_region=lambda r:r==record)
        self.assertEqual(first(d)['dose']['status'],'待核')
        self.assertIn('ocr_not_observed',first(d)['field_reasons']['dose'])

    def test_checking_title_does_not_certify_indication_owner(self):
        s = item([('large','雲散'),('large','治甲候甲根一錢')],ocr=True)
        s['blocks'][0]['segments'][0]['status']='review'
        record = confirmed(s,0,2)
        raw = object_(card(drug(),a=[dict(k='主治',q='B1:治甲候',atoms=['甲候'])]))
        d = run(s,raw,verified_regions=[record],verify_region=lambda x:x==record)
        self.assertTrue(d['formulas'][0]['title_text_verified'])
        self.assertFalse(d['formulas'][0]['attributes'])
        self.assertTrue(d['formulas'][0]['pending_attributes'])
        self.assertEqual(first(d)['ownership_status'],'待核')
        self.assertFalse(d['graph']['edges'])

    def test_title_and_membership_invalidate_copied_approvals(self):
        s = item('青雲散甲根乙葉各一錢')
        f = grouped()
        doc = run(s,object_(f))
        first(doc).update(semantic_verified=True,publish_approved=True)
        alternative = dict(f,t='B1:青雲散')
        changed = dict(f,g=[group('13')])
        for edit in (alternative,changed):
            after = run(s,object_(edit))
            self.assertNotEqual(first(after)['dependency_version'],first(doc)['dependency_version'])
            self.assertFalse(first(after)['semantic_verified'] or first(after)['publish_approved'])
            self.assertFalse(after['publication']['formulas'])


class Requests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.source = item('雲散甲根一錢','石丸乙葉二錢')
        self.layout = Layout(self.source)
        self.windows = [(0,0,1,2),(0,1,2,2)]
        self.reply = object_(card(drug('B2:乙葉','B2:二錢'),t='B2:石丸'))
        self.settings = RequestSettings(FLASH,prompt='p2_primary')
        self.calls = []
        self.data = []

    def send(self,payload,timeout):
        self.calls.append(parse(payload))
        current = self.data.pop(0)
        if isinstance(current,Exception):
            raise current
        if 'status' in current:
            return current
        return dict(status='ok',document=current,usage=dict(input=11,output=2,cached=0),model=FLASH)

    def client(self,limit=4):
        return PrimaryClient(self.path,request_limit=limit,offline=False,origin='fixture',
                             transport=self.send,sleeper=lambda _:None)

    def probe(self,client):
        return collect(client,self.layout,settings=self.settings,experiment='fixture',
                       windows=self.windows,only_window=self.windows[1])

    def test_context_only_recovered_once_even_for_partial(self):
        bad = object_(dict(card(drug()),invalid='x'),unresolved=['B1:原文疑字'])
        self.data = [bad,self.reply]
        r = self.probe(self.client())
        a,b = r.trace
        self.assertEqual(a['document'],bad)
        self.assertEqual(a['coverage']['reason'],'context_only')
        self.assertEqual(b['trigger'],'context_only')
        self.assertEqual(b['parent'],a['request_id'])
        self.assertEqual(b['source'],'target_recheck')
        self.assertEqual(r.leaves[0][1]['document'],self.reply)
        self.assertIn('target_check',parse(self.calls[1]['messages'][1]['content']))
        self.assertNotEqual(a['cache_key'],b['cache_key'])
        self.assertTrue(all(x['cache_hit'] for x in self.probe(self.client()).trace))
        self.assertEqual(len(self.calls),2)

    def test_recheck_cannot_spawn_another_retry_or_split(self):
        self.data = [object_(card(drug())),object_(card(drug()))]
        run = self.probe(self.client())
        self.assertFalse(run.leaves[0][1]['usable'])
        self.assertEqual(len(self.calls),2)
        self.assertEqual(run.roots[0]['state'],'unresolved')

    def test_empty_nonformula_unplaced_distinct_without_hallucination(self):
        self.data = [object_(),object_(notes=[dict(k='评注',q='B2:石丸')]),
                     object_(card(drug('B100:藥','?'),t='B99:題'))]
        expected = ['legal_empty','non_formula_notes','no_grounded_citation']
        for trial,reason in enumerate(expected):
            run = collect(self.client(),self.layout,settings=self.settings,experiment='probe',
                          windows=self.windows,only_window=self.windows[1],trial=str(trial))
            self.assertEqual(len(run.trace),1)
            self.assertEqual(run.trace[0]['coverage']['reason'],reason)
            self.assertFalse(run.trace[0]['coverage']['recoverable'])
        self.assertEqual(len(self.calls),3)

    def test_versioned_prompt_and_task_cap(self):
        s = item('雲散甲根一錢')
        self.data = [object_(card(drug())),object_(card(drug()))]
        client = self.client(2)
        old = execute(client,s,settings=Settings())
        same = execute(client,s,settings=RequestSettings(FLASH,prompt='p1'))
        self.assertTrue(same['run']['trace'][0]['cache_hit'])
        self.assertEqual(old['raw_responses'],same['raw_responses'])
        current = execute(client,s,settings=self.settings)
        self.assertNotEqual(old['raw_responses'][0]['cache_key'],current['raw_responses'][0]['cache_key'])
        self.assertIn('p2_primary',self.calls[1]['messages'][0]['content'])
        self.assertEqual(self.calls[0]['messages'][1],self.calls[1]['messages'][1])
        self.assertNotIn('hints',parse(self.calls[1]['messages'][1]['content']))
        other = execute(client,s,settings=self.settings,trial='new')
        self.assertEqual(other['run']['stopped'],'task_request_limit')
        self.assertEqual(len(self.calls),2)
        self.assertFalse(other['publication']['triples'])

    def test_duplicate_json_key_rejected_then_bounded(self):
        invalid = response(dict(model=FLASH,choices=[dict(finish_reason='stop',message=dict(
            content='{"formulas":[],"formulas":[{}]}'))]))
        self.assertEqual(invalid['diagnostic']['reason'],'duplicate_json_key')
        self.assertNotIn('document',invalid)
        self.data = [invalid,invalid]
        run = self.probe(self.client())
        self.assertEqual(len(run.trace),2)
        self.assertFalse(run.leaves[0][1]['usable'])

    def test_failed_target_recheck_cannot_reenter_json_retry(self):
        self.data = [object_(card(drug())),dict(status='invalid_json')]
        result = self.probe(self.client())
        self.assertEqual([v['trigger'] for v in result.trace],['first','context_only'])
        self.assertEqual(result.roots[0]['state'],'unresolved')
        self.assertFalse(result.leaves[0][1]['usable'])

    def test_cache_only_never_calls_transport_or_spends_id(self):
        client = PrimaryClient(self.path,request_limit=1,origin='fixture',transport=self.send)
        self.assertEqual(self.probe(client).stopped,'offline_cache_miss')
        self.assertEqual(self.calls,[])
        self.assertFalse(parse(client.ledger.path.read_bytes())['requests'])

    def test_timeout_remains_unknown_no_cost_reservation_or_duplicate(self):
        self.data = [TimeoutError()]
        client = self.client()
        self.assertEqual(self.probe(client).stopped,'timeout')
        self.assertEqual(self.probe(self.client()).stopped,'timeout')
        self.assertEqual(len(self.calls),1)
        row, = parse(client.ledger.path.read_bytes())['requests']
        self.assertEqual(row['state'],'uncertain')
        self.assertIsNone(row['usage']['input'])
        self.assertNotIn('预留上限元',row)
        self.data.append(object_())
        self.assertTrue(execute(client,item('論文'),settings=self.settings)['raw_responses'])
        self.assertEqual(len(self.calls),2)

    def test_concurrent_reservation_and_missing_receipt_fail_closed(self):
        started,release = threading.Event(),threading.Event()
        def wait(payload,timeout):
            started.set()
            release.wait(timeout=10)
            return self.send(payload,timeout)
        self.data = [self.reply]
        client = self.client()
        client.transport = wait
        with ThreadPoolExecutor(max_workers=2) as pool:
            future = pool.submit(self.probe,client)
            try:
                self.assertTrue(started.wait(5))
                self.assertEqual(self.probe(self.client()).stopped,'missing_or_corrupt_receipt')
            finally:
                release.set()
            r = future.result(timeout=10)
        self.assertEqual(len(self.calls),1)
        key = r.trace[0]['cache_key']
        for suffix in ('.json','.receipt.json'):
            (self.path/(key+suffix)).write_text('bad',encoding='utf8')
        self.assertEqual(self.probe(client).stopped,'missing_or_corrupt_receipt')
        self.assertEqual(len(self.calls),1)

    def test_local_configuration_cannot_silently_send(self):
        with patch.dict(os.environ,{'TCM_LLM_BACKEND':'ollama'},clear=True):
            with self.assertRaises(BudgetStop):
                self.probe(PrimaryClient(self.path,request_limit=1,offline=False))
        self.assertFalse(parse((self.path/'usage.json').read_bytes())['requests'])
