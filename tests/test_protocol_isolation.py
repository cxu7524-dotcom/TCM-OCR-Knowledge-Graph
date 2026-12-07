import copy
import hashlib
import json
import unittest
from types import SimpleNamespace
from extract.llm_extraction import SYSTEM_PROMPT, parse_output, extract_candidates
from extract.llm_validate import validate_candidates
from tests import test_llm_validate as fixtures

class IsolationTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.ValidatorTests(); fixture.setUp(); self.f = fixture
        self.data = {'entities': copy.deepcopy(fixture.entities[:3]), 'relations': [copy.deepcopy(fixture.rel[0]), dict(copy.deepcopy(fixture.rel[0]), subject_id='UNRESOLVED_BASE')], 'unresolved': []}
    def test_mixed(self):
        raw = json.dumps(self.data, ensure_ascii=False)
        with self.assertRaises(ValueError): parse_output(raw)
        parsed = parse_output(raw, isolate_undeclared_refs=True)
        self.assertEqual(len(parsed['relations']), 1)
        class Client:
            def chat_result(self, *args): return SimpleNamespace(error='', status='ok', content=raw)
        call = extract_candidates(self.f.blocks, self.f.targets, Client(), isolate_undeclared_refs=True)
        self.assertEqual(call['error'], '')
        self.assertEqual(extract_candidates(self.f.blocks, self.f.targets, Client())['error'], 'invalid_protocol')
        result = validate_candidates(self.f.blocks, self.f.targets, call, isolate_undeclared_refs=True)
        self.assertEqual(len(result.triples), 1)
        isolated = result.unresolved[0]
        self.assertEqual(isolated['reason'], 'undeclared_entity_ref')
        self.assertEqual(isolated['undeclared_ids'], ['UNRESOLVED_BASE'])
        self.assertEqual(isolated['page_id'], 'p')
        self.assertEqual(isolated['block_ref'], 'p:L3')
        self.assertEqual(isolated['quote'], self.f.rel[0]['relation_evidence'][0]['quote'])
        self.assertEqual(isolated['subject_id'], 'UNRESOLVED_BASE')
        self.assertEqual(isolated['object_id'], 'c')
        self.assertEqual(isolated['entry_anchor_id'], 'a')
        self.assertEqual((isolated['line_id'], isolated['bbox'], isolated['source_hash'], isolated['reading_order']),
                         ('L3', [1, 2, 3, 4], 'hash-L3', 3))
        self.assertEqual(hashlib.sha256(SYSTEM_PROMPT.encode('utf-8')).hexdigest(),
                         '264fe527a6214a98926d2f35b136d4272efb4dd77f6a803965442c7812b161a8')
        direct = validate_candidates(self.f.blocks, self.f.targets, {'error':'', 'output':self.data}, isolate_undeclared_refs=True)
        self.assertEqual(direct.unresolved[0], isolated)
    def test_global_errors(self):
        bad = []
        x=copy.deepcopy(self.data); del x['unresolved']; bad.append(x)
        x=copy.deepcopy(self.data); del x['relations'][0]['qualifier']; bad.append(x)
        x=copy.deepcopy(self.data); x['relations'][0]['relation_evidence']=[]; bad.append(x)
        x=copy.deepcopy(self.data); x['entities'].append(copy.deepcopy(x['entities'][0])); bad.append(x)
        x=copy.deepcopy(self.data); x['relations'][0]['type']='invalid'; bad.append(x)
        x=copy.deepcopy(self.data); x['entities'][0]['type']=12; bad.append(x)
        with self.assertRaises(ValueError): parse_output('{', isolate_undeclared_refs=True)
        for value in bad:
            with self.subTest(value=value):
                with self.assertRaises(ValueError): parse_output(json.dumps(value), isolate_undeclared_refs=True)
                self.assertEqual(validate_candidates(self.f.blocks, self.f.targets, {'output':value}, isolate_undeclared_refs=True).error, 'invalid_protocol')
    def test_unresolved_ids(self):
        self.data['unresolved']=[{'evidence':self.f.rel[0]['relation_evidence'], 'reason':'review', 'candidate_subject_ids':['a','missing']}]
        isolated=[]
        output=parse_output(json.dumps(self.data), isolate_undeclared_refs=True, _isolated=isolated)
        self.assertEqual(output['unresolved'][0]['candidate_subject_ids'], ['a'])
        self.assertEqual(isolated[-1]['undeclared_ids'], ['missing'])
        result = validate_candidates(self.f.blocks, self.f.targets, {'output': self.data}, isolate_undeclared_refs=True)
        audit = next(item for item in result.unresolved if 'candidate_subject_ids' in item)
        self.assertEqual(audit['candidate_subject_ids'], ['a', 'missing'])
        self.assertEqual((audit['page_id'], audit['block_ref'], audit['line_id']), ('p', 'p:L3', 'L3'))
if __name__ == '__main__': unittest.main()
