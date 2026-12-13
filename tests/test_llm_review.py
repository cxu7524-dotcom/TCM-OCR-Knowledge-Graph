import json
from dataclasses import replace
from unittest.mock import patch

import unittest

from app.config import CONFIG
from app.schemas import Entity, Triple
from extract.llm_local import ChatResult, LocalLLMExtractor
from extract.llm_review import (REVIEW_OUTPUT_SCHEMA, build_review_input,
                                parse_review_output, review_candidates)
from tests.test_llm_extraction import MockResponse
from tools.llm_extraction_six_cases import make_blocks


def empty():
    return {key: [] for key in REVIEW_OUTPUT_SCHEMA["properties"]}


class ReviewTests(unittest.TestCase):
    def test_ocr_suspects_compatibility_and_isolation(self):
        data = empty()
        data['rule_entity_reviews'] = [{'rule_id': 'RE-001', 'verdict': 'keep', 'reason': '', 'evidence': []}]
        suspect = {'block_ref': 'p:L1', 'quote': '各', 'kind': 'omission',
                   'suggested_text': '', 'reason': 'missing dose'}
        with_start = {**suspect, 'start': 0, 'kind': 'typo', 'suggested_text': 'x'}
        data['ocr_suspects'] = [suspect, with_start]
        parse = lambda value: parse_review_output(json.dumps(value), {'RE-001'}, set())
        self.assertEqual(parse(data), data)
        legacy = {key: value for key, value in data.items() if key != 'ocr_suspects'}
        self.assertEqual(parse(legacy), {**legacy, 'ocr_suspects': []})
        data['ocr_suspects'] = 'invalid'
        self.assertEqual(parse(data), {**data, 'ocr_suspects': []})
        malformed = [None, {}, {**suspect, 'start': True}, {**suspect, 'start': -1},
                     {**suspect, 'kind': 'unknown'}, {**suspect, 'quote': ''},
                     {**suspect, 'reason': None}, {**suspect, 'extra': 1}]
        long_item = {**suspect, 'reason': 'r' * 201, 'suggested_text': 's' * 201}
        data['ocr_suspects'] = malformed + [suspect, long_item]
        result = parse(data)
        self.assertEqual(result['rule_entity_reviews'], data['rule_entity_reviews'])
        self.assertEqual(result['ocr_suspects'], [suspect, {**long_item, 'reason': 'r' * 200, 'suggested_text': 's' * 200}])
        data['ocr_suspects'] = [{**suspect, 'start': i} for i in range(12)]
        self.assertEqual(parse(data)['ocr_suspects'], data['ocr_suspects'][:8])

    def test_input_full_page_and_original_indices(self):
        blocks = make_blocks("page", ["桂枝汤", "桂枝二钱", "主治风寒"])
        entities = [Entity(type="药材", name="桂枝", line_id=blocks[1].line_id, quote="桂枝")]
        triples = [Triple(head="桂枝汤", relation="组成", tail="桂枝", line_id=blocks[1].line_id, quote="桂枝二钱")]
        result = build_review_input(reversed(blocks), entities, triples, [{"reason": "待核"}], [blocks[-1].block_ref])
        assert [x["text"] for x in result["blocks"]] == [b.text for b in blocks]
        assert result["target_block_refs"] == [blocks[-1].block_ref]
        assert result["rule_entities"][0]["rule_id"] == "RE-001"
        assert result["rule_entities"][0]["block_ref"] == blocks[1].block_ref
        assert result["id_to_original_index"] == {"entities": {"RE-001": 0}, "relations": {"RR-001": 0}}
        assert result["rule_skipped"] == [{"reason": "待核"}]
        assert result == build_review_input(blocks, entities, triples, [{"reason": "待核"}], [blocks[-1].block_ref])


    def test_protocol_ids_and_fences(self):
        data = empty()
        ev = [{"block_ref": "page:L1", "quote": "桂枝汤"}]
        data["rule_entity_reviews"] = [{"rule_id": "RE-001", "verdict": "keep", "reason": "", "evidence": []}]
        data["missing_entities"] = [{"id": "new", "name": "桂枝", "type": "药材", "evidence": ev}]
        data["missing_relations"] = [{"subject_id": "RE-001", "object_id": "new", "type": "组成", "entry_anchor_id": "RE-001", "subject_evidence": ev, "relation_evidence": ev, "qualifier": ""}]
        data["unresolved"] = [{"evidence": ev, "reason": "待核", "candidate_subject_ids": ["new"]}]
        encoded = json.dumps(data, ensure_ascii=False)
        for content in (encoded, f"```json\n{encoded}\n```", f"```\n{encoded}\n```"):
            assert parse_review_output(content, {"RE-001"}, {"RR-001"}) == data
        for mutate in (lambda d: d["missing_entities"][0].update(id="RE-001"),
                       lambda d: d["missing_relations"][0].update(object_id="unknown"),
                           lambda d: d["rule_entity_reviews"].append(d["rule_entity_reviews"][0]),
                       lambda d: d["missing_entities"][0].update(type="invalid"),
                           lambda d: d.update(extra=[])):
            bad = json.loads(encoded)
            mutate(bad)
            with self.assertRaises(ValueError):
                parse_review_output(json.dumps(bad), {"RE-001"}, {"RR-001"})
        with self.assertRaises(ValueError):
            parse_review_output('```json\n{}\n``` trailing', set(), set())
        with self.assertRaises(ValueError):
            parse_review_output('{"unresolved":[],"unresolved":[]}', set(), set())


    def test_review_fallback_and_sanitization(self):
        blocks = make_blocks("page", ["桂枝汤"])
        class Client:
            def __init__(self, result): self.result = result
            def chat_result(self, messages, schema):
                assert schema is REVIEW_OUTPUT_SCHEMA
                if isinstance(self.result, Exception): raise self.result
                return self.result
        success = review_candidates(blocks, [], [], client=Client(ChatResult(content=json.dumps(empty()), response_model="model")))
        assert success["output"] == empty() and success["model"] == "model"
        for response, error in ((ChatResult(error="timeout"), "timeout"), (TimeoutError("secret"), "timeout"),
                                (RuntimeError("secret"), "client_error"), (ChatResult(content="secret"), "invalid_protocol")):
            result = review_candidates(blocks, [], [], client=Client(response))
            assert result["output"] is None and result["error"] == error
            assert "secret" not in repr(result)


    def test_local_structured_and_legacy(self):
        for backend in ("ollama", "vllm"):
            client = LocalLLMExtractor()
            client.cfg = replace(CONFIG.llm, backend=backend, base_url="http://localhost:11434/v1", model="mock")
            with patch("urllib.request.urlopen") as urlopen:
                urlopen.return_value = MockResponse('```json\n{"x": 1}\n```')
                result = client.chat_result([], REVIEW_OUTPUT_SCHEMA)
                assert json.loads(result.content) == {"x": 1}
                body = json.loads(urlopen.call_args.args[0].data)
                assert body["response_format"]["type"] == "json_object"
                urlopen.return_value = MockResponse('legacy text')
                assert client.chat([]) == 'legacy text'
                assert "response_format" not in json.loads(urlopen.call_args.args[0].data)
                for content in ('[]', 'broken', '```json\n{}\n``` extra'):
                    urlopen.return_value = MockResponse(content)
                    assert client.chat_result([], REVIEW_OUTPUT_SCHEMA).error == 'invalid_response'

    def test_evidence_and_proposed_rejection_are_merge_owned(self):
        data = empty()
        data['rule_entity_reviews'] = [{'rule_id': 'RE-001', 'verdict': 'reject', 'reason': '', 'evidence': []}]
        data['missing_entities'] = [{'id': 'new', 'name': '桂枝', 'type': '药材', 'evidence': []}]
        data['missing_relations'] = [{'subject_id': 'RE-001', 'object_id': 'new', 'type': '组成',
            'entry_anchor_id': 'RE-001', 'subject_evidence': [], 'relation_evidence': [], 'qualifier': ''}]
        data['unresolved'] = [{'evidence': [], 'reason': '', 'candidate_subject_ids': ['RE-001', 'new']}]
        self.assertEqual(parse_review_output(json.dumps(data), {'RE-001'}, set()), data)
        data['unresolved'][0]['candidate_subject_ids'] = ['unknown']
        with self.assertRaises(ValueError):
            parse_review_output(json.dumps(data), {'RE-001'}, set())

    def test_evidence_schema_has_closed_fully_required_alternatives(self):
        def check_objects(schema):
            if isinstance(schema, dict):
                if schema.get('type') == 'object':
                    self.assertFalse(schema['additionalProperties'])
                    self.assertEqual(set(schema['required']), set(schema['properties']))
                for value in schema.values():
                    check_objects(value)
            elif isinstance(schema, list):
                for value in schema:
                    check_objects(value)

        check_objects(REVIEW_OUTPUT_SCHEMA)
        item = REVIEW_OUTPUT_SCHEMA['properties']['unresolved']['items']['properties']['evidence']['items']
        self.assertEqual([set(shape['properties']) for shape in item['anyOf']],
                         [{'block_ref', 'quote'}, {'block_ref', 'quote', 'start'}])

    def test_evidence_optional_offset_and_validation(self):
        data = empty()
        data['unresolved'] = [{'evidence': [{'block_ref': 'p:L1', 'quote': '桂枝'},
            {'block_ref': 'p:L1', 'quote': '桂枝', 'start': 2}], 'reason': '', 'candidate_subject_ids': []}]
        self.assertEqual(parse_review_output(json.dumps(data), set(), set()), data)
        for start in (True, False, -1, 1.0, '1', None):
            with self.subTest(start=start), self.assertRaises(ValueError):
                data['unresolved'][0]['evidence'][1]['start'] = start
                parse_review_output(json.dumps(data), set(), set())
        data['unresolved'][0]['evidence'][1] = {'block_ref': 'p:L1', 'quote': '桂枝', 'extra': 0}
        with self.assertRaises(ValueError):
            parse_review_output(json.dumps(data), set(), set())

    def test_missing_evidence_fields_are_invalid_protocol(self):
        data = empty()
        data['unresolved'] = [{'evidence': [{'block_ref': 'p:L1'}],
                               'reason': '', 'candidate_subject_ids': []}]
        with self.assertRaises(ValueError):
            parse_review_output(json.dumps(data), set(), set())
        del data['unresolved'][0]['evidence']
        with self.assertRaises(ValueError):
            parse_review_output(json.dumps(data), set(), set())

    def test_input_failure_initialization_failure_and_actual_targets(self):
        blocks = make_blocks('page', ['桂枝汤', '桂枝', '主治风寒'])
        class Client:
            def chat_result(self, messages, schema):
                return ChatResult(content=json.dumps(empty()))
        targets = (ref for ref in [blocks[2].block_ref, blocks[0].block_ref])
        result = review_candidates(reversed(blocks), [], [], target_refs=targets, client=Client())
        self.assertEqual(result['target_block_refs'], [blocks[0].block_ref, blocks[2].block_ref])
        self.assertEqual(result['output'], empty())
        failure = review_candidates([], [], [], client=Client())
        self.assertEqual(failure['error'], 'invalid_input')
        self.assertIsNone(failure['output'])
        with patch('extract.llm_review.LocalLLMExtractor', side_effect=RuntimeError('secret')):
            failure = review_candidates(blocks, [], [])
        self.assertEqual(failure['error'], 'client_error')
        self.assertNotIn('secret', repr(failure))
        self.assertEqual(failure['target_block_refs'], [b.block_ref for b in blocks])

    def test_cloud_and_local_review_adapter_parity(self):
        blocks = make_blocks('page', ['桂枝汤'])
        for backend in ('cloud', 'ollama', 'vllm'):
            with self.subTest(backend=backend):
                client = LocalLLMExtractor()
                base_url = 'https://example.invalid/v1' if backend == 'cloud' else 'http://localhost:11434/v1'
                client.cfg = replace(CONFIG.llm, backend=backend, base_url=base_url, model='mock')
                with patch.dict('os.environ', {'TCM_LLM_API_KEY': 'simulated'}), \
                     patch('urllib.request.urlopen') as local, patch('urllib.request.build_opener') as cloud:
                    local.return_value = MockResponse(json.dumps(empty()))
                    cloud.return_value.open.return_value = MockResponse(json.dumps(empty()))
                    result = review_candidates(blocks, [], [], client=client)
                    self.assertEqual(result['output'], empty())
                    request = cloud.return_value.open.call_args.args[0] if backend == 'cloud' else local.call_args.args[0]
                    body = json.loads(request.data)
                    self.assertEqual(body['response_format']['type'], 'json_object')
                    self.assertEqual(json.loads(body['messages'][1]['content'])['target_block_refs'], result['target_block_refs'])

    def test_review_wire_payload_is_compact_and_cloud_disables_thinking_by_default(self):
        blocks = make_blocks('page', ['四苓湯北盘酒', '茯苓二錢澤鸿一錢五分'])
        entities = [Entity(type='方剂', name='四苓汤', line_id=blocks[0].line_id, quote=blocks[0].text)]
        cfg = replace(CONFIG.llm, backend='cloud', base_url='https://example.invalid/v1', model='mock',
                      thinking='', review_thinking='disabled', max_tokens=512, review_max_tokens=2048,
                      timeout=120, review_timeout=45)
        with patch.dict('os.environ', {'TCM_LLM_API_KEY': 'simulated'}), \
             patch('extract.llm_local.CONFIG', replace(CONFIG, llm=cfg)), \
             patch('urllib.request.build_opener') as cloud:
            cloud.return_value.open.return_value = MockResponse(json.dumps(empty()))
            result = review_candidates(blocks, entities, [])
            self.assertEqual(result['output'], empty())
            body = json.loads(cloud.return_value.open.call_args.args[0].data)
            self.assertEqual(body['thinking'], {'type': 'disabled'})
            self.assertEqual(body['max_tokens'], 2048)
            wire = json.loads(body['messages'][1]['content'])
            self.assertNotIn('protocol', wire)
            self.assertNotIn('id_to_original_index', wire)
            self.assertNotIn('quote', wire['rule_entities'][0])

