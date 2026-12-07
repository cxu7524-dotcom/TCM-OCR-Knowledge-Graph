import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from app.schemas import Block
from extract.llm_validate import ValidationResult, validate_candidates
from extract.two_stage_continuation import (HalfLeafContext, resolve_active_prior_anchor,
    detect_page_top_continuation, merge_two_stage_results, run_two_stage_extraction,
    build_stage2_context_blocks)


def block(page, n, text, kind='paragraph'):
    return Block(page_id=page, line_id=str(n), block_ref=f'{page}:{n}', reading_order=n,
                 text=text, kind=kind, bbox=[0, 0, 1, 1], source_hash=f'{page}-{n}')


def ent(id, name, typ, b):
    return {'id': id, 'name': name, 'type': typ, 'evidence': [{'block_ref': b.block_ref, 'quote': name}]}


def rel(f, h, title, body, name):
    return {'subject_id': f, 'object_id': h, 'entry_anchor_id': f, 'type': '组成',
            'subject_evidence': [{'block_ref': title.block_ref, 'quote': name}],
            'relation_evidence': [{'block_ref': body.block_ref, 'quote': body.text}], 'qualifier': ''}


def call(es, rs):
    return {'output': {'entities': es, 'relations': rs, 'unresolved': []}}


def client_for(data):
    response = SimpleNamespace(error='', status='success', content=json.dumps(data['output'], ensure_ascii=False))
    return SimpleNamespace(chat_result=Mock(return_value=response))


class TwoStageTests(unittest.TestCase):
    def setUp(self):
        self.title = block('p1', 1, '桂枝汤', 'title')
        self.leading = block('p2', 1, '即前方加甘草三钱')
        self.new = block('p2', 2, '麻黄汤', 'title')
        self.body = block('p2', 3, '麻黄三钱')
        self.leaf = HalfLeafContext('p1', [self.title])
        self.stage1_call = call([ent('f', '麻黄汤', '方剂', self.new), ent('h', '麻黄', '药材', self.body)],
                                [rel('f', 'h', self.new, self.body, '麻黄汤')])
        self.stage1 = validate_candidates([self.leading, self.new, self.body],
                                          [b.block_ref for b in [self.leading, self.new, self.body]], self.stage1_call)
        self.stage2_call = call([ent('f', '桂枝汤', '方剂', self.title), ent('h', '甘草', '药材', self.leading)],
                                [rel('f', 'h', self.title, self.leading, '桂枝汤')])
        self.assertEqual(len(self.stage1.triples), 1)

    def test_explicit_title_hard_boundary(self):
        blocks = [block('p', 0, '續用甘草一錢'), block('p', 1, '桂枝汤', 'title'), block('p', 2, '治風寒疼痛')]
        d = detect_page_top_continuation(blocks)
        self.assertEqual(d['leading_blocks'], blocks[:1])
        self.assertEqual(d['truncation_boundary_reason'], 'explicit_title')

    def test_closure_noise_and_indication_boundary(self):
        blocks = [block('p', 0, '甘草一錢'), block('p', 1, '右作一服水酒各一鍾煎至一鍾食遠服'),
                  block('p', 2, '(ci:)'), block('p', 3, '治一切瘡腫疼痛不止'), block('p', 4, '黃芩一錢')]
        d = detect_page_top_continuation(blocks)
        self.assertEqual(d['leading_blocks'], blocks[:2])
        self.assertEqual(d['truncation_boundary_reason'], 'post_closure_new_indication')

    def test_title_at_page_top(self):
        d = detect_page_top_continuation([block('p', 0, '桂枝汤', 'title')])
        self.assertEqual(d['leading_refs'], [])
        self.assertEqual(d['leading_blocks'], [])
        self.assertFalse(d['should_trigger'])
        self.assertEqual(d['trigger_reason'], 'page_top_new_formula')

    def test_continuation_counterexamples(self):
        for text in ('治腦疽發背穿潰疼痛', '遍身疼痛加甘草一錢', '卽前方加川附子製一錢半'):
            with self.subTest(text=text):
                b = block('p', 0, text)
                d = detect_page_top_continuation([b])
                self.assertEqual(d['leading_blocks'], [b])
                self.assertEqual(d['truncation_boundary_reason'], 'none')

    def test_validated_title_and_prose_mention(self):
        from app.schemas import Entity
        b = block('p', 1, '奇妙方')
        entity = Entity(name=b.text, type='方剂', evidence=[{'block_ref': b.block_ref}])
        first = block('p', 0, '甘草一錢')
        d = detect_page_top_continuation([first, b], ValidationResult('success_empty', [entity]))
        self.assertEqual(d['leading_blocks'], [first])
        self.assertEqual(d['truncation_boundary_reason'], 'stage1_formula_title')
        b.text = '古人論述奇妙方可以治療各種病症其義甚詳'
        self.assertEqual(detect_page_top_continuation([first, b], ValidationResult('success_empty', [entity]))['leading_blocks'], [first, b])

    def test_merge_blocks_evidence_outside_leading_refs(self):
        from app.schemas import Entity, Triple
        before = block('p', 0, '甘草一錢')
        after = block('p', 1, '治腫毒疼痛')
        prior = block('q', 0, '桂枝汤', 'title')
        formula = Entity(name='桂枝汤', type='方剂', entry_id='f', evidence=[{'block_ref': prior.block_ref}])
        target = Entity(name='腫毒疼痛', type='症状', entry_id='f', evidence=[{'block_ref': after.block_ref}])
        relation = Triple(entry_id='f', head=formula.name, relation='主治', tail=target.name,
                          relation_evidence=[{'block_ref': after.block_ref}])
        stage2 = ValidationResult('success_with_results', [formula, target], [relation])
        merged = merge_two_stage_results(ValidationResult('success_empty'), stage2,
                                         allowed_stage2_target_refs=[before.block_ref])
        self.assertEqual(merged.triples, [])
        self.assertEqual(merged.entities, [])

    def test_default_fixed_gate_and_isolation(self):
        invalid = dict(self.stage2_call['output']['relations'][0], object_id='UNRESOLVED_BASE')
        data = call(self.stage2_call['output']['entities'], self.stage2_call['output']['relations'] + [invalid])
        kw = dict(context_blocks=[self.title], isolate_undeclared_refs=True)
        default = validate_candidates([self.leading], [self.leading.block_ref], data, **kw)
        self.assertIn('addition_role_uncertain', [a['reason'] for a in default.unresolved])
        self.assertFalse(default.triples)
        fixed = validate_candidates([self.leading], [self.leading.block_ref], data, allow_fixed_derivation=True, **kw)
        self.assertEqual(len(fixed.triples), 1)
        self.assertIn('undeclared_entity_ref', [a['reason'] for a in fixed.unresolved])
        merged = merge_two_stage_results(self.stage1, fixed, allowed_stage2_target_refs=[self.leading.block_ref])
        self.assertEqual(len(merged.triples), 2)
        self.assertEqual(merged.triples[0], self.stage1.triples[0])
        self.assertTrue(any(a['stage'] == 'stage2' for a in merged.unresolved if a['reason'] == 'undeclared_entity_ref'))

    def test_failure_empty_and_conflict_preserve_baseline(self):
        from copy import deepcopy
        from dataclasses import replace
        before = deepcopy(self.stage1)
        original = self.stage1.triples[0]
        conflict = replace(original, entry_id='other', head='other')
        for s in [None, ValidationResult('failure', error='invalid_protocol'), ValidationResult('failure', error='timeout'),
                  ValidationResult('success_empty'), ValidationResult('success_with_results', triples=[conflict])]:
            merged = merge_two_stage_results(self.stage1, s, allowed_stage2_target_refs=[self.body.block_ref])
            self.assertEqual(merged.entities, before.entities)
            self.assertEqual(merged.triples, before.triples)
            self.assertEqual(self.stage1, before)

    def test_unowned_herb_is_not_duplicated_when_attached(self):
        from dataclasses import replace
        fixed = validate_candidates([self.leading], [self.leading.block_ref], self.stage2_call,
                                    context_blocks=[self.title], allow_fixed_derivation=True)
        herb = next(e for e in fixed.entities if e.name == '甘草')
        unowned = replace(herb, entry_id='')
        stage1 = ValidationResult('success_empty', entities=[unowned])
        merged = merge_two_stage_results(stage1, fixed, allowed_stage2_target_refs=[self.leading.block_ref])
        self.assertEqual([e for e in merged.entities if e.name == '甘草'], [unowned])
        self.assertTrue(any(e.type == '方剂' and e.name == '桂枝汤' for e in merged.entities))
        self.assertEqual(merged.triples, fixed.triples)

    def test_different_relation_types_do_not_conflict(self):
        from app.schemas import Entity, Triple
        ev = [{'block_ref': 'p2:1', 'start': 0, 'end': 10}]
        herb = Entity(name='川附子', type='药材', entry_id='old', evidence=ev)
        dose = Entity(name='制一钱半', type='剂量', entry_id='old', evidence=ev)
        old = Triple(entry_id='old', head='川附子', relation='剂量', tail='制一钱半', relation_evidence=ev)
        formula = Entity(name='附子理中湯', type='方剂', entry_id='new', evidence=ev)
        new_herb = Entity(name='川附子', type='药材', entry_id='new', evidence=ev)
        new = Triple(entry_id='new', head=formula.name, relation='组成', tail=new_herb.name, relation_evidence=ev)
        merged = merge_two_stage_results(ValidationResult('success_with_results', [herb, dose], [old]),
            ValidationResult('success_with_results', [formula, new_herb], [new]), allowed_stage2_target_refs=['p2:1'])
        self.assertEqual(merged.triples, [old, new])

    def test_overlapping_nonformula_evidence_is_not_duplicated(self):
        from app.schemas import Entity, Triple
        whole = [{'block_ref': 'p2:1', 'start': 0, 'end': 10}]
        part = [{'block_ref': 'p2:1', 'start': 2, 'end': 5}]
        existing = Entity(name='川附子', type='药材', entry_id='', evidence=whole)
        herb = Entity(name='川附子', type='药材', entry_id='new', evidence=part)
        formula = Entity(name='附子理中湯', type='方剂', entry_id='new', evidence=whole)
        relation = Triple(entry_id='new', head=formula.name, relation='组成', tail=herb.name, relation_evidence=whole)
        merged = merge_two_stage_results(ValidationResult('success_empty', [existing]),
            ValidationResult('success_with_results', [formula, herb], [relation]), allowed_stage2_target_refs=['p2:1'])
        self.assertEqual([e for e in merged.entities if e.name == herb.name], [existing])
        self.assertIn(formula, merged.entities)
        self.assertEqual(merged.triples, [relation])

    def test_no_trigger_and_no_client_call(self):
        client = client_for(self.stage2_call)
        result = run_two_stage_extraction([self.new, self.body], [self.leaf], client=client, stage1_result=self.stage1)
        self.assertFalse(result['detection']['should_trigger'])
        client.chat_result.assert_not_called()

    def test_trigger_and_minimal_context_merge(self):
        client = client_for(self.stage2_call)
        result = run_two_stage_extraction([self.leading, self.new, self.body], [self.leaf], client=client, stage1_result=self.stage1)
        self.assertTrue(result['stage2_attempted'])
        self.assertEqual(result['stage2_context_blocks'], [self.title])
        self.assertEqual(result['detection']['leading_blocks'], [self.leading])
        self.assertEqual({t.tail for t in result['result'].triples}, {'麻黄', '甘草'})
        client.chat_result.assert_called_once()
        payload = json.loads(client.chat_result.call_args.args[0][1]['content'])
        self.assertEqual({b['block_ref'] for b in payload['blocks']}, {self.title.block_ref, self.leading.block_ref})

    def test_anchor_distance_switch_and_boundaries(self):
        a = HalfLeafContext('p3', [block('p3', 1, '续文')])
        b = HalfLeafContext('p4', [block('p4', 1, '续文')])
        anchor = resolve_active_prior_anchor([self.leaf, a, b])
        self.assertEqual((anchor.active, anchor.half_id, anchor.distance_half_leaves), (True, 'p1', 3))
        self.assertEqual(build_stage2_context_blocks(anchor), [self.title, b.blocks[0]])
        other = block('p3', 1, '麻黄汤', 'title')
        switched = resolve_active_prior_anchor([self.leaf, HalfLeafContext('p3', [other]), b])
        self.assertEqual((switched.half_id, switched.distance_half_leaves), ('p3', 2))
        for leaf, reason in [(HalfLeafContext('p3', a.blocks, has_gap_after=True), 'missing_page_or_gap'),
                             (HalfLeafContext('p3', a.blocks, has_juan_boundary_after=True), 'juan_boundary'),
                             (HalfLeafContext('p3', [block('p3', 1, '卷之二')]), 'juan_boundary')]:
            with self.subTest(reason=reason):
                inactive = resolve_active_prior_anchor([self.leaf, leaf, b])
                self.assertEqual((inactive.active, inactive.truncation_reason), (False, reason))
                client = client_for(self.stage2_call)
                result = run_two_stage_extraction([self.leading, self.new, self.body], [self.leaf, leaf, b], client=client, stage1_result=self.stage1)
                self.assertFalse(result['stage2_attempted'])
                client.chat_result.assert_not_called()

    def test_end_to_end_isolates_invalid_relation(self):
        data = call(self.stage2_call['output']['entities'], self.stage2_call['output']['relations'] +
                    [dict(self.stage2_call['output']['relations'][0], object_id='UNRESOLVED_BASE')])
        result = run_two_stage_extraction([self.leading, self.new, self.body], [self.leaf],
                                          client=client_for(data), stage1_result=self.stage1)
        self.assertEqual({t.tail for t in result['result'].triples}, {'麻黄', '甘草'})
        self.assertTrue(any(x['reason'] == 'undeclared_entity_ref' and x['stage'] == 'stage2'
                            for x in result['result'].unresolved))
        self.assertEqual(result['result'].entities[:len(self.stage1.entities)], self.stage1.entities)

    def test_fixed_gate_rejects_counterexamples_and_nonadjacent(self):
        for text in ['若咳嗽即前方加甘草三钱', '即前方不加甘草三钱', '即前方加甘草三钱若咳嗽']:
            body = block('p2', 1, text)
            data = call([ent('f', '桂枝汤', '方剂', self.title), ent('h', '甘草', '药材', body)],
                        [rel('f', 'h', self.title, body, '桂枝汤')])
            result = validate_candidates([body], [body.block_ref], data, context_blocks=[self.title],
                                         allow_fixed_derivation=True)
            self.assertFalse(result.triples, text)
        extra = block('p1', 2, '正文')
        result = run_two_stage_extraction([self.leading, self.new, self.body],
                  [HalfLeafContext('p1', [self.title, extra])], client=client_for(self.stage2_call),
                  stage1_result=self.stage1)
        self.assertEqual(result['result'].triples, self.stage1.triples)
        self.assertIn('addition_role_uncertain', [x['reason'] for x in result['stage2_result'].unresolved])

    def test_context_tail_deduplicated_and_gate_unchanged(self):
        from extract.two_stage_continuation import ActiveFormulaAnchor
        from unittest.mock import patch
        tail1 = block('p1', 2, '治疗诸症')
        tail2 = block('p1', 3, '生地黄二两')
        anchor = ActiveFormulaAnchor('p1', '桂枝汤', [self.title], [self.title, tail1, tail2], 1, True)
        self.assertEqual(build_stage2_context_blocks(anchor), [self.title, tail1, tail2])
        for prior, expected in [([self.title], True), ([self.title, tail1, tail2], False)]:
            with self.subTest(expected=expected), patch('extract.two_stage_continuation.validate_candidates', wraps=validate_candidates) as validate:
                out = run_two_stage_extraction([self.leading, self.new, self.body], [HalfLeafContext('p1', prior)],
                    client=client_for(self.stage2_call), stage1_result=self.stage1)
                self.assertEqual(out['stage2_context_blocks'], prior)
                self.assertEqual(validate.call_args.kwargs['allow_fixed_derivation'], expected)

    def test_tail_updates_at_each_intermediate_leaf(self):
        middle = [block('p3', i, text) for i, text in enumerate(['续文甲', '续文乙', '续文丙'])]
        anchor = resolve_active_prior_anchor([self.leaf, HalfLeafContext('p3', middle)])
        self.assertEqual(anchor.tail_context_blocks, middle[-2:])
        self.assertEqual(build_stage2_context_blocks(anchor), [self.title] + middle[-2:])
        self.assertEqual(resolve_active_prior_anchor([self.leaf, HalfLeafContext('p3', middle)], max_tail_blocks=0).tail_context_blocks, [])

    def test_reparse_old_stage1_isolates_only_local_errors(self):
        from copy import deepcopy
        bad = deepcopy(self.stage1_call['output'])
        bad['relations'].append(dict(bad['relations'][0], object_id='missing'))
        old = {'error': 'invalid_protocol', 'status': 'success', 'output': None,
               'raw_output': json.dumps(bad, ensure_ascii=False), 'diagnostics': {}}
        original = deepcopy(old)
        result = run_two_stage_extraction([self.leading, self.new, self.body], [self.leaf],
                                           client=client_for(self.stage2_call), stage1_call=old)
        self.assertEqual(old, original)
        self.assertTrue(result['stage2_attempted'])
        self.assertEqual(len(result['stage1_result'].triples), 1)
        self.assertTrue(any(x['reason'] == 'undeclared_entity_ref' for x in result['stage1_result'].unresolved))
        for raw in ('{bad', json.dumps(dict(bad, entities=bad['entities'] + [bad['entities'][0]]), ensure_ascii=False)):
            failed = run_two_stage_extraction([self.leading, self.new, self.body], [self.leaf],
                client=client_for(self.stage2_call), stage1_call={**old, 'raw_output': raw})
            self.assertEqual(failed['stage1_result'].status, 'failure')
            self.assertFalse(failed['stage2_attempted'])

    def test_build_messages_addendum_exact(self):
        from extract.llm_extraction import SYSTEM_PROMPT, build_messages
        payload = {"sample": "文字"}
        original = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        self.assertEqual(build_messages(payload), original)
        self.assertEqual(build_messages(payload, system_prompt_addendum="  \n"), original)
        self.assertEqual(build_messages(payload, system_prompt_addendum="  补充规则 \n")[0]["content"],
                         SYSTEM_PROMPT + "\n\n补充规则")

    def test_default_stage2_system_prompt_unchanged(self):
        from extract.llm_extraction import SYSTEM_PROMPT
        client = client_for(self.stage2_call)
        result = run_two_stage_extraction([self.leading, self.new, self.body], [self.leaf],
                                          client=client, stage1_result=self.stage1)
        self.assertTrue(result['stage2_attempted'])
        self.assertEqual(client.chat_result.call_args.args[0][0]['content'], SYSTEM_PROMPT)

    def test_opt_in_only_changes_stage2_system_prompt(self):
        from extract.llm_extraction import SYSTEM_PROMPT
        from extract.two_stage_continuation import STAGE2_CONTINUATION_PROMPT_ADDENDUM
        first = SimpleNamespace(error='', status='success', content=json.dumps(self.stage1_call['output'], ensure_ascii=False))
        second = SimpleNamespace(error='', status='success', content=json.dumps(self.stage2_call['output'], ensure_ascii=False))
        client = SimpleNamespace(chat_result=Mock(side_effect=[first, second]))
        result = run_two_stage_extraction([self.leading, self.new, self.body], [self.leaf],
                                          client=client, use_stage2_continuation_prompt=True)
        self.assertTrue(result['stage2_attempted'])
        self.assertEqual(client.chat_result.call_count, 2)
        messages = [c.args[0] for c in client.chat_result.call_args_list]
        self.assertEqual(messages[0][0]['content'], SYSTEM_PROMPT)
        self.assertEqual(messages[1][0]['content'], SYSTEM_PROMPT + "\n\n" + STAGE2_CONTINUATION_PROMPT_ADDENDUM.strip())

    def test_new_stage1_requests_isolation(self):
        from unittest.mock import patch
        with patch('extract.two_stage_continuation.extract_candidates', return_value=self.stage1_call) as extract:
            run_two_stage_extraction([self.new, self.body], [self.leaf])
            self.assertTrue(extract.call_args.kwargs['isolate_undeclared_refs'])

    def test_failure_exception_and_stage1_call_reuse(self):
        client = SimpleNamespace(chat_result=Mock(side_effect=TimeoutError('timeout')))
        result = run_two_stage_extraction([self.leading, self.new, self.body], [self.leaf], client=client, stage1_call=self.stage1_call)
        self.assertEqual(result['stage2_result'].status, 'failure')
        self.assertEqual(result['result'].triples, self.stage1.triples)
        self.assertEqual(result['result'].entities, self.stage1.entities)


if __name__ == '__main__':
    unittest.main()
