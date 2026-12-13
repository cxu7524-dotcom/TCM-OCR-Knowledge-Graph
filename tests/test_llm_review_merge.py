import copy
import json
import os
import subprocess
import sys
import unittest
from dataclasses import asdict

from app.schemas import Entity, Triple
from app.store import _norm_audit
from extract.llm_review import build_review_input
from extract.llm_review_merge import merge_review_result
from tests.test_llm_entry_scope import make_blocks, evidence, candidate, relation


def rule_entity(b, name, typ='方剂', entry='entry1'):
    return Entity(page_id=b.page_id, line_id=b.line_id, bbox=b.bbox, source_hash=b.source_hash,
                  block_ref=b.block_ref, quote=name, name=name, value=name, type=typ, entry_id=entry)


def rule_triple(b, head='桂枝汤', tail='风寒', entry='entry1'):
    return Triple(page_id=b.page_id, line_id=b.line_id, bbox=b.bbox, source_hash=b.source_hash,
                  quote=b.text, head=head, tail=tail, relation='主治', evidence_refs=[b.block_ref], entry_id=entry)


def output():
    return {'rule_entity_reviews': [], 'rule_relation_reviews': [], 'missing_entities': [], 'missing_relations': [], 'unresolved': []}


def run(blocks, ents, triples, data, skipped=(), **kwargs):
    payload = build_review_input(blocks, ents, triples, skipped)
    call = {'output': data, 'error': '', 'id_to_original_index': payload['id_to_original_index'],
            'target_block_refs': payload['target_block_refs']}
    return merge_review_result(blocks, ents, triples, skipped, call, **kwargs)


class MergeTests(unittest.TestCase):
    def test_ocr_suspects_location_filter_and_isolation(self):
        title, body = make_blocks('Formula', 'herb typo repeat repeat end')
        ent, triple = rule_entity(title, 'Formula'), rule_triple(body)
        def suspect(ref, quote, kind='typo', suggested='fixed', **extra):
            return dict(block_ref=ref, quote=quote, kind=kind, suggested_text=suggested,
                        reason=' reason ', **extra)
        data = output()
        data['ocr_suspects'] = [
            suspect(body.block_ref, 'typo'),
            suspect(body.block_ref, 'end', 'omission', ''),
            suspect(body.block_ref, 'absent'),
            suspect('unknown', 'typo'),
            suspect(body.block_ref, 'repeat'),
            suspect(body.block_ref, 'herb', suggested='herb'),
        ]
        result = run([title, body], [ent], [triple], data)
        self.assertEqual(result.status, 'success_with_results')
        self.assertEqual((len(result.entities), len(result.triples)), (1, 1))
        self.assertEqual(result.stats['ocr_suspects_count'], 2)
        typo, omission = result.ocr_suspects
        self.assertEqual((typo['start'], typo['end']), (5, 9))
        self.assertEqual(typo['bbox'], list(body.bbox))
        self.assertEqual(typo['source_hash'], body.source_hash)
        self.assertEqual(typo['proposed_block_text'], 'herb fixed repeat repeat end')
        self.assertEqual(typo['reason'], 'reason')
        self.assertEqual((omission['kind'], omission['suggested_text'], omission['proposed_block_text']),
                         ('omission', '', ''))

    def test_ocr_suspects_dedup_sort_and_fallback(self):
        first, second = make_blocks('alpha beta', 'gamma delta')
        def suspect(block, quote):
            return dict(block_ref=block.block_ref, quote=quote, kind='typo',
                        suggested_text='fixed', reason='')
        data = output()
        data['ocr_suspects'] = [suspect(second, 'delta'), suspect(first, 'beta'),
                                suspect(first, 'alpha'), suspect(first, 'beta')]
        result = run([first, second], [], [], data)
        self.assertEqual([s['quote'] for s in result.ocr_suspects], ['alpha', 'beta', 'delta'])
        self.assertEqual(result.stats['ocr_suspects_count'], 3)
        failed = merge_review_result([first, second], [], [], [], {'error': 'timeout'})
        self.assertEqual(failed.status, 'fallback')
        self.assertEqual(failed.ocr_suspects, [])
        self.assertEqual(failed.stats['ocr_suspects_count'], 0)

    def test_rejections_and_orphans(self):
        title, body, other = make_blocks('桂枝汤', '主治风寒', '无关文字')
        ent, triple = rule_entity(title, '桂枝汤'), rule_triple(body)
        original = copy.deepcopy((ent, triple))
        data = output()
        data['rule_entity_reviews'] = [dict(rule_id='RE-001', verdict='reject', reason='误识', evidence=evidence(title, '桂枝汤'))]
        result = run([title, body, other], [ent], [triple], data)
        self.assertEqual((len(result.entities), len(result.triples)), (0, 0))
        self.assertEqual(result.stats['relations_rejected'], 1)
        self.assertEqual((ent, triple), original)
        data['rule_entity_reviews'][0]['evidence'] = evidence(other, '无关')
        result = run([title, body, other], [ent], [triple], data)
        self.assertEqual((len(result.entities), len(result.triples)), (1, 1))
        self.assertEqual(result.stats['invalid_rejections'], 1)

    def test_uncertain_and_keep(self):
        title, body = make_blocks('桂枝汤', '主治风寒')
        ent, triple = rule_entity(title, '桂枝汤'), rule_triple(body)
        data = output()
        data['rule_relation_reviews'] = [dict(rule_id='RR-001', verdict='uncertain', reason='待核', evidence=[])]
        self.assertEqual(len(run([title, body], [ent], [triple], data).triples), 1)
        self.assertEqual(len(run([title, body], [ent], [triple], data, drop_uncertain_relations=True).triples), 0)
        data['rule_relation_reviews'][0]['verdict'] = 'keep'
        data['rule_entity_reviews'] = [dict(rule_id='RE-001', verdict='reject', reason='错', evidence=evidence(title, '桂枝汤'))]
        self.assertEqual(len(run([title, body], [ent], [triple], data).triples), 1)

    def test_add_relation_cross_reference_and_wrong_quote(self):
        title, body = make_blocks('桂枝汤', '主治风寒，兼见咳嗽')
        ent = rule_entity(title, '桂枝汤')
        data = output()
        data['missing_entities'] = [candidate('d', '风寒', '主治', evidence(body, '风寒'))]
        data['missing_relations'] = [relation('RE-001', 'd', 'RE-001', '主治', evidence(title, '桂枝汤'), evidence(body, '主治风寒'))]
        result = run([title, body], [ent], [], data)
        self.assertEqual(len(result.triples), 1)
        self.assertEqual(result.triples[0].entry_id, ent.entry_id)
        self.assertEqual(result.triples[0].subject_rule, 'llm_review')
        self.assertEqual(len(result.entities), 2)
        self.assertTrue(all(not x.validate() for x in result.entities + result.triples))
        data['missing_relations'][0]['relation_evidence'] = evidence(body, '咳嗽')
        result = run([title, body], [ent], [], data)
        self.assertFalse(result.triples)
        self.assertEqual(result.stats['rejected_additions'], 2)

    def test_conditional_and_post_preparation(self):
        title, body = make_blocks('桂枝汤', '咳嗽加杏仁二钱')
        data = output()
        data['missing_entities'] = [candidate('f', '桂枝汤', '方剂', evidence(title, '桂枝汤')), candidate('h', '杏仁', '药材', evidence(body, '杏仁'))]
        data['missing_relations'] = [relation('f', 'h', 'f', '组成', evidence(title, '桂枝汤'), evidence(body, '杏仁'), '条件加减：咳嗽')]
        result = run([title, body], [], [], data)
        self.assertEqual(len(result.triples), 1)
        body.text = '水煎服。杏仁二钱'
        result = run([title, body], [], [], data)
        self.assertFalse(result.triples)
        self.assertTrue(any(x['reason'] == 'composition_after_preparation_uncertain' for x in result.unresolved))

    def test_alias_and_entry_scope(self):
        herb, body = make_blocks('甘草', '别名国老')
        ent = rule_entity(herb, '甘草', '药材')
        data = output()
        data['missing_entities'] = [candidate('a', '国老', '药材', evidence(body, '国老'))]
        data['missing_relations'] = [relation('RE-001', 'a', 'RE-001', '别名', evidence(herb, '甘草'), evidence(body, '国老'))]
        self.assertEqual(len(run([herb, body], [ent], [], data).triples), 1)
        first, second = make_blocks('桂枝汤桂枝三钱甘草二钱。', '四物汤当归三钱川芎二钱。主治血虚')
        first.kind = second.kind = 'title'
        data = output()
        data['missing_entities'] = [candidate('f', '桂枝汤', '方剂', evidence(first, '桂枝汤')), candidate('d', '血虚', '主治', evidence(second, '血虚'))]
        data['missing_relations'] = [relation('f', 'd', 'f', '主治', evidence(first, '桂枝汤'), evidence(second, '血虚'))]
        result = run([first, second], [], [], data)
        self.assertFalse(result.triples)
        self.assertTrue(any(x['reason'] == 'relation_entry_scope_mismatch' for x in result.unresolved))

    def test_duplicate_rule_triple_augmented(self):
        title, body = make_blocks('桂枝汤', '主治风寒')
        ent, triple = rule_entity(title, '桂枝汤', entry=''), rule_triple(body, entry='')
        triple.subject_rule = 'carry'
        data = output()
        data['missing_entities'] = [candidate('d', '风寒', '主治', evidence(body, '风寒'))]
        data['missing_relations'] = [relation('RE-001', 'd', 'RE-001', '主治', evidence(title, '桂枝汤'), evidence(body, '风寒'))]
        result = run([title, body], [ent], [triple], data)
        self.assertEqual(len(result.triples), 1)
        self.assertEqual(result.triples[0].subject_rule, 'carry')
        self.assertTrue(result.triples[0].relation_evidence)
        self.assertEqual(result.stats['relations_added'], 0)

    def test_fallback_and_invalid_rule(self):
        title = make_blocks('桂枝汤')[0]
        ent = rule_entity(title, '桂枝汤')
        skipped = [{'reason': 'existing'}]
        result = merge_review_result([title], [ent], [], skipped, {'error': 'secret data'})
        self.assertEqual(result.error, 'review_failed')
        self.assertEqual(result.unresolved, skipped)
        ent.source_hash = ''
        result = run([title], [ent], [], output(), skipped)
        self.assertEqual(result.error, 'invalid_rule_results')
        self.assertEqual(result.entities[0].source_hash, '')

    def test_repeated_quote_requires_position(self):
        title = make_blocks('桂枝汤桂枝汤')[0]
        ent = rule_entity(title, '桂枝汤')
        data = output()
        data['rule_entity_reviews'] = [dict(rule_id='RE-001', verdict='reject', reason='错', evidence=evidence(title, '桂枝汤'))]
        self.assertEqual(run([title], [ent], [], data).stats['invalid_rejections'], 1)
        data['rule_entity_reviews'][0]['evidence'][0]['start'] = 3
        self.assertEqual(run([title], [ent], [], data).stats['entities_rejected'], 1)

    def test_safe_fallback_codes(self):
        block = make_blocks('桂枝汤')[0]
        entity = rule_entity(block, '桂枝汤')
        pending = [{'reason': 'pending'}]
        for code in ('timeout', 'authentication', 'invalid_response', 'rate_limit'):
            result = merge_review_result([block], [entity], [], pending, {'error': code})
            self.assertEqual((result.status, result.error), ('fallback', code))
            self.assertEqual((result.entities, result.unresolved), ([entity], pending))
        result = merge_review_result([block], [entity], [], pending, {'error': 'private details'})
        self.assertEqual((result.status, result.error), ('fallback', 'review_failed'))

    def test_rejection_proof_and_storage(self):
        title, body, other = make_blocks('桂枝汤', '主治风寒', '无关文字')
        ent, triple = rule_entity(title, '桂枝汤'), rule_triple(body)
        data = output()
        data['rule_entity_reviews'] = [dict(rule_id='RE-001', verdict='reject', reason='识别错误',
            evidence=evidence(other, '无关') + evidence(title, '桂枝汤') + evidence(title, '伪造'))]
        result = run([title, body, other], [ent], [triple], data)
        self.assertEqual((len(result.entities), len(result.triples)), (0, 0))
        self.assertEqual(len(result.unresolved), 2)
        for record in result.unresolved:
            self.assertEqual(record['detail'], '识别错误')
            self.assertIn('rejected_item', record)
            stored = _norm_audit(record, title.page_id)
            self.assertEqual(stored['quote'], '桂枝汤')
            self.assertEqual(stored['block_ref'], title.block_ref)
            self.assertEqual(stored['line_id'], title.line_id)
            self.assertEqual(stored['reading_order'], title.reading_order)
            self.assertEqual(stored['source_hash'], title.source_hash)
            self.assertEqual(stored['bbox'], title.bbox)
            self.assertEqual(stored['reason_detail'], '识别错误')
            self.assertEqual(stored['candidate_anchor']['review']['original_item'], record['rejected_item'])
            self.assertEqual(stored['candidate_anchor']['review']['rule_id'], 'RE-001')
            self.assertEqual(len(stored['evidence']), 1)
        data['rule_entity_reviews'][0]['reason'] = '   '
        self.assertEqual(len(run([title, body, other], [ent], [triple], data).entities), 1)
        data['rule_entity_reviews'][0]['reason'] = '错'
        data['rule_entity_reviews'][0]['evidence'] = evidence(other, '无关')
        self.assertEqual(len(run([title, body, other], [ent], [triple], data).entities), 1)

    def test_rejection_respects_original_spans(self):
        block = make_blocks('桂枝汤 桂枝汤')[0]
        ent = rule_entity(block, '桂枝汤')
        ent.evidence = [dict(block_ref=block.block_ref, quote='桂枝汤', start=0, end=3)]
        data = output()
        data['rule_entity_reviews'] = [dict(rule_id='RE-001', verdict='reject', reason='错',
            evidence=[dict(block_ref=block.block_ref, quote='桂枝汤', start=4)])]
        self.assertEqual(len(run([block], [ent], [], data).entities), 1)
        data['rule_entity_reviews'][0]['evidence'].append(dict(block_ref=block.block_ref, quote='桂枝汤', start=0))
        result = run([block], [ent], [], data)
        self.assertEqual(len(result.entities), 0)
        self.assertEqual([e['start'] for e in result.unresolved[0]['evidence']], [0])

    def test_legacy_carry_and_competing_anchor(self):
        title, body, next_title, later = make_blocks('桂枝汤', '主治风寒', '桂枝汤', '主治头痛')
        ent = rule_entity(title, '桂枝汤', entry='')
        other = rule_entity(next_title, '桂枝汤', entry='')
        first, second = rule_triple(body, entry=''), rule_triple(later, entry='')
        first.subject_rule = second.subject_rule = 'carry'
        data = output()
        data['rule_entity_reviews'] = [dict(rule_id='RE-001', verdict='reject', reason='错', evidence=evidence(title, '桂枝汤'))]
        result = run([title, body, next_title, later], [ent, other], [first, second], data)
        self.assertEqual(result.triples, [second])
        cascade = next(x for x in result.unresolved if x.get('dependent_entity') == 0)
        self.assertEqual(cascade['rejected_item'], asdict(first))
        self.assertEqual(cascade['quote'], '桂枝汤')
        scoped = rule_triple(title, entry='independent')
        result = run([title, body], [ent], [scoped], data)
        self.assertEqual(result.triples, [scoped])

    def test_unlocated_addition_audit_has_no_invented_quote(self):
        block = make_blocks('桂枝汤')[0]
        data = output()
        proposal = candidate('x', '风寒', '主治', [])
        data['missing_entities'] = [proposal]
        result = run([block], [], [], data)
        self.assertEqual(result.stats['rejected_additions'], 1)
        stored = _norm_audit(result.unresolved[0], block.page_id)
        self.assertEqual(stored['quote'], '')
        self.assertEqual(stored['candidate_anchor']['review']['original_item'], proposal)

    def test_traditional_ocr_anchors_and_simplified_candidates_match(self):
        title, dose_line, ind_line = make_blocks(
            '四苓湯北盘酒',
            '茯苓二錢澤鸿一錢五分猪苓一錢五分陳皮一錢',
            '停飲宜四苓散如大渴思飲',
        )
        # Rule entities carry normalized simplified names while raw OCR blocks are Traditional Chinese.
        e_formula = rule_entity(title, '四苓汤', '方剂', entry='entry-siling')
        e_dose = rule_entity(dose_line, '一钱五分', '剂量', entry='entry-siling')
        data = output()
        data['missing_entities'] = [
            candidate('ME-1', '泽鸿', '药材', evidence(dose_line, dose_line.text)),
            candidate('ME-2', '四苓散', '方剂', evidence(ind_line, ind_line.text)),
            candidate('ME-3', '停饮', '主治', evidence(ind_line, ind_line.text)),
            candidate('ME-4', '虚构药', '药材', evidence(ind_line, ind_line.text)),
        ]
        data['missing_relations'] = [
            relation('RE-001', 'ME-1', 'RE-001', '组成', evidence(title, title.text), evidence(dose_line, dose_line.text)),
            relation('ME-1', 'RE-002', 'RE-001', '剂量', evidence(dose_line, dose_line.text), evidence(dose_line, dose_line.text)),
            relation('ME-2', 'ME-3', 'ME-2', '主治', evidence(ind_line, ind_line.text), evidence(ind_line, ind_line.text)),
        ]
        data['unresolved'] = [
            {'evidence': evidence(title, title.text), 'reason': '残缺待核', 'candidate_subject_ids': ['RE-001']},
        ]
        result = run([title, dose_line, ind_line], [e_formula, e_dose], [], data)
        self.assertEqual(result.status, 'success_with_results')
        triples_set = {(t.head, t.relation, t.tail) for t in result.triples}
        self.assertEqual(triples_set, {
            ('四苓汤', '组成', '泽鸿'),
            ('泽鸿', '剂量', '一钱五分'),
            ('四苓散', '主治', '停饮'),
        })
        # ME-4 ('虚构药') must be audited ONCE, never duplicated by data['unresolved'] validation.
        reasons = [u['reason'] for u in result.unresolved]
        self.assertEqual(reasons.count('entity_name_not_in_evidence'), 1)
        self.assertIn('残缺待核', reasons)
        self.assertNotIn('unknown_endpoint_or_anchor', reasons)
        self.assertNotIn('unknown_candidate_subject', reasons)
        # Rejected rule audit records carry human-readable relation & tail metadata.
        bad_audit = next(u for u in result.unresolved if u['reason'] == 'entity_name_not_in_evidence')
        self.assertEqual((bad_audit['relation'], bad_audit['tail']), ('药材', '虚构药'))

    def test_determinism_across_processes(self):
        code = '''import json\nfrom dataclasses import asdict\nfrom tests.test_llm_review_merge import *\nb=make_blocks("桂枝汤", "主治风寒")\ne=rule_entity(b[0], "桂枝汤")\nd=output()\nd["missing_entities"]=[candidate("d", "风寒", "主治", evidence(b[1], "风寒"))]\nd["missing_relations"]=[relation("RE-001", "d", "RE-001", "主治", evidence(b[0], "桂枝汤"), evidence(b[1], "风寒"))]\nprint(json.dumps(asdict(run(b,[e],[],d)),ensure_ascii=True,sort_keys=True))'''
        results = []
        for seed in ('1', '23'):
            env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONIOENCODING='utf-8')
            results.append(subprocess.check_output([sys.executable, '-c', code], env=env))
        self.assertEqual(*results)


if __name__ == '__main__':
    unittest.main()
