#!/usr/bin/env python3
"""方剂整行离线评测的基础匹配函数。"""
from __future__ import annotations

import importlib.util
import hashlib
import json
import re
import socket
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

EVAL_DIR = Path('D:/A中医药赛题/output/连续半叶上的方剂归属评测')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_pair = _load('_formula_ab_pair_score', EVAL_DIR / 'pair_score.py')
_dual = _load('_formula_ab_dual_track', EVAL_DIR / 'diag_step1_dual_track/dual_track_eval.py')
matching, dose_norm, text_norm, metrics = _pair.matching, _pair.dose_norm, _pair.text_norm, _pair.metrics
norm_aligned = _dual.norm_aligned


def disable_network():
    """阻止评测进程发起真实网络连接。"""
    def forbidden(*args, **kwargs):
        raise RuntimeError('离线评测禁止网络访问')
    socket.socket = forbidden
    socket.create_connection = forbidden


class OfflineCacheClient:
    """按冻结请求顺序回放，且在读取响应前核验输入。"""

    def __init__(self, directory, request_sha256s):
        self.directory = Path(directory)
        self.hashes = list(request_sha256s)
        self.position = 0
        self.failure = None

    def chat_result(self, messages, schema=None):
        from extract.llm_local import ChatResult
        try:
            if self.position >= len(self.hashes):
                raise RuntimeError('冻结请求哈希不足')
            sha = self.hashes[self.position]
            if not isinstance(sha, str) or not re.fullmatch(r'[0-9a-f]{64}', sha):
                raise RuntimeError(f'无效的冻结请求哈希: {sha!r}')
            path = self.directory / (sha + '.json')
            if not path.is_file():
                raise RuntimeError(f'离线缓存缺失: {path}')
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            request = data['request']
            digest = hashlib.sha256(json.dumps(request, ensure_ascii=False, sort_keys=True,
                                                 separators=(',', ':')).encode('utf-8')).hexdigest()
            if data.get('request_sha256') != sha or digest != sha:
                raise RuntimeError(f'离线缓存哈希不匹配: {path}')
            current = json.loads(messages[-1]['content'])
            frozen = json.loads(request['messages'][-1]['content'])
            for key in ('blocks', 'target_block_refs', 'page_id'):
                if key not in current or key not in frozen or current[key] != frozen[key]:
                    raise RuntimeError(f'离线缓存请求字段不匹配或缺失: {key} ({path})')
            response = ChatResult(**data['response'])
            self.position += 1
            return response
        except Exception as exc:
            self.failure = f'{type(exc).__name__}: {exc}'
            raise RuntimeError(f'离线缓存回放失败: {self.failure}') from exc

    def assert_complete(self):
        if self.failure:
            raise RuntimeError(f'离线缓存回放失败: {self.failure}')
        if self.position != len(self.hashes):
            raise RuntimeError(f'冻结请求哈希未全部消费: {self.position}/{len(self.hashes)}')


def normalized(value):
    return text_norm(norm_aligned(value or ''))


def normalized_dose(value):
    return dose_norm(norm_aligned(value or ''))


def _instance_id(item):
    for key in ('instance_id', 'entry_id', 'span_id', 'formula_instance_id'):
        if item.get(key):
            return str(item[key])
    return ''


def _anchor_tuple(item):
    ev = item.get('formula_evidence') or item.get('anchor_evidence') or {}
    if isinstance(ev, dict) and ev.get('block_ref'):
        return (str(ev.get('page_id') or ''), str(ev['block_ref']), ev.get('start'), ev.get('end'))
    return None


def _anchors_match(g_anchor, p_anchor):
    if not g_anchor or not p_anchor or g_anchor[1] != p_anchor[1]:
        return False
    if g_anchor[0] and p_anchor[0] and g_anchor[0] != p_anchor[0]:
        return False
    if all(isinstance(x, int) for x in (g_anchor[2], g_anchor[3], p_anchor[2], p_anchor[3])):
        return g_anchor[2:] == p_anchor[2:]
    return True


def gold_rows(relations):
    """按出现顺序一对一联结组成和剂量，保留重复药味。"""
    doses = defaultdict(deque)
    dose_ids = defaultdict(set)
    for rel in relations:
        if rel.get('relation') == '剂量':
            fname, inst = normalized(rel.get('entry_anchor_name')), _instance_id(rel)
            dose_ids[fname].add(inst)
            key = (fname, inst, normalized(rel.get('head')),
                   normalized(rel.get('condition') or rel.get('qualifier')))
            doses[key].append(rel.get('tail', ''))
    rows = []
    for rel in relations:
        if rel.get('relation') != '组成':
            continue
        condition = rel.get('condition') or rel.get('qualifier') or ''
        fname, inst = normalized(rel.get('entry_anchor_name')), _instance_id(rel)
        key = (fname, inst, normalized(rel.get('tail')), normalized(condition))
        if inst and not doses[key] and not any(dose_ids[fname]):
            key = (fname, '', normalized(rel.get('tail')), normalized(condition))
        row = {'formula': rel.get('entry_anchor_name', ''), 'herb': rel.get('tail', ''),
               'dose': doses[key].popleft() if doses[key] else '', 'condition': condition}
        if inst:
            row['instance_id'] = inst
        if isinstance(rel.get('formula_evidence'), dict) and rel['formula_evidence']:
            row['formula_evidence'] = dict(rel['formula_evidence'])
        rows.append(row)
    return rows


def row_match(gold, pred):
    """金标有剂量时要求剂量一致，条件始终要求一致。"""
    for key in ('formula', 'herb', 'condition'):
        if normalized(gold.get(key)) != normalized(pred.get(key)):
            return 0
    if gold.get('dose') and normalized_dose(gold['dose']) != normalized_dose(pred.get('dose')):
        return 0
    return 1


def _bind_formula_instances(gold, pred, weight_fn):
    gold_groups, pred_groups = defaultdict(list), defaultdict(list)
    for rows, groups in ((gold, gold_groups), (pred, pred_groups)):
        for i, row in enumerate(rows):
            groups[(normalized(row.get('formula')), _instance_id(row) or _anchor_tuple(row) or '')].append(i)
    gs, ps = list(gold_groups.values()), list(pred_groups.values())

    def meta(rows, groups):
        return [{'name': normalized(rows[g[0]].get('formula')),
                 'inst': _instance_id(rows[g[0]]), 'anchor': _anchor_tuple(rows[g[0]])} for g in groups]
    gm, pm = meta(gold, gs), meta(pred, ps)

    def compatible(g, p):
        if g['name'] != p['name']:
            return False
        same_g = [x for x in gm if x['name'] == g['name']]
        same_p = [x for x in pm if x['name'] == g['name']]
        shared = {x['inst'] for x in same_g if x['inst']} & {x['inst'] for x in same_p if x['inst']}
        if g['inst'] in shared or p['inst'] in shared:
            return g['inst'] == p['inst']
        if (any(_anchors_match(g['anchor'], x['anchor']) for x in same_p)
                or any(_anchors_match(x['anchor'], p['anchor']) for x in same_g)):
            return _anchors_match(g['anchor'], p['anchor'])
        return True

    weights = {}
    for i, group in enumerate(gs):
        for j, other in enumerate(ps):
            if compatible(gm[i], pm[j]):
                weights[i, j] = weight_fn([gold[k] for k in group], [pred[k] for k in other])
    # 权重优先，兼容的零权边作为次级目标保留。
    n, m = len(gs), len(ps) + len(gs)
    u, v, p, way = [0] * (n + 1), [0] * (m + 1), [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        dist, seen = [float('inf')] * (m + 1), [False] * (m + 1)
        while True:
            seen[j0] = True
            i0, delta, j1 = p[j0], float('inf'), 0
            for j in range(1, m + 1):
                if not seen[j]:
                    pair = (i0 - 1, j - 1)
                    value = weights[pair] * (n + 1) + 1 if pair in weights else (-1 if j <= len(ps) else 0)
                    cost = -value - u[i0] - v[j]
                    if cost < dist[j]:
                        dist[j], way[j] = cost, j0
                    if dist[j] < delta:
                        delta, j1 = dist[j], j
            for j in range(m + 1):
                if seen[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    dist[j] -= delta
            j0 = j1
            if not p[j0]:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    bindings = {}
    for j in range(1, len(ps) + 1):
        i = p[j] - 1
        if i >= 0 and (i, j - 1) in weights:
            bindings[i] = j - 1
    return gs, ps, bindings


def score_rows(gold, pred):
    def weight(g, p):
        local, _ = matching(g, p, row_match)
        return len(local)
    gs, ps, bindings = _bind_formula_instances(gold, pred, weight)
    found = {}
    for i, j in bindings.items():
        local, _ = matching([gold[k] for k in gs[i]], [pred[k] for k in ps[j]], row_match)
        for a, b in local.items():
            found[gs[i][a]] = ps[j][b]
    used = set(found.values())
    return {'metrics': metrics(len(found), len(pred), len(gold)),
            'gold_to_prediction': found, 'used_predictions': sorted(used)}


def cross_formula_errors(gold, predictions):
    """按实例绑定统计本半叶金标药味的跨方错挂。"""
    def weight(g, p):
        gh = Counter(normalized(r.get('herb')) for r in g)
        ph = Counter(normalized(r.get('herb')) for r in p)
        return sum((gh & ph).values())
    gs, ps, bindings = _bind_formula_instances(gold, predictions, weight)
    owners = {j: {normalized(gold[k].get('herb')) for k in gs[i]} for i, j in bindings.items()}
    all_herbs = {normalized(r.get('herb')) for r in gold}
    pred_group = {k: j for j, group in enumerate(ps) for k in group}
    return [r for k, r in enumerate(predictions)
            if normalized(r.get('herb')) in all_herbs
            and normalized(r.get('herb')) not in owners.get(pred_group[k], set())]


def administration_dose_errors(rows, blocks):
    """按剂量证据定位统计服法误作药味剂量。"""
    from extract.llm_validate import is_administration_dose_context
    index = {block.block_ref: block for block in blocks}
    errors = []
    for row in rows:
        evidence = row.get('dose_evidence') or {}
        block = index.get(evidence.get('block_ref'))
        start, end = evidence.get('start'), evidence.get('end')
        if block and isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(block.text):
            if is_administration_dose_context(block.text, start, end):
                errors.append(row)
    return errors


def diagnose_41l_conflict():
    """复现炮制文字混入剂量时两阶段的当前合并行为。"""
    from app.schemas import Block
    from extract.formula_card_extraction import compile_formula_cards
    from extract.formula_card_adapter import derive_outputs_from_records
    from extract.two_stage_continuation import merge_two_stage_results
    anchor = Block(page_id='41R', line_id='a', text='示例汤', source_hash='anchor', bbox=[0, 0, 10, 10], reading_order=0)
    target = Block(page_id='41L', line_id='b', text='即前方加川附子製一錢半', source_hash='target', bbox=[0, 0, 10, 10], reading_order=0)

    def compile_stage(dose):
        card = {'formula_name': '示例汤', 'name_line_id': 'a', 'is_continuation': True,
                'indications': [], 'effects': [], 'contraindications': [],
                'ingredients': [{'herb': '川附子', 'dose': dose, 'shared_dose_expr': '',
                                 'line_id': 'b', 'dose_line_id': '', 'condition': ''}]}
        return compile_formula_cards({'formulas': [card], 'non_formula_items': [], 'unresolved': []},
                                     [target], context_blocks=[anchor], allow_continuation=True)

    first, second = compile_stage('製一錢半'), compile_stage('一錢半')
    merged = merge_two_stage_results(first, second, allowed_stage2_target_refs=[target.block_ref])
    output = derive_outputs_from_records('41L', merged.formula_records, merged.herb_records, [target], is_demo=False)
    return {'stage1': [r.to_dict() for r in first.herb_records],
            'stage2': [r.to_dict() for r in second.herb_records],
            'merged': [r.to_dict() for r in merged.herb_records],
            'unresolved': {'stage1': first.unresolved, 'stage2': second.unresolved, 'merged': merged.unresolved},
            'tables': output['tables'], 'triples': [t.to_dict() for t in output['triples']]}




def table_to_rows(tables, extraction=None):
    """仅从表格响应提取评分行及原文出处。"""
    result = []
    for table in tables:
        for i, cells in enumerate(table.get('rows', [])[1:], 1):
            statuses = table.get('cell_statuses', [])
            status = statuses[i][2] if i < len(statuses) else ''
            details = table.get('field_details', [])
            detail = (details[i][2] or {}) if i < len(details) else {}
            sources = (detail.get('source') or {}).get('sources') or []
            source = sources[0] if sources else {}
            bounds = source.get('block_raw_range') or [source.get('start'), source.get('end')]
            conditions = table.get('row_condition') or []
            condition = (conditions[i] or {}) if i < len(conditions) else {}
            condition_sources = (condition.get('source') or {}).get('sources') or []
            name_detail = (details[i][0] or {}) if i < len(details) else {}
            name_sources = (name_detail.get('source') or {}).get('sources') or []
            name_source = name_sources[0] if name_sources else {}
            name_bounds = name_source.get('block_raw_range') or [name_source.get('start'), name_source.get('end')]
            formula_evidence = dict(name_source, start=name_bounds[0], end=name_bounds[1],
                                    quote=name_source.get('text', name_source.get('quote', ''))) if name_source else {}
            if formula_evidence and not formula_evidence.get('page_id'):
                formula_evidence['page_id'] = (((table.get('start_cue') or {}).get('sources') or [{}])[0].get('page_id')
                                               or table.get('page_id', ''))
            result.append({'formula': cells[0], 'herb': cells[1],
                           'dose': cells[2] if status == '已识别' else '',
                           'condition': condition.get('value', '') if isinstance(condition, dict) else condition,
                           'entry_id': table.get('entry_id', ''),
                           'condition_evidence': condition_sources[0] if condition_sources else {},
                           'formula_evidence': formula_evidence,
                           'dose_status': status,
                           'dose_evidence': {'block_ref': source.get('block_ref'), 'start': bounds[0], 'end': bounds[1]} if source else {}})
    return result


def graph_to_rows(triples):
    """按方剂实例、药名和条件消费剂量边，避免重复使用。"""
    items = [t if isinstance(t, dict) else t.to_dict() for t in triples]
    doses = defaultdict(deque)
    for t in items:
        if t.get('relation') == '剂量':
            doses[(t.get('entry_id') or '', normalized(t.get('head')), normalized(t.get('qualifier') or t.get('condition')))].append(t)
    rows = []
    for t in items:
        if t.get('relation') != '组成':
            continue
        condition = t.get('qualifier') or t.get('condition') or ''
        key = (t.get('entry_id') or '', normalized(t.get('tail')), normalized(condition))
        dose = doses[key].popleft() if doses[key] else None
        evidence = (dose.get('relation_evidence') or [{}])[0] if dose else {}
        rows.append({'formula': t.get('head', ''), 'herb': t.get('tail', ''),
                     'dose': dose.get('tail', '') if dose else '', 'condition': condition,
                     'entry_id': t.get('entry_id', ''),
                     'formula_evidence': (t.get('subject_evidence') or [{}])[0],
                     'dose_status': '已识别' if dose else '待核', 'dose_evidence': evidence})
    return rows


def check_table_graph_consistency(table_rows, graph_rows, triples=None):
    """比较多重集合，检查所有组成以及已识别剂量。"""
    def key(row):
        return (normalized(row.get('formula')), normalized(row.get('herb')),
                normalized_dose(row.get('dose')), normalized(row.get('condition')))
    a, b = Counter(map(key, table_rows)), Counter(map(key, graph_rows))
    missing, extra = list((a-b).elements()), list((b-a).elements())
    edges = [t if isinstance(t, dict) else t.to_dict() for t in (triples or [])]
    unjoined = max(0, sum(t.get('relation') == '剂量' for t in edges)
                   - sum(bool(r.get('dose')) for r in graph_rows)) if triples is not None else 0
    return {'consistent': not missing and not extra and not unjoined, 'table_only': missing,
            'graph_only': extra, 'unjoined_dose_edges': unjoined}


def _read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def _layout(step, target, ix, field, cols=None):
    window = step.window_for(target, ix, 'v2')
    layout = step.baseline.make_layout(window, field)
    blocks = step.runner.make_blocks(layout)
    if cols:
        for block, item in zip(blocks, layout['blocks']):
            block.bbox = list(cols[item['half_id']]['kept_columns'][item['line_no']]['bbox'])
    from extract.two_stage_continuation import HalfLeafContext
    leaves = [HalfLeafContext(x['half_id'], [b for b in blocks if b.page_id == x['half_id']]) for x in window[:-1]]
    return [b for b in blocks if b.page_id == target['half_id']], leaves


def _replay(targets, leaves, hashes, cache):
    from extract.formula_card_extraction import run_formula_card_two_stage_extraction
    client = OfflineCacheClient(cache, hashes)
    run = run_formula_card_two_stage_extraction(targets, leaves, client=client, is_demo=False,
                                                use_extended_formula_titles=True, block_closed_non_formula=True)
    client.assert_complete()
    if run['stage1_result'].status == 'failure' or (run['stage2_attempted'] and run['stage2_result'].status == 'failure'):
        raise RuntimeError('冻结缓存重放的抽取阶段失败')
    return run['result']


def diagnose_41l_cached(step, small_columns='off'):
    from extract.formula_card_adapter import derive_outputs_from_records
    from app.schemas import OCRResult
    ix = step.baseline.index_rows(_read_lines(EVAL_DIR / 'inputs.jsonl'))
    predictions = _read_lines(EVAL_DIR / 'exp_step3_formula_card/sjt_four_predictions_step3.jsonl')
    result = {}
    for arm, field in [('verified_context', 'text_verified'), ('ocr_context', 'text_ocr')]:
        pred = next(p for p in predictions if p['half_id'] == 'SJT-0041-L' and p['arm'] == arm)
        targets, leaves = _layout(step, ix['SJT-0041-L'], ix, field)
        merged = _replay(targets, leaves, pred['request_sha256s'], EVAL_DIR / 'exp_step3_formula_card/cache_sjt')
        output = derive_outputs_from_records('SJT-0041-L', merged.formula_records, merged.herb_records, targets,
                    is_demo=False, ocr=OCRResult(page_id='SJT-0041-L', blocks=targets), enable_small_columns=small_columns == 'on')
        result[arm] = {'herb_records': [r.to_dict() for r in output['herb_records']], 'unresolved': merged.unresolved,
                       'tables': output['tables'], 'triples': [t.to_dict() for t in output['triples']]}
    return result


def evaluate_dataset(small_columns='off', observation_callback=None):
    from app.schemas import OCRResult
    from extract.formula_segments import extract_formula_candidates
    from extract.formula_rows import extract_formula_rows
    from extract.formula_tables import text_formula_tables
    from extract.rules import extract_all_audited
    from graph.build import build_triples
    from extract.formula_card_adapter import derive_outputs_from_records
    from ocr.small_columns_attach import attach_small_columns
    step = _load('_formula_ab_step3', EVAL_DIR / 'exp_step3_formula_card/run_step3_ab.py')
    source = EVAL_DIR / 'blind_holdout_v2_wkjyf_p43_p57'
    inputs = [dict(x, group='dev', target=x.get('role') == 'target', _input_line=i+1)
              for i, x in enumerate(_read_lines(source / 'holdout_ocr_inputs_v2.jsonl'))]
    ix = step.baseline.index_rows(inputs)
    cols = {x['half_id']: x for x in _read_lines(source / 'holdout_column_index_v2.jsonl')}
    gold = {x['half_id']: x for x in json.loads((EVAL_DIR / 'human_gold_wkjyf_v2_verified.json').read_text(encoding='utf-8-sig'))['half_leaves']}
    preds = {x['half_id']: x for x in _read_lines(EVAL_DIR / 'exp_step3_formula_card/predictions_step3_p43_p57.jsonl') if x['arm'] == 'new_two_stage'}
    targets_data = [x for x in inputs if x['target']]
    if len(inputs) != 30 or len(targets_data) != 28 or set(preds) != {x['half_id'] for x in targets_data}:
        raise ValueError('冻结输入半叶数量或预测集合不符')
    half = {}; totals = defaultdict(lambda: [0, 0, 0]); status = Counter(); reasons = Counter(); unresolved = Counter()
    for item in targets_data:
        hid = item['half_id']; blocks, leaves = _layout(step, item, ix, 'text_ocr', cols)
        ocr = OCRResult(page_id=hid, image_path=item.get('image_path', ''), blocks=list(blocks), is_demo=False)
        candidates = extract_formula_candidates(blocks)
        extraction = extract_formula_rows(blocks, candidates['candidates'])
        rule_blocks = list(blocks)
        if small_columns == 'on':
            evidence, extraction, _ = attach_small_columns(ocr, extraction, server_fallback=False)
            rule_blocks += evidence
        tables, _ = text_formula_tables(extraction, [], rule_blocks, False)
        entities, graph_candidates, _ = extract_all_audited(blocks, is_demo=False)
        triples = build_triples(entities, blocks, graph_candidates)
        merged = _replay(blocks, leaves, preds[hid]['request_sha256s'], EVAL_DIR / 'exp_step3_formula_card/cache')
        output = derive_outputs_from_records(hid, merged.formula_records, merged.herb_records, blocks,
                    is_demo=False, ocr=ocr, enable_small_columns=small_columns == 'on')
        if observation_callback is not None:
            observation_callback(hid, gold[hid], entities, triples, output)
        rows = {'A': {'table': table_to_rows(tables, extraction), 'graph': graph_to_rows(triples)},
                'B': {'table': table_to_rows(output['tables'], output['formula_extraction']), 'graph': graph_to_rows(output['triples'])}}
        refs = gold_rows(gold[hid].get('relations', []))
        visible = normalized(item['text_ocr'])
        tracks = {'end_to_end': refs, 'in_ocr': [r for r in refs if normalized(r['herb']) in visible and (not r['dose'] or normalized(r['dose']) in visible)]}
        scores = {}
        for track, reference in tracks.items():
            scores[track] = {}
            for arm in ('A', 'B'):
                scores[track][arm] = {}
                for kind in ('table', 'graph'):
                    match = score_rows(reference, rows[arm][kind]); m = match['metrics']
                    scores[track][arm][kind] = m
                    counts = totals[(track, arm, kind)]
                    for i, value in enumerate((m['TP'], m['预测数'], m['参考数'])): counts[i] += value
        matches = {arm: score_rows(refs, rows[arm]['table'])['gold_to_prediction'] for arm in ('A', 'B')}
        sets = {arm: {int(k) for k in matches[arm]} for arm in matches}
        detail = lambda ids: [dict(half_id=hid, **refs[i]) for i in sorted(ids)]
        errors = {arm: {'cross_formula': cross_formula_errors(refs, rows[arm]['table']),
                        'administration_dose': administration_dose_errors(rows[arm]['table'], rule_blocks if arm == 'A' else blocks + output['small_column_evidence'])} for arm in ('A', 'B')}
        leaf_status, leaf_reasons, leaf_unresolved = Counter(), Counter(), Counter()
        for record in output['herb_records']:
            status[record.dose_status] += 1
            leaf_status[record.dose_status] += 1
            if record.dose_conflict_reason:
                reasons[record.dose_conflict_reason] += 1
                leaf_reasons[record.dose_conflict_reason] += 1
        for entry in merged.unresolved:
            reason = str(entry.get('reason') or entry.get('code') or '未注明')
            unresolved[reason] += 1
            leaf_unresolved[reason] += 1
        half[hid] = {'audit_blocks': [dict(page_id=b.page_id, block_ref=b.block_ref, text=b.text) for b in rule_blocks + [b for leaf in leaves for b in leaf.blocks]], 'scores': scores, 'new_correct': detail(sets['B']-sets['A']), 'lost_correct': detail(sets['A']-sets['B']),
                     'errors': errors, 'dose_status': dict(leaf_status), 'dose_conflict_reason': dict(leaf_reasons),
                     'unresolved_reasons': dict(leaf_unresolved),
                     'consistency': check_table_graph_consistency(rows['B']['table'], rows['B']['graph'], output['triples']), 'rows': rows}
    aggregate = {track: {arm: {kind: metrics(*totals[(track, arm, kind)]) for kind in ('table', 'graph')} for arm in ('A','B')} for track in ('end_to_end','in_ocr')}
    summary = {'new_correct': sum(len(h['new_correct']) for h in half.values()),
               'lost_correct': sum(len(h['lost_correct']) for h in half.values()),
               'errors': {arm: {key: sum(len(h['errors'][arm][key]) for h in half.values())
                                for key in ('cross_formula', 'administration_dose')} for arm in ('A', 'B')},
               'consistent_half_leaves': sum(h['consistency']['consistent'] for h in half.values())}
    for name in ('已识别', '待核', '原文未载'):
        status.setdefault(name, 0)
    return {'small_columns': small_columns, 'half_leaves': half, 'metrics': aggregate, 'summary': summary,
            'dose_status': dict(status), 'dose_conflict_reason': dict(reasons), 'unresolved_reasons': dict(unresolved),
            'cached_41l': diagnose_41l_cached(step, small_columns), 'conflict_41l': diagnose_41l_conflict()}


def render_markdown_report(data):
    lines = ['# 28 半叶方剂表与图谱 A/B 离线评测', '',
             '冻结口径：p43 两半叶仅作前序上下文；p44–p57 共 28 个目标半叶。A 为当前规则；B 使用冻结请求缓存重放当前双阶段编译。全程禁用网络。',
             f"小字挂接：{data['small_columns']}。金标完整行按方名、药名、条件及非空剂量一对一匹配；in_ocr 仅保留药名与非空剂量均在目标 OCR 中可见的金标行，预测分母不筛选。",
             '', '| 口径 | 输出 | 组别 | TP | 预测数 | 参考数 | P | R | F1 |', '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for track in ('end_to_end', 'in_ocr'):
        for kind in ('table', 'graph'):
            for arm in ('A', 'B'):
                m = data['metrics'][track][arm][kind]
                lines.append(f"| {track} | {kind} | {arm} | {m['TP']} | {m['预测数']} | {m['参考数']} | {m['P']:.4f} | {m['R']:.4f} | {m['F1']:.4f} |")
    halves = data['half_leaves']
    for label, key in [('新增正确行', 'new_correct'), ('损失的原正确行', 'lost_correct')]:
        entries = [row for h in halves.values() for row in h[key]]
        lines += ['', f'## {label}（{len(entries)}）', '']
        lines.extend('- ' + ' / '.join(str(r.get(k, '')) for k in ('half_id', 'formula', 'herb', 'dose', 'condition')) for r in entries)
        if not entries: lines.append('无。')
    lines += ['', '## 错误与表图一致性', '']
    for arm in ('A', 'B'):
        for key, label in [('cross_formula', '跨方错挂'), ('administration_dose', '服法误作剂量')]:
            entries = [(hid, r) for hid, h in halves.items() for r in h['errors'][arm][key]]
            lines.append(f'### {arm} 组{label}（{len(entries)}）')
            lines.extend('- ' + hid + '：' + json.dumps(row, ensure_ascii=False) for hid, row in entries)
            if not entries: lines.append('无。')
    inconsistent = {hid: h['consistency'] for hid, h in halves.items() if not h['consistency']['consistent']}
    lines += ['', f"B 组表图一致：{len(halves)-len(inconsistent)}/{len(halves)} 半叶；不一致明细：`{json.dumps(inconsistent, ensure_ascii=False)}`。",
              f"剂量状态：`{json.dumps(data['dose_status'], ensure_ascii=False)}`；冲突原因：`{json.dumps(data['dose_conflict_reason'], ensure_ascii=False)}`；未解决原因：`{json.dumps(data['unresolved_reasons'], ensure_ascii=False)}`。",
              '', '## 41L 冻结缓存与冲突反例', '']
    for arm, value in data['cached_41l'].items():
        lines += [f'### {arm}', '', '```json', json.dumps(value, ensure_ascii=False, indent=2), '```']
    lines += ['', '### 阶段一与阶段二剂量冲突的合成复现', '', '```json', json.dumps(data['conflict_41l'], ensure_ascii=False, indent=2), '```',
              '', '## 留待步骤二修复的配对/定位问题清单', '',
              '以下为本次实际差异与错误，属于待核问题，不能直接推定根因：']
    for hid, h in halves.items():
        if h['lost_correct'] or h['errors']['B']['cross_formula'] or h['errors']['B']['administration_dose'] or not h['consistency']['consistent']:
            lines.append(f"- {hid}：损失正确行 {len(h['lost_correct'])}；B 跨方错挂 {len(h['errors']['B']['cross_formula'])}；B 服法误作剂量 {len(h['errors']['B']['administration_dose'])}；表图一致 {h['consistency']['consistent']}。具体行见上文和 JSON。")
    return '\n'.join(lines) + '\n'


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='冻结缓存离线方剂表 A/B 评测')
    parser.add_argument('--small-columns', choices=('off', 'on'), default='off')
    parser.add_argument('--out-dir', type=Path, default=EVAL_DIR / 'unified_pipeline_eval/step1_ab')
    args = parser.parse_args(argv)
    import ssl  # SSL 需要先继承原始 socket 类型。
    disable_network()
    data = evaluate_dataset(args.small_columns)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'ab_summary.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (args.out_dir / 'ab_report.md').write_text(render_markdown_report(data), encoding='utf-8')
    print('评测完成：' + str(args.out_dir))


if __name__ == '__main__':
    main()
