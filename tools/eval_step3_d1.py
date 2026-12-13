#!/usr/bin/env python3
"""冻结缓存上的本地候选离线评测。"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
import re
import ssl
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import eval_formula_card_ab as ab
from extract.canonical_candidates import apply_d1_local_candidates, _is_neighbor_safe, _WORDS
from ocr.normalize import normalize_text

KINDS = ('herb_typo_candidates', 'dose_typo_candidates', 'recovered_before_dose', 'recovered_between_herbs')
STAGES = ('C', 'before_collation', 'after_collation')


def layout(step, item, ix, cols, version):
    from extract.two_stage_continuation import HalfLeafContext
    window = step.window_for(item, ix, version)
    layout_data = step.baseline.make_layout(window, 'text_ocr')
    blocks = step.runner.make_blocks(layout_data)
    for block, source in zip(blocks, layout_data['blocks']):
        block.bbox = list(cols[source['half_id']]['kept_columns'][source['line_no']]['bbox'])
    leaves = [HalfLeafContext(x['half_id'], [b for b in blocks if b.page_id == x['half_id']]) for x in window[:-1]]
    return [b for b in blocks if b.page_id == item['half_id']], leaves


def audit_span(blocks, evidence, raw):
    block = next((b for b in blocks if b.block_ref == evidence.block_ref), None)
    safe = bool(block and _is_neighbor_safe(block.text, evidence.start, evidence.end, raw))
    contaminated = bool(re.search(r'[\d一二三四五六七八九十百千万半零〇两兩钱錢分厘釐铢銖枚片升合，。；、：！？,.!?;:]', raw))
    return {'block_ref': evidence.block_ref, 'start': evidence.start, 'end': evidence.end,
            'raw': raw, 'block_text': block.text if block else '', 'neighbor_safe': safe,
            'contains_dose_or_punctuation': contaminated, 'unsafe': not safe or contaminated}


def entity_metrics(gold, predicted, visible):
    result = {}
    for track in ('end_to_end', 'in_ocr'):
        result[track] = {}
        for kind in ('药材', '剂量'):
            norm = ab.normalized_dose if kind == '剂量' else ab.normalized
            refs = {norm(x['name']) for x in gold if x.get('type') == kind and x.get('name')}
            if track == 'in_ocr':
                refs = {x for x in refs if x in visible}
            pred = {norm(x) for x in predicted[kind] if x}
            result[track][kind] = ab.metrics(len(refs & pred), len(pred), len(refs))
    return result


def evaluate_leaf(hid, gold, visible, base_rows, entities, candidates):
    """按方剂、药名和条件判断候选；重复漏项最多匹配一个金标行。"""
    refs = ab.gold_rows(gold.get('relations', []))
    norm, dose_norm = ab.normalized, ab.normalized_dose
    stages = {s: [dict(r) for r in base_rows] for s in STAGES}
    entity_sets = {s: {k: list(entities.get(k, [])) for k in ('药材', '剂量')} for s in STAGES}
    auto_errors, details = [], []
    recovered_used = set()
    existing_matches, _ = ab.matching(refs, base_rows, lambda g, r: int(all(
        norm(g.get(k)) == norm(r.get(k)) for k in ('formula', 'herb', 'condition'))))
    recovered_used.update(int(x) for x in existing_matches)
    matched_by_row = {int(pred): int(ref) for ref, pred in existing_matches.items()}
    accepted_herbs = {}
    for c in candidates:
        c = dict(c)
        row_index = c.get('row_index')
        row = base_rows[row_index] if row_index is not None else None
        related = [i for i, g in enumerate(refs) if norm(g['formula']) == norm(c['formula']) and norm(g.get('condition')) == norm(c.get('condition', ''))]
        if c['kind'] == 'dose_typo_candidates':
            herb_options = {norm(c['herb'])} | ({accepted_herbs[row_index]} if row_index in accepted_herbs else set())
            matches = [i for i in related if norm(refs[i]['herb']) in herb_options and refs[i]['dose'] and dose_norm(refs[i]['dose']) == dose_norm(c['candidate'])]
        else:
            matches = [i for i in related if norm(refs[i]['herb']) == norm(c['candidate'])]
            own = matched_by_row.get(row_index) if row_index is not None else None
            matches = [i for i in matches if i == own or (own is None and i not in recovered_used)]
            if matches:
                recovered_used.add(matches[0])
                if row_index is not None:
                    accepted_herbs[row_index] = norm(c['candidate'])
        c['gold_hit'] = bool(matches)
        c['gold_rows'] = [refs[i] for i in matches]
        if row is not None and c['kind'] == 'herb_typo_candidates' and c['status'] == 'auto_confirmed':
            original_correct = any(norm(refs[i]['herb']) == norm(row['herb']) for i in related)
            if original_correct and norm(c['candidate']) != norm(row['herb']):
                auto_errors.append(c)
        for stage in ('before_collation', 'after_collation'):
            apply = (c['status'] == 'auto_confirmed' and c['kind'] != 'dose_typo_candidates') if stage == 'before_collation' else c['gold_hit']
            if not apply:
                continue
            if row is None:
                stages[stage].append({'formula': c['formula'], 'herb': c['candidate'], 'dose': '', 'condition': c.get('condition', '')})
                entity_sets[stage]['药材'].append(c['candidate'])
            elif c['kind'] == 'herb_typo_candidates':
                stages[stage][row_index]['herb'] = c['candidate']
                entity_sets[stage]['药材'].append(c['candidate'])
                if row['herb'] in entity_sets[stage]['药材']:
                    entity_sets[stage]['药材'].remove(row['herb'])
            else:
                stages[stage][row_index]['dose'] = c['candidate']
                entity_sets[stage]['剂量'].append(c['candidate'])
                if row['dose'] in entity_sets[stage]['剂量']:
                    entity_sets[stage]['剂量'].remove(row['dose'])
        details.append(c)
    tracks = {'end_to_end': refs, 'in_ocr': [r for r in refs if norm(r['herb']) in visible and (not r['dose'] or norm(r['dose']) in visible)]}
    scores = {s: {'rows': {t: ab.score_rows(g, stages[s])['metrics'] for t, g in tracks.items()},
                  'entities': entity_metrics(gold.get('entities', []), entity_sets[s], visible)} for s in STAGES}
    return {'scores': scores, 'candidates': details, 'auto_miscorrections': auto_errors, 'rows': stages}


def collect_candidates(hid, blocks, formulas, original, result, base_rows):
    by_entry = {f.entry_id: f.raw_formula_name or f.formula_name for f in formulas}
    ordered = [h for f in formulas for h in original if h.entry_id == f.entry_id and h.role != 'addition_pending']
    if len(ordered) != len(base_rows):
        raise ValueError(f'{hid}：表格行与药材记录数量不一致')
    indices = {h.occurrence_id: i for i, h in enumerate(ordered)}
    candidates = []
    for h in result['herb_records']:
        if h.occurrence_id not in indices:
            continue
        i = indices[h.occurrence_id]
        common = {'half_id': hid, 'formula': by_entry[h.entry_id], 'herb': base_rows[i]['herb'], 'condition': base_rows[i]['condition'], 'row_index': i}
        if h.canonical_herb_candidate:
            candidates.append(dict(common, kind='herb_typo_candidates', candidate=h.canonical_herb_candidate,
                                   status=h.herb_candidate_status, span=audit_span(blocks, h.herb_evidence, h.raw_herb)))
        if h.canonical_dose_candidate:
            candidates.append(dict(common, kind='dose_typo_candidates', candidate=h.canonical_dose_candidate,
                                   status=h.dose_candidate_status, raw_dose=h.raw_dose,
                                   dose_evidence=h.dose_evidence.to_dict() if h.dose_evidence else None,
                                   dose_source_candidates=h.dose_candidates,
                                   span=audit_span(blocks, h.herb_evidence, h.raw_herb)))
    for h in result['recovered_candidates']:
        candidates.append({'half_id': hid, 'formula': by_entry.get(h.entry_id, h.formula_name), 'herb': h.raw_herb,
                           'condition': '', 'row_index': None, 'kind': 'recovered_' + h.candidate_kind,
                           'candidate': h.canonical_herb_candidate, 'status': h.status,
                           'span': audit_span(blocks, h.herb_evidence, h.raw_herb)})
    return candidates


def evaluate_dataset(name, step, *, predictions_override=None, cache_override=None, candidate_mode="d1"):
    from extract.formula_card_adapter import derive_outputs_from_records
    from app.schemas import OCRResult
    v1 = name == 'p35_p42'
    folder = ab.EVAL_DIR / ('round3_5_frame_filter_fix' if v1 else 'blind_holdout_v2_wkjyf_p43_p57')
    inputs = ab._read_lines(folder / ('inputs_round3_5.jsonl' if v1 else 'holdout_ocr_inputs_v2.jsonl'))
    inputs = [dict(x, group='dev', target=(True if v1 else x.get('role') == 'target'), _input_line=i+1) for i, x in enumerate(inputs)]
    ix = step.baseline.index_rows(inputs)
    cols = {x['half_id']: x for x in ab._read_lines(folder / ('column_index_round3_5.jsonl' if v1 else 'holdout_column_index_v2.jsonl'))}
    gold = {x['half_id']: x for x in json.loads((ab.EVAL_DIR / ('human_gold_wkjyf_verified.json' if v1 else 'human_gold_wkjyf_v2_verified.json')).read_text(encoding='utf-8-sig'))['half_leaves']}
    path = ab.EVAL_DIR / 'exp_step3_formula_card'
    predictions = (predictions_override if predictions_override is not None else [x for x in ab._read_lines(path / ('predictions_step3_' + name + '.jsonl')) if x['arm'] == 'new_two_stage'])
    preds = {x['half_id']: x for x in predictions}
    targets = [x for x in inputs if x['target']]
    if len(targets) != (16 if v1 else 28) or len(preds) != len(predictions) or set(preds) != {x['half_id'] for x in targets} or not set(preds) <= set(gold):
        raise ValueError(f'{name}：目标、缓存索引或金标不一致')
    frozen, counts = [], Counter()
    for item in targets:
        hid = item['half_id']
        blocks, leaves = layout(step, item, ix, cols, 'v1' if v1 else 'v2')
        merged = ab._replay(blocks, leaves, preds[hid]['request_sha256s'], cache_override or path / 'cache')
        for h in merged.herb_records:
            word = normalize_text(h.herb_name)
            if word in _WORDS:
                counts[word] += 1
        frozen.append((item, blocks, merged))
    halves = {}
    for item, blocks, merged in frozen:
        hid = item['half_id']
        out = derive_outputs_from_records(hid, merged.formula_records, merged.herb_records, blocks, is_demo=False,
                                          ocr=OCRResult(page_id=hid, blocks=blocks, is_demo=False), enable_small_columns=False)
        rows = ab.table_to_rows(out['tables'], out['formula_extraction'])
        entities = {k: [e.name for e in out['entities'] if e.type == k] for k in ('药材', '剂量')}
        d1 = (apply_d1_local_candidates(blocks, merged.formula_records, merged.herb_records, book_herb_counts=counts) if candidate_mode == 'd1' else {'herb_records': merged.herb_records, 'recovered_candidates': []})
        candidates = collect_candidates(hid, blocks, merged.formula_records, merged.herb_records, d1, rows)
        halves[hid] = evaluate_leaf(hid, gold[hid], ab.normalized(item['text_ocr']), rows, entities, candidates)
        reasons = Counter(x.get('reason', '') for x in merged.unresolved if isinstance(x, dict))
        halves[hid]['audit_counts'] = dict(reasons)
        from extract.formula_card_extraction import parse_formula_card_output
        responses = [json.loads(((cache_override or path / 'cache') / (sha + '.json')).read_text(encoding='utf-8-sig'))['response']['content']
                     for sha in preds[hid]['request_sha256s']]
        halves[hid]['total_ingredients'] = sum(len(card.get('ingredients', [])) for raw in responses
                                               for card in parse_formula_card_output(raw)['formulas'])
    all_candidates = [c for h in halves.values() for c in h['candidates']]
    stats = {}
    for kind in KINDS:
        entries = [x for x in all_candidates if x['kind'] == kind]
        stats[kind] = {'total': len(entries), 'gold_hits': sum(x['gold_hit'] for x in entries),
                       'auto_confirmed': sum(x['status'] == 'auto_confirmed' for x in entries),
                       'pending': sum(x['status'] == '待核' for x in entries)}
    entries = all_candidates
    stats['all'] = {'total': len(entries), 'gold_hits': sum(x['gold_hit'] for x in entries),
                    'auto_confirmed': sum(x['status'] == 'auto_confirmed' for x in entries),
                    'pending': sum(x['status'] == '待核' for x in entries)}
    for x in stats.values():
        x['precision'] = x['gold_hits'] / x['total'] if x['total'] else 0.0
    aggregate = {}
    for stage in STAGES:
        aggregate[stage] = {'rows': {}, 'entities': {}}
        for track in ('end_to_end', 'in_ocr'):
            def combine(ms):
                return ab.metrics(sum(m['TP'] for m in ms), sum(m['预测数'] for m in ms), sum(m['参考数'] for m in ms))
            aggregate[stage]['rows'][track] = combine([h['scores'][stage]['rows'][track] for h in halves.values()])
            aggregate[stage]['entities'][track] = {k: combine([h['scores'][stage]['entities'][track][k] for h in halves.values()]) for k in ('药材', '剂量')}
    unsafe = [c for c in all_candidates if c['span'] and c['span']['unsafe']]
    errors = [c for h in halves.values() for c in h['auto_miscorrections']]
    return {'half_leaf_count': len(halves), 'book_herb_counts': dict(counts), 'metrics': aggregate, 'candidate_stats': stats,
            'auto_miscorrection_count': len(errors), 'auto_miscorrections': errors,
            'neighbor_swallowing_count': len(unsafe), 'neighbor_swallowing_cases': unsafe,
            'candidate_cases': all_candidates, 'half_leaves': halves}


def render_markdown_report(data):
    lines = ['# D1 纯本地候选离线评测', '', '冻结缓存重放；同书词频只统计 C 输出中命中标准词表的药名。无网络请求。',
             '完整行按方名、药名、条件及金标非空剂量一对一匹配；in_ocr 的参考行要求药名和非空剂量在目标 OCR 可见。实体按半叶内去重，预测不按可见性过滤。',
             '校勘后仅采纳与同方同条件且一对一对应金标组成的候选；漏项仅补充药名，不凭金标补造剂量。候选命中是候选级判断，并非全部可转化为完整正确行。']
    for name, d in data['datasets'].items():
        lines += ['', f'## {name}（{d["half_leaf_count"]} 半叶）', '', '| 阶段 | 口径 | 完整行 TP/参考数（召回） | 药材实体 TP/参考数（召回） | 剂量实体 TP/参考数（召回） |', '|---|---|---:|---:|---:|']
        for stage in STAGES:
            for track in ('end_to_end', 'in_ocr'):
                m = d['metrics'][stage]
                def fmt(x): return f"{x['TP']}/{x['参考数']}（{x['R']:.4f}）"
                lines.append(f"| {stage} | {track} | {fmt(m['rows'][track])} | {fmt(m['entities'][track]['药材'])} | {fmt(m['entities'][track]['剂量'])} |")
        lines += ['', '| 候选来源 | 总数 | 命中金标 | 精确率 | 自动确认 | 待核 |', '|---|---:|---:|---:|---:|---:|']
        for kind, x in d['candidate_stats'].items():
            lines.append(f"| {kind} | {x['total']} | {x['gold_hits']} | {x['precision']:.4f} | {x['auto_confirmed']} | {x['pending']} |")
        lines += ['', f"自动误改：{d['auto_miscorrection_count']}；邻字吞噬或边界异常：{d['neighbor_swallowing_count']}。", '', '### 自动误改明细', '', '```json', json.dumps(d['auto_miscorrections'], ensure_ascii=False, indent=2), '```', '', '### 全部候选及原文边界审计', '', '```json', json.dumps(d['candidate_cases'], ensure_ascii=False, indent=2), '```']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description='冻结缓存的 D1 本地离线评测')
    parser.add_argument('--out-dir', type=Path, default=ab.EVAL_DIR / 'unified_pipeline_eval/step3_d1')
    args = parser.parse_args(argv)
    ab.disable_network()
    step = ab._load('_d1_step3', ab.EVAL_DIR / 'exp_step3_formula_card/run_step3_ab.py')
    data = {'datasets': {name: evaluate_dataset(name, step) for name in ('p43_p57', 'p35_p42')}}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'd1_summary.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (args.out_dir / 'd1_report.md').write_text(render_markdown_report(data), encoding='utf-8')
    print('离线评测完成：' + str(args.out_dir))


if __name__ == '__main__':
    main()
