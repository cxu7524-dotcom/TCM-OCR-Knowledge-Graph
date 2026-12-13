#!/usr/bin/env python3
"""比较冻结 OCR 上 C、D1 与 D2 的抽取效果。"""
from __future__ import annotations
import argparse
from dataclasses import replace
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import eval_formula_card_ab as ab
from tools import eval_step3_d1 as d1
from ocr.normalize import normalize_text

DATASETS = ('p43_p57', 'p35_p42')


def dataset_inputs(name, step):
    """读取既有评测输入，不改变 OCR 文本与阅读顺序。"""
    v1 = name == 'p35_p42'
    folder = ab.EVAL_DIR / ('round3_5_frame_filter_fix' if v1 else 'blind_holdout_v2_wkjyf_p43_p57')
    inputs = ab._read_lines(folder / ('inputs_round3_5.jsonl' if v1 else 'holdout_ocr_inputs_v2.jsonl'))
    inputs = [dict(x, group='dev', target=(True if v1 else x.get('role') == 'target'), _input_line=i + 1) for i, x in enumerate(inputs)]
    ix = step.baseline.index_rows(inputs)
    cols = {x['half_id']: x for x in ab._read_lines(folder / ('column_index_round3_5.jsonl' if v1 else 'holdout_column_index_v2.jsonl'))}
    targets = [x for x in inputs if x['target']]
    if len(targets) != (16 if v1 else 28) or len({x['half_id'] for x in targets}) != len(targets):
        raise ValueError(f'{name} 的目标半叶数量不正确')
    return [(item, *d1.layout(step, item, ix, cols, 'v1' if v1 else 'v2')) for item in targets]


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def generate_runs(name, step, out_dir, workers):
    from extract.formula_card_extraction import run_formula_card_two_stage_extraction
    from extract.llm_local import LocalLLMExtractor
    jobs = dataset_inputs(name, step)
    path = out_dir / f'd2_runs_{name}.json'
    prior = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    saved = {x['half_id']: x for x in prior}
    cache = out_dir / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    def run(job):
        item, blocks, leaves = job
        backend = LocalLLMExtractor()
        backend.cfg = replace(backend.cfg, backend='cloud', base_url=os.environ['TCM_LLM_BASE_URL'], model=os.environ['TCM_LLM_MODEL'])
        client = step.CachedClient(backend, cache)
        result = run_formula_card_two_stage_extraction(blocks, leaves, client=client, is_demo=False,
                                                       use_extended_formula_titles=True, block_closed_non_formula=True)
        if result['stage1_result'].status == 'failure' or (result['stage2_attempted'] and result['stage2_result'].status == 'failure'):
            raise RuntimeError(f"{item['half_id']} 抽取失败")
        return {'half_id': item['half_id'], 'request_sha256s': client.hashes}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, job) for job in jobs]
        for future in as_completed(futures):
            row = future.result()
            saved[row['half_id']] = row
            atomic_json(path, [saved[x[0]['half_id']] for x in jobs if x[0]['half_id'] in saved])
    return [saved[x[0]['half_id']] for x in jobs]


def anchor_stats(dataset):
    leaves = dataset['half_leaves'].values()
    total = sum(x['total_ingredients'] for x in leaves)
    failed = sum(x['audit_counts'].get('unanchored_herb', 0) for x in dataset['half_leaves'].values())
    return {'unanchored_herb': failed, 'total_ingredients': total, 'rate': failed / total if total else 0.0}


def candidate_stats(dataset):
    cases = dataset['candidate_cases']
    hits = [x for x in cases if x['gold_hit']]
    herbs = [x for x in hits if x['kind'] != 'dose_typo_candidates']
    variants = [x for x in herbs if normalize_text(x['herb']) == normalize_text(x['candidate'])]
    real_typos = [x for x in herbs if normalize_text(x['herb']) != normalize_text(x['candidate'])]
    return {'total': len(cases), 'gold_hits': len(hits), 'precision': len(hits) / len(cases) if cases else 0.0,
            'auto_confirmed': sum(x['status'] == 'auto_confirmed' for x in cases),
            'auto_confirmed_gold_hits': sum(x['status'] == 'auto_confirmed' for x in hits),
            'real_typo_auto_confirmed_hits': sum(x['status'] == 'auto_confirmed' for x in real_typos),
            'herb_candidate_total': sum(x['kind'] != 'dose_typo_candidates' for x in cases),
            'herb_candidate_precision': len(herbs) / sum(x['kind'] != 'dose_typo_candidates' for x in cases) if any(x['kind'] != 'dose_typo_candidates' for x in cases) else 0.0,
            'variant_hits': len(variants), 'real_typo_hits': len(real_typos),
            'dose_hits': sum(x['kind'] == 'dose_typo_candidates' for x in hits),
            'real_typo_cases': real_typos, 'variant_cases': variants}


def compare_dataset(base, model):
    c, d = anchor_stats(base), anchor_stats(model)
    counts = Counter()
    for leaf in model['half_leaves'].values():
        counts.update(leaf['audit_counts'])
    return {'half_leaf_count': base['half_leaf_count'],
            'metrics': {'C': base['metrics']['C'], 'D1': {k: base['metrics'][k] for k in ('before_collation', 'after_collation')},
                        'D2': {k: model['metrics'][k] for k in ('before_collation', 'after_collation')}},
            'raw_herb_anchor': {'C': c, 'D2': d, 'd2_higher': d['rate'] > c['rate']},
            'candidate_comparison': {'D1': candidate_stats(base), 'D2': candidate_stats(model)},
            'safety': {'D1': {k: base[k] for k in ('auto_miscorrection_count', 'neighbor_swallowing_count')},
                       'D2': {**{k: model[k] for k in ('auto_miscorrection_count', 'neighbor_swallowing_count')},
                              **{k: counts[k] for k in ('rejected_canonical_herb_candidate', 'rejected_canonical_dose_candidate')}}}}


def render_report(data):
    lines = ['# C、D1 与 D2 对照评测', '', '完整行、药材与剂量实体按 D1 的评分方法统计；校勘后仅模拟采用命中人工金标准的候选。',
             '锚定失败率的分母为各阶段模型输出的药味条目总数，分子为未锚定药味审计数；两阶段分别计数。']
    for name, dataset in data['datasets'].items():
        lines += ['', f'## {name}（{dataset["half_leaf_count"]} 半叶）', '', '| 方案 | 阶段 | 口径 | 完整行召回 | 药材实体召回 | 剂量实体召回 |', '|---|---|---|---:|---:|---:|']
        for method in ('C', 'D1', 'D2'):
            stages = {'原始': dataset['metrics']['C']} if method == 'C' else dataset['metrics'][method]
            for stage, metrics in stages.items():
                for track in ('end_to_end', 'in_ocr'):
                    def fmt(m): return f"{m['TP']}/{m['参考数']}（{m['R']:.4f}）"
                    lines.append(f"| {method} | {stage} | {track} | {fmt(metrics['rows'][track])} | {fmt(metrics['entities'][track]['药材'])} | {fmt(metrics['entities'][track]['剂量'])} |")
        a = dataset['raw_herb_anchor']
        for method in ('C', 'D2'):
            v = a[method]
            lines += ['', f"{method} 原文药材锚定失败：{v['unanchored_herb']}/{v['total_ingredients']}（{v['rate']:.4%}）。"]
        lines += [f"D2 失败率高于 C：{'是' if a['d2_higher'] else '否'}。", '', '| 方案 | 候选总数 | 命中 | 精确率 | 自动确认 | 繁简等价命中 | 真实错字命中 | 剂量命中 |', '|---|---:|---:|---:|---:|---:|---:|---:|']
        for method, s in dataset['candidate_comparison'].items():
            lines.append(f"| {method} | {s['total']} | {s['gold_hits']} | {s['precision']:.4f} | {s['auto_confirmed']} | {s['variant_hits']} | {s['real_typo_hits']} | {s['dose_hits']} |")
        lines += ['', '候选精确率包含药材和剂量；药材候选精确率与命中后自动确认数见下方完整清单。', '', '### 安全护栏统计', '', '```json', json.dumps(dataset['safety'], ensure_ascii=False, indent=2), '```', '', '### 真实错字及繁简等价命中完整清单', '', '```json', json.dumps(dataset['candidate_comparison'], ensure_ascii=False, indent=2), '```']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description='评测 D2 卡片候选与安全护栏')
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--self-test', action='store_true')
    modes.add_argument('--online', action='store_true')
    modes.add_argument('--offline', action='store_true')
    parser.add_argument('--out-dir', type=Path, default=ab.EVAL_DIR / 'unified_pipeline_eval/step3_d2')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    args = parser.parse_args(argv)
    names = args.datasets.split(',')
    if not names or len(set(names)) != len(names) or any(n not in DATASETS for n in names) or args.workers < 1:
        parser.error('数据集或并发数无效')
    if args.self_test:
        ab.disable_network()
        import unittest
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_eval_step3_d2'))
        if not result.wasSuccessful():
            raise SystemExit(1)
        return
    if args.offline:
        ab.disable_network()
    else:
        if any(not os.environ.get(k) for k in ('TCM_LLM_API_KEY', 'TCM_LLM_BASE_URL', 'TCM_LLM_MODEL')):
            parser.error('在线模式需要配置密钥、地址和模型')
        os.environ['TCM_LLM_BACKEND'] = 'cloud'
    step = ab._load('_d2_step3', ab.EVAL_DIR / 'exp_step3_formula_card/run_step3_ab.py')
    results = {}
    for name in names:
        runs = generate_runs(name, step, args.out_dir, args.workers) if args.online else json.loads((args.out_dir / f'd2_runs_{name}.json').read_text(encoding='utf-8'))
        base = d1.evaluate_dataset(name, step)
        model = d1.evaluate_dataset(name, step, predictions_override=runs, cache_override=args.out_dir / 'cache', candidate_mode='d2')
        results[name] = compare_dataset(base, model)
    data = {'datasets': results}
    atomic_json(args.out_dir / 'd2_summary.json', data)
    (args.out_dir / 'd2_report.md').write_text(render_report(data), encoding='utf-8')
    print('评测报告已生成：' + str(args.out_dir))


if __name__ == '__main__':
    main()
