#!/usr/bin/env python3
"""复用冻结缓存，比较历史 A、B 与当前 C 的完整正确行。"""
import argparse
import json
import sys
import io
import unittest
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import eval_formula_card_ab as ab

DEFAULT_B = ab.EVAL_DIR / 'unified_pipeline_eval/step1_ab/ab_summary.json'
DEFAULT_OUT = ab.EVAL_DIR / 'unified_pipeline_eval/step2_abc'


ENTITY_TYPES = ('方剂', '药材', '症状/主治', '功效', '剂量', '性味', '归经')
RELATION_TYPES = ('组成', '剂量', '主治', '功效', '禁忌', '性味', '归经', '别名')
REGRESSION_CATEGORIES = {
    '41L 反例': ('test_processing_split_and_41l_outputs', 'test_old_dirty_stage_is_replaced_and_audited'),
    '同列重复一钱': ('test_independent_windows_and_ambiguity', 'test_cleaner_dose_requires_nested_evidence'),
    '多组共享剂量': ('test_identical_expressions_are_anchored_to_each_owner', 'test_duplicate_expression_in_owner_window_is_ambiguous', 'test_real_conflict_and_remainder', 'test_processing_evidence_for_names_and_shared_doses'),
    '服法边界': ('test_preparation_boundaries_cut_shared_group', 'test_administration_dose_after_owner_is_rejected', 'test_new_title_blocks_separate_dose_line_and_propagation'),
    '条件定位失败': ('test_unanchored_condition',),
}


def _dict(value):
    return value if isinstance(value, dict) else value.to_dict()


def _entity_type(value):
    return '症状/主治' if value in ('症状', '主治') else value


def _relations_with_anchors(triples, formulas=()):
    """只使用预测自身的方剂归属；无法唯一确定时保留空锚点。"""
    triples = [_dict(t) for t in triples]
    entries = {f.entry_id: f.formula_name for f in formulas}
    owners = defaultdict(set)
    for t in triples:
        if t.get('relation') == '组成':
            owners[ab.normalized(t.get('tail'))].add(t.get('head', ''))
    result = []
    for t in triples:
        row = dict(t)
        anchor = row.get('entry_anchor_name') or entries.get(row.get('entry_id'))
        if not anchor and row.get('relation') in ('组成', '主治', '功效', '禁忌'):
            anchor = row.get('head', '')
        if not anchor and row.get('relation') == '剂量':
            names = owners[ab.normalized(row.get('head'))]
            anchor = next(iter(names)) if len(names) == 1 else ''
        row['entry_anchor_name'] = anchor or ''
        result.append(row)
    return result


def _relation_key(row):
    return tuple(ab.normalized(row.get(k)) for k in ('entry_anchor_name', 'head', 'relation', 'tail'))


class TypeStatistics:
    def __init__(self):
        self.counts = defaultdict(lambda: [0, 0, 0])

    def observe(self, hid, gold, rule_entities, rule_triples, output):
        predictions = {'A': (rule_entities, _relations_with_anchors(rule_triples)),
                       'C': (output['entities'], _relations_with_anchors(output['triples'], output['formula_records']))}
        for arm, (entities, relations) in predictions.items():
            for kind, types, reference, predicted, key in (
                ('entities', ENTITY_TYPES, gold.get('entities', []), [_dict(e) for e in entities],
                 lambda x: ab.normalized(x.get('name'))),
                ('relations', RELATION_TYPES, gold.get('relations', []), relations, _relation_key),
            ):
                field = 'type' if kind == 'entities' else 'relation'
                category = (lambda x: _entity_type(x.get(field))) if kind == 'entities' else (lambda x: x.get(field))
                for typ in types:
                    refs = [x for x in reference if category(x) == typ]
                    preds = [x for x in predicted if category(x) == typ]
                    matches, _ = ab.matching(refs, preds, lambda g, p: int(bool(key(g)) and key(g) == key(p)))
                    counts = self.counts[(kind, typ, arm)]
                    for i, n in enumerate((len(matches), len(preds), len(refs))):
                        counts[i] += n

    def result(self):
        return {kind: {typ: {arm: ab.metrics(*self.counts[(kind, typ, arm)]) for arm in ('A', 'C')}
                       for typ in types} for kind, types in (('entities', ENTITY_TYPES), ('relations', RELATION_TYPES))}


def verify_41l(frozen, current):
    old = (frozen.get('merged') or [{}])[0]
    new = (current.get('merged') or [{}])[0]
    checks = {'B_存在剂量冲突': old.get('dose_status') == '待核' and old.get('dose_conflict_reason') == 'dose_conflict',
              'C_剂量与炮制已识别': (new.get('resolved_dose'), new.get('processing'), new.get('dose_status')) == ('一錢半', '製', '已识别')}
    table_refs, edge_refs = [], []
    for table in current.get('tables', []):
        for i, row in enumerate(table.get('rows', [])[1:], 1):
            if len(row) > 2 and row[1] == '川附子' and row[2] == '一錢半':
                detail = table['field_details'][i][2] or {}
                for source in (detail.get('source') or {}).get('sources', []):
                    bounds = source.get('block_raw_range') or [None, None]
                    table_refs.append((source.get('block_ref'), *bounds))
    for edge in current.get('triples', []):
        if (edge.get('head'), edge.get('relation'), edge.get('tail')) == ('川附子', '剂量', '一钱半'):
            edge_refs.extend((e.get('block_ref'), e.get('start'), e.get('end')) for e in edge.get('relation_evidence', []))
    valid = lambda refs: bool(refs) and all(r[0] and isinstance(r[1], int) and isinstance(r[2], int) and 0 <= r[1] < r[2] for r in refs)
    checks['表格与图谱证据一致'] = valid(table_refs) and valid(edge_refs) and Counter(table_refs) == Counter(edge_refs)
    return {'passed': all(checks.values()), 'checks': checks, 'table_refs': table_refs, 'edge_refs': edge_refs}


def run_regression_categories():
    class RecordingResult(unittest.TextTestResult):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.passed_ids = set()
        def addSuccess(self, test):
            super().addSuccess(test)
            self.passed_ids.add(test.id().rsplit('.', 1)[-1])
    suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_step2_disambiguation')
    result = unittest.TextTestRunner(stream=io.StringIO(), resultclass=RecordingResult).run(suite)
    details = {name: {'passed': sum(test in result.passed_ids for test in tests), 'total': len(tests),
                      'tests': list(tests)} for name, tests in REGRESSION_CATEGORIES.items()}
    for detail in details.values():
        detail['all_passed'] = detail['passed'] == detail['total']
    return {'passed': result.wasSuccessful() and all(d['all_passed'] for d in details.values()),
            'passed_categories': sum(d['all_passed'] for d in details.values()), 'total_categories': len(details),
            'tests_run': result.testsRun, 'details': details,
            'failures': [str(test) + ': ' + trace for test, trace in result.failures + result.errors],
            'skipped': [str(test) + ': ' + reason for test, reason in result.skipped]}


def split_cross_formula(gold, errors):
    """按本半叶金标方名拆分严格跨方错挂。"""
    names = {ab.normalized(row.get('formula')) for row in gold}
    result = {'真实跨方错挂': [], 'OCR错字方题导致的方名不符': []}
    for row in errors:
        key = '真实跨方错挂' if ab.normalized(row.get('formula')) in names else 'OCR错字方题导致的方名不符'
        result[key].append(row)
    return result




CATEGORIES = ('同实例OCR方题错字', '非方题误建方', '真实跨方错挂', '漏标方题或残段待核')


def audit_cross_formula_errors(half_id, gold_leaf, pred_errors, blocks, prior_gold_leaf=None):
    """根据锚点、边界和本页组成逐条核验，不以名称缺失推断 OCR 错字。"""
    from difflib import SequenceMatcher
    from extract.formula_card_extraction import _is_non_formula_title
    result = {category: [] for category in CATEGORIES}
    def get(b, key, default=''):
        return b.get(key, default) if isinstance(b, dict) else getattr(b, key, default)
    page_blocks = []
    seen = set()
    for b in blocks:
        ref = get(b, 'block_ref')
        if (get(b, 'page_id') or half_id) == half_id and ref not in seen:
            page_blocks.append(b)
            seen.add(ref)
    for row in pred_errors:
        ev = row.get('formula_evidence') or {}
        missing = not (ev.get('block_ref') or ev.get('quote'))
        ref = ev.get('block_ref')
        evidence_page = ev.get('page_id')
        block = next((b for b in blocks if ref and get(b, 'block_ref') == ref and (not evidence_page or get(b, 'page_id') == evidence_page)), None)
        text = ab.normalized(get(block, 'text')) if block else ''
        quote = ab.normalized(ev.get('quote'))
        page = ev.get('page_id') or (get(block, 'page_id') if block else '') or half_id
        boundaries = gold_leaf.get('boundaries', [])
        candidates = []
        for boundary in boundaries:
            btext = ab.normalized(boundary.get('quote'))
            if page != half_id:
                score = 1 if boundary.get('kind') == 'continuation' else 0
            else:
                score = SequenceMatcher(None, text, btext).find_longest_match().size if text and btext else 0
                if quote and quote in btext: score = max(score, len(quote))
                if block in page_blocks and page == half_id and text and len(text) <= 8 and text[-1:] in '汤湯散丸圆圓丹膏酒方飲饮' and boundary.get('kind') == 'new_formula':
                    idx = page_blocks.index(block)
                    if idx + 1 < len(page_blocks):
                        next_text = ab.normalized(get(page_blocks[idx + 1], 'text'))
                        expected_title = ab.normalized(boundary.get('expected_formula'))
                        body = btext[len(expected_title):len(expected_title) + len(next_text) + 6] if btext.startswith(expected_title) else btext[:len(next_text) + 12]
                        match_len = SequenceMatcher(None, next_text, body).find_longest_match().size
                        if match_len >= 6:
                            score = max(score, match_len)
                if score < 3 and not (len(quote) >= 2 and quote in btext): score = 0
            if score: candidates.append((score, boundary))
        candidates.sort(key=lambda x: x[0], reverse=True)
        boundary = candidates[0][1] if candidates and (len(candidates) == 1 or candidates[0][0] > candidates[1][0]) else None
        expected = ab.normalized((boundary or {}).get('expected_formula'))
        name = ab.normalized(row.get('formula'))
        sim = SequenceMatcher(None, name, expected).ratio() if name and expected else 0.0
        owners = {ab.normalized(r.get('entry_anchor_name') or r.get('head')) for r in gold_leaf.get('relations', []) if r.get('relation') == '组成' and ab.normalized(r.get('tail')) == ab.normalized(row.get('herb'))}
        boundary_inst = str((boundary or {}).get('instance_id') or (boundary or {}).get('span_id') or (boundary or {}).get('entry_id') or '')
        relations = gold_leaf.get('relations', [])
        herb = ab.normalized(row.get('herb'))
        owner_instances = {(ab.normalized(r.get('entry_anchor_name') or r.get('head')), ab._instance_id(r))
                           for r in relations if r.get('relation') == '组成' and ab.normalized(r.get('tail')) == herb}
        has_instances = any(ab._instance_id(r) and (ab.normalized(r.get('entry_anchor_name')) == expected
                            or (r.get('relation') == '组成' and ab.normalized(r.get('tail')) == herb)) for r in relations)
        if missing:
            category, reason = CATEGORIES[3], '缺少方题锚点证据'
        elif not boundary:
            category, reason = CATEGORIES[3], '无法唯一定位金标边界'
        elif _is_non_formula_title(row.get('formula') or '') or (page == half_id and boundary.get('kind') == 'continuation'):
            category, reason = CATEGORIES[1], '命中非方题守卫，或锚点位于续接药味正文'
        elif boundary_inst and has_instances and owner_instances and (expected, boundary_inst) not in owner_instances:
            category, reason = CATEGORIES[2], '药味属于本页其他金标方剂实例'
        elif expected not in owners and owners:
            category, reason = CATEGORIES[2], '药味属于本页其他金标方剂'
        elif expected in owners and (sim >= .45 or (len(set(name) & set(expected)) >= 2 and abs(len(name)-len(expected)) <= 1)) and name[-1:] in '汤湯散丸圆圓丹膏酒方飲饮' and expected[-1:] in '汤湯散丸圆圓丹膏酒方飲饮':
            category, reason = CATEGORIES[0], '边界和药味归属一致，方名存在字形对齐'
        else:
            category, reason = CATEGORIES[1], '方名与边界方名缺少明确字形对齐'
        result[category].append(dict(half_id=half_id, formula=row.get('formula'), herb=row.get('herb'), entry_id=row.get('entry_id', ''), formula_evidence=ev, evidence_missing=missing, matched_boundary=boundary, title_similarity=sim, category=category, reason=reason))
    return result


def evaluate_gates(metrics, errors, splits, regression):
    table = metrics['end_to_end']
    gates = {'C_vs_A_net_gain': table['C']['table']['TP'] > table['A']['table']['TP'], 'C_vs_A_precision_not_lower': table['C']['table']['P'] >= table['A']['table']['P'], 'cross_formula_not_increased': errors['C']['cross_formula'] <= errors['B']['cross_formula'] and all(len(splits['C'].get(k, [])) <= len(splits['A'].get(k, [])) for k in CATEGORIES[1:]), 'administration_dose_not_increased': all(errors['C']['administration_dose'] <= errors[arm]['administration_dose'] for arm in ('A', 'B')), 'all_5_regression_categories_passed': bool(regression and regression['passed'])}
    gates['all_gates_passed'] = all(gates.values())
    return gates

def compare(frozen, current, type_statistics=None, regression=None):
    if frozen['small_columns'] != current['small_columns']:
        raise ValueError('冻结基线与当前小列配置不同')
    if set(frozen['half_leaves']) != set(current['half_leaves']):
        raise ValueError('冻结基线与当前目标半叶不一致')
    gold_data = json.loads((ab.EVAL_DIR / 'human_gold_wkjyf_v2_verified.json').read_text(encoding='utf-8-sig'))
    gold_leaves = {x['half_id']: x for x in gold_data['half_leaves']}
    gold = {hid: ab.gold_rows(x.get('relations', [])) for hid, x in gold_leaves.items()}
    changes = {x: {'新增': [], '改坏': []} for x in ('A', 'B')}
    splits = {x: {k: [] for k in CATEGORIES} for x in ('A', 'B', 'C')}
    for hid, old in frozen['half_leaves'].items():
        new = current['half_leaves'][hid]
        core = ('formula', 'herb', 'dose', 'condition', 'dose_status', 'dose_evidence')
        project = lambda rows: {kind: [{k: row.get(k) for k in core} for row in items] for kind, items in rows.items()}
        if project(old['rows']['A']) != project(new['rows']['A']) or any(old['scores'][t]['A'] != new['scores'][t]['A'] for t in ('end_to_end', 'in_ocr')):
            raise ValueError(f'当前 A 与冻结 A 不一致：{hid}')
        refs = gold[hid]
        rows = {'A': new['rows']['A']['table'], 'B': old['rows']['B']['table'], 'C': new['rows']['B']['table']}
        matches = {arm: ab.score_rows(refs, value)['gold_to_prediction'] for arm, value in rows.items()}
        for arm in ('A', 'B'):
            old_ids = {int(k) for k in matches[arm]}; new_ids = {int(k) for k in matches['C']}
            for label, ids in [('新增', new_ids-old_ids), ('改坏', old_ids-new_ids)]:
                for i in sorted(ids):
                    candidates = [r for r in rows['C'] if ab.normalized(r.get('herb')) == ab.normalized(refs[i].get('herb'))]
                    old_index = matches[arm].get(i, matches[arm].get(str(i)))
                    changes[arm][label].append({'half_id': hid, '金标': refs[i], '原预测': rows[arm][old_index] if old_index is not None else None, '当前同药材预测': candidates})
        for arm in rows:
            errors = ab.cross_formula_errors(refs, rows[arm])
            for key, values in audit_cross_formula_errors(hid, gold_leaves[hid], errors, new.get('audit_blocks', [])).items():
                splits[arm][key].extend(values)
    metrics = {track: {arm: (current if arm == 'C' else frozen)['metrics'][track]['B' if arm == 'C' else arm] for arm in ('A', 'B', 'C')} for track in ('end_to_end', 'in_ocr')}
    deltas = {track: {kind: {arm: {k: metrics[track]['C'][kind][k]-metrics[track][arm][kind][k] for k in ('TP', 'P', 'R', 'F1')} for arm in ('A', 'B')} for kind in ('table', 'graph')} for track in metrics}
    errors = {arm: (current if arm == 'C' else frozen)['summary']['errors']['B' if arm == 'C' else arm] for arm in ('A', 'B', 'C')}
    gates = evaluate_gates(metrics, errors, splits, regression)
    return {'gates': gates, 'regression_categories': regression, 'type_statistics': type_statistics or {}, 'verdict_41l': verify_41l(frozen['conflict_41l'], current['conflict_41l']), 'small_columns': current['small_columns'], 'metrics': metrics, 'deltas': deltas, 'changes': changes, 'errors': errors, 'cross_formula_split': splits, 'consistency': {'B': frozen['summary']['consistent_half_leaves'], 'C': current['summary']['consistent_half_leaves'], '总半叶': len(gold.keys() & frozen['half_leaves'].keys())}, 'conflict_41l': {'B': frozen['conflict_41l'], 'C': current['conflict_41l']}}


def render_report(data):
    lines = ['# 离线 A / B / C 对照', '', 'A、B 为冻结基线；C 为当前代码在冻结缓存上的回放。41L 冲突核验采用合成反例，非 28 个目标半叶中的实测样本。', '', '| 口径 | 输出 | 组别 | TP | 预测数 | 参考数 | P | R | F1 |', '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for track, arms in data['metrics'].items():
        for arm, kinds in arms.items():
            for kind, m in kinds.items():
                lines.append(f"| {track} | {kind} | {arm} | {m['TP']} | {m['预测数']} | {m['参考数']} | {m['P']:.4f} | {m['R']:.4f} | {m['F1']:.4f} |")
    lines.extend(['', '## 实体与关系类型 A / C 统计', '', '按半叶及规范化名称最大一对一匹配；关系按方剂锚点、头、类型、尾匹配。无法唯一确定的预测锚点留空。性味、归经、别名为本草相关类型，零参考数时 P/R/F1 显示为 0。', '', '| 类型 | 类别 | 组别 | TP | 预测数 | 参考数 | P | R | F1 |', '|---|---|---|---:|---:|---:|---:|---:|---:|'])
    for kind, types in data.get('type_statistics', {}).items():
        for typ, arms in types.items():
            for arm, m in arms.items():
                lines.append(f"| {kind} | {typ} | {arm} | {m['TP']} | {m['预测数']} | {m['参考数']} | {m['P']:.4f} | {m['R']:.4f} | {m['F1']:.4f} |")
    lines.extend(['', '## 逐条方题锚点核验', '', '冻结 B 是旧快照，缺少方题证据的记录按待核处理。', '', '| 组别 | 半叶 | 方名 | 药味 | 分类 | 边界 | 相似度 | 证据 | 原因 |', '|---|---|---|---|---|---|---:|---|---|'])
    for arm in ('A', 'C'):
        for category, rows in data.get('cross_formula_split', {}).get(arm, {}).items():
            for row in rows:
                ev = json.dumps(row['formula_evidence'], ensure_ascii=False).replace('|', chr(92) + '|')
                boundary = json.dumps(row['matched_boundary'], ensure_ascii=False).replace('|', chr(92) + '|')
                lines.append(f"| {arm} | {row['half_id']} | {row['formula']} | {row['herb']} | {category} | {boundary} | {row['title_similarity']:.3f} | {ev} | {row['reason']} |")
    for key, title in [('gates', '过关门槛'), ('regression_categories', '五类回归测试'), ('verdict_41l', '41L 自动核验'), ('deltas', '指标增量'), ('changes', '新增与改坏明细'), ('errors', '严格错误'), ('cross_formula_split', '跨方错挂拆分'), ('consistency', '表图一致性'), ('conflict_41l', '41L 冲突对照')]:
        lines.extend(['', '## ' + title, '', '```json', json.dumps(data[key], ensure_ascii=False, indent=2), '```'])
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description='冻结缓存离线 A / B / C 对照')
    parser.add_argument('--small-columns', choices=('off', 'on'), default='off')
    parser.add_argument('--b-summary', type=Path, default=DEFAULT_B)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    frozen = json.loads(args.b_summary.read_text(encoding='utf-8-sig'))
    import ssl
    ab.disable_network()
    stats = TypeStatistics()
    current = ab.evaluate_dataset(args.small_columns, observation_callback=stats.observe)
    data = compare(frozen, current, stats.result(), run_regression_categories())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'abc_summary.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (args.out_dir / 'abc_report.md').write_text(render_report(data), encoding='utf-8')
    print('报告已写入：' + str(args.out_dir))


if __name__ == '__main__':
    main()
