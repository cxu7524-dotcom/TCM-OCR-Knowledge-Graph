"""书籍快照的只读出处解析和待核查聚合。

所有入口接收 store.read_knowledge_snapshot 返回的快照，不读取或修改数据库。
出处解析返回逐块列表；定位状态为 block、line、bbox 或 page。
"""
from __future__ import annotations

from copy import copy, deepcopy
import math
from typing import Any

from app.schemas import Block
from extract.formula_segments import extract_formula_candidates
from ocr.normalize import normalize_text


def _box(value: Any) -> bool:
    return (isinstance(value, (list, tuple)) and len(value) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) for v in value)
            and value[2] > value[0] and value[3] > value[1])


class ProvenanceResolver:
    """按 (page_id, block_ref) 建索引；line_id 仅在同页唯一时回退。"""

    def __init__(self, snapshot: dict):
        self.pages = {}
        self.blocks = {}
        self.lines = {}
        for item in snapshot.get('pages', []):
            page = item['page']
            pid = page.get('page_id', '')
            self.pages[pid] = page
            for block in item.get('blocks', []):
                if block.page_id != pid:
                    continue
                if block.block_ref:
                    self.blocks.setdefault((pid, block.block_ref), []).append(block)
                if block.line_id:
                    self.lines.setdefault((pid, block.line_id), []).append(block)

    def resolve(self, page_id: str, source: Any, *, scope: str = '') -> list[dict]:
        """解析单个来源、来源列表或含 sources 的字段，保留每个原始分段。

        允许传入 source、evidence_context、composition 或 evidence 列；
        scope 标记字段来源或配伍上下文，不把上下文当作字段直接证据。
        """
        if source is None:
            return []
        if isinstance(source, (list, tuple)):
            return [e for part in source for e in self.resolve(page_id, part, scope=scope)]
        if isinstance(source, str):
            source = {'block_ref': source}
        if not isinstance(source, dict):
            return []
        # 单页解析不能把其他页的引用改写成本页位置。
        if source.get('page_id') and source['page_id'] != page_id:
            return []
        if 'sources' in source and isinstance(source['sources'], list):
            return self.resolve(page_id, source['sources'], scope=scope)
        if 'source' in source or 'evidence_context' in source:
            result = self.resolve(page_id, source.get('source'), scope=scope or 'field')
            result += self.resolve(page_id, source.get('evidence_context'), scope='context')
            return result
        page = self.pages.get(page_id, {})
        ref = source.get('block_ref') or ''
        line = source.get('line_id') or ''
        matches = self.blocks.get((page_id, ref), []) if ref else []
        block = matches[0] if len(matches) == 1 else None
        located_by = 'block' if block else 'page'
        # line_id 回退只查询当前页且必须唯一。
        if not block and line:
            matches = self.lines.get((page_id, line), [])
            if len(matches) == 1:
                block, located_by = matches[0], 'line'
        bbox = next((source[key] for key in ('segment_bbox', 'bbox')
                     if _box(source.get(key))), None)
        if bbox is None and block and _box(block.bbox):
            bbox = block.bbox
        if bbox is None:
            located_by = 'page'
        elif not block:
            located_by = 'bbox'
        quote = source.get('quote', source.get('text', '')) or ''
        if not quote and block:
            raw_range = source.get('block_raw_range')
            if (isinstance(raw_range, (list, tuple)) and len(raw_range) == 2
                    and all(isinstance(x, int) and not isinstance(x, bool) for x in raw_range)
                    and 0 <= raw_range[0] <= raw_range[1] <= len(block.text)):
                quote = block.text[raw_range[0]:raw_range[1]]
            else:
                quote = block.text
        result = deepcopy(source)
        result.update(page_id=page_id, page_no=page.get('page_no'),
                      book_id=page.get('book_id'), page_is_demo=page.get('is_demo'),
                      record_is_demo=source.get('is_demo'),
                      is_demo=page.get('is_demo'),
                      block_ref=ref or (block.block_ref if block else ''),
                      line_id=line or (block.line_id if block else ''),
                      bbox=list(bbox) if bbox is not None else None, quote=quote,
                      source_hash=source.get('source_hash') or (block.source_hash if block else '') or page.get('source_hash', ''),
                      location_status=located_by)
        if scope:
            result['scope'] = scope
        return [result]


def resolve_page_sources(snapshot: dict, page_id: str, source: Any, *, scope: str = '') -> list[dict]:
    """便捷入口；批量调用可复用 ProvenanceResolver 实例。"""
    return ProvenanceResolver(snapshot).resolve(page_id, source, scope=scope)


def aggregate_unresolved(snapshot: dict, resolver: ProvenanceResolver | None = None) -> list[dict]:
    """按快照页序及原明细序返回审计副本，保留 evidence 并添加 evidences。"""
    resolver = resolver or ProvenanceResolver(snapshot)
    result = []
    for item in snapshot.get('pages', []):
        pid = item['page'].get('page_id', '')
        for audit in item.get('unresolved', []):
            row = deepcopy(audit)
            evidence = row.get('evidence')
            row['evidences'] = resolver.resolve(pid, evidence if evidence else row, scope='audit')
            result.append(row)
    return result


def _clues(item: dict, resolver: ProvenanceResolver) -> tuple[list, list]:
    page = item['page']
    pid = page.get('page_id', '')
    extraction = item.get('formula_extraction') or {}
    # 仅历史缺字段时重算；显式空列表是已存储事实。
    if 'continuation_hints' not in extraction:
        blocks = []
        for block in item.get('blocks', []):
            if isinstance(block, Block) and (not block.text_norm or block.text_norm == block.text):
                block = copy(block)
                block.text_norm = normalize_text(block.text)
            blocks.append(block)
        segmented = extract_formula_candidates(blocks)
        hints = segmented['continuation_hints']
        candidates = segmented['candidates']
    else:
        hints = extraction.get('continuation_hints') or []
        candidates = []
    tails, heads = [], []
    for hint in hints:
        reason = hint.get('reason', '')
        if '页尾' in reason:
            tails.append((reason, resolver.resolve(pid, hint.get('passage'), scope='continuation')))
        elif '页首' in reason:
            heads.append((reason, resolver.resolve(pid, hint.get('passage'), scope='continuation')))
    for formula in list(extraction.get('formulas') or []) + candidates:
        if formula.get('continuation') == '可能续页' and formula.get('end_reason', '页尾') == '页尾':
            passage = formula.get('passage') or formula.get('context') or formula.get('composition')
            tails.append(('页尾方剂尚未结束', resolver.resolve(pid, passage, scope='continuation')))
    blocks = [b for b in item.get('blocks', []) if b.page_id == pid]
    blocks.sort(key=lambda b: (b.reading_order, b.line_id, b.block_ref))
    first_refs = {b.block_ref for b in blocks[:2]}
    first_lines = {b.line_id for b in blocks[:2]}
    for audit in item.get('unresolved', []):
        reason = audit.get('reason', '')
        if not ('没有主体' in reason or reason in ('missing_subject', 'subject_missing')):
            continue
        ev = resolver.resolve(pid, audit.get('evidence') or audit, scope='continuation')
        if ev and any((e['block_ref'] and e['block_ref'] in first_refs) or
                      (e['line_id'] and e['line_id'] in first_lines) for e in ev):
            heads.append((reason, ev))
    return tails, heads


def aggregate_continuations(snapshot: dict, resolver: ProvenanceResolver | None = None) -> list[dict]:
    """返回当前相邻页的疑似续方提示；不合并、确认或修改页级事实。"""
    resolver = resolver or ProvenanceResolver(snapshot)
    pages = snapshot.get('pages', [])
    clues = [_clues(item, resolver) for item in pages]
    result = []
    for i, (left, right) in enumerate(zip(pages, pages[1:])):
        a, b = left['page'], right['page']
        n, m = a.get('page_no'), b.get('page_no')
        if (not a.get('book_id') or a.get('book_id') != b.get('book_id')
                or type(n) is not int or type(m) is not int or n <= 0 or m != n + 1):
            continue
        for tail_reason, tail_ev in clues[i][0]:
            for head_reason, head_ev in clues[i + 1][1]:
                if tail_ev and head_ev:
                    result.append({'status': '待核', 'book_id': a['book_id'],
                                   'previous_page_id': a.get('page_id'), 'next_page_id': b.get('page_id'),
                                   'previous_evidences': tail_ev, 'next_evidences': head_ev,
                                   'reasons': [tail_reason, head_reason]})
    return result


def _record(value):
    return value if isinstance(value, dict) else value.to_dict()


def _identifier(page_id, kind, value):
    import hashlib
    import json
    data = json.dumps([page_id, kind, value], ensure_ascii=False, sort_keys=True, separators=(',', ':'), default=str)
    return kind + '-' + hashlib.sha256(data.encode('utf-8')).hexdigest()[:20]


def _field(field, pid, resolver):
    field = deepcopy(field or {})
    field.setdefault('value', '')
    field.setdefault('status', '已识别' if field['value'] else '未载')
    field['evidences'] = resolver.resolve(pid, field)
    field['scope'] = ('field' if any(e.get('scope') == 'field' for e in field['evidences'])
                      else 'context' if field['evidences'] else '')
    return field


def _cell(table, r, c, pid, resolver):
    value = str(table['rows'][r][c] or '').strip()
    ref = table['cell_refs'][r][c]
    field = {'value': value, 'status': '已识别' if value else '未载',
             'source': {'sources': [{'block_ref': ref, 'quote': value}]} if ref and value else None}
    return _field(field, pid, resolver)


def _trusted(field, blocks):
    """核验字段的全部直接来源；按原顺序拼接，不采信缺失或错配的片段。"""
    from app.schemas import align_norm
    if field.get('status') != '已识别' or not field.get('value'):
        return False

    def parts(source):
        if isinstance(source, (list, tuple)):
            return [part for value in source for part in parts(value)]
        if isinstance(source, dict) and 'sources' in source:
            return parts(source['sources'])
        return [source] if source else []

    sources = parts(field.get('source'))
    evidences = [e for e in field.get('evidences', []) if e.get('scope') == 'field']
    if not sources or len(sources) != len(evidences):
        return False
    index = blocks if isinstance(blocks, dict) else {b.block_ref: [x for x in blocks if x.block_ref == b.block_ref] for b in blocks}
    segments = []
    for source, e in zip(sources, evidences):
        matches = index.get(e.get('block_ref'), [])
        if len(matches) != 1 or e.get('location_status') not in ('block', 'line'):
            return False
        block = matches[0]
        span = e.get('block_raw_range')
        if span is not None:
            if not (isinstance(span, (list, tuple)) and len(span) == 2
                    and all(type(x) is int for x in span) and 0 <= span[0] < span[1] <= len(block.text)):
                return False
            text = block.text[span[0]:span[1]]
        else:
            text = block.text
        quote = e.get('quote', '')
        if quote and align_norm(quote) != align_norm(text):
            return False
        segments.append(text)
    text = ''.join(segments).strip()
    if field.get('shared') and text.startswith('各'):
        text = text[1:].lstrip()
    return align_norm(field['value']) == align_norm(text)


def _qualifier(row, pid, resolver):
    """保留明确行条件及其证据，兼容字符串和字段形式。"""
    value = row.get('qualifier')
    if isinstance(value, dict):
        field = _field(value, pid, resolver)
        return field['value'], field['evidences'], field
    value = value or ''
    source = row.get('qualifier_evidence') or row.get('condition_evidence')
    field = _field({'value': value, 'source': source}, pid, resolver) if value else None
    return value, field['evidences'] if field else [], field


def _printed_entries(item, tables, resolver):
    from app.schemas import align_norm
    pid = item['page'].get('page_id', '')
    blocks = item.get('blocks', [])
    result = []
    headers = {'name': {'方名', '方剂', '方劑', '方剂名称', '方劑名稱'},
               'herb': {'药名', '藥名', '药物', '藥物', '药味', '藥味'},
               'dose': {'剂量', '劑量', '用量'}, 'qualifier': {'条件', '條件', '加减', '加減'}, 'processing': {'炮制', '炮製', '制法', '製法'}}
    for ti, table in enumerate(tables):
        rows = table['rows']
        header = None
        for ri, row in enumerate(rows):
            cols = {}
            for ci, value in enumerate(row):
                for key, names in headers.items():
                    if align_norm(value) in {align_norm(n) for n in names}:
                        cols.setdefault(key, ci)
            if 'herb' in cols and ('dose' in cols or 'processing' in cols):
                header = (ri, cols)
                break
        if not header:
            continue
        hi, cols = header
        title = None
        # 表头前单格标题必须有对应的原文出处。
        for ri in range(hi):
            nonempty = [ci for ci, value in enumerate(rows[ri]) if str(value or '').strip()]
            if len(nonempty) == 1:
                candidate = _cell(table, ri, nonempty[0], pid, resolver)
                if _trusted(candidate, blocks):
                    title = candidate
        current = None
        for ri in range(hi + 1, len(rows)):
            herb = _cell(table, ri, cols['herb'], pid, resolver)
            name = _cell(table, ri, cols['name'], pid, resolver) if 'name' in cols else None
            if name and name['value']:
                current = None
            if not herb['value']:
                current = None
                continue
            if current is None:
                selected = name if name and name['value'] else title
                current = {'name': selected or _field({}, pid, resolver), 'composition': [],
                           'raw_records': [{'source_type': '原书表格', 'table': deepcopy(table), 'row_indices': []}],
                           '_identity': [ti, table['table_id'], ri]}
                result.append(current)
            current['composition'].append({key: (_cell(table, ri, cols[key], pid, resolver)
                                                  if key in cols else _field({}, pid, resolver))
                                           for key in ('herb', 'dose', 'processing')})
            if 'qualifier' in cols:
                condition = _cell(table, ri, cols['qualifier'], pid, resolver)
                current['composition'][-1]['qualifier'] = condition['value']
                current['composition'][-1]['qualifier_evidences'] = condition['evidences']
                current['composition'][-1]['_qualifier_field'] = condition
            current['raw_records'][0]['row_indices'].append(ri)
    return result


def _same_entry(printed, text, blocks):
    """只接受逐字段、逐来源一致的完整方条，不用子集匹配。"""
    if len(printed['composition']) != len(text['composition']) or not text['composition']:
        return False
    pn, tn = printed['name'], text['name']
    if pn.get('value') and tn.get('value') and pn['value'] != tn['value']:
        return False
    # 至少一侧必须有可核验的方名，避免无名方因局部单元格碰巧重叠而合并。
    if not (_trusted(pn, blocks) or _trusted(tn, blocks)):
        return False
    for a, b in zip(printed['composition'], text['composition']):
        if a.get('qualifier', '') != b.get('qualifier', ''):
            return False
        for key in ('herb', 'dose', 'processing'):
            x, y = a[key], b[key]
            if x['value'] != y['value']:
                return False
            if x['value']:
                if not (_trusted(x, blocks) and _trusted(y, blocks)):
                    return False
                def refs(field):
                    return [(e.get('block_ref'), e.get('block_raw_range')) for e in field['evidences'] if e.get('scope') == 'field']
                # 原书单元格覆盖整个 block，正文来源也必须完整覆盖。
                xe, ye = refs(x), refs(y)
                if len(xe) != 1 or len(ye) != 1 or xe[0][0] != ye[0][0]:
                    return False
                block = next((v for v in blocks if v.block_ref == xe[0][0]), None)
                if not block or ye[0][1] != [0, len(block.text)]:
                    return False
    return True


def aggregate_formulas(snapshot: dict, resolver: ProvenanceResolver | None = None) -> list[dict]:
    """汇总范围快照中的原书表与正文方条，保留独立配伍及可核验来源。"""
    from app.schemas import align_norm
    from extract.formula_tables import printed_tables_payload, _same_as_printed
    resolver = resolver or ProvenanceResolver(snapshot)
    groups = {}
    page_indexes = {}
    for item in snapshot.get('pages', []):
        page = item['page']
        pid = page.get('page_id', '')
        blocks = item.get('blocks', [])
        block_index = {}
        for block in blocks:
            if block.page_id == pid:
                block_index.setdefault(block.block_ref, []).append(block)
        page_indexes[pid] = block_index
        tables = printed_tables_payload(page, blocks)['tables']
        entries = _printed_entries(item, tables, resolver)
        extraction = item.get('formula_extraction') or {}
        for index, formula in enumerate(extraction.get('formulas') or []):
            if not formula.get('rows'):
                continue
            entry = {'name': _field(formula.get('name_field'), pid, resolver),
                     'composition': [{key: _field(row.get(key), pid, resolver)
                                      for key in ('herb', 'dose', 'processing')}
                                     for row in formula['rows']],
                     'raw_records': [{'source_type': '正文抽取', 'formula': deepcopy(formula)}],
                     '_identity': ['text', index, formula.get('start_cue'), formula.get('composition')],
                     'evidences': resolver.resolve(pid, formula.get('context') or formula.get('composition'), scope='context')}
            for row, original in zip(entry['composition'], formula['rows']):
                qualifier, evidence, field = _qualifier(original, pid, resolver)
                if qualifier:
                    row['qualifier'] = qualifier
                    row['qualifier_evidences'] = evidence
                    row['_qualifier_field'] = field
            matches_printed = _same_as_printed(formula, tables, blocks)
            matches = [e for e in entries if matches_printed
                       and e['raw_records'][0]['source_type'] == '原书表格'
                       and len(e['raw_records']) == 1 and _same_entry(e, entry, blocks)]
            if len(matches) == 1:
                target = matches[0]
                target['raw_records'].extend(entry['raw_records'])
                target['evidences'] = entry['evidences']
                if _trusted(entry['name'], blocks) and not _trusted(target['name'], blocks):
                    target['name'] = entry['name']
                elif _trusted(entry['name'], blocks):
                    target['name']['evidences'] += entry['name']['evidences']
            else:
                entries.append(entry)
        for entry in entries:
            identity = entry.pop('_identity')
            entry_id = _identifier(pid, 'entry', identity)
            name = entry['name']
            trusted = _trusted(name, blocks)
            key = ('name', align_norm(name['value'])) if trusted else ('unnamed', pid, entry_id)
            field_evidences = list(name['evidences']) + [ev for row in entry['composition']
                for key, field in row.items() if key in ('herb', 'dose', 'processing') for ev in field['evidences']] + [ev for row in entry['composition'] for ev in row.get('qualifier_evidences', [])]
            entry_evidences = entry.get('evidences', []) + field_evidences
            entry_scope = ('field' if any(e.get('scope') == 'field' for e in entry_evidences)
                           else 'context' if entry_evidences else '')
            entry.update(entry_id=entry_id, page_id=pid, page_no=page.get('page_no'),
                         is_demo=bool(page.get('is_demo')), status=name.get('status', ''),
                         scope=entry_scope, evidences=entry_evidences, facts=[])
            group = groups.setdefault(key, {'name': name['value'] if trusted else '', 'aliases': [],
                                           'has_conflict': False, 'differences': [], 'entries': []})
            if trusted and name['value'] not in group['aliases']:
                group['aliases'].append(name['value'])
            group['entries'].append(entry)
            # 实体锚点必须与该条方名的直接来源重合，再按锚点取事实。
            refs = {e.get('block_ref') for e in name['evidences'] if e.get('scope') == 'field' and e.get('block_ref')}
            anchors = set()
            unique_name_source = sum(bool(refs.intersection(
                e.get('block_ref') for e in candidate['name'].get('evidences', [])
                if e.get('scope') == 'field' and e.get('block_ref'))) for candidate in entries) == 1
            for obj in item.get('entities', []):
                entity = _record(obj)
                ev = resolver.resolve(pid, entity.get('evidence') or {'block_ref': entity.get('block_ref', '')})
                if (trusted and unique_name_source and entity.get('type') == '方剂' and entity.get('entry_id')
                        and align_norm(entity.get('name')) == align_norm(name['value'])
                        and refs.intersection(e.get('block_ref') for e in ev)):
                    anchors.add(entity['entry_id'])
            for obj in item.get('triples', []):
                fact = _record(obj)
                if (fact.get('relation') not in ('主治', '功效', '禁忌') or not fact.get('entry_id')
                        or fact['entry_id'] not in anchors or align_norm(fact.get('head')) != align_norm(name['value'])):
                    continue
                ev = resolver.resolve(pid, fact.get('relation_evidence') or [], scope='field')
                # 关系证据须确实含客体，不能以无关引文冒充。
                if not fact.get('tail') or not any(align_norm(fact['tail']) in align_norm(e.get('quote'))
                                                   and e.get('location_status') in ('block', 'line')
                                                   and any(block.block_ref == e.get('block_ref')
                                                           and align_norm(fact['tail']) in align_norm(block.text)
                                                           and align_norm(e.get('quote')) in align_norm(block.text)
                                                           for block in blocks) for e in ev):
                    continue
                entry['facts'].append({'relation': fact['relation'], 'value': fact['tail'],
                                       'qualifier': fact.get('qualifier', ''), 'evidences': ev,
                                       'subject_evidences': resolver.resolve(pid, fact.get('subject_evidence'), scope='field'),
                                       'condition_evidences': resolver.resolve(pid, fact.get('condition_evidence'), scope='field'),
                                       'raw_record': deepcopy(fact)})
    def signature(entry):
        index = page_indexes[entry['page_id']]
        result = []
        for row in entry['composition']:
            values = []
            for key in ('herb', 'dose', 'processing'):
                field = row[key]
                if field['value'] and not _trusted(field, index):
                    return None
                if not field['value'] and field.get('status') not in ('未载', ''):
                    return None
                values.append(align_norm(field['value']))
            qualifier = row.get('qualifier', '')
            if qualifier and not _trusted(row.get('_qualifier_field') or {}, index):
                return None
            result.append((*values, align_norm(qualifier)))
        return tuple(sorted(result)) if result else None

    for group in groups.values():
        entries = group['entries']
        signatures = [signature(entry) for entry in entries]
        for i, a in enumerate(entries):
            for j in range(i + 1, len(entries)):
                b = entries[j]
                if signatures[i] is not None and signatures[j] is not None and signatures[i] != signatures[j]:
                    group['has_conflict'] = True
                    group['differences'].append({'type': 'composition', 'entry_ids': [a['entry_id'], b['entry_id']],
                                                 'compositions': [deepcopy(a['composition']), deepcopy(b['composition'])]})
        for entry in entries:
            index = page_indexes[entry['page_id']]
            rows = entry['composition']
            for i, a in enumerate(rows):
                for b in rows[i + 1:]:
                    if (all(_trusted(row[key], index) for row in (a, b) for key in ('herb', 'dose'))
                            and align_norm(a['herb']['value']) == align_norm(b['herb']['value'])
                            and align_norm(a['processing']['value']) == align_norm(b['processing']['value'])
                            and align_norm(a.get('qualifier', '')) == align_norm(b.get('qualifier', ''))
                            and align_norm(a['dose']['value']) != align_norm(b['dose']['value'])
                            and (not a['processing']['value'] or all(_trusted(row['processing'], index) for row in (a, b)))):
                        group['has_conflict'] = True
                        group['differences'].append({'type': 'dose_conflict', 'entry_ids': [entry['entry_id']],
                                                     'rows': [deepcopy(a), deepcopy(b)]})
    # 内部核验字段不属于表 API。
    for group in groups.values():
        for entry in group['entries']:
            for row in entry['composition']:
                row.pop('_qualifier_field', None)
        for difference in group['differences']:
            for composition in difference.get('compositions', []):
                for row in composition:
                    row.pop('_qualifier_field', None)
            for row in difference.get('rows', []):
                row.pop('_qualifier_field', None)
    return list(groups.values())


def aggregate_entities(snapshot: dict, resolver: ProvenanceResolver | None = None) -> list[dict]:
    """书级或全库快照的实体词表。"""
    from graph.book_graph import aggregate_entities as implementation
    return implementation(snapshot, resolver)


def aggregate_graph(snapshot: dict, formulas=None, resolver: ProvenanceResolver | None = None) -> dict:
    """书级或全库快照的作用域图谱。"""
    from graph.book_graph import aggregate_graph as implementation
    return implementation(snapshot, formulas, resolver)


def build_book_knowledge(snapshot: dict) -> dict:
    """只从一个书籍快照编排完整载荷，不访问存储。"""
    resolver = ProvenanceResolver(snapshot)
    formulas = aggregate_formulas(snapshot, resolver)
    graph = aggregate_graph(snapshot, formulas, resolver)
    entities = aggregate_entities(snapshot, resolver)
    audits = aggregate_unresolved(snapshot, resolver)
    differences = [dict(difference, formula_name=group['name'])
                   for group in formulas for difference in group['differences']]
    conflicts = graph['stats'].get('conflicts', [])
    hints = aggregate_continuations(snapshot, resolver)
    return {
        'book': snapshot['book'].to_dict(),
        'knowledge_revision': snapshot['knowledge_revision'],
        'stats': {'page_count': len(snapshot['pages']),
                  'formula_count': sum(len(group['entries']) for group in formulas),
                  'formula_group_count': len(formulas),
                  'node_count': len(graph['nodes']), 'edge_count': len(graph['links']),
                  'entity_count': len(entities), 'unresolved_count': len(audits),
                  'cross_page_hint_count': len(hints)},
        'formulas': formulas, 'graph': graph, 'entities': entities,
        'unresolved': {'audits': audits, 'formula_differences': differences,
                       'graph_conflicts': conflicts},
        'cross_page_hints': hints,
    }
