"""书籍快照的只读出处解析和待核查聚合。

所有入口接收 store.read_knowledge_snapshot 返回的快照，不读取或修改数据库。
出处解析返回逐块列表；定位状态为 block、line、bbox 或 page。
"""
from __future__ import annotations

from copy import copy, deepcopy
import math
import re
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
        self.book_scopes = {}
        self.blocks = {}
        self.lines = {}
        for item in snapshot.get('pages', []):
            page = item['page']
            pid = page.get('page_id', '')
            self.pages[pid] = page
            if item.get("book_scope"):
                self.book_scopes[pid] = page.get("book_id")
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
            if not self.book_scopes.get(page_id) or self.book_scopes.get(source['page_id']) != self.book_scopes[page_id]:
                return []
            page_id = source['page_id']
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


def aggregate_unresolved(snapshot: dict, resolver: ProvenanceResolver | None = None,
                         curations: list[dict] | None = None) -> list[dict]:
    """按快照页序及原明细序返回审计副本，保留 evidence 并添加 evidences。"""
    resolver = resolver or ProvenanceResolver(snapshot)
    result, row_pages = [], {}
    for item in snapshot.get('pages', []):
        pid = item['page'].get('page_id', '')
        for audit in item.get('unresolved', []):
            row = deepcopy(audit)
            row.setdefault('page_id', pid)
            evidence = row.get('evidence')
            row['evidences'] = resolver.resolve(pid, evidence if evidence else row, scope='audit')
            row['target_key'] = row.get('fingerprint') or _identifier(
                pid, 'unresolved', [row.get('line_id'), row.get('relation'), row.get('tail'),
                                    row.get('evidence') or {k: row.get(k) for k in
                                    ('bbox', 'quote', 'source_hash', 'block_ref', 'block_raw_range')}])
            result.append(row)
            row_pages[id(row)] = pid
    _apply_unresolved_curations(result, snapshot, resolver,
                                prepare_curations(snapshot) if curations is None else curations, row_pages)
    return result


def _audit_evidence(row, resolver):
    """只返回能在本页原块中复核客体和位置的原审计证据。"""
    from app.schemas import align_norm
    pid, tail = row.get('page_id'), row.get('tail')
    if not isinstance(tail, str) or not align_norm(tail):
        return []
    valid = []
    for ev in row.get('evidences', []):
        if ev.get('page_id') != pid or ev.get('location_status') not in ('block', 'line'):
            continue
        matches = resolver.blocks.get((pid, ev.get('block_ref')), [])
        if len(matches) != 1:
            continue
        block = matches[0]
        box = ev.get('bbox')
        if not _box(box) or not _box(block.bbox):
            continue
        a, b = block.bbox, box
        if a[0] >= b[2] or b[0] >= a[2] or a[1] >= b[3] or b[1] >= a[3]:
            continue
        span = ev.get('block_raw_range')
        if span is not None:
            if not (isinstance(span, (list, tuple)) and len(span) == 2
                    and all(type(x) is int for x in span) and 0 <= span[0] < span[1] <= len(block.text)):
                continue
            text = block.text[span[0]:span[1]]
        else:
            text = block.text
        quote = ev.get('quote') or ''
        if (not isinstance(quote, str) or not align_norm(quote)
                or align_norm(quote) not in align_norm(text)
                or align_norm(tail) not in align_norm(quote)):
            continue
        valid.append(ev)
    return valid


def _apply_unresolved_curations(rows, snapshot, resolver, curations, row_pages):
    from extract.schema import RELATIONS
    pages = {item['page'].get('page_id'): item['page'] for item in snapshot.get('pages', [])}
    for record in curations:
        if record.get('status') != 'active' or record.get('kind') != 'unresolved_resolve':
            continue
        payload = record.get('payload')
        if not isinstance(payload, dict):
            continue
        ids = record.get('page_ids') or []
        candidates = [row for row in rows if row.get('page_id') == row_pages[id(row)]
                      and row.get('page_id') in ids
                      and pages.get(row.get('page_id'), {}).get('book_id') == record.get('book_id')]
        key = record.get('target_key')
        fingerprint = payload.get('audit_fingerprint')
        line = payload.get('line_id')
        action = payload.get('action')
        if not (key or fingerprint or line):
            continue
        matches = [row for row in candidates
                   if (not key or row['target_key'] == key)
                   and (not fingerprint or row.get('fingerprint') == fingerprint)
                   and (not line or row.get('line_id') == line)]
        if action == 'assign':
            matches = [row for row in matches if row.get('relation') and row.get('tail')
                       and payload.get('relation') == row['relation']
                       and payload.get('tail') == row['tail']]
        if len(matches) != 1:
            continue
        row = matches[0]
        if (row.get('curation_status')
                or ('relation' in payload and payload['relation'] != row.get('relation'))
                or ('tail' in payload and payload['tail'] != row.get('tail'))):
            continue
        if action == 'dismiss':
            row.update(curation_status='已忽略', curation_id=record.get('curation_id', ''))
        elif action == 'assign':
            name, typ = payload.get('subject_name'), payload.get('subject_type')
            if (not isinstance(name, str) or not name.strip() or typ not in ('方剂', '药材')
                    or (row['relation'] not in RELATIONS and row['relation'] != '炮制')
                    or (row['relation'] == '组成' and typ != '方剂')
                    or not _audit_evidence(row, resolver)):
                continue
            row.update(curation_status='已核定', curation_id=record.get('curation_id', ''),
                       subject_name=name.strip(), subject_type=typ, subject_is_curated=True)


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
    clues = [([], []) if item.get("book_scope") else _clues(item, resolver) for item in pages]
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
    unique = {}
    for hint in result:
        def location(e):
            return [e.get('block_ref'), e.get('line_id'), e.get('block_raw_range'), e.get('bbox'), e.get('quote')]
        identity = [hint['previous_page_id'], hint['next_page_id'],
                    [location(e) for e in hint['previous_evidences']],
                    [location(e) for e in hint['next_evidences']], hint['reasons']]
        hint['target_key'] = _identifier(hint['book_id'], 'continuation', identity)
        unique.setdefault(hint['target_key'], hint)
    return list(unique.values())


def _record(value):
    return value if isinstance(value, dict) else value.to_dict()


def prepare_curations(snapshot: dict) -> list[dict]:
    """复制并按快照页面状态判断核定是否仍然有效，不修改快照。"""
    pages = {item['page'].get('page_id'): item['page'] for item in snapshot.get('pages', [])
             if isinstance(item.get('page'), dict)}
    records = [deepcopy(_record(record)) for record in snapshot.get('curations', [])]
    records.sort(key=lambda r: (r.get('book_id', ''), r.get('created_at', ''), r.get('curation_id', '')))
    for record in records:
        if record.get('status') != 'active':
            continue
        ids = record.get('page_ids') or []
        hashes = record.get('source_hashes') or {}
        invalid = (not isinstance(ids, list) or not ids
                   or any(not isinstance(pid, str) or not pid.strip() for pid in ids)
                   or len(set(ids)) != len(ids) or not isinstance(hashes, dict))
        if not invalid:
            for pid in ids:
                page = pages.get(pid)
                old_hash = hashes.get(pid)
                current_hash = page.get('source_hash') if page else None
                if (not page or page.get('book_id') != record.get('book_id')
                        or not isinstance(old_hash, str) or not old_hash.strip()
                        or not isinstance(current_hash, str) or not current_hash.strip()
                        or old_hash != current_hash):
                    invalid = True
                    break
        if not invalid and record.get('kind') == 'continuation_link':
            payload = record.get('payload')
            previous = payload.get('previous_page_id') if isinstance(payload, dict) else None
            following = payload.get('next_page_id') if isinstance(payload, dict) else None
            if (not isinstance(previous, str) or not isinstance(following, str)
                    or len(ids) != 2 or previous == following or set(ids) != {previous, following}):
                invalid = True
            else:
                a, b = pages[previous].get('page_no'), pages[following].get('page_no')
                invalid = type(a) is not int or type(b) is not int or a <= 0 or b != a + 1
        if invalid:
            record['status'] = 'stale'
    return records


def _apply_formula_edits(entry, entry_id, pid, blocks, curations):
    """仅修改聚合副本；字段路径和原值必须精确匹配。"""
    for record in curations:
        if record.get('status') != 'active' or record.get('kind') != 'formula_field_edit':
            continue
        payload = record.get('payload') or {}
        if payload.get('entry_id') != entry_id or pid not in (record.get('page_ids') or []):
            continue
        path = payload.get('field')
        row = None
        if path == 'name':
            field = entry['name']
        elif isinstance(path, str) and (match := re.fullmatch(r'composition\[(0|[1-9][0-9]*)\]\.(herb|dose|processing|qualifier)', path)):
            index, key = int(match.group(1)), match.group(2)
            if index >= len(entry['composition']):
                continue
            row = entry['composition'][index]
            field = row.get('_qualifier_field') if key == 'qualifier' else row.get(key)
        else:
            continue
        value = payload.get('curated_value')
        if (not isinstance(field, dict) or 'original_value' not in payload
                or field.get('value') != payload['original_value']
                or not isinstance(value, str) or not value.strip()):
            continue
        probe = dict(field, status='人工核定', value=value)
        if not _trusted(probe, blocks):
            continue
        field.update(raw_ocr_value=field.get('raw_ocr_value', field['value']), value=value, status='人工核定',
                     curated=True, curation_id=record.get('curation_id', ''),
                     curation_note=record.get('note', ''))
        if row is not None and key == 'qualifier':
            row['qualifier'] = value
            row['qualifier_field'] = deepcopy(field)

def _identifier(page_id, kind, value):
    import hashlib
    import json
    data = json.dumps([page_id, kind, value], ensure_ascii=False, sort_keys=True, separators=(',', ':'), default=str)
    return kind + '-' + hashlib.sha256(data.encode('utf-8')).hexdigest()[:20]



def _annotate_conflict(conflict, curations, book_id, entry_ids, page_ids, identity):
    """为原冲突建立可复现的定位键，并只附加有效的人工意见。"""
    ids = list(dict.fromkeys(pid for pid in page_ids if pid))
    conflict['page_ids'] = ids
    conflict['conflict_key'] = _identifier('', 'conflict', [entry_ids, identity])
    for record in curations:
        payload = record.get('payload')
        if (record.get('status') != 'active' or record.get('kind') != 'conflict_note'
                or record.get('book_id') != book_id or not isinstance(payload, dict)):
            continue
        key = record.get('target_key') or payload.get('conflict_key')
        if key != conflict['conflict_key'] or not set(ids).issubset(set(record.get('page_ids') or [])):
            continue
        verdict = payload.get('verdict')
        preferred = payload.get('preferred_entry_id')
        if verdict not in ('coexist', 'prefer_entry') or (verdict == 'prefer_entry' and preferred not in entry_ids):
            continue
        conflict.update(curation_verdict=verdict, curation_note=record.get('note', ''),
                        curation_id=record.get('curation_id', ''),
                        preferred_entry_id=preferred if verdict == 'prefer_entry' else None)


def _conflict_row_identity(row):
    # 只使用原始出处和行来源，字段校对不改变冲突的身份。
    return [row.get('source_page_id'), row.get('source_entry_id'), row.get('source_row_index'),
            [row.get(k, {}).get('raw_ocr_value', row.get(k, {}).get('value', ''))
             for k in ('herb', 'dose', 'processing')],
            [[(e.get('page_id'), e.get('block_ref'), e.get('block_raw_range'), e.get('quote'))
              for e in row.get(k, {}).get('evidences', [])] for k in ('herb', 'dose', 'processing')],
            [(e.get('page_id'), e.get('block_ref'), e.get('block_raw_range'), e.get('quote'))
             for e in row.get('qualifier_evidences', [])]]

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
    curated = field.get('status') == '人工核定'
    if (field.get('status') not in ('已识别', '人工核定') or not field.get('value')
            or (curated and (not isinstance(field['value'], str) or not field['value'].strip()))):
        return False

    if curated:
        index = blocks if isinstance(blocks, dict) else {b.block_ref: [x for x in blocks if x.block_ref == b.block_ref] for b in blocks}
        for e in field.get('evidences', []):
            if not isinstance(e, dict) or e.get('location_status') not in ('block', 'line'):
                continue
            matches = index.get((e.get('page_id'), e.get('block_ref')), index.get(e.get('block_ref'), []))
            if len(matches) != 1:
                continue
            block = matches[0]
            if e.get('page_id') != block.page_id or not _box(block.bbox) or not _box(e.get('bbox')):
                continue
            a, b = block.bbox, e['bbox']
            if a[0] >= b[2] or b[0] >= a[2] or a[1] >= b[3] or b[1] >= a[3]:
                continue
            span = e.get('block_raw_range')
            if span is not None:
                if not (isinstance(span, (list, tuple)) and len(span) == 2
                        and all(type(x) is int for x in span) and 0 <= span[0] < span[1] <= len(block.text)):
                    continue
                text = block.text[span[0]:span[1]]
            else:
                text = block.text
            quote = e.get('quote')
            if (isinstance(quote, str) and align_norm(quote)
                    and (align_norm(quote) == align_norm(text) if span is not None
                         else align_norm(quote) in align_norm(text))):
                return True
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
        matches = index.get((e.get('page_id'), e.get('block_ref')), index.get(e.get('block_ref'), []))
        if len(matches) != 1 or e.get('location_status') not in ('block', 'line'):
            return False
        block = matches[0]
        if curated and (not _box(block.bbox) or not _box(e.get('bbox'))):
            return False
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
    if field.get('shared'):
        text = re.sub(r'^(?:(?:以上|已上|余|餘)?各|俱)\s*', '', text)
    return curated or align_norm(field['value']) == align_norm(text)


def _qualifier(row, pid, resolver):
    """保留明确行条件及其证据，兼容字符串和字段形式。"""
    value = row.get('qualifier') or row.get('condition')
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
                current = {'name': deepcopy(selected) if selected else _field({}, pid, resolver), 'composition': [],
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


def _apply_continuations(groups, hints, curations, resolver, snapshot):
    """只在聚合副本上应用明确、可定位的续方核定。"""
    entries = [e for group in groups.values() for e in group['entries']]
    original_rows = {id(row): i for entry in entries for i, row in enumerate(entry['composition'])}
    pages = {item['page'].get('page_id'): item for item in snapshot.get('pages', [])}

    def covered(ev, allowed):
        if not ev.get('block_ref') or ev.get('location_status') != 'block':
            return False
        for source in allowed:
            if source.get('block_ref') != ev['block_ref'] or source.get('location_status') != 'block':
                continue
            matches = resolver.blocks.get((source.get('page_id'), source['block_ref']), [])
            if len(matches) != 1:
                continue
            from app.schemas import align_norm
            text = matches[0].text
            outer = source.get('block_raw_range')
            if outer is not None:
                if not (isinstance(outer, (list, tuple)) and len(outer) == 2
                        and all(type(x) is int for x in outer) and 0 <= outer[0] < outer[1] <= len(text)):
                    continue
                text = text[outer[0]:outer[1]]
            quote = source.get('quote')
            if not isinstance(quote, str) or not align_norm(quote) or (
                    align_norm(quote) != align_norm(text) if outer is not None
                    else align_norm(quote) not in align_norm(text)):
                continue
            span, outer = ev.get('block_raw_range'), source.get('block_raw_range')
            if outer is None and (not ev.get('quote') or
                                  align_norm(ev['quote']) not in align_norm(quote)):
                continue
            if outer is None or (isinstance(span, (list, tuple)) and len(span) == 2
                                 and isinstance(outer, (list, tuple)) and len(outer) == 2
                                 and outer[0] <= span[0] < span[1] <= outer[1]):
                return True
        return False

    def row_evidence(row):
        return ([ev for k in ('herb', 'dose', 'processing')
                 for ev in row.get(k, {}).get('evidences', []) if ev.get('scope') == 'field']
                + row.get('qualifier_evidences', []))

    def fallback_entry(pid, name, composition, identity, raw_record, evidence):
        page = pages[pid]['page']
        entry_id = _identifier(pid, 'entry', identity)
        return {'entry_id': entry_id, 'page_id': pid, 'page_no': page.get('page_no'),
                'is_demo': bool(page.get('is_demo')), 'name': name, 'composition': composition,
                'status': name.get('status', ''), 'scope': 'field', 'evidences': evidence,
                'facts': [], 'raw_records': [raw_record]}

    def normalized_blocks(item):
        blocks = []
        for block in item.get('blocks', []):
            if isinstance(block, Block) and (not block.text_norm or block.text_norm == block.text):
                block = copy(block)
                block.text_norm = normalize_text(block.text)
            blocks.append(block)
        return blocks

    for hint in hints:
        prev, nxt = hint['previous_page_id'], hint['next_page_id']
        previous_blocks = {ref: matches for (pid, ref), matches in resolver.blocks.items() if pid == prev}
        targets = [e for e in entries if e['page_id'] == prev and _trusted(e['name'], previous_blocks)]
        # 上页末方优先；方名本身须有原图块出处，不要求方名落在页尾提示的最短引文中。
        def position(e):
            positions = []
            for ev in e['name'].get('evidences', []):
                matches = resolver.blocks.get((prev, ev.get('block_ref')), [])
                if len(matches) == 1:
                    span = ev.get('block_raw_range')
                    positions.append((matches[0].reading_order, span[0] if span else 0))
            return max(positions, default=(-1, -1))
        targets.sort(key=position, reverse=True)
        from extract.formula_segments import extract_entry_scopes
        from extract.formula_rows import extract_formula_rows
        from app.schemas import align_norm
        if prev in pages:
            scopes = extract_entry_scopes(normalized_blocks(pages[prev]))['entries']
            if scopes:
                def title_position(title):
                    evidence = resolver.resolve(prev, title)
                    return position({'name': {'evidences': evidence}})
                title = max(scopes, key=title_position)
                name = _field({'value': title.get('text', ''), 'status': '已识别', 'source': title}, prev, resolver)
                refs = {e.get('block_ref') for e in name['evidences']}
                if (_trusted(name, previous_blocks) and not any(
                        refs.intersection(ev.get('block_ref') for ev in e['name']['evidences'])
                        for e in targets)):
                    target = fallback_entry(prev, name, [], ['continuation-target', title],
                                            {'source_type': '续方候选', 'title': deepcopy(title)},
                                            deepcopy(name['evidences']))
                    _apply_formula_edits(target, target['entry_id'], prev, previous_blocks, curations)
                    target['status'] = target['name'].get('status', '')
                    targets.append(target)
                    targets.sort(key=position, reverse=True)
        blocks = {ref: matches for (pid, ref), matches in resolver.blocks.items() if pid == nxt}

        def core_match(entry):
            return any(_trusted(row.get('herb', {}), blocks) and any(
                covered(ev, hint['next_evidences']) for ev in row['herb'].get('evidences', [])
                if ev.get('scope') == 'field') for row in entry['composition'])

        sources = [e for e in entries if e['page_id'] == nxt
                   and (not e['name'].get('value') or e['name'].get('status') == '无名方')
                   and core_match(e)]
        if not sources and nxt in pages:
            item = pages[nxt]
            for clue in (item.get('formula_extraction') or {}).get('continuation_hints') or []:
                passage = clue.get('passage')
                if ('页首' not in clue.get('reason', '') or not isinstance(passage, dict)
                        or resolver.resolve(nxt, passage, scope='continuation') != hint['next_evidences']):
                    continue
                candidate = {'page_id': nxt, 'name_status': '无名方', 'name': None,
                             'start_cue': deepcopy(passage), 'start_kind': '页首续文',
                             'composition': deepcopy(passage), 'passage': deepcopy(passage),
                             'continuation': '可能续页', 'end_reason': '待核续文'}
                try:
                    formulas = extract_formula_rows(normalized_blocks(item), [candidate])['formulas']
                except (ValueError, KeyError, TypeError):
                    continue
                for formula in formulas:
                    name = _field(formula.get('name_field'), nxt, resolver)
                    rows = [{key: _field(row.get(key), nxt, resolver)
                             for key in ('herb', 'dose', 'processing')} for row in formula['rows']]
                    evidence = resolver.resolve(nxt, formula.get('context'), scope='context')
                    evidence += list(name['evidences']) + [ev for row in rows for ev in row_evidence(row)]
                    source = fallback_entry(nxt, name, rows, ['continuation-source', passage],
                                            {'source_type': '续方候选', 'formula': deepcopy(formula)}, evidence)
                    _apply_formula_edits(source, source['entry_id'], nxt, blocks, curations)
                    source['status'] = source['name'].get('status', '')
                    if core_match(source):
                        sources.append(source)
                        original_rows.update({id(row): i for i, row in enumerate(rows)})
        hint['target_entries'] = deepcopy(targets)
        hint['source_candidates'] = deepcopy(sources)
        pair_count = sum(h['previous_page_id'] == prev and h['next_page_id'] == nxt for h in hints)
        for record in curations:
            payload = record.get('payload') or {}
            if not isinstance(payload, dict):
                continue
            if (record.get('status') != 'active' or record.get('kind') != 'continuation_link'
                    or record.get('book_id') != hint['book_id']
                    or payload.get('previous_page_id') != prev or payload.get('next_page_id') != nxt
                    or set(record.get('page_ids') or []) != {prev, nxt}):
                continue
            key = record.get('target_key') or payload.get('target_key') or payload.get('hint_id')
            if key != hint['target_key'] and not (not key and pair_count == 1):
                continue
            if payload.get('action') == 'dismiss':
                hint.update(status='已忽略', curation_id=record.get('curation_id', ''))
                break
            if payload.get('action') != 'confirm':
                continue
            target = next((e for e in targets if e['entry_id'] == payload.get('target_entry_id')), None)
            if target is None:
                continue
            source_id, refs = payload.get('source_entry_id'), payload.get('block_refs')
            has_refs = refs is not None
            if has_refs and not (isinstance(refs, list) and refs and
                                 all(isinstance(ref, str) and ref for ref in refs) and len(set(refs)) == len(refs)):
                continue
            if source_id:
                selected = [e for e in sources if e['entry_id'] == source_id]
            elif has_refs:
                selected = [e for e in sources if any(ev.get('block_ref') in refs
                            for row in e['composition'] for ev in row_evidence(row))]
            else:
                continue
            if len(selected) != 1:
                continue
            source = selected[0]
            chosen = [(i, row) for i, row in enumerate(source['composition']) if not has_refs or
                      (row_evidence(row) and all(covered(ev, hint['next_evidences'])
                       and ev.get('block_ref') in refs for ev in row_evidence(row)))]
            if not chosen or (has_refs and set(refs) != {ev.get('block_ref') for _, row in chosen for ev in row_evidence(row)}):
                continue
            if target not in entries:
                group = groups.setdefault(('name', align_norm(target['name']['value'])),
                    {'name': target['name']['value'], 'aliases': [target['name']['value']],
                     'has_conflict': False, 'differences': [], 'entries': []})
                group['entries'].append(target)
                entries.append(target)
            for i, row in chosen:
                added = deepcopy(row)
                added.update(source_page_id=nxt, source_entry_id=source['entry_id'], source_row_index=original_rows[id(row)],
                             continuation_curation_id=record.get('curation_id', ''))
                target['composition'].append(added)
                target['evidences'].extend(deepcopy(row_evidence(row)))
            target.setdefault('merged_from_pages', [])
            if nxt not in target['merged_from_pages']:
                target['merged_from_pages'].append(nxt)
            target.update(curated=True, curation_id=record.get('curation_id', ''))
            selected_indices = {i for i, _ in chosen}
            source['composition'] = [row for i, row in enumerate(source['composition']) if i not in selected_indices]
            if source['composition']:
                if source not in entries:
                    groups[('unnamed', nxt, source['entry_id'])] = {
                        'name': '', 'aliases': [], 'has_conflict': False,
                        'differences': [], 'entries': [source]}
                    entries.append(source)
                moved = [ev for _, row in chosen for ev in row_evidence(row)]
                retained = [ev for row in source['composition'] for ev in row_evidence(row)]
                source['evidences'] = [ev for ev in source['evidences'] if ev not in moved or ev in retained]
            if not source['composition']:
                target['facts'].extend(dict(deepcopy(fact), continuation_curation_id=record.get('curation_id', ''))
                                       for fact in source.get('facts', [])
                                       if fact.get('evidences') and all(covered(ev, hint['next_evidences'])
                                                                          for ev in fact['evidences']))
                target['evidences'].extend(deepcopy(ev) for ev in source.get('evidences', [])
                                           if covered(ev, hint['next_evidences']))
                for group in groups.values():
                    if source in group['entries']:
                        group['entries'].remove(source)
                        break
                if source in entries:
                    entries.remove(source)
            hint.update(status='已核准', curation_id=record.get('curation_id', ''))
            break


def _book_entry_facts(entry, original_name, facts, resolver):
    """整书方题按出现位置确认。主治等客体可能跨列、跨半叶。"""
    from app.schemas import align_norm
    pid = entry['page_id']
    title = [(e['page_id'], e['block_ref'], e.get('block_raw_range'))
             for e in entry['name']['evidences'] if e.get('scope') == 'field']
    bounds = {(s.get('page_id'), s.get('block_ref')): s['block_raw_range']
              for s in (entry.get('entry_source') or {}).get('sources', []) if s.get('block_raw_range')}

    def verified(value, proof):
        parts = resolver.resolve(pid, proof, scope='field')
        if not proof or len(parts) != len(proof):
            return []
        for part in parts:
            left, right = part.get('start'), part.get('end')
            if type(left) is not int or type(right) is not int:
                return []
            key = (part['page_id'], part['block_ref'])
            if bounds and (key not in bounds or left < bounds[key][0] or right > bounds[key][1]):
                return []
            part['block_raw_range'] = [left, right]
        field = dict(value=value, status='已识别', source=parts, evidences=parts)
        return parts if _trusted(field, resolver.blocks) else []

    for fact in facts:
        if align_norm(fact.get('head')) != align_norm(original_name):
            continue
        subject = verified(original_name, fact.get('subject_evidence'))
        if not subject or [(s['page_id'], s['block_ref'], s['block_raw_range']) for s in subject] != title:
            continue
        ev = verified(fact.get('tail'), fact.get('relation_evidence'))
        qualifier = fact.get('qualifier', '')
        condition = verified(qualifier, fact.get('condition_evidence')) if qualifier else []
        if ev and (not qualifier or condition):
            yield dict(relation=fact['relation'], value=fact['tail'], qualifier=qualifier, evidences=ev,
                       subject_evidences=subject, condition_evidences=condition, raw_record=deepcopy(fact))


def aggregate_formulas(snapshot: dict, resolver: ProvenanceResolver | None = None, curations: list[dict] | None = None, hints: list[dict] | None = None) -> list[dict]:
    """汇总范围快照中的原书表与正文方条，保留独立配伍及可核验来源。"""
    from app.schemas import align_norm
    from extract.formula_tables import printed_tables_payload, _same_as_printed
    resolver = resolver or ProvenanceResolver(snapshot)
    if curations is None:
        curations = prepare_curations(snapshot)
    # 整书快照按关系来源页存放三元组，按方题来源页存放方条。
    book_facts = {}
    for item in snapshot.get('pages', []):
        if item.get('book_scope'):
            for obj in item.get('triples', []):
                fact = _record(obj)
                if fact.get('entry_id') and fact.get('relation') in ('主治', '功效', '禁忌'):
                    key = (item['page'].get('book_id'), fact['entry_id'])
                    book_facts.setdefault(key, []).append(fact)
    groups = {}
    page_indexes = {}
    for item in snapshot.get('pages', []):
        page = item['page']
        if ('extracted_content_version' in page and page.get('extracted_content_version') is None
                and item.get('formula_extraction') is None):
            continue
        pid = page.get('page_id', '')
        blocks = item.get('blocks', [])
        block_index = {}
        for block in blocks:
            if block.page_id == pid:
                block_index.setdefault(block.block_ref, []).append(block)
        page_indexes[pid] = resolver.blocks if item.get("book_scope") else block_index
        tables = printed_tables_payload(page, blocks)['tables']
        entries = _printed_entries(item, tables, resolver)
        extraction = item.get('formula_extraction') or {}
        for index, formula in enumerate(extraction.get('formulas') or []):
            # 整书规则已独立确认方题。可回查的条目不依赖药味解析成功。
            named = (item.get('book_scope') and formula.get('entry_status') == '已确认'
                     and formula.get('entry_id'))
            title = _field(formula.get('name_field'), pid, resolver)
            if not formula.get('rows') and not (named and _trusted(title, resolver.blocks)):
                continue
            entry = {'name': title,
                     'composition': [{key: _field(row.get(key), pid, resolver)
                                      for key in ('herb', 'dose', 'processing')}
                                     for row in formula.get('rows') or []],
                     'raw_records': [{'source_type': '正文抽取', 'formula': deepcopy(formula)}],
                     '_identity': ['text', index, formula.get('start_cue'), formula.get('composition')],
                     'evidences': resolver.resolve(pid, formula.get('context') or formula.get('composition'), scope='context')}
            if named:
                entry.update({k: deepcopy(formula[k]) for k in
                              ('entry_id', 'entry_status', 'entry_source', 'parse_status', 'semantic_regions')
                              if k in formula})
            for row, original in zip(entry['composition'], formula.get('rows') or []):
                if item.get("book_scope"):
                    row.update(source_page_id=original.get("source_page_id", pid),
                               source_page_no=original.get("source_page_no"), role=original.get("role", "base"),
                               occurrence_id=original.get("occurrence_id", ""))
                qualifier, evidence, field = _qualifier(original, pid, resolver)
                if qualifier:
                    row['qualifier'] = qualifier
                    row['qualifier_evidences'] = evidence
                    row['_qualifier_field'] = field
                    if named:
                        # 图谱也需核验条件的原始状态，不能将待核条件默认成已确认。
                        row['qualifier_field'] = field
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
            entry_id = entry.get('entry_id') or _identifier(pid, 'entry', identity)
            name = entry['name']
            original_name = name['value']
            _apply_formula_edits(entry, entry_id, pid, blocks, curations)
            trusted = _trusted(name, resolver.blocks if item.get("book_scope") else blocks)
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
            if item.get('book_scope') and entry.get('entry_status') == '已确认':
                if trusted:
                    facts = book_facts.get((page.get('book_id'), entry_id), ())
                    entry['facts'] = list(_book_entry_facts(entry, original_name, facts, resolver))
                continue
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
                        and align_norm(entity.get('name')) == align_norm(original_name)
                        and refs.intersection(e.get('block_ref') for e in ev)):
                    anchors.add(entity['entry_id'])
            for obj in item.get('triples', []):
                fact = _record(obj)
                if (fact.get('relation') not in ('主治', '功效', '禁忌') or not fact.get('entry_id')
                        or fact['entry_id'] not in anchors or align_norm(fact.get('head')) != align_norm(original_name)):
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
    hints = hints if hints is not None else aggregate_continuations(snapshot, resolver)
    _apply_continuations(groups, hints, curations, resolver, snapshot)

    def signature(entry):
        index = page_indexes[entry['page_id']]
        result = []
        for row in entry['composition']:
            index = page_indexes.get(row.get('source_page_id', entry['page_id']), index)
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
                for j, b in enumerate(rows[i + 1:], i + 1):
                    if (all(_trusted(row[key], page_indexes.get(row.get('source_page_id', entry['page_id']), {})) for row in (a, b) for key in ('herb', 'dose'))
                            and align_norm(a['herb']['value']) == align_norm(b['herb']['value'])
                            and align_norm(a['processing']['value']) == align_norm(b['processing']['value'])
                            and align_norm(a.get('qualifier', '')) == align_norm(b.get('qualifier', ''))
                            and all(not row.get('qualifier') or _trusted(row.get('_qualifier_field') or {},
                                    page_indexes.get(row.get('source_page_id', entry['page_id']), {})) for row in (a, b))
                            and align_norm(a['dose']['value']) != align_norm(b['dose']['value'])
                            and (not a['processing']['value'] or all(_trusted(row['processing'], page_indexes.get(row.get('source_page_id', entry['page_id']), {})) for row in (a, b)))):
                        group['has_conflict'] = True
                        group['differences'].append({'type': 'dose_conflict', 'entry_ids': [entry['entry_id']],
                                                     'rows': [deepcopy(a), deepcopy(b)], '_row_indices': [i, j]})
    for group in groups.values():
        entry_map = {entry['entry_id']: entry for entry in group['entries']}
        for difference in group['differences']:
            involved = [entry_map[eid] for eid in difference['entry_ids']]
            rows = difference.get('rows') or [row for composition in difference.get('compositions', []) for row in composition]
            page_ids = [entry['page_id'] for entry in involved]
            page_ids += [ev.get('page_id') for entry in involved for ev in entry.get('name', {}).get('evidences', [])]
            page_ids += [row.get('source_page_id') for row in rows]
            page_ids += [ev.get('page_id') for row in rows for k in ('herb', 'dose', 'processing')
                         for ev in row.get(k, {}).get('evidences', [])]
            page_ids += [ev.get('page_id') for row in rows for ev in row.get('qualifier_evidences', [])]
            book_id = next((item['page'].get('book_id') for item in snapshot.get('pages', [])
                            if item['page'].get('page_id') == involved[0]['page_id']), None)
            _annotate_conflict(difference, curations, book_id, difference['entry_ids'], page_ids,
                               [difference['type'], difference.pop('_row_indices', None),
                                [_conflict_row_identity(row) for row in rows]])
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
    return [group for group in groups.values() if group['entries']]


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
    curations = prepare_curations(snapshot)
    hints = aggregate_continuations(snapshot, resolver)
    formulas = aggregate_formulas(snapshot, resolver, curations, hints)
    page_statuses = []
    for item in snapshot['pages']:
        page = item.get('page') or {}
        version = int(page.get('content_version') or 1)
        extracted = page.get('extracted_content_version')
        if 'extracted_content_version' not in page and (item.get('formula_extraction') or item.get('entities') or item.get('triples')):
            extracted = version
        state = ('not_generated' if extracted is None else
                 'content_stale' if int(extracted) != version else
                 'dependency_stale' if page.get('needs_recompute') else 'up_to_date')
        page_statuses.append(dict(page_id=page.get('page_id'), page_no=page.get('page_no'),
                                  content_version=version, extracted_content_version=extracted,
                                  needs_recompute=bool(page.get('needs_recompute')),
                                  recompute_reason=page.get('recompute_reason') or '', extraction_state=state))
    statuses = {p['page_id']: p for p in page_statuses}
    for group in formulas:
        for entry in group['entries']:
            status = statuses.get(entry.get('page_id'), {})
            entry.update({k: status.get(k) for k in ('content_version', 'extracted_content_version', 'extraction_state')})
            entry['is_stale'] = status.get('extraction_state') in ('content_stale', 'dependency_stale')
    graph = aggregate_graph(snapshot, formulas, resolver)
    entities = aggregate_entities(snapshot, resolver)
    audits = aggregate_unresolved(snapshot, resolver, curations)
    differences = [dict(difference, formula_name=group['name'])
                   for group in formulas for difference in group['differences']]
    conflicts = graph['stats'].get('conflicts', [])
    return {
        'book': snapshot['book'].to_dict(),
        **({'book_generation': snapshot['book_generation']} if snapshot.get('book_generation') else {}),
        'knowledge_revision': snapshot['knowledge_revision'],
        'page_statuses': page_statuses,
        'stats': {'page_count': len(snapshot['pages']),
                  'pending_generate_count': sum(p['extraction_state'] == 'not_generated' for p in page_statuses),
                  'pending_update_count': sum(p['extraction_state'] in ('content_stale', 'dependency_stale') for p in page_statuses),
                  'up_to_date_count': sum(p['extraction_state'] == 'up_to_date' for p in page_statuses),
                  'formula_count': sum(len(group['entries']) for group in formulas),
                  'formula_group_count': len(formulas),
                  'node_count': len(graph['nodes']), 'edge_count': len(graph['links']),
                  'entity_count': len(entities), 'unresolved_count': len(audits),
                  'cross_page_hint_count': len(hints),
                  'curated_count': sum(r.get('status') == 'active' for r in curations),
                  'stale_curation_count': sum(r.get('status') == 'stale' for r in curations),
                  'pending_review_count': sum(not a.get('curation_status') for a in audits) + sum(
                      not isinstance(h, dict) or h.get('status') in (None, '', '待核') for h in hints)},
        'curations': curations,
        'formulas': formulas, 'graph': graph, 'entities': entities,
        'unresolved': {'audits': audits, 'formula_differences': differences,
                       'graph_conflicts': conflicts},
        'cross_page_hints': hints,
    }
