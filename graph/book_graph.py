"""基于一次知识快照生成词表和保留方条边界的图谱，不访问数据库。"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy

from app.schemas import align_norm
from ocr.normalize import find_normalized_spans
from graph.book_aggregate import (ProvenanceResolver, aggregate_formulas, aggregate_unresolved,
                                  _audit_evidence, _identifier, _record, _trusted, prepare_curations,
                                  _annotate_conflict, _conflict_row_identity)


def _source(record):
    return record.get('evidence') or {'block_ref': record.get('block_ref', ''),
                                      'line_id': record.get('line_id', ''),
                                      'bbox': record.get('bbox'),
                                      'block_raw_range': record.get('block_raw_range'), 'quote': record.get('quote', ''),
                                      'source_hash': record.get('source_hash', ''),
                                      'is_demo': record.get('is_demo')}


def _surface(name, evidences, resolver, pid):
    """仅从可定位的原始 block 中取等价字形，忽略抽取器生成的 quote。"""
    for ev in evidences:
        matches = resolver.blocks.get((pid, ev.get('block_ref')), [])
        if len(matches) != 1:
            continue
        text = matches[0].text
        span = ev.get('block_raw_range')
        if (isinstance(span, (list, tuple)) and len(span) == 2
                and all(type(x) is int for x in span) and 0 <= span[0] < span[1] <= len(text)):
            text = text[span[0]:span[1]]
        for raw, _, _ in find_normalized_spans(text, name):
            if align_norm(raw) == align_norm(name):
                return raw
    return name


def aggregate_entities(snapshot: dict, resolver: ProvenanceResolver | None = None) -> list[dict]:
    """非剂量实体按类型和 align_norm 合并；weight 按实体记录计数。"""
    resolver = resolver or ProvenanceResolver(snapshot)
    groups = {}
    for item in snapshot.get('pages', []):
        page = item['page']
        pid = page.get('page_id', '')
        for obj in item.get('entities', []):
            rec = _record(obj)
            name, typ = rec.get('name', ''), rec.get('type', '')
            if not name or (typ == '剂量' and not item.get("book_scope")):
                continue
            key = (typ, align_norm(name))
            ev = resolver.resolve(pid, _source(rec), scope='entity')
            for evidence in ev:
                evidence['record_is_demo'] = rec.get('is_demo')
            raw = _surface(name, ev, resolver, pid)
            group = groups.setdefault(key, {'type': typ, 'norm': key[1], 'aliases': [],
                'weight': 0, 'page_ids': [], 'page_nos': [], 'evidences': [], 'records': [], '_counts': Counter()})
            group['_counts'][raw] += 1
            for alias in (raw, name):
                if alias and alias not in group['aliases']:
                    group['aliases'].append(alias)
            group['weight'] += 1
            if pid not in group['page_ids']:
                group['page_ids'].append(pid)
            if page.get('page_no') not in group['page_nos']:
                group['page_nos'].append(page.get('page_no'))
            group['evidences'].extend(ev)
            group['records'].append(deepcopy(rec))
    for group in groups.values():
        counts = group.pop('_counts')
        group['name'] = min(counts, key=lambda s: (-counts[s], s))
    return list(groups.values())


def aggregate_graph(snapshot: dict, formulas=None, resolver: ProvenanceResolver | None = None) -> dict:
    """返回 nodes、links、stats、is_demo 和 page_ids；作用域不跨页或方条。"""
    resolver = resolver or ProvenanceResolver(snapshot)
    formulas = aggregate_formulas(snapshot, resolver) if formulas is None else formulas
    entities = aggregate_entities(snapshot, resolver)
    pages = {item['page'].get('page_id', ''): item for item in snapshot.get('pages', [])}
    nodes, links, conflicts = {}, {}, []
    triple_doses = {}
    book_entries = set()

    def node(name, typ, scope):
        key = (typ, align_norm(name), scope if typ == '剂量' else 'vocabulary')
        ident = _identifier('', 'node', key)
        if key not in nodes:
            nodes[key] = {'id': ident, 'label': name, 'type': typ, 'value': 0,
                          'weight': 0, 'scope': key[2], 'page_ids': [], 'page_nos': [], 'evidences': []}
        return nodes[key]

    def add(head, ht, tail, tt, relation, qualifier, scope, pid, evidence, record, entry_id='', processing='',
            fields=(), head_fields=(), tail_fields=()):
        a, b = node(head, ht, scope), node(tail, tt, scope)
        key = (a['id'], b['id'], relation, align_norm(qualifier), scope, align_norm(processing))
        link = links.setdefault(key, {'source': a['id'], 'target': b['id'], 'relation': relation,
            'qualifier': qualifier, 'processing': processing, 'entry_id': entry_id, 'scope': scope, 'weight': 0,
            'page_ids': [], 'page_nos': [], 'evidences': [], 'records': [], 'evidence_refs': []})
        link['weight'] += 1
        if record.get('curated'):
            link['curated'] = True
            ids = link.setdefault('curation_ids', [])
            if record.get('curation_id') and record['curation_id'] not in ids:
                ids.append(record['curation_id'])
            for n in (a, b):
                n['curated'] = True
                node_ids = n.setdefault('curation_ids', [])
                if record.get('curation_id') and record['curation_id'] not in node_ids:
                    node_ids.append(record['curation_id'])
        def mark(target, sources, include_raw=False):
            for field in sources:
                if not isinstance(field, dict) or not field.get('curated'):
                    continue
                target['curated'] = True
                ids = target.setdefault('curation_ids', [])
                cid = field.get('curation_id')
                if cid and cid not in ids:
                    ids.append(cid)
                raw = field.get('raw_ocr_value')
                if include_raw and isinstance(raw, str) and raw:
                    values = target.setdefault('raw_ocr_values', [])
                    if raw not in values:
                        values.append(raw)
        continuation_id = record.get('continuation_curation_id')
        continuation = {'curated': True, 'curation_id': continuation_id} if continuation_id else {}
        mark(link, (*fields, continuation), True)
        mark(a, (*head_fields, continuation), True)
        mark(b, (*tail_fields, continuation), True)
        for ev in evidence:
            if ev not in link['evidences']:
                link['evidences'].append(deepcopy(ev))
        link['records'].append(deepcopy(record))
        provenance_pages = list(dict.fromkeys([pid] + [e.get('page_id') for e in evidence if e.get('page_id') in pages]))
        for source_pid in provenance_pages:
            if source_pid not in link['page_ids']:
                link['page_ids'].append(source_pid)
            page_no = pages[source_pid]['page'].get('page_no')
            if page_no is not None and page_no not in link['page_nos']:
                link['page_nos'].append(page_no)
        for ev in evidence:
            ref = ev.get('block_ref')
            if ref and ref not in link['evidence_refs']:
                link['evidence_refs'].append(ref)
        for n in (a, b):
            n['weight'] += 1
            n['value'] = n['weight']
            for ev in evidence:
                if ev not in n['evidences']:
                    n['evidences'].append(deepcopy(ev))
            for source_pid in provenance_pages:
                if source_pid not in n['page_ids']:
                    n['page_ids'].append(source_pid)
                page_no = pages[source_pid]['page'].get('page_no')
                if page_no is not None and page_no not in n['page_nos']:
                    n['page_nos'].append(page_no)

    # 词表节点也包括没有关系的实体。
    for entity in entities:
        n = node(entity['name'], entity['type'], 'vocabulary')
        n.update(label=entity['name'], value=entity['weight'], weight=entity['weight'],
                 aliases=entity['aliases'], page_ids=entity['page_ids'], page_nos=entity['page_nos'],
                 evidences=deepcopy(entity['evidences']))

    for group in formulas:
        for entry in group.get('entries', []):
            pid, eid = entry.get('page_id', ''), entry.get('entry_id', '')
            item = pages.get(pid)
            if not item or not eid:
                continue
            blocks = [b for b in item.get('blocks', []) if b.page_id == pid]
            scope = _identifier(pid, 'formula', [item['page'].get('book_id'), eid])
            if item.get("book_scope"):
                blocks = resolver.blocks
            scoped = item.get('book_scope') and entry.get('entry_status') == '已确认'
            if scoped:
                book_entries.add((item['page'].get('book_id'), eid))
            name = entry.get('name', {})
            if not _trusted(name, blocks):
                continue
            doses = {}
            for row in entry.get('composition', []):
                row_pid = row.get('source_page_id', pid)
                row_item = pages.get(row_pid)
                if not row_item:
                    continue
                blocks = resolver.blocks if item.get("book_scope") else [b for b in row_item.get('blocks', []) if b.page_id == row_pid]
                herb, dose, processing = (row.get(k, {}) for k in ('herb', 'dose', 'processing'))
                if not _trusted(herb, blocks):
                    continue
                qualifier = row.get('qualifier', '')
                qev = row.get('qualifier_evidences', [])
                qfield = row.get('qualifier_field') or dict(value=qualifier, status='已识别',
                                                           source={'sources': qev}, evidences=qev)
                if scoped and qualifier and not _trusted(qfield, blocks):
                    continue
                ev = name.get('evidences', []) + herb.get('evidences', []) + qev
                add(name['value'], '方剂', herb['value'], '药材', '组成', qualifier, scope, row_pid, ev, row, eid,
                    processing.get('value', '') if _trusted(processing, blocks) else '',
                    fields=(name, herb, processing, row.get('qualifier_field', {})), head_fields=(name,), tail_fields=(herb,))
                if processing.get('value') and _trusted(processing, blocks):
                    add(herb['value'], '药材', processing['value'], '炮制', '炮制', qualifier, scope,
                        row_pid, herb.get('evidences', []) + processing.get('evidences', []) + qev, row, eid,
                        fields=(herb, processing, row.get('qualifier_field', {})), head_fields=(herb,), tail_fields=(processing,))
                if dose.get('value') and _trusted(dose, blocks):
                    add(herb['value'], '药材', dose['value'], '剂量', '剂量', qualifier, scope,
                        row_pid, herb.get('evidences', []) + dose.get('evidences', []) + qev, row, eid,
                        processing.get('value', '') if _trusted(processing, blocks) else '',
                        fields=(herb, dose, processing, row.get('qualifier_field', {})), head_fields=(herb,), tail_fields=(dose,))
                    # 有条件或炮制时，也必须有可核验的直接字段证据。
                    if ((not qualifier or _trusted(qfield, blocks)) and
                            (not processing.get('value') or _trusted(processing, blocks))):
                        key = (align_norm(herb['value']), align_norm(processing.get('value', '')), align_norm(qualifier))
                        doses.setdefault(key, []).append(row)
            for fact in entry.get('facts', []):
                evidence = fact.get('evidences', [])
                fact_pid = next((e.get('page_id') for e in evidence if e.get('page_id') in pages), pid)
                if evidence and (scoped or fact_pid != pid or name.get('curated')):
                    add(name['value'], '方剂', fact['value'], fact['relation'], fact['relation'],
                        fact.get('qualifier', ''), scope, fact_pid,
                        name.get('evidences', []) + fact.get('subject_evidences', []) + evidence + fact.get('condition_evidences', []),
                        fact.get('raw_record', fact) if scoped else fact, eid,
                        fields=(name,), head_fields=(name,))
            for (herb, processing, qualifier), rows in doses.items():
                if len({align_norm(r['dose']['value']) for r in rows}) > 1:
                    conflicts.append({'type': 'dose_conflict', 'entry_id': eid, 'page_id': pid,
                        'head': herb, 'relation': '剂量', 'qualifier': qualifier, 'processing': processing,
                        'tails': ' / '.join(sorted({r['dose']['value'] for r in rows})),
                        'rows': deepcopy(rows), 'evidences': [deepcopy(e) for r in rows
                            for k in ('herb', 'dose', 'processing') for e in r.get(k, {}).get('evidences', [])]
                            + [deepcopy(e) for r in rows for e in r.get('qualifier_evidences', [])]})

    for pid, item in pages.items():
        for index, obj in enumerate(item.get('triples', [])):
            rec = _record(obj)
            head, tail, relation = (rec.get(k, '') for k in ('head', 'tail', 'relation'))
            if not head or not tail or not relation:
                continue
            eid = rec.get('entry_id', '')
            if item.get('book_scope') and eid and (
                    relation in ('组成', '剂量') or
                    (relation in ('主治', '功效', '禁忌') and (item['page'].get('book_id'), eid) in book_entries)):
                # 整书已按方题和逐段证据生成，不能从客体所在页再次生成另一条边。
                continue
            ev = []
            for field in ('subject_evidence', 'relation_evidence', 'condition_evidence'):
                ev.extend(resolver.resolve(pid, rec.get(field), scope=field))
            if not ev:
                ev = resolver.resolve(pid, [{'block_ref': r} for r in rec.get('evidence_refs', [])], scope='relation_evidence')
            if not ev:
                ev = resolver.resolve(pid, {'line_id': rec.get('line_id', ''), 'bbox': rec.get('bbox'),
                                            'quote': rec.get('quote', ''), 'source_hash': rec.get('source_hash', ''),
                                            'is_demo': rec.get('is_demo')}, scope='relation_evidence')
            for evidence in ev:
                evidence['record_is_demo'] = rec.get('is_demo')
                if evidence.get('location_status') == 'page':
                    if not evidence.get('quote') and rec.get('quote'):
                        evidence['quote'] = rec['quote']
                    if rec.get('source_hash'):
                        evidence['source_hash'] = rec['source_hash']
            # 老记录只有完全相同的原文范围才能合并，缺范围时逐条隔离。
            ranges = [(e.get('block_ref'), e.get('block_raw_range')) for e in ev if e.get('block_ref') and e.get('block_raw_range')]
            identity = ['entry', eid] if eid else (['ranges', ranges] if ranges else ['record', index])
            scope = _identifier(pid, 'triple', [item['page'].get('book_id'), identity])
            # 没有精确片段时保留所属原始块的完整范围，不能用它推断方条身份。
            for evidence in ev:
                blocks = resolver.blocks.get((pid, evidence.get('block_ref')), [])
                if len(blocks) == 1 and not evidence.get('block_raw_range'):
                    evidence['source_block_raw_range'] = [0, len(blocks[0].text)]
            # 关系本身提供可靠端点类型；其余类型仅在本页无歧义时采用。
            def typ(value, role):
                fixed = {'组成': ('方剂', '药材'), '剂量': ('药材', '剂量'),
                         '炮制': ('药材', '炮制')}.get(relation)
                if fixed:
                    return fixed[role]
                if role == 1 and relation in ('主治', '功效', '性味', '归经', '禁忌'):
                    return relation
                matches = { _record(e).get('type') for e in item.get('entities', [])
                           if align_norm(_record(e).get('name', '')) == align_norm(value)
                           and _record(e).get('type') }
                return next(iter(matches)) if len(matches) == 1 else '实体'
            add(head, typ(head, 0), tail, typ(tail, 1), relation,
                rec.get('qualifier', ''), scope, pid, ev, rec, eid)
            if relation == '剂量' and eid:
                triple_doses.setdefault((pid, eid, align_norm(head), align_norm(rec.get('qualifier', ''))), []).append((rec, ev))

    # 人工只确定主体；关系、客体和证据均取自原审计行。
    for audit in aggregate_unresolved(snapshot, resolver):
        if audit.get('curation_status') != '已核定':
            continue
        pid = audit['page_id']
        evidence = _audit_evidence(audit, resolver)
        if not evidence or pid not in pages:
            continue
        relation = audit['relation']
        tail_type = {'组成': '药材', '剂量': '剂量', '炮制': '炮制',
                     '别名': '药材', '见于': '出处页'}.get(relation, relation)
        scope = _identifier(pid, 'curated_unresolved', audit['target_key'])
        record = deepcopy(audit)
        record.update(curated=True, subject_is_curated=True)
        add(audit['subject_name'], audit['subject_type'], audit['tail'], tail_type,
            relation, '', scope, pid, evidence, record)

    # 仅比较明确同页同方条、且药味、剂量及条件均有原文支持的三元组。
    def supported(value, evidences, pid):
        if not value:
            return False
        for evidence in evidences:
            matches = resolver.blocks.get((pid, evidence.get('block_ref')), [])
            if len(matches) != 1 or evidence.get('location_status') not in ('block', 'line'):
                continue
            block = matches[0]
            span = evidence.get('block_raw_range')
            if span is not None:
                if not (isinstance(span, (list, tuple)) and len(span) == 2
                        and all(type(x) is int for x in span) and 0 <= span[0] < span[1] <= len(block.text)):
                    continue
                text = block.text[span[0]:span[1]]
            else:
                text = block.text
            quote = evidence.get('quote', '')
            if quote and align_norm(quote) not in align_norm(text):
                continue
            if align_norm(value) in align_norm(quote or text):
                return True
        return False

    for (pid, eid, herb, qualifier), candidates in triple_doses.items():
        confirmed = []
        for rec, ev in candidates:
            condition = [e for e in ev if e.get('scope') == 'condition_evidence']
            if (supported(rec['head'], ev, pid) and supported(rec['tail'], ev, pid)
                    and (not qualifier or supported(rec['qualifier'], condition, pid))):
                confirmed.append((rec, ev))
        if len({align_norm(rec['tail']) for rec, _ in confirmed}) > 1:
            conflicts.append({'type': 'dose_conflict', 'entry_id': eid, 'page_id': pid,
                'head': herb, 'relation': '剂量', 'qualifier': qualifier, 'processing': '',
                'tails': ' / '.join(sorted({rec['tail'] for rec, _ in confirmed})),
                'rows': [deepcopy(rec) for rec, _ in confirmed],
                'evidences': [deepcopy(e) for _, evidences in confirmed for e in evidences]})

    curations = prepare_curations(snapshot)
    for conflict in conflicts:
        pid = conflict['page_id']
        rows = conflict.get('rows', [])
        evidence = conflict.get('evidences', [])
        page_ids = [pid] + [row.get('source_page_id') for row in rows] + [e.get('page_id') for e in evidence]
        if rows and isinstance(rows[0].get('herb'), dict):
            row_identity = [_conflict_row_identity(row) for row in rows]
        else:
            row_identity = [[(e.get('page_id'), e.get('block_ref'), e.get('block_raw_range'), e.get('quote'))
                             for e in evidence],
                            [(row.get('head'), row.get('tail'), row.get('qualifier')) for row in rows]]
        identity = [conflict['type'], conflict['head'], conflict['processing'], conflict['qualifier'], row_identity]
        _annotate_conflict(conflict, curations, pages.get(pid, {}).get('page', {}).get('book_id'),
                           [conflict['entry_id']], page_ids, identity)

    for link in links.values():
        link['is_demo'] = all(bool(e.get('page_is_demo') or e.get('record_is_demo') or e.get('is_demo'))
                              for e in link['evidences']) if link['evidences'] else False
    page_ids = [item['page'].get('page_id', '') for item in snapshot.get('pages', [])]
    relations = Counter(link['relation'] for link in links.values())
    return {'nodes': list(nodes.values()), 'links': list(links.values()), 'page_ids': page_ids,
            'is_demo': all(bool(item['page'].get('is_demo')) for item in snapshot.get('pages', [])),
            'stats': {'node_count': len(nodes), 'edge_count': len(links), 'relations': dict(relations),
                      'conflicts': conflicts}}
