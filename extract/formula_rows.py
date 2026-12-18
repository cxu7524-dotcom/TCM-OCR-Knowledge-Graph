"""从步骤 2 的单页方剂候选范围中抽取逐味药量与独立原文出处。"""
from __future__ import annotations

import math
import re
from typing import Any, Iterable, Sequence

from app.schemas import Block
from ocr.normalize import normalize_text
from .formula_segments import _ALIASES, _Stream, _herb_hits, extract_formula_candidates
from .rules import _DOSE_TAIL_R, _resolve_herb
from .schema import DOSE_RE, PROCESSING_TERMS

_RANGE_END = r'[一二三四五六七八九十\d]{1,4}(?:两|钱|分|厘|枚|片|升|合|斤|勺|盏|钟|盅|铢)\s*半?'
_SHARED = re.compile(r'(?:(?:以上|已上|余|餘)?各|俱)\s*')
_DOSE = re.compile(r'(?:' + _SHARED.pattern + r')?(?:等分|少[許许]|少量|自\s*' + DOSE_RE + r'\s*可(?:以)?加至\s*(?:' + DOSE_RE + r'|' + _RANGE_END + r')|' + DOSE_RE + r')')
_AMBIGUOUS = re.compile(r'[?？□�〔〕\[\]◯〇]|不[明清]|模糊')
_AUTO_CONFIDENCE = 0.90
# 不以宽泛的“共為”或单独“水”作为完整结束证据。
_AUTO_END = re.compile(r'(?:共为细末|共捣碎|右[一二三四五六七八九十\d]+味|(?:水|酒)(?:[一二三四五六七八九十\d]+[钟鍾盏盞升合碗杯])?煎|煎服)')
_PROCESSING_TERMS = PROCESSING_TERMS
_PROCESSING_PATTERN = r'(?:' + '|'.join(map(re.escape, _PROCESSING_TERMS)) + r')+'
_PROCESSING = re.compile(r'[\s，。、；：,;:()（）]*(' + _PROCESSING_PATTERN + r')')
_ALLOWED_GAP = re.compile(r'^[\s，。、；:：,;()（）_\-·•]*(?:' + _PROCESSING_PATTERN + r'[\s，。、；:：,;()（）_\-·•]*)*$')


def _herbs(text: str, *, composition=False, stream=None, offset=0) -> list[dict[str, Any]]:
    raw = [(p, p + len(term), '原书写法' if term in _ALIASES else '词典')
           for p, term in _herb_hits(text, composition=composition, stream=stream, offset=offset)]
    # 复用既有药量规则的词典外候选，但明确标待核，不悄然当作确认药名。
    dose_ranges = [(m.start(), m.end()) for m in _DOSE.finditer(text)]
    for m in _DOSE_TAIL_R.finditer(text):
        term, kind = _resolve_herb(m.group(1))
        if kind == 'rules_dose_ctx' and term:
            start = m.start(1) + m.group(1).rfind(term)
            if (any(a <= start < b for a, b in dose_ranges)
                    or any(a < start + len(term) and start < b for a, b, _ in raw)):
                continue
            raw.append((start, start + len(term), '药量上下文待核'))
    raw.sort(key=lambda x: (x[0], -(x[1] - x[0]),
                            1 if x[2] == '药量上下文待核' else 0, x[2]))
    selected = []
    for a, b, kind in raw:
        if selected and a < selected[-1]['end']:
            continue
        selected.append({'start': a, 'end': b, 'method': kind})
    return selected


def _intersects(start: int, end: int, intervals: Sequence[Sequence[int]]) -> bool:
    return any(start < b and a < end for a, b in intervals)


def _segment_span_index(block: Block) -> list[tuple[int, int, dict]]:
    segments = block.segments or []
    if not segments or ''.join(s.get('text', '') for s in segments) != block.text:
        return []
    spans = []
    cursor = 0
    for seg in segments:
        end = cursor + len(seg.get('text', ''))
        if end > cursor:
            spans.append((cursor, end, seg))
        cursor = end
    return spans


def _attach_segment_meta(source: dict | None, block_map: dict) -> dict | None:
    if not source:
        return source
    for item in source.get('sources', []):
        block = block_map.get(item.get('block_ref'))
        if block is None:
            continue
        a, b = item['block_raw_range']
        hits = [(min(b, y) - max(a, x), seg) for x, y, seg in _segment_span_index(block)
                if x < b and a < y]
        if not hits or sum(n for n, _ in hits) != b - a:
            continue
        boxes = [seg.get('bbox') for _, seg in hits]
        if all(isinstance(box, (tuple, list)) and len(box) == 4 for box in boxes):
            item['segment_bbox'] = [min(box[0] for box in boxes), min(box[1] for box in boxes),
                                    max(box[2] for box in boxes), max(box[3] for box in boxes)]
        types = [seg.get('seg_type') for _, seg in hits]
        if all(isinstance(t, str) and t for t in types):
            item['segment_type'] = '+'.join(dict.fromkeys(types))
        if all(isinstance(seg.get('conf'), (int, float)) and math.isfinite(seg['conf'])
               for _, seg in hits):
            item['segment_conf'] = round(sum(n * seg['conf'] for n, seg in hits) / (b - a), 4)
    return source


def _uncertain(source: dict, low_refs: set[str], block_map: dict, low_confidence: float) -> bool:
    items = source['sources']
    has_segments = bool(items) and all('segment_conf' in s for s in items)
    for item in items:
        if item['mapping_precision'] in ('block', 'segment'):
            return True
        if not has_segments:
            if item['block_ref'] in low_refs:
                return True
            continue
        conf = item['segment_conf']
        if conf < min(0.50, low_confidence):
            return True
        if item['block_ref'] in low_refs and conf < low_confidence:
            return True
    return False


def _normalized_segments(stream: _Stream) -> list[tuple[int, int, dict]]:
    """Map only segment boundaries that are unambiguous in the stream alignment."""
    result = []
    for part in stream.parts:
        for ra, rb, seg in _segment_span_index(part['block']):
            indices = [i for i, (x, y, _) in enumerate(part['alignment']) if x < rb and ra < y]
            if not indices:
                continue
            first, last = indices[0], indices[-1]
            if part['alignment'][first][0] != ra or part['alignment'][last][1] != rb:
                continue
            result.append((part['start'] + first, part['start'] + last + 1,
                           dict(seg, _block_ref=part['block'].block_ref or part['block'].line_id)))
    return result


def _segment_herb_slots(text: str, offset: int, spans: list, herbs: list) -> list:
    if not any(s.get('seg_type') == 'large' for _, _, s in spans) or not any(
            s.get('seg_type') in ('single_track', 'dual_right', 'dual_left') for _, _, s in spans):
        return herbs
    for (a, b, seg), (na, nb, following) in zip(spans, spans[1:]):
        if (seg.get('seg_type') != 'large' or following.get('seg_type') not in ('single_track', 'dual_right', 'dual_left')
                or seg['_block_ref'] != following['_block_ref']):
            continue
        x, y = a - offset, b - offset
        word = text[max(0, x):max(0, y)]
        if (x < 0 or y > len(text) or b != na or not re.fullmatch(r'[一-鿿]{2,4}', word)
                or _DOSE.search(word) or _PROCESSING.fullmatch(word)
                or not _DOSE.search(text[max(0, na-offset):max(0, nb-offset)])
                or any(x < h['end'] and h['start'] < y for h in herbs)):
            continue
        # Common non-herb formula prose and dosage words are not herb slots.
        if word in {'以上', '共计', '共用', '方用', '主治', '水煎', '服用', '等分', '适量'}:
            continue
        herbs.append({'start': x, 'end': y, 'method': '药量上下文待核'})
    return sorted(herbs, key=lambda h: (h['start'], h['end']))


def _split_dose(segment: str, absolute_start: int, spans: list, stream: _Stream):
    """Find a dose interrupted by an adjacent same-group processing track."""
    for i in range(len(spans) - 2):
        first, proc, tail = spans[i:i + 3]
        x, y, right = first
        pa, pb, left = proc
        ta, tb, _ = tail
        tb = min(tb, absolute_start + len(segment))
        if (x < absolute_start or ta >= tb or y != pa or pb != ta
                or right.get('seg_type') != 'dual_right' or left.get('seg_type') != 'dual_left'
                or right['_block_ref'] != left['_block_ref'] or left['_block_ref'] != tail[2]['_block_ref']
                or right.get('group_id') is None or right.get('group_id') != left.get('group_id')):
            continue
        processing = stream.norm[pa:pb]
        if not _ALLOWED_GAP.fullmatch(processing) or not _PROCESSING.search(processing):
            continue
        joined = stream.norm[x:y] + stream.norm[ta:tb]
        match = _DOSE.search(joined)
        split = y - x
        if not match or not (match.start() < split < match.end()):
            continue
        ranges = [(x + match.start(), y), (ta, ta + match.end() - split)]
        sources = [stream.source(a, b) for a, b in ranges]
        source = {'normalized_range': [ranges[0][0], ranges[-1][1]],
                  'text_norm': ''.join(s['text_norm'] for s in sources),
                  'text': ''.join(s['text'] for s in sources),
                  'sources': [item for s in sources for item in s['sources']]}
        gaps = (stream.norm[absolute_start:ranges[0][0]] +
                stream.norm[ranges[1][1]:absolute_start + len(segment)])
        return source, (pa, pb), ranges, gaps
    return None


def _auto_absence_proof(stream: _Stream, blocks: Sequence[Block], candidate: dict,
                        herbs: Sequence[dict], uncertain_ranges: Sequence[Sequence[int]],
                        low_confidence: float) -> bool:
    """仅对完整、高置信、无剂量残字的整段作保守的机器缺载判断。"""
    if (candidate.get('end_reason') != '制法服法'
            or candidate.get('continuation') == '可能续页' or len(herbs) < 2):
        return False
    a, b = candidate['composition']['normalized_range']
    text = stream.norm[a:b]
    marker = _AUTO_END.match(stream.norm, b)
    if not marker or _DOSE.search(text) or _AMBIGUOUS.search(text):
        return False
    if _intersects(a, marker.end(), uncertain_ranges):
        return False
    cursor = 0
    for herb in herbs:
        if herb['method'] == '药量上下文待核' or not _ALLOWED_GAP.fullmatch(text[cursor:herb['start']]):
            return False
        cursor = herb['end']
    if not _ALLOWED_GAP.fullmatch(text[cursor:]):
        return False
    # 首个组方块必须从块首开始，避免把被截去的上文误认为完整配伍。
    parts = [p for p in stream.parts if p['start'] <= a < p['end']]
    if not parts or a != parts[0]['start']:
        return False
    cue = candidate.get('start_cue') or {}
    cue_range = cue.get('normalized_range')
    if not cue_range or not (0 <= cue_range[0] < cue_range[1] <= a):
        return False
    if _intersects(cue_range[0], marker.end(), uncertain_ranges):
        return False
    relevant = [p for p in stream.parts if p['start'] < marker.end() and p['end'] > cue_range[0]]
    if not relevant:
        return False
    refs = [p['block'].block_ref or p['block'].line_id for p in relevant]
    if any(not x for x in refs) or len(set(refs)) != len(refs):
        return False
    orders = [p['block'].reading_order for p in relevant]
    if any(not isinstance(n, int) or n <= 0 for n in orders):
        return False
    if any(right != left + 1 for left, right in zip(orders, orders[1:])):
        return False
    for p in relevant:
        block = p['block']
        if (not math.isfinite(block.conf) or not max(_AUTO_CONFIDENCE, low_confidence) <= block.conf <= 1.0
                or len(block.bbox) != 4
                or block.bbox[0] < 0 or block.bbox[1] < 0
                or block.bbox[0] >= block.bbox[2] or block.bbox[1] >= block.bbox[3]
                or normalize_text(block.text) != stream.norm[p['start']:p['end']]):
            return False
        # 变长对齐不能支持字符级完整性证明。
        if any(level in ('segment', 'block') for _, _, level in p['alignment']):
            return False
    # _Stream 跳过表格块；区间内有跳过块时不将缺失解释为无剂量。
    if any(isinstance(x, Block) and orders[0] <= x.reading_order <= orders[-1]
           and (x.kind == 'table_cell' or (x.block_ref or x.line_id) not in refs) for x in blocks):
        return False
    return True


def extract_formula_rows(blocks: Iterable[Block], candidates: Sequence[dict] | None = None, *,
                         verified_complete: bool = False,
                         uncertain_ranges: Sequence[Sequence[int]] = (),
                         low_confidence: float = 0.7) -> dict[str, Any]:
    """将候选转为方剂/药味行；verified_complete 只用于人工核实的完整转写。

    uncertain_ranges 使用步骤 2 返回的全页归一化半开区间。默认 OCR 路径
    对无法确认缺载的剂量标待核；符合严格的机器证据或人工核实条件时标原文未载。
    低于阈值的 OCR 块、来源映射粗糙或显式不确定区间的字段标待核。
    """
    blocks = list(blocks)
    stream = _Stream(blocks)
    if candidates is None:
        candidates = extract_formula_candidates(blocks)['candidates']
    low_refs = {b.block_ref or b.line_id for b in blocks
                if isinstance(b, Block) and b.conf < low_confidence
                and not (verified_complete and b.conf == 0)}
    block_map = {b.block_ref or b.line_id: b for b in blocks if isinstance(b, Block)}
    spans = _normalized_segments(stream)
    block_ends = {part['end'] for part in stream.parts}
    groups = []
    for candidate in candidates:
        if candidate.get('page_id') != stream.page_id:
            raise ValueError('候选与 OCR 块不属于同一页')
        comp = candidate['composition']
        a, b = comp['normalized_range']
        if not (0 <= a <= b <= len(stream.norm)) or stream.norm[a:b] != comp['text_norm']:
            raise ValueError('候选配伍范围与当前 OCR 文本不匹配')
        text = stream.norm[a:b]
        herbs = _segment_herb_slots(text, a, spans, _herbs(text, composition=True, stream=stream, offset=a))
        auto_absence = _auto_absence_proof(stream, blocks, candidate, herbs, uncertain_ranges, low_confidence)
        if auto_absence:
            marker = _AUTO_END.match(stream.norm, b)
            absence_evidence = {'start_cue': candidate['start_cue'],
                                'terminator': stream.source(b, marker.end()),
                                'min_confidence': max(_AUTO_CONFIDENCE, low_confidence)}
        else:
            absence_evidence = None
        rows = []
        for h in herbs:
            source = _attach_segment_meta(stream.source(a + h['start'], a + h['end']), block_map)
            unsure = (h['method'] == '药量上下文待核' or _uncertain(source, low_refs, block_map, low_confidence)
                      or _intersects(a + h['start'], a + h['end'], uncertain_ranges))
            rows.append({'herb': {'value': '待核' if unsure else source['text'],
                                  'status': '待核' if unsure else '已识别', 'source': source},
                         'dose': None, 'processing': None, 'herb_method': h['method']})
        from .herb_slots import local_limits
        local, fragments = local_limits(stream, a, b, herbs)
        unassigned = []
        for idx, h in enumerate(herbs):
            unassigned.append(idx)
            boundary = herbs[idx + 1]['start'] if idx + 1 < len(herbs) else len(text)
            boundary = min(boundary, local.get(h['end'], boundary))
            segment = text[h['end']:boundary]
            split = _split_dose(segment, a + h['end'], spans, stream)
            match = _DOSE.search(segment)
            proc = _PROCESSING.match(segment)
            if not proc and match:
                proc = _PROCESSING.match(segment, match.end())
            if proc:
                ps = _attach_segment_meta(stream.source(a + h['end'] + proc.start(1), a + h['end'] + proc.end(1)), block_map)
                if (match and proc.start(1) == match.end() and proc.end(1) == len(segment)
                        and proc.group(1) in ('制','炒','炙') and idx+1 < len(herbs)
                        and ps['normalized_range'][0] not in stream.segment_index[1]
                        and a+boundary not in stream.segment_index[1]):
                    rows[idx]['ambiguous_processing'] = ps
                else:
                    rows[idx]['processing'] = {'value': ps['text'].strip(), 'source': ps}
            if split:
                src, proc_range, dose_ranges, gaps = split
                ps = _attach_segment_meta(stream.source(*proc_range), block_map)
                rows[idx]['processing'] = {'value': ps['text'].strip(), 'source': ps}
                _attach_segment_meta(src, block_map)
                matched = src['text_norm']
                before, after = gaps, ''
                dose_uncertain = any(_intersects(x, y, uncertain_ranges) for x, y in dose_ranges)
            elif match:
                ds, de = h['end'] + match.start(), h['end'] + match.end()
                src = _attach_segment_meta(stream.source(a + ds, a + de), block_map)
                before, after = segment[:match.start()], segment[match.end():]
                matched = match.group(0)
                dose_uncertain = _intersects(a + ds, a + de, uncertain_ranges)
            else:
                continue
            shared = bool(_SHARED.match(matched)) or matched == '等分'
            assigned = list(unassigned) if shared else [idx]
            # 未注明“各”时不能把前面的无剂量药味随意归给最后药味。
            unassigned.clear()
            # 量值完整收在列尾，下一列的残字不污染本列；若疑为跨列的半钱或余数则仍待核。
            if (after and src['normalized_range'][1] in block_ends
                    and not re.match(r'[\s，、]*[半一二三四五六七八九十百\d牛华華?？□�]', after)):
                after = ''
            is_unsure = (not _ALLOWED_GAP.fullmatch(before) or not _ALLOWED_GAP.fullmatch(after)
                         or _AMBIGUOUS.search(segment)
                         or _uncertain(src, low_refs, block_map, low_confidence) or dose_uncertain)
            raw_dose = src['text'].strip()
            shown = _SHARED.sub('', raw_dose, count=1) if _SHARED.match(matched) else raw_dose
            for target in assigned:
                if herbs[target]['end'] in fragments:
                    continue
                rows[target]['dose'] = {'value': '待核' if is_unsure else shown,
                                        'status': '待核' if is_unsure else '已识别',
                                        'source': src, 'shared': shared}
        for idx, row in enumerate(rows):
            if row['dose'] is not None:
                continue
            h = herbs[idx]
            next_start = herbs[idx + 1]['start'] if idx + 1 < len(herbs) else len(text)
            trailing = text[h['end']:next_start]
            manual_absence = (verified_complete and candidate.get('end_reason') == '制法服法'
                                 and row['herb']['status'] == '已识别'
                                 and bool(_ALLOWED_GAP.fullmatch(trailing))
                                 and not _AMBIGUOUS.search(trailing)
                                 and not _intersects(a + h['start'], a + next_start, uncertain_ranges)
                                 and not _uncertain(row['herb']['source'], low_refs, block_map, low_confidence))
            missing_confirmed = manual_absence or auto_absence
            row['dose'] = {'value': '原文未载' if missing_confirmed else '待核',
                           'status': '原文未载' if missing_confirmed else '待核',
                           'source': None, 'shared': False,
                           'absence_basis': ('人工核实' if manual_absence else '自动结构判定' if auto_absence else None),
                           'absence_evidence': absence_evidence if auto_absence and not manual_absence else None,
                           'evidence_context': comp}
        name = _attach_segment_meta(candidate['name'], block_map)
        _attach_segment_meta(candidate.get('start_cue'), block_map)
        if name is None:
            name_field = {'value': '无名方', 'status': '无名方', 'source': candidate['start_cue']}
        else:
            na, nb = name['normalized_range']
            name_uncertain = _uncertain(name, low_refs, block_map, low_confidence) or _intersects(na, nb, uncertain_ranges)
            name_field = {'value': '待核' if name_uncertain else name['text'],
                          'status': '待核' if name_uncertain else '已识别', 'source': name}
        groups.append({'page_id': stream.page_id, 'name_status': candidate['name_status'],
                       'name_field': name_field,
                       'name': candidate['name'], 'start_cue': candidate['start_cue'],
                       'continuation': candidate['continuation'], 'composition': comp,
                       'context': candidate['passage'], 'rows': rows})
    return {'page_id': stream.page_id, 'formulas': groups}
