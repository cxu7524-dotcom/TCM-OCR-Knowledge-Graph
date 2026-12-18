"""Opt-in, auditable two-stage half-leaf continuation extraction.

The caller supplies half-leaves in reading order. Distances count the anchor leaf
as one: an anchor in the immediately preceding half-leaf has distance 1.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

from app.schemas import Block
from extract.formula_segments import extract_entry_scopes
from extract.llm_extraction import extract_candidates, parse_output
from extract.llm_validate import ValidationResult, validate_candidates, is_pronoun_formula_name
from extract.schema import HAN, HERBS, is_valid_formula
from ocr.normalize import normalize_text


@dataclass
class HalfLeafContext:
    half_id: str
    blocks: list[Block]
    has_gap_after: bool = False
    has_juan_boundary_after: bool = False
    break_reason: str = ""


@dataclass
class ActiveFormulaAnchor:
    half_id: str
    title_text: str
    title_blocks: list[Block]
    tail_context_blocks: list[Block]
    distance_half_leaves: int
    active: bool
    truncation_reason: str = ""
    closed_in_prior: bool = False


_FORMULA_TITLE_RE = re.compile(r'^(?P<name>' + HAN + r'{2,7}?[湯汤丸散丹飲饮膏煎錠锭酒圓圆法茶餅饼露栓線线藥药油醋炙])')
_TITLE_PREFIX = re.compile(r'^[此前本原上其該该是右又凡若如或用以服入加去減减即卽每共先再更]')
_TITLE_VERBS = re.compile(r'[\d]|水煎|煮|服|研|為末|为末|灌|送下')
_WEAK_SUFFIX = set('油醋藥药茶餅饼露栓線线炙')
_INGREDIENT_PREFIX = re.compile(r'^(?:真|生|熟|無灰|无灰|好|溫|温|熱|热|米|白|醇|清|麻|薑|姜)')
_CLOSURE = re.compile(
    r'右(?:用|作|為|为|細末|细末|咀|吹咀|㕮咀|二味|三味|四味|五味|以|上).*?(?:服|洗|敷|塗|涂|貼|贴|吞下|送下|上|飲|饮)'
    r'|右(?:為末|为末|細末|细末|作一服)(?:[。；;]|$)'
    r'|(?:水煎|煎至|去粗|去滓|不拘時|食遠|食远|食前|空心|日進).*?(?:服|飲|饮)'
    r'|乾即再上|干即再上|服之(?:必愈|應效|应效)|立[効效]|[効效]速|無不驗|无不验')
_DOSE = r'[一二三四五六七八九十百半\d]+(?:錢|钱|兩|两|分|厘|寸|枚|片|升|合|盞|盏|斤|銖|铢)'
_HERB_DOSE = re.compile(r'[\u4e00-\u9fff]{1,12}(?:各)?' + _DOSE)
_ADDITION = re.compile(r'[加去減减][\u4e00-\u9fff]{1,20}' + _DOSE)
_DERIVATION = re.compile(r'^(?:[去加減减][\u4e00-\u9fff]{2,}|(?:即前方|卽前方|前方|本方|若|如|或|兼|即|卽).{0,10}[加去減减][\u4e00-\u9fff]+)')
_DISCUSSION_START = re.compile(r'^(?:[\u4e00-\u9fff]{1,4}(?:氏|內翰|内翰|先生)?[云曰]|論曰|论曰|按|謹按|谨按)')


def _invalid_title_body(name):
    return bool(_TITLE_VERBS.search(name) or not is_valid_formula(normalize_text(name)))


def _extended_title(blocks, index):
    """Recognize a line-initial title, including a trailing alias."""
    block = blocks[index]
    if block.kind in ('table_cell', 'small_column_evidence'):
        return None
    text = block.text.strip()
    match = _FORMULA_TITLE_RE.match(text)
    if not match:
        return None
    name = match.group('name')
    norm_name = normalize_text(name)
    if (norm_name in HERBS or
            (name[-1] in '藥药' and any(len(herb) >= 2 and
             (norm_name.endswith(herb) or normalize_text(name[:-1]).endswith(herb)) for herb in HERBS)) or
            (name[-1] in _WEAK_SUFFIX and normalize_text(name[:-1]) in HERBS)):
        return None
    if _TITLE_PREFIX.match(name) or is_pronoun_formula_name(name) or _invalid_title_body(name):
        return None
    if (name[-1] in _WEAK_SUFFIX or name.endswith('酒')) and _INGREDIENT_PREFIX.match(name):
        return None
    remainder = text[match.end():]
    if name[-1] in _WEAK_SUFFIX:
        next_text = next((b.text.strip() for b in blocks[index + 1:] if b.text.strip()), '')
        if not (re.search(r'一名|又名|主治|方治|治', remainder) or
                re.match(r'^(?:(?:方|專|专|主)?治|一名|又名)', next_text)):
            return None
    if remainder.startswith(('一名', '又名')):
        alias = _FORMULA_TITLE_RE.fullmatch(remainder[2:].strip())
        if not alias or _TITLE_PREFIX.match(alias.group('name')) or _invalid_title_body(alias.group('name')):
            return None
    elif remainder and not re.fullmatch(r'[。．.]?', remainder):
        if not re.match(r'^(?:方治|主治|治)', remainder) or re.search(r'[。！？；;]', remainder):
            return None
    if (name[-1] in _WEAK_SUFFIX or name[-1] in '酒圓圆法') and index + 1 < len(blocks):
        if re.match(r'^\s*右(?:用|作|為|为|以|細末|细末|咀|二味|三味|四味|五味)', blocks[index + 1].text):
            return None
    return name


def _non_formula_heading(text):
    text = text.strip().strip('：:。')
    return bool(re.fullmatch(r'[\u4e00-\u9fff]{2,8}', text) and
                re.search(r'(?:法|論|论|曰|辨證|辨证|總論|总论)$', text))


def _ordered(blocks):
    return sorted(blocks, key=lambda b: (b.reading_order, b.line_id, b.block_ref))


def _inactive(reason="no_prior_formula"):
    return ActiveFormulaAnchor("", "", [], [], 0, False, reason)


def resolve_active_prior_anchor(preceding_half_leaves: Iterable[HalfLeafContext], *, max_tail_blocks: int = 2,
                                use_extended_formula_titles: bool = False,
                                block_closed_non_formula: bool = False) -> ActiveFormulaAnchor:
    if max_tail_blocks < 0:
        raise ValueError("max_tail_blocks must be non-negative")
    anchor = _inactive()
    closure_pending = ''
    boundary = re.compile(r'^\s*卷(?:之)?[一二三四五六七八九十百零〇\d]+')
    for leaf in preceding_half_leaves:
        blocks = _ordered(leaf.blocks)
        scopes = extract_entry_scopes(blocks)
        indices = {b.block_ref: i for i, b in enumerate(blocks)}
        entries = [e for e in scopes['entries'] if not is_pronoun_formula_name(e.get('text', '')) and e.get('sources') and
                   all(s.get('block_ref') in indices for s in e['sources'])]
        if use_extended_formula_titles:
            entries = [e for e in entries if (not _TITLE_PREFIX.match(e.get('text', '')) or e['text'].startswith('如'))
                       and not _invalid_title_body(e.get('text', ''))
                       and len(e.get('text', '')) >= 3]
            for i, b in enumerate(blocks):
                name = _extended_title(blocks, i)
                if name:
                    entries.append({'text': name, 'sources': [{'block_ref': b.block_ref,
                                    'block_raw_range': [0, b.text.find(name) + len(name)]}]})
        def entry_position(e):
            return max((indices[s['block_ref']], s['block_raw_range'][1]) for s in e['sources'])
        stops = [x['source'] for x in scopes.get('barriers', [])]
        if stops:
            barrier = max(map(entry_position, stops))
            entries = [e for e in entries if entry_position(e) > barrier]
            if not entries:
                anchor = _inactive('unresolved_or_anonymous_entry')
        if entries:
            closure_pending = ''
            entry = max(entries, key=entry_position)
            refs = {s['block_ref'] for s in entry['sources']}
            title = [b for b in blocks if b.block_ref in refs]
            end = entry_position(entry)[0]
            tail = blocks[end + 1:][-max_tail_blocks:] if max_tail_blocks else []
            anchor = ActiveFormulaAnchor(leaf.half_id, entry['text'], title, tail, 1, True)
        elif anchor.active:
            anchor.distance_half_leaves += 1
            anchor.tail_context_blocks = blocks[-max_tail_blocks:] if max_tail_blocks else []
        if block_closed_non_formula and anchor.active:
            start = entry_position(entry) if entries else (0, 0)
            post = [blocks[start[0]].text[start[1]:]] + [b.text for b in blocks[start[0] + 1:]] if blocks else []
            for text in post:
                text = text.strip()
                if not text:
                    continue
                if anchor.closed_in_prior:
                    if (_non_formula_heading(text) or
                            (_DISCUSSION_START.match(text) and not _HERB_DOSE.search(text))):
                        anchor = _inactive('post_closure_non_formula')
                        break
                closure_pending = (closure_pending + text)[-200:]
                match = _CLOSURE.search(closure_pending)
                if match:
                    anchor.closed_in_prior = True
                    remainder = closure_pending[match.end():].strip('。；;，, ')
                    if remainder and (_non_formula_heading(remainder) or
                                      (_DISCUSSION_START.match(remainder) and not _HERB_DOSE.search(remainder))):
                        anchor = _inactive('post_closure_non_formula')
                        break
                    closure_pending = ''
        # A standalone boundary also truncates an older anchor; a boundary before
        # a new title in the same leaf does not invalidate that new title.
        title_end = entry_position(entry) if entries else None
        found_boundary = any(boundary.match(b.text) and
                             (title_end is None or (i, 0) >= title_end)
                             for i, b in enumerate(blocks))
        if leaf.has_juan_boundary_after or found_boundary:
            anchor = _inactive('juan_boundary')
        if leaf.has_gap_after:
            anchor = _inactive('missing_page_or_gap')
    return anchor


def detect_page_top_continuation(target_blocks: Iterable[Block], stage1_result: ValidationResult | None = None, *,
                                 use_extended_formula_titles: bool = False,
                                 block_closed_non_formula: bool = False,
                                 anchor: ActiveFormulaAnchor | None = None) -> dict:
    ordered = _ordered(target_blocks)
    scopes = extract_entry_scopes(ordered)
    indices = {b.block_ref: i for i, b in enumerate(ordered)}
    candidates = [(indices[s['block_ref']], 'explicit_title')
                  for e in scopes['entries'] for s in e.get('sources', [])
                  if s.get('block_ref') in indices]
    if use_extended_formula_titles:
        candidates = [(indices[s['block_ref']], 'explicit_title')
                      for e in scopes['entries'] if (not _TITLE_PREFIX.match(e.get('text', '')) or e['text'].startswith('如'))
                      and not _invalid_title_body(e.get('text', '')) and len(e.get('text', '')) >= 3
                      for s in e.get('sources', []) if s.get('block_ref') in indices]
        candidates.extend((i, 'explicit_title') for i in range(len(ordered)) if _extended_title(ordered, i))
    candidates.extend((indices[s['block_ref']], 'entry_barrier')
                      for barrier in scopes.get('barriers', []) for s in barrier['source']['sources']
                      if s['block_ref'] in indices)
    # Validated entities are useful only when the block itself looks like a title;
    # mentions embedded in prose or generic references are not boundaries.
    for entity in (stage1_result.entities if stage1_result else []):
        name = entity.name.strip()
        if entity.type != '方剂' or not name or re.match(r'^(?:此|前|上|本|原|其|是|該|该|一|又)方', name):
            continue
        for evidence in entity.evidence:
            if not isinstance(evidence, dict) or evidence.get('block_ref') not in indices:
                continue
            i = indices[evidence['block_ref']]
            text = ordered[i].text.strip()
            if use_extended_formula_titles and (name[-1] in _WEAK_SUFFIX or name[-1] in '酒圓圆法'):
                if _extended_title(ordered, i) != name:
                    continue
            if (text.startswith(name) and len(text) <= len(name) + 12
                    and not re.search(r'[。！？；;]', text[len(name):])
                    and not re.match(r'(?:加|去|減|减|合|主治|治)', text[len(name):])):
                candidates.append((i, 'stage1_formula_title'))
    closure = re.compile(r'右(?:作|為|为|咀|㕮咀|五味|以|上).*?(?:服|洗|敷|塗|涂|飲|饮|送下|調|调)|(?:水煎|煎至|去粗|去滓|不拘時|食遠|食前|空心|日進).*?(?:服|飲|饮)|服之應效|也[。.]?$')
    indication = re.compile(r'^\s*(?:主)?治[\u4e00-\u9fff]{2,}')
    last_closure = None
    for i, block in enumerate(ordered):
        text = block.text.strip()
        if last_closure is not None and indication.match(text):
            start = i
            if i - 1 > last_closure:
                previous = ordered[i - 1].text.strip()
                if len(previous) <= 12 and not re.search(r'[\u4e00-\u9fff]', previous):
                    start = i - 1
            candidates.append((start, 'post_closure_new_indication'))
        if closure.search(text):
            last_closure = i
    first, boundary_reason = min(candidates, key=lambda x: x[0]) if candidates else (None, 'none')
    leading = ordered[:first] if first is not None else ordered[:]
    refs = {b.block_ref for b in leading}
    continuation = any(s.get('block_ref') in refs for c in scopes['continuation'] for s in c.get('sources', []))
    unresolved = bool(stage1_result and any(
        item.get('block_ref') in refs or any(e.get('block_ref') in refs for e in item.get('evidence', []) if isinstance(e, dict))
        for item in stage1_result.unresolved))
    covered = {e.get('block_ref') for t in (stage1_result.triples if stage1_result else [])
               for e in t.relation_evidence if isinstance(e, dict)}
    # With no reliable lexical dictionary, substantive unassigned prose is a
    # conservative signal; the validator remains responsible for acceptance.
    uncovered = any(b.text.strip() and b.block_ref not in covered for b in leading)
    reason = ('page_top_new_formula' if first == 0 else 'scope_continuation' if continuation else 'stage1_unresolved' if unresolved else
              'uncovered_leading_text' if uncovered else 'no_continuation')
    should_trigger = bool(leading and (continuation or unresolved or uncovered))
    if block_closed_non_formula and anchor and anchor.active and anchor.closed_in_prior and leading:
        text = ''.join(b.text.strip() for b in leading)
        if re.match(r'^(?:主)?治', text) or not (_ADDITION.search(text) or _HERB_DOSE.search(text) or _DERIVATION.match(text)):
            should_trigger = False
            reason = 'blocked_post_closure_non_formula'
    return {'should_trigger': should_trigger,
            'leading_blocks': leading, 'leading_refs': [b.block_ref for b in leading],
            'first_entry_index': first, 'trigger_reason': reason,
            'truncation_boundary_reason': boundary_reason}


def build_stage2_context_blocks(anchor: ActiveFormulaAnchor) -> list[Block]:
    if not anchor.active:
        return []
    seen = set()
    result = []
    for block in anchor.title_blocks + anchor.tail_context_blocks:
        if block.block_ref not in seen:
            seen.add(block.block_ref)
            result.append(block)
    return result


def _triple_key(t):
    return (t.entry_id, t.head, t.relation, t.tail, t.qualifier)


def _overlap(a, b):
    if a.get('block_ref') != b.get('block_ref'):
        return False
    if not all(isinstance(x.get(k), int) for x in (a, b) for k in ('start', 'end')):
        return True
    return a['start'] < b['end'] and b['start'] < a['end']


def _prefer_cleaner_dose(old, new):
    """根据剂量值和嵌套证据判断炮制混入的等价剂量。"""
    from extract.formula_card_extraction import split_processing_from_dose, _DOSE_VALUE, EvidenceSpan
    for dirty, clean in ((old, new), (new, old)):
        proc, value = split_processing_from_dose(dirty.resolved_dose)
        clean_proc, clean_value = split_processing_from_dose(clean.resolved_dose)
        d, c = dirty.dose_evidence, clean.dose_evidence
        if not (proc and not clean_proc and _DOSE_VALUE.fullmatch(normalize_text(clean_value))
                and normalize_text(value) == normalize_text(clean_value) and d and c
                and d.block_ref == c.block_ref and d.start <= c.start < c.end <= d.end):
            continue
        quote = d.quote
        offset = quote.find(proc)
        if offset < 0 or d.start + offset < c.end and d.start + offset + len(proc) > c.start:
            continue
        evidence = EvidenceSpan(d.page_id, d.block_ref, d.line_id, d.start + offset,
                                d.start + offset + len(proc), quote[offset:offset + len(proc)],
                                d.bbox, d.source_hash)
        return clean, proc, evidence
    return None


def merge_herb_records(existing, incoming):
    """按药味位置合并记录，保留剂量候选及冲突。"""
    from copy import deepcopy
    records = deepcopy(existing)
    def key(record):
        e = record.herb_evidence
        return record.entry_id, e.block_ref, e.start, e.end, record.condition
    def candidates(record):
        result = deepcopy(record.dose_candidates)
        if record.resolved_dose and record.dose_evidence:
            candidate = {'dose': record.resolved_dose, 'evidence': record.dose_evidence.to_dict(), 'reason': ''}
            if candidate not in result:
                result.append(candidate)
        return result
    def valid(record):
        values = []
        for candidate in candidates(record):
            evidence = candidate.get('evidence')
            if candidate.get('dose') and evidence and not candidate.get('reason'):
                values.append((normalize_text(candidate['dose']), evidence.get('block_ref'), evidence.get('start'), evidence.get('end')))
        return set(values)
    # 相同方剂、位置和条件对应同一次药味出现。
    index = {key(r): r for r in records}
    for source in incoming:
        new = deepcopy(source)
        old = index.get(key(new))
        if old is None:
            records.append(new)
            index[key(new)] = new
            continue
        old_values, new_values = valid(old), valid(new)
        all_candidates = candidates(old)
        for candidate in candidates(new):
            if candidate not in all_candidates:
                all_candidates.append(candidate)
        # 有效剂量不一致时保留全部候选；否则用有效剂量补齐待核记录。
        if old_values and new_values and old_values != new_values:
            preferred = _prefer_cleaner_dose(old, new) if len(old_values) == len(new_values) == 1 else None
            if preferred:
                clean, processing, evidence = preferred
                for attr in ('raw_dose', 'resolved_dose', 'dose_mode', 'shared_group_id', 'dose_evidence', 'shared_dose_expr', 'shared_dose_evidence'):
                    setattr(old, attr, deepcopy(getattr(clean, attr)))
                old.dose_status, old.dose_conflict_reason = '已识别', ''
                old.processing, old.processing_evidence = processing, evidence
            else:
                old.dose_status = '待核'
                old.resolved_dose = ''
                old.dose_conflict_reason = 'dose_conflict'
        elif not old_values and new.dose_status == '已识别' and old.dose_conflict_reason != 'dose_conflict':
            for attr in ('raw_dose', 'resolved_dose', 'dose_mode', 'shared_group_id', 'dose_status', 'dose_evidence', 'shared_dose_expr', 'shared_dose_evidence', 'dose_conflict_reason'):
                setattr(old, attr, deepcopy(getattr(new, attr)))
        if old_values == new_values and not old.processing and new.processing:
            old.processing = new.processing
            old.processing_evidence = deepcopy(new.processing_evidence)
        elif old_values == new_values and old.processing == new.processing and not old.processing_evidence:
            old.processing_evidence = deepcopy(new.processing_evidence)
        old.dose_candidates = all_candidates
    return records


def merge_two_stage_results(stage1: ValidationResult, stage2: ValidationResult | None, *, allowed_stage2_target_refs: Iterable[str]) -> ValidationResult:
    allowed_stage2_target_refs = set(allowed_stage2_target_refs)
    entities, triples = list(stage1.entities), list(stage1.triples)
    unresolved = list(stage1.unresolved)
    if stage2 is not None:
        unresolved.extend({**item, 'stage': 'stage2'} for item in stage2.unresolved)
    if stage2 is not None and stage2.status != 'failure':
        allowed = set(allowed_stage2_target_refs)
        keys = {_triple_key(t) for t in triples}
        entity_keys = {(e.entry_id, e.name, e.type) for e in entities}
        stage2_entities = {(e.entry_id, e.name, e.type): e for e in stage2.entities}
        for t in stage2.triples:
            evidence = t.relation_evidence
            if not evidence or any(not isinstance(e, dict) or e.get('block_ref') not in allowed for e in evidence):
                continue
            key = _triple_key(t)
            if key in keys:
                continue
            # Within the same relation type, an object position cannot be
            # reassigned to another anchor. Distinct objects remain allowed.
            heads = [e for e in stage2.entities if e.entry_id == t.entry_id and e.name == t.head]
            tails = [e for e in stage2.entities if e.entry_id == t.entry_id and e.name == t.tail]
            if not heads or not tails:
                continue
            def conflicts(old):
                if old.relation != t.relation or _triple_key(old) == key:
                    return False
                old_tails = [e for e in entities if e.entry_id == old.entry_id and e.name == old.tail]
                same_object_position = any(_overlap(a, b) for new_e in tails for old_e in old_tails
                                           for a in new_e.evidence for b in old_e.evidence)
                same_object_relation = (old.tail == t.tail and any(
                    _overlap(a, b) for a in evidence for b in old.relation_evidence))
                return same_object_position or same_object_relation
            conflicting = [old for old in triples if conflicts(old)]
            replace = []
            if t.relation == '剂量':
                from extract.formula_card_extraction import split_processing_from_dose, _DOSE_VALUE
                for old in conflicting:
                    proc, clean = split_processing_from_dose(old.tail)
                    new_proc, new_clean = split_processing_from_dose(t.tail)
                    old_heads = [e for e in entities if e.entry_id == old.entry_id and e.name == old.head]
                    old_tails = [e for e in entities if e.entry_id == old.entry_id and e.name == old.tail]
                    same_head = any(_overlap(a, b) for x in heads for y in old_heads for a in x.evidence for b in y.evidence)
                    nested = any(a.get('block_ref') == b.get('block_ref') and
                                 all(isinstance(v, int) for v in (a.get('start'), a.get('end'), b.get('start'), b.get('end'))) and
                                 a['start'] <= b['start'] < b['end'] <= a['end']
                                 for x in old_tails for y in tails for a in x.evidence for b in y.evidence)
                    if (old.entry_id == t.entry_id and old.head == t.head and old.qualifier == t.qualifier and same_head and nested and proc
                            and not new_proc and _DOSE_VALUE.fullmatch(normalize_text(new_clean))
                            and normalize_text(clean) == normalize_text(new_clean)):
                        replace.append(old)
            if len(replace) != len(conflicting):
                continue
            for old in replace:
                triples.remove(old)
                keys.discard(_triple_key(old))
                if not any(x.entry_id == old.entry_id and x.tail == old.tail for x in triples):
                    entities[:] = [e for e in entities if not (e.entry_id == old.entry_id and e.name == old.tail and e.type == '剂量')]
                    entity_keys = {(e.entry_id, e.name, e.type) for e in entities}
            triples.append(t)
            keys.add(key)
            for e in heads + tails:
                ek = (e.entry_id, e.name, e.type)
                duplicate_position = e.type != '方剂' and any(
                    old.name == e.name and old.type == e.type and
                    any(_overlap(a, b) for a in e.evidence for b in old.evidence)
                    for old in entities)
                if ek not in entity_keys and not duplicate_position:
                    entities.append(stage2_entities[ek])
                    entity_keys.add(ek)
    status = stage1.status
    if stage1.status != 'failure' and triples and not stage1.triples:
        status = 'success_with_results'
    from copy import deepcopy
    formula_records = deepcopy(stage1.formula_records)
    herb_records = deepcopy(stage1.herb_records)
    if stage2 is not None and stage2.status != 'failure':
        allowed = set(allowed_stage2_target_refs)
        stage2_herbs = [r for r in stage2.herb_records if r.herb_evidence.block_ref in allowed]
        herb_records = merge_herb_records(herb_records, stage2_herbs)
        herb_entries = {r.entry_id for r in stage2_herbs}
        by_entry = {r.entry_id: r for r in formula_records}
        for source in stage2.formula_records:
            attrs = [deepcopy(a) for a in source.attributes if a.evidence.block_ref in allowed]
            if not attrs and source.entry_id not in herb_entries:
                continue
            record = by_entry.get(source.entry_id)
            if record is None:
                record = deepcopy(source)
                record.attributes = []
                formula_records.append(record)
                by_entry[record.entry_id] = record
            keys = {(a.kind, a.text, a.evidence.block_ref, a.evidence.start, a.evidence.end) for a in record.attributes}
            for attr in attrs:
                key = (attr.kind, attr.text, attr.evidence.block_ref, attr.evidence.start, attr.evidence.end)
                if key not in keys:
                    record.attributes.append(attr)
                    keys.add(key)
    return ValidationResult(status, entities, triples, unresolved, stage1.error, formula_records, herb_records)


STAGE2_CONTINUATION_PROMPT_ADDENDUM = """跨半叶续接专用规则：程序已按阅读顺序截取紧邻目标页首之前、中间无新方题或卷界截断的最近前序活跃方剂上下文（包括方名及末尾续接列）；目标块已截断至本页新方题之前。
允许续接：当且仅当上下文存在明确的前序真实方名，前序末尾尚未完结（例如方名位于页尾、主治或配伍药味列跨叶断开，或目标页首紧接未完结的配伍、煎服加药「右…入某药」或按症加味「…加某药」），且目标块不存在新方题或语义断裂时，不再适用“页首续文缺本页主体一律送待核”的保守条款。将目标块中明确承接该方的组成、剂量、主治、功效关系锚定至前序真实方名实体；subject_evidence 引用上下文方名块，relation_evidence 仅引用目标块。
必须拒绝并送入 unresolved：前序上下文末尾已以完整服法（如「右作一服…服」「水煎…服」）结束整首方剂，而目标页首另起完整新主治（如「治一切…」）或全新独立配伍表，且非该方的按症加味或煎服引药时，可能漏识新方题，严禁强行挂接。目标页首仅有纯服法残句或残缺孤字、无具体药味、主治或功效对象，或存在多个方剂归属歧义时，也必须送入 unresolved。严禁以「此方」「前方」「本方」等指代词作为方剂实体名或锚点；严禁关系引用未声明的临时实体 ID。"""


def run_two_stage_extraction(target_blocks: Iterable[Block], preceding_half_leaves: Iterable[HalfLeafContext], *,
                             client=None, stage1_call: dict | None = None,
                             stage1_result: ValidationResult | None = None, is_demo: bool = True,
                             max_tail_blocks: int = 2, use_stage2_continuation_prompt: bool = False,
                             use_extended_formula_titles: bool = False,
                             block_closed_non_formula: bool = False) -> dict:
    """Run or reuse stage 1, then request only the eligible leading blocks.

    Returns stage calls/results, anchor, trigger diagnostics and merged result.
    The stage 2 protocol isolates undeclared references and enables the fixed
    derivation gate explicitly. Exceptions in stage 2 preserve stage 1.
    """
    blocks = _ordered(target_blocks)
    preceding_half_leaves = list(preceding_half_leaves)
    refs = [b.block_ref for b in blocks]
    if stage1_result is None:
        if stage1_call is None:
            stage1_call = extract_candidates(blocks, refs, client=client, isolate_undeclared_refs=True)
        elif stage1_call.get('error') == 'invalid_protocol' and stage1_call.get('raw_output'):
            isolated = []
            try:
                output = parse_output(stage1_call['raw_output'], isolate_undeclared_refs=True, _isolated=isolated)
            except (ValueError, TypeError):
                pass
            else:
                stage1_call = {**stage1_call, 'error': '', 'output': output,
                               'diagnostics': {**(stage1_call.get('diagnostics') or {}),
                                               'isolated_relations': isolated}}
        stage1_result = validate_candidates(blocks, refs, stage1_call, is_demo=is_demo,
                                            isolate_undeclared_refs=True)
    anchor = resolve_active_prior_anchor(preceding_half_leaves, max_tail_blocks=max_tail_blocks,
                                         use_extended_formula_titles=use_extended_formula_titles,
                                         block_closed_non_formula=block_closed_non_formula)
    detection = detect_page_top_continuation(blocks, stage1_result,
                                              use_extended_formula_titles=use_extended_formula_titles,
                                              block_closed_non_formula=block_closed_non_formula, anchor=anchor)
    stage2_call = stage2_result = None
    context = build_stage2_context_blocks(anchor)
    attempted = bool(detection['should_trigger'] and anchor.active and context and stage1_result.status != 'failure')
    if attempted:
        # The gate requires that the real preceding leaf ended at the title;
        # trimming context must not manufacture adjacency.
        prior_body = [b for b in _ordered(preceding_half_leaves[-1].blocks)
                      if b.text and b.kind not in {'table_cell', 'small_column_evidence'}]
        fixed_adjacent = bool(anchor.distance_half_leaves == 1 and prior_body and
                              anchor.title_blocks and prior_body[-1].block_ref == anchor.title_blocks[-1].block_ref)
        try:
            leading, leading_refs = detection['leading_blocks'], detection['leading_refs']
            kwargs = ({"system_prompt_addendum": STAGE2_CONTINUATION_PROMPT_ADDENDUM}
                      if use_stage2_continuation_prompt else {})
            stage2_call = extract_candidates(leading, leading_refs, client=client, context_blocks=context,
                                             target_page_id=leading[0].page_id, isolate_undeclared_refs=True, **kwargs)
            stage2_result = validate_candidates(leading, leading_refs, stage2_call, is_demo=is_demo,
                                                context_blocks=context, target_page_id=leading[0].page_id,
                                                isolate_undeclared_refs=True, allow_fixed_derivation=fixed_adjacent,
                                                reject_pronoun_anchors=True)
        except Exception as exc:
            stage2_result = ValidationResult('failure', error=f'{type(exc).__name__}: {exc}')
    merged = merge_two_stage_results(stage1_result, stage2_result, allowed_stage2_target_refs=detection['leading_refs'])
    return {'stage1_call': stage1_call, 'stage1_result': stage1_result, 'anchor': anchor,
            'detection': detection, 'stage2_attempted': attempted, 'stage2_context_blocks': context,
            'stage2_call': stage2_call, 'stage2_result': stage2_result, 'result': merged}
