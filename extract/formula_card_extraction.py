"""Opt-in formula-card extraction with source-anchored compilation."""
from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from typing import Any

from app.schemas import Entity, Triple, source_hash_of
from extract.llm_extraction import build_input
from extract.llm_local import LocalLLMExtractor
from extract.llm_validate import (ValidationResult, is_pronoun_formula_name,
    is_administration_dose_context, is_corrupted_dose_text)
from extract.two_stage_continuation import (resolve_active_prior_anchor, detect_page_top_continuation,
    build_stage2_context_blocks, merge_two_stage_results, _CLOSURE, _extended_title,
    _INGREDIENT_PREFIX, _WEAK_SUFFIX)
from extract.schema import HERBS
from ocr.normalize import find_normalized_spans, normalize_text


def _is_non_formula_title(name: str) -> bool:
    name = normalize_text(name)
    return bool(name and (name in HERBS or (
        _INGREDIENT_PREFIX.match(name) and name[-1] in _WEAK_SUFFIX
        and not any(char in name for char in '汤湯丸散丹饮飲膏煎锭錠圆圓方'))))

@dataclass
class EvidenceSpan:
    """记录原文中可定位的证据片段。"""

    page_id: str
    block_ref: str
    line_id: str
    start: int
    end: int
    quote: str
    bbox: list
    source_hash: str

    def to_dict(self):
        return asdict(self)


@dataclass
class FormulaAttributeRecord:
    """记录方剂属性及其原文证据。"""

    entry_id: str
    kind: str
    text: str
    raw_text: str
    evidence: EvidenceSpan

    def to_dict(self):
        return asdict(self)


@dataclass
class FormulaInstanceRecord:
    """记录方剂实例及其属性。"""

    entry_id: str
    formula_name: str
    raw_formula_name: str
    is_continuation: bool
    evidence: EvidenceSpan
    book: str = ''
    volume: str = ''
    half_leaf: str = ''
    attributes: list[FormulaAttributeRecord] = field(default_factory=list)

    def __post_init__(self):
        if not self.half_leaf:
            self.half_leaf = self.evidence.page_id

    def to_dict(self):
        return asdict(self)


@dataclass
class SharedHerbRecord:
    """记录方剂中的药味及剂量证据。"""

    occurrence_id: str
    entry_id: str
    formula_name: str
    raw_herb: str
    herb_name: str
    herb_evidence: EvidenceSpan
    canonical_herb_candidate: str = ''
    processing: str = ''
    processing_evidence: EvidenceSpan | None = None
    condition: str = ''
    condition_evidence: EvidenceSpan | None = None
    raw_dose: str = ''
    resolved_dose: str = ''
    dose_mode: str = 'missing'
    shared_group_id: str = ''
    dose_status: str = '待核'
    dose_candidates: list[dict[str, Any]] = field(default_factory=list)
    dose_conflict_reason: str = ''
    absence_basis: str = ''
    absence_evidence: dict[str, Any] | None = None
    dose_evidence: EvidenceSpan | None = None
    shared_dose_expr: str = ''
    shared_dose_evidence: EvidenceSpan | None = None
    role: str = 'base'
    raw_condition: str = ''
    herb_candidate_source: str = ''
    herb_candidate_status: str = ''
    herb_candidate_confidence: float = 0.0
    herb_candidate_signals: list[str] = field(default_factory=list)
    canonical_dose_candidate: str = ''
    dose_candidate_source: str = ''
    dose_candidate_status: str = ''

    def to_dict(self):
        return asdict(self)


def evidence_span_from_dict(d):
    """从快照重建证据位置。"""
    if d is None or isinstance(d, EvidenceSpan):
        return d
    return EvidenceSpan(**{k: d.get(k, v) for k, v in {
        'page_id': '', 'block_ref': '', 'line_id': '', 'start': 0,
        'end': 0, 'quote': '', 'bbox': [], 'source_hash': ''}.items()})


def formula_record_from_dict(d):
    """从快照重建方剂及其属性记录。"""
    data = dict(d)
    data['evidence'] = evidence_span_from_dict(data.get('evidence'))
    data['attributes'] = [FormulaAttributeRecord(**{**a, 'evidence': evidence_span_from_dict(a.get('evidence'))}) for a in data.get('attributes', [])]
    return FormulaInstanceRecord(**data)


def herb_record_from_dict(d):
    """从快照重建药味及其可选证据。"""
    if isinstance(d, SharedHerbRecord):
        return d
    data = dict(d)
    for key in ('herb_evidence', 'processing_evidence', 'condition_evidence', 'dose_evidence', 'shared_dose_evidence'):
        if key in data:
            data[key] = evidence_span_from_dict(data[key])
    return SharedHerbRecord(**data)


FORMULA_CARD_PROMPT_VERSION = "tcm-formula-card-prompt-2.0"
def _obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
_S = {"type": "string"}
def _arr(item):
    return {"type": "array", "items": item}
_FIELD = _obj({"text": _S, "line_id": _S})
FORMULA_CARD_SCHEMA = _obj({"formulas": _arr(_obj({
    "formula_name": _S, "is_continuation": {"type": "boolean"}, "name_line_id": _S,
    "indications": _arr(_FIELD), "effects": _arr(_FIELD), "contraindications": _arr(_FIELD),
    "ingredients": _arr(_obj({"herb": _S, "dose": _S, "canonical_herb_candidate": _S, "canonical_dose_candidate": _S, "shared_dose_expr": _S, "line_id": _S, "dose_line_id": _S, "condition": _S}))})),
    "non_formula_items": _arr(_obj({"text": _S, "kind": {"type": "string", "enum": ["treatise", "note"]}, "line_id": _S})),
    "unresolved": _arr(_S)})
FORMULA_CARD_SYSTEM_PROMPT = """herb（原文 raw_herb）和 dose（原文 raw_dose）必须严格逐字照抄各自对应 line_id 的 OCR 原文子串，严禁改字、补字或纠正错字。canonical_herb_candidate 与 canonical_dose_candidate 仅在原文高度疑似 OCR 错字时填写规范候选，不含炮制，不跨字吞噬；原文无误时一律填写空字符串 ""。
从古籍 OCR 原文抽取方剂卡片，严格按提供的 JSON Schema 返回，所有 line_id 指向原文块，不补写知识。
没有依据时严禁编造前序方名；非方剂论述、本草考证、灸法杂谈放 non_formula_items，不得硬塞到前序方剂。
is_continuation 仅限 Stage-2 续接模式，须提供有效前序锚点且目标块已截断；name_line_id 引用上下文前序方名块，formula_name 严禁此方、前方、又方、本方等代词。普通模式必须为 false。
古籍无标点长主治或功效句须逐条拆为原子病证或功效短语，去掉治、主治、专治、方治等引导词；每条必须是原文逐字连续子串。例如“治痈疽发背肿毒疼痛”拆为 ["痈疽", "发背", "肿毒", "疼痛"]。
按原文阅读顺序逐味完整列出 ingredients；herb、dose、shared_dose_expr 均须直接取自对应 line_id 原文子串，不自行改字补字。煎煮溶剂如“水二钟”不作为药材。
contraindications 仅放明确忌口或禁忌，如“忌生冷”；一般减量或服法说明不放入其中。
保留一体药名如炙甘草、熟地黄、川附子、生黄芪；剥离后置去皮、酒洗、炒、去芦、另研等动作及括号夹注。
独立剂量放 dose；该味后有各二钱、俱五钱、余各一钱、已上各五钱、各等分等共用剂量时，将原文完整短语放 shared_dose_expr，dose 可空或写该短语，由程序展开。多组共享剂量在各组末味标注，不可跨组。每服二钱、每服一二钱、吹鼻些须等整方服量严禁填入药味 dose 或 shared_dose_expr。剂量另行时用 dose_line_id 指向剂量行；条件加减的原文条件填 condition，无则留空。无法确定的内容放 unresolved。"""
FORMULA_CARD_STAGE2_ADDENDUM = """这是 Stage-2 续接模式：目标块已截断，仅有上下文中明确前序方名且确实续接时使用 is_continuation=true；name_line_id 指向该方名上下文块。新条目、闭合后的论述不应挂接。"""

_PREFIX = re.compile(r'^(?:已上各|以上各|其餘各|其余各|餘各|余各|餘並|餘并|余並|余并|已上|以上|各|俱|並|并)')
_SHARED = re.compile(r'各|俱|並|并|已上|以上|等分')
_REMAINDER = re.compile(r'余|餘|已上|以上')
_DOSE_VALUE = re.compile(r'^(?:等分|[一二三四五六七八九十百千零〇半\d]+(?:两|兩|钱|錢|分|厘|釐|枚|片|升|合|斤|勺|盏|盞|钟|鍾|铢|銖)(?:[一二三四五六七八九十百\d]+(?:钱|錢|分|厘))?半?)$')
_DOSE_QUANTITY = re.compile(r'[一二三四五六七八九十百千零〇半\d]+(?:两|兩|钱|錢|分|厘|釐|枚|片|升|合|斤|勺|盏|盞|钟|鍾|铢|銖)')
_TRIM = ' \t\r\n，,。；;：:、'
_PROCESSING = sorted(('製', '制', '炮', '炒', '炙', '煨', '酒洗', '酒炒', '酒製', '酒制', '蜜炙', '麩炒', '麸炒', '去皮', '去皮尖', '去皮核', '去心', '去核', '去尖', '去蘆', '去芦', '去梗', '去毛', '去油', '另研', '生用', '炒用', '炙用', '研末'), key=len, reverse=True)


def split_processing_from_dose(dose: str) -> tuple[str, str]:
    """仅在剩余文本是完整剂量时拆出前后炮制修饰。"""
    text, prefix, suffix = dose, '', ''
    while text:
        part = next((p for p in _PROCESSING if text.startswith(p)), None)
        if not part:
            break
        prefix += part
        text = text[len(part):]
    while text:
        part = next((p for p in _PROCESSING if text.endswith(p)), None)
        if not part:
            break
        suffix = part + suffix
        text = text[:-len(part)]
    if (prefix or suffix) and _DOSE_VALUE.fullmatch(normalize_text(text)):
        return prefix + suffix, text
    return '', dose


def clean_shared_dose_expr(expr: str) -> str:
    text = str(expr or '').strip(_TRIM)
    while True:
        new = _PREFIX.sub('', text, count=1).strip(_TRIM)
        if new == text:
            break
        text = new
    if len(text) <= 6 and text.endswith('等分') and not _DOSE_QUANTITY.search(text[:-2]):
        return '等分'
    processing, clean = split_processing_from_dose(text)
    return text if processing or _DOSE_VALUE.fullmatch(text) else ''

def expand_shared_doses(ingredients: list[dict]) -> list[dict]:
    items = deepcopy(ingredients)
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        expr = item.get('shared_dose_expr') or ''
        dose = item.get('dose') or ''
        if not expr and isinstance(dose, str) and _SHARED.search(dose):
            expr = dose
            item['shared_dose_expr'] = expr
            item['dose'] = ''
        elif expr and dose == expr:
            item['dose'] = ''
        if not expr:
            continue
        clean = clean_shared_dose_expr(expr)
        if not clean:
            item['_invalid_shared_dose_expr'] = expr
            continue
        def fill(x):
            if isinstance(x, dict) and not x.get('dose'):
                x['dose'] = clean
                x['_dose_line_id'] = item.get('line_id', '')
                x['_dose_quote_expr'] = expr
        if _REMAINDER.search(expr):
            for x in items[:i + 1]:
                fill(x)
        else:
            fill(item)
            for j in range(i - 1, -1, -1):
                if not isinstance(items[j], dict) or items[j].get('dose') or items[j].get('_invalid_shared_dose_expr'):
                    break
                fill(items[j])
    return items

_SUFFIXES = sorted(['去皮尖','去皮核','去皮','去心','去核','去尖','去蘆','去芦','去梗','去毛','去油','酒洗','酒炒','酒製','酒制','蜜炙','麩炒','麸炒','炒焦','炒黑','微炒','另研','生用','炒用','炙用','研末','炒','炮','炙'], key=len, reverse=True)
def clean_herb_name(name: str) -> str:
    text = re.sub(r'\([^)]*\)|（[^）]*）|\[[^]]*\]|【[^】]*】', '', name or '').strip(_TRIM)
    while True:
        suffix = next((s for s in _SUFFIXES if text.endswith(s) and len(text) > len(s)), None)
        if not suffix:
            return text.strip(_TRIM)
        text = text[:-len(suffix)].strip(_TRIM)

def split_atomic_clauses(text: str) -> list[str]:
    text = re.sub(r'^\s*(?:專治|专治|主治|方治|治)', '', text or '')
    parts = re.split(r'兼治|又治|并治|並治|[、；;及]', text)
    result = []
    for part in parts:
        part = part.strip(_TRIM)
        if len(part) >= 2 and part not in result:
            result.append(part)
    return result

def parse_formula_card_output(raw_text: str) -> dict:
    text = raw_text.strip()
    m = re.fullmatch(r'```(?:json)?\s*([\s\S]*?)\s*```', text, re.I)
    data = json.loads(m.group(1) if m else text)
    def defaults(obj, fields):
        if isinstance(obj, dict):
            for key, value in fields.items():
                if key not in obj:
                    obj[key] = deepcopy(value)
    defaults(data, {'formulas': [], 'non_formula_items': [], 'unresolved': []})
    if isinstance(data, dict) and isinstance(data.get('formulas'), list):
        for card in data['formulas']:
            defaults(card, {'is_continuation': False, 'indications': [], 'effects': [],
                            'contraindications': [], 'ingredients': []})
            if isinstance(card, dict) and isinstance(card.get('ingredients'), list):
                for ingredient in card['ingredients']:
                    defaults(ingredient, {'dose': '', 'shared_dose_expr': '', 'dose_line_id': '', 'condition': '', 'canonical_herb_candidate': '', 'canonical_dose_candidate': ''})
                    if isinstance(ingredient, dict):
                        for key in ('dose', 'shared_dose_expr', 'dose_line_id', 'condition', 'canonical_herb_candidate', 'canonical_dose_candidate'):
                            if ingredient[key] is None:
                                ingredient[key] = ''
    if isinstance(data, dict) and isinstance(data.get('non_formula_items'), list):
        for item in data['non_formula_items']:
            if isinstance(item, dict) and item.get('kind') not in ('treatise', 'note'):
                item['kind'] = 'note'
    def check(value, schema):
        typ = schema['type']
        if typ == 'object':
            if not isinstance(value, dict) or not set(schema['required']).issubset(value):
                raise ValueError('invalid object fields')
            for key in set(value) - set(schema['properties']):
                del value[key]
            for k, s in schema['properties'].items():
                if schema is FORMULA_CARD_SCHEMA and k == 'unresolved':
                    if not isinstance(value[k], list) or any(not isinstance(x, (str, dict)) for x in value[k]):
                        raise ValueError('invalid unresolved')
                else:
                    check(value[k], s)
        elif typ == 'array':
            if not isinstance(value, list): raise ValueError('invalid array')
            for item in value: check(item, schema['items'])
        elif typ == 'boolean':
            if not isinstance(value, bool): raise ValueError('invalid boolean')
        elif not isinstance(value, str) or ('enum' in schema and value not in schema['enum']):
            raise ValueError('invalid string')
    check(data, FORMULA_CARD_SCHEMA)
    return data

_DOSE_HARD_BOUNDARY = re.compile(
    r'水[一二三四五六七八九十百半\d]+[鍾钟盞盏碗杯升合斗]煎|煎至|水煎|每服|每用|溫服|温服|食前服|食遠服|食远服|右作一服|右[為为](?:細|细|粗)?末|上[為为](?:細|细|粗)?末|研末|為末|为末')


def _has_hard_boundary_between(ordered, loc_a, loc_b, extra_title_positions):
    """检查两个位置之间的制法、服法和其他方题。"""
    indices = {block.block_ref: i for i, block in enumerate(ordered)}
    if not loc_a or not loc_b or loc_a['block_ref'] not in indices or loc_b['block_ref'] not in indices:
        return True
    a, b = indices[loc_a['block_ref']], indices[loc_b['block_ref']]
    if (a, loc_a['end']) > (b, loc_b['start']):
        return True
    for index in range(a, b + 1):
        block = ordered[index]
        start = loc_a['end'] if index == a else 0
        end = loc_b['start'] if index == b else len(block.text)
        text = block.text[start:end]
        if _DOSE_HARD_BOUNDARY.search(text) or _CLOSURE.search(text):
            return True
        if index != a and _extended_title(ordered, index):
            title_start = len(block.text) - len(block.text.lstrip())
            if start <= title_start < end:
                return True
        if any(pos['block_ref'] == block.block_ref and start <= pos['start'] < end
               for pos in extra_title_positions):
            return True
    return False


def compile_formula_cards(data, target_blocks, *, context_blocks=None, allow_continuation=False, is_demo=False):
    """Compile individually verified items; never emit a relation without source spans."""
    targets, context = list(target_blocks), list(context_blocks or [])
    entities, triples, unresolved = [], [], []
    formula_records, herb_records = [], []
    if not isinstance(data, dict):
        return ValidationResult('failure', error='invalid_protocol')
    for item in data.get('unresolved', []) if isinstance(data.get('unresolved', []), list) else []:
        if isinstance(item, dict):
            item = deepcopy(item)
            item.setdefault('reason', '')
            unresolved.append(item)
        else:
            unresolved.append({'reason': str(item), 'block_ref': '', 'evidence': []})
    def audit(reason, item):
        unresolved.append({'reason': reason, 'candidate': deepcopy(item)})
    def locate_spans(blocks, line, value, bounds=None):
        matches = [b for b in blocks if b.line_id == line or b.block_ref == line]
        if len(matches) != 1 or not isinstance(value, str) or not value:
            return []
        b = matches[0]
        spans = find_normalized_spans(b.text, value)
        if bounds is not None:
            spans = [s for s in spans if bounds[0] <= s[1] and s[2] <= bounds[1]]
        return [{'page_id': b.page_id, 'bbox': list(b.bbox), 'line_id': b.line_id,
                 'block_ref': b.block_ref, 'source_hash': b.source_hash, 'quote': quote,
                 'start': start, 'end': end} for quote, start, end in spans]
    def locate(blocks, line, value, bounds=None):
        spans = locate_spans(blocks, line, value, bounds)
        return spans[0] if spans else None
    def entity(name, typ, loc, entry):
        obj = Entity(page_id=loc['page_id'], bbox=loc['bbox'], line_id=loc['line_id'], quote=loc['quote'],
                     source_hash=loc['source_hash'], block_ref=loc['block_ref'], name=normalize_text(name), value=name,
                     type=typ, extractor='formula_card', is_demo=is_demo, entry_id=entry, evidence=[loc])
        if not any((e.entry_id,e.name,e.type,e.evidence) == (obj.entry_id,obj.name,obj.type,obj.evidence) for e in entities): entities.append(obj)
    def relation(head, rel, tail, sub, loc, entry, condition='', condition_loc=None):
        triples.append(Triple(page_id=loc['page_id'], bbox=loc['bbox'], line_id=loc['line_id'], quote=loc['quote'],
            source_hash=loc['source_hash'], head=normalize_text(head), relation=rel, tail=normalize_text(tail),
            evidence_refs=[loc['block_ref']], subject_rule='same_line' if sub['block_ref'] == loc['block_ref'] else 'carry',
            is_demo=is_demo, entry_id=entry, qualifier=condition, subject_evidence=[sub], relation_evidence=[loc], condition_evidence=[condition_loc] if condition_loc else []))
    for card in data.get('formulas', []):
        if not isinstance(card, dict):
            audit('invalid_formula', card); continue
        name = card.get('formula_name', '')
        continuation = card.get('is_continuation', False)
        if not isinstance(name, str) or not name or is_pronoun_formula_name(name) or _is_non_formula_title(name) or not isinstance(continuation, bool):
            audit('invalid_formula_name', card); continue
        anchor = locate(context if continuation and allow_continuation else ([] if continuation else targets), card.get('name_line_id'), name)
        if not anchor:
            audit('invalid_formula_anchor', card); continue
        span = f"{anchor['block_ref']}:{anchor['start']}:{anchor['end']}"
        entry = 'entry-' + source_hash_of(anchor['page_id'], normalize_text(name), span)
        formula_record = next((record for record in formula_records if record.entry_id == entry), None)
        if formula_record is None:
            formula_record = FormulaInstanceRecord(entry, normalize_text(name), anchor['quote'], continuation, EvidenceSpan(**anchor))
            formula_records.append(formula_record)
        entity(name, '方剂', anchor, entry)
        ordered = sorted(targets, key=lambda b: (b.reading_order, b.line_id, b.block_ref))
        cutoff = None
        if continuation:
            closed = False
            for index, b in enumerate(ordered):
                start = 0
                if not closed:
                    match = _CLOSURE.search(b.text)
                    if not match:
                        continue
                    closed = True
                    start = match.end()
                match = re.search(r'^\s*(?:主|專|专)?治', b.text[start:], re.MULTILINE)
                if match:
                    cutoff = (index, start + match.start())
                    break
        def before_closure(loc):
            if not continuation or cutoff is None or not loc: return bool(loc)
            index = next((i for i, b in enumerate(ordered) if b.block_ref == loc['block_ref']), -1)
            return index >= 0 and (index < cutoff[0] or (index == cutoff[0] and loc['end'] <= cutoff[1]))
        for field, typ in [('indications','主治'), ('effects','功效'), ('contraindications','禁忌')]:
            for item in card.get(field, []):
                if not isinstance(item, dict) or not isinstance(item.get('text'), str):
                    audit('invalid_field', item); continue
                clauses = split_atomic_clauses(item['text'])
                if not clauses: audit('invalid_clause', item)
                for clause in clauses:
                    loc = locate(targets, item.get('line_id'), clause)
                    if not before_closure(loc): audit('unanchored_clause', {'field': field, **item, 'clause': clause}); continue
                    attribute = FormulaAttributeRecord(entry, typ, clause, item['text'], EvidenceSpan(**loc))
                    if not any((a.kind, a.text, a.evidence.block_ref, a.evidence.start, a.evidence.end) ==
                               (typ, clause, loc['block_ref'], loc['start'], loc['end']) for a in formula_record.attributes):
                        formula_record.attributes.append(attribute)
                    entity(clause, typ, loc, entry); relation(name, typ, clause, anchor, loc, entry)
        ingredients = card.get('ingredients', [])
        if not isinstance(ingredients, list):
            audit('invalid_ingredients', ingredients); continue
        # 编译阶段保留每个共享组的末味；公开展开函数继续保持原有语义。
        expanded = deepcopy(ingredients)
        for candidate in expanded:
            if not isinstance(candidate, dict):
                continue
            expr = candidate.get('shared_dose_expr') or ''
            dose = candidate.get('dose') or ''
            if not expr and isinstance(dose, str) and _SHARED.search(dose):
                expr = dose
                candidate['shared_dose_expr'] = expr
                candidate['dose'] = ''
            elif expr and dose == expr:
                candidate['dose'] = ''
            if expr and not clean_shared_dose_expr(expr):
                candidate['_invalid_shared_dose_expr'] = expr
        positions = []
        cursors = {}
        for candidate in expanded:
            if not isinstance(candidate, dict):
                positions.append(None); continue
            herb_name = clean_herb_name(candidate.get('herb', '')) if isinstance(candidate.get('herb', ''), str) else ''
            line = candidate.get('line_id')
            spans = locate_spans(targets, line, herb_name)
            later = [span for span in spans if span['start'] >= cursors.get(span['block_ref'], 0)]
            position = later[0] if later else (spans[0] if len(spans) == 1 else None)
            positions.append(position)
            if position:
                cursors[position['block_ref']] = position['end']
        extra_title_positions = []
        for other in data.get('formulas', []):
            if not isinstance(other, dict) or other is card:
                continue
            other_anchor = locate(targets, other.get('name_line_id'), other.get('formula_name'))
            if other_anchor:
                extra_title_positions.append(other_anchor)
        for owner, candidate in enumerate(expanded):
            if not isinstance(candidate, dict) or not candidate.get('shared_dose_expr') or candidate.get('_invalid_shared_dose_expr'):
                continue
            expr = candidate['shared_dose_expr']
            clean = clean_shared_dose_expr(expr)
            members = [owner] if not candidate.get('dose') else []
            for j in range(owner - 1, -1, -1):
                previous = expanded[j]
                if (not isinstance(previous, dict) or previous.get('_invalid_shared_dose_expr')
                        or _has_hard_boundary_between(ordered, positions[j], positions[j + 1], extra_title_positions)):
                    break
                if previous.get('dose') or previous.get('shared_dose_expr') or previous.get('_shared_owner') is not None:
                    if _REMAINDER.search(expr):
                        continue
                    break
                members.append(j)
            for j in members:
                expanded[j]['dose'] = clean
                expanded[j]['_dose_quote_expr'] = expr
                expanded[j]['_shared_owner'] = owner
                expanded[j]['_dose_line_id'] = candidate.get('dose_line_id') or candidate.get('line_id')
        shared_locations = {}
        for item_index, item in enumerate(expanded):
            if not isinstance(item, dict): audit('invalid_ingredient', item); continue
            herb = clean_herb_name(item.get('herb', '')) if isinstance(item.get('herb', ''), str) else ''
            loc = positions[item_index]
            if not before_closure(loc):
                audit('unanchored_herb', item); continue
            dose_line = item.get('_dose_line_id') or item.get('dose_line_id') or item.get('line_id')
            condition = item.get('condition') or ''
            condition_loc = next((found for line in dict.fromkeys([item.get('line_id'), dose_line]) if (found := locate(targets, line, condition)) and before_closure(found)), None)
            qualifier = condition if condition_loc else ''
            record = SharedHerbRecord(
                occurrence_id='occ-' + source_hash_of(entry, loc['block_ref'], str(loc['start']), str(loc['end']), qualifier),
                entry_id=entry, formula_name=normalize_text(name), raw_herb=loc['quote'],
                herb_name=normalize_text(herb), herb_evidence=EvidenceSpan(**loc), condition=qualifier,
                condition_evidence=EvidenceSpan(**condition_loc) if condition_loc else None,
                role='addition' if condition_loc else ('addition_pending' if condition else 'base'),
                raw_condition=condition)
            from extract.canonical_candidates import evaluate_herb_candidate, evaluate_dose_candidate
            herb_candidate = item.get('canonical_herb_candidate') or ''
            if herb_candidate:
                source_block = next(b for b in targets if b.block_ref == loc['block_ref'])
                verdict = evaluate_herb_candidate(record.raw_herb, herb_candidate, source='model_d2',
                                                  block_text=source_block.text, span=(loc['start'], loc['end']))
                if verdict['accepted']:
                    record.canonical_herb_candidate = herb_candidate
                    record.herb_candidate_source = verdict['source']
                    record.herb_candidate_status = verdict['status']
                    record.herb_candidate_signals = verdict['signals']
                else:
                    audit('rejected_canonical_herb_candidate', {'item': item, 'guard_reason': verdict['reason']})
            dose_candidate = item.get('canonical_dose_candidate') or ''
            if dose_candidate:
                verdict = evaluate_dose_candidate(item.get('dose') or '', dose_candidate, source='model_d2')
                if verdict['accepted'] and item.get('dose'):
                    record.canonical_dose_candidate = dose_candidate
                    record.dose_candidate_source = 'model_d2'
                    record.dose_candidate_status = '待核'
                else:
                    audit('rejected_canonical_dose_candidate', {'item': item, 'guard_reason': verdict['reason']})
            herb_records.append(record)
            raw_name = item.get('herb', '')
            if isinstance(raw_name, str) and raw_name.startswith(herb):
                suffix = raw_name[len(herb):]
                suffix_spans = locate_spans(targets, item.get('line_id'), suffix) if suffix else []
                suffix_loc = next((s for s in suffix_spans if s['block_ref'] == loc['block_ref'] and s['start'] == loc['end']), None)
                if suffix_loc:
                    record.processing = suffix_loc['quote']
                    record.processing_evidence = EvidenceSpan(**suffix_loc)
            if condition and not condition_loc:
                record.dose_conflict_reason = 'unanchored_condition'
                audit('unanchored_condition', item)
                continue
            entity(herb, '药材', loc, entry); relation(name, '组成', herb, anchor, loc, entry, qualifier, condition_loc)
            def reject_dose(reason, value, evidence=None):
                record.dose_conflict_reason = reason
                record.dose_candidates.append({'dose': value, 'reason': reason, 'evidence': evidence})
            if item.get('_invalid_shared_dose_expr'):
                audit('invalid_shared_dose', item)
                reject_dose('invalid_shared_dose', item['_invalid_shared_dose_expr'])
            dose = item.get('dose') or ''
            if not dose: continue
            expr = item.get('_dose_quote_expr')
            record.dose_mode = 'shared' if expr else 'independent'
            target = next((b for b in ordered if b.line_id == dose_line or b.block_ref == dose_line), None)
            owner_index = item.get('_shared_owner', item_index)
            search_loc = positions[owner_index] if expr else loc
            herb_index = next((i for i, b in enumerate(ordered) if search_loc and b.block_ref == search_loc['block_ref']), -1)
            target_index = ordered.index(target) if target in ordered else -1
            next_loc = next((p for p in positions[owner_index + 1:] if p), None)
            next_index = next((i for i, b in enumerate(ordered) if next_loc and b.block_ref == next_loc['block_ref']), len(ordered))
            start = search_loc['end'] if search_loc and target_index == herb_index else 0
            end = len(target.text) if target else 0
            if next_loc and target_index == next_index and next_loc['start'] >= start:
                end = min(end, next_loc['start'])
            if target:
                stops = [m.start() for pattern in (_DOSE_HARD_BOUNDARY, _CLOSURE) if (m := pattern.search(target.text, start))]
                stops += [pos['start'] for pos in extra_title_positions
                          if pos['block_ref'] == target.block_ref and pos['start'] >= start]
                if target_index != herb_index and _extended_title(ordered, target_index):
                    stops.append(len(target.text) - len(target.text.lstrip()))
                if stops:
                    end = min(end, *stops)
            if herb_index < 0 or target_index < herb_index or target_index > next_index:
                end = start
            if target and target_index > herb_index and search_loc:
                target_start = dict(search_loc, block_ref=target.block_ref, start=0, end=0)
                if _has_hard_boundary_between(ordered, search_loc, target_start, extra_title_positions):
                    end = start
            if expr and owner_index not in shared_locations:
                shared_locations[owner_index] = locate_spans(targets, dose_line, expr, (start, end))
            expr_spans = shared_locations[owner_index] if expr else []
            expr_loc = expr_spans[0] if len(expr_spans) == 1 else None
            if expr:
                record.shared_dose_expr = expr
                record.shared_dose_evidence = EvidenceSpan(**expr_loc) if expr_loc else None
            bounds = (expr_loc['start'], expr_loc['end']) if expr_loc else (start, end)
            dose_spans = locate_spans(targets, dose_line, dose, bounds=bounds) if not expr or expr_loc else []
            ambiguous = (len(expr_spans) > 1 or len(dose_spans) > 1) if expr else len(dose_spans) > 1
            if ambiguous:
                reason = 'ambiguous_shared_dose_location' if expr else 'ambiguous_dose_location'
                audit(reason, item)
                for candidate in (expr_spans if expr and len(expr_spans) > 1 else dose_spans):
                    reject_dose(reason, expr if expr else dose, candidate)
                continue
            dose_loc = dose_spans[0] if len(dose_spans) == 1 else None
            processing, clean_dose = split_processing_from_dose(dose)
            if processing and (not expr or expr_loc):
                part_bounds = (dose_loc['start'], dose_loc['end']) if dose_loc else bounds
                clean_spans = locate_spans(targets, dose_line, clean_dose, part_bounds)
                proc_spans = locate_spans(targets, dose_line, processing, part_bounds)
                if (len(clean_spans) == len(proc_spans) == 1 and
                        ((dose.startswith(processing) and proc_spans[0]['end'] <= clean_spans[0]['start']) or
                         (dose.endswith(processing) and clean_spans[0]['end'] <= proc_spans[0]['start']))):
                    record.processing = proc_spans[0]['quote']
                    record.processing_evidence = EvidenceSpan(**proc_spans[0])
                    dose, dose_loc = clean_dose, clean_spans[0]
            if not before_closure(dose_loc) or (expr and not expr_loc):
                rejected = locate_spans(targets, dose_line, dose)
                administration = next((candidate for candidate in rejected if target and is_administration_dose_context(target.text, candidate['start'], candidate['end'])), None)
                reason = 'administration_dose_not_ingredient' if administration else 'unanchored_dose'
                audit(reason, item); reject_dose(reason, dose, administration); continue
            block = next(b for b in targets if b.block_ref == dose_loc['block_ref'])
            if is_administration_dose_context(block.text, dose_loc['start'], dose_loc['end']):
                audit('administration_dose_not_ingredient', item); reject_dose('administration_dose_not_ingredient', dose, dose_loc); continue
            if is_corrupted_dose_text(dose):
                audit('corrupted_dose_ocr_suspect', item); reject_dose('corrupted_dose_ocr_suspect', dose, dose_loc); continue
            if expr:
                record.shared_group_id = 'shared-' + source_hash_of(entry, expr_loc['block_ref'], str(expr_loc['start']), str(expr_loc['end']))
            record.raw_dose = dose_loc['quote']
            record.resolved_dose = dose
            record.dose_status = '已识别'
            record.dose_evidence = EvidenceSpan(**dose_loc)
            entity(dose, '剂量', dose_loc, entry); relation(herb, '剂量', dose, loc, dose_loc, entry, qualifier, condition_loc)
    from extract.two_stage_continuation import merge_herb_records
    herb_records = merge_herb_records([], herb_records)
    return ValidationResult('success_with_results' if entities or triples else 'success_empty', entities, triples, unresolved, formula_records=formula_records, herb_records=herb_records)

def extract_formula_card_candidates(blocks, target_refs, *, client=None, context_blocks=None, target_page_id=None, is_continuation_stage=False):
    payload = build_input(blocks, target_refs, context_blocks=context_blocks, target_page_id=target_page_id)
    payload['prompt_version'] = FORMULA_CARD_PROMPT_VERSION
    payload['protocol'] = FORMULA_CARD_SCHEMA
    prompt = FORMULA_CARD_SYSTEM_PROMPT + ('\n' + FORMULA_CARD_STAGE2_ADDENDUM if is_continuation_stage else '')
    client = client or LocalLLMExtractor()
    result = client.chat_result([{'role':'system','content':prompt}, {'role':'user','content':json.dumps(payload, ensure_ascii=False)}], FORMULA_CARD_SCHEMA)
    diagnostics = {k:getattr(result,k,None) for k in ('finish_reason','response_model','completion_tokens','reasoning_tokens','content_length')}
    if result.error:
        return {'error':result.error,'status':result.status,'output':None,'raw_output':None,'diagnostics':diagnostics}
    secret = os.environ.get('TCM_LLM_API_KEY', '')
    raw = result.content.replace(secret, '[redacted]') if secret else result.content
    try: output = parse_formula_card_output(result.content)
    except (ValueError, TypeError):
        return {'error':'invalid_protocol','status':result.status,'output':None,'raw_output':raw,'diagnostics':diagnostics}
    return {'error':'','status':result.status,'output':output,'raw_output':raw,'diagnostics':diagnostics}

def apply_cross_page_shared_dose(anchor, stage2_result, target_blocks, *, prior_herb_records=None):
    """仅在两端原文和未闭合药味组均可唯一核验时记录跨页补给。"""
    if not anchor.active or anchor.closed_in_prior or anchor.distance_half_leaves != 1 or not stage2_result or stage2_result.status == 'failure':
        return []
    continuations = [f for f in stage2_result.formula_records if f.is_continuation
                     and f.evidence.block_ref in {b.block_ref for b in anchor.title_blocks}]
    if len(continuations) != 1:
        return []
    formula = continuations[0]
    ordered = sorted(target_blocks, key=lambda b: (b.reading_order, b.line_id, b.block_ref))
    first = next((b for b in ordered if b.text.strip()), None)
    if first is None:
        return []
    phrase = first.text.strip().strip('，,。；; ')
    if not re.fullmatch(r'(?:已上|以上|右)?各(?:等分|[一二三四五六七八九十百半兩两\d]+(?:錢|钱|兩|两|分|斤|枚|片|升|合))', phrase):
        return []
    spans = find_normalized_spans(first.text, phrase)
    if (len(spans) != 1 or sum(len(find_normalized_spans(b.text, phrase)) for b in ordered) != 1
            or is_administration_dose_context(first.text, spans[0][1], spans[0][2]) or is_corrupted_dose_text(phrase)):
        return []
    dose = clean_shared_dose_expr(phrase)
    if not dose:
        return []
    tail = anchor.tail_context_blocks
    if not tail:
        return []
    # 仅接受完整的药名列表；任何剂量、制法、残字或不可识别内容都使整组待核。
    from extract.schema import HERBS
    evidence = []
    prior_occurrence_ids = []
    if prior_herb_records:
        records = [herb_record_from_dict(h) for h in prior_herb_records]
        group = []
        tail = sorted(tail, key=lambda b: (b.reading_order, b.line_id, b.block_ref))
        last = tail[-1]
        next_loc = {'block_ref': last.block_ref, 'start': len(last.text), 'end': len(last.text)}
        for h in reversed(records):
            if h.entry_id != formula.entry_id or h.dose_status == '已识别' or h.dose_mode == 'shared' or h.raw_dose or h.resolved_dose or h.dose_evidence or h.shared_dose_expr or h.shared_group_id:
                break
            span = h.herb_evidence
            loc = {'block_ref': span.block_ref, 'start': span.start, 'end': span.end}
            if _has_hard_boundary_between(tail, loc, next_loc, []):
                break
            group.append(h)
            next_loc = loc
        for h in reversed(group):
            span = h.herb_evidence
            matches = [b for b in tail if b.block_ref == span.block_ref and b.page_id == span.page_id]
            if len(matches) != 1 or matches[0].text[span.start:span.end] != span.quote or not (0 <= span.start < span.end <= len(matches[0].text)):
                return []
            evidence.append(span.to_dict())
            prior_occurrence_ids.append(h.occurrence_id)
    else:
        if any(_DOSE_HARD_BOUNDARY.search(b.text) or _CLOSURE.search(b.text) or _extended_title(tail, i) for i, b in enumerate(tail)):
            return []
        for b in tail:
            parts = [x.strip() for x in re.split(r'[、，,；;。\s]+', b.text) if x.strip()]
            if not parts:
                continue
            for part in parts:
                if normalize_text(part) not in HERBS:
                    return []
                found = find_normalized_spans(b.text, part)
                if len(found) != 1:
                    return []
                quote, start, end = found[0]
                evidence.append(EvidenceSpan(b.page_id, b.block_ref, b.line_id, start, end, quote, list(b.bbox), b.source_hash).to_dict())
    if not evidence:
        return []
    quote, start, end = spans[0]
    dose_span = EvidenceSpan(first.page_id, first.block_ref, first.line_id, start, end, quote, list(first.bbox), first.source_hash)
    dose_matches = find_normalized_spans(quote, dose)
    if len(dose_matches) != 1:
        return []
    clean_quote, ds, de = dose_matches[0]
    clean_span = EvidenceSpan(first.page_id, first.block_ref, first.line_id, start + ds, start + de, clean_quote, list(first.bbox), first.source_hash)
    prior_page_id = evidence[0].get('page_id') or anchor.half_id
    return [{'candidate_id': 'xpsd-' + source_hash_of(prior_page_id, formula.entry_id, dose_span.block_ref, str(start), str(end)),
             'prior_page_id': prior_page_id, 'target_page_id': first.page_id,
             'entry_id': formula.entry_id, 'formula_name': formula.formula_name,
             'shared_dose_expr': quote, 'dose': dose, 'status': '待核',
             'prior_occurrence_ids': prior_occurrence_ids, 'prior_herb_evidence': evidence,
             'shared_dose_evidence': dose_span.to_dict(), 'dose_evidence': clean_span.to_dict()}]


def run_formula_card_two_stage_extraction(target_blocks, preceding_half_leaves, *, client=None, stage1_call=None, stage1_result=None, is_demo=False, max_tail_blocks=2, use_extended_formula_titles=True, block_closed_non_formula=True, prior_herb_records=None):
    blocks = sorted(target_blocks, key=lambda b:(b.reading_order,b.line_id,b.block_ref))
    preceding = list(preceding_half_leaves)
    refs = [b.block_ref for b in blocks]
    if stage1_result is None:
        if stage1_call is None: stage1_call = extract_formula_card_candidates(blocks, refs, client=client)
        if stage1_call.get('error') or not isinstance(stage1_call.get('output'), dict):
            stage1_result = ValidationResult('failure', error=stage1_call.get('error') or 'invalid_protocol')
        else: stage1_result = compile_formula_cards(stage1_call['output'], blocks, is_demo=is_demo)
    anchor = resolve_active_prior_anchor(preceding, max_tail_blocks=max_tail_blocks, use_extended_formula_titles=use_extended_formula_titles, block_closed_non_formula=block_closed_non_formula)
    detection = detect_page_top_continuation(blocks, stage1_result, use_extended_formula_titles=use_extended_formula_titles, block_closed_non_formula=block_closed_non_formula, anchor=anchor)
    context = build_stage2_context_blocks(anchor)
    attempted = bool(detection['should_trigger'] and anchor.active and context and stage1_result.status != 'failure')
    stage2_call = stage2_result = None
    if attempted:
        try:
            leading = detection['leading_blocks']
            stage2_call = extract_formula_card_candidates(leading, detection['leading_refs'], client=client, context_blocks=context, target_page_id=leading[0].page_id, is_continuation_stage=True)
            if stage2_call.get('error') or not isinstance(stage2_call.get('output'), dict):
                stage2_result = ValidationResult('failure', error=stage2_call.get('error') or 'invalid_protocol')
            else:
                output = deepcopy(stage2_call['output'])
                allowed_titles = {b.block_ref for b in anchor.title_blocks}
                rejected = []
                kept = []
                for card in output.get('formulas', []):
                    if card.get('is_continuation') and (normalize_text(card.get('formula_name','')) != normalize_text(anchor.title_text) or not any((b.line_id == card.get('name_line_id') or b.block_ref == card.get('name_line_id')) and b.block_ref in allowed_titles for b in context)):
                        rejected.append({'reason':'wrong_prior_anchor', 'candidate':card})
                    else: kept.append(card)
                output['formulas'] = kept
                stage2_result = compile_formula_cards(output, leading, context_blocks=context, allow_continuation=True, is_demo=is_demo)
                stage2_result.unresolved.extend(rejected)
        except Exception as exc:
            stage2_result = ValidationResult('failure', error=f'{type(exc).__name__}: {exc}')
    merged = merge_two_stage_results(stage1_result, stage2_result, allowed_stage2_target_refs=detection['leading_refs'])
    cross_page_shared_doses = apply_cross_page_shared_dose(anchor, stage2_result, detection['leading_blocks'], prior_herb_records=prior_herb_records)
    return {'cross_page_shared_doses': cross_page_shared_doses, 'stage1_call':stage1_call,'stage1_result':stage1_result,'anchor':anchor,'detection':detection,'stage2_attempted':attempted,'stage2_context_blocks':context,'stage2_call':stage2_call,'stage2_result':stage2_result,'result':merged}
