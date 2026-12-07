"""Opt-in formula-card extraction with source-anchored compilation."""
from __future__ import annotations

import json
import os
import re
from copy import deepcopy

from app.schemas import Entity, Triple, source_hash_of
from extract.llm_extraction import build_input
from extract.llm_local import LocalLLMExtractor
from extract.llm_validate import ValidationResult, is_pronoun_formula_name
from extract.two_stage_continuation import (resolve_active_prior_anchor, detect_page_top_continuation,
    build_stage2_context_blocks, merge_two_stage_results, _CLOSURE)
from ocr.normalize import find_normalized_spans, normalize_text

FORMULA_CARD_PROMPT_VERSION = "tcm-formula-card-prompt-1.0"
def _obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
_S = {"type": "string"}
def _arr(item):
    return {"type": "array", "items": item}
_FIELD = _obj({"text": _S, "line_id": _S})
FORMULA_CARD_SCHEMA = _obj({"formulas": _arr(_obj({
    "formula_name": _S, "is_continuation": {"type": "boolean"}, "name_line_id": _S,
    "indications": _arr(_FIELD), "effects": _arr(_FIELD), "contraindications": _arr(_FIELD),
    "ingredients": _arr(_obj({"herb": _S, "dose": _S, "shared_dose_expr": _S, "line_id": _S}))})),
    "non_formula_items": _arr(_obj({"text": _S, "kind": {"type": "string", "enum": ["treatise", "note"]}, "line_id": _S})),
    "unresolved": _arr(_S)})
FORMULA_CARD_SYSTEM_PROMPT = """从古籍 OCR 原文抽取方剂卡片，严格按提供的 JSON Schema 返回，所有 line_id 指向原文块，不补写知识。
没有依据时严禁编造前序方名；非方剂论述、本草考证、灸法杂谈放 non_formula_items，不得硬塞到前序方剂。
is_continuation 仅限 Stage-2 续接模式，须提供有效前序锚点且目标块已截断；name_line_id 引用上下文前序方名块，formula_name 严禁此方、前方、又方、本方等代词。普通模式必须为 false。
古籍无标点长主治或功效句须逐条拆为原子病证或功效短语，去掉治、主治、专治、方治等引导词；每条必须是原文逐字连续子串。例如“治痈疽发背肿毒疼痛”拆为 ["痈疽", "发背", "肿毒", "疼痛"]。
按原文阅读顺序逐味完整列出 ingredients；herb、dose、shared_dose_expr 均须直接取自对应 line_id 原文子串，不自行改字补字。煎煮溶剂如“水二钟”不作为药材。
contraindications 仅放明确忌口或禁忌，如“忌生冷”；一般减量或服法说明不放入其中。
保留一体药名如炙甘草、熟地黄、川附子、生黄芪；剥离后置去皮、酒洗、炒、去芦、另研等动作及括号夹注。
独立剂量放 dose；该味后有各二钱、俱五钱、余各一钱、已上各五钱、各等分等共用剂量时，将原文完整短语放 shared_dose_expr，dose 可空或写该短语，由程序展开。无法确定的内容放 unresolved。"""
FORMULA_CARD_STAGE2_ADDENDUM = """这是 Stage-2 续接模式：目标块已截断，仅有上下文中明确前序方名且确实续接时使用 is_continuation=true；name_line_id 指向该方名上下文块。新条目、闭合后的论述不应挂接。"""

_PREFIX = re.compile(r'^(?:已上各|以上各|其餘各|其余各|餘各|余各|餘並|餘并|余並|余并|已上|以上|各|俱|並|并)')
_SHARED = re.compile(r'各|俱|並|并|已上|以上|等分')
_REMAINDER = re.compile(r'余|餘|已上|以上')
_DOSE_VALUE = re.compile(r'^(?:等分|[一二三四五六七八九十百千零〇半\d]+(?:两|兩|钱|錢|分|厘|釐|枚|片|升|合|斤|勺|盏|盞|钟|鍾|铢|銖)(?:[一二三四五六七八九十百\d]+(?:钱|錢|分|厘))?半?)$')
_DOSE_QUANTITY = re.compile(r'[一二三四五六七八九十百千零〇半\d]+(?:两|兩|钱|錢|分|厘|釐|枚|片|升|合|斤|勺|盏|盞|钟|鍾|铢|銖)')
_TRIM = ' \t\r\n，,。；;：:、'
def clean_shared_dose_expr(expr: str) -> str:
    text = str(expr or '').strip(_TRIM)
    while True:
        new = _PREFIX.sub('', text, count=1).strip(_TRIM)
        if new == text:
            break
        text = new
    if len(text) <= 6 and text.endswith('等分') and not _DOSE_QUANTITY.search(text[:-2]):
        return '等分'
    return text if _DOSE_VALUE.fullmatch(text) else ''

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
                    defaults(ingredient, {'dose': '', 'shared_dose_expr': ''})
                    if isinstance(ingredient, dict):
                        for key in ('dose', 'shared_dose_expr'):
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

def compile_formula_cards(data, target_blocks, *, context_blocks=None, allow_continuation=False, is_demo=False):
    """Compile individually verified items; never emit a relation without source spans."""
    targets, context = list(target_blocks), list(context_blocks or [])
    entities, triples, unresolved = [], [], []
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
    def locate(blocks, line, value, bounds=None):
        matches = [b for b in blocks if b.line_id == line or b.block_ref == line]
        if len(matches) != 1 or not isinstance(value, str) or not value:
            return None
        b = matches[0]
        spans = find_normalized_spans(b.text, value)
        if bounds is not None:
            spans = [s for s in spans if bounds[0] <= s[1] and s[2] <= bounds[1]]
        if not spans: return None
        quote, start, end = spans[0]
        return {'page_id': b.page_id, 'bbox': list(b.bbox), 'line_id': b.line_id,
                'block_ref': b.block_ref, 'source_hash': b.source_hash, 'quote': quote, 'start': start, 'end': end}
    def entity(name, typ, loc, entry):
        obj = Entity(page_id=loc['page_id'], bbox=loc['bbox'], line_id=loc['line_id'], quote=loc['quote'],
                     source_hash=loc['source_hash'], block_ref=loc['block_ref'], name=normalize_text(name), value=name,
                     type=typ, extractor='formula_card', is_demo=is_demo, entry_id=entry, evidence=[loc])
        if not any((e.entry_id,e.name,e.type,e.evidence) == (obj.entry_id,obj.name,obj.type,obj.evidence) for e in entities): entities.append(obj)
    def relation(head, rel, tail, sub, loc, entry):
        triples.append(Triple(page_id=loc['page_id'], bbox=loc['bbox'], line_id=loc['line_id'], quote=loc['quote'],
            source_hash=loc['source_hash'], head=normalize_text(head), relation=rel, tail=normalize_text(tail),
            evidence_refs=[loc['block_ref']], subject_rule='same_line' if sub['block_ref'] == loc['block_ref'] else 'carry',
            is_demo=is_demo, entry_id=entry, qualifier='', subject_evidence=[sub], relation_evidence=[loc], condition_evidence=[]))
    for card in data.get('formulas', []):
        if not isinstance(card, dict):
            audit('invalid_formula', card); continue
        name = card.get('formula_name', '')
        continuation = card.get('is_continuation', False)
        if not isinstance(name, str) or not name or is_pronoun_formula_name(name) or not isinstance(continuation, bool):
            audit('invalid_formula_name', card); continue
        anchor = locate(context if continuation and allow_continuation else ([] if continuation else targets), card.get('name_line_id'), name)
        if not anchor:
            audit('invalid_formula_anchor', card); continue
        span = f"{anchor['block_ref']}:{anchor['start']}:{anchor['end']}"
        entry = 'entry-' + source_hash_of(anchor['page_id'], normalize_text(name), span)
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
                    entity(clause, typ, loc, entry); relation(name, typ, clause, anchor, loc, entry)
        ingredients = card.get('ingredients', [])
        if not isinstance(ingredients, list):
            audit('invalid_ingredients', ingredients); continue
        for item in expand_shared_doses(ingredients):
            if not isinstance(item, dict): audit('invalid_ingredient', item); continue
            herb = clean_herb_name(item.get('herb', '')) if isinstance(item.get('herb', ''), str) else ''
            loc = locate(targets, item.get('line_id'), herb)
            if not before_closure(loc):
                audit('unanchored_herb', item); continue
            entity(herb, '药材', loc, entry); relation(name, '组成', herb, anchor, loc, entry)
            if item.get('_invalid_shared_dose_expr'): audit('invalid_shared_dose', item)
            dose = item.get('dose') or ''
            if not dose: continue
            dose_line = item.get('_dose_line_id', item.get('line_id'))
            expr = item.get('_dose_quote_expr')
            expr_loc = locate(targets, dose_line, expr) if expr else None
            bounds = (expr_loc['start'], expr_loc['end']) if expr_loc else None
            dose_loc = locate(targets, dose_line, dose, bounds=bounds)
            if not before_closure(dose_loc) or (expr and not expr_loc):
                audit('unanchored_dose', item); continue
            entity(dose, '剂量', dose_loc, entry); relation(herb, '剂量', dose, loc, dose_loc, entry)
    return ValidationResult('success_with_results' if entities or triples else 'success_empty', entities, triples, unresolved)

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

def run_formula_card_two_stage_extraction(target_blocks, preceding_half_leaves, *, client=None, stage1_call=None, stage1_result=None, is_demo=False, max_tail_blocks=2, use_extended_formula_titles=True, block_closed_non_formula=True):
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
    return {'stage1_call':stage1_call,'stage1_result':stage1_result,'anchor':anchor,'detection':detection,'stage2_attempted':attempted,'stage2_context_blocks':context,'stage2_call':stage2_call,'stage2_result':stage2_result,'result':merged}
