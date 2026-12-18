"""Read an explicit ingredient list at the top of a consecutive half-leaf.

Only accept an unbroken sequence of known herbs, processing terms, doses and
explicit additions. Never search past unrelated prose to find more matches.
"""
from __future__ import annotations

from dataclasses import replace
import re
from typing import Iterable

from app.schemas import Block, Entity, Triple, source_hash_of
from extract.formula_card_adapter import derive_graph_from_records
from extract.formula_card_extraction import EvidenceSpan, FormulaInstanceRecord, SharedHerbRecord
from extract.formula_rows import _DOSE, _PROCESSING, _SHARED
from extract.entry_regions import body_start, PREP, content_end
from extract.formula_segments import _Stream, _herb_hits, extract_entry_scopes, addition_start, _ADD
from extract.llm_validate import is_administration_dose_context, is_corrupted_dose_text
from extract.two_stage_continuation import (
    HalfLeafContext, detect_page_top_continuation, resolve_active_prior_anchor,
)
from ocr.normalize import find_normalized_spans, normalize_text


# A generic "加" can be a preparation step or part of 五加皮. Require a condition
# or an explicit reference to the preceding recipe before treating it as a cue.
_SEPARATOR = re.compile(r'[\s，,、：:（）()]+')
_LENGTH = re.compile(r'[一二三四五六七八九十半\d]+寸半?')
_STOP = re.compile(r'卷|又方|又一方|右(?:作|为|細|细|用|以)|上为|共为|每服|每用|[。；;]|' + PREP.pattern)
_NEGATED = re.compile(r'(?:不|勿|禁|忌|不可|不宜|不得|不须|不須|莫)$')


def may_continue(prefix):
    """仅当页首有明确加味、药量串或连续药列才需要关联前页版本。"""
    prefix = prefix.lstrip(" \t\n，,、：:（）()")
    cue = _ADD.match(prefix)
    if cue and not _NEGATED.search(cue.group('condition') or ''):
        return True
    hits = _herb_hits(prefix)
    if not hits or prefix[:hits[0][0]] not in ('', '正', '真'):
        return False
    rest = prefix[hits[0][0]+len(hits[0][1]):]
    if re.match(r'^\s*(?:味|性|归|入.{1,3}经)', rest):
        return False
    return bool(_DOSE.search(rest) or _LENGTH.search(rest) or len(hits) >= 3 or '加' in rest)


def _span(block, start, end):
    return EvidenceSpan(block.page_id, block.block_ref, block.line_id, start, end,
                        block.text[start:end], list(block.bbox), block.source_hash)


def _leading(blocks, anchor):
    """Preserve the prefix when the last continuation and a new title share a block."""
    positions = {b.block_ref: i for i, b in enumerate(blocks)}
    scopes = extract_entry_scopes(blocks)
    starts = scopes['entries'] + [b['source'] for b in scopes['barriers']]
    boundaries = [(positions[s['block_ref']], s['block_raw_range'][0])
                  for e in starts for s in e['sources']
                  if s['block_ref'] in positions]
    if boundaries:
        i, start = min(boundaries)
        prefix = blocks[i].text[:start]
        blocks = blocks[:i] + ([replace(blocks[i], text=prefix, text_norm=normalize_text(prefix),
                                       quote=prefix, segments=[])] if prefix.strip() else [])
    if not blocks:
        return []
    scope = detect_page_top_continuation(blocks, anchor=anchor, use_extended_formula_titles=True,
                                         block_closed_non_formula=True)
    return scope['leading_blocks'] if scope['should_trigger'] else []


def _audit(span, reason, entry):
    return dict(page_id=span.page_id, block_ref=span.block_ref, line_id=span.line_id,
                bbox=list(span.bbox), source_hash=span.source_hash, quote=span.quote,
                reason=reason, entry_id=entry, evidence=[span.to_dict()])


def _read_list(blocks, formula, closed, *, offset=0):
    herbs, pending, audit = [], [], []
    condition = None
    addition = False
    for i, block in enumerate(blocks):
        text = normalize_text(block.text)
        if len(text) != len(block.text):
            break  # do not guess character offsets
        hits = {p: p + len(h) for p, h in _herb_hits(text, composition=True, stream=_Stream([block]))}
        pos = offset if i == 0 else 0
        while pos < len(text):
            if sep := _SEPARATOR.match(text, pos):
                pos = sep.end()
                continue
            if _STOP.match(text, pos):
                return herbs, audit
            # 紧接药量的炮制词归前药。合并竖列后不能把“打碎”并入下一组条件。
            proc = _PROCESSING.match(text, pos) if herbs else None
            if proc and not pending and _ADD.match(text, proc.end()):
                herbs[-1].processing_evidence = _span(block, *proc.span(1))
                herbs[-1].processing = herbs[-1].processing_evidence.quote
                pos = proc.end()
                continue
            cue = _ADD.match(text, pos)
            if cue and pos not in hits:
                if _NEGATED.search(cue.group('condition') or ''):
                    return herbs, audit
                condition = _span(block, *cue.span('condition')) if cue.group('condition') else None
                pending.clear()
                addition = True
                pos = cue.end()
                continue
            if closed and not addition:
                return herbs, audit
            if 0 < block.conf < 0.7:
                audit.append(_audit(_span(block, pos, len(text)), '续方文字置信度低，待核', formula.entry_id))
                return herbs, audit
            if pending and (dose := _DOSE.match(text, pos) or _LENGTH.match(text, pos)):
                marker = _SHARED.match(text, pos)
                shared = bool(marker) or dose.group() == '等分'
                start = marker.end() if marker else pos
                end = dose.end()
                while end > start and text[end - 1].isspace():
                    end -= 1
                amount = _span(block, start, end)
                if is_corrupted_dose_text(amount.quote) or is_administration_dose_context(block.text, start, end):
                    audit.append(_audit(amount, '续方剂量待核', formula.entry_id))
                    return herbs, audit
                for h in pending if shared else pending[-1:]:
                    h.raw_dose = h.resolved_dose = amount.quote
                    h.dose_status, h.dose_evidence = '已识别', amount
                    h.dose_mode = 'shared' if shared else 'independent'
                    if shared:
                        h.shared_dose_evidence = _span(block, pos, end)
                        h.shared_dose_expr = h.shared_dose_evidence.quote
                        h.shared_group_id = 'shared-' + source_hash_of(formula.entry_id, block.block_ref, pos, end)
                pending.clear()
                pos = dose.end()
                continue
            end = hits.get(pos)
            if end is None and text[pos] in '正真' and pos + 1 in hits:
                end = hits[pos + 1]
            if end is not None:
                span = _span(block, pos, end)
                qualifier = condition.quote if condition else ''
                herb = SharedHerbRecord(
                    occurrence_id='occ-' + source_hash_of(formula.entry_id, block.block_ref,
                                                         str(pos), str(end), qualifier),
                    entry_id=formula.entry_id, formula_name=formula.formula_name,
                    raw_herb=span.quote, herb_name=normalize_text(span.quote), herb_evidence=span,
                    condition=qualifier, raw_condition=qualifier, condition_evidence=condition,
                    role='addition' if addition else 'base')
                herbs.append(herb)
                pending.append(herb)
                pos = end
                continue
            if proc:
                herbs[-1].processing_evidence = _span(block, *proc.span(1))
                herbs[-1].processing = herbs[-1].processing_evidence.quote
                pos = proc.end()
                continue
            # OCR 损坏一组不能污染后一组。仅在下一列有独立、显式的条件时恢复，
            # 不跨过按语、卷界、服法或新的方题，绝不共享上组剂量。
            if pending or addition:
                audit.append(_audit(_span(block, pos, len(text)), '续方残段或药量待核', formula.entry_id))
            tail = text[pos:]
            if (addition and pos and i + 1 < len(blocks) and len(tail) <= 12
                    and not _STOP.search(tail) and not re.search(r'曰|云|按|论|論|[忌禁勿不]', tail)
                    and _ADD.match(normalize_text(blocks[i+1].text))):
                pending.clear()
                break
            # 页首药列中有孤立坏字时，下一列须从“药名+独立剂量”重新开始。
            if (not closed and not addition and pending and i+1 < len(blocks)
                    and pos and re.fullmatch(r'[线線錢钱分兩两□�?？]', tail)):
                following = normalize_text(blocks[i+1].text)
                names = _herb_hits(following)
                if names and names[0][0] == 0 and _DOSE.match(following, len(names[0][1])):
                    pending.clear()
                    break
            return herbs, audit
        if not pending:
            condition, addition = None, False
    return herbs, audit


def local_addition_edges(stream, entries, is_demo):
    """页内明确的条件加味与续页共用解析器，方题和证据均在本页，参与二审。"""
    links, audit = [], []
    by_ref = {p['block'].block_ref: p['block'] for p in stream.parts}
    for i, title in enumerate(entries):
        if len(title['sources']) != 1:
            continue
        limit = entries[i+1]['normalized_range'][0] if i+1 < len(entries) else len(stream.norm)
        begin = body_start(stream, title['normalized_range'][1])
        limit = content_end(stream, begin, limit)
        start = addition_start(stream, begin, limit)
        fixed = _ADD.match(stream.norm, begin, limit)
        if fixed and fixed.group('fixed'):
            start = begin
        if start is None or re.search(r'又一?方|[按論论]曰|卷之', stream.norm[begin:start]):
            continue
        t = title['sources'][0]
        span = _span(by_ref[t['block_ref']], *t['block_raw_range'])
        name = normalize_text(span.quote)
        eid = 'entry-' + source_hash_of(span.page_id, name, f'{span.block_ref}:{span.start}:{span.end}')
        formula = FormulaInstanceRecord(eid, name, span.quote, False, span)
        sources = stream.source(start, limit)['sources']
        blocks = [by_ref[s['block_ref']] for s in sources]
        last = blocks[-1]
        stop = sources[-1]['block_raw_range'][1]
        if stop < len(last.text):
            raw = last.text[:stop]
            blocks[-1] = replace(last, text=raw, text_norm=normalize_text(raw), quote=raw, segments=[])
        herbs, issues = _read_list(blocks, formula, True, offset=sources[0]['block_raw_range'][0])
        _, edges = derive_graph_from_records([formula], herbs, is_demo=is_demo)
        if fixed and fixed.group('fixed'):
            for edge in edges:
                edge.subject_rule = "fixed_addition"
        links.extend(edges)
        audit.extend(issues)
    return links, audit


def rule_continuation_records(
    blocks: Iterable[Block], preceding_half_leaves: Iterable[HalfLeafContext] | None,
) -> tuple[list[FormulaInstanceRecord], list[SharedHerbRecord], list[dict]]:
    """Return only new facts on this page, preserving the title span from the prior page."""
    body = sorted((b for b in blocks if b.text.strip() and b.kind != 'small_column_evidence'),
                  key=lambda b: (b.reading_order, b.line_id, b.block_ref))
    if not body or len({b.page_id for b in body}) != 1:
        return [], [], []
    history = []
    for leaf in preceding_half_leaves or ():
        usable = [b for b in leaf.blocks if b.text.strip() and b.kind != 'small_column_evidence']
        if leaf.has_gap_after or leaf.has_juan_boundary_after or not usable:
            history.clear()
        else:
            history.append(replace(leaf, blocks=usable))
    if not history:
        return [], [], []
    anchor = resolve_active_prior_anchor(history, use_extended_formula_titles=True,
                                          block_closed_non_formula=True)
    if not anchor.active or len(anchor.title_blocks) != 1:
        return [], [], []
    title = anchor.title_blocks[0]
    matches = find_normalized_spans(title.text, anchor.title_text)
    if len(matches) != 1 or title.page_id == body[0].page_id:
        return [], [], []
    raw, start, end = matches[0]
    name = normalize_text(raw)
    entry = 'entry-' + source_hash_of(title.page_id, name, f'{title.block_ref}:{start}:{end}')
    formula = FormulaInstanceRecord(entry, name, raw, True, _span(title, start, end))
    leading = _leading(body, anchor)
    herbs, audit = _read_list(leading, formula, anchor.closed_in_prior)
    # A lone drug name in running prose is not evidence of a continued formula.
    # 紧接上页未闭合条目的连续药列，即使整列剂量损坏也保留药名并标量待核。
    dense = (len(herbs) >= 3 and anchor.distance_half_leaves == 1 and not anchor.closed_in_prior
             and any(re.match(r'^\s*右(?:件|[为為爲]|作|細|细|用|以)', b.text) for b in leading[1:]))
    if not dense and not any(h.dose_evidence or h.role == 'addition' for h in herbs):
        return [], [], audit
    return [formula], herbs, audit


def extract_rule_continuation(
    blocks: Iterable[Block], preceding_half_leaves: Iterable[HalfLeafContext] | None, *, is_demo=False,
) -> tuple[list[Entity], list[Triple], list[dict]]:
    """Project local continuation records to the entities and triples of the target page."""
    formulas, herbs, audit = rule_continuation_records(blocks, preceding_half_leaves)
    if not herbs:
        return [], [], audit
    entities, triples = derive_graph_from_records(formulas, herbs, is_demo=is_demo)
    for entity in entities:
        entity.page_id = herbs[0].herb_evidence.page_id
        entity.extractor = 'rule_continuation'
    for edge in triples:
        edge.subject_rule = 'rule_continuation'
    return entities, triples, audit
