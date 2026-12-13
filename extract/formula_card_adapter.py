"""从共用方剂记录生成可溯源表格和图谱。"""
from __future__ import annotations

from copy import deepcopy
import inspect
from typing import Any, Callable, Iterable, Sequence

from app.schemas import Block, Entity, Triple
from extract.formula_card_extraction import EvidenceSpan, FormulaInstanceRecord, SharedHerbRecord
from extract.formula_tables import text_formula_tables
from ocr.normalize import normalize_text


def _source(span: EvidenceSpan | None) -> dict[str, Any] | None:
    """将原文片段转换为表格使用的字符级出处。"""
    if span is None:
        return None
    bounds = [span.start, span.end]
    return {'text': span.quote, 'text_norm': normalize_text(span.quote),
            'normalized_range': bounds[:], 'sources': [{
                'page_id': span.page_id, 'block_ref': span.block_ref, 'line_id': span.line_id,
                'bbox': list(span.bbox), 'block_raw_range': bounds[:],
                'raw_range': bounds[:], 'normalized_range': bounds[:],
                'text': span.quote, 'mapping_precision': 'char'}]}


def build_formula_extraction_from_records(
    page_id: str, formula_records: Sequence[FormulaInstanceRecord],
    herb_records: Sequence[SharedHerbRecord], blocks: Sequence[Block] | None = None,
) -> dict[str, Any]:
    """将方剂和药味记录转换为正文方剂表所需结构。"""
    formulas = []
    for formula in formula_records:
        herbs = [record for record in herb_records if record.entry_id == formula.entry_id and record.role != 'addition_pending']
        sources = []
        for record in herbs:
            for span in (record.herb_evidence, record.dose_evidence, record.processing_evidence,
                         record.condition_evidence, record.shared_dose_evidence):
                if span is not None:
                    item = _source(span)['sources'][0]
                    if item not in sources:
                        sources.append(item)
        comp_text = ''.join(item['text'] for item in sources)
        comp = {'text': comp_text, 'text_norm': normalize_text(comp_text),
                'normalized_range': [0, len(normalize_text(comp_text))], 'sources': sources}
        cue = _source(formula.evidence)
        name = {'value': formula.raw_formula_name or formula.formula_name,
                'status': '已识别', 'source': cue}
        rows = []
        for record in herbs:
            dose_source = _source(record.dose_evidence)
            if record.dose_status == '已识别' and record.dose_evidence:
                dose = {'value': record.resolved_dose, 'status': '已识别',
                        'source': dose_source, 'shared': record.dose_mode == 'shared'}
            elif record.dose_status == '原文未载':
                dose = {'value': '原文未载', 'status': '原文未载', 'source': None,
                        'shared': False, 'absence_basis': record.absence_basis or None,
                        'absence_evidence': deepcopy(record.absence_evidence), 'evidence_context': comp}
            else:
                dose = {'value': '待核', 'status': '待核', 'source': dose_source,
                        'shared': record.dose_mode == 'shared', 'evidence_context': comp,
                        'candidates': deepcopy(record.dose_candidates)}
            herb_field = {'value': record.raw_herb, 'status': '已识别',
                          'source': _source(record.herb_evidence)}
            if record.canonical_herb_candidate:
                herb_field.update(canonical_candidate=record.canonical_herb_candidate,
                                  canonical_status=record.herb_candidate_status,
                                  canonical_source=record.herb_candidate_source)
            if record.canonical_dose_candidate:
                dose.update(canonical_candidate=record.canonical_dose_candidate, canonical_status='待核')
            rows.append({'occurrence_id': record.occurrence_id,
                         'role': record.role,
                         'herb': herb_field,
                         'dose': dose,
                         'processing': {'value': record.processing, 'source': _source(record.processing_evidence)} if record.processing else None,
                         'condition': {'value': record.condition, 'source': _source(record.condition_evidence)} if record.condition else None})
        formulas.append({'entry_id': formula.entry_id, 'page_id': page_id,
                         'name_status': '已识别', 'name_field': name, 'name': formula.formula_name,
                         'start_cue': cue, 'continuation': '跨页续文' if formula.is_continuation else '',
                         'composition': comp, 'rows': rows})
    return {'page_id': page_id, 'formulas': formulas,
            'pending_additions': [record.to_dict() for record in herb_records if record.role == 'addition_pending']}


def attach_small_columns_to_records(
    ocr: Any, formula_records: Sequence[FormulaInstanceRecord],
    herb_records: Sequence[SharedHerbRecord], *, server_fallback: bool = False,
    attach_fn: Callable[..., Any] | None = None,
    protected_block_refs: Iterable[str] | None = None,
) -> tuple[list[Block], list[SharedHerbRecord], dict[str, Any]]:
    """在副本上接收通过小字校验的剂量，并保留裁块证据。"""
    formulas, herbs = deepcopy(list(formula_records)), deepcopy(list(herb_records))
    page_id = getattr(ocr, 'page_id', '') or (herbs[0].herb_evidence.page_id if herbs else (formulas[0].evidence.page_id if formulas else ''))
    extraction = build_formula_extraction_from_records(page_id, formulas, herbs, getattr(ocr, 'blocks', None))
    if attach_fn is None:
        from ocr.small_columns_attach import attach_small_columns
        attach_fn = attach_small_columns
    protected_set = set(protected_block_refs or ())
    parameters = inspect.signature(attach_fn).parameters
    kwargs = {'server_fallback': server_fallback}
    if 'protected_block_refs' in parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        kwargs['protected_block_refs'] = protected_set
    evidence, attached, diagnostics = attach_fn(ocr, extraction, **kwargs)
    for formula in attached.get('formulas', []):
        for row in formula.get('rows', []):
            matches = [r for r in herbs if r.occurrence_id == row.get('occurrence_id')]
            if len(matches) == 1:
                for auxiliary in row.get('auxiliary_small_column_evidence') or []:
                    matches[0].dose_candidates.append({'reason': 'small_column_auxiliary_protected',
                        'dose': auxiliary.get('proposed_dose'), 'small_column_evidence': deepcopy(auxiliary)})
            marker, dose = row.get('small_column_evidence'), row.get('dose') or {}
            if not marker or dose.get('status') != '已识别':
                continue
            matches = [r for r in herbs if r.occurrence_id == row.get('occurrence_id')]
            right = [b for b in evidence if b.block_ref == marker.get('right')]
            if len(matches) != 1 or len(right) != 1:
                continue
            block = right[0]
            sources = (dose.get('source') or {}).get('sources') or []
            spans = [s for s in sources if s.get('block_ref') == block.block_ref]
            if len(spans) != 1:
                continue
            bounds = spans[0].get('block_raw_range')
            value = dose.get('value') or ''
            if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                    or not all(isinstance(x, int) for x in bounds)
                    or not 0 <= bounds[0] < bounds[1] <= len(block.text)
                    or not value or normalize_text(block.text[bounds[0]:bounds[1]]) != normalize_text(value)):
                continue
            record = matches[0]
            if (record.dose_status == '已识别' and record.resolved_dose and record.dose_evidence is not None
                    and record.dose_evidence.block_ref in protected_set and record.herb_evidence is not None):
                record.dose_candidates.append({'reason': 'small_column_auxiliary_protected', 'dose': value,
                                               'small_column_evidence': deepcopy(marker)})
                refs = {marker.get(role) for role in ('main', 'right', 'left')}
                for item in evidence:
                    if item.block_ref in refs:
                        item.evidence_status = '辅证'
                continue
            record.raw_dose = record.resolved_dose = value
            record.dose_mode, record.dose_status, record.dose_conflict_reason = 'independent', '已识别', ''
            record.dose_evidence = EvidenceSpan(block.page_id, block.block_ref, block.line_id,
                                               bounds[0], bounds[1], block.text[bounds[0]:bounds[1]],
                                               list(block.bbox), block.source_hash)
            context = dose.get('processing_context') or {}
            if context.get('fragments'):
                record.dose_candidates.append({'reason': 'small_column_processing_context',
                                               'processing_context': deepcopy(context)})
    return list(evidence), herbs, diagnostics


def derive_graph_from_records(
    formula_records: Sequence[FormulaInstanceRecord], herb_records: Sequence[SharedHerbRecord],
    *, is_demo: bool = False,
) -> tuple[list[Entity], list[Triple]]:
    """根据共用记录生成带实例和原文证据的实体、关系。"""
    entities: list[Entity] = []
    triples: list[Triple] = []

    def entity(name: str, kind: str, span: EvidenceSpan, entry: str) -> None:
        loc = span.to_dict()
        obj = Entity(page_id=span.page_id, bbox=list(span.bbox), line_id=span.line_id,
                     quote=span.quote, source_hash=span.source_hash, block_ref=span.block_ref,
                     name=normalize_text(name), value=name, type=kind, extractor='formula_card',
                     is_demo=is_demo, entry_id=entry, evidence=[loc])
        if obj not in entities:
            entities.append(obj)

    def relation(head: str, kind: str, tail: str, subject: EvidenceSpan, span: EvidenceSpan,
                 entry: str, condition: str = '', condition_span: EvidenceSpan | None = None) -> None:
        obj = Triple(page_id=span.page_id, bbox=list(span.bbox), line_id=span.line_id,
                     quote=span.quote, source_hash=span.source_hash, head=normalize_text(head),
                     relation=kind, tail=normalize_text(tail), evidence_refs=[span.block_ref],
                     subject_rule='same_line' if subject.block_ref == span.block_ref else 'carry',
                     is_demo=is_demo, entry_id=entry, qualifier=condition,
                     subject_evidence=[subject.to_dict()], relation_evidence=[span.to_dict()],
                     condition_evidence=[condition_span.to_dict()] if condition_span else [])
        if obj not in triples:
            triples.append(obj)

    by_entry = {f.entry_id: f for f in formula_records}
    for formula in formula_records:
        entity(formula.formula_name, '方剂', formula.evidence, formula.entry_id)
        for attribute in formula.attributes:
            if attribute.kind in ('主治', '功效', '禁忌'):
                entity(attribute.text, attribute.kind, attribute.evidence, formula.entry_id)
                relation(formula.formula_name, attribute.kind, attribute.text, formula.evidence,
                         attribute.evidence, formula.entry_id)
    for herb in herb_records:
        if herb.role == 'addition_pending':
            continue
        formula = by_entry.get(herb.entry_id)
        if formula is None:
            continue
        entity(herb.herb_name, '药材', herb.herb_evidence, herb.entry_id)
        relation(formula.formula_name, '组成', herb.herb_name, formula.evidence, herb.herb_evidence,
                 herb.entry_id, herb.condition, herb.condition_evidence)
        if herb.dose_status == '已识别' and herb.resolved_dose and herb.dose_evidence:
            entity(herb.resolved_dose, '剂量', herb.dose_evidence, herb.entry_id)
            relation(herb.herb_name, '剂量', herb.resolved_dose, herb.herb_evidence,
                     herb.dose_evidence, herb.entry_id, herb.condition, herb.condition_evidence)
    return entities, triples


def derive_outputs_from_records(
    page_id: str, formula_records: Sequence[FormulaInstanceRecord],
    herb_records: Sequence[SharedHerbRecord], blocks: Sequence[Block], *,
    printed_tables: Sequence[dict[str, Any]] = (), is_demo: bool = False, ocr: Any = None,
    enable_small_columns: bool = False, small_columns_server_fallback: bool = False,
    attach_fn: Callable[..., Any] | None = None,
    protected_block_refs: Iterable[str] | None = None,
) -> dict[str, Any]:
    """先回填小字，再从同一份记录派生图谱和方剂表。"""
    formulas, herbs = deepcopy(list(formula_records)), deepcopy(list(herb_records))
    evidence: list[Block] = []
    audit: dict[str, Any] = {}
    if enable_small_columns and (ocr is not None or attach_fn is not None):
        evidence, herbs, audit = attach_small_columns_to_records(
            ocr, formulas, herbs, server_fallback=small_columns_server_fallback, attach_fn=attach_fn,
            protected_block_refs=protected_block_refs)
    effective_blocks = list(blocks) + evidence
    entities, triples = derive_graph_from_records(formulas, herbs, is_demo=is_demo)
    extraction = build_formula_extraction_from_records(page_id, formulas, herbs, effective_blocks)
    tables, suppressed = text_formula_tables(extraction, list(printed_tables), effective_blocks, is_demo)
    return {'herb_records': herbs, 'formula_records': formulas, 'entities': entities, 'triples': triples,
            'formula_extraction': extraction, 'tables': tables, 'suppressed': suppressed,
            'small_column_evidence': evidence, 'small_columns_audit': audit}
