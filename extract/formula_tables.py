"""正文方剂结果转成兼容原有表格接口的可追溯网格。"""
from __future__ import annotations

from typing import Any
from app.schemas import Block, source_hash_of
from ocr.normalize import normalize_text


def _source_refs(field: dict | None) -> list[str]:
    if not field:
        return []
    source = field.get('source') or field.get('evidence_context') or {}
    return list(dict.fromkeys(s.get('block_ref', '') for s in source.get('sources', [])
                              if s.get('block_ref')))


def _same_as_printed(formula: dict, tables: list[dict], blocks: list[Block]) -> bool:
    """仅当每行药、量分别完整对应同一原书单元格来源和文本时判重。"""
    by_ref = {b.block_ref or b.line_id: b for b in blocks}
    expected = []
    for row in formula.get('rows', []):
        fields = [row['herb'], row['dose']]
        evidence = []
        for field in fields:
            if field.get('status') != '已识别':
                return False
            src = (field.get('source') or {}).get('sources') or []
            if len(src) != 1:
                return False
            s = src[0]
            block = by_ref.get(s.get('block_ref'))
            if (block is None or s.get('block_raw_range') != [0, len(block.text)]
                    or normalize_text(field.get('value', '')) != normalize_text(block.text)):
                return False
            evidence.append((s['block_ref'], normalize_text(block.text)))
        expected.append(tuple(evidence))
    if not expected:
        return False
    for table in tables:
        rows, refs = table.get('rows') or [], table.get('cell_refs') or []
        actual = set()
        for row, line in zip(rows, refs):
            for i in range(min(len(row), len(line)) - 1):
                actual.add(((line[i], normalize_text(str(row[i] or ''))),
                            (line[i + 1], normalize_text(str(row[i + 1] or '')))))
        if all(pair in actual for pair in expected):
            return True
    return False


def _field_detail(field: dict, processing: dict | None = None) -> dict:
    detail = dict(field)
    boxes = [s['segment_bbox'] for s in (field.get('source') or {}).get('sources', [])
             if isinstance(s.get('segment_bbox'), (list, tuple)) and len(s['segment_bbox']) == 4]
    if boxes:
        detail['segment_bbox'] = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                                  max(b[2] for b in boxes), max(b[3] for b in boxes)]
    if processing is not None:
        detail['processing'] = processing
    return detail


def text_formula_tables(extraction: dict, printed_tables: list[dict], blocks: list[Block],
                        is_demo: bool) -> tuple[list[dict], int]:
    out = []
    suppressed = 0
    for formula in extraction.get('formulas', []):
        if not formula.get('rows'):
            continue
        if _same_as_printed(formula, printed_tables, blocks):
            suppressed += 1
            continue
        cue = formula.get('start_cue') or {}
        comp = formula.get('composition') or {}
        identity = [(x.get('block_ref'), x.get('block_raw_range')) for x in cue.get('sources', [])]
        identity += [(x.get('block_ref'), x.get('block_raw_range')) for x in comp.get('sources', [])]
        page_id = formula.get('page_id', '')
        table_id = f"{page_id}-F{source_hash_of(page_id, identity)}"
        rows = [['方名', '藥名', '劑量']]
        multi = [[[], [], []]]
        statuses = [['标题', '标题', '标题']]
        scopes = [['无', '无', '无']]
        details = [[None, None, None]]
        row_processing = [None]
        row_condition = [None]
        row_roles = ['标题']
        name = formula['name_field']
        for line in formula['rows']:
            fields = [name, line['herb'], line['dose']]
            rows.append([field.get('value', '') for field in fields])
            multi.append([[] if field.get('status') == '无名方' else _source_refs(field)
                          for field in fields])
            statuses.append([field.get('status', '') for field in fields])
            scopes.append(['无' if field.get('status') == '无名方' else
                           '原文字段' if field.get('source') else
                           '配伍上下文' if field.get('evidence_context') else '无'
                           for field in fields])
            processing = line.get('processing')
            condition = _field_detail(line['condition']) if line.get('condition') else None
            role = line.get('role') or ('addition' if condition else 'base')
            herb_detail = _field_detail(line['herb'])
            if condition:
                herb_detail.update(condition=condition, role=role)
            details.append([_field_detail(name), herb_detail,
                            _field_detail(line['dose'], processing)])
            row_processing.append(processing)
            row_condition.append(condition)
            row_roles.append(role)
        refs = [[cell[0] if cell else '' for cell in line] for line in multi]
        filled = sum(bool(str(c or '').strip()) for row in rows for c in row)
        located = sum(bool(c) for row in multi for c in row)
        out.append({'table_id': table_id, 'page_id': page_id, 'source_type': '正文抽取',
                    'rows': rows, 'cell_refs': refs, 'cell_refs_multi': multi,
                    'cell_statuses': statuses, 'cell_ref_scopes': scopes, 'field_details': details, 'row_processing': row_processing,
                    'row_condition': row_condition, 'row_roles': row_roles,
                    'entry_id': formula.get('entry_id', ''),
                    'continuation': formula.get('continuation', ''), 'start_cue': cue,
                    'source_hash': source_hash_of(page_id, identity), 'is_demo': bool(is_demo),
                    'refs_source': '正文出处',
                    'stats': {'rows': len(rows), 'cols': 3, 'filled_cells': filled,
                              'located_cells': located}})
    return out, suppressed


from ocr import table as table_mod

_TABLE_NO_FIELD = ("历史记录缺少表格字段：该页入库时尚未保存表格结构"
                   "（早于方剂表还原功能的旧记录），无法还原表格。请重新识别该页。")
_TABLE_NONE = "本页未识别到方剂表（bbox 行列聚类要求至少 2 行且多数行 ≥2 格，竖排正文页不会误判）。"


def printed_tables_payload(page: dict,
                            blocks: list[dict]) -> dict:
    """把页面快照里的表格整理成前端可直接渲染、且**逐格可定位**的结构。

    复用 OCR 已产出的 TableStruct，不改动识别结果：
      - rows 与 cell_refs 同形，行列位置与空白单元格原样保留；
      - cell_refs 缺失（旧记录）时用 align_cell_refs 逐格核验补齐，
        核不上就留空，前端标「无法定位」，不拿文本相似度硬凑；
      - 快照里**没有 tables 字段**时返回 tables_status="no_table_field"，
        与「本页确实无表」（tables_status="none"）区分开，不用空表冒充。
    """
    if "tables" not in page:
        return {"tables": [], "tables_status": "no_table_field",
                "tables_note": _TABLE_NO_FIELD}
    raw_tables = page.get("tables") or []
    if not isinstance(raw_tables, list):
        return {"tables": [], "tables_status": "no_table_field",
                "tables_note": _TABLE_NO_FIELD}
    if not raw_tables:
        return {"tables": [], "tables_status": "none", "tables_note": _TABLE_NONE}

    block_objs = [Block.from_dict(b) if isinstance(b, dict) else b for b in blocks]
    out: list[dict] = []
    for i, raw in enumerate(raw_tables):
        t = raw if isinstance(raw, dict) else (
            raw.to_dict() if hasattr(raw, "to_dict") else {})
        rows = [list(r) if isinstance(r, (list, tuple)) else [r]
                for r in (t.get("rows") or [])]
        refs = t.get("cell_refs") or []
        refs_source = "ocr"
        if not refs:
            refs = table_mod.align_cell_refs(rows, t.get("cells") or [], block_objs)
            refs_source = "derived" if refs else "missing"
        # 行列数按实际 rows 归一，缺列的行补空，保证前端网格不错位
        width = max((len(r) for r in rows), default=0)
        refs_norm = []
        for r_i, row in enumerate(rows):
            rows[r_i] = row + [""] * (width - len(row))
            line = list(refs[r_i]) if r_i < len(refs) and isinstance(refs[r_i], list) else []
            refs_norm.append((line + [""] * width)[:width])
        total = sum(1 for row in rows for text in row if str(text or "").strip())
        located = sum(1 for line in refs_norm for ref in line if str(ref or "").strip())
        out.append({
            "source_type": "原书表格",
            "table_id": t.get("table_id") or f"{page.get('page_id', '')}-T{i + 1:02d}",
            "page_id": t.get("page_id") or page.get("page_id", ""),
            "rows": rows,
            "cell_refs": refs_norm,
            "cells": t.get("cells") or [],
            "source_hash": t.get("source_hash", ""),
            "is_demo": bool(t.get("is_demo", True)),
            "refs_source": refs_source,
            "stats": {"rows": len(rows), "cols": width,
                      "filled_cells": total, "located_cells": located},
        })
    note = ""
    if any(t["refs_source"] == "derived" for t in out):
        note = "出处由 rows / cells 逐格核对补齐（旧记录无 cell_refs 字段），核对不上即标「无法定位」。"
    elif all(t["refs_source"] == "missing" for t in out):
        note = "该页表格缺少可核验的出处字段，单元格内容照原样展示，但无法定位到原图。"
    return {"tables": out, "tables_status": "ok", "tables_note": note}
