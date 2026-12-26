# -*- coding: utf-8 -*-
"""
app/main.py —— FastAPI 入口与路由（四步演示台的服务端）

承接旧 `agent/api_server.py` 的 FastAPI 骨架、上传与静态资源组织方式，
剥离客服 / 聊天室 / 三角色登录 / 模板填表等全部旧业务路由。

最小接口：
    GET    /                        四步演示台页面
    GET    /api/health              配置与模块状态（不含任何密钥）
    GET    /api/meta                免责文案 + 示例问题 + 步骤说明 + 词表规模
    POST   /api/pages               上传古籍页（或 demo=1 走示例数据）
    GET    /api/pages               页面清单
    DELETE /api/pages/{id}          删除一页及其派生数据（前端二次确认）
    GET    /api/pages/{id}/ocr      OCR 与结构化结果（blocks 按 reading_order 排序）
    GET    /api/graph               图谱可视化 JSON（支持 ?page_id= 按页重建）
    GET    /api/metrics             评测概览（只读 data/reports/评测明细.json）
    POST   /api/qa                  可溯源问答
    GET    /uploads/{name}          上传页预览
    GET    /docs                    FastAPI 自带接口文档
    GET    /lounge                  聊天室页面（跨设备公开聊天，纯内存）
    GET    /api/chat/messages       聊天室：增量消息 + 在室成员
    POST   /api/chat/send           聊天室：发言

运行：python app/main.py [--port 8100]  或  双击 启动操作台.bat

阶段九改造要点：
  - 上传失败**不再静默降级成示例页**：按 400 / 413 / 503 / 500 分类返回，界面明确报错；
  - is_demo 从页面透传到实体 / 三元组 / 图谱节点，示例页与真实页标签不再混淆；
  - 图谱支持按 page_id 重建，块按 reading_order 排序；
  - 文案按实际状态生成（示例页 / 真实 OCR 识别 + 实际模型名）。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
import os
import re
import io
import json
import json
import logging
import shutil
import sys
import threading
import time
import uuid
from contextlib import closing
from functools import wraps
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Literal, Sequence
from urllib.parse import quote

# 允许 `python app/main.py` 直接启动（此时 sys.path[0] 是 app/）
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile  # noqa: E402
from pydantic import BaseModel, StrictBool, StrictInt, StrictStr
from fastapi import Response                                                # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse                  # noqa: E402
from fastapi.staticfiles import StaticFiles                              # noqa: E402
from fastapi.exceptions import RequestValidationError                        # noqa: E402
from starlette.concurrency import run_in_threadpool                         # noqa: E402
from starlette.exceptions import HTTPException as StarletteHTTPException     # noqa: E402

from app.config import CONFIG                                            # noqa: E402
from app.demo import demo_flags, load_demo_ocr, load_demo_questions        # noqa: E402
from app import book_import
from app import store, book_knowledge, book_export                        # noqa: E402
from app.schemas import Answer, Block, BookCuration, Entity, GraphData, OCRResult, Triple, source_hash_of  # noqa: E402
from app import collation as collate_mod                         # noqa: E402
from app import column_collation                                  # noqa: E402
from app import page_layout, plain_reading                                           # noqa: E402
from extract.rules import (candidate_triples,                           # noqa: E402
                           extract_all_audited,
                           extract_entities as candidate_entities)
from extract.formula_segments import extract_formula_candidates
from extract.formula_rows import extract_formula_rows
from extract.rule_projection import reconcile_formulas, sync_small_column_doses, add_local_suspects
from app import book_generation
from extract.book_text import text_pages
from extract.formula_tables import text_formula_tables
from extract.formula_card_extraction import run_formula_card_two_stage_extraction, FORMULA_CARD_PROMPT_VERSION
from extract.formula_card_adapter import derive_outputs_from_records
from extract.canonical_candidates import apply_d1_local_candidates
from extract.two_stage_continuation import HalfLeafContext, _extended_title, _CLOSURE

from extract.llm_extraction import extract_candidates, PROMPT_VERSION, PROTOCOL_VERSION
from extract.llm_validate import validate_candidates
from extract.llm_review import review_candidates, REVIEW_PROMPT_VERSION, REVIEW_PROTOCOL_VERSION
from extract.llm_review_merge import merge_review_result
from extract.schema import dictionary_stats, warn_if_degraded              # noqa: E402
from graph.book_aggregate import aggregate_formulas, aggregate_graph
from graph.build import build_graph, build_triples                         # noqa: E402
from graph.export import (                                                 # noqa: E402
    empty_payload, export_graph_json, load_graph_json, to_vis_payload,
)
from graph.query import run_query                                          # noqa: E402
from ocr import pipeline as ocr_pipeline
from ocr.pipeline import new_page_id, run_demo, run_ocr, review_ocr_with_vlm                    # noqa: E402
from ocr.vlm_review import vlm_connection_status
from ocr import table as table_mod                                         # noqa: E402
from ocr.recognize import get_adapter, rec_model_name, resolve_rec_model, det_model_name, resolve_det_model, det_backend_name   # noqa: E402
from ocr.routing import H1_ENGINE, H1_MODEL, H1_DETECTOR, configured_engine
from ocr.h1_v2.runtime import H1Error, check_files as check_h1_files
from qa.disclaimer import DISCLAIMER, page_banner                          # noqa: E402
from qa.disclaimer import out_of_scope_note, wrap                          # noqa: E402
from qa import corpus_search as qa_corpus                                 # noqa: E402
from qa import llm_client, prompt as qa_prompt, translation as qa_translation                            # noqa: E402
from qa import web_rag as qa_web_rag                                       # noqa: E402
from qa.generate import generate_answer, answer as qa_answer                                # noqa: E402
from qa.graph_qa import book_curated_answer, detect_intent, graph_answer as graph_qa_answer     # noqa: E402
from qa.index import build_index                                           # noqa: E402
from qa.index import kick_rebuild, rebuild_now                             # noqa: E402
from qa.retrieve import retrieve_with_trace
from qa.rag import rag_answer, rag_status                                  # noqa: E402
from qa.refuse import is_out_of_scope                                      # noqa: E402

logger = logging.getLogger("tcm.app")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

app = FastAPI(
    title="中医古籍 OCR 与知识图谱智能问答原型",
    description="四步链路：上传古籍页 → 显示 OCR 与结构化结果 → 图谱可视化 → 可溯源问答。"
                "仅供参考、非诊疗建议。真实页采用本地 OCR，示例页会明确标注为示例数据。",
    version="0.3.0-stage9",
)

from app import semantic_routes  # noqa: E402

app.include_router(semantic_routes.router)

# 进程内演示状态（原型阶段够用；真实数据以 SQLite / JSON 镜像为准）
_STATE: Dict[str, Any] = {
    "page_id": None,
    "blocks": [],
    "entities": [],
    "triples": [],
    "unresolved": [],
    "graph": None,
    "vector_index": None,
    "last_ingest": None,
    "ocr": None,
    "extraction": None,
}
_INGEST_LOCK = threading.RLock()
_EXTRACT_FLIGHT_LOCK = threading.Lock()
_EXTRACT_IN_FLIGHT: Dict[tuple, Dict[str, Any]] = {}
_OCR_REQUEST_CONTEXT = threading.local()
_ORIGINAL_APPLY_VLM_REVIEW = ocr_pipeline._apply_vlm_review


def _apply_vlm_for_request(image_path, blocks, dual, detections=None):
    if getattr(_OCR_REQUEST_CONTEXT, "skip_vlm", False):
        return blocks, {"vlm_review_status": "not_run", "vlm_review_audit": None}
    return _ORIGINAL_APPLY_VLM_REVIEW(image_path, blocks, dual, detections)


ocr_pipeline._apply_vlm_review = _apply_vlm_for_request


def _run_ocr_without_review(*args, **kwargs):
    _OCR_REQUEST_CONTEXT.skip_vlm = True
    try:
        return run_ocr(*args, **kwargs)
    except H1Error as exc:
        logger.exception("本地 H1-v2 识别失败")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        _OCR_REQUEST_CONTEXT.skip_vlm = False



def _parse_bool(value, default=False) -> bool:
    if value is None or (isinstance(value, str) and not value.strip()):
        return bool(default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _extraction_state_fields(content_version: int, extracted_content_version: Optional[int],
                             needs_recompute: bool = False, recompute_reason: str = "") -> Dict[str, Any]:
    version = int(content_version or 1)
    extracted = int(extracted_content_version) if extracted_content_version is not None else None
    state = ("not_generated" if extracted is None else "content_stale" if extracted != version
             else "dependency_stale" if needs_recompute else "up_to_date")
    return dict(content_version=version, extracted_content_version=extracted,
                needs_recompute=bool(needs_recompute), recompute_reason=recompute_reason or "", extraction_state=state)


def _state_fields(snap):
    return _extraction_state_fields(snap.get("content_version", 1), snap.get("extracted_content_version"),
                                    snap.get("needs_recompute", False), snap.get("recompute_reason", ""))


def _text_state_update(page_id, ocr):
    if _STATE.get("page_id") == page_id:
        _STATE.update(ocr=ocr, blocks=ocr.blocks,
                      vector_index=build_index([b for b in ocr.blocks if b.kind != "small_column_evidence"]))


def _changed_blocks(before, after):
    old = {b.get("block_ref"): b.get("text", "") for b in (before.get("page") or {}).get("blocks", [])}
    new = {b.block_ref: b.text for b in after.blocks}
    return [{"block_ref": ref, "before": old.get(ref, ""), "after": new.get(ref, "")}
            for ref in old.keys() | new.keys() if old.get(ref, "") != new.get(ref, "")]



def _serialized_ingest(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        with _INGEST_LOCK:
            return fn(*args, **kwargs)
    return wrapped


def _ocr_model(ocr=None):
    """Existing snapshots keep their own engine even after a default switch."""
    if ocr is None:
        return H1_MODEL if configured_engine() == H1_ENGINE else rec_model_name()
    if ocr.engine == H1_ENGINE:
        return H1_MODEL
    return "示例" if ocr.is_demo else rec_model_name()


def real_badge(model: str = "") -> str:
    """真实识别页的标注：模型名 + 数据性质，按实际状态生成。"""
    name = model or _ocr_model()
    return f"本地 OCR 真实识别 · {name} · 非命题单位样本"


def _flags_for(ocr: Optional[OCRResult]) -> Dict[str, Any]:
    """按识别结果动态给演示态标记：示例页与真实页用不同标签，均按实际状态生成。"""
    if ocr is None or ocr.is_demo:
        return demo_flags()
    return {
        "is_demo": False,
        "badge": real_badge(_ocr_model(ocr)),
        "note": (f"本地 OCR 真实识别（模型：{_ocr_model(ocr)}）；"
                 "页面为上传的古籍扫描页，非命题单位样本、非官方评测结果"),
        "model_loaded": bool(ocr.model_loaded),
        "disclaimer": DISCLAIMER,
    }


# ------------------------------------------------------------------
# 内部：一次完整入库（OCR → 抽取 → 图谱 → 存储）
# ------------------------------------------------------------------

def _build_preceding_half_leaves(page_id: str, *, book_id: str | None = None,
                                  page_no: int | None = None, max_leaves: int = 3) -> list[HalfLeafContext]:
    """按明确的同书物理页号读取前序正文，并标记断页和卷界。"""
    if book_id is None or page_no is None:
        meta = store.get_page_metadata(page_id) or {}
        if book_id is not None and meta.get('book_id') != book_id:
            return []
        if book_id is None:
            book_id = meta.get('book_id')
        if page_no is None:
            page_no = meta.get('page_no')
    if not book_id or isinstance(page_no, bool) or not isinstance(page_no, int) or max_leaves <= 0:
        return []
    try:
        pages = store.list_pages(book_id)
    except Exception:
        return []
    current_meta = next((p for p in pages if p.get('page_id') == page_id), {})
    pages = [p for p in pages if p.get('book_id', book_id) == book_id
             and isinstance(p.get('page_no'), int) and not isinstance(p.get('page_no'), bool)
             and p['page_no'] < page_no and p.get('page_id') != page_id]
    pages.sort(key=lambda p: p['page_no'])
    # 重复页号无法确定物理顺序，全部排除并保留断页信号。
    counts = {n: sum(p['page_no'] == n for p in pages) for n in {p['page_no'] for p in pages}}
    pages = [p for p in pages if counts[p['page_no']] == 1]
    loaded = []
    for meta in reversed(pages):
        try:
            blocks = [b for b in store.get_blocks(meta['page_id']) if b.kind != 'small_column_evidence']
            if not blocks:
                continue
            blocks.sort(key=lambda b: (b.reading_order, b.line_id, b.block_ref))
            loaded.append((meta, HalfLeafContext(meta['page_id'], blocks)))
            if len(loaded) >= max_leaves:
                break
        except Exception:
            continue
    loaded.reverse()
    boundary = re.compile(r'^\s*卷(?:之)?[一二三四五六七八九十百零〇\d]+')
    for i, (meta, leaf) in enumerate(loaded):
        next_meta = loaded[i + 1][0] if i + 1 < len(loaded) else current_meta
        next_no = next_meta.get('page_no', page_no) if i + 1 < len(loaded) else page_no
        if not isinstance(next_no, int):
            next_no = page_no
        if next_no - meta['page_no'] > 1:
            leaf.has_gap_after = True
            leaf.break_reason = 'missing_page'
        title_positions = [j for j in range(len(leaf.blocks)) if _extended_title(leaf.blocks, j)]
        last_title = max(title_positions, default=-1)
        volume = meta.get('juan') or meta.get('volume') or meta.get('volume_no')
        next_volume = next_meta.get('juan') or next_meta.get('volume') or next_meta.get('volume_no')
        if (any(boundary.match(b.text) for b in leaf.blocks[last_title + 1:])
                or (volume and next_volume and volume != next_volume)):
            leaf.has_juan_boundary_after = True
            leaf.break_reason = 'juan_boundary'
    return [leaf for _, leaf in loaded]


def _build_half_leaves_from_snapshot(snap):
    """使用同一读事务取得的正文与页元数据构造续方上下文。"""
    page_no = snap.get('page_no')
    current_meta = snap
    loaded = [(meta, HalfLeafContext(meta['page_id'], list(meta.get('blocks') or [])))
              for meta in snap.get('preceding_pages', [])]
    boundary = re.compile(r'^\s*卷(?:之)?[一二三四五六七八九十百零〇\d]+')
    for i, (meta, leaf) in enumerate(loaded):
        next_meta = loaded[i + 1][0] if i + 1 < len(loaded) else current_meta
        next_no = next_meta.get('page_no', page_no) if i + 1 < len(loaded) else page_no
        if not isinstance(next_no, int):
            next_no = page_no
        if next_no - meta['page_no'] > 1:
            leaf.has_gap_after = True
            leaf.break_reason = 'missing_page'
        title_positions = [j for j in range(len(leaf.blocks)) if _extended_title(leaf.blocks, j)]
        last_title = max(title_positions, default=-1)
        volume = meta.get('juan') or meta.get('volume') or meta.get('volume_no')
        next_volume = next_meta.get('juan') or next_meta.get('volume') or next_meta.get('volume_no')
        if (any(boundary.match(b.text) for b in leaf.blocks[last_title + 1:])
                or (volume and next_volume and volume != next_volume)):
            leaf.has_juan_boundary_after = True
            leaf.break_reason = 'juan_boundary'
    return [leaf for _, leaf in loaded]


def _formula_card_ocr_suspects(blocks, herbs, recovered_candidates) -> list[dict]:
    """仅将能在本页原文精确定位的待核候选交给校勘。"""
    by_ref = {b.block_ref: b for b in blocks}
    rows, seen = [], set()

    def add(evidence, quote, suggested, kind, reason):
        if not evidence:
            return False
        get = evidence.get if isinstance(evidence, dict) else lambda k, default=None: getattr(evidence, k, default)
        block = by_ref.get(get('block_ref'))
        start, end = get('start'), get('end')
        quote = quote or get('quote', '')
        if (not block or get('page_id') != block.page_id or type(start) is not int
                or type(end) is not int or not (0 <= start < end <= len(block.text))
                or block.text[start:end] != quote):
            return False
        key = (block.block_ref, start, end, kind, suggested)
        if key not in seen:
            seen.add(key)
            rows.append(dict(block_ref=block.block_ref, start=start, end=end, quote=quote,
                             suggested_text=suggested, kind=kind, reason=reason))
        return True

    for h in herbs:
        if h.canonical_herb_candidate and h.herb_candidate_status == '待核':
            add(h.herb_evidence, h.raw_herb, h.canonical_herb_candidate, 'herb_typo', '药名疑似错字，请核对原文。')
        if h.canonical_dose_candidate and h.dose_candidate_status == '待核':
            # 优先采用候选自身携带的本页证据，避免跨页剂量误定位。
            evidence = [c.get('evidence') for c in h.dose_candidates if isinstance(c, dict) and c.get('evidence')]
            evidence.append(h.dose_evidence)
            for span in evidence:
                if add(span, '', h.canonical_dose_candidate, 'dose_typo', '剂量疑似错字，请核对原文。'):
                    break
        if h.dose_status == '待核' and h.dose_conflict_reason:
            summary = '、'.join(str(c.get('dose') or c.get('reason') or '') for c in h.dose_candidates if isinstance(c, dict))
            reason = f'剂量或归属存在冲突，需人工核对：{h.dose_conflict_reason}；候选：{summary or h.raw_dose or "无"}。'
            add(h.herb_evidence, h.raw_herb, '', 'field_conflict', reason)
    for c in recovered_candidates:
        if c.status == '待核' and c.canonical_herb_candidate:
            add(c.herb_evidence, c.raw_herb, c.canonical_herb_candidate, 'herb_typo', '疑似遗漏药名，请核对原文。')
    return rows


def _derive_card_structure(ocr, preceding_half_leaves, card_client, protected_block_refs=None):
    """从共用方剂记录派生图谱和表格，并补充未覆盖的本草正文。"""
    if card_client is None and not CONFIG.llm.enabled:
        raise HTTPException(status_code=503, detail='方剂卡片模式需要启用可用的大模型后端，请检查服务端配置。')
    try:
        prior_herb_records = None
        if preceding_half_leaves:
            prior = store.get_page(preceding_half_leaves[-1].half_id) or {}
            extraction = prior.get('extraction') or {}
            if extraction.get('mode') == 'formula_card':
                prior_herb_records = extraction.get('herb_records')
        result = run_formula_card_two_stage_extraction(ocr.blocks, preceding_half_leaves or [], client=card_client, is_demo=ocr.is_demo, prior_herb_records=prior_herb_records)
    except Exception:
        raise HTTPException(status_code=503, detail='方剂卡片抽取失败，请检查服务端配置后重试。')
    if result['stage1_result'].status == 'failure':
        raise HTTPException(status_code=503, detail='方剂卡片抽取失败，请检查服务端配置后重试。')
    merged = result['result']
    candidates = apply_d1_local_candidates(ocr.blocks, merged.formula_records, merged.herb_records)
    derived = derive_outputs_from_records(ocr.page_id, merged.formula_records, candidates['herb_records'], ocr.blocks,
        printed_tables=[t.to_dict() for t in ocr.tables], is_demo=ocr.is_demo, ocr=ocr,
        enable_small_columns=CONFIG.ocr.small_columns_enabled,
        small_columns_server_fallback=CONFIG.ocr.small_columns_server_enabled, protected_block_refs=protected_block_refs)
    formulas, herbs = derived['formula_records'], derived['herb_records']
    covered = set()
    for f in formulas:
        for span in [f.evidence] + [a.evidence for a in f.attributes]:
            if span and span.page_id == ocr.page_id:
                covered.add(span.block_ref)
    for h in herbs:
        for span in (h.herb_evidence, h.dose_evidence, h.shared_dose_evidence, h.processing_evidence, h.condition_evidence):
            if span and span.page_id == ocr.page_id:
                covered.add(span.block_ref)
    body = [b for b in ocr.blocks if b.kind != 'small_column_evidence' and b.text.strip() and b.block_ref not in covered]
    entities, triples = list(derived['entities']), list(derived['triples'])
    rule_entities, rule_candidates, unresolved = extract_all_audited(body, is_demo=ocr.is_demo)
    rule_triples = build_triples(rule_entities, body, rule_candidates)
    # 规则侧只补充本草属性，避免把未完整覆盖的方剂正文重新解释为组成。
    allowed = {'性味', '归经', '功效', '主治', '别名'}
    herb_names = {e.name for e in rule_entities if e.type == '药材'}
    rule_triples = [t for t in rule_triples if t.head in herb_names and t.relation in allowed
                    and not (set(t.evidence_refs) & covered)]
    names = {v for t in rule_triples for v in (t.head, t.tail)}
    entity_keys = {(e.name, e.type, e.entry_id) for e in entities}
    for e in rule_entities:
        key = (e.name, e.type, e.entry_id)
        if e.name in names and key not in entity_keys:
            entities.append(e); entity_keys.add(key)
    triple_keys = {(t.head, t.relation, t.tail, t.entry_id, t.qualifier) for t in triples}
    for t in rule_triples:
        key = (t.head, t.relation, t.tail, t.entry_id, t.qualifier)
        if key not in triple_keys:
            triples.append(t); triple_keys.add(key)
    formula_extraction = derived['formula_extraction']
    formula_extraction.setdefault('continuation_hints', [])
    formula_extraction['_printed_tables'] = [t.to_dict() for t in ocr.tables]
    if CONFIG.ocr.small_columns_enabled:
        ocr.blocks.extend(derived['small_column_evidence'])
        formula_extraction['small_columns_audit'] = derived['small_columns_audit']
    extraction = {'mode': 'formula_card', 'model': CONFIG.llm.model, 'prompt_version': FORMULA_CARD_PROMPT_VERSION,
                  'status': 'success_with_relations' if triples else 'success_no_relations',
                  'continuation_sources': [{'prior_page_id': f.evidence.page_id, 'prior_block_ref': f.evidence.block_ref,
                                            'entry_id': f.entry_id, 'formula_name': f.formula_name}
                                           for f in formulas if f.is_continuation],
                  'formula_records': [f.to_dict() for f in formulas], 'herb_records': [h.to_dict() for h in herbs],
                  'recovered_candidates': [c.to_dict() for c in candidates['recovered_candidates']],
                  'ocr_suspects': _formula_card_ocr_suspects(ocr.blocks, herbs, candidates['recovered_candidates']),
                  'cross_page_shared_doses': result.get('cross_page_shared_doses', [])}
    return {'entities': entities, 'triples': triples, 'unresolved': merged.unresolved + unresolved,
            'formula_extraction': formula_extraction, 'extraction': extraction}


def _uses_previous_leaves(selected: str, blocks: Sequence[Block]) -> bool:
    if selected == "formula_card":
        return True
    if selected == "auto":
        if CONFIG.llm.backend.lower() == "cloud" and not CONFIG.llm.review_enabled:
            return False
    elif selected not in {"rules", "hybrid"}:
        return False
    # 独立方题起始的正文没有可续接的前缀，不应因前页修订而标脏。
    from extract.formula_segments import _Stream, _starts
    stream = _Stream(blocks)
    starts = _starts(stream)
    prefix = stream.norm[:starts[0]["start"]] if starts else stream.norm
    from extract.rule_continuation import may_continue
    return may_continue(prefix)


def _derive_page_structure(ocr: OCRResult, selected: str, *, preceding_half_leaves: Sequence[HalfLeafContext] | None = None, card_client=None, protected_block_refs=None, book_text=False) -> Dict[str, Any]:
    """Run the selected extraction pipeline without publishing anything."""
    # Crop evidence is regenerated from the image after extracting the main text.
    ocr.blocks = [b for b in ocr.blocks if b.kind != 'small_column_evidence']
    if selected not in {"auto", "rules", "cloud", "hybrid", "formula_card"}:
        raise HTTPException(status_code=503, detail="抽取配置无效，请检查 TCM_EXTRACT_BACKEND。")
    if selected == "formula_card":
        return _derive_card_structure(ocr, preceding_half_leaves, card_client, protected_block_refs=protected_block_refs)
    hybrid = selected == "hybrid" or (selected == "auto" and CONFIG.llm.review_enabled and CONFIG.llm.enabled)
    cloud = selected == "cloud" or (selected == "auto" and not hybrid and CONFIG.llm.backend.lower() == "cloud")
    if cloud:
        if CONFIG.llm.backend.lower() != "cloud" or not CONFIG.llm.enabled:
            raise HTTPException(status_code=503, detail="云端抽取配置不完整，请检查服务端配置。")
        try:
            refs = [b.block_ref for b in ocr.blocks]
            call = extract_candidates(ocr.blocks, refs)
            validated = validate_candidates(ocr.blocks, refs, call, is_demo=ocr.is_demo)
        except Exception:
            raise HTTPException(status_code=503, detail="云端抽取调用或结果处理失败，可重试。")
        if validated.status == "failure":
            safe_errors = {"authentication", "model_unavailable", "rate_limit", "timeout", "server_error", "invalid_response", "truncated", "connection_error", "configuration", "invalid_protocol", "invalid_output", "invalid_input", "http_error", "scope_detection_failed"}
            code = validated.error if validated.error in safe_errors else "unknown_error"
            raise HTTPException(status_code=503, detail=f"云端抽取失败（{code}），可检查配置后重试。")
        entities, triples, unresolved = validated.entities, validated.triples, validated.unresolved
        extraction = {"mode": "cloud", "model": CONFIG.llm.model, "prompt_version": PROMPT_VERSION,
                      "protocol_version": PROTOCOL_VERSION,
                      "status": "success_with_relations" if triples else "success_no_relations"}
    else:
        entities, candidates, unresolved = extract_all_audited(ocr.blocks, is_demo=ocr.is_demo)
        triples = build_triples(entities, ocr.blocks, candidates)
        extraction = {"mode": "rules", "model": "", "prompt_version": "", "protocol_version": "",
                      "status": "success_with_relations" if triples else "success_no_relations"}
        if hybrid:
            # Preserve a separate seed even if a review implementation unexpectedly mutates its inputs.
            seed = copy.deepcopy((entities, triples, unresolved))
            stats = dict(rule_entities_in=len(entities), rule_triples_in=len(triples), entities_rejected=0,
                         relations_rejected=0, entities_added=0, relations_added=0, rejected_additions=0,
                         invalid_rejections=0, unresolved_count=len(unresolved), ocr_suspects_count=0)
            ocr_suspects = []
            call = {"error": "configuration"}
            t_review = time.perf_counter()
            try:
                if CONFIG.llm.enabled:
                    call = review_candidates(ocr.blocks, entities, triples, unresolved)
                t_merge = time.perf_counter()
                merged = merge_review_result(ocr.blocks, *copy.deepcopy(seed), call, is_demo=ocr.is_demo,
                                             drop_uncertain_relations=True)
                entities, triples, unresolved = merged.entities, merged.triples, merged.unresolved
                status, error, stats = merged.status, merged.error, merged.stats
                ocr_suspects = list(merged.ocr_suspects) if status != "fallback" else []
                logger.info(
                    "hybrid review page=%s status=%s error=%s review_ms=%d merge_ms=%d added=(%d,%d) rejected=(%d,%d) rejected_add=%d",
                    ocr.page_id, status, error or "-", int((t_merge - t_review) * 1000),
                    int((time.perf_counter() - t_merge) * 1000),
                    stats.get("entities_added", 0), stats.get("relations_added", 0),
                    stats.get("entities_rejected", 0), stats.get("relations_rejected", 0),
                    stats.get("rejected_additions", 0),
                )
            except Exception:
                entities, triples, unresolved = seed
                status, error = "fallback", "review_failed"
                ocr_suspects = []
                stats["ocr_suspects_count"] = 0
            # Model names and errors are allowlisted; provider payloads never enter metadata.
            model = call.get("model") if isinstance(call, dict) else None
            model = model or CONFIG.llm.model
            secret = os.environ.get("TCM_LLM_API_KEY", "")
            if not isinstance(model, str) or not re.fullmatch(r"[\w.\-/:]{1,256}", model) or (secret and secret in model):
                model = ""
            safe_errors = {"configuration", "authentication", "model_unavailable", "rate_limit", "server_error",
                           "http_error", "timeout", "connection_error", "invalid_response", "truncated", "invalid_input",
                           "client_error", "invalid_protocol", "invalid_output", "invalid_mapping", "invalid_rule_results",
                           "validation_gate_failed", "invalid_merged_results", "review_failed"}
            extraction = {"mode": "hybrid_fallback" if status == "fallback" else "hybrid", "model": model,
                          "prompt_version": REVIEW_PROMPT_VERSION, "protocol_version": REVIEW_PROTOCOL_VERSION,
                          "status": status, "review_stats": stats, "ocr_suspects": ocr_suspects}
            if status == "fallback":
                extraction["llm_error"] = error if isinstance(error, str) and error in safe_errors else "review_failed"
    # 未确认归属随页入库：这些行「找不到可确认主体」，不产出关系，
    # 但记录要能事后核查（page_id / line_id / 关系 / 客体 / 原因 / bbox）。
    segmented = extract_formula_candidates(ocr.blocks)
    formula_extraction = extract_formula_rows(ocr.blocks, segmented['candidates'])
    formula_extraction['continuation_hints'] = segmented['continuation_hints']
    if not cloud:
        triples = reconcile_formulas(ocr, formula_extraction, extraction, entities, triples, unresolved,
                                     preceding_half_leaves)
    if CONFIG.ocr.small_columns_enabled and not book_text:
        try:
            from ocr.small_columns_attach import attach_small_columns
            evidence, formula_extraction, small_audit = attach_small_columns(
                ocr, formula_extraction, server_fallback=CONFIG.ocr.small_columns_server_enabled,
                protected_block_refs=protected_block_refs)
            ocr.blocks.extend(evidence)
            formula_extraction['small_columns_audit'] = small_audit
        except Exception as exc:
            # 原 OCR 与基线方表不变；实验失败不能导致错写剂量。
            logger.exception('小字证据回退：%s', type(exc).__name__)
            formula_extraction['small_columns_audit'] = {'enabled': True, 'fallback': True,
                                                          'reason': type(exc).__name__}
    if not cloud:
        if CONFIG.ocr.small_columns_enabled and not book_text:
            sync_small_column_doses(ocr, formula_extraction, entities, triples)
        add_local_suspects(ocr.blocks, formula_extraction, extraction)
        if extraction["mode"] == "rules":
            extraction["status"] = "success_with_relations" if triples else "success_no_relations"
        extraction["rule_version"] = "formula-scope-3"
    # 保存原书表结构以便 JSON 快照不可读时从 SQLite 恢复。
    formula_extraction['_printed_tables'] = [t.to_dict() for t in ocr.tables]
    return {"entities": entities, "triples": triples, "unresolved": unresolved,
            "formula_extraction": formula_extraction, "extraction": extraction}


@_serialized_ingest
def _ingest(ocr: OCRResult, *, book_id=None, page_no=None, upload_request=None,
            rerun_token=None, legacy_upload=False, prior_snap=None) -> Dict[str, Any]:
    """抽取页面结构，生成图谱并提交入库。"""
    selected = CONFIG.llm.extract_backend.lower()
    previous_meta = store.get_page_metadata(ocr.page_id) or {}
    protected_block_refs = set(store.get_human_confirmed_block_fingerprints(ocr.page_id))
    use_prior = (selected == "formula_card" or
                 bool(book_id or previous_meta.get("book_id")) and _uses_previous_leaves(selected, ocr.blocks))
    if use_prior:
        preceding = _build_preceding_half_leaves(ocr.page_id, book_id=book_id, page_no=page_no)
        derived = _derive_page_structure(ocr, selected, preceding_half_leaves=preceding, protected_block_refs=protected_block_refs)
    else:
        derived = _derive_page_structure(ocr, selected, protected_block_refs=protected_block_refs)
    if prior_snap:
        _reapply_confirmed_cross_page_shared_doses(ocr.page_id, ocr, derived,
            (prior_snap.get("extraction") or {}).get("applied_cross_page_shared_doses"))
    entities, triples, unresolved = derived["entities"], derived["triples"], derived["unresolved"]
    formula_extraction, extraction = derived["formula_extraction"], derived["extraction"]
    if use_prior:
        current_meta = previous_meta
        fields = ('page_id', 'identity_token', 'content_version', 'book_id', 'page_no')
        preceding_meta = [store.get_page_metadata(leaf.half_id) for leaf in preceding]
        following_meta = [store.get_page_metadata(c.get('target_page_id')) for c in
                          extraction.get('applied_cross_page_shared_doses') or [] if c.get('target_page_id')]
        target_page_no = page_no if page_no is not None else current_meta.get('page_no')
        preceding_meta = store._effective_preceding_pages([p for p in preceding_meta if p], target_page_no)
        extraction['dependency_snapshot'] = {
            'version': 1, 'check_preceding_context': True, 'max_leaves': 3,
            'book_id': (book_id if book_id is not None else current_meta.get('book_id')) or '',
            'page_no': target_page_no,
            'preceding': [{k: p.get(k) for k in fields} for p in preceding_meta if p],
            'following': [{k: p.get(k) for k in fields} for p in following_meta if p]}
    graph = build_graph(triples, entities)
    response = {
        "page_id": ocr.page_id,
        "blocks": len(ocr.blocks),
        "entities": len(entities),
        "triples": len(triples),
        "unresolved": len(unresolved),
        "graph_nodes": len(graph.nodes),
        "graph_edges": len(graph.edges),
        "extraction": extraction,
        **_tables_payload(ocr.to_dict(), [b.to_dict() for b in ocr.blocks], formula_extraction),
        "formula_continuation_hints": formula_extraction['continuation_hints'],
        "formula_extraction_status": "stored",
        "vlm_review_status": ocr.vlm_review_status,
        "vlm_review_audit": ocr.vlm_review_audit,
        "engine": ocr.engine,
        "rec_model": _ocr_model(ocr),
        "model_loaded": ocr.model_loaded,
        "notes": ocr.notes,
        **_flags_for(ocr),
        "disclaimer": DISCLAIMER,
    }
    if upload_request is not None:
        formula_groups = aggregate_formulas({"pages": [{"page": ocr.to_dict(), "blocks": ocr.blocks,
                                                        "formula_extraction": formula_extraction}]})
        response["page_summary"] = {
            "block_count": len(ocr.blocks), "entity_count": len(entities),
            "triple_count": len(triples), "unresolved_count": len(unresolved),
            "formula_count": sum(len(group["entries"]) for group in formula_groups),
        }
        upload_request = {**upload_request, "response": response}
    destination = ({"book_id": book_id, "page_no": page_no, "upload_request": upload_request}
                   if upload_request is not None else {})
    stat = store.save_page(ocr, entities, triples, unresolved=unresolved,
                           formula_extraction=formula_extraction, extraction_meta=extraction,
                           rerun_token=rerun_token, legacy_upload=legacy_upload,
                           **destination)
    if "upload_replay" in stat:
        return {**stat["upload_replay"], "_upload_replay": True}
    response["ingest"] = stat
    _refresh_books(previous_meta.get('book_id'), stat.get("book_id"))
    try:
        export_graph_json(graph)
    except OSError:
        logger.warning("图谱镜像写入失败，页面数据仍可从数据库读取")

    # 新页面入库 → 语义索引后台增量重建（不阻塞本次请求）
    try:
        kick_rebuild()
    except Exception:
        pass

    _STATE.update({
        "page_id": ocr.page_id,
        "ocr": ocr,
        "blocks": ocr.blocks,
        "entities": entities,
        "triples": triples,
        "unresolved": unresolved,
        "extraction": extraction,
        "graph": graph,
        "vector_index": build_index([b for b in ocr.blocks if b.kind != 'small_column_evidence']),
        "last_ingest": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    return response


def _save_ocr_only(ocr: OCRResult, *, book_id=None, page_no=None, upload_request=None,
                   rerun_token=None, legacy_upload=False) -> Dict[str, Any]:
    prior = store.get_page(ocr.page_id) or {}
    entities, triples = prior.get("entities") or [], prior.get("triples") or []
    unresolved = prior.get("unresolved") or []
    response = {"page_id": ocr.page_id, "blocks": len(ocr.blocks), "entities": len(entities),
                "triples": len(triples), "unresolved": len(unresolved),
                **_tables_payload(ocr.to_dict(), [b.to_dict() for b in ocr.blocks], prior.get("formula_extraction")),
                "formula_extraction_status": "stored" if prior.get("extracted_content_version") is not None else "not_generated",
                "vlm_review_status": ocr.vlm_review_status, "vlm_review_audit": ocr.vlm_review_audit,
                "engine": ocr.engine, "rec_model": _ocr_model(ocr), "model_loaded": ocr.model_loaded,
                "notes": ocr.notes, **_flags_for(ocr), "disclaimer": DISCLAIMER}
    if upload_request is not None:
        response["page_summary"] = dict(block_count=len(ocr.blocks), entity_count=len(entities),
                                        triple_count=len(triples), unresolved_count=len(unresolved), formula_count=0)
        upload_request = {**upload_request, "response": {**response, **_state_fields(prior)}}
    stat = store.save_ocr_page(ocr, book_id=book_id, page_no=page_no, upload_request=upload_request,
                               rerun_token=rerun_token, legacy_upload=legacy_upload)
    if "upload_replay" in stat:
        return {**stat["upload_replay"], "_upload_replay": True}
    snap = store.get_page(ocr.page_id) or {}
    response.update(ingest=stat, **_state_fields(snap))
    _refresh_books((prior.get('page') or {}).get('book_id'), stat.get("book_id"))
    try:
        kick_rebuild()
    except Exception:
        logger.warning("语义索引重建未启动", exc_info=True)
    if not prior or _STATE.get("page_id") == ocr.page_id:
        ent = [Entity.from_dict(e) for e in entities]
        tri = [Triple.from_dict(t) for t in triples]
        _STATE.update(page_id=ocr.page_id, ocr=ocr, blocks=ocr.blocks, entities=ent, triples=tri,
                      unresolved=unresolved, extraction=prior.get("extraction"), graph=build_graph(tri, ent),
                      vector_index=build_index([b for b in ocr.blocks if b.kind != "small_column_evidence"]))
    return response


def _extract_page_now(page_id: str, *, card_client=None) -> Dict[str, Any]:
    snap = store.get_page_extraction_snapshot(page_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="页面不存在")
    if book_generation.has_generation(snap.get("book_id")):
        raise HTTPException(status_code=409, detail="书内页面只保存正文，请在全书知识库生成整书方剂表。")
    selected = CONFIG.llm.extract_backend.lower()
    use_prior = _uses_previous_leaves(selected, snap["ocr"].blocks)
    preceding_pages = snap.get('preceding_pages', []) if use_prior else []
    shared = (snap.get('extraction') or {}).get('applied_cross_page_shared_doses')
    following = snap.get('following_page') if shared and selected == 'formula_card' else None
    def dependency(page):
        return {k: page.get(k) for k in ('page_id', 'identity_token', 'content_version', 'book_id', 'page_no')}
    deps = [dependency(p) for p in store._effective_preceding_pages(preceding_pages, snap.get('page_no'))]
    following_deps = [dependency(following)] if following else []
    dep_key = (tuple(store._dependency_signature(p) for p in deps),
               tuple(store._dependency_signature(p) for p in following_deps))
    key = (page_id, snap["identity_token"], snap["content_version"],
           snap.get('book_id') or '', snap.get('page_no'), selected, dep_key)
    with _EXTRACT_FLIGHT_LOCK:
        flight = _EXTRACT_IN_FLIGHT.get(key)
        owner = flight is None
        if owner:
            flight = {"event": threading.Event(), "result": None, "error": None}
            _EXTRACT_IN_FLIGHT[key] = flight
    if not owner:
        flight["event"].wait()
        if flight["error"] is not None:
            raise flight["error"]
        return flight["result"]
    try:
        preceding = _build_half_leaves_from_snapshot(snap) if use_prior else []
        ocr = snap["ocr"]
        derived = _derive_page_structure(ocr, selected, preceding_half_leaves=preceding if use_prior else None, card_client=card_client, protected_block_refs=set(store.get_human_confirmed_block_fingerprints(page_id)))
        if shared:
            _reapply_confirmed_cross_page_shared_doses(page_id, ocr, derived, shared, following_page=following)
        stat = store.save_page_extraction(page_id, identity_token=snap["identity_token"],
            expected_content_version=snap["content_version"], dependency_versions=deps + following_deps,
            expected_book_id=snap.get('book_id'), expected_page_no=snap.get('page_no'),
            check_preceding_context=use_prior, expected_preceding=deps,
            expected_following=following_deps,
            entities=derived["entities"], triples=derived["triples"], unresolved=derived["unresolved"],
            formula_extraction=derived["formula_extraction"], extraction_meta=derived["extraction"],
            small_column_evidence=[b for b in ocr.blocks if b.kind == "small_column_evidence"])
        saved = store.get_page(page_id) or {}
        graph = build_graph(derived["triples"], derived["entities"])
        try:
            export_graph_json(graph)
        except OSError:
            logger.warning("图谱镜像写入失败", exc_info=True)
        _refresh_books(stat.get("book_id"))
        if _STATE.get("page_id") == page_id:
            _STATE.update(ocr=ocr, blocks=ocr.blocks, entities=derived["entities"], triples=derived["triples"],
                          unresolved=derived["unresolved"], extraction=derived["extraction"], graph=graph,
                          vector_index=build_index([b for b in ocr.blocks if b.kind != "small_column_evidence"]))
        formula = derived["formula_extraction"]
        result = {"page_id": page_id, "blocks": len(ocr.blocks), "entities": len(derived["entities"]),
                  "triples": len(derived["triples"]), "unresolved": len(derived["unresolved"]),
                  "graph_nodes": len(graph.nodes), "graph_edges": len(graph.edges), "extraction": saved.get("extraction", derived["extraction"]),
                  **_tables_payload(ocr.to_dict(), [b.to_dict() for b in ocr.blocks], formula),
                  "formula_continuation_hints": formula.get("continuation_hints", []),
                  "formula_extraction_status": "stored", "ingest": stat, **_state_fields(store.get_page(page_id) or stat)}
        flight["result"] = result
        return result
    except BaseException as exc:
        flight["error"] = exc
        raise
    finally:
        with _EXTRACT_FLIGHT_LOCK:
            flight["event"].set()
            _EXTRACT_IN_FLIGHT.pop(key, None)


@app.post("/api/pages/{page_id:path}/extract")
def extract_page(page_id: str):
    return _extract_page_now(page_id)


async def _save_and_maybe_extract(ocr, auto_extract=False, **kwargs):
    result = await run_in_threadpool(_save_ocr_only, ocr, **kwargs)
    if _parse_bool(auto_extract) and not result.get("_upload_replay"):
        result.update(await run_in_threadpool(_extract_page_now, result["page_id"]))
        if "page_summary" in result:
            snap = store.get_page(result["page_id"]) or {}
            groups = aggregate_formulas({"pages": [{"page": snap.get("page") or {},
                "blocks": store.get_blocks(result["page_id"]), "formula_extraction": snap.get("formula_extraction")}]})
            result["page_summary"].update(entity_count=result["entities"], triple_count=result["triples"],
                                          unresolved_count=result["unresolved"],
                                          formula_count=sum(len(g["entries"]) for g in groups))
    return result


def _blocks_for(page_id: Optional[str]) -> List[Block]:
    """指定页只检索该页。无选页时使用内置示例。"""
    if not page_id:
        return load_demo_ocr("DEMO-001").blocks
    if page_id == _STATE["page_id"]:
        return _STATE["blocks"]
    return store.get_blocks(page_id)


def _current_graph() -> Optional[GraphData]:
    if _STATE["graph"] is not None:
        return _STATE["graph"]
    graph = load_graph_json()
    if graph is not None and graph.to_dict() == _STATE.get("_deleted_graph"):
        return None
    return graph


def _objects_for(page_id: Optional[str], blocks: List[Block],
                 is_demo: bool = True):
    """问答用的实体 / 三元组：**只用当前页**。

    优先用入库时保存的图谱（JSON 快照 → SQLite）；该页快照里没有三元组时
    （早期入库的页），用与入库同一套确定性规则基于本页原文就地重建，
    不引入任何新规则，也不跨页拼凑。
    """
    ent: List[Entity] = []
    tri: List[Triple] = []
    if page_id:
        ent, tri = _snapshot_objects(page_id)
    elif _STATE["triples"]:
        ent, tri = _STATE["entities"], _STATE["triples"]
    snap = store.get_page(page_id) if page_id else None
    if snap and "extracted_content_version" in snap and snap.get("extracted_content_version") is None and snap.get("extraction") is None:
        return [], []
    if tri or not blocks or (snap and "extraction" in snap):
        return ent, tri
    try:
        blocks = [b for b in blocks if b.kind != 'small_column_evidence']
        ent = ent or candidate_entities(blocks, is_demo=is_demo)
        return ent, build_triples(ent, blocks,
                                  candidate_triples(blocks, is_demo=is_demo))
    except Exception:
        return ent, tri


def _cross_page_hits(page_id: str, question: str) -> int:
    """统计「同一问题在其他页命中多少条关系」——只写进 trace，绝不作为证据。"""
    try:
        intent, term = detect_intent(question)
        if not intent:
            return 0
        total = 0
        for p in store.list_pages():
            pid = p.get("page_id") if isinstance(p, dict) else getattr(p, "page_id", "")
            if not pid or pid == page_id:
                continue
            _e, tris = _snapshot_objects(pid)
            if not tris:
                continue
            total += int(run_query(intent, term, tris, page_id=pid).get("count") or 0)
        return total
    except Exception:
        return 0


def _library_blocks() -> List[Block]:
    """全库问答的字面检索与向量索引使用相同的非示例页范围。"""
    blocks: List[Block] = []
    for item in store.list_pages():
        if isinstance(item, dict) and item.get("is_demo"):
            continue
        pid = item.get("page_id") if isinstance(item, dict) else getattr(item, "page_id", "")
        if not pid:
            continue
        try:
            blocks.extend(store.get_blocks(pid))
        except Exception:
            logger.warning("全库问答读取页面失败：%s", pid, exc_info=True)
    return blocks


def _library_objects():
    """全库问答的图谱兜底：汇总非示例页的实体与三元组。"""
    entities: List[Entity] = []
    triples: List[Triple] = []
    for item in store.list_pages():
        if isinstance(item, dict) and item.get("is_demo"):
            continue
        pid = item.get("page_id") if isinstance(item, dict) else getattr(item, "page_id", "")
        if not pid:
            continue
        try:
            ents, tris = _snapshot_objects(pid)
            entities.extend(ents)
            triples.extend(tris)
        except Exception:
            logger.warning("全库问答读取图谱失败：%s", pid, exc_info=True)
    return entities, triples


def _snapshot_objects(page_id: str):
    """按页取实体 / 三元组（JSON 快照优先，SQLite 兜底），用于按页重建图谱。"""
    snap = store.get_page(page_id) or {}
    ents_raw = snap.get("entities") or []
    tris_raw = snap.get("triples") or []
    entities = [e if isinstance(e, Entity) else Entity.from_dict(e) for e in ents_raw]
    triples = [t if isinstance(t, Triple) else Triple.from_dict(t) for t in tris_raw]
    if not entities and "extraction" not in snap:
        entities = store.get_entities(page_id)
    if not triples and "extraction" not in snap:
        triples = store.get_triples(page_id)
    return entities, triples


# ------------------------------------------------------------------
# 页面与静态资源
# ------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def index_page():
    return FileResponse(CONFIG.paths.web_dir / "index.html", media_type="text/html; charset=utf-8",
                        headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY",
                                 "Content-Security-Policy": "frame-ancestors 'none'"})


@app.get("/home", include_in_schema=False)
def home_page():
    """兼容原有智能问答入口。"""
    return RedirectResponse("/?view=smartqa")


@app.get("/lounge", include_in_schema=False)
def lounge_page():
    """聊天室页面（新增）：游客之间跨设备互通，纯前端渲染 + 两条内存接口。"""
    return FileResponse(CONFIG.paths.web_dir / "lounge.html", media_type="text/html; charset=utf-8")


@app.get("/collate", include_in_schema=False)
def collate_page():
    """人工校勘工作台：原图 / 文本 / 结构三栏；草稿与确认走 /api/pages/{id}/collation/*。"""
    return FileResponse(CONFIG.paths.web_dir / "collate.html", media_type="text/html; charset=utf-8")



class WebAssets(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        if Path(path).suffix.lower() in {".css", ".js", ".html"}:
            response.headers["Cache-Control"] = "no-cache"
        return response


CONFIG.paths.uploads_dir.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=str(CONFIG.paths.uploads_dir)), name="uploads")
app.mount("/static", WebAssets(directory=str(CONFIG.paths.web_dir)), name="static")


# ------------------------------------------------------------------
# 元信息
# ------------------------------------------------------------------

@app.get("/api/llm")
def llm_status():
    """大模型状态探活（兼容云端 OpenAI 兼容接口与本机 Ollama/vLLM）。

    只读探测，不触发推理；任一步失败都返回 ready=False，前端据此提示。
    """
    import urllib.request

    backend = (CONFIG.llm.backend or "").strip().lower()
    cfg = {
        "backend": CONFIG.llm.backend,
        "model": CONFIG.llm.model,
        "enabled": CONFIG.llm.enabled,
        "is_cloud": backend == "cloud",
    }
    if not CONFIG.llm.enabled:
        return {**cfg, "reachable": False, "models": [],
                "ready": False, "note": "大模型未启用（请配置 TCM_LLM_BACKEND=cloud/ollama/vllm）"}

    if backend == "cloud":
        return {
            **cfg,
            "reachable": True,
            "models": [CONFIG.llm.model] if CONFIG.llm.model else [],
            "ready": True,
            "note": f"云端模型已就绪（{CONFIG.llm.model}）",
        }

    base = (CONFIG.llm.base_url or "").rstrip("/")
    if backend == "vllm":
        models_url = (base if base.endswith("/v1") else base + "/v1") + "/models"
        try:
            req = urllib.request.Request(models_url, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict)]
            target_ready = not models or CONFIG.llm.model in models
            return {
                **cfg, "reachable": True, "models": models, "ready": target_ready,
                "note": f"本机 vLLM 已就绪（{CONFIG.llm.model}）" if target_ready else
                        f"可连接 vLLM，但模型 {CONFIG.llm.model} 未就绪",
            }
        except Exception as exc:
            return {**cfg, "reachable": False, "models": [], "ready": False,
                    "note": f"无法连接本机 vLLM：{type(exc).__name__}"}

    if base.endswith("/v1"):
        tags_url = base[:-3] + "/api/tags"
    else:
        tags_url = base + "/api/tags"
    try:
        req = urllib.request.Request(tags_url, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", [])]
        target_ready = any((m == CONFIG.llm.model or m.startswith(CONFIG.llm.model + ":"))
                           for m in models)
        return {
            **cfg, "reachable": True, "models": models,
            "ready": target_ready,
            "note": "本机 AI 助手已就绪" if target_ready else
                    f"可连接 Ollama，但模型 {CONFIG.llm.model} 尚未就绪（现有：{', '.join(models) or '无'}）",
        }
    except Exception as exc:
        return {**cfg, "reachable": False, "models": [],
                "ready": False,
                "note": f"无法连接本机 Ollama：{type(exc).__name__}"}


@app.get("/api/rag/status")
def rag_state():
    """知识库与语义索引状态：多少页 / 多少段 / 多少向量 / 模型 / 是否需重建。"""
    try:
        return rag_status()
    except Exception as exc:
        return {"enabled": False, "error": f"{type(exc).__name__}: {exc}"}


@app.post("/api/rag/rebuild")
def rag_rebuild(payload: Dict[str, Any] = Body(default={})):
    """强制重建语义索引（同步）。语料大时请留足时间，前端应显示进度提示。"""
    try:
        force = bool((payload or {}).get("force", True))
        return {"ok": True, "index": rebuild_now(force=force)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"重建失败：{type(exc).__name__}: {exc}")


# ---------------- 统一错误态：框架层的英文报错翻成可读中文 ----------------
# 评委与用户最常撞到的是 422（字段缺失 / 类型不对）：FastAPI 默认给
# {"detail":[{"type":"missing","loc":["body","question"],...}]}，前端只会看到一串英文。
# 这里统一成一句话，并保留定位信息（哪个字段），方便报错时对照。
_VALIDATION_TEXT = "请求参数不完整或格式不对"


@app.exception_handler(RequestValidationError)
async def _validation_error_handler(request, exc):
    errs = exc.errors() or []
    where = ""
    if errs:
        loc = [str(x) for x in (errs[0].get("loc") or [])
               if x not in ("body", "query", "path")]
        if loc:
            where = "（" + ".".join(loc) + "）"
    return JSONResponse(status_code=422,
                        content={"detail": _VALIDATION_TEXT + where, "errors": len(errs)})


@app.exception_handler(StarletteHTTPException)
async def _http_error_handler(request, exc):
    """只翻译 /api/* 的英文默认文案；页面与静态文件的 404 原样返回。"""
    detail = exc.detail
    path = getattr(getattr(request, "url", None), "path", "") or ""
    if path.startswith("/api/") and isinstance(detail, str):
        if exc.status_code == 404 and detail == "Not Found":
            detail = "接口不存在（404）：检查路径与方法是否写对"
        elif exc.status_code == 405 and detail == "Method Not Allowed":
            detail = "这个接口不支持该请求方法（405）"
    return JSONResponse(status_code=exc.status_code, content={"detail": detail},
                        headers=getattr(exc, "headers", None))


@app.get("/api/health")
def health():
    """配置快照与模块状态；不含密钥、不含任何实测指标。"""
    try:
        db = store.stats()
    except Exception as exc:
        db = {"error": type(exc).__name__}
    route = configured_engine()
    h1 = route == H1_ENGINE
    problem = None
    if h1:
        _rec_name, _rec_src = H1_MODEL, "local"
        _det_name, _det_src = H1_DETECTOR, "local"
        try:
            check_h1_files()
        except H1Error as exc:
            problem = str(exc)
    else:
        _, _rec_name, _rec_src = resolve_rec_model()
        _, _det_name, _det_src = resolve_det_model()
    return {
        "status": "ok",
        "config": CONFIG.summary(),
        "db": db,
        "current_page_id": _STATE["page_id"],
        "last_ingest": _STATE["last_ingest"],
        "modules": {
            "vlm": vlm_connection_status(),
            "book_import": {**book_import.pdf_backend_status(), "zip_ready": True,
                            "max_archive_upload_mb": int(CONFIG.server.max_archive_upload_mb),
                            "max_import_pages": int(CONFIG.server.max_import_pages)},
            "ocr": {"backend": H1_ENGINE if h1 else CONFIG.ocr.backend,
                    "layout_engine": route, "configuration_error": problem,
                    "current_page_engine": _STATE["ocr"].engine if _STATE["ocr"] else None,
                    "det_backend": "deim_v2" if h1 else det_backend_name(),
                    "rec_model_name": _rec_name,
                    "rec_model_source": _rec_src,
                    "det_model_name": _det_name,
                    "det_model_source": _det_src,
                    "model_loaded": bool(_STATE["ocr"] and _STATE["ocr"].model_loaded
                                         and (_STATE["ocr"].engine == H1_ENGINE) == h1),
                    "is_demo": bool(_STATE["ocr"] is None or _STATE["ocr"].is_demo)},
            "extract": {"backend": CONFIG.llm.extract_backend, "llm": CONFIG.llm.backend,
                        "llm_loaded": False, "is_demo": False,
                        "current_page": _STATE.get("extraction"),
                        "dictionary": dictionary_stats()},
            "graph": {"nodes": len(_STATE["graph"].nodes) if _STATE["graph"] else 0,
                      "is_demo": bool(_STATE["graph"].is_demo) if _STATE["graph"] else True},
            "qa": {"backend": CONFIG.llm.backend, "vector": CONFIG.vector.backend,
                   "is_demo": False},
        },
        "metrics": "五项实测指标见 data/reports/正式评测报告.md（合成集，非官方评测结果）",
        **(_flags_for(_STATE["ocr"]) if _STATE["ocr"] else {
            "is_demo": True,
            "badge": problem or "本地 OCR 已配置 · 请上传页面或加载示例",
            "note": "尚无已加载页面；后端能力由 /api/health 的 modules 字段给出",
            "model_loaded": False, "disclaimer": DISCLAIMER}),
    }


@app.get("/api/meta")
def meta():
    """前端常驻文案、示例问题、四步说明与词表规模。"""
    return {
        **page_banner(),
        "steps": [
            {"id": 1, "name": "上传古籍页", "api": "POST /api/pages"},
            {"id": 2, "name": "识别与结构化", "api": "GET /api/pages/{id}/ocr"},
            {"id": 3, "name": "图谱可视化", "api": "GET /api/graph?page_id=..."},
            {"id": 4, "name": "可溯源问答", "api": "POST /api/qa"},
        ],
        "questions": load_demo_questions(),
        "config": CONFIG.summary(),
        "dictionary": dictionary_stats(),
        "rec_model_name": _ocr_model(),
        "det_model_name": H1_DETECTOR if configured_engine() == H1_ENGINE else det_model_name(),
    }


_METRIC_ORDER = [
    ("cer", "字符错误率 CER", "lower"),
    ("field_f1", "字段级 F1", "higher"),
    ("table_structure", "表格结构还原", "higher"),
    ("traceability", "可溯源率", "higher"),
    ("refusal", "无依据拒答率", "higher"),
    ("answer_rate", "应答题正确作答率", "higher"),
]


@app.get("/api/lexicon/variants")
def api_lexicon_variants():
    """字形层对照表（繁简 / 异体 / 通假），供演示台在正文里加「原文形 → 正字」悬浮卡。

    只读 data/lexicon/异体字表.json：不改写原文、不改抽取结果、不参与评测计分。
    前端按「多字优先」匹配，单字条目不标（古籍里单字误标率高）。
    """
    path = CONFIG.paths.data_dir / "lexicon" / "异体字表.json"
    if not path.exists():
        return {"version": "", "entries": [], "count": 0,
                "note": "异体字表未随仓库提供，正文不做字形标注"}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="异体字表读取失败：%s" % exc)
    conf = raw.get("置信等级") or {}
    conf_map = {}
    if isinstance(conf, dict):
        conf_map = {str(k): str(v) for k, v in conf.items()}
    elif isinstance(conf, list):
        for item in conf:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                conf_map[str(item[0])] = str(item[1])
    entries, seen = [], set()
    for kind in ("繁简", "异体", "通假"):   # 同一原文形只留先出现的分类（繁简 > 异体 > 通假）
        table = raw.get(kind) or {}
        if not isinstance(table, dict):
            continue
        for src, dst in table.items():
            if not isinstance(src, str) or not isinstance(dst, str) or not src or not dst:
                continue
            if src in seen:
                continue
            seen.add(src)
            entries.append({"from": src, "to": dst, "kind": kind,
                            "confidence": conf_map.get(kind, "")})
    entries.sort(key=lambda e: (-len(e["from"]), e["from"]))
    return {"version": str(raw.get("版本") or ""),
            "source": raw.get("来源") or [],
            "confidence": conf_map,
            "entries": entries,
            "count": len(entries)}


@app.get("/api/metrics")
def metrics():
    """读取 eval/run_all.py 产出的 data/reports/评测明细.json，供前端展示评测概览。

    只读、不重算；文件缺失时返回 available=False，前端据此提示「尚未评测」。
    """
    path = CONFIG.paths.reports_dir / "评测明细.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"available": False, "items": [],
                "notice": "尚未生成评测明细，请先运行 python eval/run_all.py"}
    except (OSError, ValueError) as exc:
        return {"available": False, "items": [],
                "notice": f"评测明细读取失败（{type(exc).__name__}）"}
    if not isinstance(data, dict) or not isinstance(data.get("results"), dict):
        return {"available": False, "items": [], "notice": "评测明细格式不正确"}
    results = data["results"]
    items = []
    for key, label, better in _METRIC_ORDER:
        r = results.get(key)
        if not isinstance(r, dict):
            continue
        items.append({"key": key, "label": label, "better": better,
                      "value": r.get("value"), "threshold": r.get("threshold"),
                      "judge": r.get("judge"), "status": r.get("status"),
                      "detail": r.get("detail")})
    if not items:
        return {"available": False, "items": [], "notice": "评测明细没有可展示的指标"}
    extras = []
    for _key, _label, _note in (
        ("variant_hit", "异体字命中率", "字形对照命中，参考项，不计入达标判定"),
        ("field_f1_legacy", "字段级 F1（修正前对照）", "原值对齐口径，用来对照正式口径的提升"),
    ):
        _r = results.get(_key)
        if isinstance(_r, dict) and _r.get("value") is not None:
            extras.append({"key": _key, "label": _label, "value": _r.get("value"),
                           "detail": _r.get("detail"), "note": _note})
    dataset = data.get("dataset")
    if not isinstance(dataset, dict):
        dataset = {}
    test_pages = results.get("test_pages")
    return {"available": True, "items": items, "extras": extras,
            "generated_at": data.get("generated_at"),
            "gt_version": data.get("gt_version"),
            "test_only": results.get("test_only"),
            "test_pages": len(test_pages) if isinstance(test_pages, list) else None,
            "notice": data.get("notice"),
            "counts": dataset.get("counts"),
            "test_pages": dataset.get("test_pages"),
            "pages_total": dataset.get("pages_total"),
            "gt_version": data.get("gt_version"),
            "reproduce": data.get("reproduce")}


# ------------------------------------------------------------------
# ① 上传
# ------------------------------------------------------------------

def _check_image_bytes(raw: bytes) -> None:
    """校验上传内容确实是可解码的图片；不是则 400（不猜、不降级）。"""
    try:
        from PIL import Image
    except Exception:      # 没装 Pillow 时不做解码校验，交给 OCR 阶段报错
        return
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="图像无法解码：文件不是有效的图片（常见原因是把别的文件改了扩展名）。"
                   "请上传 png / jpg / bmp / webp / tif 格式的古籍扫描页。")


async def _validated_upload(file):
    suffix = Path(file.filename or "page.png").suffix.lower() or ".png"
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的格式 {suffix}：只接受 "
                   + " / ".join(sorted(s.lstrip('.') for s in ALLOWED_SUFFIXES)) + "。")

    try:
        raw = await file.read()
    except Exception as exc:                     # 读上传流失败：客户端问题
        logger.warning("读取上传流失败：%s", type(exc).__name__)
        raise HTTPException(status_code=400, detail="上传数据读取失败，请重新上传。")

    limit = int(CONFIG.server.max_upload_mb) * 1024 * 1024
    if len(raw) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"文件过大：{len(raw) / 1048576:.1f} MB，上限 "
                   f"{CONFIG.server.max_upload_mb} MB（可用 TCM_MAX_UPLOAD_MB 调整）。")

    _check_image_bytes(raw)

    return raw, suffix


def _check_ocr_adapter():
    if configured_engine() == H1_ENGINE:
        try:
            check_h1_files()
        except H1Error as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return
    adapter, notes = get_adapter()
    if adapter.name == "stub":
        raise HTTPException(
            status_code=503,
            detail="OCR 依赖不可用：未检测到 rapidocr-onnxruntime。"
                   "请先 pip install -r requirements.txt，再重启服务。"
                   f"（诊断：{'；'.join(notes)}）")



@app.post("/api/pages")
async def upload_page(
    file: Optional[UploadFile] = File(default=None),
    demo: str = Form(default="0"),
    page_id: Optional[str] = Form(default=None),
    book_id: Optional[str] = Form(default=None),
    page_no: Optional[str] = Form(default=None),
    request_id: Optional[str] = Form(default=None),
    request: Request = None,
    auto_extract: Optional[str] = Form(default=None),
):
    """上传古籍页图像。

    - 传 demo=1（或不传文件）→ 加载 data/demo/ 示例数据，保证零样本可演示；
    - 传文件 → 保存到 data/uploads/ 后走真实 OCR 流水线。

    失败一律**不降级成示例页**（阶段九 P0-4）：按原因返回 400 / 413 / 503 / 500，
    界面据此显示可读错误，而不是假装成功。
    """
    form = await request.form() if request is not None else {}
    if any(key in form for key in ("book_id", "page_no", "request_id")):
        page_no = form.get("page_no") if "page_no" in form else None
        request_id = form.get("request_id") if "request_id" in form else None
        return await _upload_to_book(book_id, page_no, request_id, file, demo, auto_extract)
    use_demo = demo.strip().lower() in {"1", "true", "yes", "on"} or file is None
    if use_demo:
        # 示例路径允许 demo_fallback：它就是示例数据本身
        ocr = await run_in_threadpool(run_demo, page_id or "DEMO-001")
        return JSONResponse(await _save_and_maybe_extract(ocr, auto_extract, legacy_upload=True))

    raw, suffix = await _validated_upload(file)
    _check_ocr_adapter()

    pid = page_id or new_page_id()
    dest = None
    try:
        while True:
            dest = CONFIG.paths.uploads_dir / f"{new_page_id()}{suffix}"
            try:
                with dest.open("xb") as fh:
                    fh.write(raw)
                break
            except FileExistsError:
                continue
        ocr = await run_in_threadpool(_run_ocr_without_review, str(dest), pid)
    except HTTPException:
        if dest is not None:
            dest.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if dest is not None:
            dest.unlink(missing_ok=True)
        logger.exception("上传处理失败：%s", type(exc).__name__)
        raise HTTPException(status_code=500,
                            detail=f"服务端处理异常（{type(exc).__name__}），详见服务端日志。")

    if ocr.is_demo or not ocr.model_loaded:
        dest.unlink(missing_ok=True)
        # 真实上传路径**不允许**降级成示例数据（阶段九 P0-4）
        logger.error("真实上传被降级为示例数据：page_id=%s notes=%s", pid, ocr.notes)
        raise HTTPException(
            status_code=503,
            detail="OCR 未能完成真实识别（模型加载失败或依赖缺失），本次不上传、不返回示例数据。"
                   f"诊断信息：{'；'.join(ocr.notes[-2:])}")

    ocr.notes.append(f"已接收上传图像：{file.filename}（{len(raw) / 1024:.0f} KB）；"
                     f"识别模型 {_ocr_model(ocr)}，耗时见日志")
    try:
        return JSONResponse(await _save_and_maybe_extract(ocr, auto_extract, legacy_upload=True))
    except (HTTPException, store.BookValidationError):
        if not store.image_is_referenced(str(dest)):
            dest.unlink(missing_ok=True)
        raise


@app.post("/api/books/{book_id}/pages")
async def upload_book_page(
    book_id: str,
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    demo: str = Form(default="0"),
    page_no: Optional[str] = Form(default=None),
    request_id: Optional[str] = Form(default=None),
    auto_extract: Optional[str] = Form(default=None),
):
    form = await request.form()
    page_no = form.get("page_no") if "page_no" in form else None
    request_id = form.get("request_id") if "request_id" in form else None
    return await _upload_to_book(book_id, page_no, request_id, file, demo, auto_extract)


def _upload_request_signatures(book_id, page_no, use_demo, raw, auto) -> tuple[str, str]:
    parts = [book_id, page_no, "demo" if use_demo else "image", hashlib.sha256(raw).hexdigest()]
    def digest(values):
        return hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    return digest([*parts, auto]), digest(parts)


def _upload_response(response):
    page_id = response["page_id"]
    page = store.get_page_metadata(page_id)
    if page is None:
        raise store.BookValidationError("upload_deleted", "该请求对应的页面已删除，不能再次上传")
    book_id = page["book_id"] or ""
    summary = None
    if book_id:
        _refresh_books(book_id)
        payload = book_knowledge.get_book_knowledge(book_id)
        if payload is not None:
            summary = _book_summary(payload)
    result = {key: value for key, value in response.items() if key not in ("_upload_replay", "_legacy_receipt")}
    result.update(_state_fields(store.get_page(page_id) or {}))
    counts = response.get("page_summary")
    if counts is None:
        snap = store.get_page(page_id)
        if snap is None:
            raise store.BookValidationError("upload_deleted", "该请求对应的页面已删除，不能再次上传")
        counts = {"block_count": len(snap.get("page", {}).get("blocks", [])),
                  "entity_count": len(snap.get("entities", [])),
                  "triple_count": len(snap.get("triples", [])),
                  "unresolved_count": len(snap.get("unresolved", [])),
                  "formula_count": len((snap.get("formula_extraction") or {}).get("formulas", []))}
    result.update(book_id=book_id, page_id=page_id, page_no=page["page_no"],
                  page_summary={**page, **counts}, book_summary=summary)
    return JSONResponse(result)


async def _recover_upload(receipt, request_id, auto):
    if receipt.get("_legacy_receipt") or not auto or receipt.get("extract_status") in ("not_requested", "succeeded"):
        return await run_in_threadpool(_upload_response, receipt)
    page_id = receipt["page_id"]
    updating_receipt = False
    try:
        current = await run_in_threadpool(store.is_page_extraction_current_for_snapshot, page_id, selected_backend=CONFIG.llm.extract_backend.lower())
        if not current:
            result = await run_in_threadpool(_extract_page_now, page_id)
            receipt.update(result)
        receipt.pop("page_summary", None)
        receipt["extract_status"] = "succeeded"
        updating_receipt = True
        await run_in_threadpool(store.update_upload_receipt, request_id, extract_status="succeeded", response=receipt)
        return await run_in_threadpool(_upload_response, receipt)
    except Exception as exc:
        if not updating_receipt:
            try:
                await run_in_threadpool(store.update_upload_receipt, request_id, extract_status="failed")
            except Exception:
                logger.exception("更新上传回执失败")
        status = exc.status_code if isinstance(exc, HTTPException) else (409 if isinstance(exc, store.BookValidationError) else 500)
        detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
        return JSONResponse(status_code=status, content={"detail": str(detail), "code": getattr(exc, "code", "extract_failed"), "page_id": page_id, "page_no": receipt.get("page_no"), "book_id": receipt.get("book_id", ""), "failure_stage": "extract", "ocr_saved": True, "extract_status": "failed"})


async def _upload_to_book(book_id, page_no, request_id, file, demo, auto_extract):
    book_id = book_id or ""
    if auto_extract and book_generation.has_generation(book_id):
        auto_extract = False
    number = None
    if page_no is not None:
        if (not isinstance(page_no, str) or not re.fullmatch(r"[0-9]+", page_no)
                or len(page_no.lstrip("0")) > 19):
            raise store.BookValidationError("invalid_page_no", "页号必须是 SQLite 范围内的正整数")
        number = int(page_no.lstrip("0") or "0")
        if number > 9223372036854775807 or (book_id and number < 1) or (not book_id and number != 0):
            raise store.BookValidationError("invalid_page_no", "书页页号必须为正整数，散页页号必须为零")
    if not book_id:
        number = 0
    if request_id is not None and (not isinstance(request_id, str) or not request_id.strip() or len(request_id) > 512):
        raise store.BookValidationError("invalid_request_id", "请求 ID 不能为空或超过 512 个字符")
    request_id = request_id if request_id is not None else uuid.uuid4().hex
    auto = _parse_bool(auto_extract)
    use_demo = demo.strip().lower() in {"1", "true", "yes", "on"}
    if not use_demo and file is None:
        raise HTTPException(status_code=400, detail="请上传图片，或显式选择示例")
    raw, suffix = (b"", "") if use_demo else await _validated_upload(file)
    signature, legacy_signature = _upload_request_signatures(book_id, number, use_demo, raw, auto)
    receipt = await run_in_threadpool(store.get_upload_receipt, request_id, signature, legacy_signature=legacy_signature)
    if receipt is not None:
        return await _recover_upload(receipt, request_id, auto)
    if book_id and store.get_book(book_id) is None:
        _book_not_found()
    if not use_demo:
        _check_ocr_adapter()
    pid = "upload-" + uuid.uuid4().hex
    dest = None
    try:
        if use_demo:
            ocr = await run_in_threadpool(run_demo, pid)
        else:
            while True:
                candidate = CONFIG.paths.uploads_dir / f"{new_page_id()}{suffix}"
                try:
                    with candidate.open("xb") as fh:
                        dest = candidate
                        fh.write(raw)
                    break
                except FileExistsError:
                    continue
            ocr = await run_in_threadpool(_run_ocr_without_review, str(dest), pid)
            if ocr.is_demo or not ocr.model_loaded:
                logger.error("真实上传未产生真实识别结果：页面 ID=%s", pid)
                raise HTTPException(status_code=503,
                                    detail="OCR 未能产生真实识别结果，模型加载失败或配置缺失；本次上传不会使用示例数据。"
                                           f"详细信息：{'；'.join(ocr.notes[-2:])}")
            ocr.notes.append(f"已接收上传图片 {file.filename}（{len(raw) / 1024:.0f} KB），识别模型 {_ocr_model(ocr)}。")
        response = await _save_and_maybe_extract(ocr, False, book_id=book_id, page_no=number,
                                           upload_request={"request_id": request_id, "signature": signature, "legacy_signature": legacy_signature, "extract_status": "pending" if auto else "not_requested"})
        if response.get("_upload_replay") and dest is not None:
            dest.unlink(missing_ok=True)
            dest = None
        receipt = await run_in_threadpool(store.get_upload_receipt, request_id, signature, legacy_signature=legacy_signature)
        return await _recover_upload(receipt, request_id, auto)
    except (HTTPException, store.BookValidationError):
        raise
    except Exception as exc:
        logger.exception("书内上传处理失败：%s", type(exc).__name__)
        raise HTTPException(status_code=500, detail=f"服务器处理异常（{type(exc).__name__}），请检查服务器日志。")
    finally:
        if dest is not None and not store.image_is_referenced(str(dest)):
            dest.unlink(missing_ok=True)


class _BookImportStart(BaseModel):
    whole_book: bool = False
    stage_id: StrictStr
    book_id: Optional[StrictStr] = ""
    title: Optional[StrictStr] = ""
    author: Optional[StrictStr] = ""
    dynasty: Optional[StrictStr] = ""
    description: Optional[StrictStr] = ""
    page_range: Optional[StrictStr] = ""
    dpi: Optional[StrictInt] = None
    auto_extract: bool = True

    class Config:
        extra = "forbid"


class _BookImportAction(BaseModel):
    action: Literal["pause", "resume", "cancel", "retry_failed"]

    class Config:
        extra = "forbid"


class _BookCreate(BaseModel):
    # 旧客户端未传模式时沿用原接口。工作台创建及整书导入显式启用新模式。
    whole_book: bool = False
    title: StrictStr
    description: StrictStr = ""
    author: StrictStr = ""
    dynasty: StrictStr = ""

    class Config:
        extra = "forbid"


class _BookEdit(BaseModel):
    title: Optional[StrictStr] = None
    description: Optional[StrictStr] = None
    author: Optional[StrictStr] = None
    dynasty: Optional[StrictStr] = None
    page_order: Optional[List[StrictStr]] = None

    class Config:
        extra = "forbid"


class _PageMove(BaseModel):
    book_id: StrictStr
    page_no: Optional[StrictInt] = None

    class Config:
        extra = "forbid"


class _BatchDeletePages(BaseModel):
    page_ids: List[StrictStr]
    force: bool = False

    class Config:
        extra = "forbid"


def _provided(model):
    # 兼容 Pydantic 1/2；显式 null 不是省略字段。
    fields = getattr(model, "model_fields_set", None)
    if fields is None:
        fields = getattr(model, "__fields_set__", set())
    values = {name: getattr(model, name) for name in fields}
    if any(value is None for value in values.values()):
        raise HTTPException(status_code=422, detail="请求字段不能为 null")
    return values


def _book_validation_error_handler_status(exc):
    if exc.code == "book_changed":
        return 409
    return {"vlm_review_not_found": 404, "vlm_review_stale": 409, "vlm_review_legacy_readonly": 409, "vlm_review_request_conflict": 409, "vlm_review_invalid_action": 409, "vlm_review_not_writable": 400, "book_not_found": 404, "page_no_conflict": 409, "request_id_conflict": 409,
              "upload_deleted": 409, "page_id_conflict": 409, "book_page_requires_rerun": 409,
              "rerun_stale": 409, "page_not_found": 404, "collation_protected": 409,
              "knowledge_revision_conflict": 409, "curation_not_found": 404,
              "import_job_not_found": 404, "import_item_not_found": 404,
              "import_job_paused": 409, "import_job_cancelled": 409,
              "import_item_busy": 409, "import_job_invalid_state": 409,
              "import_job_exists": 409, "extraction_stale": 409, "extraction_dependency_stale": 409, "extraction_page_changed": 409, "invalid_import_action": 400}.get(exc.code, 400)


@app.exception_handler(store.BookValidationError)
async def _book_validation_error_handler(request, exc):
    return JSONResponse(status_code=_book_validation_error_handler_status(exc), content={"code": exc.code, "detail": str(exc)})


def _book_not_found():
    raise store.BookValidationError("book_not_found", "书籍不存在")


def _knowledge(book_id):
    # 检查数据库中的 ID，避免将未知 ID 作为缓存路径使用。
    if store.get_book(book_id) is None:
        _book_not_found()
    payload = book_knowledge.get_book_knowledge(book_id)
    if payload is None:
        _book_not_found()
    return payload


def _book_summary(payload):
    return {**payload["book"], **{key: payload["stats"][key] for key in
            ("page_count", "formula_count", "node_count", "edge_count")}}


def _refresh_books(*book_ids):
    for book_id in set(book_ids) - {None, ""}:
        book_knowledge.refresh_book_knowledge(book_id)


def _clear_deleted_state(page_ids):
    mirror = load_graph_json()
    current = _STATE["graph"]
    if mirror is not None:
        mirror_ids = {item.page_id for item in [*mirror.nodes, *mirror.edges] if item.page_id}
        same_current = (_STATE["page_id"] in page_ids and isinstance(current, GraphData)
                        and mirror.to_dict() == current.to_dict())
        if mirror_ids.intersection(page_ids) or same_current:
            # 即使删除文件失败，本进程也不能重新展示已删除的镜像。
            _STATE["_deleted_graph"] = mirror.to_dict()
            try:
                (CONFIG.paths.store_dir / "graph.json").unlink(missing_ok=True)
            except OSError:
                logger.warning("删除过期图谱镜像失败", exc_info=True)
    if _STATE["page_id"] in page_ids:
        _STATE.update({"page_id": None, "ocr": None, "blocks": [], "entities": [],
                       "triples": [], "unresolved": [], "graph": None,
                       "vector_index": None, "extraction": None, "last_ingest": None})


class _BookExtractRequest(BaseModel):
    page_ids: Optional[List[str]] = None
    whole_book: bool = False
    engine: Literal["rules", "deepseek_primary"] = "rules"
    prompt: Literal["p1", "p2_primary"] = "p1"
    allow_cloud: StrictBool = False
    public_text: StrictBool = False
    source_stamp: Optional[StrictStr] = None


@app.get("/api/books/{book_id}/text")
def book_text(book_id: str):
    revision, _, items = book_generation.read_body(book_id)
    return {"book_id": book_id, "knowledge_revision": revision, "pages": list(text_pages(items))}


@app.post("/api/books/{book_id}/generate")
def generate_book(book_id: str):
    result = book_generation.generate(book_id, _derive_page_structure)
    _refresh_books(book_id)
    return result


@app.post("/api/books/{book_id}/ocr-review")
async def review_book_text(book_id: str, payload: Optional[_BookExtractRequest] = Body(default=None)):
    """一次发起整书 OCR 复核，按页处理原图，单页失败可单独重试。"""
    _, manifest, _ = await run_in_threadpool(book_generation.read_body, book_id)
    book_generation.require_multiple(manifest)
    if not vlm_connection_status()["configured"]:
        raise HTTPException(503, "未配置视觉大模型，可跳过二审直接生成整书方剂表。")
    requested = set(payload.page_ids) if isinstance(payload, _BookExtractRequest) and payload.page_ids is not None else None
    if requested is not None and not requested.issubset({p[0] for p in manifest}):
        raise HTTPException(400, "复核范围包含不属于本书的页面")
    result = {"reviewed": [], "failed": [], "failed_page_ids": [], "pending_manual_review": 0}
    for pid, page_no, identity, version in manifest:
        if requested is not None and pid not in requested:
            continue
        try:
            meta = store.get_page_metadata(pid) or {}
            if (meta.get("book_id"), meta.get("page_no"), meta.get("identity_token"), meta.get("content_version")) != (
                    book_id, page_no, identity, version):
                raise HTTPException(409, "页序或正文已修改，请重试")
            response = await vlm_review_page(pid)
            review = json.loads(response.body)["vlm_review"]
            result["pending_manual_review"] += review["pending_manual_review"]
            if review.get("status") == "partial":
                raise HTTPException(502, "部分文字未复核，已保留成功结果")
            result["reviewed"].append({"page_id": pid, "page_no": page_no, "applied": review["applied"]})
        except Exception as exc:
            reason = exc.detail if isinstance(exc, HTTPException) else "本页复核失败，已保留原文"
            result["failed"].append({"page_id": pid, "page_no": page_no, "reason": reason})
            result["failed_page_ids"].append(pid)
    return result


@app.post("/api/books/{book_id}/extract")
async def extract_book(book_id: str, payload: Optional[_BookExtractRequest] = Body(default=None),
                       request: Request = None):
    if store.get_book(book_id) is None:
        raise HTTPException(status_code=404, detail="书籍不存在")
    if isinstance(payload, _BookExtractRequest) and payload.engine == "deepseek_primary":
        return await run_in_threadpool(semantic_routes.jobs.start, book_id, payload, request)
    if (isinstance(payload, _BookExtractRequest) and payload.whole_book) or book_generation.has_generation(book_id):
        return await run_in_threadpool(generate_book, book_id)
    pages = sorted(store.list_pages(book_id=book_id),
                   key=lambda p: (p.get("page_no") is None, p.get("page_no") or 0, p["page_id"]))
    requested = payload.page_ids if payload is not None else None
    requested_set = set(requested) if requested is not None else None
    result = {"ok": True, "book_id": book_id, "total_pages": len(pages),
              "scheduled_count": 0, "succeeded": [], "failed": [], "conflicted": [], "skipped": []}
    if requested is not None:
        known = {p["page_id"] for p in pages}
        for pid in dict.fromkeys(requested):
            if pid not in known:
                result["skipped"].append({"page_id": pid, "page_no": None, "reason": "not_in_book"})
    for page in pages:
        pid, page_no = page["page_id"], page.get("page_no")
        if requested_set is not None and pid not in requested_set:
            continue
        try:
            snap = store.get_page(pid)
            page_book = (snap.get("page") or {}).get("book_id") if snap else None
            if snap is None or page_book != book_id:
                result["skipped"].append({"page_id": pid, "page_no": page_no, "reason": "not_in_book"})
                continue
            if _state_fields(snap)["extraction_state"] == "up_to_date":
                result["skipped"].append({"page_id": pid, "page_no": page_no, "reason": "up_to_date"})
                continue
            result["scheduled_count"] += 1
            res = await run_in_threadpool(_extract_page_now, pid)
            result["succeeded"].append({"page_id": pid, "page_no": page_no,
                "extracted_content_version": res.get("extracted_content_version"),
                "entities": res.get("entities", 0), "triples": res.get("triples", 0)})
        except Exception as exc:
            conflict = isinstance(exc, store.CollationConflict) or (isinstance(exc, HTTPException) and exc.status_code == 409)
            if isinstance(exc, store.BookValidationError):
                conflict = _book_validation_error_handler_status(exc) == 409
            result["conflicted" if conflict else "failed"].append(
                {"page_id": pid, "page_no": page_no, "detail": str(getattr(exc, "detail", exc))})
    _refresh_books(book_id)
    result["failed_page_ids"] = [p["page_id"] for p in result["failed"]]
    result["summary"] = {key: len(result[key]) for key in ("succeeded", "failed", "conflicted", "skipped")}
    return result


@app.post("/api/books")
def create_book(payload: _BookCreate):
    book = store.create_book(payload.title, description=payload.description,
                             author=payload.author, dynasty=payload.dynasty)
    if payload.whole_book:
        book_generation.enable(book.book_id)
    return {"book": _book_summary(_knowledge(book.book_id))}


def _image_url(page_id: str, image_path: str) -> Optional[str]:
    path = store.allowed_page_image(image_path or "")
    return f"/api/pages/{quote(page_id, safe='/')}/image" if path and path.is_file() else None


def _pages_with_image_urls(pages):
    return [{**page, **_state_fields(page), "image_url": _page_image_url(page) or None}
            for page in pages]


@app.get("/api/books")
def list_books():
    books = []
    for book in store.list_books():
        payload = book_knowledge.get_book_knowledge(book.book_id)
        if payload is not None:
            books.append(_book_summary(payload))
    pages = _pages_with_image_urls(store.list_pages("__unassigned__"))
    return {"books": books, "unassigned_pages": pages, "unassigned_count": len(pages)}


@app.get("/api/knowledge/search-mapping")
def get_knowledge_search_mapping():
    from ocr.normalize import search_mapping
    return search_mapping()


_CURATION_KINDS = ("formula_field_edit", "continuation_link", "unresolved_resolve", "conflict_note")
_CURATION_STATUSES = ("active", "stale", "revoked")


def _curation_error(message, code="invalid_curation"):
    raise store.BookValidationError(code, message)


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def _curation_payload(snapshot, kind, target_key, page_ids, payload, note):
    """核对同一快照中的目标，并用纯聚合确认核定可实际应用。"""
    from graph.book_aggregate import build_book_knowledge
    from app.schemas import align_norm

    pages = {item['page']['page_id']: item['page'] for item in snapshot['pages']}
    if any(pid not in pages for pid in page_ids):
        _curation_error("页面不存在或不属于该书", "page_not_in_book")
    # 更新同一目标时先排除旧核定，恢复可验证的原始字段和候选。
    working = dict(snapshot)
    working['curations'] = [r for r in snapshot['curations']
                            if not (r.status == 'active' and r.kind == kind and r.target_key == target_key)]
    knowledge = build_book_knowledge(working)
    marker = '__api_curation_validation__'
    book_id = snapshot['book'].book_id
    action = payload.get('action')

    if kind == 'formula_field_edit':
        if (len(page_ids) != 1 or not all(_nonempty(payload.get(k)) for k in
                ('entry_id', 'field', 'curated_value')) or
                'original_value' not in payload or not isinstance(payload['original_value'], str)):
            _curation_error("方剂字段核定需要单页、条目、字段、字符串原值及非空核定值")
        path = payload['field']
        match = re.fullmatch(r'composition\[(0|[1-9][0-9]*)\]\.(herb|dose|processing|qualifier)', path)
        if match:
            try:
                index = int(match.group(1))
            except ValueError:
                _curation_error("方剂字段路径无效")
            key = match.group(2)
            # 聚合后的续方行使用原来源条目和原行号写入，使字段编辑在合并前生效。
            for group in knowledge['formulas']:
                for entry in group['entries']:
                    rows = entry.get('composition', [])
                    if entry.get('entry_id') != payload['entry_id'] or index >= len(rows):
                        continue
                    row = rows[index]
                    if (row.get('source_page_id') == page_ids[0] and _nonempty(row.get('source_entry_id'))
                            and type(row.get('source_row_index')) is int and row['source_row_index'] >= 0):
                        payload = dict(payload, entry_id=row['source_entry_id'],
                                       field=f"composition[{row['source_row_index']}].{key}")
                        path = payload['field']
                        index = row['source_row_index']
        if path != 'name' and not match:
            _curation_error("方剂字段路径无效")
        entries = [e for group in knowledge['formulas'] for e in group['entries']]
        # 已合并的来源行在候选副本中保留其原条目 ID 和行序号。
        entries += [e for hint in knowledge['cross_page_hints']
                    for e in hint.get('source_candidates', []) + hint.get('target_entries', [])]
        candidates = []
        for entry in entries:
            if entry.get('entry_id') != payload['entry_id'] or entry.get('page_id') != page_ids[0]:
                continue
            if path == 'name':
                field = entry.get('name')
            else:
                rows = entry.get('composition', [])
                if index >= len(rows):
                    continue
                row = rows[index]
                field = (row.get('qualifier_field') or row.get('_qualifier_field')) if key == 'qualifier' else row.get(key)
                if key == 'qualifier' and not isinstance(field, dict) and 'qualifier' in row:
                    field = {'value': row['qualifier'], 'evidences': row.get('qualifier_evidences', [])}
            if isinstance(field, dict) and field.get('raw_ocr_value', field.get('value')) == payload['original_value']:
                candidates.append(field)
        if not candidates:
            _curation_error("方剂字段、原值或所属页面不匹配")
    elif kind == 'continuation_link':
        prev, nxt = payload.get('previous_page_id'), payload.get('next_page_id')
        if (not _nonempty(prev) or not _nonempty(nxt) or len(page_ids) != 2 or
                prev == nxt or set(page_ids) != {prev, nxt}):
            _curation_error("续接必须对应两个依赖页")
        a, b = pages[prev].get('page_no'), pages[nxt].get('page_no')
        if type(a) is not int or type(b) is not int or a <= 0 or b != a + 1:
            _curation_error("续接页号必须是连续的正整数")
        hints = [h for h in knowledge['cross_page_hints'] if h.get('target_key') == target_key
                 and h.get('previous_page_id') == prev and h.get('next_page_id') == nxt]
        if len(hints) != 1 or action not in ('confirm', 'dismiss'):
            _curation_error("续接目标或操作无效")
        if action == 'confirm':
            refs = payload.get('block_refs')
            source = payload.get('source_entry_id')
            if (not _nonempty(payload.get('target_entry_id')) or
                    (source is not None and not _nonempty(source)) or
                    (refs is not None and (not isinstance(refs, list) or not refs or
                     any(not _nonempty(ref) for ref in refs) or len(set(refs)) != len(refs))) or
                    (source is None and refs is None)):
                _curation_error("确认续接需要目标条目及来源条目或块引用")
    elif kind == 'unresolved_resolve':
        if action not in ('assign', 'dismiss') or len(page_ids) != 1:
            _curation_error("待核事项操作或依赖页无效")
        for key in ('audit_fingerprint', 'line_id'):
            if key in payload and not _nonempty(payload[key]):
                _curation_error("审计定位字段必须是非空字符串")
        rows = [r for r in knowledge['unresolved']['audits'] if r.get('target_key') == target_key
                and r.get('page_id') == page_ids[0]
                and ('audit_fingerprint' not in payload or r.get('fingerprint') == payload['audit_fingerprint'])
                and ('line_id' not in payload or r.get('line_id') == payload['line_id'])]
        if len(rows) != 1:
            _curation_error("待核事项不存在或定位不唯一")
        if action == 'assign':
            name, typ = payload.get('subject_name'), payload.get('subject_type')
            if (not _nonempty(name) or typ not in ('方剂', '药材') or
                    not _nonempty(payload.get('relation')) or not _nonempty(payload.get('tail')) or
                    payload['relation'] != rows[0].get('relation') or payload['tail'] != rows[0].get('tail')):
                _curation_error("主体、关系或客体无效")
            entities = knowledge['entities']
            found = any(e.get('type') == typ and any(align_norm(name) == align_norm(alias)
                        for alias in [e.get('name', '')] + e.get('aliases', [])) for e in entities)
            if typ == '方剂':
                found = found or any(align_norm(name) == align_norm(group.get('name', '')) and group.get('name')
                                     for group in knowledge['formulas'])
            if not found:
                _curation_error("主体不存在于该书实体或方剂中")
    else:
        conflicts = knowledge['unresolved']['formula_differences'] + knowledge['unresolved']['graph_conflicts']
        matches = [c for c in conflicts if c.get('conflict_key') == target_key
                   and set(c.get('page_ids') or []) == set(page_ids)]
        verdict = payload.get('verdict')
        if len(matches) != 1 or verdict not in ('coexist', 'prefer_entry'):
            _curation_error("冲突目标、依赖页或结论无效")
        if verdict == 'prefer_entry' and payload.get('preferred_entry_id') not in (matches[0].get('entry_ids') or [matches[0].get('entry_id')]):
            _curation_error("优先条目不属于该冲突")
        if 'note' in payload and not isinstance(payload['note'], str):
            _curation_error("核定说明必须是字符串")
        note = note or payload.get('note', '')

    record = {'curation_id': marker, 'book_id': book_id, 'kind': kind, 'target_key': target_key,
              'page_ids': page_ids, 'source_hashes': {pid: pages[pid].get('source_hash') for pid in page_ids},
              'payload': payload, 'note': note, 'status': 'active', 'created_at': '', 'updated_at': ''}
    working['curations'].append(BookCuration.from_dict(record))
    simulated = build_book_knowledge(working)

    def applied(value):
        if isinstance(value, dict):
            return value.get('curation_id') == marker or any(applied(v) for v in value.values())
        if isinstance(value, list):
            return any(applied(v) for v in value)
        return False

    # curations 列表只是记录本身，不代表聚合器实际接受了它。
    if not applied({k: v for k, v in simulated.items() if k != 'curations'}):
        _curation_error("核定内容不能作用于该目标或缺少真实证据")
    return note, payload


@app.get("/api/books/{book_id}/curations")
def get_book_curations(book_id: str, status: Optional[str] = None, kind: Optional[str] = None):
    if status is not None and status not in _CURATION_STATUSES:
        _curation_error("核定状态无效", "invalid_curation_status")
    if kind is not None and kind not in _CURATION_KINDS:
        _curation_error("核定类型无效", "invalid_curation_kind")
    snapshot = store.read_knowledge_snapshot(book_id)
    if book_id == '__unassigned__' or not snapshot or not snapshot.get('book'):
        _book_not_found()
    records = snapshot['curations']
    return {'book_id': book_id,
            'curations': [r.to_dict() for r in records if (status is None or r.status == status)
                          and (kind is None or r.kind == kind)],
            'counts': {s: sum(r.status == s for r in records) for s in _CURATION_STATUSES}}


@app.post("/api/books/{book_id}/curations")
def post_book_curation(book_id: str, body: Any = Body(...)):
    if not isinstance(body, dict):
        _curation_error("请求内容必须是字典")
    if set(body) - {'kind', 'target_key', 'page_ids', 'payload', 'note'}:
        _curation_error("请求包含未知字段")
    kind, target_key = body.get('kind'), body.get('target_key')
    page_ids, payload, note = body.get('page_ids'), body.get('payload'), body.get('note', '')
    if not isinstance(kind, str) or kind not in _CURATION_KINDS:
        _curation_error("核定类型无效", "invalid_curation_kind")
    if not _nonempty(target_key):
        _curation_error("核定目标不能为空", "invalid_target_key")
    if (not isinstance(page_ids, list) or not page_ids or any(not _nonempty(pid) for pid in page_ids)
            or len(set(page_ids)) != len(page_ids)):
        _curation_error("依赖页必须是非空且不重复的页面 ID 列表", "invalid_page_ids")
    if not isinstance(payload, dict) or not isinstance(note, str):
        _curation_error("核定内容必须是字典，说明必须是字符串")
    snapshot = store.read_knowledge_snapshot(book_id)
    if book_id == '__unassigned__' or not snapshot or not snapshot.get('book'):
        _book_not_found()
    note, payload = _curation_payload(snapshot, kind, target_key, page_ids, payload, note)
    record = store.upsert_book_curation(book_id, kind, target_key, page_ids=page_ids, payload=payload,
                                        note=note, expected_revision=snapshot['knowledge_revision'])
    knowledge = book_knowledge.refresh_book_knowledge(book_id)
    return {'ok': True, 'curation': record.to_dict(), 'knowledge': knowledge}


@app.delete("/api/books/{book_id}/curations/{curation_id}")
def delete_book_curation(book_id: str, curation_id: str):
    if store.get_book(book_id) is None:
        _book_not_found()
    record = store.revoke_book_curation(book_id, curation_id)
    if record is None:
        _curation_error("核定记录不存在", "curation_not_found")
    knowledge = book_knowledge.refresh_book_knowledge(book_id)
    return {'ok': True, 'curation': record.to_dict(), 'knowledge': knowledge}


@app.get("/api/books/{book_id}/knowledge")
def get_book_knowledge(book_id: str):
    return _knowledge(book_id)


@app.get("/api/books/{book_id}/export")
def export_book_knowledge(book_id: str, format: Literal["json", "csv"] = "json"):
    payload = _knowledge(book_id)
    title = payload.get("book", {}).get("title") or "全书知识库"
    title = re.sub(r'[\\/\x00-\x1f\x7f<>:"|?*]', '_', title).strip(' .') or "全书知识库"
    filename = f"{title}-知识库.{format}"
    headers = {"Content-Disposition": "attachment; filename*=UTF-8''" + quote(filename, safe=""),
               "Cache-Control": "no-store"}
    if format == "csv":
        return Response(book_export.knowledge_csv(payload), media_type="text/csv; charset=utf-8", headers=headers)
    return Response(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8'),
                    media_type="application/json", headers=headers)


def _imports_root() -> Path:
    path = getattr(store.PATHS, "imports_dir", store.PATHS.store_dir / "imports")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _book_uploads_dir() -> Path:
    path = CONFIG.paths.uploads_dir
    path.mkdir(parents=True, exist_ok=True)
    return path


def _suggest_book_title(filename: str) -> str:
    return Path(filename.replace("\\", "/")).stem.strip() or "导入古籍"


@app.post("/api/books/import/stage")
async def stage_book_import(file: UploadFile = File(...)):
    original_name = file.filename or ""
    suffix = Path(original_name.replace("\\", "/")).suffix.lower()
    if suffix not in (".pdf", ".zip"):
        raise HTTPException(status_code=400, detail="仅支持上传 PDF 或 ZIP 文件")
    if suffix == ".pdf":
        status = book_import.pdf_backend_status()
        if not status["ready"]:
            raise HTTPException(status_code=503, detail=status["note"])
    stage_id = "imp-" + uuid.uuid4().hex[:16]
    root = _imports_root()
    stage_dir = root / stage_id
    dest = stage_dir / f"source{suffix}"
    limit_mb = int(CONFIG.server.max_archive_upload_mb)
    total = 0
    try:
        stage_dir.mkdir(parents=True, exist_ok=False)
        with dest.open("wb") as out:
            while True:
                chunk = await file.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit_mb * 1024 * 1024:
                    raise HTTPException(status_code=413, detail=f"上传文件超过 {limit_mb} MB 上限")
                out.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="上传文件为空")
        if suffix == ".pdf":
            info = await run_in_threadpool(book_import.inspect_pdf, dest)
        else:
            info = await run_in_threadpool(
                book_import.inspect_zip, dest,
                max_single_bytes=int(CONFIG.server.max_upload_mb) * 1024 * 1024,
                max_total_bytes=max(int(CONFIG.server.max_archive_upload_mb) * 4,
                                    int(CONFIG.server.max_upload_mb) * int(CONFIG.server.max_import_pages)) * 1024 * 1024)
        await run_in_threadpool(
            store.create_staged_import, source_kind=info["source_kind"], filename=original_name,
            storage_path=str(dest), total_source_pages=info["total_source_pages"],
            skipped_count=info["skipped_count"], stage_items=info["items"], job_id=stage_id)
    except book_import.PdfBackendUnavailableError as exc:
        book_import.cleanup_dir(stage_dir, allowed_root=root)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        book_import.cleanup_dir(stage_dir, allowed_root=root)
        raise HTTPException(status_code=400, detail=f"导入文件预检失败：{exc}") from exc
    except HTTPException:
        book_import.cleanup_dir(stage_dir, allowed_root=root)
        raise
    except store.BookValidationError:
        book_import.cleanup_dir(stage_dir, allowed_root=root)
        raise
    except Exception as exc:
        book_import.cleanup_dir(stage_dir, allowed_root=root)
        logger.exception("暂存导入文件失败")
        raise HTTPException(status_code=500, detail="暂存导入文件失败，请检查服务器日志") from exc
    return {"stage_id": stage_id, "source_kind": info["source_kind"], "filename": original_name,
            "suggested_title": _suggest_book_title(original_name),
            "total_source_pages": info["total_source_pages"], "skipped_count": info["skipped_count"],
            "skipped_samples": info["skipped_samples"], "max_import_pages": int(CONFIG.server.max_import_pages),
            "preview_items": info["items"][:60]}


@app.post("/api/books/import/start")
def start_book_import(payload: _BookImportStart):
    dpi = int(CONFIG.server.import_pdf_dpi) if payload.dpi is None else payload.dpi
    if dpi not in (150, 200, 300):
        raise HTTPException(status_code=400, detail="PDF 清晰度仅支持 150、200 或 300 DPI")
    manifest = store.get_staged_import_manifest(payload.stage_id)
    if manifest is None:
        raise HTTPException(status_code=404, detail="暂存导入批次不存在或已启动，请重新上传")
    job = manifest["job"]
    if not Path(job.storage_path).is_file():
        raise HTTPException(status_code=404, detail="暂存归档文件已丢失，请重新上传")
    if job.source_kind == "pdf":
        status = book_import.pdf_backend_status()
        if not status["ready"]:
            raise HTTPException(status_code=503, detail=status["note"])
    page_range = payload.page_range or ""
    try:
        pages = book_import.parse_page_range(page_range, job.total_source_pages,
                                             max_pages=int(CONFIG.server.max_import_pages))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"页码范围无效：{exc}") from exc
    selected = set(pages)
    selected_items = sorted((item for item in manifest["items"] if item["source_page_no"] in selected),
                            key=lambda item: item["source_page_no"])
    target_book_id = (payload.book_id or "").strip()
    if target_book_id:
        if store.get_book(target_book_id) is None:
            _book_not_found()
    else:
        title = (payload.title or "").strip()
        if not title:
            raise HTTPException(status_code=400, detail="新建书籍时书名不能为空")
        book = store.create_book(title, author=payload.author or "", dynasty=payload.dynasty or "",
                                 description=payload.description or "")
        target_book_id = book.book_id
    if payload.whole_book and not payload.book_id:
        book_generation.enable(target_book_id)
    activated = store.activate_import_job(payload.stage_id, book_id=target_book_id,
                                          page_range=page_range.strip(), dpi=dpi, selected_items=selected_items,
                                          auto_extract=payload.auto_extract and not payload.whole_book and not book_generation.has_generation(target_book_id))
    return {"ok": True, "book": _book_summary(_knowledge(target_book_id)),
            "job": activated["job"].to_dict(), "items": [item.to_dict() for item in activated["items"]]}


@app.get("/api/books/{book_id}/imports")
def list_book_imports(book_id: str):
    if store.get_book(book_id) is None:
        _book_not_found()
    return {"book_id": book_id, "jobs": [job.to_dict() for job in store.list_book_imports(book_id)]}


@app.get("/api/books/{book_id}/imports/{job_id}")
def get_book_import(book_id: str, job_id: str):
    if store.get_book(book_id) is None:
        _book_not_found()
    detail = store.get_import_job(job_id, book_id=book_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="导入批次不存在")
    return {"job": detail["job"].to_dict(), "items": [item.to_dict() for item in detail["items"]]}


def _import_receipt_page(request_id):
    store.init_db()
    with closing(store.connect()) as conn:
        row = conn.execute("SELECT page_id FROM upload_requests WHERE request_id=? AND deleted=0", (request_id,)).fetchone()
        return row["page_id"] if row else ""


async def _process_import_step(book_id: str, job_id: str, item_id: Optional[str] = None):
    if store.get_book(book_id) is None:
        _book_not_found()
    claim = await run_in_threadpool(store.claim_next_import_item, job_id, book_id=book_id, item_id=item_id)
    job = claim["job"]
    if claim["done"]:
        if job.status == "completed":
            book_import.cleanup_dir(Path(job.storage_path).parent, allowed_root=_imports_root())
        return {"ok": True, "done": True, "item": None, "job": job.to_dict(),
                "page_result": None, "book_summary": _book_summary(_knowledge(book_id))}
    if claim["already_succeeded"]:
        return {"ok": True, "done": job.pending_count == 0, "already_succeeded": True,
                "item": claim["item"].to_dict(), "job": job.to_dict(), "page_result": None,
                "book_summary": _book_summary(_knowledge(book_id))}
    item = claim["item"]
    dest = None
    page_id = item.page_id or ""
    final_page_no = None
    stage = "ocr"
    adapter_unavailable = False
    try:
        meta = await run_in_threadpool(store.get_page_metadata, page_id) if page_id else None
        request_id = f"import:{job_id}:{item.item_index}"
        if meta is None:
            page_id = await run_in_threadpool(_import_receipt_page, request_id)
            meta = await run_in_threadpool(store.get_page_metadata, page_id) if page_id else None
        if meta is not None:
            final_page_no = item.target_page_no or meta["page_no"]
            await run_in_threadpool(store.record_import_item_ocr_saved, job_id, item.item_id,
                                    page_id=page_id, target_page_no=final_page_no)
        else:
            try:
                _check_ocr_adapter()
            except HTTPException as exc:
                adapter_unavailable = exc.status_code == 503
                raise
            max_bytes = int(CONFIG.server.max_upload_mb) * 1024 * 1024
            if job.source_kind == "pdf":
                raw, suffix = await run_in_threadpool(book_import.render_pdf_page, Path(job.storage_path),
                                                       item.source_page_no, dpi=job.dpi, max_bytes=max_bytes)
            else:
                raw, suffix = await run_in_threadpool(book_import.extract_zip_image, Path(job.storage_path),
                                                       item.member_name, max_single_bytes=max_bytes)
            _check_image_bytes(raw)
            signature = hashlib.sha256(json.dumps([book_id, job_id, item.item_index, hashlib.sha256(raw).hexdigest()],
                                      ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
            while True:
                candidate = _book_uploads_dir() / f"{new_page_id()}{suffix}"
                try:
                    with candidate.open("xb") as out:
                        dest = candidate
                        out.write(raw)
                    break
                except FileExistsError:
                    continue
            page_id = "upload-" + uuid.uuid4().hex
            ocr = await run_in_threadpool(_run_ocr_without_review, str(dest), page_id)
            if ocr.is_demo or not ocr.model_loaded:
                raise HTTPException(status_code=503, detail="OCR 未能产生真实识别结果，请检查模型与运行环境")
            ocr.notes.append(f"导入来源：{job.filename}，{item.source_label}，{len(raw) / 1024:.0f} KB，识别模型 {_ocr_model(ocr)}。")
            for attempt in range(3):
                final_page_no = await run_in_threadpool(store.next_page_no, book_id)
                try:
                    response = await run_in_threadpool(_save_ocr_only, ocr, book_id=book_id, page_no=final_page_no,
                                                       upload_request={"request_id": request_id, "signature": signature})
                    break
                except store.BookValidationError as exc:
                    if exc.code != "page_no_conflict" or attempt == 2:
                        raise
            page_id = response["page_id"]
            meta = await run_in_threadpool(store.get_page_metadata, page_id)
            final_page_no = meta["page_no"]
            await run_in_threadpool(store.record_import_item_ocr_saved, job_id, item.item_id,
                                    page_id=page_id, target_page_no=final_page_no)
        stage = "extract"
        page_result = await run_in_threadpool(_extract_page_now, page_id) if job.auto_extract else get_ocr(page_id)
        finished = await run_in_threadpool(store.finish_import_item, job_id, item.item_id,
                                           succeeded=True, page_id=page_id, target_page_no=final_page_no)
    except Exception as exc:
        if dest is not None and not store.image_is_referenced(str(dest)):
            dest.unlink(missing_ok=True)
        if adapter_unavailable:
            await run_in_threadpool(store.release_import_item, job_id, item.item_id)
            raise
        if isinstance(exc, HTTPException):
            err_msg = str(exc.detail)
        elif isinstance(exc, (store.BookValidationError, ValueError, book_import.PdfBackendUnavailableError)):
            err_msg = str(exc)
        else:
            logger.exception("导入页面处理失败")
            err_msg = f"导入页面处理失败：{type(exc).__name__}"
        kwargs = {"page_id": page_id, "target_page_no": final_page_no} if stage == "extract" else {}
        finished = await run_in_threadpool(store.finish_import_item, job_id, item.item_id,
                                           succeeded=False, error=err_msg, failure_stage=stage, **kwargs)
        return {"ok": False, "done": finished["job"].pending_count == 0,
                "item": finished["item"].to_dict(), "job": finished["job"].to_dict(),
                "page_result": None, "book_summary": _book_summary(_knowledge(book_id)),
                "error": err_msg, "failure_stage": stage}
    finally:
        if dest is not None and not store.image_is_referenced(str(dest)):
            dest.unlink(missing_ok=True)
    _refresh_books(book_id)
    book_summary = _book_summary(_knowledge(book_id))
    if finished["job"].status == "completed":
        book_import.cleanup_dir(Path(finished["job"].storage_path).parent, allowed_root=_imports_root())
    return {"ok": True, "done": finished["job"].pending_count == 0,
            "item": finished["item"].to_dict(), "job": finished["job"].to_dict(),
            "page_result": page_result, "book_summary": book_summary}


@app.post("/api/books/{book_id}/imports/{job_id}/next")
async def process_next_import_item(book_id: str, job_id: str):
    return await _process_import_step(book_id, job_id)


@app.post("/api/books/{book_id}/imports/{job_id}/items/{item_id}/process")
async def process_import_item(book_id: str, job_id: str, item_id: str):
    return await _process_import_step(book_id, job_id, item_id)


@app.patch("/api/books/{book_id}/imports/{job_id}")
def update_book_import(book_id: str, job_id: str, payload: _BookImportAction):
    if store.get_book(book_id) is None:
        _book_not_found()
    res = store.update_import_job_action(job_id, payload.action, book_id=book_id)
    return {"ok": True, "job": res["job"].to_dict(), "items": [item.to_dict() for item in res["items"]]}


@app.delete("/api/books/{book_id}/imports/{job_id}")
def delete_book_import(book_id: str, job_id: str):
    if store.get_book(book_id) is None:
        _book_not_found()
    res = store.delete_import_job(job_id, book_id=book_id)
    if not res["deleted"]:
        raise HTTPException(status_code=404, detail="导入批次不存在")
    return {"ok": True, **res}


@app.get("/api/books/{book_id}")
def get_book(book_id: str):
    payload = _knowledge(book_id)
    pages = _pages_with_image_urls(store.list_pages(book_id))
    generation = payload.get("book_generation")
    if generation:
        for page in pages:
            page.update(extraction_state=generation["state"],
                        extracted_content_version=page["content_version"] if generation["state"] == "up_to_date" else None,
                        needs_recompute=generation["state"] == "content_stale")
    return {"book": _book_summary(payload), "pages": pages,
            "next_page_no": store.next_page_no(book_id)}


@app.patch("/api/books/{book_id}")
def edit_book(book_id: str, payload: _BookEdit):
    book = store.update_book(book_id, **_provided(payload))
    if book is None:
        _book_not_found()
    _refresh_books(book_id)
    return get_book(book_id)


@app.delete("/api/books/{book_id}")
def delete_book(book_id: str, delete_pages: Literal["true", "false"] = "false",
                force: Literal["true", "false"] = "false"):
    with _INGEST_LOCK:
        kwargs = {"delete_pages": delete_pages == "true"}
        if force == "true":
            kwargs["force"] = True
        result = store.delete_book(book_id, **kwargs)
        if not result["deleted"]:
            _book_not_found()
        _clear_deleted_state({page["page_id"] for page in result["pages"]})
    return {"ok": True, **result}


@app.get("/api/pages")
def list_pages(book_id: Optional[str] = None):
    flags = _flags_for(_STATE["ocr"]) if _STATE["ocr"] else demo_flags()
    return {"pages": _pages_with_image_urls(store.list_pages(book_id)), "current_page_id": _STATE["page_id"],
            "is_demo": flags["is_demo"], "disclaimer": DISCLAIMER, "badge": flags["badge"]}


@app.post("/api/pages/batch-delete")
def batch_delete_pages(payload: _BatchDeletePages):
    """批量删除指定古籍页及其派生数据；force=True 时连同校勘与大模型复核记录一并清理。"""
    ids = [pid for pid in payload.page_ids if pid]
    if not ids:
        raise HTTPException(status_code=400, detail="请至少选择一页进行删除")
    if len(ids) > 1000:
        raise HTTPException(status_code=400, detail="单次批量删除不能超过 1000 页")
    with _INGEST_LOCK:
        result = store.delete_pages(ids, force=bool(payload.force))
        if result["deleted"]:
            _clear_deleted_state(set(result["deleted"]))
            _refresh_books(*result["book_ids"])
    return {"ok": True, **result}


@app.patch("/api/pages/{page_id:path}")
def move_page(page_id: str, payload: _PageMove):
    values = _provided(payload)
    result = store.move_page(page_id, **values)
    if result is None:
        raise HTTPException(status_code=404, detail="未找到该页面（可能已被删除）")
    _refresh_books(result["previous_book_id"], result["book_id"])
    return {"ok": True, **result}


def delete_page(page_id: str, force: Literal["true", "false"] = "false"):
    """删除一页及其派生数据。"""
    with _INGEST_LOCK:
        stat = store.delete_page(page_id, force=True) if force == "true" else store.delete_page(page_id)
        if not stat.get("deleted"):
            raise HTTPException(status_code=404, detail="未找到该页面（可能已被删除）")
        _clear_deleted_state({page_id})
        _refresh_books(stat["book_id"])
    return {"ok": True, **stat, "pages": store.list_pages()}


# ------------------------------------------------------------------
# ② OCR 与结构化
# ------------------------------------------------------------------

def _printed_tables_payload(page: Dict[str, Any], blocks: List[Dict[str, Any]]) -> Dict[str, Any]:
    from extract.formula_tables import printed_tables_payload
    return printed_tables_payload(page, blocks)


def _tables_payload(page: Dict[str, Any], blocks: List[Dict[str, Any]],
                    formula_extraction: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """合并原书表格及入库的正文表；旧快照无正文结果时沿用原有状态。"""
    result = _printed_tables_payload(page, blocks)
    if formula_extraction is None:
        return result
    objects = [Block.from_dict(b) if isinstance(b, dict) else b for b in blocks]
    derived, suppressed = text_formula_tables(formula_extraction, result['tables'], objects,
                                               bool(page.get('is_demo', True)))
    result['tables'] += derived
    result['duplicate_formula_tables_suppressed'] = suppressed
    if derived:
        if result['tables_status'] == 'none':
            result['tables_note'] = '本页未识别到原书规整表；以下为正文抽取。'
        elif result['tables_status'] == 'no_table_field':
            result['tables_note'] += ' 另显示已保存的正文抽取结果。'
        result['tables_status'] = 'ok'
    return result


def _unresolved_payload(page_id: str, snap: Dict[str, Any],
                        blocks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """把「未确认归属」审计记录整理成前端 / 核查脚本可直接用的结构。

    优先读页面快照里入库时存下的记录（普通上传路径就会有）；
    旧记录没有该字段时，用**与入库同一套确定性规则**在本页原文上重算，
    只补审计、不改三元组、不新增关系——算出来也标 derived，不冒充入库结果。
    """
    if "extracted_content_version" in snap and snap.get("extracted_content_version") is None and snap.get("extraction") is None:
        return {"unresolved": [], "unresolved_count": 0, "unresolved_source": "not_generated", "unresolved_note": "本页尚未生成方剂表与图谱"}
    raw = snap.get("unresolved") if isinstance(snap, dict) else None
    source = "stored"
    if raw is None:
        source = "derived"
        try:
            items = [Block.from_dict(b) if isinstance(b, dict) else b for b in blocks]
            _ents, _tris, raw = extract_all_audited(items, is_demo=bool(snap.get("is_demo", True)))
        except Exception:
            raw = []
    records = [store._norm_audit(u, page_id) for u in (raw or [])]
    note = ""
    if source == "derived":
        note = ("该页入库时尚未保存未确认记录（早于本功能的旧记录），"
                "此处按同一套确定性规则基于本页原文重算，仅用于审计，未新增任何关系。")
    return {"unresolved": records, "unresolved_count": len(records),
            "unresolved_source": source, "unresolved_note": note}


def _ocr_payload_blocks(page_id: str, snap: Dict[str, Any]) -> List[dict]:
    # get_page() hydrates both current SQLite fields and matching OCR evidence
    # in one read. An empty list is an authoritative deletion, not a fallback.
    blocks = (snap.get("page") or {}).get("blocks")
    if isinstance(blocks, list):
        return blocks
    return [b.to_dict() for b in store.get_blocks(page_id)]


def _page_image_path(image_path: str) -> Path:
    path = store.allowed_page_image(image_path)
    if path is None:
        raise HTTPException(status_code=422, detail="页面原图路径无效或不在允许的目录中")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="页面原图文件不存在")
    return path


@app.get("/api/pages/{page_id:path}/image")
def get_page_image(page_id: str):
    record = store.page_image_record(page_id)
    if record is None:
        raise HTTPException(status_code=404, detail="页面不存在")
    return FileResponse(_page_image_path(record["image_path"] or ""))


@app.post("/api/pages/{page_id:path}/rerun")
async def rerun_page(page_id: str, auto_extract: bool = False):
    token = await run_in_threadpool(store.issue_page_rerun, page_id)
    if token is None:
        raise HTTPException(status_code=404, detail="页面不存在")
    prior_snap = await run_in_threadpool(store.get_page, page_id)
    try:
        if token["is_demo"]:
            ocr = await run_in_threadpool(run_demo, page_id)
        else:
            path = _page_image_path(token["image_path"])
            _check_ocr_adapter()
            ocr = await run_in_threadpool(_run_ocr_without_review, str(path), page_id)
            if ocr.is_demo or not ocr.model_loaded:
                raise HTTPException(status_code=503, detail="OCR 未能产生真实识别结果，原页面保持不变")
            if ocr.engine == H1_ENGINE and not ocr.blocks:
                raise HTTPException(status_code=422, detail="H1-v2 没有采信正文，原页面保持不变。请另页上传核查。")
        ocr.page_id = page_id
        ocr.image_path = token["image_path"]
        result = await run_in_threadpool(_save_ocr_only, ocr, rerun_token=token)
        if result.get("ingest", {}).get("text_changed"):
            _mark_direct_continuation_downstream(page_id, prior_snap, _changed_blocks(prior_snap, ocr))
        if auto_extract and not book_generation.has_generation((result.get("ingest") or {}).get("book_id")):
            result.update(await run_in_threadpool(_extract_page_now, page_id))
        return JSONResponse(result)
    except (HTTPException, store.BookValidationError):
        raise
    except Exception as exc:
        logger.exception("单页重跑失败：%s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="单页重跑或抽取失败，请检查页面当前状态后重试")



def _vlm_review_items_payload(page_id: str):
    return store.list_vlm_review_items(page_id)


@app.get("/api/pages/{page_id:path}/vlm-review/items")
def vlm_review_items(page_id: str):
    snap = store.get_page(page_id)
    if snap is None: raise HTTPException(status_code=404, detail="页面不存在")
    return {"page_id": page_id, "items": _vlm_review_items_payload(page_id), "events": store.list_vlm_review_events(page_id), **_state_fields(snap)}


@app.get("/api/pages/{page_id:path}/vlm-review/items/{review_id}/crop")
def vlm_review_crop(page_id: str, review_id: str):
    from PIL import Image
    record = store.page_image_record(page_id)
    item = store.get_vlm_review_item(page_id, review_id)
    if record is None or item is None: raise HTTPException(status_code=404, detail="复核记录不存在")
    path = _page_image_path(record.get('image_path') or '')
    box = item.get('crop_bbox') or item.get('bbox')
    if not box or len(box) != 4: raise HTTPException(status_code=400, detail="裁片范围无效")
    output = io.BytesIO()
    with Image.open(path) as image:
        try:
            x1, y1, x2, y2 = map(int, box)
        except (TypeError, ValueError, OverflowError):
            raise HTTPException(status_code=422, detail='裁片范围无效')
        if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
            raise HTTPException(status_code=422, detail='裁片范围超出原图')
        image.crop((x1, y1, x2, y2)).save(output, format='PNG')
    return Response(content=output.getvalue(), media_type='image/png', headers={'Cache-Control':'no-store'})


@app.post("/api/pages/{page_id:path}/vlm-review/items/{review_id}/decision")
async def vlm_review_decision(page_id: str, review_id: str, request: Request):
    body = await request.json()
    snap = store.get_page(page_id)
    res = store.decide_vlm_review_item(page_id, review_id, body.get('action'), request_id=body.get('request_id'))
    if res['changed']:
        _mark_direct_continuation_downstream(page_id, snap, [{'block_ref':res['block_ref'], 'before':res['before_text'], 'after':res['after_text']}])
        _refresh_books(res.get('book_id'))
        kick_rebuild(force=True)
        updated = store.get_page(page_id)
        _text_state_update(page_id, OCRResult.from_dict(updated['page']))
    return {**res, 'vlm_review_items':_vlm_review_items_payload(page_id), **_state_fields(store.get_page(page_id) or res)}


@app.post("/api/pages/{page_id:path}/vlm-review")
async def vlm_review_page(page_id: str, include_confirmed: bool = False):
    token = await run_in_threadpool(store.issue_page_rerun, page_id)
    if token is None:
        raise HTTPException(status_code=404, detail="页面不存在")
    try:
        if token["is_demo"]:
            raise HTTPException(status_code=400, detail="示例页不含真实扫描原图，不支持视觉大模型定点复核")
        snap = await run_in_threadpool(store.get_page, page_id)
        if snap is None:
            raise HTTPException(status_code=404, detail="页面不存在")
        path = _page_image_path(token["image_path"])
        missing = "未配置视觉大模型服务：请在服务端设置 TCM_VLM_BASE_URL、TCM_VLM_MODEL、TCM_VLM_API_KEY 环境变量后重试"
        if not vlm_connection_status()["configured"]:
            raise HTTPException(status_code=503, detail=missing)
        current_ocr = OCRResult.from_dict(snap["page"])
        suspects = ((snap.get("extraction") or {}).get("ocr_suspects") or None) if snap.get("extracted_content_version") is not None and snap.get("extracted_content_version") == snap.get("content_version") else None
        kwargs = {"extra_suspects": suspects} if suspects else {}
        protected = set(store.get_human_confirmed_block_fingerprints(page_id))
        if protected:
            kwargs['protected_block_refs'] = protected
            kwargs['confirmed_block_refs'] = protected
            kwargs['skip_human_confirmed'] = not include_confirmed
        enhanced = await run_in_threadpool(review_ocr_with_vlm, current_ocr, str(path), **kwargs)
        if enhanced.vlm_review_status == "skipped":
            raise HTTPException(status_code=503, detail=missing)
        if enhanced.vlm_review_status == "failed":
            raise HTTPException(status_code=502, detail="视觉大模型定点复核调用失败，原本地识别结果已保留")
        enhanced.page_id = page_id
        enhanced.image_path = token["image_path"]
        stat = await run_in_threadpool(store.save_vlm_review_text, page_id, enhanced, rerun_token=token, expected_content_version=snap.get("content_version"))
        if stat.get("text_changed"):
            _mark_direct_continuation_downstream(page_id, snap, _changed_blocks(snap, enhanced))
            _refresh_books(stat.get("book_id"))
            kick_rebuild(force=True)
        _text_state_update(page_id, enhanced)
        result = {"page_id": page_id, "page": enhanced.to_dict(), "blocks": [b.to_dict() for b in enhanced.blocks],
                  "ingest": stat, **_state_fields(store.get_page(page_id) or stat)}
        result["vlm_review_items"] = _vlm_review_items_payload(page_id)
        audit = enhanced.vlm_review_audit or []
        result["vlm_review"] = {
            "status": enhanced.vlm_review_status, "reviewed": len(audit),
            "applied": sum(1 for a in audit if a.get("applied")),
            "dose_mutations": sum(1 for a in audit if a.get("applied") and a.get("dose_mutation")),
            "pending_manual_review": sum(1 for a in audit if a.get("requires_manual_review")),
            "audit": audit,
        }
        return JSONResponse(result)
    except (HTTPException, store.BookValidationError):
        raise
    except store.CollationConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("视觉大模型定点复核失败：%s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="视觉大模型定点复核失败，原本地识别结果保持不变")


@app.put("/api/pages/{page_id:path}/ocr/review")
def put_ocr_review(page_id: str, payload: Dict[str, Any] = Body(default={})):
    from app.column_review import apply_decision
    from app.ocr_columns import column_payload

    key, status = payload.get("key"), payload.get("status")
    base, revision = payload.get("base_version"), payload.get("expected_revision")
    if (status not in ("pending", "confirmed", "dismissed")
            or not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key)
            or type(base) is not int or base < 1 or type(revision) is not int or revision < 0):
        raise HTTPException(400, "待核操作参数无效")
    snap = store.get_page(page_id)
    if not snap:
        raise HTTPException(404, "未找到该页面")
    if base != snap.get("content_version", 1):
        raise HTTPException(409, "正文已更新，请刷新后重新核对")
    # Resolve the submitted key against current evidence, never client-supplied coordinates.
    view = column_payload(snap["page"], _ocr_payload_blocks(page_id, snap), base, _page_image_file, reviews={})
    item = next((i for i in view.get("ocr_review_items", []) if i["key"] == key), None)
    if item is None:
        raise HTTPException(409, "待核内容或栏位已变化，请刷新后重新核对")
    try:
        record = store.save_collation_review(page_id, "ocr", key, status, "", base, revision)
    except store.CollationConflict as exc:
        raise HTTPException(409, str(exc))
    except store.CollationError as exc:
        raise HTTPException(400, str(exc))
    column = view["column_alignment"]["columns"][item["index"]] if item["source"] == "columns" else None
    apply_decision(item, column, record)
    return {"item": item, "column": column}


@app.get("/api/pages/{page_id:path}/ocr")
def get_ocr(page_id: str):
    snap = store.get_page(page_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="未找到该页面，请先在步骤一上传或加载示例数据")
    page = snap.get("page", {})
    blocks = _ocr_payload_blocks(page_id, snap)
    ocr_obj = OCRResult.from_dict(page)
    image = _page_image_payload(page)
    from app.ocr_columns import column_payload

    return {
        **column_payload(page, blocks, snap.get("content_version", 1), _page_image_file,
                         reviews=store.get_collation_reviews(page_id) if page.get("engine") == H1_ENGINE else None),
        "page_id": page_id,
        "image_url": image["url"] or None,
        "extraction": snap.get("extraction"),
        "page": page,
        "image": image,
        "entities": snap.get("entities", []),
        "triples": snap.get("triples", []),
        "blocks": blocks,
        # 方剂表：rows + 同形 cell_refs，供步骤二「方剂表还原」渲染与定位
        **_tables_payload(page, blocks, snap.get("formula_extraction")),
        "formula_continuation_hints": (snap.get("formula_extraction") or {}).get("continuation_hints", []),
        "formula_extraction_status": ("legacy_missing" if "extracted_content_version" not in snap else "not_generated" if snap.get("extracted_content_version") is None else "stored"),
        # 未确认归属：普通上传即入库，这里原样返回，供步骤二核查
        **_unresolved_payload(page_id, snap, blocks),
        "is_demo": snap.get("is_demo", True),
        "engine": page.get("engine", "stub"),
        "rec_model": _ocr_model(ocr_obj),
        "model_loaded": page.get("model_loaded", False),
        "notes": page.get("notes", []),
        # OCR 重跑与确认校勘都会推进正文版本。
        **_state_fields(snap),
        # 双轨小字（阶段七）：状态与证据并列返回，正文 / 表格 / 阅读顺序不受影响。
        # 三态（not_run / failed / skipped）证据必为 None；completed 无检出时为 []。
        "vlm_review_status": ocr_obj.vlm_review_status,
        "vlm_review_audit": ocr_obj.vlm_review_audit,
        "vlm_review_items": _vlm_review_items_payload(page_id),
        "dual_track_status": ocr_obj.dual_track_status,
        "dual_track_evidence": ocr_obj.dual_track_evidence,
        "dual_track_audit": ocr_obj.dual_track_audit,
        "dual_track_run": ocr_obj.dual_track_run,
        "dual_track_problems": ocr_obj.validate_dual_track(),
        **(book_generation.page_view(page.get("book_id"), page_id, snap.get("content_version", 1)) or {}),
        **_flags_for(ocr_obj),
        "disclaimer": DISCLAIMER,
    }


def _source_blocks(page_id: str, content_version: Optional[int] = None) -> tuple[int, list[dict]]:
    version = store.content_version(page_id)
    snapshot = store.get_page(page_id)
    if not version or snapshot is None:
        raise HTTPException(404, "古籍页已不在库中。")
    blocks = _ocr_payload_blocks(page_id, snapshot)
    if (content_version is not None and version != content_version) or store.content_version(page_id) != version:
        raise HTTPException(409, "原文版本已更新，请刷新原文后重新选择。")
    return version, blocks


def _source_span(blocks: list[dict], line_ids: list[str], max_lines: int, max_chars: int) -> list[dict]:
    if not 1 <= len(line_ids) <= max_lines or len(set(line_ids)) != len(line_ids) or "" in line_ids:
        raise HTTPException(400, f"请选择 1 至 {max_lines} 个连续文字块。")
    selected_ids = set(line_ids)
    positions = [index for index, block in enumerate(blocks) if block.get("line_id") in selected_ids]
    if len(positions) != len(line_ids) or positions[-1] - positions[0] + 1 != len(positions):
        raise HTTPException(400, "请选择本页连续的文字块。")
    selected = [blocks[index] for index in positions]
    if sum(len(block.get("text") or "") for block in selected) > max_chars:
        raise HTTPException(400, f"选段超过 {max_chars} 字，请缩短选段。")
    return selected


def _layout_span(blocks: list[dict], line_ids: list[str]) -> list[dict]:
    if line_ids and line_ids == [block["line_id"] for block in blocks]:
        return blocks
    return _source_span(blocks, line_ids, page_layout.MAX_LINES, page_layout.MAX_CHARS)


@app.get("/api/pages/{page_id:path}/layout")
def get_page_layout(page_id: str):
    version, blocks = _source_blocks(page_id)
    current, stale = store.page_layouts(page_id, version)
    valid = []
    for layout in current:
        try:
            selected = _layout_span(blocks, layout["line_ids"])
            rows = page_layout.sentences(layout["text"], selected)
            if [block["line_id"] for block in selected] != layout["line_ids"]:
                raise ValueError("原文阅读顺序已改变。")
        except (HTTPException, ValueError):
            stale.append(layout)
        else:
            valid.append({**layout, "sentences": rows})
    if store.content_version(page_id) != version:
        raise HTTPException(409, "原文版本已更新，请刷新原文后重新选择。")
    order = {block["line_id"]: index for index, block in enumerate(blocks)}
    valid.sort(key=lambda item: order[item["line_ids"][0]])
    page_line_ids = [block["line_id"] for block in blocks]
    full = next((layout for layout in valid if layout["line_ids"] == page_line_ids), None)
    batch_sources = ["\n".join(block.get("text") or "" for block in batch)
                     for batch in page_layout.page_batches(blocks)]
    return {"content_version": version, "segments": [full] if full else valid, "stale": [] if full else stale,
            "whole_page": full is not None, "batch_count": len(batch_sources), "batch_sources": batch_sources}


@app.get("/api/pages/{page_id:path}/layout/export")
def export_page_layout(page_id: str, content_version: Optional[int] = None, revision: Optional[int] = None):
    data = get_page_layout(page_id)
    if not data["whole_page"]:
        raise HTTPException(409, "请先保存当前正文版本的整页断句，再导出。")
    saved = data["segments"][0]
    if ((content_version is not None and content_version != data["content_version"]) or
            (revision is not None and revision != saved["revision"])):
        raise HTTPException(409, "断句版本已更新，请重新打开该页后导出。")
    metadata = store.get_page_metadata(page_id)
    if metadata is None:
        raise HTTPException(404, "古籍页已不在库中。")
    book = store.get_book(metadata["book_id"]) if metadata["book_id"] else None
    legacy = re.fullmatch(r"(.+)__p([0-9]+)", page_id)
    title = book.title if book else legacy[1] if legacy else ""
    number = metadata["page_no"] or (legacy[2] if legacy else None)
    source = f"《{title.strip('《》')}》" if title else f"页面 {page_id}"
    if number:
        source += f"，第 {number} 页"
    elif title:
        source += f"，页面 {page_id}"
    filename_source = title or page_id
    filename_source = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", filename_source)[:90].rstrip(" .")
    page_tag = f"_第{number}页" if number else ""
    filename = f"断句稿_{filename_source}{page_tag}.docx"
    content = book_export.layout_docx(source, data["content_version"], saved["revision"], saved["text"])
    return Response(content, media_type=book_export.DOCX_MEDIA_TYPE, headers={
        "Content-Disposition": "attachment; filename*=UTF-8''" + quote(filename, safe=""),
        "Cache-Control": "no-store",
    })


@app.get("/api/layout/pages")
def list_layout_pages():
    books = {book.book_id: book.title for book in store.list_books()}
    saved_ids = store.page_ids_with_layouts()
    pages = []
    for page in store.list_pages():
        page_id = page["page_id"]
        status, sentence_count = "pending", 0
        if page_id in saved_ids:
            try:
                layout = get_page_layout(page_id)
            except HTTPException as exc:
                if exc.status_code == 404:
                    continue
                if exc.status_code != 409:
                    raise
                status = "review"
            else:
                if layout["whole_page"]:
                    status = "complete"
                    sentence_count = len(layout["segments"][0]["sentences"])
                elif layout["stale"]:
                    status = "review"
        pages.append({"page_id": page_id, "book_id": page["book_id"], "book_title": books.get(page["book_id"], ""),
                      "page_no": page["page_no"], "content_version": page["content_version"],
                      "status": status, "sentence_count": sentence_count})
    return {"pages": pages}


def _layout_neighbor_pages(page_id: str) -> dict:
    current = store.get_page_metadata(page_id)
    if current is None:
        raise HTTPException(404, "古籍页已不在库中。")
    book_id = current.get("book_id")
    number = current.get("page_no") or 0
    if book_id and number:
        candidates = [(page["page_no"], page["page_id"]) for page in store.list_pages(book_id)]
    elif not book_id and (legacy := re.fullmatch(r"(.+)__p([0-9]+)", page_id)):
        number = int(legacy.group(2))
        pattern = re.compile(re.escape(legacy.group(1)) + r"__p([0-9]+)")
        candidates = [(int(match.group(1)), page["page_id"]) for page in store.list_pages("__unassigned__")
                      if (match := pattern.fullmatch(page["page_id"]))]
    else:
        return {}
    neighbors = {}
    for side, offset in (("previous", -1), ("next", 1)):
        nearby = [neighbor_id for page_no, neighbor_id in candidates if page_no == number + offset]
        if len(nearby) == 1 and number + offset > 0:
            neighbors[side] = {"page_id": nearby[0], "page_no": number + offset}
    return neighbors


@app.get("/api/pages/{page_id:path}/layout/context")
def get_layout_context(page_id: str):
    return {"neighbors": _layout_neighbor_pages(page_id)}


def _layout_boundary_context(neighbors: dict, *, first: bool, last: bool) -> dict:
    context = {}
    for side, allowed in (("previous", first), ("next", last)):
        if allowed and side in neighbors:
            page = neighbors[side]
            text = "".join(block.text for block in _reference_blocks(page["page_id"])).strip()
            if text:
                key = "previous_page_end" if side == "previous" else "next_page_start"
                context[key] = text[-100:] if side == "previous" else text[:100]
    return context


@app.post("/api/pages/{page_id:path}/layout/suggest")
def suggest_page_layout(page_id: str, content_version: int = Body(...),
                        line_ids: List[str] = Body(default=[]), batch_index: Optional[int] = Body(None, ge=0),
                        with_page_context: bool = Body(False)):
    version, blocks = _source_blocks(page_id, content_version)
    if batch_index is None:
        selected = _source_span(blocks, line_ids, page_layout.MAX_LINES, page_layout.MAX_CHARS)
    else:
        batches = page_layout.page_batches(blocks)
        if batch_index >= len(batches):
            raise HTTPException(400, "该页没有这个断句批次。")
        selected = batches[batch_index]
    original = "\n".join(block.get("text") or "" for block in selected)
    if not page_layout.content_chars(original):
        return {"text": original, "content_version": version}
    if not CONFIG.llm.enabled or not CONFIG.llm.is_local():
        raise HTTPException(503, "AI 断句需要启用本机大模型，可以先手动添加标点。")
    needs_review = False
    context = {}
    if with_page_context and batch_index is not None and batch_index in (0, len(batches) - 1):
        context = _layout_boundary_context(_layout_neighbor_pages(page_id),
                                           first=batch_index == 0, last=batch_index == len(batches) - 1)
    try:
        text = page_layout.suggest(selected, context=context) if context else page_layout.suggest(selected)
    except ValueError as exc:
        if batch_index is None:
            raise HTTPException(422, "模型改动了原文字序或标记，已保留你的编辑。可以重试或手动断句。") from exc
        text, needs_review = original, True
    if store.content_version(page_id) != version:
        raise HTTPException(409, "原文版本已更新，请刷新原文后重新选择。")
    if text is None:
        if batch_index is None:
            raise HTTPException(503, "本机模型未返回断句，可以重试或手动添加标点。")
        text, needs_review = original, True
    return {"text": text, "content_version": version, "needs_review": needs_review}


@app.put("/api/pages/{page_id:path}/layout")
def put_page_layout(page_id: str, content_version: int = Body(...), text: str = Body(...),
                    expected_revision: int = Body(0, ge=0), whole_page: bool = Body(False),
                    line_ids: List[str] = Body(default=[])):
    version, blocks = _source_blocks(page_id, content_version)
    selected = blocks if whole_page else _source_span(blocks, line_ids, page_layout.MAX_LINES, page_layout.MAX_CHARS)
    max_length = max(2 * page_layout.MAX_CHARS, 4 * sum(len(block.get("text") or "") for block in selected))
    if len(text) > max_length:
        raise HTTPException(400, "断句正文过长，请核对多余的标点或空行。")
    try:
        rows = page_layout.sentences(text.strip(), selected)
        saved = store.save_page_layout(page_id, version, [block["line_id"] for block in selected],
                                       text.strip(), expected_revision, whole_page=whole_page)
    except store.CollationConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {**saved, "sentences": rows}


def _reading_line_reviews(page_id: str, blocks: list[dict]) -> list[dict]:
    reviews = store.get_collation_reviews(page_id).get("block", {})
    legacy = ((store.get_collation_draft(page_id) or {}).get("payload") or {}).get("marks") or {}
    lines = []
    for block in blocks:
        line_id = block["line_id"]
        key = block.get("block_ref") or line_id
        status = (reviews.get(key) or {}).get("status") or (legacy.get(key) or {}).get("status")
        confidence = float(block.get("conf") or 0)
        lines.append({"line_id": line_id, "text": block.get("text") or "",
                      "pending": status == "pending",
                      "low_confidence": status != "confirmed" and 0 < confidence < 0.85})
    return lines


def _reading_layout(page_id: str, version: int, first_line: str, revision: Optional[int]) -> dict:
    current, _ = store.page_layouts(page_id, version)
    saved = max((item for item in current if item["line_ids"][0] == first_line),
                key=lambda item: len(item["line_ids"]), default=None)
    if not saved or saved["revision"] != revision:
        raise HTTPException(409, "断句版已更新或需要复核，请重新载入后选择。")
    return saved


def _reading_layout_selection(page_id: str, blocks: list[dict], saved: dict,
                              indices: list[int]) -> tuple[list[dict], dict]:
    selected = _layout_span(blocks, saved["line_ids"])
    if [block["line_id"] for block in selected] != saved["line_ids"]:
        raise HTTPException(409, "原文阅读顺序已更新，请先复核断句。")
    try:
        rows = page_layout.sentences(saved["text"], selected)
    except ValueError as exc:
        raise HTTPException(409, "原文已更新，请先复核断句。") from exc
    indices = sorted(indices)
    if (not 1 <= len(indices) <= plain_reading.MAX_LINES or indices[0] < 0 or indices[-1] >= len(rows)
            or indices != list(range(indices[0], indices[-1] + 1))):
        raise HTTPException(400, f"请选择同一断句选段内连续的 1 至 {plain_reading.MAX_LINES} 句。")
    by_id = {line["line_id"]: line for line in _reading_line_reviews(page_id, selected)}
    flags = ("pending", "low_confidence")
    lines = []
    for index in indices:
        row = rows[index]
        reviews = [by_id[ref] for ref in row["line_ids"]]
        lines.append({"line_id": str(index + 1), "text": row["text"], "source_line_ids": row["line_ids"],
                      "review_line_ids": [line["line_id"] for line in reviews
                                          if line["pending"] or line["low_confidence"]],
                      **{flag: any(line[flag] for line in reviews) for flag in flags}})
    def context_at(index: int) -> str:
        if 0 <= index < len(rows) and not any(
            by_id[ref]["pending"] for ref in rows[index]["line_ids"]
        ):
            return rows[index]["text"]
        return ""
    return lines, {"before": context_at(indices[0] - 1), "after": context_at(indices[-1] + 1)}


@app.post("/api/reading/pinyin")
def read_pinyin(texts: List[str] = Body(..., embed=True)):
    """Return one pronunciation slot for each character, preserving punctuation offsets."""
    if len(texts) > 1500 or sum(map(len, texts)) > 20000:
        raise HTTPException(400, "注音文字过多，请缩短选段。")
    try:
        from opencc import OpenCC
        from pypinyin import Style, lazy_pinyin
    except ImportError as exc:
        raise HTTPException(503, "本机尚未安装拼音组件。") from exc

    simplify = OpenCC("t2s.json")
    syllables = []
    for text in texts:
        simplified = simplify.convert(text)
        source = simplified if len(simplified) == len(text) else text
        syllables.append(lazy_pinyin(source, style=Style.TONE, errors=lambda chars: [""] * len(chars)))
    return {"syllables": syllables}


@app.post("/api/pages/{page_id:path}/plain-reading")
def read_plain_chinese(page_id: str, content_version: int = Body(...),
                       line_ids: List[str] = Body(default=[]), layout_start: Optional[str] = Body(None),
                       layout_revision: Optional[int] = Body(None), sentence_indices: List[int] = Body(default=[])):
    """Translate OCR lines or consecutive sentences from a confirmed layout."""
    version, blocks = _source_blocks(page_id, content_version)
    context = None
    if layout_start is None:
        selected = _source_span(blocks, line_ids, plain_reading.MAX_LINES, plain_reading.MAX_CHARS)
        lines = _reading_line_reviews(page_id, selected)
    else:
        saved = _reading_layout(page_id, version, layout_start, layout_revision)
        lines, context = _reading_layout_selection(page_id, blocks, saved, sentence_indices)
    if not any(line["text"].strip() for line in lines):
        raise HTTPException(400, "选段没有可以译读的文字。")
    if sum(len(line["text"]) for line in lines) > plain_reading.MAX_CHARS:
        raise HTTPException(400, f"选段超过 {plain_reading.MAX_CHARS} 字，请缩短选段。")
    if not CONFIG.llm.enabled or not CONFIG.llm.is_local():
        raise HTTPException(503, "古文今译需要启用本机大模型。")
    if store.content_version(page_id) != version:
        raise HTTPException(409, "原文版本已更新，请刷新原文后重新选择。")
    result = plain_reading.translate_passage(lines) if context is None else plain_reading.translate_passage(lines, context=context)
    if store.content_version(page_id) != version:
        raise HTTPException(409, "原文版本已更新，请刷新原文后重新选择。")
    if layout_start is not None:
        _reading_layout(page_id, version, layout_start, layout_revision)
    if result is None:
        raise HTTPException(503, "本机模型未返回可用译文，可以重试或缩短选段。")
    return {**result, "lines": lines, "content_version": version, "disclaimer": DISCLAIMER}


@app.get("/api/pages/{page_id:path}/unresolved")
def get_page_unresolved(page_id: str):
    """单页「未确认归属」审计记录：这些行没有产出关系，原因与坐标在此可查。"""
    snap = store.get_page(page_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="未找到该页面，请先在步骤一上传或加载示例数据")
    blocks = [b.to_dict() for b in store.get_blocks(page_id)]
    if not blocks:
        blocks = sorted(snap.get("page", {}).get("blocks", []),
                        key=lambda b: (b.get("reading_order", 0), b.get("line_id", "")))
    return {"page_id": page_id, **_unresolved_payload(page_id, snap, blocks),
            "disclaimer": DISCLAIMER}


# ⑤ 人工校勘（选择已入库页 → 对照原图纠错 → 草稿/确认 → 重抽取）
#
# 三条边界，写在路由上防止后来者误解：
#   - 草稿只写 collation_drafts，**不进 blocks**，所以草稿永远不会被检索或图谱读到；
#   - 确认才换 blocks，并在同一事务里 content_version+1、追加修订记录、清掉草稿；
#   - 重抽取走与上传同一套确定性规则，不新增/不绕过抽取逻辑。
# ------------------------------------------------------------------

def _collation_labels(page_id: str) -> Dict[str, str]:
    """从 page_id 推书名与页号（如 丹方彚编__p12 → 《丹方彚编》第 p12 页）。

    只做展示用拆分；拆不出来就原样显示 page_id，不猜书名。
    """
    if "__" in page_id:
        book, _, tail = page_id.partition("__")
        label = tail or page_id
        return {"book": book, "page_label": label,
                "title": f"《{book}》· {label}"}
    if page_id.upper().startswith("DEMO"):
        return {"book": "示例页", "page_label": page_id, "title": f"示例页 · {page_id}"}
    return {"book": "", "page_label": page_id, "title": page_id}


def _page_image_file(page: Dict[str, Any]) -> Optional[Path]:
    """Resolve a managed scan, including uploads from older worktrees."""
    raw = str(page.get("image_path") or "")
    managed = store.allowed_page_image(raw)
    if managed and managed.is_file():
        return managed
    name = raw.replace("\\", "/").rsplit("/", 1)[-1]
    if Path(name).suffix.lower() not in ALLOWED_SUFFIXES:
        return None
    try:
        uploads = CONFIG.paths.uploads_dir.resolve()
        target = uploads / name
        # Old snapshots refer to other worktrees. Serve only an existing file
        # with the same name inside the current uploads directory.
        if target.resolve().parent == uploads and target.is_file():
            return target
    except (OSError, ValueError, RuntimeError):
        pass
    return None


def _page_image_url(page: Dict[str, Any]) -> str:
    if page.get("page_id"):
        url = _image_url(page["page_id"], str(page.get("image_path") or ""))
        if url:
            return url
    path = _page_image_file(page)
    return "/uploads/" + quote(path.name, safe="") if path else ""


def _page_image_payload(page: Dict[str, Any]) -> Dict[str, Any]:
    url = _page_image_url(page)
    return {"url": url, "available": bool(url),
            "width": int(page.get("width") or 0), "height": int(page.get("height") or 0),
            "note": "" if url else "当前古籍库没有这页的扫描图，可继续核对转写文本。"}


@app.post("/api/pages/{page_id:path}/excerpt-image")
def export_excerpt_image(page_id: str, refs: List[str] = Body(..., embed=True)):
    """Export the scan rectangle enclosing the referenced OCR blocks."""
    if not refs or len(refs) > 2000 or any(not ref or len(ref) > 500 for ref in refs):
        raise HTTPException(400, "请选择可以定位的收藏文字。")
    snap = store.get_page(page_id)
    if snap is None:
        raise HTTPException(404, "古籍页已不在库中。")
    page = snap.get("page") or {}
    path = _page_image_file(page)
    if path is None:
        raise HTTPException(404, "这页没有可导出的扫描原图。")
    blocks = [Block.from_dict(block) for block in _ocr_payload_blocks(page_id, snap)]
    by_ref = {key: block for block in blocks for key in (block.line_id, block.block_ref) if key}
    selected = [by_ref.get(ref) for ref in dict.fromkeys(refs)]
    if any(block is None for block in selected):
        raise HTTPException(409, "部分收藏文字的位置已找不到，请先核对出处。")
    from PIL import Image

    try:
        with Image.open(path) as source:
            width = int(page.get("width") or source.width)
            height = int(page.get("height") or source.height)
            boxes = [_reference_bbox(block, width, height) for block in selected]
            if any(not box for box in boxes):
                raise HTTPException(409, "部分收藏文字缺少有效的原图位置。")
            x_scale, y_scale = source.width / width, source.height / height
            left = max(0, math.floor(min(box[0] for box in boxes) * x_scale) - 12)
            top = max(0, math.floor(min(box[1] for box in boxes) * y_scale) - 12)
            right = min(source.width, math.ceil(max(box[2] for box in boxes) * x_scale) + 12)
            bottom = min(source.height, math.ceil(max(box[3] for box in boxes) * y_scale) + 12)
            region = source.crop((left, top, right, bottom))
            if region.mode not in {"1", "L", "LA", "P", "RGB", "RGBA", "I;16"}:
                region = region.convert("RGB")
            buffer = io.BytesIO()
            region.save(buffer, format="PNG")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "无法读取这页扫描图。") from exc
    return Response(content=buffer.getvalue(), media_type="image/png",
                    headers={"Cache-Control": "no-store"})


def _collation_blocks(blocks: List[Block]) -> List[Dict[str, Any]]:
    """校勘工作台用的文本块列表：原文/当前文本并列，坐标与置信度只按实际值给。"""
    out: List[Dict[str, Any]] = []
    for b in blocks:
        if b.kind == "small_column_evidence":
            continue
        bbox = list(b.bbox or [0, 0, 0, 0])
        try:
            bbox = [float(v) for v in bbox]
        except (TypeError, ValueError):
            bbox = [0.0, 0.0, 0.0, 0.0]
        locatable = (len(bbox) == 4 and bbox[2] > bbox[0] and bbox[3] > bbox[1])
        original = b.text_original or b.text or ""
        out.append({
            "block_ref": b.block_ref or b.line_id,
            "line_id": b.line_id or "",
            "col_id": int(b.col_id or 0),
            "reading_order": int(b.reading_order or 0),
            "kind": b.kind or "paragraph",
            "conf": round(float(b.conf or 0.0), 4),
            "text": b.text or "",
            "text_original": original,
            "edited": original != (b.text or ""),
            "quote": b.quote or "",
            "bbox": bbox,
            "locatable": locatable,
        })
    return out


def _collation_blocks_for(page_id: str, snap: Dict[str, Any]) -> List[Block]:
    blocks = store.get_blocks(page_id)
    if not blocks:
        raw = sorted((snap.get("page") or {}).get("blocks", []) or [],
                     key=lambda b: (b.get("reading_order", 0), b.get("line_id", "")))
        blocks = [Block.from_dict(b) for b in raw]
    return blocks


_COLLATION_MODES = {
    "formula_card": "确认后重新执行方剂卡片抽取并同步更新图谱与方剂表。",
    "rules": "确认后按原规则重新抽取。",
    "hybrid": "确认后重新执行规则抽取与模型复核。",
    "hybrid_fallback": "确认时会重新尝试模型复核；复核不可用时会保留规则抽取结果。",
}


def _collation_mode(snap: Dict[str, Any]) -> str:
    extraction = snap.get("extraction") or {}
    return str(extraction.get("mode") or "rules")


def _derive_collation(ocr: OCRResult, mode: str, prior_snap=None) -> Dict[str, Any]:
    if mode not in _COLLATION_MODES:
        raise HTTPException(status_code=503, detail="此页的抽取模式暂不支持校勘确认，仍可保存草稿。")
    protected_block_refs = set(store.get_human_confirmed_block_fingerprints(ocr.page_id))
    selected = "hybrid" if mode == "hybrid_fallback" else mode
    preceding = None
    if _uses_previous_leaves(selected, ocr.blocks):
        meta = store.get_page_metadata(ocr.page_id) or {}
        preceding = _build_preceding_half_leaves(ocr.page_id, book_id=meta.get("book_id"),
                                                 page_no=meta.get("page_no"))
    derived = _derive_page_structure(ocr, selected, preceding_half_leaves=preceding,
                                     protected_block_refs=protected_block_refs)
    if mode == "formula_card" and prior_snap:
        _reapply_confirmed_cross_page_shared_doses(ocr.page_id, ocr, derived,
            (prior_snap.get("extraction") or {}).get("applied_cross_page_shared_doses"))
    derived["extraction"]["source"] = "collation_confirm"
    return derived


def _filtered_ocr_blocks(page_id: str, page: Dict[str, Any]) -> List[Dict[str, Any]]:
    """复用 OCR 已保存的过滤记录，按页面和原图匹配，不把它们当成正式正文。"""
    image = page.get("image_path")
    if not image:
        return []
    path = CONFIG.paths.reports_dir / "ocr_review_queue.jsonl"
    width, height = page.get("width"), page.get("height")
    results = {}
    try:
        with path.open(encoding="utf-8", errors="replace") as queue:
            for line in queue:
                try:
                    row = json.loads(line)
                    if (not isinstance(row, dict) or row.get("page_id") != page_id
                            or not row.get("image") or Path(row["image"]).resolve() != Path(image).resolve()):
                        continue
                    score = float(row["conf"])
                    x1, y1, x2, y2 = bbox = [float(v) for v in row["bbox"]]
                    if not math.isfinite(score) or not 0 <= score <= 1:
                        continue
                    locatable = (all(math.isfinite(v) for v in bbox)
                                 and 0 <= x1 < x2 <= (width or 0) and 0 <= y1 < y2 <= (height or 0))
                    line_id = str(row.get("line_id") or "")
                    quote_text = str(row.get("quote") or "")
                    raw_box = bbox if locatable else []
                    ref = "filtered:" + source_hash_of(image, line_id, *raw_box, quote_text)
                    results[ref] = {"block_ref": ref, "line_id": line_id, "text": quote_text,
                                    "conf": score, "bbox": raw_box, "locatable": locatable,
                                    "reason": str(row.get("reason") or "")}
                except (KeyError, TypeError, ValueError, OSError, RuntimeError):
                    continue
    except FileNotFoundError:
        return []
    except OSError:
        logger.warning("无法读取 OCR 低置信复核队列", exc_info=True)
        return []
    return sorted(results.values(), key=lambda row: row["conf"])


def _collation_suggestions(snap: Dict[str, Any], blocks: Sequence[Block], content_version: int) -> List[Dict[str, Any]]:
    by_ref = {block.block_ref: block for block in blocks}
    order_pos = {block.block_ref: i for i, block in enumerate(sorted(blocks, key=lambda b: b.reading_order))}
    suggestions = []
    for row in (snap.get("page") or {}).get("vlm_review_audit") or []:
        proposed = row.get("proposed_ocr")
        block = by_ref.get(row.get("block_ref"))
        if not row.get("requires_manual_review") or not isinstance(proposed, str) or not proposed:
            continue
        if not block or block.text != row.get("before_ocr") or proposed == block.text:
            continue
        suggestions.append({"id": "vlm:" + source_hash_of(block.block_ref, proposed),
            "source": "vlm_review", "block_ref": block.block_ref, "line_id": block.line_id,
            "kind": str(row.get("fallback_reason") or "vlm_high_risk"),
            "before_text": block.text, "quote": block.text, "start": 0, "end": len(block.text),
            "suggested_text": proposed, "proposed_block_text": proposed,
            "reason": str(row.get("fallback_reason") or "视觉复核高风险改写，请对照原图确认"),
            "confidence": row.get("confidence"), "content_version": content_version})
    for row in (snap.get("extraction") or {}).get("ocr_suspects") or []:
        block = by_ref.get(row.get("block_ref"))
        start, end = row.get("start"), row.get("end")
        if not block or type(start) is not int or type(end) is not int:
            continue
        if not (0 <= start < end <= len(block.text)) or block.text[start:end] != row.get("quote"):
            continue
        kind = str(row.get("kind") or "typo")
        suggested = str(row.get("suggested_text") or "").strip()[:200]
        proposed = block.text[:start] + suggested + block.text[end:] if suggested and kind != "omission" else ""
        suggestions.append({"id": "llm:" + source_hash_of(block.block_ref, str(start), str(end), kind, suggested),
            "source": "llm_suspect", "block_ref": block.block_ref, "line_id": block.line_id,
            "kind": kind, "before_text": block.text, "quote": row["quote"], "start": start, "end": end,
            "suggested_text": suggested, "proposed_block_text": proposed,
            "reason": str(row.get("reason") or ""), "confidence": None, "content_version": content_version})
    return sorted(suggestions, key=lambda item: (order_pos.get(item["block_ref"], 10**9),
        0 if item["source"] == "vlm_review" else 1, item["start"], item["id"]))


def _rebuild_card_outputs(page_id, ocr, formulas, herbs, printed, continuation_hints=None, protected_block_refs=None):
    derived = derive_outputs_from_records(page_id, formulas, herbs, ocr.blocks, printed_tables=printed, is_demo=ocr.is_demo, ocr=ocr,
        enable_small_columns=CONFIG.ocr.small_columns_enabled, small_columns_server_fallback=CONFIG.ocr.small_columns_server_enabled, protected_block_refs=protected_block_refs)
    covered = set()
    for f in formulas:
        for span in [f.evidence] + [a.evidence for a in f.attributes]:
            if span and span.page_id == page_id: covered.add(span.block_ref)
    for h in herbs:
        for span in (h.herb_evidence, h.dose_evidence, h.shared_dose_evidence, h.processing_evidence, h.condition_evidence):
            if span and span.page_id == page_id: covered.add(span.block_ref)
    body = [b for b in ocr.blocks if b.kind != 'small_column_evidence' and b.text.strip() and b.block_ref not in covered]
    rule_entities, rule_candidates, _ = extract_all_audited(body, is_demo=ocr.is_demo)
    rule_triples = build_triples(rule_entities, body, rule_candidates)
    names_herb = {e.name for e in rule_entities if e.type == '药材'}
    rule_triples = [t for t in rule_triples if t.head in names_herb and t.relation in {'性味', '归经', '功效', '主治', '别名'} and not (set(t.evidence_refs) & covered)]
    entities, triples = list(derived['entities']), list(derived['triples'])
    names = {v for t in rule_triples for v in (t.head, t.tail)}
    ekeys = {(e.name, e.type, e.entry_id) for e in entities}
    for e in rule_entities:
        key = (e.name, e.type, e.entry_id)
        if e.name in names and key not in ekeys:
            entities.append(e); ekeys.add(key)
    tkeys = {(t.head, t.relation, t.tail, t.entry_id, t.qualifier) for t in triples}
    for t in rule_triples:
        key = (t.head, t.relation, t.tail, t.entry_id, t.qualifier)
        if key not in tkeys:
            triples.append(t); tkeys.add(key)
    table = derived['formula_extraction']
    table.setdefault('continuation_hints', continuation_hints or [])
    table['_printed_tables'] = printed
    return derived, entities, triples, table


def _cross_page_shared_dose_matches(candidate, records):
    ids = candidate.get('prior_occurrence_ids') or []
    evidence = candidate.get('prior_herb_evidence') or []
    if not evidence:
        return []
    if ids:
        matches = [h for h in records if h.get('occurrence_id') in ids]
        if len(matches) != len(ids) or len(set(ids)) != len(ids):
            return []
    else:
        keys = {(candidate.get('entry_id'), e.get('block_ref'), e.get('start'), e.get('end')) for e in evidence}
        matches = [h for h in records if (h.get('entry_id'), (h.get('herb_evidence') or {}).get('block_ref'),
                   (h.get('herb_evidence') or {}).get('start'), (h.get('herb_evidence') or {}).get('end')) in keys]
        if len(matches) != len(evidence):
            return []
    spans = {(e.get('block_ref'), e.get('start'), e.get('end'), e.get('quote')) for e in evidence}
    if len(matches) != len(evidence) or any(h.get('entry_id') != candidate.get('entry_id') or h.get('dose_status') == '已识别'
        or tuple((h.get('herb_evidence') or {}).get(k) for k in ('block_ref', 'start', 'end', 'quote')) not in spans for h in matches):
        return []
    return matches


_FOLLOWING_UNSET = object()


def _reapply_confirmed_cross_page_shared_doses(page_id, ocr, derived, applied_candidates, *, following_page=_FOLLOWING_UNSET):
    from types import SimpleNamespace
    from extract.formula_card_extraction import formula_record_from_dict, herb_record_from_dict
    import unicodedata

    extraction = derived.get('extraction') or {}
    if extraction.get('mode') != 'formula_card' or not applied_candidates:
        return
    if following_page is _FOLLOWING_UNSET:
        meta = store.get_page_metadata(page_id) or {}
        if not meta.get('book_id') or type(meta.get('page_no')) is not int:
            return
        pages = [p for p in store.list_pages(meta['book_id']) if p.get('page_no') == meta['page_no'] + 1]
        if len(pages) != 1:
            return
        next_id = pages[0]['page_id']
        next_snap = store.get_page(next_id) or {}
        blocks = {b.block_ref: b for b in _collation_blocks_for(next_id, next_snap)}
    else:
        if not following_page:
            return
        next_id = following_page['page_id']
        blocks = {b.block_ref: b for b in following_page['blocks']}
    records = extraction.get('herb_records') or []
    formulas = extraction.get('formula_records') or []
    kept = []
    for cand in applied_candidates:
        if not isinstance(cand, dict) or cand.get('target_page_id') != next_id:
            continue
        def valid(span):
            if not isinstance(span, dict) or span.get('page_id') != next_id:
                return False
            b = blocks.get(span.get('block_ref'))
            start, end = span.get('start'), span.get('end')
            return bool(b and type(start) is int and type(end) is int and
                        0 <= start < end <= len(b.text) and b.text[start:end] == span.get('quote'))
        if not all(valid(cand.get(k)) for k in ('shared_dose_evidence', 'dose_evidence')):
            continue
        matches = _cross_page_shared_dose_matches(cand, records)
        if not matches:
            expected = cand.get('prior_herb_evidence') or []
            normalize = lambda value: ''.join(unicodedata.normalize('NFKC', str(value or '')).split())
            instances = [f for f in formulas if f.get('entry_id') == cand.get('entry_id')]
            if len(instances) != 1:
                instances = [f for f in formulas if normalize(f.get('formula_name')) == normalize(cand.get('formula_name'))]
            if len(instances) != 1 or not expected:
                continue
            entry_id = instances[0].get('entry_id')
            group = [h for h in records if h.get('entry_id') == entry_id]
            matches = group[-len(expected):]
            if len(matches) != len(expected) or any(
                h.get('dose_status') == '已识别' or
                any((h.get('herb_evidence') or {}).get(key) != span.get(key) for key in ('block_ref', 'quote'))
                for h, span in zip(matches, expected)):
                continue
        for h in matches:
            h.update(raw_dose=cand['dose'], resolved_dose=cand['dose'], dose_mode='shared',
                     shared_group_id=cand['candidate_id'], dose_status='已识别', dose_conflict_reason='',
                     dose_evidence=cand['dose_evidence'], shared_dose_expr=cand['shared_dose_expr'],
                     shared_dose_evidence=cand['shared_dose_evidence'])
        kept.append({**cand, 'entry_id': matches[0]['entry_id'],
                     'prior_occurrence_ids': [h.get('occurrence_id') for h in matches],
                     'prior_herb_evidence': [h.get('herb_evidence') for h in matches]})
    if not kept:
        extraction.pop('applied_cross_page_shared_doses', None)
        return
    herb_objects = [herb_record_from_dict(h) for h in records]
    formula_objects = [formula_record_from_dict(f) for f in formulas]
    old_table = derived.get('formula_extraction') or {}
    printed = old_table.get('_printed_tables', [t.to_dict() for t in ocr.tables])
    _, entities, triples, table = _rebuild_card_outputs(page_id, ocr, formula_objects, herb_objects, printed,
                                                        old_table.get('continuation_hints'), protected_block_refs=set(store.get_human_confirmed_block_fingerprints(page_id)))
    derived.update(entities=entities, triples=triples, formula_extraction=table)
    extraction['herb_records'] = [h.to_dict() for h in herb_objects]
    recovered = [SimpleNamespace(**c) for c in extraction.get('recovered_candidates') or []]
    extraction['ocr_suspects'] = _formula_card_ocr_suspects(ocr.blocks, herb_objects, recovered)
    extraction['applied_cross_page_shared_doses'] = kept


def _cross_page_shared_dose_candidates_for(page_id: str, snap: Dict[str, Any]) -> List[Dict[str, Any]]:
    extraction = snap.get('extraction') or {}
    if extraction.get('mode') != 'formula_card':
        return []
    meta = store.get_page_metadata(page_id) or {}
    book_id, page_no = meta.get('book_id'), meta.get('page_no')
    if not book_id or type(page_no) is not int:
        return []
    pages = [p for p in store.list_pages(book_id) if p.get('page_no') == page_no + 1]
    if len(pages) != 1:
        return []
    next_id = pages[0]['page_id']
    next_snap = store.get_page(next_id) or {}
    prior_blocks = {b.block_ref: b for b in _collation_blocks_for(page_id, snap)}
    next_blocks = {b.block_ref: b for b in _collation_blocks_for(next_id, next_snap)}
    def valid(span, blocks, expected_page):
        if not isinstance(span, dict) or span.get('page_id') != expected_page:
            return False
        b = blocks.get(span.get('block_ref'))
        start, end = span.get('start'), span.get('end')
        return bool(b and type(start) is int and type(end) is int and 0 <= start < end <= len(b.text)
                    and b.text[start:end] == span.get('quote'))
    result = []
    for cand in (next_snap.get('extraction') or {}).get('cross_page_shared_doses') or []:
        if not isinstance(cand, dict) or cand.get('prior_page_id') != page_id or cand.get('target_page_id') != next_id:
            continue
        if not _cross_page_shared_dose_matches(cand, extraction.get('herb_records') or []):
            continue
        if all(valid(e, prior_blocks, page_id) for e in cand.get('prior_herb_evidence') or []) and all(
            valid(cand.get(k), next_blocks, next_id) for k in ('shared_dose_evidence', 'dose_evidence')):
            result.append(cand)
    return result


def _collation_state_payload(page_id: str) -> Dict[str, Any]:
    snap = store.get_page(page_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="未找到该页面，请先在演示台上传或加载示例")
    page = snap.get("page") or {}
    blocks = _collation_blocks_for(page_id, snap)
    state = store.get_collation_state(page_id)
    tables_payload = _tables_payload(page, [b.to_dict() for b in blocks],
                                     snap.get("formula_extraction"))
    entities = snap.get("entities") or []
    triples = snap.get("triples") or []
    unresolved = snap.get("unresolved") or []
    try:
        graph = build_graph([Triple.from_dict(t) for t in triples],
                            [Entity.from_dict(e) for e in entities])
        graph_counts = {"nodes": len(graph.nodes), "edges": len(graph.edges)}
    except Exception:
        graph_counts = {"nodes": 0, "edges": 0}
    block_list = _collation_blocks(blocks)
    reviews = store.get_collation_reviews(page_id)
    editor = column_collation.editor_rows(page, block_list, state["content_version"], _page_image_file, reviews)
    suggestions = _collation_suggestions(snap, blocks, state["content_version"])
    conf_values = [b["conf"] for b in block_list if b["conf"] > 0]
    mode = _collation_mode(snap)
    return {
        "page_id": page_id,
        "cross_page_shared_dose_candidates": _cross_page_shared_dose_candidates_for(page_id, snap),
        "labels": _collation_labels(page_id),
        "image": _page_image_payload(page),
        "page": {"engine": page.get("engine", ""), "is_demo": bool(snap.get("is_demo", True)),
                 "created_at": page.get("created_at", ""),
                 "model_loaded": bool(page.get("model_loaded", False))},
        **_state_fields(snap),
        "confirmed": state["confirmed"],
        "draft": state["draft"],
        "reviews": reviews,
        **({"editor_blocks": editor} if editor is not block_list else {}),
        "filtered_blocks": _filtered_ocr_blocks(page_id, page),
        "revisions": state["revisions"],
        "vlm_review_events": store.list_vlm_review_events(page_id),
        "blocks": block_list,
        "suggestions": suggestions,
        "counts": {"blocks": len(block_list),
                   "suggestions": len(suggestions),
                   "edited": sum(1 for b in block_list if b["edited"]),
                   "locatable": sum(1 for b in block_list if b["locatable"]),
                   "low_conf": sum(1 for b in block_list if 0 < b["conf"] < 0.85)},
        "confidence": {"available": bool(conf_values),
                       "level": "block" if conf_values else "none",
                       "note": ("块级置信度来自 OCR 识别器；本原型没有字级置信度，不做逐字标注"
                                if conf_values else "该页没有置信度记录（示例数据或历史转写页），不显示置信度")},
        "structure": {"entities": len(entities), "triples": len(triples),
                      "unresolved": len(unresolved),
                      "tables": len(tables_payload.get("tables") or []),
                      "graph": graph_counts},
        "extraction": {"mode": mode, "editable": True,
                       "note": "确认仅保存正文，方剂表与图谱按需重新生成。"},
        "unresolved": unresolved,
        "disclaimer": DISCLAIMER,
    }


@app.get("/api/pages/{page_id:path}/collation")
def get_collation(page_id: str):
    """校勘工作台首屏状态：原始块、当前版本、草稿、修订记录、结构规模。"""
    return _collation_state_payload(page_id)


_REFERENCE_MAX_QUERY = 60


def _book_of_page_id(page_id: str) -> str:
    """与校勘页前端 bookOf 一致：按最后一个 __ 切书；未分库返回空串。"""
    raw = str(page_id or "")
    marker = raw.rfind("__")
    return raw[:marker] if marker > 0 else ""


def _reference_page_key(page_id: str):
    """同书页的稳定顺序：优先按页号中的数字，再按页号文本。"""
    tail = str(page_id or "").rsplit("__", 1)[-1]
    match = re.search(r"(\d+)", tail)
    return (int(match.group(1)) if match else 999999, tail, str(page_id))


def _reference_blocks(page_id: str) -> List[Block]:
    """只读已确认入库的 blocks；旧记录没有 blocks 表时才退回页面快照原文。"""
    blocks = [b for b in store.get_blocks(page_id) if b.kind != "small_column_evidence"]
    if blocks:
        return blocks
    snap = store.get_page(page_id) or {}
    raw = (snap.get("page") or {}).get("blocks") or []
    out: List[Block] = []
    for item in sorted(raw, key=lambda b: (b.get("reading_order", 0), b.get("line_id", ""))):
        try:
            out.append(Block.from_dict(item) if isinstance(item, dict) else item)
        except Exception:
            continue
    return [b for b in out if isinstance(b, Block) and b.kind != "small_column_evidence"]


def _reference_bbox(block: Block, width: int, height: int):
    """返回有效的文本块 bbox；只校验块框，不假装成单字坐标。"""
    try:
        bbox = [float(v) for v in (block.bbox or [])]
    except (TypeError, ValueError):
        return None
    if (len(bbox) != 4 or not all(math.isfinite(v) for v in bbox)
            or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]):
        return None
    if width > 0 and height > 0:
        if not (0 <= bbox[0] < bbox[2] <= width and 0 <= bbox[1] < bbox[3] <= height):
            return None
    return [round(v, 2) for v in bbox]


def _reference_context(text: str, query: str):
    """截取命中词周围的原文；返回补省略号后的上下文与命中次数。"""
    index = text.find(query)
    if index < 0:
        return "", 0
    start = max(0, index - 24)
    end = min(len(text), index + len(query) + 36)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return prefix + text[start:end] + suffix, text.count(query)


@app.get("/api/pages/{page_id:path}/collation/reference")
def collation_reference(page_id: str, q: str = ""):
    """同书用字参照：只在当前页所属书的**其他**已入库页里做字面检索。

    边界：
      - 未分库页面（page_id 不含 __）直接返回范围不可用，绝不把未分库页混成一本书；
      - 当前页排除；只读 store.get_blocks 的已确认正文，草稿不参与；
      - 繁简 / 异体字不做归一化，按用户输入原样匹配；
      - 单次请求集中扫描同书页，返回至多 3 条代表性结果，尽量分散到不同页。
    """
    snap = store.get_page(page_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="未找到该页面")
    query = str(q or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="请输入或选中要查的字词")
    if len(query) > _REFERENCE_MAX_QUERY:
        raise HTTPException(status_code=400,
                            detail=f"一次最多查 {_REFERENCE_MAX_QUERY} 个字，请缩短后再试")
    book = _book_of_page_id(page_id)
    payload: Dict[str, Any] = {
        "page_id": page_id, "query": query, "book": book,
        "available": bool(book), "results": [],
        "total_matches": 0, "total_pages": 0,
        "has_more": False, "notes": [],
        "scope": {"book": book, "current_page": page_id, "current_page_excluded": True,
                  "source": "已确认入库正文（blocks）；未确认草稿不参与"},
    }
    if not book:
        payload["reason"] = ("当前页未分库（page_id 不含 __），无法确定同书范围；"
                             "不会把其他未分库页当作同一本书。")
        payload["notes"] = ["请先在古籍库中按书入库，或回到主页面按书上传。"]
        return payload

    pages = [item for item in store.list_pages()
             if _book_of_page_id(str(item.get("page_id") or "")) == book]
    others = sorted((item for item in pages if item.get("page_id") != page_id),
                    key=lambda item: _reference_page_key(str(item.get("page_id") or "")))
    payload["scope"].update({"pages_in_book": len(pages), "other_pages": len(others),
                             "current_page_excluded": True})
    if not others:
        payload["notes"] = ["本书当前只有这一页已入库，暂无可参照的其他页。"]
        return payload

    hits_by_page: Dict[str, List[Dict[str, Any]]] = {}
    ordered_ids: List[str] = []
    total_matches = 0
    for item in others:
        pid = str(item.get("page_id") or "")
        page_hits: List[Dict[str, Any]] = []
        for block in _reference_blocks(pid):
            text = str(block.text or "")
            if query not in text:
                continue
            page_hits.append({"page_id": pid, "block": block, "text": text})
        if page_hits:
            hits_by_page[pid] = page_hits
            ordered_ids.append(pid)
            total_matches += len(page_hits)

    if not ordered_ids:
        payload["notes"] = [f"本书其他 {len(others)} 个已入库页都没有找到「{query}」。"]
        payload["total_pages"] = 0
        return payload

    # 先每页取第一条，尽量分散到 3 个不同页；不足 3 条再从已有页里补。
    chosen: List[Dict[str, Any]] = []
    for pid in ordered_ids:
        chosen.append(hits_by_page[pid][0])
        if len(chosen) >= 3:
            break
    if len(chosen) < 3:
        for pid in ordered_ids:
            for hit in hits_by_page[pid][1:]:
                chosen.append(hit)
                if len(chosen) >= 3:
                    break
            if len(chosen) >= 3:
                break

    results: List[Dict[str, Any]] = []
    for hit in chosen:
        pid = hit["page_id"]
        block = hit["block"]
        page_snap = store.get_page(pid) or {}
        page = page_snap.get("page") or {}
        image = _page_image_payload(page)
        bbox = _reference_bbox(block, int(image.get("width") or 0), int(image.get("height") or 0))
        text = hit["text"]
        context, match_count = _reference_context(text, query)
        result_labels = _collation_labels(pid)
        results.append({
            "page_id": pid,
            "page_label": result_labels.get("page_label") or pid,
            "page_title": result_labels.get("title") or pid,
            "line_id": block.line_id or "",
            "block_ref": block.block_ref or block.line_id or "",
            "text": text,
            "context": context,
            "match_count": match_count,
            "bbox": bbox or [],
            "locatable": bool(bbox),
            "can_crop": bool(bbox and image.get("available")),
            "position_note": "文本块位置（不是单字坐标）",
            "image": {"url": image.get("url") or "",
                      "width": int(image.get("width") or 0),
                      "height": int(image.get("height") or 0),
                      "available": bool(image.get("available")),
                      "note": image.get("note") or ""},
        })

    payload.update({
        "results": results,
        "total_matches": total_matches,
        "total_pages": len(ordered_ids),
        "has_more": total_matches > len(results),
        "notes": [
            f"同书共 {len(pages)} 个已入库页，已排除当前页 {page_id}；"
            f"在 {len(ordered_ids)} 个其他页命中 {total_matches} 个文本块。"
        ],
    })
    return payload


@app.put("/api/pages/{page_id:path}/collation/review")
def put_collation_review(page_id: str, payload: Dict[str, Any] = Body(default={})):
    scope, key, status = payload.get("scope"), payload.get("key"), payload.get("status")
    base, revision = payload.get("base_version"), payload.get("expected_revision")
    if (scope not in ("block", "column", "structure", "filtered")
            or status not in ("", "pending", "confirmed", "dismissed")
            or not isinstance(key, str) or not 0 < len(key) <= 2048
            or type(base) is not int or base < 1 or type(revision) is not int or revision < 0):
        raise HTTPException(status_code=400, detail="核对记录参数无效")
    column_units = None
    if scope == "column":
        snap = store.get_page(page_id)
        if snap is None:
            raise HTTPException(status_code=404, detail="未找到该页面")
        if base != snap.get("content_version", 1):
            raise HTTPException(status_code=409, detail="正文已更新，请重新载入后核对")
        rows = column_collation.editor_rows(snap["page"], _collation_blocks(_collation_blocks_for(page_id, snap)),
                                            base, _page_image_file)
        if not any(r.get("column_id") and r["block_ref"] == key for r in rows):
            raise HTTPException(status_code=400, detail="找不到对应列，请刷新后重新核对")
        column_units = [(r["parent_block_ref"], r["block_ref"]) for r in rows if r.get("column_id")]
    if scope == "filtered":
        snap = store.get_page(page_id)
        if snap is None:
            raise HTTPException(status_code=404, detail="未找到该页面")
        if not any(row["block_ref"] == key for row in _filtered_ocr_blocks(page_id, snap.get("page") or {})):
            raise HTTPException(status_code=400, detail="找不到该低置信记录")
    try:
        return store.save_collation_review(page_id, scope, key, status,
                                           str(payload.get("note") or "").strip()[:120], base, revision,
                                           column_units=column_units)
    except store.CollationConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except store.CollationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _parse_collation_edits(snap, payload, blocks, *, draft=False):
    page = snap.get("page") or {}
    rows = column_collation.editor_rows(page, _collation_blocks(blocks), snap.get("content_version", 1),
                                        _page_image_file)
    return column_collation.parse_edits(payload.get("changes"), blocks, rows, draft=draft)


@app.put("/api/pages/{page_id:path}/collation/draft")
def put_collation_draft(page_id: str, payload: Dict[str, Any] = Body(default={})):
    """保存草稿。草稿不进 blocks，因此不参与检索、图谱与问答。"""
    payload = payload or {}
    snap = store.get_page(page_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="未找到该页面")
    blocks = _collation_blocks_for(page_id, snap)
    try:
        changes = _parse_collation_edits(snap, payload, blocks, draft=True)
    except collate_mod.CollationInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    marks = payload.get("marks")
    if not isinstance(marks, dict):
        previous = store.get_collation_draft(page_id) or {}
        marks = (previous.get("payload") or {}).get("marks") or {}
    try:
        saved = store.save_collation_draft(
            page_id,
            base_version=int(payload.get("base_version") or 0),
            changes=changes,
            note=str(payload.get("note") or "")[:200],
            expected_draft_version=int(payload.get("expected_draft_version") or 0),
            marks=marks,
        )
    except store.CollationConflict as exc:
        return JSONResponse(status_code=409, content={
            "detail": str(exc), "code": "version_conflict",
            "current_version": exc.current, "expected_version": exc.expected})
    except store.CollationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, **saved, "change_summary": collate_mod.summarize_changes(changes)}


@app.delete("/api/pages/{page_id:path}/collation/draft")
def delete_collation_draft(page_id: str, draft_version: Optional[int] = None):
    """丢弃草稿（不影响已确认版本）。"""
    try:
        removed = store.delete_collation_draft(page_id, expected_draft_version=draft_version)
    except store.CollationConflict as exc:
        return JSONResponse(status_code=409, content={
            "detail": str(exc), "code": "version_conflict",
            "current_version": exc.current, "expected_version": exc.expected})
    return {"ok": True, "discarded": bool(removed), "page_id": page_id,
            "content_version": store.content_version(page_id)}


@app.post("/api/pages/{page_id:path}/collation/preview")
def preview_collation(page_id: str, payload: Dict[str, Any] = Body(default={})):
    """预览现有结构中引用待改文字的项目，不写入数据库。"""
    payload = payload or {}
    snap = store.get_page(page_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="未找到该页面")
    page = snap.get("page") or {}
    blocks = _collation_blocks_for(page_id, snap)
    try:
        changes = _parse_collation_edits(snap, payload, blocks)
    except collate_mod.CollationInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    tables_payload = _tables_payload(page, [b.to_dict() for b in blocks],
                                     snap.get("formula_extraction"))
    ocr = OCRResult.from_dict(page)
    ocr.blocks, applied = collate_mod.apply_changes(blocks, changes)
    entities, triples, unresolved = (snap.get(key) or [] for key in ("entities", "triples", "unresolved"))
    affected = collate_mod.affected_structure(applied, entities, triples, unresolved, tables_payload.get("tables") or [])
    return {"page_id": page_id, **_state_fields(snap), "changes": applied,
            "summary": collate_mod.summarize_changes(applied), "diff": None, "affected": affected,
            "extraction_mode": (snap.get("extraction") or {}).get("mode") or "",
            "note": "以上列出当前已有方剂表、实体与关系中引用待改文字的项；确认校勘仅保存正文，具体增删将在重新生成方剂表与图谱后体现。"}


def _collation_annotation_records(page_id: str, version: int,
                                  changes: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    linked = [change for change in changes if "annotation_id" in change]
    if not linked:
        return {}
    from app import chat_room
    records = {}
    for change in linked:
        item = chat_room.get_annotation(change["annotation_id"])
        source = item["source"] if item else {}
        if (not item or source.get("page_id") != page_id or source.get("block_ref") != change["block_ref"]
                or source.get("content_version") != version or source.get("text") != change["before"]
                or item["revision"] != change["annotation_revision"]
                or item["status"] not in ("review", "resolved") or not item["suggested_text"]):
            raise HTTPException(status_code=409, detail="关联批注或正文已更新，请重新查看讨论结论后再确认")
        records[change["block_ref"]] = {key: item[key] for key in ("id", "room", "type_label", "conclusion", "revision")}
    return records


def _mark_direct_continuation_downstream(page_id: str, snap: Dict[str, Any], applied_changes: Sequence[Dict[str, Any]]) -> List[str]:
    """仅标记直接引用受影响方题或页尾锚点的后续半叶。"""
    meta = store.get_page_metadata(page_id) or {}
    book_id, page_no = meta.get('book_id'), meta.get('page_no')
    if not book_id or type(page_no) is not int:
        return []
    raw_blocks = (snap.get('page') or {}).get('blocks') or []
    blocks = sorted((Block.from_dict(b) if isinstance(b, dict) else b for b in raw_blocks
                     if (b.get('kind') if isinstance(b, dict) else b.kind) != 'small_column_evidence'),
                    key=lambda b: (b.reading_order, b.line_id, b.block_ref))
    by_ref = {b.block_ref: i for i, b in enumerate(blocks)}
    records = (snap.get('extraction') or {}).get('formula_records') or []
    anchors = {r.get('evidence', {}).get('block_ref') for r in records
               if isinstance(r, dict) and isinstance(r.get('evidence'), dict)
               and r['evidence'].get('page_id') == page_id}
    titles = {i for i in range(len(blocks)) if _extended_title(blocks, i)}
    titles.update(by_ref[ref] for ref in anchors if ref in by_ref)
    last = max(titles, default=-1)
    relevant = set()
    volume = re.compile(r'^\s*卷(?:之)?[一二三四五六七八九十百零〇\d]+')
    for change in applied_changes:
        ref = change.get('block_ref')
        if ref not in by_ref:
            continue
        pos = by_ref[ref]
        old, new = str(change.get('before') or ''), str(change.get('after') or '')
        clone = Block.from_dict(blocks[pos].to_dict())
        clone.text = new
        altered = list(blocks)
        altered[pos] = clone
        title = ref in anchors or bool(_extended_title(blocks, pos)) or bool(_extended_title(altered, pos))
        boundary = any(_CLOSURE.search(t) or volume.search(t) for t in (old, new))
        tail = last >= 0 and pos > last
        if title or boundary or tail:
            relevant.add(ref)
            # 边界归属最近的前序方题，不波及后面的独立方剂。
            owner = max((i for i in titles if i <= pos), default=-1)
            if owner >= 0 and (boundary or tail or (title and pos == last)):
                next_title = min((i for i in titles if i > owner), default=len(blocks))
                relevant.update(b.block_ref for b in blocks[owner:next_title])
    if not relevant:
        return []
    targets = []
    for page in store.list_pages(book_id):
        number = page.get('page_no')
        if page.get('book_id', book_id) != book_id or type(number) is not int or number <= page_no:
            continue
        downstream = store.get_page(page.get('page_id')) or {}
        for src in (downstream.get('extraction') or {}).get('continuation_sources') or []:
            if (isinstance(src, dict) and src.get('prior_page_id') == page_id
                    and (not src.get('prior_block_ref') or src['prior_block_ref'] in relevant)):
                targets.append(page['page_id'])
                break
    return store.mark_pages_needs_recompute(targets, reason=f'前序锚点页 {page_id} 已修订') if targets else []


@app.post("/api/pages/{page_id:path}/cross-page-shared-dose/confirm")
@_serialized_ingest
def confirm_cross_page_shared_dose(page_id: str, payload: Dict[str, Any] = Body(default={})):
    from types import SimpleNamespace
    from extract.formula_card_extraction import formula_record_from_dict, herb_record_from_dict, evidence_span_from_dict

    payload = payload or {}
    snap = store.get_page(page_id)
    if snap is None:
        raise HTTPException(status_code=404, detail='未找到该页面')
    base = payload.get('base_version')
    current = store.content_version(page_id)
    try:
        parsed = int(base) if type(base) is int or (isinstance(base, str) and base.strip().isdigit()) else None
    except (TypeError, ValueError, OverflowError):
        parsed = None
    def conflict(version):
        return JSONResponse(status_code=409, content={'detail': f'版本冲突：期望第 {base} 版，当前已是第 {version} 版，请刷新后重试',
            'code': 'version_conflict', 'current_version': version, 'expected_version': base})
    if parsed != current:
        return conflict(current)
    candidate = next ( (c for c in _cross_page_shared_dose_candidates_for(page_id, snap)
                        if c.get('candidate_id') == payload.get('candidate_id')), None)
    if candidate is None:
        raise HTTPException(status_code=404, detail='未找到有效的跨页共享剂量候选')
    extraction = dict(snap.get('extraction') or {})
    records = extraction.get('herb_records') or []
    matched = _cross_page_shared_dose_matches(candidate, records)
    selected = {id(h) for h in matched}
    herbs = [herb_record_from_dict(h) for h in records]
    updated = []
    for source, herb in zip(records, herbs):
        if id(source) not in selected:
            continue
        herb.raw_dose = herb.resolved_dose = candidate['dose']
        herb.dose_mode = 'shared'
        herb.shared_group_id = candidate['candidate_id']
        herb.dose_status = '已识别'
        herb.dose_conflict_reason = ''
        herb.dose_evidence = evidence_span_from_dict(candidate['dose_evidence'])
        herb.shared_dose_expr = candidate['shared_dose_expr']
        herb.shared_dose_evidence = evidence_span_from_dict(candidate['shared_dose_evidence'])
        updated.append(herb.herb_name)
    formulas = [formula_record_from_dict(f) for f in extraction.get('formula_records') or []]
    ocr = OCRResult.from_dict(snap['page'])
    ocr.blocks = _collation_blocks_for(page_id, snap)
    printed = (snap.get('formula_extraction') or {}).get('_printed_tables', [t.to_dict() for t in ocr.tables])
    derived, entities, triples, table = _rebuild_card_outputs(
        page_id, ocr, formulas, herbs, printed,
        (snap.get('formula_extraction') or {}).get('continuation_hints'), protected_block_refs=set(store.get_human_confirmed_block_fingerprints(page_id)))
    extraction['herb_records'] = [h.to_dict() for h in herbs]
    recovered = [SimpleNamespace(**{**c, 'herb_evidence': c.get('herb_evidence')}) for c in extraction.get('recovered_candidates') or []]
    extraction['ocr_suspects'] = _formula_card_ocr_suspects(ocr.blocks, herbs, recovered)
    extraction['applied_cross_page_shared_doses'] = list(extraction.get('applied_cross_page_shared_doses') or []) + [candidate]
    dep_snap = store.get_page_extraction_snapshot(page_id)
    target = store.get_page_metadata(candidate['target_page_id'])
    if not dep_snap or not target:
        raise HTTPException(status_code=409, detail='共享剂量依赖页面已变化，请刷新后重试')
    fields = ('page_id', 'identity_token', 'content_version', 'book_id', 'page_no')
    dependency_snapshot = extraction.get('dependency_snapshot')
    if not isinstance(dependency_snapshot, dict):
        deps = dep_snap.get('extraction_deps') or []
        preceding_deps = [d for d in deps if isinstance(d, dict) and
                          not (type(dep_snap.get('page_no')) is int and d.get('page_no') == dep_snap['page_no'] + 1)]
        if not preceding_deps:
            preceding_deps = [{k: p.get(k) for k in fields} for p in dep_snap.get('preceding_pages', [])]
        dependency_snapshot = {'version': 1, 'check_preceding_context': extraction.get('mode') == 'formula_card',
                               'max_leaves': 3, 'book_id': dep_snap.get('book_id') or '',
                               'page_no': dep_snap.get('page_no'), 'preceding': preceding_deps, 'following': []}
    else:
        dependency_snapshot = dict(dependency_snapshot)
    following = [d for d in (dependency_snapshot.get('following') or []) if d.get('page_id') != target['page_id']]
    following.append({k: target.get(k) for k in fields})
    dependency_snapshot['following'] = following
    extraction['dependency_snapshot'] = dependency_snapshot
    graph = build_graph(triples, entities)
    try:
        stat = store.save_page(ocr, entities, triples, unresolved=snap.get('unresolved') or [], formula_extraction=table,
            extraction_meta=extraction, collation={'base_version': parsed, 'changes': [], 'preserve_draft': True, 'summary': '确认跨页共享剂量', 'note': str(payload.get('note') or '')[:200]})
    except store.CollationConflict as exc:
        return conflict(exc.current)
    try:
        _refresh_books(stat.get('book_id'))
        export_graph_json(graph)
    except OSError:
        logger.warning('刷新缓存或图谱镜像失败', exc_info=True)
    if _STATE.get('page_id') == page_id:
        _STATE.update({'ocr': ocr, 'blocks': ocr.blocks, 'entities': entities, 'triples': triples,
                       'unresolved': snap.get('unresolved') or [], 'extraction': extraction, 'graph': graph,
                       'vector_index': build_index([b for b in ocr.blocks if b.kind != 'small_column_evidence'])})
    return {'ok': True, 'page_id': page_id, 'candidate_id': candidate['candidate_id'],
            'content_version': stat['collation']['content_version'], 'updated_herbs': updated,
            'stats': {'entities': len(entities), 'triples': len(triples), 'tables': len(derived.get('tables') or [])}}


@app.post("/api/pages/{page_id:path}/collation/confirm")
@_serialized_ingest
def confirm_collation(page_id: str, payload: Dict[str, Any] = Body(default={})):
    """确认并更新知识库：换 blocks → 重抽取 → 重建图谱 → 索引后台重建。

    一致性保证：
      - 只有 store.save_page 一个事务写数据；事务内校验 base_version，
        版本不符整单回滚（409），不会留下「文字换了版本没变」的混合状态；
      - blocks 先删后插、实体/三元组按内容指纹去重，同一版重复确认不会堆叠；
      - 草稿不参与：确认成功时草稿在同一事务里被清掉。
    """
    payload = payload or {}
    snap = store.get_page(page_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="未找到该页面")
    mode = _collation_mode(snap)
    page = snap.get("page") or {}
    # 版本先行：即便本地改动已经和最新正文一致（无可提交改动），
    # 落后版本也应当收到 409 —— 让用户知道别人先确认过，而不是误以为没有改动。
    base_version = int(payload.get("base_version") or 0)
    expected_draft = payload.get("expected_draft_version")
    if expected_draft is not None and (type(expected_draft) is not int or expected_draft < 0):
        raise HTTPException(status_code=400, detail="草稿版本无效")
    current_version = store.content_version(page_id)
    if base_version and base_version != current_version:
        return JSONResponse(status_code=409, content={
            "detail": f"版本冲突：期望第 {base_version} 版，当前已是第 {current_version} 版；"
                      "请刷新后把改动重新应用到最新版本",
            "code": "version_conflict",
            "current_version": current_version, "expected_version": base_version})
    base_version = base_version or current_version
    blocks = _collation_blocks_for(page_id, snap)
    try:
        changes = _parse_collation_edits(snap, payload, blocks)
    except collate_mod.CollationInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not changes:
        raise HTTPException(status_code=400, detail="没有需要确认的修改：先改动文本再确认")
    annotation_records = _collation_annotation_records(page_id, base_version, changes)
    ocr = OCRResult.from_dict(page)
    ocr.blocks, applied = collate_mod.apply_changes(blocks, changes)
    column_collation.record_columns(ocr, changes, applied)
    for change in applied:
        if change["block_ref"] in annotation_records:
            change["annotation"] = annotation_records[change["block_ref"]]
    entities, triples, unresolved = (snap.get(key) or [] for key in ("entities", "triples", "unresolved"))
    tables = _tables_payload(page, [b.to_dict() for b in blocks], snap.get("formula_extraction"))
    affected = collate_mod.affected_structure(applied, entities, triples, unresolved, tables.get("tables") or [])
    vector_index = build_index([b for b in ocr.blocks if b.kind != "small_column_evidence"])
    summary = collate_mod.summarize_changes(applied)
    try:
        stat = store.save_collation_text(page_id, ocr, collation={
            "base_version": base_version, "expected_draft_version": expected_draft, "changes": applied,
            "summary": summary, "note": str(payload.get("note") or "")[:200]})
    except store.CollationConflict as exc:
        return JSONResponse(status_code=409, content={
            "detail": f"{exc}；请刷新页面后把改动重新应用到最新版本",
            "code": "version_conflict",
            "current_version": exc.current, "expected_version": exc.expected})
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("校勘确认写库失败：%s", type(exc).__name__)
        raise HTTPException(status_code=500,
                            detail=f"确认失败（{type(exc).__name__}），本页数据未改动，可重试")
    meta = stat.get("collation") or {}
    try:
        marked_downstream = _mark_direct_continuation_downstream(page_id, snap, applied)
    except Exception:
        marked_downstream = []
        logger.warning("校勘已保存，下游续接页面标记失败", exc_info=True)
    try:
        _refresh_books(stat.get("book_id"))
    except Exception:
        logger.warning("校勘已保存，书籍缓存将在下次读取时刷新", exc_info=True)
    index_state = {"rebuilding": False, "note": ""}
    try:
        kick_rebuild(force=True)
        index_state = {"rebuilding": True,
                       "note": "语义索引已在后台用校勘后文本重建，完成后全库检索即用新文本"}
    except Exception:
        logger.warning("语义索引重建未启动，检索仍用旧索引，可调用 /api/rag/rebuild 手动重建")
        index_state = {"rebuilding": False,
                       "note": "语义索引重建未启动；可调用 POST /api/rag/rebuild 手动重建"}
    if _STATE.get("page_id") == page_id:
        _STATE.update(ocr=ocr, blocks=ocr.blocks, vector_index=vector_index)
    return {"ok": True, "page_id": page_id, **_state_fields(store.get_page(page_id) or stat),
            "revision_no": meta.get("revision_no"), "confirmed_at": meta.get("confirmed_at"),
            "summary": summary, "changes": applied, "affected": affected, "diff": None,
            "marked_downstream_pages": marked_downstream,
            "stats": {"blocks": stat.get("blocks"), "entities": len(entities), "triples": len(triples), "unresolved": len(unresolved)},
            "structure": {"entities": len(entities), "triples": len(triples), "unresolved": len(unresolved), "tables": len(tables.get("tables") or [])},
            "extraction_mode": mode, "index": index_state,
            "note": "确认仅保存正文，方剂表与图谱按需重新生成。"}


# Register the catch-all DELETE after the more specific collation draft route.
app.delete("/api/pages/{page_id:path}")(delete_page)


# ------------------------------------------------------------------
# ③ 图谱
# ------------------------------------------------------------------

@app.get("/api/pages/{page_id:path}/graph")
def get_page_graph(page_id: str):
    """按入库页返回带原图出处的图谱，与整书、全库使用同一聚合逻辑。"""
    snapshot = store.read_knowledge_snapshot(page_id=page_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="未找到该页面")
    page = snapshot["pages"][0]["page"]
    return {**aggregate_graph(snapshot), "page_id": page_id, "book_id": page["book_id"],
            "page_no": page["page_no"], "scope": "page", **_state_fields(page),
            **({"note": "本页尚未生成方剂表与图谱"} if page.get("extracted_content_version") is None else {})}


@app.get("/api/graph")
def get_graph(page_id: Optional[str] = None, book_id: Optional[str] = None,
              scope: Optional[str] = None):
    """按页、书或全库返回图谱；无参沿用当前展示图。"""
    selected = [value for value in (page_id, book_id, scope) if value is not None]
    if len(selected) > 1 or any(not value.strip() for value in selected):
        raise HTTPException(status_code=400, detail="图谱范围参数必须非空且互斥")
    if scope is not None and scope != "all":
        raise HTTPException(status_code=400, detail="未知图谱范围")
    if book_id is not None:
        knowledge = _knowledge(book_id)
        return {**knowledge["graph"], "book": knowledge["book"],
                "book_id": book_id, "knowledge_revision": knowledge["knowledge_revision"]}
    if scope == "all":
        graph = aggregate_graph(store.read_knowledge_snapshot())
        return {**graph, "scope": "all"}
    if page_id:
        snap = store.get_page(page_id)
        if snap is None:
            return empty_payload(f"页面 {page_id} 暂无图谱数据")
        entities, triples = _snapshot_objects(page_id)
        if not entities and not triples:
            note = "本页尚未生成方剂表与图谱" if snap.get("extracted_content_version") is None else "本页暂无图谱数据"
            return {**empty_payload(note), "page_id": page_id, **_state_fields(snap)}
        graph = build_graph(triples, entities)
        is_demo = bool(snap.get("is_demo", True))
        payload = to_vis_payload(graph, badge=CONFIG.demo_badge if is_demo else real_badge())
        payload.update({"page_id": page_id, "is_demo": is_demo, **_state_fields(snap)})
        return payload

    graph = _current_graph()
    if graph is None:
        return empty_payload("暂无图谱数据，请先在步骤一上传古籍页或加载示例")
    flags = _flags_for(_STATE["ocr"]) if _STATE["ocr"] else demo_flags()
    payload = to_vis_payload(graph, badge=flags["badge"])
    payload["page_id"] = _STATE["page_id"]
    payload["is_demo"] = bool(flags["is_demo"])
    if _STATE.get("page_id"):
        payload.update(_state_fields(store.get_page(_STATE["page_id"]) or {}))
    return payload


# ------------------------------------------------------------------
# ④ 可溯源问答
# ------------------------------------------------------------------

def _book_qa(question, snapshot, page_id, mode, history, *, original_question="", language=None, exact_search=False):
    """用同一书籍快照逐页核验图谱，并限制原文和向量候选。"""
    pages = [entry for entry in snapshot["pages"]
             if not page_id or entry["page"]["page_id"] == page_id]
    if any((c.status if isinstance(c, BookCuration) else c.get("status")
            if isinstance(c, dict) else None) == "active"
           for c in snapshot.get("curations", [])):
        knowledge = book_knowledge.build_book_knowledge(snapshot)
        curated_answer = book_curated_answer(question, knowledge, pages)
        if curated_answer and not curated_answer.refused and curated_answer.objects:
            return curated_answer
    ids = {entry["page"]["page_id"] for entry in pages}
    blocks = [block for entry in pages for block in entry["blocks"]]
    if not language and not exact_search and ids:
        det_ans = qa_corpus.try_deterministic_answer(
            question,
            scope="page" if page_id else "book",
            allowed_page_ids=ids,
            blocks_by_page={entry["page"]["page_id"]: entry["blocks"] for entry in pages},
            is_demo=all(entry["page"]["is_demo"] for entry in pages),
        )
        if det_ans is not None:
            return det_ans
    graph_results = []
    for entry in pages:
        page = entry["page"]
        result = graph_qa_answer(question, entry["blocks"], entry["triples"],
                                 entities=entry["entities"], page_id=page["page_id"],
                                 is_demo=page["is_demo"], page_exists=True)
        if result and result.objects and not result.refused:
            graph_results.append(result)
    graph_ans = None
    if graph_results:
        graph_ans = Answer(
            text="\n\n".join(re.sub(r"(?m)^\[\d+\] ", "", result.text) for result in graph_results),
            evidences=[ev for result in graph_results for ev in result.evidences],
            objects=[obj for result in graph_results for obj in result.objects],
            trace=[line for result in graph_results for line in result.trace],
            backend="graph", is_demo=all(entry["page"]["is_demo"] for entry in pages))
    answer = graph_ans
    if CONFIG.rag.enabled and blocks:
        rag = rag_answer(question, history=history if isinstance(history, list) else None,
                         page_id=page_id, scope="page" if page_id else "book", mode=mode,
                         is_demo=all(entry["page"]["is_demo"] for entry in pages),
                         allowed_page_ids=ids,
                         snapshot_blocks={entry["page"]["page_id"]: entry["blocks"] for entry in pages},
                         original_question=original_question, language=language, exact_search=exact_search,
                         page_labels={entry["page"]["page_id"]: (snapshot["book"].title, entry["page"]["page_no"])
                                      for entry in pages})
        if not rag.refused and (rag.sources or rag.evidences):
            if graph_ans:
                rag.objects = graph_ans.objects
                rag.trace.append("已附带逐页核验的图谱关系")
            answer = rag
    if answer is None:
        # 每页单独检索，避免历史数据中不同页复用 block_ref 时相互覆盖。
        evidence, trace = [], []
        for entry in pages:
            found, page_trace = retrieve_with_trace(
                question, entry["blocks"], is_demo=entry["page"]["is_demo"])
            evidence.extend(found)
            trace.extend(page_trace)
        evidence.sort(key=lambda ev: -ev.score)
        evidence = evidence[:max(0, CONFIG.qa.max_evidence)]
        answer = generate_answer(question, evidence, blocks, trace_extra=trace,
                                 is_demo=all(entry["page"]["is_demo"] for entry in pages) if pages else False)
    return answer


def _decorate_book_qa(result, snapshot, book_id):
    book = snapshot["book"]
    title = book.title
    pages = {item["page"]["page_id"]: item["page"] for item in snapshot["pages"]}
    def decorate(item):
        page = pages.get(item.get("page_id"))
        if page:
            item.update(book_id=book_id, book=title, page_no=page["page_no"],
                        label=f"《{title}》 · 第 {page['page_no']} 页")
    for key in ("sources", "evidences", "objects"):
        for item in result.get(key, []):
            decorate(item)
    return result


@app.post("/api/qa")
def ask(payload: Dict[str, Any] = Body(default={})):
    """在指定范围内优先检索语义索引，再以图谱或关键词证据补检；直接对话跳过检索。

    标准与专家模式把检索到的原文交给本机模型解释。全库无原文时，
    允许按配置补充通识。单页查询、指定出处查询和诊疗类请求遵守各自的回答边界。
    """
    payload = payload or {}
    if semantic_routes.approved_only(payload):
        return semantic_routes.approved_qa(payload)
    original_question = str(payload.get("question") or payload.get("q") or "").strip()
    question = original_question
    requested_language = str(payload.get("answer_language") or "").strip().lower()
    language = qa_translation.LANGUAGES.get(requested_language)
    mode = str(payload.get("mode") or "standard").strip().lower()
    if mode not in ("fast", "standard", "expert"):
        mode = "standard"
    t_start = time.time()
    book_id = payload.get("book_id")
    snapshot = None
    requested_scope = str(payload.get("scope") or "").strip().lower()
    direct_chat = requested_scope == "chat"
    search_override = ""
    if "search_override" in payload:
        value = payload["search_override"]
        if not language or direct_chat or not original_question:
            raise HTTPException(400, "只有外语古籍检索支持修改中文检索词。")
        if not isinstance(value, str) or not qa_translation.is_chinese_search(value.strip()):
            raise HTTPException(400, "请输入含汉字、最多 1200 个字符的中文检索词。")
        search_override = value.strip()
    history = payload.get("history")
    if not isinstance(history, list):
        history = None
    library_scope = "book_id" not in payload and requested_scope == "library"
    if not direct_chat and "book_id" in payload:
        if not isinstance(book_id, str) or not book_id.strip() or book_id == "__unassigned__":
            raise HTTPException(status_code=400, detail="书籍 ID 无效")
        snapshot = store.read_knowledge_snapshot(book_id)
        if not snapshot or not snapshot.get("book"):
            raise HTTPException(status_code=404, detail="书籍不存在")
        page_id = payload.get("page_id")
        if page_id is not None and (not isinstance(page_id, str) or not page_id.strip()):
            raise HTTPException(status_code=400, detail="页面 ID 无效")
        if page_id is not None and page_id not in {x["page"]["page_id"] for x in snapshot["pages"]}:
            raise HTTPException(status_code=400, detail="指定页面不属于该书或不存在")
    else:
        page_id = None if library_scope or direct_chat else (payload.get("page_id") or _STATE["page_id"])
    if direct_chat:
        flags = {"is_demo": False, "badge": "直接与 AI 对话"}
    elif snapshot is not None:
        selected = [item["page"] for item in snapshot["pages"] if not page_id or item["page"]["page_id"] == page_id]
        demo = bool(selected) and all(page["is_demo"] for page in selected)
        flags = {"is_demo": demo, "badge": CONFIG.demo_badge if demo else real_badge()}
    elif library_scope:
        flags = {"is_demo": False, "badge": "全库检索"}
    elif page_id and page_id != _STATE["page_id"]:
        snap = store.get_page(page_id) or {}
        flags = {"is_demo": bool(snap.get("is_demo", True)),
                 "badge": CONFIG.demo_badge if snap.get("is_demo", True) else real_badge()}
    else:
        flags = _flags_for(_STATE["ocr"]) if _STATE["ocr"] else demo_flags()
    translated_question = question
    if language and question:
        if len(question) > 900:
            raise HTTPException(400, f"{language.name}问题请控制在 900 个字符以内。")
        translated_question = qa_translation.translate_question(original_question, history, language)
        if not translated_question:
            raise HTTPException(503, f"暂时无法将{language.name}问题转成中文检索词。请重试，或直接使用中文提问。")
    question = search_override or translated_question
    generation_question = (original_question + "\n（按用户校正后的中文检索词理解："
                           + search_override + "）" if search_override else original_question)
    if not question:
        ans = Answer(
            text="问题为空，原文未检索到依据。" + DISCLAIMER,
            refused=True, refuse_reason="原文未检索到依据",
            disclaimer=DISCLAIMER, trace=["空问题直接拒答"],
            backend="stub", is_demo=flags["is_demo"],
        )
    elif is_out_of_scope(question) or (search_override and is_out_of_scope(translated_question)):
        # 输出边界优先于一切检索：个人诊疗 / 剂量 / 疗效一律拒答
        note = out_of_scope_note()
        ans = Answer(
            text=wrap(note, "refusal"), evidences=[], refused=True, refuse_reason=note,
            disclaimer=DISCLAIMER,
            trace=["命中越界规则（个人诊疗 / 疗效 / 用药剂量）→ 拒答，未进入检索与生成"],
            backend="boundary", is_demo=flags["is_demo"],
        )
    elif re.fullmatch(r"(?:你是谁|你是什么(?:助手|模型|AI)|你是做什么的|你能做什么|你有什么功能)(?:[？?。！! ]*)", question, re.I):
        ans = Answer(
            text="我是古籍问答助手。我可以检索已入库的古籍，解释原文里的术语和方药记载，并提供可点开的书页和行号。",
            evidences=[], refused=False, refuse_reason="", disclaimer=DISCLAIMER,
            trace=["助手身份说明"], backend="about", is_demo=flags["is_demo"],
        )
    elif direct_chat:
        if not llm_client.llm_available():
            raise HTTPException(503, "请先启用大模型，再使用直接对话。")
        messages = qa_prompt.build_direct_messages(question, history)
        if language:
            messages[0]["content"] = messages[0]["content"].replace(
                "用自然、清楚的现代汉语", f"请只用自然、清楚的{language.name}")
            messages[-1]["content"] = original_question
        reply = llm_client.chat_messages(messages, temperature=0.3, max_tokens=900)
        if not reply:
            raise HTTPException(503, "大模型暂未返回回复，请稍后重试。")
        model_label = "云端模型" if (CONFIG.llm.backend or "").lower() == "cloud" else "本机模型"
        ans = Answer(
            text=(reply + "\n\n" + language.disclaimer + " " + language.direct_notice
                  if language and qa_translation.is_localized(reply, language) else wrap(reply, "direct_chat")),
            evidences=[], refused=False, refuse_reason="",
            disclaimer=DISCLAIMER, trace=[f"直接调用{model_label}，未检索古籍库"],
            backend="direct-chat", is_demo=False, sources=[],
            retrieval={"mode": "direct-chat", "scope": "chat", "has_evidence": False,
                       "allow_web_supplement": False},
        )
    elif snapshot is not None:
        ans = _book_qa(question, snapshot, page_id, mode, history,
                       original_question=generation_question, language=language, exact_search=bool(search_override))
    else:
        det_scope = "library" if library_scope or not page_id else "page"
        det_pages = None if det_scope == "library" else ({page_id} if page_id else None)
        det_ans = None if (language or search_override) else qa_corpus.try_deterministic_answer(
            question, scope=det_scope, allowed_page_ids=det_pages, is_demo=flags["is_demo"],
        )
        if det_ans is not None:
            ans = det_ans
        else:
            if library_scope:
                blocks = _library_blocks()
            else:
                blocks = _blocks_for(page_id)
            graph_ans = None
            if detect_intent(question)[0]:
                entities, triples = (_library_objects() if library_scope
                                     else _objects_for(page_id, blocks, is_demo=flags["is_demo"]))
                graph_ans = graph_qa_answer(
                    question, blocks, triples, entities=entities, page_id=page_id or "",
                    is_demo=flags["is_demo"],
                    page_exists=bool(page_id) and store.get_page(page_id) is not None,
                    other_page_hits=_cross_page_hits(page_id, question) if page_id else 0,
                )
            ans = graph_ans

            if CONFIG.rag.enabled and (not page_id or bool(blocks)):
                scope = "library" if library_scope or not page_id else "page"
                ans = rag_answer(question, history=history, page_id=page_id, scope=scope,
                                 is_demo=flags["is_demo"], mode=mode, blocks=blocks,
                                 original_question=generation_question, language=language, exact_search=bool(search_override),
                                 graph_evidences=graph_ans.evidences if graph_ans and not graph_ans.refused else None)
                if not ans.refused and ans.evidences and graph_ans and graph_ans.objects:
                    ans.objects = list(graph_ans.objects)
                    ans.trace.append("已附带图谱关系结构化结果")

            if ans is None:
                index = _STATE["vector_index"] if page_id and page_id == _STATE["page_id"] else None
                ans = qa_answer(question, blocks, vector_index=index, is_demo=flags["is_demo"], use_llm=mode != "fast")
    localized = language and qa_translation.translate_answer(ans, language)
    try:
        store.log_qa(original_question, ans)
    except Exception:
        pass
    version = store.content_version(page_id) if page_id else 0
    result = {**ans.to_dict(), **page_banner(), "page_id": page_id,
              "scope": "chat" if direct_chat else ("page" if page_id else ("book" if snapshot is not None else "library")),
              "page_content_version": version,
              "page_content_note": ("该页文本已经人工校勘（第 %d 版），出处为校勘后文本；"
                                    "更早的问答记录仍指向当时的文本版本" % version)
              if page_id and version > 1 and store.has_confirmed_collation(page_id) else "",
              "badge": flags["badge"], "is_demo": flags["is_demo"],
              "qa_mode": "chat" if direct_chat else mode, "elapsed": round(time.time() - t_start, 2)}
    if not direct_chat and ans.backend not in ("boundary", "about") and original_question:
        grounding = ans.retrieval.get("grounding_status")
        if not grounding:
            if ans.sources or ans.evidences:
                grounding = "cited"
            elif ans.retrieval.get("answered_without_evidence") or (
                ans.refused and re.search(r"未检索到|未找到|缺乏.*依据", ans.refuse_reason)
            ):
                grounding = "none"
        if grounding:
            result["grounding_status"] = grounding
        evidence_status = ans.retrieval.get("evidence_status")
        if not evidence_status:
            evidence_status = ("sufficient" if grounding == "cited" else
                               "partial" if grounding == "related" else "insufficient")
        result["evidence_status"] = evidence_status
        allow_web = ans.retrieval.get("allow_web_supplement")
        if allow_web is None:
            allow_web = qa_corpus.should_allow_web_supplement(
                question, ans.backend, result["scope"],
                deterministic=bool(ans.retrieval.get("deterministic")),
            )
        result["allow_web_supplement"] = bool(allow_web)
        if grounding in ("related", "none") and result["scope"] in ("page", "book"):
            result["broader_scopes"] = [{"scope": "library"}]
            if page_id:
                metadata = store.get_page_metadata(page_id) or {}
                parent_book = book_id if snapshot is not None else metadata.get("book_id")
                if parent_book and parent_book != "__unassigned__":
                    result["broader_scopes"].insert(0, {"scope": "book", "book_id": parent_book})
    else:
        result["allow_web_supplement"] = False
    if language:
        result.update(answer_language=requested_language if localized else "zh",
                      requested_answer_language=requested_language,
                      search_question=ans.retrieval.get("search_query") or question)
        if localized:
            result["disclaimer"] = ans.disclaimer
        else:
            result["translation_notice"] = language.translation_notice
    if snapshot is not None:
        result["book_id"] = book_id
        _decorate_book_qa(result, snapshot, book_id)
    return result


@app.post("/api/qa/web-supplement")
def qa_web_supplement(payload: Dict[str, Any] = Body(default={})):
    """异步外部权威古籍检索补充（Web RAG），与本库已识别知识库严格物理隔离。"""
    payload = payload or {}
    if semantic_routes.approved_only(payload):
        raise HTTPException(400, "已审核知识模式不允许联网补充。")
    question = str(payload.get("question") or payload.get("q") or "").strip()
    search_query = str(payload.get("search_query") or "").strip()
    local_status = str(payload.get("local_status") or "").strip().lower()
    force_refresh = bool(payload.get("force_refresh", False))
    return qa_web_rag.web_supplement_answer(
        question,
        search_query=search_query,
        local_status=local_status,
        force_refresh=force_refresh,
    )


# ------------------------------------------------------------------
# 语音输入（本机离线识别）—— 新增路由，只调用 app/asr_voice.py
# 浏览器原生识别连不上外网时，前端自动降级到这两条接口；识别结果只填进
# 输入框，由用户自己改错别字后再发送，不直接替用户提问。
# ------------------------------------------------------------------

@app.get("/api/asr/status")
def api_asr_status():
    """语音通道自检：模型是否就位、依赖是否装好、可选语言档位。"""
    from app import asr_voice
    info = asr_voice.info()
    # 页面一打开就后台预热模型，用户真按麦克风时不用再等那几秒
    if info["ready"] and not info["loaded"]:
        threading.Thread(target=asr_voice.warm_up, daemon=True).start()
    return info


@app.post("/api/asr")
async def api_asr(file: UploadFile = File(...), lang: str = Form("zh")):
    """录音（webm / m4a / wav …）→ 文字。

    lang 使用 app/asr_voice.LANGS 定义的语种代码。
    """
    from app import asr_voice
    info = asr_voice.info()
    if not info["ready"]:
        raise HTTPException(status_code=503,
                            detail="本机语音识别未就绪：" + (info["error"] or "模型或依赖缺失"))
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="没有收到音频数据")
    if len(data) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="录音过大（上限 25MB）")
    try:
        r = asr_voice.transcribe_bytes(data, file.filename or "voice.webm", lang)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail="识别失败：%s" % e)
    if not r.get("text"):
        raise HTTPException(status_code=422, detail="没听清，再说一次")
    return r


# ------------------------------------------------------------------
# 聊天室（新增路由，只调用 app/chat_room.py；纯内存，不进数据库）
# 目的：让「游客 + 五位编码」这套前端身份能真的跨设备说话。
# 边界：公开一条消息流，重启即清空；删掉本段与 app/chat_room.py 即回退。
# ------------------------------------------------------------------

@app.get("/api/chat/messages")
def api_chat_messages(room: str = "", since: int = 0, id: str = ""):
    """取某间聊天室里 since 之后的新消息与在室列表（前端每 2.5 秒拉一次）。

    room：聊天室 id（官方如 o-fangji，游客自建如 r7k2m）。
    id：当前游客编码。带上就等于登记在场，所以「在室」是真实心跳，
    不是「发过言的人」。
    """
    from app import chat_room
    try:
        return chat_room.snapshot(room, since, id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/api/chat/send")
def api_chat_send(payload: Dict[str, Any] = Body(default={})):
    """发一条消息。

    payload: {"room": "o-fangji", "id": "88129", "text": "..."}
    昵称由服务端按 id 生成（游客88129），前端不传名字，避免伪造。
    """
    from app import chat_room
    payload = payload or {}
    try:
        msg = chat_room.post(str(payload.get("room") or ""),
                             str(payload.get("id") or ""),
                             str(payload.get("text") or ""),
                             reply=payload.get("reply"))
    except chat_room.SlowDown as e:
        raise HTTPException(status_code=429,
                            detail="说得太快了，歇 %.1f 秒再发" % e.wait)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True, "seq": msg["seq"], "message": msg}


@app.post("/api/chat/annotations")
@_serialized_ingest
def api_chat_create_annotation(payload: Dict[str, Any] = Body(default={})):
    """以数据库中的正文和原图坐标创建聊天室批注。"""
    from app import chat_room
    payload = payload or {}
    page_id = str(payload.get("page_id") or "")
    block_ref = str(payload.get("block_ref") or "")
    version = payload.get("content_version")
    snap = store.get_page(page_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="未找到该古籍页")
    if type(version) is not int or version != store.content_version(page_id):
        raise HTTPException(status_code=409, detail="古籍正文版本已更新，请重新载入后发起讨论")
    block = next((b for b in _collation_blocks_for(page_id, snap)
                  if (b.block_ref or b.line_id) == block_ref and b.kind != "small_column_evidence"), None)
    if block is None:
        raise HTTPException(status_code=400, detail="未找到对应的正文块")
    text = block.text or ""
    selected = str(payload.get("selected_text") or "").strip()
    if selected and (len(selected) > 120 or selected not in text):
        raise HTTPException(status_code=400, detail="请选择已入库正文中的字词（最多 120 字）")
    page = snap.get("page") or {}
    image = _page_image_payload(page)
    source = {**_collation_labels(page_id), "page_id": page_id, "block_ref": block_ref,
              "line_id": block.line_id, "content_version": version, "text": text, "selected_text": selected,
              "bbox": _reference_bbox(block, image["width"], image["height"])}
    try:
        return chat_room.create_annotation(str(payload.get("room") or "").strip(),
                                           str(payload.get("id") or ""),
                                           str(payload.get("type") or ""),
                                           str(payload.get("question") or ""), source)
    except chat_room.SlowDown as exc:
        raise HTTPException(status_code=429, detail=f"请等 {exc.wait:.1f} 秒再发") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/chat/annotations/{annotation_id}")
def api_chat_annotation(annotation_id: str, id: str = ""):
    from app import chat_room
    item = chat_room.get_annotation(annotation_id, id)
    if item is None:
        raise HTTPException(status_code=404, detail="未找到关联批注")
    return item


@app.put("/api/chat/annotations/{annotation_id}")
def api_chat_update_annotation(annotation_id: str, payload: Dict[str, Any] = Body(default={})):
    from app import chat_room
    payload = payload or {}
    revision = payload.get("revision")
    suggested = payload.get("suggested_text", "")
    conclusion = payload.get("conclusion", "")
    if (type(revision) is not int or not isinstance(suggested, str) or not isinstance(conclusion, str)
            or len(suggested) > collate_mod.MAX_BLOCK_TEXT):
        raise HTTPException(status_code=400, detail="批注版本或修订建议无效")
    try:
        return chat_room.update_annotation(annotation_id, str(payload.get("id") or "").strip(), revision,
                                           str(payload.get("status") or ""), conclusion, suggested)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到关联批注") from exc
    except chat_room.AnnotationConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except chat_room.SlowDown as exc:
        raise HTTPException(status_code=429, detail=f"请等 {exc.wait:.1f} 秒再发") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/chat/ask")
def api_chat_ask(payload: Dict[str, Any] = Body(default={})):
    """在聊天室里向古籍知识库提问：跑一遍问答链路，把结果作为一条消息落进房间。

    payload: {"room": "o-fangji", "id": "88129", "question": "..."}
    - 走的是 /api/qa 同一条链路（全库检索，不走页内），所以出处仍是 书/页/行；
    - 提问按人限速（12 秒一条、五分钟三条），因为一次 RAG 要跑本机模型；
    - 问答结果是对整间房可见的一条消息（kind=qa），不是私聊。
    """
    from app import chat_room
    payload = payload or {}
    room = str(payload.get("room") or "")
    gid = str(payload.get("id") or "")
    q = str(payload.get("question") or "").strip()
    mode = str(payload.get("mode") or "standard").strip().lower()
    if mode not in ("fast", "standard", "expert"):
        mode = "standard"
    if not q:
        raise HTTPException(status_code=400, detail="先写一句要问的")
    if len(q) > chat_room.MAX_ASK:
        raise HTTPException(status_code=400,
                            detail="问题太长（%d 字以内）" % chat_room.MAX_ASK)
    try:
        chat_room.room_meta(room)
        chat_room.reserve_ask(gid)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    try:
        ans = ask({"question": q, "scope": "library", "mode": mode})
    except Exception as e:                       # 模型没起来 / 索引坏了，别把房间弄挂
        raise HTTPException(status_code=503, detail="问答暂时不可用：%s" % e)
    cites = []
    for s in (ans.get("sources") or []):
        if len(cites) >= 4:
            break
        cites.append({"book": s.get("book") or "",
                      "page_id": s.get("page_id") or "",
                      "line": s.get("line_span") or s.get("line_id") or "",
                      "quote": s.get("quote") or ""})
    text = str(ans.get("text") or "").strip() or "这次没有取到答案。"
    try:
        msg = chat_room.post_bot(room, q, text, cites=cites,
                                 refused=bool(ans.get("refused")), by=gid,
                                 backend=str(ans.get("backend") or ""))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True, "message": msg, "refused": bool(ans.get("refused")),
            "backend": ans.get("backend") or "", "cites": len(cites),
            "mode": mode,
            "self_check": (ans.get("retrieval") or {}).get("self_check") or {},
            "elapsed": ans.get("elapsed")}


@app.post("/api/chat/invite")
def api_chat_invite(payload: Dict[str, Any] = Body(default={})):
    """按编号邀请某位游客。

    payload: {"from": "88129", "to": "47217", "room": "o-fangji"}
    只进内存队列，对方拉消息时取走；对方不在线也不会丢（十分钟内有效）。
    """
    from app import chat_room
    payload = payload or {}
    try:
        inv = chat_room.invite(str(payload.get("from") or ""),
                               str(payload.get("to") or ""),
                               str(payload.get("room") or ""))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True, "invite": inv, "to_name": inv["to_name"]}


@app.post("/api/chat/invite/respond")
def api_chat_invite_respond(payload: Dict[str, Any] = Body(default={})):
    """被邀请人处理邀请。payload: {"id": "i3", "me": "93074", "action": "accept"}

    action 取 accept / decline / ignore，结果转给邀请人。
    """
    from app import chat_room
    payload = payload or {}
    try:
        res = chat_room.respond(str(payload.get("id") or ""),
                                str(payload.get("me") or ""),
                                str(payload.get("action") or ""))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True, "result": res}


@app.get("/api/rooms")
def api_rooms(id: str = ""):
    """聊天室列表：官方（固定 4 间）+ 游客自建（按创建时间倒序）。

    带上 id 就一并算出每间的未读数与我的角色（左侧列表的红点用）。
    """
    from app import chat_room
    return chat_room.list_rooms(id)


@app.post("/api/rooms")
def api_rooms_create(payload: Dict[str, Any] = Body(default={})):
    """游客开一间。payload: {"name": "...", "desc": "...", "owner": "88129"}"""
    from app import chat_room
    payload = payload or {}
    try:
        room = chat_room.create_room(str(payload.get("name") or ""),
                                     str(payload.get("desc") or ""),
                                     str(payload.get("owner") or ""))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True, "room": room}


@app.delete("/api/rooms")
def api_rooms_delete(id: str = "", owner: str = ""):
    """创建者删掉自己的聊天室。"""
    from app import chat_room
    try:
        return chat_room.delete_room(id, owner)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/room")
def api_room(id: str = ""):
    """单间信息（房间页标题、类型、简介）。"""
    from app import chat_room
    try:
        return chat_room.room_meta(id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/chat/inbox")
def api_chat_inbox(id: str = ""):
    """收件箱：只取发给我的邀请与处理结果（列表页也会轮询这个）。"""
    from app import chat_room
    try:
        return chat_room.inbox(id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/chat/invites")
def api_chat_invites(me: str = ""):
    """我发出的邀请及当前状态（对话框里的记录）。"""
    from app import chat_room
    try:
        rows = chat_room.sent(me)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"invites": rows}


@app.get("/api/chat/notice")
def api_chat_notice(room: str = "", id: str = ""):
    """看房间公告。id 只用来判断「我能不能改这一条」。"""
    from app import chat_room
    try:
        n = chat_room.notice(room)
        n["can_manage"] = chat_room.can_manage(room, id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return n


@app.post("/api/chat/notice")
def api_chat_set_notice(payload: Dict[str, Any] = Body(default={})):
    """设置 / 撤下公告（官方房任何人都能改，游客房只有房主）。"""
    from app import chat_room
    payload = payload or {}
    try:
        n = chat_room.set_notice(str(payload.get("room") or ""),
                                 str(payload.get("id") or ""),
                                 str(payload.get("text") or ""))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True, **n}


@app.get("/api/chat/files")
def api_chat_files(room: str = ""):
    """房间文件清单。"""
    from app import chat_room
    try:
        return chat_room.list_files(room)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/api/chat/files")
async def api_chat_upload(room: str = Form(""), id: str = Form(""),
                          file: UploadFile = File(...)):
    """上传一个文件到房间（≤5 MB，单间 12 个）。"""
    from app import chat_room
    try:
        data = await file.read(chat_room.MAX_FILE_BYTES + 1)
        row = chat_room.save_file(room, id, file.filename or "", data)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail="存文件失败：%s" % e)
    return {"ok": True, "file": row}


@app.get("/api/chat/files/{fid}")
def api_chat_download(fid: str, room: str = "", inline: int = 0):
    """房间文件：默认按原始文件名另存；inline=1 就在浏览器里直接看。

    图片 / PDF / 纯文本走 inline，其余类型仍按下载给（避免浏览器乱解释可执行文件）。
    """
    from app import chat_room
    try:
        info = chat_room.file_path(room, fid)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    path = str(info["path"])
    name = str(info["name"])
    suffix = Path(name).suffix.lower()
    preview_types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                     ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp",
                     ".pdf": "application/pdf"}
    if suffix in {".txt", ".md", ".csv", ".tsv", ".json", ".xml", ".log"}:
        media_type = "text/plain; charset=utf-8"
    else:
        media_type = preview_types.get(suffix)
    headers = {"X-Content-Type-Options": "nosniff"}
    if inline and media_type:
        return FileResponse(path, filename=name, media_type=media_type,
                            content_disposition_type="inline", headers=headers)
    return FileResponse(path, filename=name, media_type="application/octet-stream", headers=headers)


@app.post("/api/chat/role")
def api_chat_role(payload: Dict[str, Any] = Body(default={})):
    """房主任命 / 撤销管理员。payload: {"room", "id", "target", "role": "admin|member"}"""
    from app import chat_room
    payload = payload or {}
    try:
        return chat_room.set_role(str(payload.get("room") or ""),
                                  str(payload.get("id") or ""),
                                  str(payload.get("target") or ""),
                                  str(payload.get("role") or ""))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/chat/mute")
def api_chat_mute(payload: Dict[str, Any] = Body(default={})):
    """禁言 N 分钟（0 = 解除）。payload: {"room", "id", "target", "minutes": 10}"""
    from app import chat_room
    payload = payload or {}
    try:
        return chat_room.mute(str(payload.get("room") or ""),
                              str(payload.get("id") or ""),
                              str(payload.get("target") or ""),
                              payload.get("minutes", 10))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/chat/kick")
def api_chat_kick(payload: Dict[str, Any] = Body(default={})):
    """把一个人移出这一间。payload: {"room", "id", "target"}"""
    from app import chat_room
    payload = payload or {}
    try:
        return chat_room.kick(str(payload.get("room") or ""),
                              str(payload.get("id") or ""),
                              str(payload.get("target") or ""))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/chat/roles")
def api_chat_roles(room: str = ""):
    """这一间的角色 / 禁言 / 移出名单（界面画标签与按钮用）。"""
    from app import chat_room
    try:
        return chat_room.roles_of(room)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/chat/export")
def api_chat_export(room: str = "", id: str = ""):
    """把整间房导成一份 Markdown（附件下载）。"""
    from app import chat_room
    try:
        info = chat_room.export_markdown(room, id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    body = info["text"].encode("utf-8")
    return Response(content=body,
                    media_type="text/markdown; charset=utf-8",
                    headers={"Content-Disposition":
                             "attachment; filename*=utf-8''%s" % quote(info["filename"]),
                             "Content-Length": str(len(body))})


@app.get("/api/chat/search")
def api_chat_search(room: str = "", q: str = "", limit: int = 40):
    """在房间消息里搜字（含问答的问句）。"""
    from app import chat_room
    try:
        return chat_room.search(room, q, limit)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/chat/invites/sent")
def api_chat_invites_sent(id: str = "", room: str = ""):
    """我发出的邀请（带「已进房 / 在线」），聊天室里用来审核。"""
    from app import chat_room
    try:
        rows = chat_room.sent(id, room)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"invites": rows}


@app.post("/api/chat/invites/revoke")
def api_chat_invites_revoke(payload: Dict[str, Any] = Body(default={})):
    """撤回一条还没被回应的邀请。"""
    from app import chat_room
    payload = payload or {}
    try:
        out = chat_room.revoke(str(payload.get("invite") or ""),
                               str(payload.get("id") or ""))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return out


@app.get("/api/chat/status")
def api_chat_status():
    """聊天室自检：条数、在室人数、限速与长度上限。"""
    from app import chat_room
    return chat_room.stats()


# ------------------------------------------------------------------
# 启动
# ------------------------------------------------------------------

def _warm_index() -> None:
    """开机把检索索引热起来。

    索引是懒加载的：进程刚起时第一问会边加载边触发重建，那一次常常取不到片段，
    答出来就是「依据不足」。这里在端口开始监听前先把它建好，第一问就正常。
    """
    try:
        t0 = time.time()
        from qa.index import get_index, rebuild_now
        idx = get_index()
        if (idx.status() or {}).get("stale"):
            rebuild_now(force=False)
            idx = get_index()
        st = idx.status() or {}
        print("  [预热] 检索索引：%s 段 · stale=%s · 用时 %.1f 秒"
              % (st.get("vectors"), st.get("stale"), time.time() - t0))
    except Exception as e:                       # 预热失败不该拦住服务启动
        print("  [预热] 跳过：%s" % e)


def _cli() -> None:
    ap = argparse.ArgumentParser(description="赛题二原型 · 本地 Web 服务")
    ap.add_argument("--host", default=CONFIG.server.host)
    ap.add_argument("--port", type=int, default=CONFIG.server.port)
    ap.add_argument("--reload", action="store_true", default=CONFIG.server.reload)
    ap.add_argument("--workstation", action="store_true", help="本机单用户工作台")
    args = ap.parse_args()

    if args.workstation:
        from app import workstation
        workstation.configure()

    store.init_db()
    warn_if_degraded()
    _warm_index()
    import uvicorn
    print(f"服务启动： http://{args.host}:{args.port}/")
    print(f"免责声明： {DISCLAIMER}")
    print(f"本地 OCR 识别模型：{_ocr_model()}；单页抽取模式：{CONFIG.llm.extract_backend}")
    print("五项实测指标见 data/reports/正式评测报告.md（合成集，非官方评测结果）")
    print("数据声明：合成示意数据用于工程自测；命题单位样本未到位，不得外传")
    if args.workstation:
        workstation.serve(app, args.port)
    else:
        uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    _cli()
