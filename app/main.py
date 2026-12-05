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
from functools import wraps
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

# 允许 `python app/main.py` 直接启动（此时 sys.path[0] 是 app/）
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi import Response                                                # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse                  # noqa: E402
from fastapi.staticfiles import StaticFiles                              # noqa: E402
from fastapi.exceptions import RequestValidationError                        # noqa: E402
from starlette.concurrency import run_in_threadpool                         # noqa: E402
from starlette.exceptions import HTTPException as StarletteHTTPException     # noqa: E402

from app.config import CONFIG                                            # noqa: E402
from app.demo import demo_flags, load_demo_ocr, load_demo_questions        # noqa: E402
from app.schemas import Answer, Block, Entity, GraphData, OCRResult, Triple, source_hash_of  # noqa: E402
from app import collation as collate_mod                         # noqa: E402
from app import plain_reading                                           # noqa: E402
from app import store                                                     # noqa: E402
from extract.rules import (candidate_triples,                           # noqa: E402
                           extract_all_audited,
                           extract_entities as candidate_entities)
from extract.formula_segments import extract_formula_candidates
from extract.formula_rows import extract_formula_rows
from extract.formula_tables import text_formula_tables
from extract.llm_extraction import extract_candidates, PROMPT_VERSION, PROTOCOL_VERSION
from extract.llm_validate import validate_candidates
from extract.llm_review import review_candidates, REVIEW_PROMPT_VERSION, REVIEW_PROTOCOL_VERSION
from extract.llm_review_merge import merge_review_result
from extract.schema import dictionary_stats, warn_if_degraded              # noqa: E402
from graph.build import build_graph, build_triples                         # noqa: E402
from graph.export import (                                                 # noqa: E402
    empty_payload, export_graph_json, load_graph_json, to_vis_payload,
)
from graph.query import run_query                                          # noqa: E402
from ocr.pipeline import new_page_id, run_demo, run_ocr                    # noqa: E402
from ocr import table as table_mod                                         # noqa: E402
from ocr.recognize import get_adapter, rec_model_name, resolve_rec_model   # noqa: E402
from qa.disclaimer import DISCLAIMER, page_banner                          # noqa: E402
from qa.disclaimer import out_of_scope_note, wrap                          # noqa: E402
from qa import llm_client, prompt as qa_prompt                            # noqa: E402
from qa.generate import answer as qa_answer                                # noqa: E402
from qa.graph_qa import detect_intent, graph_answer as graph_qa_answer     # noqa: E402
from qa.index import build_index                                           # noqa: E402
from qa.index import kick_rebuild, rebuild_now                             # noqa: E402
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
                "仅供参考、非诊疗建议。OCR 为本地 ONNX 模型真实推理；示例页会明确标注为示例数据。",
    version="0.3.0-stage9",
)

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


def _serialized_ingest(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        with _INGEST_LOCK:
            return fn(*args, **kwargs)
    return wrapped


def real_badge(model: str = "") -> str:
    """真实识别页的标注：模型名 + 数据性质，按实际状态生成。"""
    name = model or rec_model_name()
    return f"本地 OCR 真实识别 · {name} · 非命题单位样本"


def _flags_for(ocr: Optional[OCRResult]) -> Dict[str, Any]:
    """按识别结果动态给演示态标记：示例页与真实页用不同标签，均按实际状态生成。"""
    if ocr is None or ocr.is_demo:
        return demo_flags()
    return {
        "is_demo": False,
        "badge": real_badge(),
        "note": (f"本地 ONNX OCR 真实识别（模型：{rec_model_name()}）；"
                 "页面为上传的古籍扫描页，非命题单位样本、非官方评测结果"),
        "model_loaded": bool(ocr.model_loaded),
        "disclaimer": DISCLAIMER,
    }


# ------------------------------------------------------------------
# 内部：一次完整入库（OCR → 抽取 → 图谱 → 存储）
# ------------------------------------------------------------------

def _derive_page_structure(ocr: OCRResult, selected: str) -> Dict[str, Any]:
    """Run the selected extraction pipeline without publishing anything."""
    # Crop evidence is regenerated from the image after extracting the main text.
    ocr.blocks = [b for b in ocr.blocks if b.kind != 'small_column_evidence']
    if selected not in {"auto", "rules", "cloud", "hybrid"}:
        raise HTTPException(status_code=503, detail="抽取配置无效，请检查 TCM_EXTRACT_BACKEND。")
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
                         invalid_rejections=0, unresolved_count=len(unresolved))
            call = {"error": "configuration"}
            t_review = time.perf_counter()
            try:
                if CONFIG.llm.enabled:
                    call = review_candidates(ocr.blocks, entities, triples, unresolved)
                t_merge = time.perf_counter()
                merged = merge_review_result(ocr.blocks, *copy.deepcopy(seed), call, is_demo=ocr.is_demo)
                entities, triples, unresolved = merged.entities, merged.triples, merged.unresolved
                status, error, stats = merged.status, merged.error, merged.stats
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
                          "status": status, "review_stats": stats}
            if status == "fallback":
                extraction["llm_error"] = error if isinstance(error, str) and error in safe_errors else "review_failed"
    # 未确认归属随页入库：这些行「找不到可确认主体」，不产出关系，
    # 但记录要能事后核查（page_id / line_id / 关系 / 客体 / 原因 / bbox）。
    segmented = extract_formula_candidates(ocr.blocks)
    formula_extraction = extract_formula_rows(ocr.blocks, segmented['candidates'])
    formula_extraction['continuation_hints'] = segmented['continuation_hints']
    if CONFIG.ocr.small_columns_enabled:
        try:
            from ocr.small_columns_attach import attach_small_columns
            evidence, formula_extraction, small_audit = attach_small_columns(
                ocr, formula_extraction, server_fallback=CONFIG.ocr.small_columns_server_enabled)
            ocr.blocks.extend(evidence)
            formula_extraction['small_columns_audit'] = small_audit
        except Exception as exc:
            # 原 OCR 与基线方表不变；实验失败不能导致错写剂量。
            logger.exception('小字证据回退：%s', type(exc).__name__)
            formula_extraction['small_columns_audit'] = {'enabled': True, 'fallback': True,
                                                          'reason': type(exc).__name__}
    # 保存原书表结构以便 JSON 快照不可读时从 SQLite 恢复。
    formula_extraction['_printed_tables'] = [t.to_dict() for t in ocr.tables]
    return {"entities": entities, "triples": triples, "unresolved": unresolved,
            "formula_extraction": formula_extraction, "extraction": extraction}


@_serialized_ingest
def _ingest(ocr: OCRResult) -> Dict[str, Any]:
    """把 OCRResult 走完抽取、图谱与入库，更新演示状态。"""
    derived = _derive_page_structure(ocr, CONFIG.llm.extract_backend.lower())
    entities, triples, unresolved = derived["entities"], derived["triples"], derived["unresolved"]
    formula_extraction, extraction = derived["formula_extraction"], derived["extraction"]
    graph = build_graph(triples, entities)
    stat = store.save_page(ocr, entities, triples, unresolved=unresolved,
                           formula_extraction=formula_extraction, extraction_meta=extraction)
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
    return {
        "page_id": ocr.page_id,
        "blocks": len(ocr.blocks),
        "entities": len(entities),
        "triples": len(triples),
        "unresolved": len(unresolved),
        "graph_nodes": len(graph.nodes),
        "graph_edges": len(graph.edges),
        "ingest": stat,
        "extraction": extraction,
        **_tables_payload(ocr.to_dict(), [b.to_dict() for b in ocr.blocks], formula_extraction),
        "formula_continuation_hints": formula_extraction['continuation_hints'],
        "formula_extraction_status": "stored",
        "engine": ocr.engine,
        "rec_model": rec_model_name(),
        "model_loaded": ocr.model_loaded,
        "notes": ocr.notes,
        **_flags_for(ocr),
        "disclaimer": DISCLAIMER,
    }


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
    return load_graph_json()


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
    return FileResponse(CONFIG.paths.web_dir / "index.html", media_type="text/html; charset=utf-8")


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



CONFIG.paths.uploads_dir.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=str(CONFIG.paths.uploads_dir)), name="uploads")
app.mount("/static", StaticFiles(directory=str(CONFIG.paths.web_dir)), name="static")


# ------------------------------------------------------------------
# 元信息
# ------------------------------------------------------------------

@app.get("/api/llm")
def llm_status():
    """本机大模型（Ollama）状态探活，供主页展示「AI 助手是否就绪」。

    只读探测，不触发推理；任一步失败都返回 enabled=False，前端据此提示。
    """
    import urllib.request

    cfg = {
        "backend": CONFIG.llm.backend,
        "model": CONFIG.llm.model,
        "enabled": CONFIG.llm.enabled,
    }
    if not CONFIG.llm.enabled:
        return {**cfg, "reachable": False, "models": [],
                "ready": False, "note": "本机 LLM 未启用（TCM_LLM_BACKEND 未设置为 ollama/vllm）"}

    base = (CONFIG.llm.base_url or "").rstrip("/")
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
            "note": "AI 助手已就绪" if target_ready else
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
    _rec_path, _rec_name, _rec_src = resolve_rec_model()
    return {
        "status": "ok",
        "config": CONFIG.summary(),
        "db": db,
        "current_page_id": _STATE["page_id"],
        "last_ingest": _STATE["last_ingest"],
        "modules": {
            "ocr": {"backend": (_STATE["ocr"].engine if _STATE["ocr"] else CONFIG.ocr.backend),
                    "rec_model_name": _rec_name,
                    "rec_model_source": _rec_src,
                    "model_loaded": bool(_STATE["ocr"] and _STATE["ocr"].model_loaded),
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
            "badge": "本地 OCR 后端已就绪 · 请上传页面或加载示例",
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
        "rec_model_name": rec_model_name(),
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


@app.post("/api/pages")
async def upload_page(
    file: Optional[UploadFile] = File(default=None),
    demo: str = Form(default="0"),
    page_id: Optional[str] = Form(default=None),
):
    """上传古籍页图像。

    - 传 demo=1（或不传文件）→ 加载 data/demo/ 示例数据，保证零样本可演示；
    - 传文件 → 保存到 data/uploads/ 后走真实 OCR 流水线。

    失败一律**不降级成示例页**（阶段九 P0-4）：按原因返回 400 / 413 / 503 / 500，
    界面据此显示可读错误，而不是假装成功。
    """
    use_demo = demo.strip().lower() in {"1", "true", "yes", "on"} or file is None
    if use_demo:
        # 示例路径允许 demo_fallback：它就是示例数据本身
        ocr = await run_in_threadpool(run_demo, page_id or "DEMO-001")
        return JSONResponse(await run_in_threadpool(_ingest, ocr))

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

    # OCR 依赖 / 模型可用性：不可用直接 503，不返回示例数据冒充识别结果
    adapter, notes = get_adapter()
    if adapter.name == "stub":
        raise HTTPException(
            status_code=503,
            detail="OCR 依赖不可用：未检测到 rapidocr-onnxruntime。"
                   "请先 pip install -r requirements.txt，再重启服务。"
                   f"（诊断：{'；'.join(notes)}）")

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
        ocr = await run_in_threadpool(run_ocr, str(dest), pid)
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
                     f"识别模型 {rec_model_name()}，耗时见日志")
    try:
        return JSONResponse(await run_in_threadpool(_ingest, ocr))
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise


@app.get("/api/pages")
def list_pages():
    flags = _flags_for(_STATE["ocr"]) if _STATE["ocr"] else demo_flags()
    pages = [{**page, "image_url": _page_image_url(page)} for page in store.list_pages()]
    return {"pages": pages, "current_page_id": _STATE["page_id"],
            "is_demo": flags["is_demo"], "disclaimer": DISCLAIMER, "badge": flags["badge"]}


@app.delete("/api/pages/{page_id}")
def delete_page(page_id: str):
    """删除一页及其 OCR / 实体 / 三元组 / 上传图片（前端必须二次确认）。"""
    stat = store.delete_page(page_id)
    if not stat.get("deleted"):
        raise HTTPException(status_code=404, detail="未找到该页面（可能已被删除）")
    if _STATE["page_id"] == page_id:
        _STATE.update({"page_id": None, "ocr": None, "blocks": [], "entities": [],
                       "triples": [], "unresolved": [], "graph": None,
                       "vector_index": None, "extraction": None})
    return {"ok": True, **stat, "pages": store.list_pages()}


# ------------------------------------------------------------------
# ② OCR 与结构化
# ------------------------------------------------------------------

_TABLE_NO_FIELD = ("历史记录缺少表格字段：该页入库时尚未保存表格结构"
                   "（早于方剂表还原功能的旧记录），无法还原表格。请重新识别该页。")
_TABLE_NONE = "本页未识别到方剂表（bbox 行列聚类要求至少 2 行且多数行 ≥2 格，竖排正文页不会误判）。"


def _printed_tables_payload(page: Dict[str, Any],
                            blocks: List[Dict[str, Any]]) -> Dict[str, Any]:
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
    out: List[Dict[str, Any]] = []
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
    # blocks 必须按 reading_order 排序（阶段九 P1）：JSON 快照里的顺序是 OCR 原始返回顺序，
    # SQLite 已 ORDER BY reading_order, id，优先用它；取不到才退回快照并就地排序。
    blocks = ([] if "extraction" in snap else [b.to_dict() for b in store.get_blocks(page_id)])
    return blocks or sorted((snap.get("page") or {}).get("blocks", []),
                            key=lambda b: (b.get("reading_order", 0), b.get("line_id", "")))


@app.get("/api/pages/{page_id}/ocr")
def get_ocr(page_id: str):
    snap = store.get_page(page_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="未找到该页面，请先在步骤一上传或加载示例数据")
    page = snap.get("page", {})
    blocks = _ocr_payload_blocks(page_id, snap)
    ocr_obj = OCRResult.from_dict(page)
    return {
        "page_id": page_id,
        "extraction": snap.get("extraction"),
        "page": page,
        "image": _page_image_payload(page),
        "entities": snap.get("entities", []),
        "triples": snap.get("triples", []),
        "blocks": blocks,
        # 方剂表：rows + 同形 cell_refs，供步骤二「方剂表还原」渲染与定位
        **_tables_payload(page, blocks, snap.get("formula_extraction")),
        "formula_continuation_hints": (snap.get("formula_extraction") or {}).get("continuation_hints", []),
        "formula_extraction_status": "stored" if "formula_extraction" in snap else "legacy_missing",
        # 未确认归属：普通上传即入库，这里原样返回，供步骤二核查
        **_unresolved_payload(page_id, snap, blocks),
        "is_demo": snap.get("is_demo", True),
        "engine": page.get("engine", "stub"),
        "rec_model": rec_model_name(),
        "model_loaded": page.get("model_loaded", False),
        "notes": page.get("notes", []),
        # 人校版本：1 = 原始识别结果；>1 表示该页文本经过确认校勘
        "content_version": store.content_version(page_id),
        # 双轨小字（阶段七）：状态与证据并列返回，正文 / 表格 / 阅读顺序不受影响。
        # 三态（not_run / failed / skipped）证据必为 None；completed 无检出时为 []。
        "dual_track_status": ocr_obj.dual_track_status,
        "dual_track_evidence": ocr_obj.dual_track_evidence,
        "dual_track_audit": ocr_obj.dual_track_audit,
        "dual_track_run": ocr_obj.dual_track_run,
        "dual_track_problems": ocr_obj.validate_dual_track(),
        **_flags_for(ocr_obj),
        "disclaimer": DISCLAIMER,
    }


@app.post("/api/pages/{page_id}/plain-reading")
def read_plain_chinese(page_id: str, line_ids: List[str] = Body(...),
                       content_version: int = Body(...)):
    """Translate consecutive lines from the current published page version."""
    if not 1 <= len(line_ids) <= plain_reading.MAX_LINES or len(set(line_ids)) != len(line_ids):
        raise HTTPException(400, f"请选择 1 至 {plain_reading.MAX_LINES} 个连续文字块。")
    version = store.content_version(page_id)
    snap = store.get_page(page_id)
    if snap is None:
        raise HTTPException(404, "古籍页已不在库中。")
    if version != content_version:
        raise HTTPException(409, "原文版本已更新，请刷新页面后重新选择。")
    blocks = _ocr_payload_blocks(page_id, snap)
    selected_ids = set(line_ids)
    positions = [index for index, block in enumerate(blocks) if block.get("line_id") in selected_ids]
    if len(positions) != len(line_ids) or positions[-1] - positions[0] + 1 != len(positions):
        raise HTTPException(400, "请选择本页连续的文字块。")
    selected = [blocks[index] for index in positions]
    reviews = store.get_collation_reviews(page_id).get("block", {})
    legacy = ((store.get_collation_draft(page_id) or {}).get("payload") or {}).get("marks") or {}
    lines = []
    for block in selected:
        line_id = block["line_id"]
        key = block.get("block_ref") or line_id
        review = reviews.get(key) or {}
        status = review.get("status") or (legacy.get(key) or {}).get("status")
        confidence = float(block.get("conf") or 0)
        lines.append({"line_id": line_id, "text": block.get("text") or "",
                      "pending": status == "pending",
                      "low_confidence": status != "confirmed" and 0 < confidence < 0.85,
                      "skip_translation": status != "confirmed" and 0 < confidence < 0.5})
    if not any(line["text"].strip() for line in lines):
        raise HTTPException(400, "选段没有可以译读的文字。")
    if sum(len(line["text"]) for line in lines) > plain_reading.MAX_CHARS:
        raise HTTPException(400, f"选段超过 {plain_reading.MAX_CHARS} 字，请缩短选段。")
    can_translate = any(line["text"].strip() and not line["skip_translation"] for line in lines)
    if can_translate and (not CONFIG.llm.enabled or not CONFIG.llm.is_local()):
        raise HTTPException(503, "古文今译需要启用本机大模型。")
    if store.content_version(page_id) != version:
        raise HTTPException(409, "原文版本已更新，请刷新页面后重新选择。")
    result = plain_reading.translate_passage(lines)
    if store.content_version(page_id) != version:
        raise HTTPException(409, "原文版本已更新，请刷新页面后重新选择。")
    if result is None:
        raise HTTPException(503, "本机模型未返回可用译文，可以重试或缩短选段。")
    return {**result, "lines": lines, "content_version": version, "disclaimer": DISCLAIMER}


@app.get("/api/pages/{page_id}/unresolved")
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
    """Resolve a saved upload by filename in the current worktree."""
    raw = str(page.get("image_path") or "")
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
    path = _page_image_file(page)
    return "/uploads/" + quote(path.name, safe="") if path else ""


def _page_image_payload(page: Dict[str, Any]) -> Dict[str, Any]:
    url = _page_image_url(page)
    return {"url": url, "available": bool(url),
            "width": int(page.get("width") or 0), "height": int(page.get("height") or 0),
            "note": "" if url else "当前古籍库没有这页的扫描图，可继续核对转写文本。"}


@app.post("/api/pages/{page_id}/excerpt-image")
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
    "rules": "确认后按原规则重新抽取。",
    "hybrid": "确认后重新执行规则抽取与模型复核。",
    "hybrid_fallback": "确认时会重新尝试模型复核；复核不可用时会保留规则抽取结果。",
}


def _collation_mode(snap: Dict[str, Any]) -> str:
    extraction = snap.get("extraction") or {}
    return str(extraction.get("mode") or "rules")


def _derive_collation(ocr: OCRResult, mode: str) -> Dict[str, Any]:
    if mode not in _COLLATION_MODES:
        raise HTTPException(status_code=503, detail="此页的抽取模式暂不支持校勘确认，仍可保存草稿。")
    derived = _derive_page_structure(ocr, "rules" if mode == "rules" else "hybrid")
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
    conf_values = [b["conf"] for b in block_list if b["conf"] > 0]
    mode = _collation_mode(snap)
    return {
        "page_id": page_id,
        "labels": _collation_labels(page_id),
        "image": _page_image_payload(page),
        "page": {"engine": page.get("engine", ""), "is_demo": bool(snap.get("is_demo", True)),
                 "created_at": page.get("created_at", ""),
                 "model_loaded": bool(page.get("model_loaded", False))},
        "content_version": state["content_version"],
        "confirmed": state["confirmed"],
        "draft": state["draft"],
        "reviews": store.get_collation_reviews(page_id),
        "filtered_blocks": _filtered_ocr_blocks(page_id, page),
        "revisions": state["revisions"],
        "blocks": block_list,
        "counts": {"blocks": len(block_list),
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
        "extraction": {"mode": mode, "editable": mode in _COLLATION_MODES,
                       "note": _COLLATION_MODES.get(mode, "此抽取模式暂只支持保存草稿。")},
        "unresolved": unresolved,
        "disclaimer": DISCLAIMER,
    }


@app.get("/api/pages/{page_id}/collation")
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


@app.get("/api/pages/{page_id}/collation/reference")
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


@app.put("/api/pages/{page_id}/collation/review")
def put_collation_review(page_id: str, payload: Dict[str, Any] = Body(default={})):
    scope, key, status = payload.get("scope"), payload.get("key"), payload.get("status")
    base, revision = payload.get("base_version"), payload.get("expected_revision")
    if (scope not in ("block", "structure", "filtered") or status not in ("", "pending", "confirmed")
            or not isinstance(key, str) or not 0 < len(key) <= 2048
            or type(base) is not int or base < 1 or type(revision) is not int or revision < 0):
        raise HTTPException(status_code=400, detail="核对记录参数无效")
    if scope == "filtered":
        snap = store.get_page(page_id)
        if snap is None:
            raise HTTPException(status_code=404, detail="未找到该页面")
        if not any(row["block_ref"] == key for row in _filtered_ocr_blocks(page_id, snap.get("page") or {})):
            raise HTTPException(status_code=400, detail="找不到该低置信记录")
    try:
        return store.save_collation_review(page_id, scope, key, status,
                                           str(payload.get("note") or "").strip()[:120], base, revision)
    except store.CollationConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except store.CollationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.put("/api/pages/{page_id}/collation/draft")
def put_collation_draft(page_id: str, payload: Dict[str, Any] = Body(default={})):
    """保存草稿。草稿不进 blocks，因此不参与检索、图谱与问答。"""
    payload = payload or {}
    snap = store.get_page(page_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="未找到该页面")
    blocks = _collation_blocks_for(page_id, snap)
    try:
        changes = collate_mod.parse_changes(payload.get("changes"), blocks)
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


@app.delete("/api/pages/{page_id}/collation/draft")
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


@app.post("/api/pages/{page_id}/collation/preview")
def preview_collation(page_id: str, payload: Dict[str, Any] = Body(default={})):
    """不落库的影响预览：重抽取后会新增/消失哪些实体与关系。"""
    payload = payload or {}
    snap = store.get_page(page_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="未找到该页面")
    page = snap.get("page") or {}
    blocks = _collation_blocks_for(page_id, snap)
    try:
        changes = collate_mod.parse_changes(payload.get("changes"), blocks)
    except collate_mod.CollationInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    tables_payload = _tables_payload(page, [b.to_dict() for b in blocks],
                                     snap.get("formula_extraction"))
    ocr = OCRResult.from_dict(page)
    ocr.blocks, applied = collate_mod.apply_changes(blocks, changes)
    try:
        derived = _derive_collation(ocr, _collation_mode(snap))
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("校勘影响预览失败：%s", type(exc).__name__)
        raise HTTPException(status_code=500, detail=f"影响预览失败（{type(exc).__name__}），未写入任何数据")
    entities, triples, unresolved = (snap.get(key) or [] for key in ("entities", "triples", "unresolved"))
    diff = collate_mod.diff_derived(entities, triples, derived["entities"], derived["triples"],
                                    unresolved, derived["unresolved"])
    affected = collate_mod.affected_structure(applied, entities, triples, unresolved,
                                               tables_payload.get("tables") or [])
    return {"page_id": page_id, "content_version": store.content_version(page_id),
            "changes": applied, "summary": collate_mod.summarize_changes(applied),
            "diff": diff, "affected": affected, "extraction_mode": derived["extraction"]["mode"]}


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


@app.post("/api/pages/{page_id}/collation/confirm")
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
        changes = collate_mod.parse_changes(payload.get("changes"), blocks)
    except collate_mod.CollationInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not changes:
        raise HTTPException(status_code=400, detail="没有需要确认的修改：先改动文本再确认")
    annotation_records = _collation_annotation_records(page_id, base_version, changes)
    ocr = OCRResult.from_dict(page)
    ocr.blocks, applied = collate_mod.apply_changes(blocks, changes)
    for change in applied:
        if change["block_ref"] in annotation_records:
            change["annotation"] = annotation_records[change["block_ref"]]
    try:
        derived = _derive_collation(ocr, mode)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("校勘重抽取失败：%s", type(exc).__name__)
        raise HTTPException(status_code=500,
                            detail=f"重抽取失败（{type(exc).__name__}），本页数据未改动，可重试")
    if mode == "hybrid" and derived["extraction"]["mode"] == "hybrid_fallback":
        raise HTTPException(status_code=503, detail="本页需要模型复核，但本次复核未完成。正文和草稿仍保留，请稍后重试。")
    diff = collate_mod.diff_derived(snap.get("entities") or [], snap.get("triples") or [],
                                    derived["entities"], derived["triples"],
                                    snap.get("unresolved") or [], derived["unresolved"])
    graph = build_graph(derived["triples"], derived["entities"])
    vector_index = build_index([b for b in ocr.blocks if b.kind != "small_column_evidence"])
    summary = collate_mod.summarize_changes(applied)
    try:
        stat = store.save_page(
            ocr, derived["entities"], derived["triples"], unresolved=derived["unresolved"],
            formula_extraction=derived["formula_extraction"],
            extraction_meta=derived["extraction"],
            collation={"base_version": base_version, "expected_draft_version": expected_draft, "changes": applied,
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
        export_graph_json(graph)
    except OSError:
        logger.warning("图谱镜像写入失败，数据库中的数据不受影响")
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
        _STATE.update({"ocr": ocr, "blocks": ocr.blocks,
                       "entities": derived["entities"], "triples": derived["triples"],
                       "unresolved": derived["unresolved"],
                       "extraction": derived["extraction"],
                       "graph": graph, "vector_index": vector_index})
    return {"ok": True, "page_id": page_id,
            "content_version": meta.get("content_version", base_version + 1),
            "revision_no": meta.get("revision_no"),
            "confirmed_at": meta.get("confirmed_at"),
            "summary": summary, "changes": applied, "diff": diff,
            "stats": {"blocks": stat.get("blocks"), "entities": stat.get("entities"),
                      "triples": stat.get("triples"), "unresolved": stat.get("unresolved")},
            "structure": {"entities": len(derived["entities"]),
                          "triples": len(derived["triples"]),
                          "unresolved": len(derived["unresolved"])},
            "extraction_mode": derived["extraction"]["mode"],
            "index": index_state,
            "note": "已确认的文本已写入知识库；历史问答记录保持原样，旧引用会标注来源版本"}


# ------------------------------------------------------------------


# ------------------------------------------------------------------
# ③ 图谱
# ------------------------------------------------------------------

@app.get("/api/graph")
def get_graph(page_id: Optional[str] = None):
    """图谱 JSON。传 page_id 时**按该页**重建，不传才用内存里最后一次 ingest 的图。"""
    if page_id and page_id != _STATE["page_id"]:
        entities, triples = _snapshot_objects(page_id)
        if not entities and not triples:
            return empty_payload(f"页面 {page_id} 暂无图谱数据（可能未抽到实体，或页面已被删除）")
        graph = build_graph(triples, entities)
        snap = store.get_page(page_id) or {}
        is_demo = bool(snap.get("is_demo", True))
        badge = CONFIG.demo_badge if is_demo else real_badge()
        payload = to_vis_payload(graph, badge=badge)
        payload.update({"page_id": page_id, "is_demo": is_demo})
        return payload

    graph = _current_graph()
    if graph is None:
        return empty_payload("暂无图谱数据，请先在步骤一上传古籍页或加载示例")
    flags = _flags_for(_STATE["ocr"]) if _STATE["ocr"] else demo_flags()
    payload = to_vis_payload(graph, badge=flags["badge"])
    payload["page_id"] = _STATE["page_id"]
    payload["is_demo"] = bool(flags["is_demo"])
    return payload


# ------------------------------------------------------------------
# ④ 可溯源问答
# ------------------------------------------------------------------

@app.post("/api/qa")
def ask(payload: Dict[str, Any] = Body(default={})):
    """在指定范围内优先检索语义索引，再以图谱或关键词证据补检；直接对话跳过检索。

    标准与专家模式把检索到的原文交给本机模型解释。全库无原文时，
    允许按配置补充通识。单页查询、指定出处查询和诊疗类请求遵守各自的回答边界。
    """
    payload = payload or {}
    question = str(payload.get("question") or payload.get("q") or "").strip()
    mode = str(payload.get("mode") or "standard").strip().lower()
    if mode not in ("fast", "standard", "expert"):
        mode = "standard"
    t_start = time.time()
    requested_scope = str(payload.get("scope") or "").strip().lower()
    library_scope = requested_scope == "library"
    direct_chat = requested_scope == "chat"
    history = payload.get("history")
    if not isinstance(history, list):
        history = None
    # 全库请求不允许再套用服务端「上一次上传的页」：否则界面写全库，兜底仍只查当前页。
    page_id = None if library_scope or direct_chat else (payload.get("page_id") or _STATE["page_id"])
    if direct_chat:
        flags = {"is_demo": False, "badge": "直接与 AI 对话"}
    elif library_scope:
        flags = {"is_demo": False, "badge": "全库检索"}
    elif page_id and page_id != _STATE["page_id"]:
        snap = store.get_page(page_id) or {}
        flags = {"is_demo": bool(snap.get("is_demo", True)),
                 "badge": CONFIG.demo_badge if snap.get("is_demo", True) else real_badge()}
    else:
        flags = _flags_for(_STATE["ocr"]) if _STATE["ocr"] else demo_flags()
    if not question:
        ans = Answer(
            text="问题为空，原文未检索到依据。" + DISCLAIMER,
            refused=True, refuse_reason="原文未检索到依据",
            disclaimer=DISCLAIMER, trace=["空问题直接拒答"],
            backend="stub", is_demo=flags["is_demo"],
        )
    elif is_out_of_scope(question):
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
            raise HTTPException(503, "请先启用本机大模型，再使用直接对话。")
        reply = llm_client.chat_messages(qa_prompt.build_direct_messages(question, history),
                                         temperature=0.3, max_tokens=900)
        if not reply:
            raise HTTPException(503, "本机模型暂未返回回复，请稍后重试。")
        ans = Answer(
            text=wrap(reply, "direct_chat"), evidences=[], refused=False, refuse_reason="",
            disclaimer=DISCLAIMER, trace=["直接调用本机模型，未检索古籍库"],
            backend="direct-chat", is_demo=False, sources=[],
            retrieval={"mode": "direct-chat", "scope": "chat", "has_evidence": False},
        )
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
                             graph_evidences=graph_ans.evidences if graph_ans and not graph_ans.refused else None)
            if not ans.refused and ans.evidences and graph_ans and graph_ans.objects:
                ans.objects = list(graph_ans.objects)
                ans.trace.append("已附带图谱关系结构化结果")

        if ans is None:
            index = _STATE["vector_index"] if page_id and page_id == _STATE["page_id"] else None
            ans = qa_answer(question, blocks, vector_index=index, is_demo=flags["is_demo"], use_llm=mode != "fast")
    try:
        store.log_qa(question, ans)
    except Exception:
        pass
    # 人校版本：问答只在页内/全库检索上体现，回答本身不被改写；
    # 前端据此提示「该页文本已人工校勘，出处为第 N 版」，历史问答记录保持原样。
    version = store.content_version(page_id) if page_id else 0
    return {**ans.to_dict(), **page_banner(), "page_id": page_id,
            "scope": "chat" if direct_chat else ("library" if library_scope else "page"),
            "page_content_version": version,
            "page_content_note": ("该页文本已经人工校勘（第 %d 版），出处为校勘后文本；"
                                  "更早的问答记录仍指向当时的文本版本" % version) if version > 1 else "",
            "badge": flags["badge"], "is_demo": flags["is_demo"],
            "qa_mode": "chat" if direct_chat else mode, "elapsed": round(time.time() - t_start, 2)}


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

    lang：zh 普通话 / yue 粤语 / en English（与 app/asr_voice.LANGS 同一张表）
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
    args = ap.parse_args()

    store.init_db()
    warn_if_degraded()
    _warm_index()
    import uvicorn
    print(f"服务启动： http://{args.host}:{args.port}/")
    print(f"免责声明： {DISCLAIMER}")
    print(f"本地 OCR 识别模型：{rec_model_name()}；抽取模式：{CONFIG.llm.extract_backend}")
    print("五项实测指标见 data/reports/正式评测报告.md（合成集，非官方评测结果）")
    print("数据声明：合成示意数据用于工程自测；命题单位样本未到位，不得外传")
    uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    _cli()
