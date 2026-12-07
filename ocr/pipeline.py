# -*- coding: utf-8 -*-
"""
ocr/pipeline.py —— ① 图像 → 带 bbox 的 OCRResult（真实链路）

链路：图像 → 本地 ONNX OCR 推理 → 低置信过滤 + 人工复核队列 → 版面列聚类 / 阅读顺序
      → 繁简异体归一化 → 方剂表 bbox 行列还原 → OCRResult

与阶段一的区别：
  - 宽高取自真实图像，不再硬编码 720×1000；
  - model_loaded / is_demo 由识别适配层如实给出，不静默伪造；
  - 真实推理失败时降级为示例数据，并在 notes / 界面标注。
"""

from __future__ import annotations

import json
import unicodedata
from datetime import datetime
from typing import List, Optional

from app.config import CONFIG
from app.demo import load_demo_ocr
from app.schemas import OCRResult, source_hash_of

from . import correct, layout, normalize, score, table
from .dual_track import run_dual_track
from .recognize import RecognizeResult, _image_size, recognize


def _text_score(blocks) -> float:
    """旧口径：Σ(字数 × 置信度)。保留仅为日志对照，**不再用于择优**。

    该分数天然偏向字多的整页（逐列漏一列就输），阶段四 34 页验证集逐列全输即由此而来。
    """
    return sum(len(b.text or "") * float(b.conf or 0) for b in blocks)


def _recognize_page(image_path: str, page_id: str, backend: Optional[str]) -> RecognizeResult:
    """竖排页跑两路候选（逐列 / 整页），按**复合无监督分**择优；横排页只跑整页。

    择优信号见 `ocr/score.py`（合法字符率 / 平均置信度 / 列数合理性 / 重复率惩罚），
    不再用 Σ(字数×conf)——那个口径把逐列路径系统性压死。
    """
    if CONFIG.ocr.frame_isolate and image_path:
        try:
            from .recognize import get_adapter
            adapter, adapter_notes = get_adapter(backend)
            if adapter.name == "rapidocr":
                from .frame import recognize_with_frame_isolation
                isolated = recognize_with_frame_isolation(image_path, page_id, adapter.infer)
                if isolated is not None:
                    isolated.notes.extend(adapter_notes)
                    return isolated
        except Exception:
            # 隔离路径失败时保留原有识别链路。
            pass
    base = recognize(image_path, page_id, backend)
    pick = (CONFIG.ocr.pick or "auto").strip().lower()
    if not CONFIG.ocr.vertical_split or not image_path or pick == "page":
        return base
    try:
        from .vertical import imread_unicode, is_vertical_page, ocr_page, page_layout
        img = imread_unicode(image_path)
        if img is None or not is_vertical_page(img):
            return base
        blocks, meta = ocr_page(image_path, page_id)
        if not blocks:
            base.notes.append("竖排逐列未识别出内容，采用整页结果")
            return base
        if pick == "vertical":
            return RecognizeResult(
                blocks=blocks, engine="rapidocr-vertical", model_loaded=True,
                is_demo=False, width=meta["width"], height=meta["height"],
                notes=meta["notes"] + ["择优策略：强制逐列（TCM_OCR_PICK=vertical，A/B 对照用）"],
            )
        # 两路的「列数合理性」用同一份列结构评估，避免对整页路径不公平
        n_cols_page = len(page_layout(image_path)["cols"]) or 1
        charset = score.legal_charset()
        # 置信度低于阈值的块在 run_ocr 里会被剔除，这里先剔一遍，保证两路候选可比
        def _kept(bs):
            return [b for b in bs if float(b.conf or 0) >= CONFIG.ocr.min_conf]
        v = score.composite(_kept(blocks), int(meta.get("columns") or 0), charset)
        p = score.composite(_kept(base.blocks), n_cols_page, charset)
        base.notes.append(f"择优（整页）：{score.fmt(p)}")
        meta["notes"].append(f"择优（逐列）：{score.fmt(v)}")
        margin = float(CONFIG.ocr.pick_margin or 1.0)
        if v["score"] > p["score"] * margin:
            return RecognizeResult(
                blocks=blocks, engine="rapidocr-vertical", model_loaded=True,
                is_demo=False, width=meta["width"], height=meta["height"],
                notes=meta["notes"] + [f"择优结果：逐列胜（{v['score']:.4f} > "
                                       f"整页 {p['score']:.4f} × {margin:.2f}）"],
            )
        base.notes.append(f"择优结果：整页胜（逐列 {v['score']:.4f} ≤ "
                          f"整页 {p['score']:.4f} × {margin:.2f}），采用整页结果")
        return base
    except Exception as exc:
        base.notes.append(f"竖排逐列降级为整页识别：{type(exc).__name__}")
        return base


def new_page_id(prefix: str = "P") -> str:
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    return f"{prefix}{stamp}-{source_hash_of(prefix, stamp, datetime.now().microsecond)[:6]}"


def _write_review_queue(page_id: str, image_path: str,
                        low_blocks: List) -> str:
    """低置信块写入人工复核队列（幂等追加，按 page_id 去重覆盖）。"""
    path = CONFIG.paths.reports_dir / "ocr_review_queue.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    old = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                obj = json.loads(line)
                if obj.get("page_id") != page_id:
                    old.append(line)
            except json.JSONDecodeError:
                continue
    for b in low_blocks:
        old.append(json.dumps({
            "page_id": page_id, "image": image_path, "line_id": b.line_id,
            "bbox": b.bbox, "quote": b.quote, "conf": b.conf,
            "reason": f"置信度低于 TCM_OCR_MIN_CONF={CONFIG.ocr.min_conf}",
            "is_demo": b.is_demo if hasattr(b, "is_demo") else False,
        }, ensure_ascii=False))
    path.write_text("\n".join(old) + ("\n" if old else ""), encoding="utf-8")
    return str(path)


def _postprocess(blocks, page_id: str, notes: List[str], is_demo: bool,
                 image_path: str = "", has_explicit_table_region: bool = False):
    """版面 → 表格补格 → 字形纠错 → 归一化 → 表格还原。"""
    # 顺序要点：
    #  ① 版面合并会重建 Block，必须最先做；
    #  ② 表格补格会新增 Block，必须在纠错之前，让补出来的文本也走同一套纠错规则；
    #  ③ 归一化放最后，避免 text_norm 被后续合并覆盖。
    blocks, lay = layout.analyze_layout(blocks, page_id=page_id, is_demo=is_demo,
                                        image_path=image_path)
    notes.append(f"版面：{lay.direction}，{len(lay.cols)} 列；{lay.note}")

    filled = []
    if CONFIG.ocr.table_enabled:
        if lay.direction == "vertical-rtl" and not has_explicit_table_region:
            notes.append("表格补格：竖排正文页跳过")
        else:
            try:
                blocks, filled = table.fill_missing_cells(image_path, blocks, page_id)
            except Exception as exc:
                notes.append(f"表格补格降级（不影响识别结果）：{type(exc).__name__}")

    if CONFIG.ocr.correct_enabled:
        blocks, corrections = correct.correct_blocks(blocks)
        if corrections:
            path = correct.write_trace(corrections)
            rules_hit: dict = {}
            for c in corrections:
                for r in c["rules"]:
                    rules_hit[r["rule"]] = rules_hit.get(r["rule"], 0) + 1
            notes.append(f"字形纠错：{len(corrections)} 块，规则命中 {rules_hit}，trace {path}")
        else:
            notes.append("字形纠错：本页无命中（规则表见 data/lexicon/ocr_confusions.json）")
    else:
        notes.append("字形纠错：已按配置关闭（TCM_OCR_CORRECT=0）")

    if CONFIG.ocr.normalize_enabled:
        blocks = normalize.normalize_blocks(blocks)
        st = normalize.hit_stats(blocks)
        notes.append(f"归一化：字表 {st['mapping_size']} 条，命中字符 {st['matched_chars']}，"
                     f"转换 {st['converted_chars']}（版本 {st['lexicon_version']}）")
    else:
        notes.append("归一化：已按配置关闭")

    if filled:
        sample = filled[0]
        got = sample.get("after") or sample.get("text") or ""
        notes.append(f"表格补格：{len(filled)} 处二次识别"
                     f"（例：{got}，rule={sample.get('rule', '')}）")

    if CONFIG.ocr.table_enabled and lay.direction == "vertical-rtl" and not has_explicit_table_region:
        tables = []
        notes.append("表格还原：竖排正文页跳过")
    else:
        tables = table.restore_tables(blocks, page_id) if CONFIG.ocr.table_enabled else []
    notes.append(f"表格：bbox 行列聚类还原 {len(tables)} 张方剂/剂量表")
    return blocks, lay, tables


def _attach_dual_track(image_path: str, pid: str, blocks, rec: RecognizeResult,
                       width: int, height: int, notes: List[str]) -> dict:
    """阶段七：在整页 OCR 之后挂双轨证据（并列，不改 blocks / tables / layout）。

    三条硬约束：
      ① 永不抛异常——双轨失败只能让整页 OCR 少一份证据，不能拖垮 OCR 本体；
      ② 不改任何已有字段，只补 dual_track_*；
      ③ 状态与证据必须互相自洽（见 OCRResult.validate_dual_track）。
    """
    if not CONFIG.ocr.dual_track_enabled:
        notes.append("双轨小字：已关闭（TCM_OCR_DUAL_TRACK=0），状态 not_run")
        return {"dual_track_status": "not_run", "dual_track_evidence": None,
                "dual_track_audit": None, "dual_track_run": False}
    try:
        out = run_dual_track(
            image_path, pid, blocks=blocks, mode=CONFIG.ocr.dual_track_mode,
            is_demo=rec.is_demo, engine=rec.engine, width=width, height=height,
            zoom=CONFIG.ocr.dual_track_zoom,
            crop_dir=(CONFIG.ocr.dual_track_crop_dir or None),
            max_groups=(CONFIG.ocr.dual_track_max_groups or None),
            cfg={'detector': getattr(CONFIG.ocr, 'dual_track_detector', 'stage5')})
    except Exception as exc:                       # 双轨异常绝不外溢
        notes.append(f"双轨小字：异常已隔离（{type(exc).__name__}），整页 OCR 结果不受影响；"
                     "状态 failed")
        return {"dual_track_status": "failed", "dual_track_evidence": None,
                "dual_track_audit": [{"kind": "entry_exception",
                                      "reason": type(exc).__name__}],
                "dual_track_run": True}

    status = out.get("status") or "failed"
    ev = out.get("evidence")
    sides = out.get("sides") or {}
    plan = out.get("plan") or {}
    reason = out.get("error") or ""
    if status == "completed":
        n = len(ev or [])
        notes.append(f"双轨小字：完成（搜索区域 {plan.get('regions', 0)} 个/"
                     f"{plan.get('source', '-')}，成对确认 {out.get('groups', 0)} 组，"
                     f"证据 {n} 条，分侧 {sides or '{}'}）")
    elif status == "partial":
        notes.append(f"双轨小字：部分完成（证据 {len(ev or [])} 条；局部失败见审计，"
                     f"整页 OCR 结果照常返回）")
    elif status == "failed":
        notes.append(f"双轨小字：整体失败（{reason or '未知原因'}），已保留整页 OCR 结果")
    else:
        skip = next((a.get("reason") for a in (out.get("audit") or [])
                     if a.get("kind") == "skip"), "")
        notes.append(f"双轨小字：已跳过（{skip or reason or '条件不满足'}）")
    return {"dual_track_status": status, "dual_track_evidence": ev,
            "dual_track_audit": out.get("audit") or [],
            "dual_track_run": bool(out.get("attempted"))}


def _sync_segment_text(segments, before, after, *, reviewed=False):
    """Apply edits only when each can be assigned unambiguously to one segment."""
    from difflib import SequenceMatcher
    if ''.join(s.get('text', '') for s in segments) != before:
        return False
    spans, offset = [], 0
    for segment in segments:
        end = offset + len(segment.get('text', ''))
        spans.append((offset, end)); offset = end
    edits = []
    for tag, start, end, new_start, new_end in SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        if tag == 'equal':
            continue
        matches = [i for i, (a, b) in enumerate(spans)
                   if a <= start and end <= b and (start < end or a < start < b)]
        if len(matches) != 1:
            return False
        edits.append((matches[0], start, end, after[new_start:new_end]))
    for i, start, end, replacement in reversed(edits):
        segment = segments[i]; a, _ = spans[i]
        segment['text'] = segment['text'][:start-a] + replacement + segment['text'][end-a:]
        segment['text_norm'] = normalize.normalize_text(segment['text'])
        if reviewed:
            segment['vlm_reviewed'] = True
    return ''.join(s.get('text', '') for s in segments) == after


def _apply_vlm_review(image_path, blocks, dual):
    if not CONFIG.ocr.vlm_review_enabled:
        return blocks, {"vlm_review_status": "not_run", "vlm_review_audit": None}
    try:
        from copy import deepcopy
        from .vertical import imread_unicode
        from .vlm_review import run_vlm_review
        image = imread_unicode(image_path)
        if image is None:
            raise ValueError("image unavailable")
        candidate = deepcopy(blocks)
        cfg = CONFIG.ocr
        status, audit = run_vlm_review(
            image, candidate, dual_track_evidence=dual.get("dual_track_evidence"),
            dual_track_audit=dual.get("dual_track_audit"),
            max_per_page=cfg.vlm_review_max_per_page, pad_x=cfg.vlm_review_pad_x,
            pad_y=cfg.vlm_review_pad_y, min_conf=cfg.vlm_review_min_conf,
            timeout=cfg.vlm_review_timeout, workers=cfg.vlm_review_workers,
            cache_dir=cfg.vlm_review_cache_dir)
        changes = {a["block_ref"]: a for a in audit if a["applied"]}
        updated = []
        for block in candidate:
            if block.block_ref in changes:
                a = changes[block.block_ref]
                if block.text != a["before_ocr"]:
                    raise ValueError("review target changed")
                if block.segments and not _sync_segment_text(block.segments, block.text, a['applied_ocr'], reviewed=True):
                    a.update(applied=False, applied_ocr=block.text, fallback_reason='segment_alignment_failed')
                    continue
                if not block.text_original:
                    block.text_original = block.text
                block.text = block.quote = a["applied_ocr"]
                block.text_norm = block.text
                block.source_hash = source_hash_of(block.page_id, block.line_id, block.bbox, block.text)
                updated.append(block)
        if updated and cfg.normalize_enabled:
            normalize.normalize_blocks(updated)
        return candidate, {"vlm_review_status": status, "vlm_review_audit": audit}
    except Exception:
        return blocks, {"vlm_review_status": "failed", "vlm_review_audit": []}


def run_ocr(image_path: str = "", page_id: Optional[str] = None,
            backend: Optional[str] = None) -> OCRResult:
    """OCR 流水线入口。

    输入：本地图像路径、可选 page_id、可选后端覆盖
    输出：OCRResult（真实识别时 engine=rapidocr / model_loaded=True / is_demo=False）
    异常：显式降级为示例数据并标注，绝不静默伪造识别结果。

    阶段七起，本入口同时挂双轨小字证据（`dual_track_status` / `dual_track_evidence`）：
    证据只做并列展示与核对，整页 blocks / tables / layout / 阅读顺序一律不动。
    """
    pid = page_id or new_page_id()
    notes: List[str] = []
    try:
        rec = _recognize_page(image_path, pid, backend)
        blocks = list(rec.blocks)
        notes.extend(rec.notes)

        width, height = rec.width, rec.height
        if not width or not height:
            width, height = _image_size(image_path)
        if not width or not height:
            notes.append("图像尺寸不可读：宽高记为 0，不硬编码")

        if rec.model_loaded:
            low = [b for b in blocks if float(b.conf or 0) < CONFIG.ocr.min_conf]
            blocks = [b for b in blocks if float(b.conf or 0) >= CONFIG.ocr.min_conf]
            if low:
                q = _write_review_queue(pid, image_path, low)
                notes.append(f"低置信过滤：剔除 {len(low)} 块（阈值 {CONFIG.ocr.min_conf}），"
                             f"已写入人工复核队列 {q}")

        split_child_bboxes = []
        if CONFIG.ocr.cross_column_split and not rec.is_demo and image_path:
            try:
                from .vertical import imread_unicode
                from .cross_column_split import split_cross_column_blocks
                image = imread_unicode(image_path)
                if image is None:
                    raise ValueError("图像不可读")
                blocks, audit = split_cross_column_blocks(image, blocks)
                adopted = [item for item in audit if item.get("adopted")]
                split_child_bboxes = [box for item in adopted for box in item.get("child_boxes", [])]
                if adopted:
                    absorbed = sum(len(item.get("absorbed_line_ids", [])) for item in adopted)
                    notes.append(f"跨栏宽框切分：{len(adopted)} 框拆分为 {2*len(adopted)} 子框（吸收碎框 {absorbed} 个）")
            except Exception as exc:
                notes.append(f"跨栏宽框切分：异常已隔离（{type(exc).__name__}）")

        blocks, lay, tables = _postprocess(blocks, pid, notes, is_demo=rec.is_demo,
                                           image_path=image_path)
        dual = _attach_dual_track(image_path, pid, blocks, rec, width, height, notes)
        if CONFIG.ocr.merge_jiazhu and not rec.is_demo and image_path and dual.get("dual_track_evidence"):
            try:
                from copy import deepcopy
                from .vertical import imread_unicode
                from .jiazhu_merge import select_verified_jiazhu_groups, splice_jiazhu_into_blocks
                image = imread_unicode(image_path)
                groups = select_verified_jiazhu_groups(image, dual["dual_track_evidence"])
                candidate = deepcopy(blocks)
                candidate, traces = splice_jiazhu_into_blocks(image, candidate, groups)
                if traces:
                    changed = [i for i, (old, new) in enumerate(zip(blocks, candidate))
                               if old.text != new.text]
                    updated = [candidate[i] for i in changed]
                    if CONFIG.ocr.correct_enabled:
                        updated, _ = correct.correct_blocks(updated)
                    if CONFIG.ocr.normalize_enabled:
                        updated = normalize.normalize_blocks(updated)
                    for i, block in zip(changed, updated):
                        blocks[i] = block
                    notes.append(f"双行夹注回插：{len(traces)} 块，{sum(len(t['groups']) for t in traces)} 组")
            except Exception as exc:
                notes.append(f"双行夹注回插：异常已隔离（{type(exc).__name__}）")
        deshowthrough_line_ids = set()
        if CONFIG.ocr.deshowthrough and not rec.is_demo and image_path:
            try:
                from copy import deepcopy
                from .vertical import imread_unicode
                from .deshowthrough import apply_deshowthrough
                image = imread_unicode(image_path)
                if image is None:
                    raise ValueError("图像不可读")
                candidate, traces = apply_deshowthrough(image, deepcopy(blocks))
                from .column_jiazhu import _cjk_count
                def protected(old, new):
                    x1, y1, x2, y2 = old.bbox
                    overlaps = any(x1 < box[2] and box[0] < x2 and y1 < box[3] and box[1] < y2
                                   for box in split_child_bboxes)
                    old_text, new_text = old.text or '', new.text or ''
                    punctuation = lambda text: sum(unicodedata.category(c).startswith('P') or c in '～~' for c in text)
                    return overlaps and (_cjk_count(new_text) < _cjk_count(old_text)
                                         or punctuation(new_text) > punctuation(old_text))
                changed = [i for i, (old, new) in enumerate(zip(blocks, candidate))
                           if old.text != new.text and not protected(old, new)]
                protected_ids = {old.line_id for old, new in zip(blocks, candidate)
                                 if old.text != new.text and protected(old, new)}
                line_ids = {t["line_id"] for t in traces
                            if t.get("line_id") and t["line_id"] not in protected_ids}
                updated = [candidate[i] for i in changed]
                if updated and CONFIG.ocr.correct_enabled:
                    updated, _ = correct.correct_blocks(updated)
                if updated and CONFIG.ocr.normalize_enabled:
                    updated = normalize.normalize_blocks(updated)
                for i, block in zip(changed, updated):
                    blocks[i] = block
                deshowthrough_line_ids = line_ids
                notes.append(f"透墨软抑制：{len(traces)} 块")
            except Exception as exc:
                notes.append(f"透墨软抑制：异常已隔离（{type(exc).__name__}）")
        if CONFIG.ocr.col_seg_jiazhu and not rec.is_demo and image_path:
            try:
                from copy import deepcopy
                from .vertical import imread_unicode
                from .column_jiazhu import apply_column_seg_jiazhu
                image = imread_unicode(image_path)
                if image is None:
                    raise ValueError("图像不可读")
                extra = (dict(deshowthrough=True, deshowthrough_line_ids=deshowthrough_line_ids)
                         if CONFIG.ocr.deshowthrough else {})
                candidate, traces = apply_column_seg_jiazhu(
                    image, deepcopy(blocks), scale=CONFIG.ocr.col_seg_jiazhu_scale,
                    thin_mode=CONFIG.ocr.col_seg_jiazhu_thin, **extra)
                changed = [i for i, (old, new) in enumerate(zip(blocks, candidate))
                           if old.text != new.text or old.segments != new.segments]
                updated = [candidate[i] for i in changed]
                if updated and CONFIG.ocr.correct_enabled:
                    segment_before = [block.text for block in updated]
                    updated, _ = correct.correct_blocks(updated)
                    for block, before in zip(updated, segment_before):
                        if block.segments and before != block.text and not _sync_segment_text(block.segments, before, block.text):
                            block.text = block.quote = before
                if updated and CONFIG.ocr.normalize_enabled:
                    updated = normalize.normalize_blocks(updated)
                for block in updated:
                    for segment in block.segments:
                        segment["text_norm"] = (normalize.normalize_text(segment["text"])
                                                if CONFIG.ocr.normalize_enabled else segment["text"])
                for i, block in zip(changed, updated):
                    blocks[i] = block
                notes.append(f"列内分段夹注重组：{len(traces)} 块（scale={CONFIG.ocr.col_seg_jiazhu_scale}, thin={CONFIG.ocr.col_seg_jiazhu_thin}）")
            except Exception as exc:
                notes.append(f"列内分段夹注重组：异常已隔离（{type(exc).__name__}）")
        blocks, vlm = _apply_vlm_review(image_path, blocks, dual)
        return OCRResult(
            page_id=pid, image_path=image_path, width=width, height=height,
            blocks=blocks, tables=tables, layout=lay,
            engine=rec.engine, model_loaded=rec.model_loaded, is_demo=rec.is_demo,
            source_hash=source_hash_of("ocr", pid, image_path, rec.engine),
            notes=notes + ([] if not rec.is_demo else [CONFIG.demo_badge]),
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            **dual, **vlm,
        )
    except Exception as exc:
        demo = load_demo_ocr(pid, image_path)
        return OCRResult(
            page_id=pid, image_path=image_path, width=demo.width, height=demo.height,
            blocks=demo.blocks, engine="stub", model_loaded=False, is_demo=True,
            source_hash=source_hash_of("ocr", pid, "fallback"),
            notes=[CONFIG.demo_badge, f"真实识别链路异常，显式降级：{type(exc).__name__}"],
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )


def run_demo(page_id: str = "DEMO-001") -> OCRResult:
    """显式走示例数据（前端「加载示例古籍页」按钮）。"""
    pid = page_id
    notes: List[str] = []
    blocks, lay, tables = _postprocess(load_demo_ocr(pid).blocks, pid, notes, is_demo=True)
    return OCRResult(
        page_id=pid, image_path="data/demo/demo_page.json",
        width=720, height=1000, blocks=blocks, tables=tables, layout=lay,
        engine="stub", model_loaded=False, is_demo=True,
        source_hash=source_hash_of("ocr", pid, "demo"),
        notes=[CONFIG.demo_badge] + notes,
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


def describe() -> dict:
    from .recognize import get_adapter
    adapter, notes = get_adapter()
    real = adapter.name == "rapidocr"
    return {
        "stage": "① 图像 → 文本",
        "backend": adapter.name,
        "model_loaded": real,
        "is_demo": not real,
        "badge": CONFIG.demo_badge if not real else "本地 OCR 已接入",
        "notes": notes,
        "todo": ["多模型投票", "小字夹注与眉批层级", "异体字表扩充"],
    }
