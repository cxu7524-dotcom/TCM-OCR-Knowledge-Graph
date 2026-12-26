# -*- coding: utf-8 -*-
"""
ocr/pipeline.py —— ① 图像 → 带 bbox 的 OCRResult（真实链路）

默认真实页采用 H1-v2。原有 legacy 链路为本地 ONNX OCR 推理 → 低置信过滤 + 人工复核队列 → 版面列聚类 / 阅读顺序
      → 繁简异体归一化 → 方剂表 bbox 行列还原 → OCRResult

与阶段一的区别：
  - 宽高取自真实图像，不再硬编码 720×1000；
  - model_loaded / is_demo 由识别适配层如实给出，不静默伪造；
  - H1-v2 失败明确报错，示例入口与旧路径保持独立。
"""

from __future__ import annotations

import json
import unicodedata
from copy import deepcopy
from datetime import datetime
from typing import List, Optional

from app.config import CONFIG
from app.demo import load_demo_ocr
from app.schemas import Block, OCRResult, source_hash_of

from . import correct, layout, normalize, score, table
from .dual_track import run_dual_track
from .recognize import RecognizeResult, _image_size, recognize
from .routing import H1_ENGINE, H1_MODEL, configured_engine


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
        segmented = {b.block_ref or b.line_id: b.text for b in blocks if b.segments}
        blocks, corrections = correct.correct_blocks(blocks)
        for b in blocks:
            if b.segments:
                before = segmented[b.block_ref or b.line_id]
                if b.text != before and not _sync_segment_text(b.segments, before, b.text):
                    b.text = b.quote = before
                    b.source_hash = source_hash_of(b.page_id, b.line_id, b.bbox, before)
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
    for b in blocks:
        for segment in b.segments or []:
            segment['text_norm'] = (normalize.normalize_text(segment['text'])
                                    if CONFIG.ocr.normalize_enabled else segment['text'])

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
                       width: int, height: int, notes: List[str], *, detector=None) -> dict:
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
            cfg={'detector': detector or getattr(CONFIG.ocr, 'dual_track_detector', 'stage5')})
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


def _mixed_mode():
    mode = str(getattr(CONFIG.ocr, "mixed_columns", "off") or "off").strip().lower()
    return mode if mode in {"off", "shadow", "on"} else "off"


def _mixed_eligible(mode, rec, image_path, blocks, lay, tables):
    cfg = CONFIG.ocr
    return (mode != "off" and cfg.dual_track_enabled
            and str(cfg.dual_track_mode or "auto").strip().lower() != "off"
            and cfg.col_seg_jiazhu and not cfg.merge_jiazhu
            and not rec.is_demo and rec.model_loaded and bool(image_path) and bool(blocks)
            and lay.direction == "vertical-rtl" and not tables
            and not any(b.kind == "table_cell" for b in blocks))


def _validate_mixed_blocks(original, candidate, audit, width, height):
    """Validate the page transaction against the fusion source mapping."""
    import math

    def box(value):
        if (not isinstance(value, (list, tuple)) or len(value) != 4
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) for v in value)
                or not (0 <= value[0] < value[2] <= width
                        and 0 <= value[1] < value[3] <= height)):
            raise ValueError("invalid box")
        return value

    if not isinstance(candidate, list) or any(not isinstance(b, Block) for b in candidate):
        raise ValueError("invalid block list")
    refs = [b.block_ref for b in original]
    if (any(not isinstance(ref, str) or not ref for ref in refs)
            or len(set(refs)) != len(refs)
            or len({b.page_id for b in original}) != 1):
        raise ValueError("invalid source references")
    adopted = {}
    claimed = set()
    for row in audit:
        if row.get('adopted') is not True:
            continue
        indices = row.get('source_indices')
        if (not isinstance(indices, list) or not indices
                or any(type(i) is not int or i < 0 or i >= len(original) for i in indices)
                or indices != sorted(set(indices)) or claimed.intersection(indices)
                or row.get('source_refs') != [refs[i] for i in indices]
                or row.get('target_ref') != refs[indices[0]]):
            raise ValueError("invalid audit mapping")
        if len(indices) > 2 or indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError("invalid source order")
        claimed.update(indices)
        adopted[indices[0]] = (indices, row)
    removed = {i for indices, _ in adopted.values() for i in indices[1:]}
    retained = [i for i in range(len(original)) if i not in removed]
    if len(candidate) != len(retained):
        raise ValueError("invalid block list")
    referenced = {b.parent_block_ref for b in original if b.parent_block_ref}
    for i, new in zip(retained, candidate):
        old = original[i]
        entry = adopted.get(i)
        if entry is None:
            if new != old:
                raise ValueError("unaudited change")
            continue
        indices, row = entry
        if new.validate() or not isinstance(new.text, str) or not isinstance(new.quote, str) or not isinstance(new.text_norm, str):
            raise ValueError("invalid block")
        box(new.bbox)
        if new.segments:
            if any(not isinstance(s, dict) or not isinstance(s.get('text'), str) for s in new.segments):
                raise ValueError("invalid segments")
            if ''.join(s['text'] for s in new.segments) != new.text:
                raise ValueError("segment text mismatch")
            for segment in new.segments:
                box(segment.get('bbox'))
        sources = [original[j] for j in indices]
        if any(b.kind != 'paragraph' or b.parent_block_ref or b.evidence_role
               or b.block_ref in referenced
               or any(s.get('vlm_reviewed') for s in b.segments if isinstance(s, dict))
               for b in sources):
            raise ValueError("protected block")
        if any(b.page_id != old.page_id for b in sources):
            raise ValueError("cross-page source")
        if any(b.col_id != old.col_id for b in sources):
            # Only the upstream two-lane transaction can join distinct column
            # IDs. Its physical-width and ruling checks apply to unaligned
            # narrow owners; independently verify the recorded lane geometry.
            bounds = [box(b.bbox) for b in sources]
            ids = [b.col_id for b in sources]
            groups = row.get('group_ids')
            if (len(sources) != 2 or any(type(c) is not int for c in ids)
                    or abs(ids[0] - ids[1]) != 1
                    or not isinstance(groups, list) or not groups
                    or any(g is None for g in groups)):
                raise ValueError("cross-column source")
            left, right = sorted(bounds, key=lambda b: b[0])
            span = max(b[2] for b in bounds) - min(b[0] for b in bounds)
            overlap = max(0, min(left[2], right[2]) - max(left[0], right[0]))
            if (max(b[2] - b[0] for b in bounds) > .75 * span
                    or overlap >= .7 * min(b[2] - b[0] for b in bounds)):
                raise ValueError("cross-column source")
            for group in groups:
                lanes = [s for s in new.segments if s.get('group_id') == group
                         and s.get('seg_type') in ('dual_left', 'dual_right')]
                if len(lanes) != 2 or {s['seg_type'] for s in lanes} != {'dual_left', 'dual_right'}:
                    raise ValueError("invalid lane evidence")
                lane_boxes = {s['seg_type']: box(s.get('bbox')) for s in lanes}
                centers = {side: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                           for side, b in lane_boxes.items()}
                def contains(b, point):
                    return b[0] <= point[0] <= b[2] and b[1] <= point[1] <= b[3]
                if not (contains(left, centers['dual_left']) and contains(right, centers['dual_right'])
                        and centers['dual_left'][0] < centers['dual_right'][0]):
                    raise ValueError("invalid lane evidence")
        for key in ('page_id', 'line_id', 'block_ref', 'col_id', 'reading_order',
                    'kind', 'parent_block_ref', 'evidence_role', 'evidence_status',
                    'evidence_engine', 'conf'):
            if getattr(old, key) != getattr(new, key):
                raise ValueError("changed block identity")
        expected_original = ''.join(b.text_original or b.text for b in sources)
        if new.text_original != expected_original:
            raise ValueError("changed source text")
        if new.validate() or not isinstance(new.text, str) or not new.text.strip() or new.quote != new.text:
            raise ValueError("invalid text")
        bounds = [box(b.bbox) for b in sources]
        union = [min(b[0] for b in bounds), min(b[1] for b in bounds),
                 max(b[2] for b in bounds), max(b[3] for b in bounds)]
        nb = box(new.bbox)
        if (nb[0] > union[0] or nb[1] > union[1] or nb[2] < union[2] or nb[3] < union[3]
                or nb[0] < union[0] - max(20, union[2] - union[0]) * .5
                or nb[2] > union[2] + max(20, union[2] - union[0]) * .5
                or nb[1] < union[1] - max(20, union[3] - union[1]) * .5
                or nb[3] > union[3] + max(20, union[3] - union[1]) * .5):
            raise ValueError("invalid expansion")
        for j, other in enumerate(original):
            if j not in indices:
                ob = box(other.bbox)
                # Subtract the actual source rectangles, not their bounding
                # union: gaps between sources are newly occupied too.
                fragments = [[max(nb[0], ob[0]), max(nb[1], ob[1]),
                              min(nb[2], ob[2]), min(nb[3], ob[3])]]
                for source in bounds:
                    remainder = []
                    for x1, y1, x2, y2 in fragments:
                        ix1, iy1 = max(x1, source[0]), max(y1, source[1])
                        ix2, iy2 = min(x2, source[2]), min(y2, source[3])
                        if ix1 >= ix2 or iy1 >= iy2:
                            remainder.append([x1, y1, x2, y2])
                        else:
                            remainder.extend([[x1, y1, ix1, y2], [ix2, y1, x2, y2],
                                              [ix1, y1, ix2, iy1], [ix1, iy2, ix2, y2]])
                    fragments = remainder
                if any(x2 - x1 > 4 and y2 - y1 > 4 for x1, y1, x2, y2 in fragments):
                    raise ValueError("neighbor block conflict")
        if not new.segments or any(not isinstance(s, dict) or not isinstance(s.get('text'), str) for s in new.segments):
            raise ValueError("invalid segments")
        if ''.join(s['text'] for s in new.segments) != new.text:
            raise ValueError("segment text mismatch")
        for segment in new.segments:
            sb = box(segment.get('bbox'))
            if sb[0] < nb[0] or sb[1] < nb[1] or sb[2] > nb[2] or sb[3] > nb[3]:
                raise ValueError("segment outside block")
        # Conversion is outward so no source pixels are lost.
        new.bbox = [math.floor(nb[0]), math.floor(nb[1]), math.ceil(nb[2]), math.ceil(nb[3])]
        for segment in new.segments:
            sb = segment['bbox']
            segment['bbox'] = [math.floor(sb[0]), math.floor(sb[1]), math.ceil(sb[2]), math.ceil(sb[3])]
            segment['text_norm'] = (normalize.normalize_text(segment['text'])
                                    if CONFIG.ocr.normalize_enabled else segment['text'])
        new.text_norm = normalize.normalize_text(new.text) if CONFIG.ocr.normalize_enabled else new.text
        new.source_hash = source_hash_of(new.page_id, new.line_id, new.bbox, new.text)
    remaining_refs = {b.block_ref for b in candidate}
    if any(b.parent_block_ref and b.parent_block_ref not in remaining_refs for b in candidate):
        raise ValueError("dangling reference")

def _mixed_source_snapshot(block):
    """Keep only source fields, with JSON-safe segment metadata and no media paths."""
    import math

    def clean(value):
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()
                    if isinstance(key, str) and not any(
                        token in key.lower() for token in ('path', 'image', 'img', 'base64'))}
        return None

    return {key: clean(getattr(block, key)) for key in
            ('block_ref', 'bbox', 'line_id', 'text', 'text_original',
             'segments', 'reading_order', 'col_id')}


def _annotate_mixed_sources(original, candidate, audit):
    """Attach provenance only after the transaction mapping has been validated."""
    by_ref = {block.block_ref: block for block in candidate}
    used_ids = set()
    # Unchanged blocks can already carry IDs; generated IDs must not collide.
    targets = {row['target_ref'] for row in audit if row.get('adopted') is True}
    for block in candidate:
        if block.block_ref not in targets:
            for segment in block.segments or []:
                if isinstance(segment, dict) and segment.get('segment_id'):
                    used_ids.add(segment['segment_id'])
    for row in audit:
        if row.get('adopted') is not True:
            continue
        sources = [original[i] for i in row['source_indices']]
        block = by_ref[row['target_ref']]
        if len(sources) == 1 and block == sources[0]:
            continue
        row['source_snapshots'] = [_mixed_source_snapshot(source) for source in sources]
        seen = set()
        groups = {}
        for index, segment in enumerate(block.segments):
            refs = segment.get('source_refs')
            if refs is not None and (not isinstance(refs, list) or not refs
                    or any(ref not in row['source_refs'] for ref in refs)):
                raise ValueError('invalid segment sources')
            key = (segment.get('seg_type'), tuple(segment['bbox']), segment['text'])
            if key in seen:
                raise ValueError('duplicate segment')
            seen.add(key)
            sid = segment.get('segment_id') or f"{block.block_ref}:mixed:{index}"
            if not isinstance(sid, str) or not sid or sid in used_ids:
                raise ValueError('duplicate segment')
            used_ids.add(sid)
            segment['segment_id'] = sid
            segment['parent_block_ref'] = block.block_ref
            segment['source_refs'] = list(refs if refs is not None else row['source_refs'])
            segment['main_span_id'] = None
            if segment.get('seg_type') in ('dual_right', 'dual_left') and segment.get('group_id'):
                groups.setdefault(segment['group_id'], []).append((index, segment))
        for lanes in groups.values():
            if len(lanes) > 2:
                raise ValueError('duplicate segment')
            if len(lanes) != 2:
                continue
            (ri, right), (li, left) = lanes
            if (right['seg_type'] != 'dual_right' or left['seg_type'] != 'dual_left'
                    or right['bbox'][0] <= left['bbox'][0]):
                raise ValueError('invalid segment order')
            if li != ri + 1 or ri == 0 or len(sources) != 1:
                continue
            previous = block.segments[ri - 1]
            if previous.get('seg_type') != 'large':
                continue
            pb, rb, lb = previous['bbox'], right['bbox'], left['bbox']
            top = min(rb[1], lb[1])
            gap = top - pb[3]
            # Any other band in this interval makes the predecessor ambiguous.
            intervening = any(
                j not in (ri - 1, ri, li)
                and other['bbox'][1] < max(rb[3], lb[3])
                and other['bbox'][3] > pb[1]
                for j, other in enumerate(block.segments))
            if (not intervening and 0 <= gap <= max(10, pb[2] - pb[0])
                    and max(rb[1], lb[1]) < min(rb[3], lb[3])
                    and all(max(pb[0], b[0]) < min(pb[2], b[2]) for b in (rb, lb))):
                right['main_span_id'] = left['main_span_id'] = previous['segment_id']


def _apply_mixed_columns(image_path, blocks, lay, dual, mode, width, height, notes):
    try:
        from .vertical import imread_unicode
        from .mixed_column_fusion import fuse_mixed_columns
        image = imread_unicode(image_path)
        if image is None:
            raise ValueError("image unavailable")
        candidate, audit = fuse_mixed_columns(
            image, deepcopy(blocks), deepcopy(dual.get("dual_track_evidence") or []),
            max_calls=max(0, int(CONFIG.ocr.mixed_columns_max_calls)),
            max_seconds=max(0., float(CONFIG.ocr.mixed_columns_max_seconds)))
        if not isinstance(audit, list) or any(not isinstance(a, dict) for a in audit):
            raise ValueError("invalid audit")
        _validate_mixed_blocks(blocks, candidate, audit, width, height)
        _annotate_mixed_sources(blocks, candidate, audit)
        if mode == "on":
            candidate_layout = deepcopy(lay)
            layout.sync_layout_cols(candidate, candidate_layout)
            blocks, lay = candidate, candidate_layout
        records = [{"kind": "mixed_columns", "mode": mode, "detail": item} for item in audit]
        records.append({"kind": "mixed_columns", "mode": mode, "status": "committed" if mode == "on" else "shadow"})
        notes.append(f"混合列实验：{mode}，审计 {len(audit)} 条")
    except Exception as exc:
        safe_reasons = {"invalid box", "invalid block list", "invalid source references",
                        "invalid audit mapping", "invalid source order", "invalid block",
                        "invalid segments", "segment text mismatch", "unaudited change",
                        "protected block", "cross-page source", "cross-column source",
                        "invalid lane evidence", "changed block identity", "changed source text",
                        "invalid text", "invalid expansion", "neighbor block conflict",
                        "segment outside block", "dangling reference", "invalid audit",
                        "invalid segment sources", "duplicate segment", "invalid segment order"}
        reason = str(exc) if type(exc) is ValueError and str(exc) in safe_reasons else type(exc).__name__
        records = [{"kind": "mixed_columns", "mode": mode, "status": "fallback", "reason": reason}]
        notes.append(f"混合列实验：异常已隔离（{type(exc).__name__}），保留正文")
    dual["dual_track_audit"] = list(dual.get("dual_track_audit") or []) + records
    return blocks, lay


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


def _recover_split_group(block, after):
    """Repair one false right/left split corroborated by the original column OCR."""
    from copy import deepcopy
    from difflib import SequenceMatcher

    segments = block.segments
    before = block.text
    original = block.text_original
    if not original or ''.join(s.get('text', '') for s in segments) != before:
        return None
    replacements = {(a, b): (c, d) for tag, a, b, c, d in
                    SequenceMatcher(None, before, after, autojunk=False).get_opcodes() if tag == 'replace'}
    offset = 0
    for i, (right, left) in enumerate(zip(segments, segments[1:])):
        start = offset
        offset += len(right['text'])
        extent = replacements.get((start, offset + len(left['text'])))
        if (extent is None or right.get('seg_type') != 'dual_right' or left.get('seg_type') != 'dual_left'
                or not right.get('group_id') or right['group_id'] != left.get('group_id')):
            continue
        scores = [s.get('conf') for s in (right, left)]
        if any(not isinstance(c, (float, int)) for c in scores) or min(scores) >= .70:
            continue
        a, b = extent
        proposed = after[a:b]
        window = after[max(0, a-2):b+2]
        if (len(proposed) >= len(right['text']) + len(left['text'])
                or len(window) - len(proposed) < 2 or original.count(window) != 1
                or (a == 0 and not original.startswith(window)) or (b == len(after) and not original.endswith(window))):
            continue
        boxes = [s.get('bbox') or [] for s in (right, left)]
        if any(len(box) != 4 for box in boxes):
            continue
        r, l = boxes
        if l[0] >= r[0] or min(l[3], r[3]) <= max(l[1], r[1]):
            continue
        bbox = [min(l[0], r[0]), min(l[1], r[1]), max(l[2], r[2]), max(l[3], r[3])]
        merged = dict(seg_type='large', alignment='center', group_id=None, bbox=bbox,
                      text=right['text'] + left['text'], conf=min(scores))
        trial = deepcopy(segments)
        trial[i:i+2] = [merged]
        if _sync_segment_text(trial, before, after, reviewed=True):
            for order, segment in enumerate(trial):
                segment['order'] = order
            block.segments = trial
            return {'group_id': right['group_id'], 'original_segments': [right, left], 'text': proposed}
    return None


def _apply_vlm_audit(candidate, audit):
    changes = {a["block_ref"]: a for a in audit if a["applied"] and a.get("has_writable_block") is not False}
    updated = []
    for block in candidate:
        if block.block_ref in changes:
            a = changes[block.block_ref]
            if block.text != a["before_ocr"]:
                raise ValueError("review target changed")
            if block.segments and not _sync_segment_text(block.segments, block.text, a['applied_ocr'], reviewed=True):
                repair = _recover_split_group(block, a['applied_ocr'])
                if repair is None:
                    a.update(applied=False, applied_ocr=block.text, fallback_reason='segment_alignment_failed')
                    for op in a.get('character_operations', []):
                        op.update(applied=False, reason='segment_alignment_failed')
                    continue
                a['segment_repair'] = repair
            if not block.text_original:
                block.text_original = block.text
            block.text = block.quote = a["applied_ocr"]
            block.text_norm = block.text
            block.source_hash = source_hash_of(block.page_id, block.line_id, block.bbox, block.text)
            updated.append(block)
    if updated and CONFIG.ocr.normalize_enabled:
        normalize.normalize_blocks(updated)


def _review_detection_cols(detections):
    """Return eligible detector boxes, or None to retain legacy layout probing."""
    import math
    result = []
    for det in detections or []:
        if not isinstance(det, dict) or det.get('status') not in ('empty', 'low'):
            continue
        try:
            score = float(det.get('score'))
            box = [float(v) for v in det.get('bbox', ())]
        except (TypeError, ValueError):
            continue
        if (math.isfinite(score) and .8 <= score <= 1 and len(box) == 4
                and all(math.isfinite(v) for v in box)
                and 0 <= box[0] < box[2] and 0 <= box[1] < box[3]):
            result.append(det)
    return result or None


def _apply_vlm_review(image_path, blocks, dual, detections=None):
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
            image, candidate, layout_cols=_review_detection_cols(detections), dual_track_evidence=dual.get("dual_track_evidence"),
            dual_track_audit=dual.get("dual_track_audit"),
            max_per_page=min(max(0, int(cfg.vlm_review_max_per_page)), 8), pad_x=cfg.vlm_review_pad_x,
            pad_y=cfg.vlm_review_pad_y, min_conf=cfg.vlm_review_min_conf,
            timeout=cfg.vlm_review_timeout, workers=cfg.vlm_review_workers,
            cache_dir=cfg.vlm_review_cache_dir)
        _apply_vlm_audit(candidate, audit)
        return candidate, {"vlm_review_status": status, "vlm_review_audit": audit}
    except Exception:
        return blocks, {"vlm_review_status": "failed", "vlm_review_audit": []}



def review_ocr_with_vlm(ocr_result: OCRResult, image_path: str, *, transport=None, extra_suspects=None, prompt_mode='guided', protected_block_refs=None, max_per_page=None, confirmed_block_refs=None, skip_human_confirmed=True, layout_cols=None) -> OCRResult:
    """按需对高风险块进行 Tier-2 定点复核。"""
    from copy import deepcopy
    from .vertical import imread_unicode
    from .vlm_review import run_vlm_review

    candidate = deepcopy(ocr_result)
    image = imread_unicode(image_path)
    if image is None:
        raise ValueError("image unavailable")
    cfg = CONFIG.ocr
    status, audit = run_vlm_review(
        image, candidate.blocks, layout_cols=layout_cols if layout_cols is not None else _review_detection_cols(candidate.detections), confirmed_block_refs=confirmed_block_refs, skip_human_confirmed=skip_human_confirmed, dual_track_evidence=candidate.dual_track_evidence,
        dual_track_audit=candidate.dual_track_audit,
        max_per_page=min(max(0, int(cfg.vlm_review_max_per_page if max_per_page is None else max_per_page)), 8), protected_block_refs=protected_block_refs, pad_x=cfg.vlm_review_pad_x,
        pad_y=cfg.vlm_review_pad_y, min_conf=cfg.vlm_review_min_conf,
        timeout=cfg.vlm_review_timeout, workers=cfg.vlm_review_workers,
        cache_dir=cfg.vlm_review_cache_dir, transport=transport, extra_suspects=extra_suspects, prompt_mode=prompt_mode)
    _apply_vlm_audit(candidate.blocks, audit)
    candidate.vlm_review_status, candidate.vlm_review_audit = status, audit
    if status in ("completed", "partial"):
        applied_count = sum(1 for a in audit if a.get("applied"))
        candidate.notes.append(
            f"视觉大模型定点复核（Tier-2）：核验 {len(audit)} 块，采纳 {applied_count} 块"
            if audit else "视觉大模型定点复核（Tier-2）：本页无高风险疑难块，保持本地识别结果")
        pending = sum(1 for a in audit if a.get("requires_manual_review"))
        if pending:
            candidate.notes[-1] += f"，待人工确认 {pending} 块"
        candidate.source_hash = source_hash_of(candidate.page_id, image_path, status,
                                               *[b.source_hash for b in candidate.blocks])
        candidate.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return candidate

def run_ocr(image_path: str = "", page_id: Optional[str] = None,
            backend: Optional[str] = None, *, layout_config=None) -> OCRResult:
    """OCR 流水线入口。

    输入：本地图像路径、可选 page_id、可选后端覆盖
    真实图像默认走 H1-v2，blocks 只含可靠正文半叶，分区证据见 layout.detail。
    可用 TCM_OCR_LAYOUT_ENGINE 显式选 legacy 或 v2。示例页沿用原流程。
    """
    pid = page_id or new_page_id()
    mode = configured_engine(backend)
    if mode == H1_ENGINE and image_path and CONFIG.ocr.backend != "stub":
        from .h1_v2.page import consume_page
        return consume_page(image_path, pid)
    if mode == "v2" and image_path:
        from pathlib import Path
        from .recognize import get_adapter
        if Path(image_path).is_file() and (backend or CONFIG.ocr.backend or "rapidocr").lower() != "stub":
            adapter, reasons = get_adapter(backend)
            if adapter.name == "rapidocr" and adapter.available():
                from .layout_v2_ocr import consume_page
                return consume_page(image_path, pid, layout_config, _write_review_queue, reasons)
            # Preserve the original backend fallback, with explicit engine provenance.
            result = _legacy_ocr(image_path, pid, backend)
            result.notes.append("Layout V2 未执行，后端不可用或解析为 stub，沿用 legacy")
            return result
    return _legacy_ocr(image_path, pid, backend)


def _legacy_ocr(image_path, pid, backend):
    from copy import deepcopy
    notes: List[str] = []
    try:
        rec = _recognize_page(image_path, pid, backend)
        blocks = list(rec.blocks)
        detections = deepcopy(getattr(rec, "detections", []) or [])
        notes.extend(rec.notes)
        det_halves = getattr(rec, "det_halves", None) or {}
        deim_halves = {h for h, b in det_halves.items() if str(b).startswith("ndlocr_deimv2")}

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

        if CONFIG.ocr.col_seg_jiazhu and detections and not rec.is_demo and image_path:
            try:
                from .vertical import imread_unicode
                image = imread_unicode(image_path)
                if image is None:
                    raise ValueError("图像不可读")
            except Exception as exc:
                image = None
                notes.append(f"检测恢复读取图像：异常已隔离（{type(exc).__name__}）")
            if image is not None:
                for stage, label in (("ruling", "界行恢复"), ("segments", "检测分段恢复")):
                    try:
                        if stage == "ruling":
                            from .ruling_recovery import recover_rulings as recover
                        else:
                            from .detection_recovery import recover_segments as recover
                        recovered = recover(image, deepcopy(blocks), deepcopy(detections))
                        if not isinstance(recovered, list) or any(not isinstance(b, Block) for b in recovered):
                            raise TypeError("恢复结果必须是 Block 列表")
                        blocks = recovered
                    except Exception as exc:
                        notes.append(f"{label}：异常已隔离（{type(exc).__name__}）")

        split_child_bboxes = []
        if CONFIG.ocr.cross_column_split and not rec.is_demo and image_path:
            try:
                from .vertical import imread_unicode
                from .cross_column_split import split_cross_column_blocks
                image = imread_unicode(image_path)
                if image is None:
                    raise ValueError("图像不可读")
                candidate, audit = split_cross_column_blocks(image, deepcopy(blocks))
                protected = [b for b in blocks if b.segments]
                if any(b not in candidate for b in protected):
                    notes.append("跨栏宽框切分：保留已有分段，跳过本次切分")
                    candidate, audit = blocks, []
                blocks = candidate
                adopted = [item for item in audit if item.get("adopted")]
                split_child_bboxes = [box for item in adopted for box in item.get("child_boxes", [])]
                if adopted:
                    absorbed = sum(len(item.get("absorbed_line_ids", [])) for item in adopted)
                    notes.append(f"跨栏宽框切分：{len(adopted)} 框拆分为 {2*len(adopted)} 子框（吸收碎框 {absorbed} 个）")
            except Exception as exc:
                notes.append(f"跨栏宽框切分：异常已隔离（{type(exc).__name__}）")

        if CONFIG.ocr.col_seg_jiazhu and not rec.is_demo and image_path:
            try:
                from .vertical import imread_unicode
                from .ruled_columns import repair_ruled_columns
                image = imread_unicode(image_path)
                if image is not None:
                    blocks, repairs = repair_ruled_columns(image, blocks, scale=CONFIG.ocr.col_seg_jiazhu_scale,
                                                           thin_mode=CONFIG.ocr.col_seg_jiazhu_thin)
                    adopted = sum(item['adopted'] for item in repairs)
                    if repairs:
                        notes.append(f"界行正文重组：候选 {len(repairs)} 栏，采纳 {adopted} 栏")
            except Exception as exc:
                notes.append(f"界行正文重组：异常已隔离（{type(exc).__name__}）")

        pre_layout_blocks = (deepcopy(blocks)
                             if CONFIG.ocr.deim_jiazhu_pair and CONFIG.ocr.col_seg_jiazhu
                             and not rec.is_demo and bool(deim_halves) else None)
        blocks, lay, tables = _postprocess(blocks, pid, notes, is_demo=rec.is_demo,
                                           image_path=image_path)
        mixed_mode = _mixed_mode()
        mixed_enabled = _mixed_eligible(mixed_mode, rec, image_path, blocks, lay, tables)
        # A single detector pass cannot supply both legacy Stage 5 review evidence
        # and Stage 8 experiment evidence. Preserve the existing review in that case.
        review_conflict = (mixed_enabled and CONFIG.ocr.vlm_review_enabled
                           and str(getattr(CONFIG.ocr, "dual_track_detector", "stage5")).strip().lower() != "stage8")
        if review_conflict:
            mixed_enabled = False
        if mixed_enabled:
            dual = _attach_dual_track(image_path, pid, blocks, rec, width, height, notes, detector="stage8")
        else:
            dual = _attach_dual_track(image_path, pid, blocks, rec, width, height, notes)
        legacy_review_dual = dict(dual)
        if review_conflict:
            dual["dual_track_audit"] = list(dual.get("dual_track_audit") or []) + [
                {"kind": "mixed_columns", "mode": mixed_mode, "status": "skipped", "reason": "legacy_vlm_detector"}]
            notes.append("混合列实验：保留原有 VLM 双轨证据，本页跳过")
        # Experimental Stage 8 evidence must not silently drive the existing review.
        review_dual = (dict(dual, dual_track_evidence=None, dual_track_audit=None)
                       if mixed_enabled and str(getattr(CONFIG.ocr, "dual_track_detector", "stage5")).lower() != "stage8"
                       else legacy_review_dual)
        if CONFIG.ocr.merge_jiazhu and not rec.is_demo and image_path and dual.get("dual_track_evidence"):
            try:
                from .vertical import imread_unicode
                from .jiazhu_merge import select_verified_jiazhu_groups, splice_jiazhu_into_blocks
                image = imread_unicode(image_path)
                groups = select_verified_jiazhu_groups(image, dual["dual_track_evidence"])
                eligible = [i for i, block in enumerate(blocks) if not block.segments]
                originals = [blocks[i] for i in eligible]
                candidate, traces = splice_jiazhu_into_blocks(image, deepcopy(originals), groups)
                if traces:
                    changed = [i for i, (old, new) in enumerate(zip(originals, candidate))
                               if old.text != new.text]
                    updated = [candidate[i] for i in changed]
                    if CONFIG.ocr.correct_enabled:
                        updated, _ = correct.correct_blocks(updated)
                    if CONFIG.ocr.normalize_enabled:
                        updated = normalize.normalize_blocks(updated)
                    for i, block in zip(changed, updated):
                        blocks[eligible[i]] = block
                    notes.append(f"双行夹注回插：{len(traces)} 块，{sum(len(t['groups']) for t in traces)} 组")
            except Exception as exc:
                notes.append(f"双行夹注回插：异常已隔离（{type(exc).__name__}）")
        deshowthrough_line_ids = set()
        if CONFIG.ocr.deshowthrough and not rec.is_demo and image_path:
            try:
                from .vertical import imread_unicode
                from .deshowthrough import apply_deshowthrough
                image = imread_unicode(image_path)
                if image is None:
                    raise ValueError("图像不可读")
                candidate, traces = apply_deshowthrough(image, deepcopy(blocks))
                from .column_jiazhu import _cjk_count
                def protected(old, new):
                    if old.segments:
                        return True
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
        if CONFIG.ocr.deim_jiazhu_pair and CONFIG.ocr.col_seg_jiazhu and not rec.is_demo and image_path and bool(deim_halves):
            try:
                from .vertical import imread_unicode
                from .deim_jiazhu_pair import apply_deim_jiazhu_pair
                image = imread_unicode(image_path)
                if image is None:
                    raise ValueError("图像不可读")
                extra = (dict(deshowthrough=True, deshowthrough_line_ids=deshowthrough_line_ids)
                         if CONFIG.ocr.deshowthrough else {})
                candidate, pair_traces = apply_deim_jiazhu_pair(
                    image, deepcopy(blocks), pre_layout_blocks=pre_layout_blocks, allowed_halves=deim_halves,
                    scale=CONFIG.ocr.col_seg_jiazhu_scale,
                    thin_mode=CONFIG.ocr.col_seg_jiazhu_thin, **extra)
                adopted_traces = [t for t in pair_traces if t.get("adopted")]
                if adopted_traces:
                    adopted_ids = {t["pair_line_ids"][0] for t in adopted_traces if t.get("pair_line_ids")}
                    changed = [i for i, b in enumerate(candidate) if b.line_id in adopted_ids and b.segments]
                    updated = [candidate[i] for i in changed]
                    if updated and CONFIG.ocr.correct_enabled:
                        segment_before = [b.text for b in updated]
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
                        candidate[i] = block
                    blocks = candidate
                    layout.sync_layout_cols(blocks, lay)
                notes.append(f"DEIMv2 同栏夹注合栏重组：候选 {len(pair_traces)} 组，采纳 {len(adopted_traces)} 组，回退 {len(pair_traces) - len(adopted_traces)} 组")
            except Exception as exc:
                notes.append(f"DEIMv2 同栏夹注合栏重组：异常已隔离（{type(exc).__name__}）")
        if CONFIG.ocr.col_seg_jiazhu and not rec.is_demo and image_path:
            try:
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
        if mixed_enabled:
            blocks, lay = _apply_mixed_columns(image_path, blocks, lay, dual, mixed_mode, width, height, notes)
        # Legacy evidence is an independent option and may feed pre-existing
        # review. The new post-review analysis must not change its inputs.
        if CONFIG.ocr.character_coverage_enabled and not rec.is_demo and image_path:
            try:
                from .character_coverage import inspect_page_segments
                from .vertical import imread_unicode
                flagged, calls = inspect_page_segments(
                    imread_unicode(image_path), blocks,
                    reread=CONFIG.ocr.character_reread_enabled,
                    alternative_model=CONFIG.ocr.character_alt_model,
                    max_areas=CONFIG.ocr.character_max_areas,
                    max_calls=CONFIG.ocr.character_max_calls,
                    max_seconds=CONFIG.ocr.character_max_seconds)
                notes.append(f"字符完整度：疑似漏字 {flagged} 段，局部重识别 {calls} 次（仅证据）")
            except Exception as exc:
                notes.append(f"字符完整度：异常已隔离（{type(exc).__name__}）")
        if detections:
            blocks, vlm = _apply_vlm_review(image_path, blocks, review_dual, detections)
        else:
            blocks, vlm = _apply_vlm_review(image_path, blocks, review_dual)
        character_analysis = None
        if ((CONFIG.ocr.character_regions_enabled or CONFIG.ocr.character_count_enabled
             or CONFIG.ocr.character_alignment_enabled)
                and not rec.is_demo and image_path):
            try:
                from .character_coverage import inspect_character_regions
                from .vertical import imread_unicode
                character_analysis = inspect_character_regions(
                    imread_unicode(image_path), blocks, lay.direction,
                    count=CONFIG.ocr.character_count_enabled,
                    align=CONFIG.ocr.character_alignment_enabled,
                    ctc_budget=max(0,min(40,CONFIG.ocr.character_ctc_budget)),
                    ctc_seconds=max(0.,min(30.,CONFIG.ocr.character_ctc_seconds)))
                character_analysis["source"] = "initial_ocr_snapshot"
            except Exception as exc:
                notes.append(f"字符检查区域：分析不可用（{type(exc).__name__}）")

        layout.sync_layout_cols(blocks, lay)
        return OCRResult(
            page_id=pid, image_path=image_path, width=width, height=height,
            blocks=blocks, detections=detections, tables=tables, layout=lay,
            engine=rec.engine, model_loaded=rec.model_loaded, is_demo=rec.is_demo,
            source_hash=source_hash_of("ocr", pid, image_path, rec.engine),
            notes=notes + ([] if not rec.is_demo else [CONFIG.demo_badge]),
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            character_analysis=character_analysis,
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
    layout.sync_layout_cols(blocks, lay)
    return OCRResult(
        page_id=pid, image_path="data/demo/demo_page.json",
        width=720, height=1000, blocks=blocks, tables=tables, layout=lay,
        engine="stub", model_loaded=False, is_demo=True,
        source_hash=source_hash_of("ocr", pid, "demo"),
        notes=[CONFIG.demo_badge] + notes,
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


def describe() -> dict:
    if configured_engine() == H1_ENGINE:
        from .h1_v2.runtime import check_files, H1Error
        try:
            check_files()
            notes = ["本地文件可用，首张真实页面按需加载模型。"]
        except H1Error as exc:
            notes = [str(exc)]
        return dict(stage="① 图像 → 文本", backend=H1_ENGINE, model_loaded=False,
                    is_demo=False, badge=H1_MODEL, notes=notes, todo=[])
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
