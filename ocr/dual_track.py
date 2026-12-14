# -*- coding: utf-8 -*-
"""ocr/dual_track.py —— 阶段 7：双轨小字框选 / 分轨复识接入整页 OCR 入口。

定位
----
双轨结果是**并列证据**，不替换正文：整页 OCR 的 blocks / tables / layout /
阅读顺序一律不动，本模块只在 OCRResult 上补两个字段
`dual_track_status` 与 `dual_track_evidence`（另加 `dual_track_run` 表示是否尝试过）。

链路（复用已冻结的阶段 4~6 实现，不另写一套检测）
-----------------------------------------------
  原图 + 整页 OCR blocks
    → 阶段 4 单页搜索区域（live: plan_page；replay: 冻结 search_regions.json）
    → 阶段 5 成对确认（dual_track_track.detect_page）
    → 阶段 6 精修（dual_track_refine.refine_group，含 final_validation）
    → 按侧判定：只有 `final_validation.ok` 且原图坐标有效的侧才送复识
    → 复识：裁原图 → cv2.resize(zoom) → np.rot90(90° 逆时针) → recognize_crop
    → 证据：组 ID / 区域 / 侧别 / 原图框 / 框选依据 / 文本 / 置信度 / 模型 / 单侧状态

单侧状态（evidence.side_status）
--------------------------------
  ok                 最终整框校验通过且原图坐标有效，已复识（text 可能为空）
  pending_validation 最终整框校验未通过 → 待核，不送复识，原因见 pending_reasons
  invalid_bbox       坐标非法 / 越界 → 待核，不送复识
  missing_side       该组只有一侧轨框
  recognize_error    送进复识但识别调用抛异常

状态枚举（dual_track_status）
----------------------------
  not_run    旧数据或本次未启用            evidence=None
  completed  正常完成（列表可为空=未检出）  evidence=list（可为 []）
  partial    部分区域完成，另有局部失败      evidence=已成功部分，失败位置进 audit
  failed     整体失败，保留整页 OCR          evidence=None
  skipped    因明确条件跳过                  evidence=None，原因进 audit
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ocr import stage8_core
from ocr.stage8_core import (
    _bbox_ok,
    _neighbor_bounds,
    _stage8_validate_lane,
    _stage8_ink_components,
    _ink_ids,
    _crossing_ink_ids,
    _stage8_pair_support,
    _stage8_support_without_rules,
    _outer_edge_rule_ids,
    _title_components,
    _stage8_tail_before_frame,
    _trailing_title_char_trim,
    _stage8_following_title_stop,
    _stage8_outer_rule,
    _stage8_frame_pullback,
    _stage8_review_lane,
)

ROOT = Path(__file__).resolve().parents[1]

S2 = ROOT / 'output' / 'dual_tracks' / 'stage2'
S3 = ROOT / 'output' / 'dual_tracks' / 'stage3'
S4 = ROOT / 'output' / 'dual_tracks' / 'stage4'

STATUSES = ('not_run', 'completed', 'partial', 'failed', 'skipped')
SIDE_STATUSES = ('ok', 'pending_validation', 'invalid_bbox', 'missing_side',
                 'recognize_error')

#: 证据记录的固定字段（顺序即报告与接口里的展示顺序）
EVIDENCE_FIELDS = (
    'evidence_id', 'group_id', 'page_id', 'region_id', 'region_source', 'side',
    'bbox', 'bbox_source', 'basis', 'text', 'conf', 'model', 'engine',
    'side_status', 'status_reason', 'crop', 'crop_path', 'crop_sha256',
    'rotation', 'crop_scale', 'pending_reasons', 'low_confidence',
    'fallback_source', 'group_bbox', 'region_bbox', 'ocr_blocks', 'review_evidence',
)

_DEFAULT_INK = {'seam_profile': {'config': {'ink_mask': {'block_size': 31, 'c': 14}}}}

_BOOK_STATS: Optional[Tuple[Any, Any]] = None


# --------------------------------------------------------------------- 小工具

def _load(p: Path) -> Any:
    return json.loads(p.read_text(encoding='utf-8'))


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def _contract() -> Dict[str, Any]:
    """阶段 2 契约（只用来取 ink_mask 参数）；缺失时用与 stage4 默认一致的参数。"""
    try:
        return _load(S2 / 'cross_stage_contract.json')
    except (OSError, ValueError):
        return dict(_DEFAULT_INK)


def _write_png(path: Path, image: Any) -> bool:
    """写 PNG：项目路径含中文，cv2.imwrite 在 Windows 上会静默失败，改用 imencode+tofile。"""
    import cv2
    ok, buf = cv2.imencode('.png', image)
    if not ok:
        return False
    buf.tofile(str(path))
    return Path(path).is_file()


def _book_reference() -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """书级 / 全局列宽参考（与阶段 4 同一口径，来自阶段 3 冻结版面，不是本页 GT）。

    取不到就返回 (None, None)：阶段 4 的 plan_page 允许缺省，区域照样产出，
    只是 `narrow_columns` 参考变弱，会在审计里记 `reference=missing`。
    """
    global _BOOK_STATS
    if _BOOK_STATS is not None:
        return _BOOK_STATS
    try:
        import statistics
        layouts = _load(S3 / 'frozen_layouts.json')
        by_book: Dict[str, Dict[str, Any]] = {}
        all_medians: List[float] = []
        for book in layouts['by_book']:
            pages = [r for r in layouts['pages'] if r['book'] == book
                     and r['status'] == 'ok' and r.get('cols')]
            medians = [statistics.median([c['width'] for c in r['cols']]) for r in pages]
            all_medians.extend(medians)
            by_book[book] = {'cols': sum(r['n_cols'] for r in pages),
                             'median_width': round(statistics.median(medians), 3)
                             if medians else None,
                             'pages': len(pages)}
        glob = {'cols': sum(v['cols'] for v in by_book.values()),
                'median_width': round(statistics.median(all_medians), 3)
                if all_medians else None}
        _BOOK_STATS = (by_book, glob)
    except (OSError, ValueError, KeyError):
        _BOOK_STATS = (None, None)
    return _BOOK_STATS


def _bbox_ints(bbox: Any) -> Optional[List[int]]:
    """转成半开区间的整数坐标；格式/数值不合法时返回 None（绝不抛异常）。

    `build_evidence` 在判定前就要把 bbox 写进证据，非数字坐标若直接 `int(float(v))`
    会让整页证据构造崩掉——单侧坏坐标不该拖垮另一侧。
    """
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        vals = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in vals):
        return None
    return [int(round(v)) for v in vals]


def _crop_read(image: Any, bbox: Sequence[int], zoom: float = 1.0,
               min_conf: float = 0.15) -> Tuple[str, float, Dict[str, Any]]:
    """与 ocr/small_columns_attach._read 完全相同的裁图方式。

    竖排小字：裁原图框 → 可选 cv2.resize(CUBIC) 放大 → np.rot90 逆时针 → recognize_crop。
    不改预处理、不改阈值，保证与既有小字实验同一口径。
    """
    import cv2
    import numpy as np
    from ocr.recognize import recognize_crop

    x, y, X, Y = (int(round(float(v))) for v in bbox)
    h, w = image.shape[:2]
    # 不静默裁剪：越界就报错，交给调用方记 invalid_bbox（上一版 min/max 会把 81 裁成 80）
    if x < 0 or y < 0 or X > w or Y > h:
        raise ValueError(f'bbox_out_of_bounds: {[x, y, X, Y]} vs {[w, h]}')
    info: Dict[str, Any] = {'clip': [x, y, X, Y], 'rotation': 90, 'zoom': zoom}
    if X <= x or Y <= y:
        raise ValueError(f'empty_crop: {[x, y, X, Y]}')
    crop = image[y:Y, x:X]
    if zoom and float(zoom) != 1.0:
        crop = cv2.resize(crop, None, fx=float(zoom), fy=float(zoom),
                          interpolation=cv2.INTER_CUBIC)
    rot = np.ascontiguousarray(np.rot90(crop))
    info['crop_shape'] = [int(rot.shape[1]), int(rot.shape[0])]
    info['crop_png'] = rot
    text, conf = recognize_crop(rot, min_conf=min_conf)
    return text, float(conf), info


# ------------------------------------------------------------------ 单页上下文

def _book_of(page_id: str, image_path: str) -> str:
    """书级参考用哪本书：优先 `书/page_N` 形式的 page_id，否则退回图片所在目录名。

    生产通道的 page_id 是时间戳（`P2026…`），不含书名；若只用 page_id 取书，
    书级列宽参考会静默失效，同一张图会因 page_id 不同而算出不同的区域尺度。
    """
    if '/page_' in (page_id or ''):
        return page_id.split('/page_')[0]
    try:
        return Path(image_path).parent.name
    except (TypeError, ValueError):
        return ''


def _live_context(image: Any, image_path: str, page_id: str) -> Dict[str, Any]:
    """阶段 4 单页搜索：与 tools/dual_track_stage4_run.py:run_page 同一调用顺序。"""
    import cv2
    from dual_track_search import DEFAULT_CONFIG as S4_CFG, plan_page
    from ocr.vertical import page_layout

    h, w = image.shape[:2]
    lay = page_layout(image_path)
    bw = cv2.adaptiveThreshold(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 255,
                               cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 14)
    book, glob = _book_reference()
    book_name = _book_of(page_id, image_path)
    plan = plan_page(page_id, image_path, bw, (w, h), lay['halves'], lay['cols'],
                     S4_CFG, (book or {}).get(book_name), glob)
    d = plan.to_dict()
    return {
        'plan_source': 'live_stage4_plan_page',
        'book': book_name,
        'regions': d['regions'],
        'page_scale': d['page_scale'],
        'rule_lines': d['rule_lines'],
        'halves': d['halves'],
        'status': d['status'],
        'status_reason': d['status_reason'],
        'coverage': d['coverage'],
        'reference': 'stage3_frozen_layouts' if (book or {}).get(book_name) else 'missing',
    }


def _frozen_context(page_id: str, image: Any) -> Dict[str, Any]:
    """冻结回放：直接读阶段 4 search_regions.json 的该页（用于与在线结果对照）。"""
    payload = _load(S4 / 'search_regions.json')
    page = next((p for p in payload['pages'] if p['page_id'] == page_id), None)
    if page is None:
        raise KeyError(f'page not found in stage4 search_regions: {page_id}')
    return {
        'plan_source': 'frozen_stage4_search_regions',
        'regions': page.get('regions') or [],
        'page_scale': page.get('page_scale') or {},
        'rule_lines': page.get('rule_lines') or [],
        'halves': page.get('halves') or [],
        'status': page.get('status'),
        'status_reason': page.get('status_reason'),
        'coverage': page.get('coverage'),
        'reference': 'frozen',
    }


# -------------------------------------------------------------------- 证据构造

def _basis(record: Dict[str, Any], side: str) -> Dict[str, Any]:
    """框选依据：来源区域 + 尺度 + 接纳字形数 + 补笔 + 校验状态。"""
    s = (record.get('sides') or {}).get(side) or {}
    fv = s.get('final_validation') or {}
    sup = s.get('supplement') or {}
    edge = s.get('edge') or {}
    return {
        'lane': side,
        'region_id': record.get('region_id'),
        'region_source': record.get('region_source'),
        'scale_used': record.get('scale_used'),
        'validation_status': fv.get('status'),
        'validation_reason': fv.get('reason'),
        'flags': list(s.get('flags') or []),
        'edge_notes': [n.get('kind') for n in (edge.get('notes') or [])],
        'accepted_glyphs': len(s.get('accepted_glyphs') or []),
        'excluded_glyphs': len(s.get('excluded_glyphs') or []),
        'supplement_head': len((sup.get('head') or {}).get('accepted') or []),
        'supplement_tail': len((sup.get('tail') or {}).get('accepted') or []),
        'stage5_confirmed_span': record.get('confirmed_span'),
        'joint': ((record.get('sides') or {}).get(side) or {}).get(
            'final_validation', {}).get('joint_source'),
        'boundary_review': ((record.get('sides') or {}).get(side) or {}).get(
            'boundary_review'),
    }


def _overlapping_blocks(bbox: Sequence[int], blocks: Sequence[Any],
                        limit: int = 6) -> List[str]:
    out: List[str] = []
    for b in blocks or []:
        bb = getattr(b, 'bbox', None)
        if not bb or len(bb) < 4:
            continue
        if (min(bbox[2], bb[2]) - max(bbox[0], bb[0]) <= 0
                or min(bbox[3], bb[3]) - max(bbox[1], bb[1]) <= 0):
            continue
        out.append(getattr(b, 'block_ref', '') or getattr(b, 'line_id', ''))
        if len(out) >= limit:
            break
    return out


def build_evidence(records: Sequence[Dict[str, Any]], *,
                   image: Any, page_id: str, width: int, height: int,
                   recognizer: Optional[Callable[..., Tuple[str, float, Dict[str, Any]]]] = None,
                   crop_dir: Optional[Path] = None, zoom: float = 1.0,
                   blocks: Sequence[Any] = (),
                   rule_mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """按侧判定 → 复识 → 证据。**纯函数式**：不做检测，只消费 stage6 记录。

    records 里每条是 refine_group 的返回结构；返回
    {evidence, audit, side_counts, failed_groups}。
    """
    recognizer = recognizer or _crop_read
    evidence: List[Dict[str, Any]] = []
    audit: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    failed_groups: List[Dict[str, Any]] = []
    crop_dir = Path(crop_dir) if crop_dir else None
    if crop_dir is not None:
        if not crop_dir.is_absolute():
            crop_dir = ROOT / crop_dir
        crop_dir.mkdir(parents=True, exist_ok=True)

    for rec in records:
        gid = rec.get('group_id')
        region_bbox = (rec.get('region_bbox') or rec.get('region_box')
                       or (rec.get('before') or {}).get('group_bbox'))
        sides = rec.get('sides') or {}
        for side in ('right', 'left'):
            s = sides.get(side)
            bbox = (s or {}).get('bbox_after')
            if not s or not bbox:
                evidence.append({
                    'evidence_id': f'{gid}:{side}', 'group_id': gid,
                    'page_id': page_id, 'region_id': rec.get('region_id'),
                    'region_source': rec.get('region_source'), 'side': side,
                    'bbox': None, 'bbox_source': None, 'basis': _basis(rec, side),
                    'text': '', 'conf': None, 'model': '', 'engine': '',
                    'side_status': 'missing_side',
                    'status_reason': '该组只有单侧轨框',
                    'crop': None, 'crop_path': None, 'crop_sha256': None,
                    'rotation': 90, 'crop_scale': zoom,
                    'pending_reasons': list(rec.get('pending_reasons') or []),
                    'low_confidence': bool(rec.get('low_confidence')),
                    'fallback_source': rec.get('region_source'),
                    'group_bbox': (rec.get('after') or {}).get('group_bbox'),
                    'region_bbox': region_bbox, 'ocr_blocks': [],
                    'review_evidence': None,
                })
                counts['missing_side'] = counts.get('missing_side', 0) + 1
                continue

            fv = s.get('final_validation') or {}
            ok = bool(fv.get('ok'))
            valid, why = _bbox_ok(bbox, width, height)
            ints = _bbox_ints(bbox)
            item = {
                'evidence_id': f'{gid}:{side}', 'group_id': gid, 'page_id': page_id,
                'region_id': rec.get('region_id'),
                'region_source': rec.get('region_source'), 'side': side,
                'bbox': ints,
                'bbox_source': ('refined' if ints is not None else None) if ok else 'tentative',
                'basis': _basis(rec, side),
                'text': '', 'conf': None, 'model': '', 'engine': '',
                'side_status': 'ok', 'status_reason': '',
                'crop': None, 'crop_path': None, 'crop_sha256': None,
                'rotation': 90, 'crop_scale': zoom,
                'pending_reasons': list(s.get('pending_reasons') or []),
                'low_confidence': bool(rec.get('low_confidence')),
                'fallback_source': rec.get('region_source'),
                'group_bbox': (rec.get('after') or {}).get('group_bbox'),
                'region_bbox': region_bbox,
                'ocr_blocks': _overlapping_blocks(ints, blocks) if ints else [],
                'review_evidence': None,
            }
            if not ok:
                item['side_status'] = 'pending_validation'
                item['status_reason'] = (fv.get('reason') or 'final_validation_not_ok')
                rv = fv.get('boundary_review') or {}
                if rv:
                    H = float((rec.get('scale_used') or {}).get('H') or 21)
                    img_path = _write_review_image(
                        image, item['bbox'] or bbox, crop_dir, gid, side, H)
                    item['review_evidence'] = {
                        'kind': 'pending_side_original_crop',
                        'original_bbox': rv.get('before'),
                        'reviewed_bbox': rv.get('after'),
                        'actions': rv.get('actions') or [],
                        'unresolved': rv.get('unresolved') or [],
                        'reason': item['status_reason'],
                        'image_path': img_path,
                    }
                    if rule_mask is not None and valid:
                        rule_evidence = _write_rule_evidence(
                            image, rule_mask, ints, crop_dir, gid, side, H,
                            rv.get('unresolved') or ())
                        if rule_evidence:
                            item['review_evidence']['rule_mask_review'] = rule_evidence
                audit.append({'kind': 'side_pending', 'group_id': gid, 'side': side,
                              'reason': item['status_reason'],
                              'validation_status': fv.get('status'),
                              'fallback_to_tentative': bool(fv.get('fallback_to_tentative')),
                              'bbox': ints})
            elif not valid:
                item['side_status'] = 'invalid_bbox'
                item['status_reason'] = why
                audit.append({'kind': 'side_invalid_bbox', 'group_id': gid,
                              'side': side, 'reason': why, 'bbox': ints,
                              'bbox_raw': repr(bbox)[:120]})
            else:
                try:
                    text, conf, info = recognizer(image, item['bbox'], zoom)
                    item['text'] = text or ''
                    item['conf'] = round(float(conf), 4) if conf else 0.0
                    item['crop'] = info.get('clip')
                    item['crop_sha256'] = (info.get('crop_sha256')
                                           or (_sha256_bytes(info['crop_png'].tobytes())
                                               if info.get('crop_png') is not None else None))
                    item['rotation'] = int(info.get('rotation', 90))
                    item['crop_scale'] = float(info.get('zoom', zoom))
                    if not item['text']:
                        audit.append({'kind': 'empty_reading', 'group_id': gid,
                                      'side': side, 'bbox': item['bbox']})
                except Exception as exc:                        # 单侧失败不影响另一侧
                    item['side_status'] = 'recognize_error'
                    item['status_reason'] = f'{type(exc).__name__}'
                    audit.append({'kind': 'recognize_error', 'group_id': gid,
                                  'side': side, 'reason': type(exc).__name__,
                                  'bbox': item['bbox']})
                else:
                    # 裁图落盘是**证据附属物**，写不出来只降级证据，不改判定
                    if crop_dir is not None and info.get('crop_png') is not None:
                        try:
                            p = crop_dir / (f'{_safe(gid)}_{_sha256_bytes(gid.encode())}'
                                            f'_{side}.png')
                            if _write_png(p, info['crop_png']):
                                item['crop_path'] = _rel(p)
                            else:
                                audit.append({'kind': 'crop_write_failed', 'group_id': gid,
                                              'side': side, 'reason': 'imencode_or_io'})
                        except Exception as exc:
                            audit.append({'kind': 'crop_write_failed', 'group_id': gid,
                                          'side': side, 'reason': type(exc).__name__})
            counts[item['side_status']] = counts.get(item['side_status'], 0) + 1
            evidence.append(item)

        statuses = {e['side_status'] for e in evidence if e['group_id'] == gid}
        if statuses and statuses <= {'pending_validation', 'invalid_bbox', 'missing_side'}:
            failed_groups.append({'group_id': gid, 'sides': sorted(statuses),
                                  'region_id': rec.get('region_id')})
    return {'evidence': evidence, 'audit': audit, 'side_counts': counts,
            'failed_groups': failed_groups}


def item_bbox(bbox: Sequence[Any]) -> List[int]:
    return [int(round(float(v))) for v in bbox]


def _rel(p: Path) -> str:
    """尽量给相对路径（便于报告引用）；不在项目内则原样返回绝对路径。"""
    try:
        return str(Path(p).resolve().relative_to(ROOT)).replace('\\', '/')
    except (ValueError, OSError):
        return str(p)


def _safe(text: str) -> str:
    """文件名用 ASCII 安全字符：非 ASCII（如书名）折叠成下划线，避免跨平台编码坑。"""
    out = ''.join(c if (c.isascii() and (c.isalnum() or c in '-_.')) else '_'
                  for c in str(text))
    while '__' in out:
        out = out.replace('__', '_')
    return out.strip('_') or 'item'


def _write_review_image(image: Any, bbox: Sequence[int], crop_dir: Optional[Path],
                        gid: str, side: str, H: float) -> Optional[str]:
    """待核侧的原图证据：框上下左右各留一个字高，不做任何增强/改写。"""
    if crop_dir is None:
        return None
    try:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        pad = max(6, int(round(H)))
        x0, y0 = max(0, x1 - pad), max(0, y1 - pad)
        X, Y = min(image.shape[1], x2 + pad), min(image.shape[0], y2 + pad)
        if X <= x0 or Y <= y0:
            return None
        key = _sha256_bytes(gid.encode())
        p = Path(crop_dir) / f'review_{_safe(gid)}_{key}_{side}.png'
        if _write_png(p, image[y0:Y, x0:X]):
            return _rel(p)
    except Exception:
        return None
    return None


def _write_rule_evidence(image: Any, rule_mask: np.ndarray, bbox: Sequence[int],
                         crop_dir: Optional[Path], gid: str, side: str, H: float,
                         unresolved: Sequence[str]) -> Optional[Dict[str, Any]]:
    """输出与原图同坐标的栏线掩膜取证，保留待核判定。"""
    from dual_track_fix.ruling import masked_crop

    x1, y1, x2, y2 = bbox
    pad = max(6, round(H))
    rows, cols = rule_mask.shape
    near = {}
    for edge, y in (('head', y1), ('tail', y2)):
        if f'cut_{edge}' in unresolved:
            y0, y_stop = max(0, y - pad), min(rows, y + pad)
            near[edge] = int(rule_mask[y0:y_stop, x1:x2].sum())
    if not any(near.values()):
        return None
    context = [max(0, x1 - pad), max(0, y1 - pad),
               min(cols, x2 + pad), min(rows, y2 + pad)]
    a, b, c, d = context
    mask = rule_mask[b:d, a:c]
    result = {'status': 'needs_glyph_review', 'crop_bbox': context,
              'lane_bbox': list(bbox), 'rule_pixels_near_edges': near,
              'marked_pixels': int(mask.sum()), 'mask_path': None,
              'masked_crop_path': None}
    if crop_dir is None:
        return result
    try:
        edited = masked_crop(image[b:d, a:c], mask)
        if edited is None:
            return result
        crop, pixels = edited
        output = crop_dir / 'rule_masks'
        output.mkdir(parents=True, exist_ok=True)
        key = f'{_safe(gid)}_{_sha256_bytes(gid.encode())}_{side}'
        for field, content in (('mask_path', pixels), ('masked_crop_path', crop)):
            path = output / f'{key}_{field}.png'
            if _write_png(path, content):
                result[field] = _rel(path)
    except Exception:
        return result  # 图像附件遇到 I/O 错误时，保留坐标及已知证据。
    return result


def _fill_model(evidence: List[Dict[str, Any]], engine: str) -> None:
    from ocr.recognize import rec_model_name
    name = rec_model_name()
    for e in evidence:
        e['model'] = name if e['side_status'] == 'ok' else ''
        e['engine'] = engine if e['side_status'] == 'ok' else ''


# ---------------------------------------------------------------------- 主入口


def _stage8_record(group: Dict[str, Any], region_box: Sequence[int],
                   ink: Optional[np.ndarray] = None,
                   segs: Optional[Sequence[Any]] = None,
                   nb: Optional[Dict[str, Any]] = None,
                   components: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                   following: Sequence[Dict[str, Any]] = ()
                   ) -> Dict[str, Any]:
    return stage8_core._stage8_record(
        group, region_box, ink, segs, nb, components, following,
        review_lane=_stage8_review_lane, validate_lane=_stage8_validate_lane)


def run_dual_track(image_path: str, page_id: str, *, blocks: Sequence[Any] = (),
                   mode: Optional[str] = None, is_demo: bool = False,
                   engine: str = 'rapidocr', width: int = 0, height: int = 0,
                   recognizer: Optional[Callable[..., Any]] = None,
                   crop_dir: Optional[Path] = None, zoom: float = 1.0,
                   max_groups: Optional[int] = None,
                   cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """整页 → 双轨证据。**永不抛异常**，失败一律降级为 status=failed/skipped。

    返回 {'status', 'evidence', 'attempted', 'audit', 'groups', 'timing_s', ...}
    """
    t0 = time.time()
    out: Dict[str, Any] = {'status': 'not_run', 'evidence': None, 'attempted': False,
                           'audit': [], 'groups': 0, 'sides': {}, 'timing_s': 0.0,
                           'plan': None, 'error': ''}
    cfg = cfg or {}
    mode = (mode or cfg.get('mode') or 'auto').strip().lower()

    def done(status: str, evidence=None, **kw) -> Dict[str, Any]:
        out.update(status=status, evidence=evidence, **kw)
        out['timing_s'] = round(time.time() - t0, 3)
        return out

    if mode == 'off':
        out['audit'].append({'kind': 'skip', 'reason': 'mode_off',
                             'detail': 'TCM_OCR_DUAL_TRACK_MODE=off'})
        return done('not_run')
    if is_demo or engine == 'stub':
        out['audit'].append({'kind': 'skip', 'reason': 'demo_or_stub_page',
                             'detail': f'engine={engine}, is_demo={is_demo}'})
        return done('skipped')
    if not image_path or not Path(image_path).is_file():
        out['audit'].append({'kind': 'skip', 'reason': 'image_missing',
                             'detail': image_path or '(empty)'})
        return done('skipped')

    try:
        from ocr.vertical import imread_unicode
        image = imread_unicode(image_path)
    except Exception as exc:
        return done('failed', error=f'{type(exc).__name__}: image_read')
    if image is None:
        return done('failed', error='image_unreadable')
    h, w = image.shape[:2]
    width, height = width or w, height or h
    out['attempted'] = True          # 从这里往后才算「真的跑过」（失败也算跑过）

    try:
        ctx = (_frozen_context(page_id, image) if mode == 'replay'
               else _live_context(image, image_path, page_id))
    except Exception as exc:
        out['audit'].append({'kind': 'stage4_failed', 'reason': type(exc).__name__,
                             'detail': str(exc)[:200]})
        return done('failed', error=f'{type(exc).__name__}: stage4_plan')
    out['plan'] = {'source': ctx['plan_source'], 'status': ctx.get('status'),
                   'regions': len(ctx['regions']), 'reference': ctx.get('reference')}

    groups: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    group_errors: List[Dict[str, Any]] = []
    try:
        from dual_track_track import (DEFAULT_CONFIG as S5_CFG, PageInput,
                                      detect_page, page_ink, rule_segments_for_region)
        contract = _contract()
        page = PageInput(page_id=page_id, image_path=image_path,
                         image_sha256=_sha256_file(Path(image_path)),
                         image_size=[w, h], halves=ctx['halves'],
                         regions=ctx['regions'], page_scale=ctx['page_scale'],
                         rule_lines=ctx['rule_lines'], audit={})
        ink = page_ink(image, contract)
        detector = str((cfg.get('detector') or 'stage5')).strip().lower()
        out['plan']['detector'] = detector
        if detector in ('stage8', 'stage8-v1', 'slot'):
            # 阶段八修正版：列槽周期切分 + 子框裁到槽内 + 按墨迹收紧 x
            # 列内检测仍复用 ocr.small_columns.propose_in_column；
            # 参数一律来自 dual_track_fix.settings（与跑批同一份来源）。
            import cv2
            from dual_track_fix.detect import detect as detect_stage8
            from dual_track_fix.settings import detect_options, effective_options
            H8 = float((ctx.get('page_scale') or {}).get('H') or 20)
            eff = effective_options({**(cfg.get('stage8') or {}), 'detector': detector})
            out['plan']['effective'] = eff
            gray8 = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
            d8 = detect_stage8(image, page_id, H8, options=detect_options(eff), gray=gray8)
            ink_components = _stage8_ink_components(ink)
            groups = stage8_core.select_stage8_groups(
                d8, ink, ink_components, H8, gray8, ctx.get('page_scale'), out['audit'])
            # 列槽即区域，追加到 ctx['regions'] 供阶段 6 查 region bbox
            ctx['regions'] = list(d8['regions']) + list(ctx['regions'])
            out['groups'] = len(groups)
            out['plan']['stage5_status'] = 'stage8_v1'
            out['plan']['slot_audit'] = [
                {'action': a.get('action'), 'pitch': a.get('pitch'),
                 'n_cut': a.get('n_cut')} for a in (d8.get('slot_audit') or [])]
        else:
            det = detect_page(page, ink, S5_CFG, contract)
            groups = det['groups']
            out['groups'] = len(groups)
            out['plan']['stage5_status'] = det.get('status')
    except Exception as exc:
        out['audit'].append({'kind': 'stage5_failed', 'reason': type(exc).__name__,
                             'detail': str(exc)[:200]})
        return done('failed', error=f'{type(exc).__name__}: stage5_detect')

    if max_groups is not None and len(groups) > max_groups:
        out['audit'].append({'kind': 'truncated', 'kept': int(max_groups),
                             'dropped': len(groups) - int(max_groups)})
        groups = groups[:int(max_groups)]

    try:
        from dual_track_refine import DEFAULT_CONFIG as S6_CFG, refine_group
        from dual_track_track.inputs import Bundle  # noqa: F401  (保持导入路径一致)
        s6 = cfg.get('refine') or S6_CFG
        region_by_id = {r.get('region_id'): r for r in ctx['regions']}
        refine_fn = refine_group
        if detector in ('stage8', 'stage8-v1', 'slot'):
            by_group_top = sorted(groups, key=lambda g: g['group_bbox'][1])

            def refine_fn(group, region_box, ink, segments, _cfg, bounds):
                rules = [(x1, y1, x2, y2) for x1, x2, y1, y2 in segments]
                following = [g for g in by_group_top
                             if g['group_bbox'][1] > group['group_bbox'][1]]
                return _stage8_record(group, region_box, ink, rules, bounds, ink_components,
                                      following)
        for g in sorted(groups, key=lambda x: (x['group_bbox'] or [0, 0, 0, 0])[1]):
            reg = region_by_id.get(g['region_id'])
            if reg is None:
                group_errors.append({'group_id': g['group_id'],
                                     'reason': 'region_missing'})
                continue
            try:
                segs = rule_segments_for_region(ctx['rule_lines'], reg['bbox'])
                nb = _neighbor_bounds(g, groups, reg['bbox'])
                rec = refine_fn(g, reg['bbox'], ink, segs, s6, nb)
                rec['neighbor_bounds'] = nb
                rec['region_bbox'] = list(reg['bbox'])
                rec['scale_used'] = g.get('scale_used')
                rec['confirmed_span'] = g.get('confirmed_span')
                records.append(rec)
            except Exception as exc:
                group_errors.append({'group_id': g['group_id'],
                                     'reason': f'{type(exc).__name__}',
                                     'region_id': reg.get('region_id')})
    except Exception as exc:
        out['audit'].append({'kind': 'stage6_failed', 'reason': type(exc).__name__,
                             'detail': str(exc)[:200]})
        return done('failed', error=f'{type(exc).__name__}: stage6_refine')

    rule_mask = None
    if detector in ('stage8', 'stage8-v1', 'slot') and any(r['low_confidence'] for r in records):
        from dual_track_fix.ruling import ruling_mask

        rule_mask = ruling_mask(ink, H8, *ink_components)
    built = build_evidence(records, image=image, page_id=page_id, width=width,
                           height=height, recognizer=recognizer, crop_dir=crop_dir,
                           zoom=zoom, blocks=blocks, rule_mask=rule_mask)
    evidence = built['evidence']
    _fill_model(evidence, engine)
    audit = out['audit'] + built['audit'] + [
        {'kind': 'group_failed', 'reason': e.get('reason'),
         'group_id': e.get('group_id'), 'region_id': e.get('region_id')}
        for e in group_errors]
    out['sides'] = built['side_counts']
    out['group_errors'] = group_errors

    # ---- 状态按**实际结果**判定（stage7-v2） --------------------------------
    # 候选（组）一个都没有：正常完成，列表为空，不是失败。
    # 有候选但一条精修记录都没有：所有候选都因处理异常失败 → failed + None。
    # 有精修记录但没有任何合格侧、且确实发生过异常（精修或复识）：同样 failed + None。
    # 除此之外只要有异常 → partial + 已成功证据；无异常 → completed + 全部证据。
    ok_sides = sum(1 for e in evidence if e['side_status'] == 'ok')
    side_errors = int(built['side_counts'].get('recognize_error', 0))
    had_exception = bool(group_errors) or side_errors > 0

    if not groups:
        return done('completed', [], audit=audit)
    if not records:
        out['error'] = 'all_groups_refine_failed'
        return done('failed', None, audit=audit)
    if had_exception and ok_sides == 0:
        out['error'] = 'no_usable_side_after_exception'
        return done('failed', None, audit=audit)
    if had_exception:
        return done('partial', evidence, audit=audit)
    return done('completed', evidence, audit=audit)
