"""Geometric isolation of bordered body text and upper margin notes."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from app.config import CONFIG
from app.schemas import Block, source_hash_of
from .clean_column import clean_body_crop
from .recognize import RecognizeResult, _box_to_bbox, _resolve_rapid_det_model, det_backend_name, resolve_det_model, resolve_rec_model
from .vertical import imread_unicode, split_spread


def rotate_ccw90(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(img, 1))


def map_box_from_ccw90(box: Any, orig_w: int) -> List[List[float]]:
    return [[float(orig_w - 1) - float(p[1]), float(p[0])] for p in box]


def _infer_body_crop(crop: np.ndarray, infer_fn, rotate_det: bool):
    if not rotate_det and det_backend_name().startswith("ndlocr_deimv2"):
        owner = getattr(infer_fn, "__self__", None)
        if owner is not None and callable(getattr(owner, "infer_deim", None)):
            deim_res = owner.infer_deim(crop, skip_if_table=False)
            if deim_res is not None:
                return deim_res, "ndlocr_deimv2"
    if not rotate_det:
        return infer_fn(crop), "rapidocr"
    orig_w = int(crop.shape[1])
    rot = rotate_ccw90(crop)
    owner = getattr(infer_fn, "__self__", None)
    if (owner is not None and callable(getattr(owner, "detect_boxes", None))
            and callable(getattr(owner, "recognize_boxes", None))):
        det_boxes_rot = owner.detect_boxes(rot)
        mapped = [map_box_from_ccw90(b, orig_w) for b in det_boxes_rot]
        return owner.recognize_boxes(crop, mapped), "rapidocr"
    raw_rot = infer_fn(rot)
    return ([(map_box_from_ccw90(box, orig_w), text, conf)
             for box, text, conf in (raw_rot or [])], "rapidocr")


def _find_spread_split_x(binary: np.ndarray, lines: np.ndarray, h: int, w: int) -> int:
    """Find a gutter supported by page margins or by a gap in both borders."""
    start, end = int(w * .40), int(w * .60)
    # A binding shadow can be dark rather than a low-ink valley.  Require it
    # to extend into both outer margins, away from body columns and borders.
    top = np.mean(binary[int(h * .04):int(h * .12)] != 0, axis=0)
    bottom = np.mean(binary[int(h * .92):int(h * .98)] != 0, axis=0)
    shadow = np.minimum(top, bottom) > .65
    runs = np.flatnonzero(np.diff(np.r_[False, shadow[start:end], False])) + start
    candidates = [(a, b) for a, b in zip(runs[::2], runs[1::2])
                  if max(2, int(w * .002)) <= b - a <= w * .025]
    if candidates:
        a, b = min(candidates, key=lambda run: abs((run[0] + run[1]) / 2 - w / 2))
        return int((a + b) // 2)

    # Both upper and lower horizontal frame lines should stop at the gutter.
    upper = np.any(lines[int(h * .04):int(h * .45)] != 0, axis=0)
    lower = np.any(lines[int(h * .55):int(h * .98)] != 0, axis=0)
    covered = upper | lower
    runs = np.flatnonzero(np.diff(np.r_[False, ~covered[start:end], False])) + start
    candidates = [(a, b) for a, b in zip(runs[::2], runs[1::2])
                  if b - a >= max(4, int(w * .01)) and a > start and b < end
                  and upper[a - 1] and lower[a - 1] and upper[b] and lower[b]]
    if candidates:
        a, b = max(candidates, key=lambda run: run[1] - run[0])
        return int((a + b) // 2)
    return w // 2


def detect_body_frames(img: np.ndarray) -> List[Dict[str, Any]]:
    if img is None or not isinstance(img, np.ndarray) or img.size == 0 or img.ndim not in (2, 3):
        return []
    h, w = img.shape[:2]
    if not h or not w:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, 31, 15)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 6), 1))
    lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    if w >= h * .98:
        split_x = _find_spread_split_x(binary, lines, h, w)
        regions = [("R", split_x, w), ("L", 0, split_x)]
    else:
        regions = [("ALL", 0, w)]
    frames = []
    for half, hx0, hx1 in regions:
        hw = hx1 - hx0
        region = lines[:, hx0:hx1]
        proj = np.count_nonzero(region, axis=1)
        tops = np.flatnonzero(proj[int(h * .04):int(h * .45) + 1] > hw * .35) + int(h * .04)
        bottoms = np.flatnonzero(proj[int(h * .55):min(h, int(h * .98) + 1)] > hw * .35) + int(h * .55)
        if not len(tops) or not len(bottoms):
            continue
        by = int(bottoms[0])
        ty = int(tops[-1])
        if len(regions) == 2:
            # Compare grouped top lines using their horizontal extent and the
            # vertical sides leading to the bottom. Prefer the lower line when
            # closure is comparable, preserving the margin-note isolation.
            groups = np.split(tops, np.flatnonzero(np.diff(tops) > 8) + 1)
            short_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, int(hw * .06)), 1))
            short_lines = cv2.morphologyEx(binary[:, hx0:hx1], cv2.MORPH_OPEN, short_kernel)
            def top_score(group):
                y = int(group[-1])
                strip = short_lines[max(0, y - 6):min(h, y + 7)]
                bottom_strip = short_lines[max(0, by - 6):min(h, by + 7)]
                top_support = np.any(strip, axis=0)
                bottom_support = np.any(bottom_strip, axis=0)
                common = top_support & bottom_support
                vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, int((by - y) * .25))))
                vertical = cv2.morphologyEx(binary[y:by, hx0:hx1], cv2.MORPH_OPEN, vk)
                strength = np.count_nonzero(vertical, axis=0) / max(1, by - y)
                corner = max(2, int(hw * .035))
                near = [cv2.dilate(v.astype(np.uint8)[None, :], np.ones((1, 2 * corner + 1), np.uint8))[0].astype(bool)
                        for v in (top_support, bottom_support)]
                edges = np.flatnonzero((strength >= .45) & near[0] & near[1])
                closure = min(1., (edges[-1] - edges[0]) / (hw * .68)) if len(edges) >= 2 else 0.
                return np.count_nonzero(common) / hw + closure
            scores = [top_score(group) for group in groups]
            best = max(scores)
            ty = int(next(group[-1] for group, score in reversed(list(zip(groups, scores)))
                          if score >= best - .03))
        if by - ty < h * .45:
            continue
        band = np.concatenate((region[max(0, ty - 6):min(h, ty + 7)],
                               region[max(0, by - 6):min(h, by + 7)]), axis=0)
        xs = np.flatnonzero(np.any(band, axis=0))
        if not len(xs):
            continue
        fx0, fx1 = int(xs[0]) + hx0, int(xs[-1]) + hx0
        if fx1 - fx0 < hw * (.40 if len(regions) == 2 else .68):
            continue
        if len(regions) == 2:
            # Compare short horizontal segments in wider bands at both ends.
            # Agreement at both ends keeps isolated marks and the gutter from
            # extending a frame; the search is bounded to a fraction of a leaf.
            depth = max(6, int((by - ty) * .05))
            short_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, int(hw * .06)), 1))
            short_lines = cv2.morphologyEx(binary[:, hx0:hx1], cv2.MORPH_OPEN, short_kernel)
            supports = []
            for y in (ty, by):
                strip = short_lines[max(0, y - depth):min(h, y + depth + 1)]
                supports.append(np.any(strip, axis=0))
            common = supports[0] & supports[1]
            vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT,
                                                        (1, max(40, int((by - ty) * .25))))
            vertical = cv2.morphologyEx(binary[ty:by, hx0:hx1], cv2.MORPH_OPEN, vertical_kernel)
            vertical_candidates = np.count_nonzero(vertical, axis=0) >= .45 * (by - ty)
            # Allow a small corner gap when associating a vertical edge with
            # the independently detected horizontal lines.
            corner = max(2, int(hw * .035))
            near = [cv2.dilate(v.astype(np.uint8)[None, :],
                               np.ones((1, 2 * corner + 1), np.uint8))[0].astype(bool)
                    for v in supports]
            common |= vertical_candidates & near[0] & near[1]
            candidates = np.flatnonzero(common) + hx0
            limit = int(hw * .20)
            left = candidates[(candidates >= max(hx0, fx0 - limit)) & (candidates < fx0)]
            right = candidates[(candidates > fx1) & (candidates <= min(hx1 - 1, fx1 + limit))]
            if len(left):
                fx0 = int(left[0])
            if len(right):
                fx1 = int(right[-1])
            # Beyond the ordinary search limit require both corner-supported
            # vertical edges and nearly continuous horizontal support at both
            # ends. Small gaps are bridged, large blank intervals are not.
            gap = max(3, int(hw * .025))
            bridged = [cv2.dilate(cv2.morphologyEx(v.astype(np.uint8)[None, :], cv2.MORPH_CLOSE,
                                                   np.ones((1, 2 * gap + 1), np.uint8)),
                                  np.ones((1, 2 * corner + 1), np.uint8))[0].astype(bool)
                       for v in supports]
            edges = np.flatnonzero(vertical_candidates & near[0] & near[1])
            for edge in edges:
                absolute = int(edge) + hx0
                start, end = sorted((int(edge), (fx0 if absolute < fx0 else fx1) - hx0))
                if all(np.all(v[start:end + 1]) for v in bridged):
                    fx0 = min(fx0, absolute)
                    fx1 = max(fx1, absolute)
            if fx1 - fx0 < hw * .68:
                continue
        if len(regions) == 1:
            if np.any(proj[0:max(0, ty - 20)] > hw * 0.35):
                return []
            vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 6)))
            vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
            for x in (fx0, fx1):
                border = vertical_lines[ty:by, max(0, x - 12):min(w, x + 13)]
                if not border.size or np.max(np.count_nonzero(border, axis=0)) < .55 * (by - ty):
                    return []
            inset = max(15, int((by - ty) * .08))
            interior = lines[ty + inset:by - inset + 1, fx0:fx1]
            if interior.size and np.any(np.count_nonzero(interior, axis=1) >= .50 * (fx1 - fx0)):
                return []
        frames.append({"half": half, "bbox": [fx0, ty, fx1, by], "top_y": ty, "bot_y": by})
    if len(regions) == 2:
        if len(frames) != 2:
            return []
        if (abs(frames[0]["top_y"] - frames[1]["top_y"]) > h * .15 or
                abs(frames[0]["bot_y"] - frames[1]["bot_y"]) > h * .15):
            return []
    return frames


def is_outer_spine_bbox(bbox: Sequence[int], page_w: int) -> bool:
    x1, _, x2, _ = bbox
    return (x2 - x1 <= max(36, int(page_w * .04)) and
            (x2 <= int(page_w * .038) or x1 >= int(page_w * .962)))


def spread_half_ranges(img: np.ndarray) -> List[Dict[str, Any]]:
    """Return the verified gutter-based recognition ranges, in reading order."""
    halves = split_spread(img)
    if len(halves) != 2:
        return []
    h = img.shape[0]
    return [{"half": side, "bbox": [x0, 0, x1, h]}
            for side, (x0, x1) in zip(("R", "L"), halves)]


def recognize_with_frame_isolation(image_path: str, page_id: str, infer_fn) -> Optional[RecognizeResult]:
    rotate_det = bool(getattr(CONFIG.ocr, "rotate_det", False))
    img = imread_unicode(image_path)
    if img is None:
        return None
    h, w = img.shape[:2]
    frames = detect_body_frames(img)
    if frames:
        crops = []
        for f in frames:
            x0, y0, x1, y1 = f["bbox"]
            crops.append((str(f.get("half") or "ALL"), max(0, x0 + 2), max(0, y0 + 2),
                          min(w, x1 - 2), min(h, y1 - 2)))
        isolation_note = f"正文版框：{[f['bbox'] for f in frames]}"
    else:
        if rotate_det or not det_backend_name().startswith("ndlocr_deimv2"):
            return None
        # A verified gutter still isolates the leaves when either body frame is incomplete.
        half_ranges = spread_half_ranges(img)
        if not half_ranges:
            return None
        crops = [(f["half"], *f["bbox"]) for f in half_ranges]
        isolation_note = f"书脊半叶切分：{[(f['bbox'][0], f['bbox'][2]) for f in half_ranges]}"
    blocks: List[Block] = []
    detections: List[Dict[str, Any]] = []
    det_halves: Dict[str, str] = {}
    counts = {"paragraph": 0, "spine": 0, "margin_note": 0}

    def add(raw, dx, dy, margin=False):
        for box, text, conf in raw or []:
            x1, y1, x2, y2 = _box_to_bbox(box)
            bbox = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
            kind = "margin_note" if margin else ("spine" if is_outer_spine_bbox(bbox, w) else "paragraph")
            line_id = f"R{len(blocks) + 1:03d}"
            blocks.append(Block(page_id=page_id, bbox=bbox, line_id=line_id, quote=text,
                                source_hash=source_hash_of("ocr", page_id, line_id, text),
                                text=text, text_norm=text, kind=kind, conf=conf, col_id=0,
                                reading_order=len(blocks) + 1, block_ref=f"{page_id}:{line_id}"))
            counts[kind] += 1

    clean_stats = []
    for half, cx0, cy0, cx1, cy1 in crops:
        if cx1 > cx0 and cy1 > cy0:
            crop = img[cy0:cy1, cx0:cx1]
            if CONFIG.ocr.remove_grid or CONFIG.ocr.strip_kunten:
                crop, stats = clean_body_crop(crop, remove_grid=CONFIG.ocr.remove_grid,
                                              strip_kunten=CONFIG.ocr.strip_kunten)
                clean_stats.append(stats)
            raw, actual_backend = _infer_body_crop(crop, infer_fn, rotate_det)
            before_count = len(blocks)
            add(raw, cx0, cy0)
            # Recognition can reject a kept detection. Match in order by its
            # crop-relative box so a rejection cannot shift subsequent IDs.
            recognized = blocks[before_count:]
            next_block = 0
            for detection in getattr(raw, "detections", []) or []:
                item = dict(detection)
                for key in ("bbox", "parent_bbox"):
                    box = item.get(key)
                    if box is not None:
                        item[key] = [box[0] + cx0, box[1] + cy0,
                                     box[2] + cx0, box[3] + cy0]
                item["half"] = half
                if item.get("status") == "kept" and item.get("bbox") is not None and next_block < len(recognized):
                    box = item["bbox"]
                    target = recognized[next_block]
                    if all(abs(a - b) <= 1 for a, b in zip(box, target.bbox)):
                        item["line_id"] = target.line_id
                        next_block += 1
                detections.append(item)
            if len(blocks) > before_count:
                det_halves[half] = actual_backend
    if not blocks:
        return None
    if frames:
        min_ty = min(f["top_y"] for f in frames)
        if min_ty >= int(h * .08):
            add(infer_fn(img[0:max(1, min_ty - 2), 0:w]), 0, 0, margin=True)
    _, _rec_name, _rec_src = resolve_rec_model()
    _, _det_name, _det_src = resolve_det_model()
    deim_used = [half for half, backend in det_halves.items() if backend == "ndlocr_deimv2"]
    rapid_used = [half for half, backend in det_halves.items() if backend == "rapidocr"]
    if deim_used and not rapid_used:
        det_note = f"检测模型：{_det_name}（{_det_src}）"
    elif deim_used:
        _, _r_det_name, _r_det_src = _resolve_rapid_det_model()
        det_note = f"检测模型：{_det_name}（半叶={','.join(deim_used)}）；回退 {_r_det_name}（半叶={','.join(rapid_used)}，{_r_det_src}）"
    elif det_backend_name().startswith("ndlocr_deimv2"):
        _, _r_det_name, _r_det_src = _resolve_rapid_det_model()
        det_note = f"检测模型：{_r_det_name}（DEIMv2 回退 RapidOCR；{_r_det_src}）"
    else:
        det_note = f"检测模型：{_det_name}（{_det_src}）"
    return RecognizeResult(blocks=blocks, engine="rapidocr", model_loaded=True, is_demo=False,
                           width=w, height=h, det_halves=det_halves, detections=detections,
                           notes=[f"识别模型：{_rec_name}（{_rec_src}）",
                                  det_note,
                                  isolation_note,
                                  f"隔离区块数：{counts}"] + ([f"正文净化统计：{clean_stats}"] if clean_stats else [])
                           + (["检测旋转：半叶逆时针旋 90° 检测（TCM_OCR_ROTATE_DET=1）"] if rotate_det else []))
