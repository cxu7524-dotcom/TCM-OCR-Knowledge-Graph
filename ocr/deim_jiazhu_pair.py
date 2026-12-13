from __future__ import annotations

import math
import re
from typing import Any, Collection, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from app.schemas import Block, source_hash_of
from .frame import detect_body_frames, spread_half_ranges
from .column_segments import segment_column
from .column_jiazhu import reassemble_column_block, _cjk_count, _clean_small_text


def has_seam_vertical_ruling(image: np.ndarray, left_box: Sequence[int], right_box: Sequence[int]) -> bool:
    lx1, ly1, lx2, ly2 = map(int, left_box)
    rx1, ry1, rx2, ry2 = map(int, right_box)
    ih, iw = image.shape[:2]
    oy1, oy2 = max(ly1, ry1, 0), min(ly2, ry2, ih)
    oh = oy2 - oy1
    if oh < 24:
        return False
    union_w = max(lx2, rx2) - min(lx1, rx1)
    seam_x = (lx2 + rx1) // 2
    half_c = max(6, int(round(0.08 * union_w)))
    cx1 = max(0, seam_x - half_c)
    cx2 = min(iw, seam_x + half_c + 1)
    if cx2 <= cx1 + 2:
        return False
    ctx_pad = max(16, int(round(0.20 * union_w)))
    bx1 = max(0, cx1 - ctx_pad)
    bx2 = min(iw, cx2 + ctx_pad)
    crop = image[oy1:oy2, bx1:bx2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    bw_full = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    max_line_w = max(5, int(round(0.06 * union_w)))
    wide_runs = cv2.morphologyEx(bw_full, cv2.MORPH_OPEN, np.ones((1, max_line_w + 1), np.uint8))
    wide_mask = cv2.dilate(wide_runs, np.ones((1, max_line_w + 1), np.uint8))
    thin_full = cv2.bitwise_and(bw_full, cv2.bitwise_not(wide_mask))
    thin = thin_full[:, cx1 - bx1:cx2 - bx1]
    min_seg = max(5, min(10, int(round(0.012 * oh))))
    v_seg = cv2.morphologyEx(thin, cv2.MORPH_OPEN, np.ones((min_seg, 1), np.uint8))
    v_dil = cv2.dilate(v_seg, np.ones((1, 3), np.uint8))
    bridge = max(15, min(48, int(round(0.06 * oh))))
    bridged = cv2.morphologyEx(v_dil, cv2.MORPH_CLOSE, np.ones((bridge, 1), np.uint8))
    long_v = cv2.morphologyEx(bridged, cv2.MORPH_OPEN, np.ones((max(20, int(round(0.40 * oh))), 1), np.uint8))
    return bool(np.any((np.mean(v_dil > 0, axis=0) >= 0.22) & (np.mean(long_v > 0, axis=0) >= 0.45)))


def estimate_half_column_metrics(blocks: Sequence[Block]) -> Tuple[float, float]:
    vblocks = [b for b in blocks if b.kind == 'paragraph' and b.bbox[2] - b.bbox[0] >= 16 and b.bbox[3] - b.bbox[1] >= 1.5 * (b.bbox[2] - b.bbox[0])]
    if not vblocks:
        return 0.0, 0.0
    widths = [b.bbox[2] - b.bbox[0] for b in vblocks]
    p75 = float(np.percentile(widths, 75))
    full_widths = [w for w in widths if w >= 0.75 * p75]
    col_w = float(np.median(full_widths or widths))
    centers = sorted((b.bbox[0] + b.bbox[2]) / 2.0 for b in vblocks if b.bbox[2] - b.bbox[0] >= 0.85 * col_w)
    gaps = [b - a for a, b in zip(centers, centers[1:]) if col_w * 0.85 <= b - a <= col_w * 2.2]
    return col_w, float(np.median(gaps)) if gaps else 1.12 * col_w


def _pair_ranges(image: np.ndarray) -> List[Dict[str, Any]]:
    return detect_body_frames(image) or spread_half_ranges(image)


def find_deim_pair_candidates(image: np.ndarray, blocks: Sequence[Block], *, frames: Optional[Sequence[Dict[str, Any]]] = None, allowed_halves: Optional[Collection[str]] = None) -> List[Dict[str, Any]]:
    frame_list = list(frames) if frames is not None else _pair_ranges(image)
    if allowed_halves is not None and 'ALL' not in allowed_halves:
        frame_list = [frame for frame in frame_list if str(frame.get('half') or 'ALL') in allowed_halves]
    candidates = []
    for frame in frame_list:
        fx0, fy0, fx1, fy1 = frame['bbox']
        half = [(i, b) for i, b in enumerate(blocks) if b.kind == 'paragraph' and b.bbox[2] - b.bbox[0] >= 16 and b.bbox[3] - b.bbox[1] >= 1.8 * (b.bbox[2] - b.bbox[0]) and fx0 <= b.bbox[0] and b.bbox[2] <= fx1 and fy0 <= (b.bbox[1] + b.bbox[3]) / 2 <= fy1]
        col_w, pitch = estimate_half_column_metrics([b for _, b in half])
        if col_w <= 0:
            continue
        pool = [(i, b) for i, b in half if not b.segments]
        for il, left in pool:
            lx1, ly1, lx2, ly2 = left.bbox
            wl, hl = lx2 - lx1, ly2 - ly1
            for ir, right in pool:
                rx1, ry1, rx2, ry2 = right.bbox
                wr, hr = rx2 - rx1, ry2 - ry1
                if not ((lx1 + lx2) < (rx1 + rx2) and lx1 < rx1 and lx2 < rx2):
                    continue
                if not (max(wl, wr) <= .92 * col_w and min(wl, wr) <= .82 * col_w and (wl + wr) / 2 <= .86 * col_w):
                    continue
                uw = max(rx2, lx2) - min(lx1, rx1)
                if not (uw <= 1.30 * col_w and uw <= max(1.20 * pitch, 1.30 * col_w) and uw >= 1.12 * max(wl, wr)):
                    continue
                ov = min(ly2, ry2) - max(ly1, ry1)
                uh = max(ly2, ry2) - min(ly1, ry1)
                if ov <= 0 or ov / min(hl, hr) < .70 or ov / uh < .55:
                    continue
                gap = rx1 - lx2
                if gap > max(8, int(round(.10 * col_w))) or -gap >= .75 * min(wl, wr) or has_seam_vertical_ruling(image, left.bbox, right.bbox):
                    continue
                overlap_bonus = (0.6 + 0.8 * min(0.5, -gap / max(1.0, float(min(wl, wr))))) if gap <= 0 else max(0.0, 0.3 - 0.03 * gap)
                score = 2.0 * ov / uh + overlap_bonus - abs(uw / col_w - 1.15)
                candidates.append({'mode': 'pair', 'half': str(frame.get('half') or 'ALL'), 'left_idx': il, 'right_idx': ir, 'union_bbox': [min(lx1, rx1), min(ly1, ry1), max(lx2, rx2), max(ly2, ry2)], 'col_w': col_w, 'pitch': pitch, 'score': score})
    used, selected = set(), []
    for cand in sorted(candidates, key=lambda c: c['score'], reverse=True):
        if cand['left_idx'] not in used and cand['right_idx'] not in used:
            selected.append(cand)
            used.update((cand['left_idx'], cand['right_idx']))
    return selected


def _iou(a: Sequence[int], b: Sequence[int]) -> float:
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - intersection
    return intersection / union if union else 0.0


def find_layout_merged_pair_candidates(image: np.ndarray, blocks: Sequence[Block], pre_layout_blocks: Sequence[Block], *, frames: Optional[Sequence[Dict[str, Any]]] = None, excluded_indices: Collection[int] = (), allowed_halves: Optional[Collection[str]] = None) -> List[Dict[str, Any]]:
    used = set(excluded_indices)
    result = []
    for cand in find_deim_pair_candidates(image, pre_layout_blocks, frames=frames, allowed_halves=allowed_halves):
        matches = [(_iou(b.bbox, cand['union_bbox']), i) for i, b in enumerate(blocks) if i not in used and b.kind == 'paragraph' and not b.segments]
        if not matches:
            continue
        overlap, idx = max(matches)
        if overlap < .85:
            continue
        used.add(idx)
        result.append({'mode': 'layout_merged', 'half': cand['half'], 'block_idx': idx, 'union_bbox': list(blocks[idx].bbox), 'raw_pair_bboxes': [list(pre_layout_blocks[cand['left_idx']].bbox), list(pre_layout_blocks[cand['right_idx']].bbox)], 'col_w': cand['col_w'], 'pitch': cand['pitch'], 'score': cand['score']})
    return result


def _dual_tracks_complete(analysis, segments: Sequence[Dict[str, Any]], bbox: Sequence[int]) -> bool:
    groups: Dict[Any, List[Dict[str, Any]]] = {}
    for segment in segments:
        if segment.get('seg_type') not in ('dual_right', 'dual_left'):
            continue
        group_id = segment.get('group_id')
        if group_id is None or group_id == '':
            return False
        groups.setdefault(group_id, []).append(segment)

    if not groups:
        return False

    analyzed = list(analysis.segments)
    if all(hasattr(s, 'y1') and hasattr(s, 'y2') for s in analyzed):
        analyzed.sort(key=lambda s: (s.y1, s.y2))
    matched_gids = set()
    has_complete_pair = False
    for idx, seg in enumerate(analyzed):
        if seg.seg_type != 'dual_track':
            continue
        matched = None
        for gid in groups:
            match = re.search(r':dual:(\d+)$', str(gid))
            if gid not in matched_gids and match and int(match.group(1)) == idx:
                matched = gid
                break
        if matched is None and getattr(seg, 'y1', None) is not None and getattr(seg, 'y2', None) is not None:
            best_overlap = 0
            for gid, entries in groups.items():
                if gid in matched_gids or re.search(r':dual:(\d+)$', str(gid)):
                    continue
                y1 = min(s['bbox'][1] for s in entries)
                y2 = max(s['bbox'][3] for s in entries)
                overlap = min(y2, bbox[1] + seg.y2) - max(y1, bbox[1] + seg.y1)
                if overlap > best_overlap:
                    matched, best_overlap = gid, overlap
        if matched is None:
            return False
        matched_gids.add(matched)
        valid_types = {s['seg_type'] for s in groups[matched] if _cjk_count(s.get('text', '')) >= 1}
        right = getattr(seg, 'right_box', None) is not None
        left = getattr(seg, 'left_box', None) is not None
        if ((right and 'dual_right' not in valid_types)
                or (left and 'dual_left' not in valid_types)
                or (not right and not left and not valid_types)):
            return False
        if {'dual_right', 'dual_left'} <= valid_types:
            has_complete_pair = True

    for gid, entries in groups.items():
        if gid not in matched_gids:
            valid_types = {s['seg_type'] for s in entries if _cjk_count(s.get('text', '')) >= 1}
            if not {'dual_right', 'dual_left'} <= valid_types:
                return False
            has_complete_pair = True
    return has_complete_pair


def _segments_order_valid(segments: Sequence[Dict[str, Any]]) -> bool:
    groups = {}
    for i, s in enumerate(segments):
        if s.get('seg_type') in ('dual_right', 'dual_left') and s.get('group_id') is not None:
            groups.setdefault(s['group_id'], []).append(i)
    for indices in groups.values():
        rights = [i for i in indices if segments[i].get('seg_type') == 'dual_right']
        lefts = [i for i in indices if segments[i].get('seg_type') == 'dual_left']
        if rights and lefts and (len(rights) != 1 or len(lefts) != 1 or lefts[0] != rights[0] + 1):
            return False
    bands = []
    i = 0
    while i < len(segments):
        s = segments[i]
        y1, y2 = s['bbox'][1], s['bbox'][3]
        if s.get('seg_type') == 'dual_right' and i + 1 < len(segments) and segments[i + 1].get('seg_type') == 'dual_left' and s.get('group_id') is not None and s.get('group_id') == segments[i + 1].get('group_id'):
            other = segments[i + 1]['bbox']
            y1, y2 = min(y1, other[1]), max(y2, other[3])
            i += 1
        bands.append((y1, y2))
        i += 1
    for (py1, py2), (cy1, cy2) in zip(bands, bands[1:]):
        ph, ch = py2 - py1, cy2 - cy1
        if (py1 + py2) / 2 > (cy1 + cy2) / 2 + max(8.0, .15 * min(ph, ch)) or py1 > cy1 + max(8, int(.15 * max(1, ph))):
            return False
    return True


def apply_deim_jiazhu_pair(image: np.ndarray, blocks: List[Block], *, pre_layout_blocks: Optional[Sequence[Block]] = None, frames: Optional[Sequence[Dict[str, Any]]] = None, scale: float = 2.0, thin_mode: str = 'none', rec_fn=None, ctc_rec_fn=None, seg_fn=None, deshowthrough: bool = False, deshowthrough_line_ids: Optional[Collection[str]] = None, allowed_halves: Optional[Collection[str]] = None) -> Tuple[List[Block], List[Dict[str, Any]]]:
    frame_list = list(frames) if frames is not None else _pair_ranges(image)
    if allowed_halves is not None and 'ALL' not in allowed_halves:
        frame_list = [frame for frame in frame_list if str(frame.get('half') or 'ALL') in allowed_halves]
        if not frame_list:
            return list(blocks), []
    pairs = find_deim_pair_candidates(image, blocks, frames=frame_list, allowed_halves=allowed_halves)
    excluded = {i for c in pairs for i in (c['left_idx'], c['right_idx'])}
    merged = find_layout_merged_pair_candidates(image, blocks, pre_layout_blocks, frames=frame_list, excluded_indices=excluded, allowed_halves=allowed_halves) if pre_layout_blocks is not None else []
    replacements, removed, traces = {}, set(), []
    ih, iw = image.shape[:2]
    for cand in pairs + merged:
        trace = dict(cand, adopted=False)
        idx = cand['right_idx'] if cand['mode'] == 'pair' else cand['block_idx']
        primary = blocks[idx]
        originals = [primary, blocks[cand['left_idx']]] if cand['mode'] == 'pair' else [primary]
        orig_conf = max(float(b.conf or 0) for b in originals)
        before = ''.join(b.text or '' for b in originals)
        trace.update(pair_line_ids=[b.line_id for b in originals], before=before, orig_conf=round(orig_conf, 4))
        x1, y1, x2, y2 = cand['union_bbox']
        bbox = [max(0, min(iw, int(x1))), max(0, min(ih, int(y1))), max(0, min(iw, int(x2))), max(0, min(ih, int(y2)))]
        try:
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                trace['reason'] = 'empty_crop'
            else:
                analysis = (seg_fn or segment_column)(image[bbox[1]:bbox[3], bbox[0]:bbox[2]], keep_bw=True)
                types = {s.seg_type for s in analysis.segments}
                if not {'large', 'dual_track'} <= types:
                    trace['reason'] = 'missing_large_or_dual'
                else:
                    probe = Block(text='', quote='', text_norm='', conf=0.0, bbox=bbox, kind='paragraph', line_id=primary.line_id, page_id=primary.page_id, col_id=primary.col_id, reading_order=primary.reading_order, block_ref=primary.block_ref)
                    confirmed = deshowthrough_line_ids is not None and primary.line_id in deshowthrough_line_ids
                    result, _ = reassemble_column_block(image, probe, scale=scale, thin_mode=thin_mode, rec_fn=rec_fn, ctc_rec_fn=ctc_rec_fn, seg_fn=lambda _c, keep_bw=True: analysis, deshowthrough=deshowthrough, deshowthrough_confirmed=confirmed)
                    segments = result.get('segments', []) if result else []
                    text = result.get('text', '') if result else ''
                    conf = float(result.get('conf', 0.0) or 0.0) if result else 0.0
                    orig_cjk = sum(_cjk_count(b.text or '') for b in originals)
                    if result:
                        trace.update(after=text, new_conf=round(conf, 4), segment_types=[s.get('seg_type') for s in segments])
                    count = _cjk_count(text)
                    if not result or not segments:
                        trace['reason'] = 'empty_result'
                    elif not (any(s.get('seg_type') == 'large' and _cjk_count(s.get('text', '')) >= 1 for s in segments) and any(s.get('seg_type') in ('dual_right', 'dual_left') and _cjk_count(s.get('text', '')) >= 1 for s in segments)):
                        trace['reason'] = 'missing_recognized_large_or_dual'
                    elif not _dual_tracks_complete(analysis, segments, bbox):
                        trace['reason'] = 'incomplete_dual_track'
                    elif not _segments_order_valid(segments):
                        trace['reason'] = 'invalid_segment_order'
                    elif count < max(4, math.ceil(.65 * orig_cjk)) or (orig_cjk and count > max(orig_cjk + 12, math.ceil(1.60 * orig_cjk))):
                        trace['reason'] = 'cjk_count_out_of_range'
                    elif not _clean_small_text(text) or count / max(1, len(text)) < .70:
                        trace['reason'] = 'unclean_text'
                    elif not (conf >= .60 and conf >= orig_conf - .12):
                        trace['reason'] = 'low_confidence'
                    else:
                        values = dict(vars(primary))
                        values.update(bbox=bbox, text=text, quote=text, text_norm=text, text_original=before, conf=conf, segments=segments, source_hash=source_hash_of(primary.page_id, primary.line_id, bbox, text))
                        replacements[idx] = Block(**values)
                        if cand['mode'] == 'pair':
                            removed.add(cand['left_idx'])
                        trace['adopted'] = True
        except Exception as exc:
            trace['reason'] = 'processing_error: ' + type(exc).__name__
        traces.append(trace)
    out = []
    for i, block in enumerate(blocks):
        if i not in removed:
            values = dict(vars(replacements.get(i, block)))
            values['reading_order'] = len(out) + 1
            out.append(Block(**values))
    return out, traces
