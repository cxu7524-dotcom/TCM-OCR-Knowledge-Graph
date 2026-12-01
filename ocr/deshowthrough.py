from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.schemas import Block, source_hash_of
from .column_jiazhu import evaluate_page_prior
from .column_segments import _gray, sauvola_binarize, strip_column_borders
from .normalize import normalize_text
from .recognize import CropCTCResult, map_chars_to_y_spans, recognize_crop, recognize_crop_with_ctc


@dataclass
class CharInkStats:
    index: int
    char: str
    y_start: int
    y_end: int
    depth: float
    grad_p95: float
    sauvola_ratio: float
    prob: float = 1.0


@dataclass
class ShowthroughDetection:
    trigger: bool
    inner_x1: int
    inner_x2: int
    ref_depth: float
    ref_grad: float
    char_stats: List[CharInkStats]
    weak_indices: List[int]
    weak_chars: List[str]
    weak_depths: List[float]
    ctc: Optional[CropCTCResult]


def _is_cjk(char: str) -> bool:
    return len(char) == 1 and (0x3400 <= ord(char) <= 0x4dbf or
        0x4e00 <= ord(char) <= 0x9fff or 0x20000 <= ord(char) <= 0x3134f or
        0xf900 <= ord(char) <= 0xfaff)


def adaptive_feather_params(region_width: int) -> Tuple[int, int, float]:
    if region_width <= 24:
        return 1, 3, .8
    if region_width >= 36:
        return 2, 5, 1.3
    return 1, 3, 1.0


def estimate_local_paper(image: np.ndarray, *, core_mask: Optional[np.ndarray] = None,
                         region_width: Optional[int] = None) -> np.ndarray:
    image = np.asarray(image)
    if not image.size:
        return image.astype(np.float32, copy=True)
    h, width = image.shape[:2]
    w = max(1, int(region_width or width))
    size = max(9, min(31, int(round(w * .45)) | 1))
    # An odd kernel that fits even very small crops.
    kw = max(1, min(size, width if width % 2 else width - 1))
    kh = max(1, min(size, h if h % 2 else h - 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kh))
    closed = cv2.morphologyEx(image.astype(np.float32), cv2.MORPH_CLOSE, kernel)
    if core_mask is not None and np.any(core_mask):
        # Remove exceptionally wide dark remnants which survived closing.
        closed_gray = _gray(np.clip(closed, 0, 255).astype(np.uint8)).astype(np.float32)
        smooth = cv2.GaussianBlur(closed_gray, (0, 0), max(3., w * .25),
                                  sigmaY=max(5., w * .50))
        remnants = (np.asarray(core_mask, dtype=bool) & (smooth - closed_gray > 25)).astype(np.uint8)
        if remnants.any():
            closed = cv2.inpaint(np.clip(closed, 0, 255).astype(np.uint8), remnants, 3, cv2.INPAINT_TELEA).astype(np.float32)
    return cv2.GaussianBlur(closed, (0, 0), max(3., w * .25),
                            sigmaY=max(5., w * .50)).astype(np.float32)


def suppress_showthrough(image: np.ndarray, *, region_width: Optional[int] = None,
                         sauvola_window: Optional[int] = None, k: float = .25) -> np.ndarray:
    image = np.asarray(image)
    if not image.size:
        return np.ascontiguousarray(image, dtype=np.uint8)
    gray = _gray(image)
    core = sauvola_binarize(gray, window=sauvola_window, k=k) > 0
    if not core.any():
        return np.array(image, dtype=np.uint8, order='C', copy=True)
    w = max(1, int(region_width or gray.shape[1]))
    paper = estimate_local_paper(image, core_mask=core, region_width=w)
    paper_gray = (paper if image.ndim == 2 else
                  cv2.cvtColor(np.clip(paper, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32))
    depth = np.clip(paper_gray - gray.astype(np.float32), 0, 255)
    core_depth = float(np.percentile(depth[core], 75)) if core.any() else 60.
    moderate = (depth >= max(20., .38 * core_depth)) | core
    _, labels = cv2.connectedComponents(moderate.astype(np.uint8), connectivity=8)
    protected = np.isin(labels, np.unique(labels[core]))
    radius, size, sigma = adaptive_feather_params(w)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    alpha = cv2.dilate(protected.astype(np.float32), kernel)
    alpha = cv2.GaussianBlur(alpha, (size, size), sigma)
    alpha = np.clip(np.maximum(alpha, protected.astype(np.float32)), 0., 1.)
    if image.ndim == 3:
        alpha = alpha[..., None]
    out = alpha * image.astype(np.float32) + (1. - alpha) * paper
    return np.ascontiguousarray(np.rint(np.clip(out, 0, 255)).astype(np.uint8))


def might_have_showthrough(crop: np.ndarray) -> bool:
    if not crop.size:
        return False
    gray = _gray(crop)
    h, w = gray.shape
    bw = sauvola_binarize(gray)
    edge = min(w, max(2, int(round(w * .24))))
    dilated = cv2.dilate(bw, np.ones((1, 3), np.uint8))
    edge_counts = np.count_nonzero(dilated, axis=0)
    if (np.any(edge_counts[:edge] >= .28 * h) or
            np.any(edge_counts[w-edge:] >= .28 * h)):
        clean, x1, x2 = strip_column_borders(bw)
    else:
        # No edge can meet the border criterion; retain the same horizontal
        # margin cleanup and active-column bounds as strip_column_borders.
        clean = bw.copy()
        vertical = cv2.dilate(clean, np.ones((3, 1), np.uint8))
        row = np.mean(vertical > 0, axis=1)
        margin = max(2, int(round(w * .22)))
        rows = np.flatnonzero((row >= .65) &
                              ((np.arange(h) < margin) | (np.arange(h) >= h-margin)))
        clean[rows, :] = 0
        projection = np.count_nonzero(clean, axis=0)
        active = np.flatnonzero(projection >= 2)
        if not active.size:
            active = np.flatnonzero(projection)
        x1, x2 = (int(active[0]), int(active[-1]+1)) if active.size else (0, w)
    if x2 <= x1:
        return False
    inner_w = x2 - x1
    core = clean > 0
    inner_core = core[:, x1:x2]
    if np.count_nonzero(inner_core) < max(20, int(.012 * h * inner_w)):
        return False
    paper = estimate_local_paper(gray, region_width=inner_w)
    depth = np.clip(paper - gray.astype(np.float32), 0, 255)
    core_depth = float(np.percentile(depth[:, x1:x2][inner_core], 75))
    if core_depth < 50.:
        return False
    dilated = cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    faint = ((depth >= 12.) & (depth <= .60 * core_depth) & ~dilated)[:, x1:x2]
    if np.count_nonzero(faint) < max(16, int(.012 * inner_w * inner_w)):
        return False
    count, _, stats, _ = cv2.connectedComponentsWithStats(faint.astype(np.uint8), connectivity=8)
    return bool(count > 1 and np.max(stats[1:, cv2.CC_STAT_AREA]) >= max(10, int(.008 * inner_w * inner_w)))


def detect_showthrough_chars(crop: np.ndarray, *, ctc_res: Optional[CropCTCResult] = None,
                             ctc_rec_fn=None) -> ShowthroughDetection:
    gray = _gray(crop)
    h, w = gray.shape
    clean, x1, x2 = strip_column_borders(sauvola_binarize(gray))
    if ctc_res is None and h and w:
        ctc_res = (ctc_rec_fn or recognize_crop_with_ctc)(np.ascontiguousarray(np.rot90(crop)), min_conf=0.0)
    ctc_res = ctc_res or CropCTCResult()
    spans = map_chars_to_y_spans(ctc_res.chars, 0, h)
    stats: List[CharInkStats] = []
    if h and x2 > x1:
        paper = estimate_local_paper(gray, region_width=x2-x1)
        f = gray.astype(np.float32)
        depth = np.clip(paper - f, 0, 255)
        grad = np.hypot(cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3),
                        cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3))
        rad = max(5, int(round(.42 * (x2-x1))))
        for i, (char, prob, yc, _) in enumerate(spans):
            if not _is_cjk(char):
                continue
            lo = max(0, min(h-1, int(round(max(yc-rad, .5*(spans[i-1][2]+yc) if i else 0.)))))
            hi = min(h, int(round(min(yc+rad, .5*(yc+spans[i+1][2]) if i+1 < len(spans) else float(h)))))
            hi = max(lo+1, hi)
            sl = np.s_[lo:hi, x1:x2]
            stats.append(CharInkStats(i, char, lo, hi, float(np.percentile(depth[sl], 95)),
                                      float(np.percentile(grad[sl], 95)), float(np.mean(clean[sl] > 0)), prob))
    ref_depth = float(np.percentile([s.depth for s in stats], 75)) if stats else 0.
    ref_grad = float(np.percentile([s.grad_p95 for s in stats], 75)) if stats else 0.
    weak = [s for s in stats if len(stats) >= 3 and ref_depth >= 55. and
            ((s.depth < .42*ref_depth and s.sauvola_ratio < .015) or
             (s.depth < .48*ref_depth and ref_grad > 0 and s.grad_p95 < .35*ref_grad and s.sauvola_ratio < .025))]
    return ShowthroughDetection(bool(weak), x1, x2, ref_depth, ref_grad, stats,
                                [s.index for s in weak], [s.char for s in weak],
                                [s.depth for s in weak], ctc_res)


def _cjk(text: str) -> List[str]:
    return [c for c in normalize_text(text or '') if _is_cjk(c)]


def _lcs(a: List[str], b: List[str]) -> int:
    row = [0] * (len(b) + 1)
    for char in a:
        prev = 0
        for j, other in enumerate(b, 1):
            old = row[j]
            row[j] = prev + 1 if char == other else max(row[j], row[j-1])
            prev = old
    return row[-1]


def deshowthrough_column_block(image: np.ndarray, block: Block, *, rec_fn=None,
                               ctc_rec_fn=None, skip_prescreen: bool = False
                               ) -> Tuple[Optional[Dict[str, Any]], Optional[ShowthroughDetection]]:
    ih, iw = image.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in block.bbox)
    x1, x2 = max(0, x1), min(iw, x2)
    y1, y2 = max(0, y1), min(ih, y2)
    w, h = x2-x1, y2-y1
    if block.kind != 'paragraph' or w < 16 or h < 1.8*w:
        return None, None
    crop = image[y1:y2, x1:x2]
    if not skip_prescreen and not might_have_showthrough(crop):
        return None, None
    det = detect_showthrough_chars(crop, ctc_rec_fn=ctc_rec_fn)
    if not det.trigger:
        return None, det
    inner_crop = crop[:, det.inner_x1:det.inner_x2] if det.inner_x2 > det.inner_x1 else crop
    if not inner_crop.size:
        inner_crop = crop
    suppressed = suppress_showthrough(inner_crop, region_width=max(1, inner_crop.shape[1]))
    text, conf = (rec_fn or recognize_crop)(np.ascontiguousarray(np.rot90(suppressed)))
    new_text, old_text = str(text or '').strip(), str(block.text or '').strip()
    if not any(ch.isspace() for ch in old_text):
        new_text = ''.join(new_text.split())
    old_conf, new_conf = float(block.conf or 0), float(conf or 0)
    if not math.isfinite(new_conf):
        return None, det
    old_chars, new_chars = _cjk(old_text), _cjk(new_text)
    old_count, new_count = len(old_chars), len(new_chars)
    deleted = old_count-new_count
    if new_text == old_text or not new_count or deleted > len(det.weak_chars)+1:
        return None, det
    if deleted <= 0:
        old_multiset, new_multiset = Counter(old_chars), Counter(new_chars)
        weak_changed = any(new_multiset[c] < old_multiset[c] for char in det.weak_chars for c in _cjk(char))
        weak_changed |= any(s.index < len(new_text) and new_text[s.index] != s.char
                            for s in det.char_stats if s.index in det.weak_indices)
        if new_count > old_count+1 or not weak_changed:
            return None, det
    non_weak = [s for s in det.char_stats if s.index not in det.weak_indices]
    trusted = [s for s in non_weak if s.prob >= .50]
    strong = [c for s in (trusted if len(trusted) >= 2 else non_weak) for c in _cjk(s.char)]
    if strong and _lcs(strong, new_chars) / len(strong) < .85:
        return None, det
    if (any('\u3040' <= c <= '\u30ff' for c in new_text) or
        sum(c.isascii() and not c.isspace() for c in new_text) / max(1, len(new_text)) > .15 or
        new_count / max(1, len(new_text)) < min(.70, max(.50, old_count/max(1, len(old_text))))):
        return None, det
    if new_conf < old_conf + (-.01 if deleted >= 1 else .03) - 1e-9:
        return None, det
    trace = {'line_id': block.line_id, 'before': block.text, 'after': new_text,
             'old_conf': old_conf, 'new_conf': round(new_conf, 4), 'weak_chars': list(det.weak_chars),
             'ref_depth': round(det.ref_depth, 2), 'weak_depths': [round(d, 2) for d in det.weak_depths]}
    return {'text': new_text, 'conf': round(new_conf, 4), 'trace': trace, 'detection': det}, det


def apply_deshowthrough(image: np.ndarray, blocks: List[Block], *, rec_fn=None,
                        ctc_rec_fn=None) -> Tuple[List[Block], List[Dict[str, Any]]]:
    traces: List[Dict[str, Any]] = []
    if evaluate_page_prior(blocks).low_quality_cursive:
        return blocks, traces
    for block in blocks:
        result, _ = deshowthrough_column_block(image, block, rec_fn=rec_fn, ctc_rec_fn=ctc_rec_fn)
        if result is not None:
            block.text = block.quote = result['text']
            block.conf = result['conf']
            block.source_hash = source_hash_of(block.page_id, block.line_id, block.bbox, block.text)
            traces.append(result['trace'])
    return blocks, traces
