"""Conservative split of wide detections supported by a continued ruling line."""
from __future__ import annotations

from copy import deepcopy
import re
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from app.schemas import Block, source_hash_of
from . import frame
from .recognize import recognize_crop


def _fit_line(binary, box, corridor, med):
    x1, y1, x2, y2 = box
    lo, hi = corridor
    height, width = binary.shape
    depth = max(int(3 * med), y2-y1)
    top, bottom = max(0, y1-depth), min(height, y2+depth)
    left, right = max(0, int(lo)-4), min(width, int(hi)+5)
    mask = binary[top:bottom, left:right].copy()
    mask[y1-top:y2-top] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(7, int(med*.15))))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    yy, xx = np.nonzero(opened)
    if len(yy) < 24:
        return None
    yy, xx = yy + top, xx + left
    best = None
    mid = (y1+y2)/2
    for slope in np.linspace(-.05, .05, 41):
        positions = xx - slope*(yy-mid)
        for center in np.arange(lo, hi+1, 1.0):
            sel = np.abs(positions-center) <= 2.0
            above = np.count_nonzero(sel & (yy < y1))
            below = np.count_nonzero(sel & (yy >= y2))
            if min(above, below) < max(12, med*.25):
                continue
            score = min(above, below) + .1*(above+below)
            if best is None or score > best[0]:
                best = (score, sel)
    if best is None:
        return None
    sel = best[1]
    a, b = np.polyfit(yy[sel], xx[sel], 1)
    residual = xx[sel] - (a*yy[sel]+b)
    rmse = float(np.sqrt(np.mean(residual**2)))
    cut = float(a*mid+b)
    if abs(a) > .05 or rmse > 2.5 or not lo <= cut <= hi:
        return None
    return cut, float(a), float(b), rmse


def _valid(text):
    return bool(re.search(r'[\u3400-\u9fff]', text)) and not re.search(r'[^\u3400-\u9fff]', text) and not re.search(r'(.)\1{2,}', text)


def split_cross_column_blocks(image, blocks, *, rec_fn=None) -> Tuple[List[Block], List[Dict[str, Any]]]:
    if image is None or not image.size:
        return list(blocks), []
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    frames = frame.detect_body_frames(image)
    if len(frames) >= 2:
        ordered = sorted(frames, key=lambda f: f['bbox'][0])
        split = (ordered[0]['bbox'][2] + ordered[-1]['bbox'][0]) / 2
        regions = [(0, split), (split, w)]
    else:
        regions = [(0, w)]
    output = list(blocks)
    audit = []
    fn = rec_fn or recognize_crop
    for rx1, rx2 in regions:
        local = [b for b in blocks if rx1 <= (b.bbox[0]+b.bbox[2])/2 < rx2]
        normal = [b for b in local if b.kind == 'paragraph' and b.bbox[3]-b.bbox[1] >= 1.5*(b.bbox[2]-b.bbox[0]) and b.bbox[2]>b.bbox[0]]
        if len(normal) < 3:
            continue
        med = float(np.median([b.bbox[2]-b.bbox[0] for b in normal]))
        for parent in local:
            x1,y1,x2,y2 = map(int,parent.bbox)
            if parent.kind != 'paragraph' or x2-x1 < 2.2*med or parent not in output:
                continue
            item = {'line_id': parent.line_id, 'adopted': False, 'absorbed_line_ids': []}
            audit.append(item)
            if x1 < rx1 or x2 > rx2 or x1 < 0 or y1 < 0 or x2 > w or y2 > h:
                item['skip_reason'] = 'crosses_region_or_image_bounds'; continue
            midpoint = (x1+x2)/2
            sides = []
            for right_side in (True, False):
                choices = [b for b in normal if b is not parent and x1 <= (b.bbox[0]+b.bbox[2])/2 <= x2 and (((b.bbox[0]+b.bbox[2])/2 > midpoint) == right_side)]
                upper = [b for b in choices if b.bbox[1] < y1 and b.bbox[3] <= y1 + .55*(y2-y1)]
                lower = [b for b in choices if b.bbox[1] >= y2 and b.bbox[1]-y2 <= 2*med]
                if not upper or not lower:
                    break
                up = min(upper, key=lambda b: abs(b.bbox[3]-y1))
                down = min(lower, key=lambda b: b.bbox[1]-y2)
                if abs((up.bbox[0]+up.bbox[2]-down.bbox[0]-down.bbox[2])/2) > .65*med:
                    break
                sides.append((up, down))
            if len(sides) != 2:
                item['skip_reason'] = 'no_dual_column_support'; continue
            (ur,dr),(ul,dl) = sides
            lo = max(ul.bbox[2], dl.bbox[2]); hi = min(ur.bbox[0], dr.bbox[0])
            if lo >= hi or hi-lo > med:
                item['skip_reason'] = 'no_physical_corridor'; continue
            item['corridor'] = [lo,hi]
            fitted = _fit_line(binary, (x1,y1,x2,y2), (lo,hi), med)
            if fitted is None:
                item['skip_reason'] = 'no_reliable_continuation_line'; continue
            cut,a,b,rmse = fitted
            item.update(x_cut=cut, slope=a, intercept=b, rmse=rmse)
            if not .20 <= (cut-x1)/(x2-x1) <= .80:
                item['skip_reason'] = 'cut_outside_relative_range'; continue
            cut = int(round(cut))
            children = []
            for suffix, xa, xb, upper, lower in [('R',cut+2,x2,ur,dr),('L',x1,cut-2,ul,dl)]:
                if xb <= xa:
                    break
                margin = max(3, int(.06*(xb-xa)))
                ink = binary[:, xa+margin:xb-margin]
                if ink.size == 0 or np.count_nonzero(ink[y1:y2]) < max(20, med*.5):
                    break
                top = y1
                if upper.bbox[3] > y1:
                    end = min(int(upper.bbox[3])+4, y1+int(.45*(y2-y1)))
                    projection = np.count_nonzero(ink[y1:end+1], axis=1)
                    if len(projection) > 4:
                        smooth = np.convolve(projection, np.ones(3)/3, mode='same')
                        start = min(len(smooth)-1, max(2, int(.12*(y2-y1))))
                        top = y1+start+int(np.argmin(smooth[start:]))
                limit = min(h, int(lower.bbox[1]))
                bottom = y2
                if limit > y2:
                    ext = ink[y2:limit]
                    count, _, stats, _ = cv2.connectedComponentsWithStats(ext, 8)
                    valid = [s for s in stats[1:count] if s[4] >= max(8, med*.12) and s[2] >= max(3, med*.10) and s[3] < max(12, 1.2*med)]
                    if valid:
                        bottom = min(limit, y2+max(int(s[1]+s[3]) for s in valid)+3)
                crop = image[top:bottom, xa:xb]
                rotated = crop.shape[0] / max(1,crop.shape[1]) >= 1.5
                text, conf = fn(np.ascontiguousarray(np.rot90(crop) if rotated else crop))
                text = str(text or '').strip()
                if not rotated and not _valid(text):
                    text, conf = fn(np.ascontiguousarray(np.rot90(crop)))
                    text = str(text or '').strip()
                if not _valid(text):
                    break
                child = deepcopy(parent)
                child.line_id = parent.line_id+'_'+suffix
                child.block_ref = f'{parent.page_id}:{child.line_id}'
                child.parent_block_ref = parent.block_ref
                child.bbox = [xa,top,xb,bottom]
                child.text = child.quote = child.text_original = child.text_norm = text
                child.conf = float(conf or 0)
                child.segments = []
                child.source_hash = source_hash_of(child.page_id, child.line_id, child.bbox, text)
                children.append(child)
            if len(children) != 2:
                item['reject_reason'] = 'ink_or_recognition_quality'; continue
            absorbed = []
            for other in local:
                if other is parent or other not in output:
                    continue
                ox1,oy1,ox2,oy2 = other.bbox
                area = max(1,(ox2-ox1)*(oy2-oy1))
                if not (oy2-oy1 < 1.4*med and (float(other.conf or 0) < .75 or re.search(r'[A-Za-z0-9]', other.text or ''))):
                    continue
                if any(max(0,min(ox2,c.bbox[2])-max(ox1,c.bbox[0]))*max(0,min(oy2,c.bbox[3])-max(oy1,c.bbox[1]))/area >= .70 for c in children):
                    absorbed.append(other)
            # Expansion must not introduce overlap with any unabsorbed detection.
            def intersection(box1, box2):
                return (max(0, min(box1[2], box2[2])-max(box1[0], box2[0]))
                        * max(0, min(box1[3], box2[3])-max(box1[1], box2[1])))
            collisions = [other for other in output if other is not parent and other not in absorbed
                          and sum(intersection(c.bbox, other.bbox) for c in children)
                          > intersection(parent.bbox, other.bbox)]
            if collisions:
                item['reject_reason'] = 'new_overlap'; continue
            index = output.index(parent)
            output[index:index+1] = children
            for other in absorbed:
                output.remove(other)
            item.update(adopted=True, absorbed_line_ids=[b.line_id for b in absorbed], child_boxes=[c.bbox for c in children])
    return output, audit
