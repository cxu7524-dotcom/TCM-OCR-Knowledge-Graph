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



def _intersection(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def _ascii_noise(text):
    return bool(re.search(r'[A-Za-z0-9@._/-]{4,}', text or ''))


def _cjk_count(text):
    return len(re.findall(r'[\u3400-\u9fff]', text or ''))


def _grid_text_valid(text, conf, ratio=.75):
    text = (text or '').strip()
    return (bool(text) and _cjk_count(text) / len(text) >= ratio and
            not _ascii_noise(text) and not re.search(r'(.)\1{2,}', text) and
            float(conf or 0) >= .5)


def _grid_cut(binary, clean, pred, y1, y2, pitch):
    """Prefer a long ruling line; otherwise require consistent ink valleys."""
    height, width = binary.shape
    lo, hi = max(0, int(round(pred))-15), min(width, int(round(pred))+16)
    top, bottom = max(0, int(y1-pitch)), min(height, int(y2+pitch))
    if hi-lo < 3 or bottom <= top:
        return None, 'empty_corridor'
    region = binary[top:bottom, lo:hi]
    length = max(12, int(min(y2-y1, 2*pitch)*.55))
    lines = cv2.morphologyEx(region, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (1, length)))
    projection = np.count_nonzero(lines, axis=0)
    if projection.size and projection.max() >= max(length, .35*(y2-y1)):
        peaks = np.flatnonzero(projection >= .85*projection.max())
        return lo+int(round(float(np.median(peaks)))), 'line'
    valleys = []
    for section in np.array_split(clean[y1:y2, lo:hi], 3, axis=0):
        if section.size == 0:
            return None, 'insufficient_height'
        counts = np.count_nonzero(section, axis=0)
        # Choose the lowest point nearest the prediction, avoiding arbitrary ties.
        candidates = np.flatnonzero(counts == counts.min())
        valleys.append(lo+int(min(candidates, key=lambda x: abs(lo+x-pred))))
    if max(valleys)-min(valleys) <= 6:
        return int(round(float(np.median(valleys)))), 'valley'
    return None, 'inconsistent_valleys'


def _reconstruct_grid_bands(image, binary, output, regions, fn, audit):
    height, width = binary.shape
    for rx1, rx2 in regions:
        local = [b for b in output if rx1 <= (b.bbox[0]+b.bbox[2])/2 < rx2 and b.kind == 'paragraph']
        vertical = [b for b in local if b.bbox[2] > b.bbox[0] and b.bbox[3]-b.bbox[1] >= 1.5*(b.bbox[2]-b.bbox[0])]
        if len(vertical) < 3:
            continue
        med = float(np.median([b.bbox[2]-b.bbox[0] for b in vertical]))
        normal = [b for b in vertical if b.bbox[2]-b.bbox[0] <= 1.45*med]
        def cluster_centers(boxes):
            clusters = []
            for center in sorted((b.bbox[0]+b.bbox[2])/2 for b in boxes):
                if clusters and center-np.median(clusters[-1]) <= .45*med:
                    clusters[-1].append(center)
                else:
                    clusters.append([center])
            return np.array([np.median(c) for c in clusters])

        centers = cluster_centers(normal)
        if len(centers) < 3:
            continue
        # Missing columns break a run; use a contiguous regular run with at least
        # three observed centers, never interpolate detections to satisfy the gate.
        runs = []
        for start in range(len(centers)-2):
            for end in range(start+3, len(centers)+1):
                distances = np.diff(centers[start:end])
                pitch0 = float(np.median(distances))
                if pitch0 >= .85*med and np.std(distances)/pitch0 <= .30:
                    runs.append((end-start, -float(np.std(distances)/pitch0), start, end, pitch0))
        if not runs:
            continue
        _, _, start, end, pitch = max(runs)
        centers = centers[start:end]
        # A linear fit averages small detection offsets while retaining the measured pitch.
        phase = float(np.median(centers - np.arange(len(centers))*pitch))
        candidates = [b for b in local if b.bbox[2]-b.bbox[0] >= 1.65*pitch and
                      (b.bbox[3]-b.bbox[1] < 1.5*(b.bbox[2]-b.bbox[0]) or
                       b.bbox[2]-b.bbox[0] >= 2.2*pitch or _ascii_noise(b.text))]
        bands = []
        while candidates:
            group = [candidates.pop(0)]
            changed = True
            while changed:
                changed = False
                for b in candidates[:]:
                    if any(max(0, max(b.bbox[0], a.bbox[0])-min(b.bbox[2], a.bbox[2])) <= .3*pitch and
                           max(0, max(b.bbox[1], a.bbox[1])-min(b.bbox[3], a.bbox[3])) <= 2*pitch for a in group):
                        group.append(b); candidates.remove(b); changed = True
            bands.append(group)
        for group in bands:
            if len(group) < 2 and not any(b.bbox[2]-b.bbox[0] >= 2.2*pitch or _ascii_noise(b.text) for b in group):
                continue
            x1 = max(int(rx1), 0, min(b.bbox[0] for b in group)); x2 = min(int(rx2), width, max(b.bbox[2] for b in group))
            y1 = max(0, min(b.bbox[1] for b in group)); y2 = min(height, max(b.bbox[3] for b in group))
            parent = group[0]
            item = {'line_id': parent.line_id, 'adopted': False, 'absorbed_line_ids': [],
                    'mode': 'grid_band_reconstruct', 'pitch': pitch, 'child_boxes': []}
            audit.append(item)
            if x2 <= x1 or y2 <= y1:
                item['skip_reason'] = 'empty_band'; continue
            # Snap to nearest grid boundaries, but never expand into a reliable neighbour.
            boundary = lambda x: phase + (round((x-phase)/pitch-.5)+.5)*pitch
            left = max(int(rx1), 0, int(round(boundary(x1))))
            right = min(int(rx2), width, int(round(boundary(x2))))
            protected = [b for b in local if b not in group and b in vertical and
                         b.bbox[2]-b.bbox[0] < 1.45*pitch and
                         (b.bbox[1] < y1 or b.bbox[3] > y2 or b.bbox[0] < x1 or b.bbox[2] > x2)]
            for b in protected:
                if b.bbox[1] < y2 and b.bbox[3] > y1:
                    if b.bbox[2] <= x1: left = max(left, b.bbox[2])
                    if b.bbox[0] >= x2: right = min(right, b.bbox[0])
            if right-left < 1.65*pitch:
                item['skip_reason'] = 'narrow_band'; continue
            vert = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, int(pitch)))))
            horiz = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, int(pitch)), 1)))
            clean = cv2.subtract(binary, cv2.bitwise_or(vert, horiz))
            k0 = int(np.floor((left-phase)/pitch-.5))-1
            k1 = int(np.ceil((right-phase)/pitch-.5))+1
            predictions = [phase+(k+.5)*pitch for k in range(k0,k1+1) if left+.4*pitch < phase+(k+.5)*pitch < right-.4*pitch]
            cuts = []
            for pred in predictions:
                cut, reason = _grid_cut(binary, clean, pred, y1, y2, pitch)
                if cut is None and any(_ascii_noise(b.text) for b in group):
                    cut = int(round(pred))
                    item.setdefault('predicted_cuts', []).append(cut)
                if cut is None:
                    break
                cuts.append(cut)
            if len(cuts) != len(predictions) or not cuts:
                item['skip_reason'] = 'unreliable_grid_cut'; continue
            # A long neighbouring column can extend across the original band
            # edge. Do not expand the band into a grid cell mostly occupied by it.
            for b in local:
                if b in group or b not in vertical:
                    continue
                bx1, by1, bx2, by2 = b.bbox
                if by2-by1 < 3*(bx2-bx1) or by1 >= y2 or by2 <= y1:
                    continue
                if bx1 < x1 and cuts and min(bx2, cuts[0])-max(bx1, left) > .6*(cuts[0]-left):
                    left = cuts.pop(0)
                if bx2 > x2 and cuts and min(bx2, right)-max(bx1, cuts[-1]) > .6*(right-cuts[-1]):
                    right = cuts.pop()
            # A noisy, exceptionally wide detection may itself extend past the
            # real text grid into the book edge. Keep a short, narrow vertical
            # edge detection there instead of absorbing the whole outer cell.
            if cuts and any(_ascii_noise(b.text) for b in group):
                if any(b not in group and b in vertical and b.bbox[0] >= cuts[-1] and
                       b.bbox[2] <= right and b.bbox[3]-b.bbox[1] < 2.5*pitch and
                       b.bbox[2]-b.bbox[0] < .7*pitch and b.bbox[1] < y2 and b.bbox[3] > y1
                       for b in local):
                    right = cuts.pop()
            if not cuts or right-left < 1.65*pitch:
                item['skip_reason'] = 'narrow_band'; continue
            item['cuts'] = cuts
            band_box = [left,y1,right,y2]
            absorbed = []
            for b in local:
                if b in group or b not in output or b in protected:
                    continue
                area = max(1,(b.bbox[2]-b.bbox[0])*(b.bbox[3]-b.bbox[1]))
                if _intersection(b.bbox, band_box)/area >= .70 and (b.bbox[3]-b.bbox[1] < 1.5*(b.bbox[2]-b.bbox[0]) or float(b.conf or 0) < .75 or _ascii_noise(b.text) or b.bbox[3]-b.bbox[1] < 2.5*pitch):
                    absorbed.append(b)
            replaced = group + absorbed
            children = []
            edges = [left]+cuts+[right]
            for i in reversed(range(len(edges)-1)):
                xa, xb = edges[i]+2, edges[i+1]-2
                if xb <= xa: continue
                top, bottom = y1, y2
                for b in protected:
                    if b.bbox[0] < xb and b.bbox[2] > xa:
                        if b.bbox[3] <= y1: top = max(top, b.bbox[3])
                        elif b.bbox[1] >= y2: bottom = min(bottom, b.bbox[1])
                ink = clean[top:bottom, xa:xb]
                if ink.size == 0 or np.count_nonzero(ink) < max(20, pitch*.5): continue
                yy, xx = np.nonzero(ink)
                top0 = top
                top = max(top, top0+int(yy.min())-2)
                bottom = min(bottom, top0+int(yy.max())+3)
                crop = image[top:bottom, xa:xb]
                if crop.size == 0: continue
                rotated = crop.shape[0]/max(1,crop.shape[1]) >= 1.5
                text, conf = fn(np.ascontiguousarray(np.rot90(crop) if rotated else crop))
                text = str(text or '').strip()
                single_cjk = _cjk_count(text)
                if (crop.shape[1] >= 40 and crop.shape[0]/crop.shape[1] >= 1.8 and
                    (not _valid(text) or float(conf or 0) < .72 or
                     single_cjk < .45*crop.shape[0]/crop.shape[1])):
                    projection = np.count_nonzero(clean[top:bottom, xa:xb], axis=0)
                    lo, hi = int(.35*len(projection)), max(int(.65*len(projection)), int(.35*len(projection))+1)
                    center = len(projection)//2
                    choices = np.flatnonzero(projection[lo:hi] == projection[lo:hi].min()) + lo
                    split = int(min(choices, key=lambda x: abs(x-center)))
                    if projection[split] > .8*np.median(projection):
                        split = center
                    tracks = []
                    for sub in (crop[:, split:], crop[:, :split]):
                        if not sub.size:
                            break
                        sub_rotated = sub.shape[0]/max(1, sub.shape[1]) >= 1.5
                        sub_text, sub_conf = fn(np.ascontiguousarray(np.rot90(sub) if sub_rotated else sub))
                        sub_text = str(sub_text or '').strip()
                        if not _grid_text_valid(sub_text, sub_conf, .70):
                            break
                        tracks.append((sub_text, float(sub_conf or 0), _cjk_count(sub_text)))
                    if len(tracks) == 2:
                        total = sum(t[2] for t in tracks)
                        weighted = sum(t[1]*t[2] for t in tracks)/total
                        if total >= max(6, 2*single_cjk) and weighted >= .65:
                            text = ''.join(t[0] for t in tracks)
                            conf = weighted
                if not _grid_text_valid(text, conf): continue
                child = deepcopy(parent)
                child.line_id = parent.line_id+'_G'+str(i+1)
                child.block_ref = f'{parent.page_id}:{child.line_id}'
                child.parent_block_ref = parent.block_ref
                child.bbox = [xa,top,xb,bottom]
                child.text = child.quote = child.text_original = child.text_norm = text
                child.conf = float(conf or 0); child.kind = 'paragraph'; child.segments = []
                child.source_hash = source_hash_of(child.page_id, child.line_id, child.bbox, text)
                children.append(child)
            old_chars = sum(len(re.findall(r'[\u3400-\u9fff]', b.text or '')) for b in replaced)
            new_chars = sum(_cjk_count(c.text) for c in children)
            noisy_band = any(_ascii_noise(b.text) for b in replaced) or all(
                b.bbox[3]-b.bbox[1] < 1.5*(b.bbox[2]-b.bbox[0]) for b in replaced)
            required_chars = max(8, .55*old_chars) if noisy_band else max(2, .5*old_chars)
            if len(children) < 2 or new_chars < required_chars:
                item['reject_reason'] = 'ink_or_recognition_quality'; continue
            if any(sum(_intersection(c.bbox, b.bbox) for c in children) >
                   sum(_intersection(r.bbox, b.bbox) for r in replaced)
                   for b in output if b not in replaced):
                item['reject_reason'] = 'new_overlap'; continue
            index = min(output.index(b) for b in group)
            output[:] = [b for b in output if b not in replaced]
            output[index:index] = children
            item.update(adopted=True, absorbed_line_ids=[b.line_id for b in replaced if b is not parent], child_boxes=[c.bbox for c in children])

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
    _reconstruct_grid_bands(image, binary, output, regions, fn, audit)
    return output, audit
