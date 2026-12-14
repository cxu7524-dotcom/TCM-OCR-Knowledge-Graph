"""Deterministic, image-verified vertical bands in a corrected half-page column."""
from __future__ import annotations

import math

import cv2
import numpy as np


def _box(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        b = [float(v) for v in value]
        if not all(math.isfinite(v) for v in b) or b[2] <= b[0] or b[3] <= b[1]:
            return None
        return b
    except (TypeError, ValueError):
        return None


def _native(value):
    if isinstance(value, np.ndarray):
        return _native(value.tolist())
    if isinstance(value, np.generic):
        return _native(value.item())
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_native(v) for v in value]
    return value


def classify_bands(mask, column, groups, detections):
    """Classify bounded column regions in absolute half-open coordinates."""
    x0, y0, x1, y1 = map(int, column)
    width, height = x1 - x0, y1 - y0
    if width <= 0 or height <= 0 or x0 < 0 or y0 < 0 or y1 > mask.shape[0] or x1 > mask.shape[1]:
        raise ValueError('column must be a positive, bounded rectangle')
    ink = np.ascontiguousarray(mask[y0:y1, x0:x1] != 0, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.zeros(count, dtype=np.uint8)
    components = []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < max(2, width * width * .001) or (w <= max(1, width * .025) and h > width):
            continue
        keep[i] = 1
        components.append((x, y, x + w, y + h, area))
    clean = keep[labels]
    comp = np.asarray(components, dtype=np.int32).reshape(-1, 5)
    occupied = np.any(clean, axis=1)
    cuts = max(1, int(round(.075 * width)))
    seam0, seam1 = int(width * .43), max(int(width * .57), int(width * .43) + 1)
    mid = width // 2
    def metrics(lo, hi):
        patch = clean[lo:hi]
        left = int(np.count_nonzero(patch[:, :mid]))
        right = int(np.count_nonzero(patch[:, mid:]))
        valley = int(np.count_nonzero(patch[:, seam0:seam1]))
        side_density = (left + right) / max(1, width * (hi - lo))
        central_density = valley / max(1, (seam1 - seam0) * (hi - lo))
        paired = min(left, right) >= .22 * max(left, right, 1)
        low_valley = central_density <= .55 * side_density
        cross = bool(np.any((comp[:, 0] < .38 * width) & (comp[:, 2] > .62 * width) &
                            (comp[:, 2] - comp[:, 0] >= .58 * width) &
                            (comp[:, 3] > lo) & (comp[:, 1] < hi) &
                            (comp[:, 4] >= .035 * width * width)))
        return left, right, paired, low_valley, cross

    # Strong Stage8 geometry uses independent, similarly sized tracks near the
    # column centre. A broad main detector box does not replace those tracks.
    proposals = []
    for index, group in enumerate(groups or []):
        if not isinstance(group, dict):
            continue
        box = _box(group.get('group_bbox')) or _box(group.get('main_bbox'))
        if not box or box[2] <= x0 or box[0] >= x1:
            continue
        lo, hi = max(0, math.floor(box[1]) - y0), min(height, math.ceil(box[3]) - y0)
        if hi <= lo:
            continue
        r, l = _box(group.get('right_bbox')), _box(group.get('left_bbox'))
        strong = False
        if r and l:
            a, b = sorted((r, l), key=lambda t: (t[0] + t[2]) / 2)
            ca, cb = (a[0] + a[2]) / 2 - x0, (b[0] + b[2]) / 2 - x0
            wa, wb = a[2] - a[0], b[2] - b[0]
            coverage = [max(0, min(t[2], x1) - max(t[0], x0)) / (t[2] - t[0])
                        for t in (a, b)]
            strong = (.12 * width <= ca <= .48 * width and
                      .52 * width <= cb <= .88 * width and
                      cb - ca >= .25 * width and
                      max(wa, wb) <= .75 * width and
                      min(coverage) >= .65 and
                      a[2] - b[0] <= .2 * width and
                      min(a[3], b[3]) > max(a[1], b[1]))
            if strong:
                # Count each side separately, so overlapping envelopes cannot
                # count the same central stroke as two tracks.
                left, right, _, _, cross = metrics(lo, hi)
                def track_ink(t, start, end):
                    xa = max(start, math.floor(t[0]) - x0)
                    xb = min(end, math.ceil(t[2]) - x0)
                    ya = max(lo, math.floor(t[1]) - y0)
                    yb = min(hi, math.ceil(t[3]) - y0)
                    return int(np.count_nonzero(clean[ya:yb, xa:xb])) if xa < xb and ya < yb else 0
                side_ink = (track_ink(a, 0, mid), track_ink(b, mid, width))
                strong = (min(left, right, *side_ink) >= max(2, .004 * width * width) and
                          not (hi - lo <= .8 * width and cross))
            if strong:
                lo = max(lo, math.floor(min(a[1], b[1])) - y0)
                hi = min(hi, math.ceil(max(a[3], b[3])) - y0)
        proposals.append((lo, hi, index, group, strong))
    # Suppress substantially overlapping proposals deterministically, preferring
    # stronger geometry and then the earlier Stage8 group.
    accepted = []
    for proposal in sorted(proposals, key=lambda p: (not p[4], p[2])):
        lo, hi = proposal[:2]
        if any(max(0, min(hi, q[1]) - max(lo, q[0])) >= .7 * min(hi-lo, q[1]-q[0]) for q in accepted):
            continue
        accepted.append(proposal)

    # Claim trusted seed intervals before making observations from ink blocks.
    # Search only near the seed boundary, never across a substantial glyph.
    projection = np.count_nonzero(clean, axis=1)
    anchors = []
    radius = max(1, int(round(.08 * width)))
    def boundary(y, lower, upper):
        choices = range(max(lower, y - radius), min(upper, y + radius) + 1)
        return min(choices, key=lambda k: (
            int(projection[k-1] if k else 0) + int(projection[k] if k < height else 0),
            abs(k-y), k))
    for lo, hi, idx, group, strong in sorted(accepted):
        if not strong:
            continue
        lo = boundary(lo, 0, height - 1)
        hi = boundary(hi, lo + 1, height)
        if anchors and lo < anchors[-1][1]:
            # Competing seeds share the nearest low-projection boundary.
            lower, upper = anchors[-1][0] + 1, hi - 1
            if lower > upper:
                continue
            split = boundary((lo + anchors[-1][1]) // 2, lower, upper)
            anchors[-1][1] = split
            lo = split
        if lo < hi:
            anchors.append([lo, hi, idx, group])

    # Detection geometry proposes intervals only; labels never decide size.
    boxes = [_box(d.get('box')) for d in (detections or []) if isinstance(d, dict)]
    boxes = [b for b in boxes if b and .12*width <= b[2]-b[0] <= .8*width
             and max(0, min(b[2], x1)-max(b[0], x0)) >= .85*(b[2]-b[0])]
    candidates = []
    for i, a in enumerate(boxes):
        for b in boxes[i+1:]:
            ca, cb = sorted(((a[0]+a[2])/2, (b[0]+b[2])/2))
            lo, hi = max(a[1], b[1], y0), min(a[3], b[3], y1)
            if (.25*width <= cb-ca <= .72*width and hi-lo >= 1.5*width and
                    hi-lo >= .5*min(a[3]-a[1], b[3]-b[1])):
                candidates.append((int(math.ceil(lo-y0)), int(math.floor(hi-y0)), 'dual'))
    for b in boxes:
        lo, hi = max(b[1], y0), min(b[3], y1)
        if b[2]-b[0] <= .6*width and hi-lo >= 1.5*width:
            candidates.append((int(math.ceil(lo-y0)), int(math.floor(hi-y0)), 'single'))

    # A straight, possibly shifted seam must separate sustained ink on both
    # sides. Wide connected glyphs crossing it are strong counter-evidence.
    def local_evidence(lo, hi):
        patch = clean[lo:hi]
        hist = patch.sum(axis=0, dtype=np.int64)
        sw = max(1, int(round(.08*width)))
        seams = range(max(sw, int(.28*width)), min(width-sw, int(.72*width))+1)
        seam = min(seams, key=lambda x: (int(hist[x-sw//2:x+(sw+1)//2].sum()), abs(x-mid)))
        left, right = patch[:, :seam], patch[:, seam:]
        lrows = float(np.mean(np.any(left, axis=1)))
        rrows = float(np.mean(np.any(right, axis=1)))
        seam_ink = int(hist[seam-sw//2:seam+(sw+1)//2].sum())
        density = int(hist.sum()) / max(1, width*(hi-lo))
        low = seam_ink / max(1, sw*(hi-lo)) <= .35*density
        wide = ((comp[:, 0] < seam-.18*width) & (comp[:, 2] > seam+.18*width) &
                (comp[:, 2]-comp[:, 0] >= .55*width) &
                (comp[:, 3] > lo) & (comp[:, 1] < hi) &
                (comp[:, 3]-comp[:, 1] <= 1.5*width) &
                (comp[:, 4] >= .035*width*width))
        across = (np.any(patch[:, :max(1, int(seam-.18*width))], axis=1) &
                  np.any(patch[:, seam-sw//2:seam+(sw+1)//2], axis=1) &
                  np.any(patch[:, min(width-1, int(seam+.18*width)):], axis=1))
        crossing = bool(np.any(wide) or np.mean(across) >= .3)
        xs = np.flatnonzero(hist)
        span = int(xs[-1]-xs[0]+1) if len(xs) else 0
        return seam, lrows, rrows, low, crossing, span

    # Short seeds need an actual separator in the image; inspect nearby ink
    # as well so a fragment of a larger crossing glyph cannot claim a band.
    checked = []
    step_context = max(1, int(round(.2*width)))
    for anchor in anchors:
        lo, hi = anchor[:2]
        if hi-lo <= .8*width:
            _, _, _, low, cross, _ = local_evidence(lo, hi)
            _, _, _, _, nearby_cross, _ = local_evidence(max(0, lo-step_context), min(height, hi+step_context))
            patch = clean[lo:hi]
            starts = np.count_nonzero((patch[:, 1:] != 0) & (patch[:, :-1] == 0), axis=1) + patch[:, 0]
            fragmented = np.mean(starts >= 3) >= .25
            if not low or cross or nearby_cross or fragmented:
                continue
        checked.append(anchor)
    anchors = checked

    windows = []
    observations = []
    step = max(1, int(round(.5*width)))
    for lo, hi, kind in candidates:
        if kind == 'single' and any(k == 'dual' and max(0, min(hi, b)-max(lo, a)) >= .5*(hi-lo)
                                    for a, b, k in candidates):
            continue
        for start in range(lo, hi, step):
            end = min(hi, start+step)
            if end-start < .25*width:
                continue
            # Inspect a wider neighbourhood for stable ink statistics while
            # assigning only the central step.
            a, b = max(lo, start-step//2), min(hi, end+step//2)
            seam, lr, rr, low, cross, span = local_evidence(a, b)
            dual = kind == 'dual' and min(lr, rr) >= .4 and low and not cross
            single = (kind == 'single' and span >= .16*width and span <= .6*width
                      and max(lr, rr) >= .4 and not cross)
            observations.append((start, end, low, cross))
            if dual or single:
                windows.append((start, end, 'dual' if dual else 'single', seam, lr, rr, span))

    # Split continuous foreground at anchor and local evidence edges.
    # its own whitespace observations and cannot vote over an anchor.
    edges = sorted({0, height, *(v for a in anchors for v in a[:2]),
                    *(v for w in windows for v in w[:2])})
    blocks = []
    for lower, upper in zip(edges, edges[1:]):
        ys = np.flatnonzero(occupied[lower:upper]) + lower
        if not len(ys):
            continue
        start = prev = int(ys[0])
        for yy in ys[1:]:
            yy = int(yy)
            if yy - prev - 1 >= cuts:
                blocks.append((start, prev + 1))
                start = yy
            prev = yy
        blocks.append((start, prev + 1))

    # Detection pairs can corroborate a local block, but cannot create ink.
    def detection_pair(lo, hi):
        left = [b for b in boxes if (b[0]+b[2])/2 < x0+mid and b[3] > y0+lo and b[1] < y0+hi]
        right = [b for b in boxes if (b[0]+b[2])/2 >= x0+mid and b[3] > y0+lo and b[1] < y0+hi]
        return any(min(a[3], b[3]) - max(a[1], b[1]) >= .3 * min(a[3]-a[1], b[3]-b[1]) for a in left for b in right)

    info = []
    for lo, hi in blocks:
        left, right, paired, valley, cross = metrics(lo, hi)
        compact = hi-lo <= .65*width
        xs = np.flatnonzero(np.any(clean[lo:hi], axis=0))
        span = int(xs[-1]-xs[0]+1) if len(xs) else 0
        side = 'dual' if paired else ('single_left' if left > right else 'single_right')
        info.append({'lo': lo, 'hi': hi, 'compact': compact, 'side': side,
                     'valid': compact and (valley if paired else span >= .12*width) and not cross,
                     'paired': paired, 'valley': valley, 'cross': cross,
                     'det': detection_pair(lo, hi)})
    # Repeated local blocks form a region, not independent row-level votes.
    small = [False] * len(info)
    reason = [''] * len(info)
    for i, item in enumerate(info):
        lo, hi = item['lo'], item['hi']
        anchor = next((a for a in anchors if a[0] <= lo and hi <= a[1]), None)
        if anchor:
            small[i], reason[i] = True, 'stage8_dual_geometry'
            continue
        local = [w for w in windows if w[0] <= lo and w[1] >= hi]
        if local:
            best = min(local, key=lambda w: w[2] != 'dual')
            small[i], reason[i] = True, 'local_detection_' + best[2]
            continue
        for a, b, _, group, strong in accepted:
            overlap = max(0, min(hi, b)-max(lo, a))
            if overlap < .5 * (hi-lo):
                continue
            if strong:
                continue
            if item['valid'] and item['paired']:
                small[i], reason[i] = True, 'group_and_local_pair'
                break
        if item['valid'] and item['paired'] and item['det']:
            small[i], reason[i] = True, 'paired_detections'
    i = 0
    while i < len(info):
        if not info[i]['valid']:
            i += 1
            continue
        j = i + 1
        while j < len(info) and info[j]['valid'] and info[j]['lo'] - info[j-1]['hi'] <= .45*width:
            j += 1
        run = info[i:j]
        if len(run) >= 3:
            # Consistent single-side rhythm or repeated two-sided valleys.
            sides = [v['side'] for v in run]
            if sides.count('dual') >= 2 or max(sides.count('single_left'), sides.count('single_right')) >= 3:
                for k in range(i, j):
                    small[k] = True
                    if not reason[k]:
                        reason[k] = 'local_small_rhythm'
        i = j
    # Join nearby blocks only when their region decisions agree.
    regions = []
    for i, item in enumerate(info):
        state = 'SMALL' if small[i] else 'LARGE'
        if regions and regions[-1][2] == state and item['lo'] - regions[-1][1] <= .45*width:
            regions[-1][1] = item['hi']
            regions[-1][3].append(i)
        else:
            regions.append([item['lo'], item['hi'], state, [i]])
    # Replace the individual observations inside each anchor with its full
    # interval, including short internal whitespace and unequal track tails.
    outside = []
    for lo, hi, state, indices in regions:
        pieces = [(lo, hi)]
        for a, b, _, _ in anchors:
            pieces = [(u, min(v, a)) for u, v in pieces if u < a] + [
                (max(u, b), v) for u, v in pieces if v > b]
        for u, v in pieces:
            if u < v:
                outside.append([u, v, state, [k for k in indices
                                if info[k]['lo'] < v and info[k]['hi'] > u]])
    regions = outside + [[a, b, 'SMALL', [k for k, item in enumerate(info)
                          if item['lo'] < b and item['hi'] > a]]
                         for a, b, _, _ in anchors]
    regions.sort(key=lambda region: (region[0], region[1]))
    result = []
    def emit(lo, hi, state, indices):
        if hi <= lo:
            return
        left, right, _, _, _ = metrics(lo, hi)
        hint = 'unknown'
        seed = None
        reasons = ['no_foreground'] if state == 'GAP' else ['large_or_uncertain']
        if state == 'SMALL':
            anchor = next((a for a in anchors if a[0] == lo and a[1] == hi), None)
            hint = 'dual' if anchor else ('dual' if min(left, right) >= .25 * max(left, right, 1) else ('single_left' if left > right else 'single_right'))
            reasons = list(dict.fromkeys(reason[k] for k in indices if reason[k]))
            if anchor:
                reasons = ['stage8_dual_geometry']
                seed = _native(anchor[3])
            candidates = [(max(0, min(hi, b)-max(lo, a)), strong, -idx, group)
                          for a, b, idx, group, strong in accepted]
            if candidates:
                best = max(candidates, key=lambda v: v[:3])
                if best[0] and seed is None:
                    seed = _native(best[3])
        result.append({'state': state, 'y0': int(y0+lo), 'y1': int(y0+hi),
                       'hint': hint, 'seed': seed, 'reasons': reasons,
                       'evidence': {'left_ink': left, 'right_ink': right,
                                    'blocks': len(indices),
                                    'trusted_seed': bool(state == 'SMALL' and any(a[0] == lo and a[1] == hi for a in anchors)),
                                    'center_valley_blocks': sum(int(info[k]['valley']) for k in indices),
                                    'crossing_blocks': sum(int(info[k]['cross']) for k in indices),
                                    'local_observations': sum(1 for w in observations if w[0] < hi and w[1] > lo),
                                    'local_low_seam': sum(int(w[2]) for w in observations if w[0] < hi and w[1] > lo),
                                    'local_crossing': sum(int(w[3]) for w in observations if w[0] < hi and w[1] > lo),
                                    'local_windows': [dict(y0=int(y0+w[0]), y1=int(y0+w[1]),
                                                           kind=w[2], seam_x=int(x0+w[3]),
                                                           left_rows=float(w[4]), right_rows=float(w[5]),
                                                           ink_span=int(w[6]))
                                                      for w in windows if w[0] < hi and w[1] > lo]}})
    cursor = 0
    for lo, hi, state, indices in regions:
        emit(cursor, lo, 'GAP', [])
        emit(lo, hi, state, indices)
        cursor = hi
    emit(cursor, height, 'GAP', [])
    return result

