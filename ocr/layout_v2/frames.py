"""Conservative frame and spread geometry in original-image coordinates."""
from __future__ import annotations

import cv2
import numpy as np


def _lines(ink, horizontal, minimum):
    """Near-axis Hough segments, merged when they describe the same rule."""
    h, w = ink.shape
    # Short openings remove glyphs before Hough while retaining slightly slanted rules.
    length = max(5, int(minimum * .05))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1) if horizontal else (1, length))
    filtered = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
    raw = cv2.HoughLinesP(filtered, 1, np.pi / 360, max(12, int(minimum * .55)),
                          minLineLength=max(10, int(minimum)),
                          maxLineGap=max(3, int(minimum * .08)))
    lines = []
    if raw is None:
        return lines
    for x0, y0, x1, y1 in raw.reshape(-1, 4):
        a, b, c, d = (x0, x1, y0, y1) if horizontal else (y0, y1, x0, x1)
        if abs(b - a) < minimum or abs(d - c) > max(2, abs(b - a) * .035):
            continue
        lines.append([int(min(a, b)), int(max(a, b)) + 1, (int(c) + int(d)) / 2])
    lines.sort(key=lambda q: q[2])
    merged = []
    for a, b, pos in lines:
        match = next ( (v for v in merged if abs(v[2] - pos) <= max(3, (h if horizontal else w) * .006)
                       and min(b, v[1]) - max(a, v[0]) > .45 * min(b-a, v[1]-v[0])), None)
        if match is None:
            merged.append([a, b, pos])
        else:
            match[0], match[1] = min(a, match[0]), max(b, match[1])
            match[2] = (match[2] + pos) / 2
    return merged


def _rectangles(horiz, vert, w, h):
    boxes = []
    for i, top in enumerate(horiz):
        for bottom in horiz[i + 1:]:
            if bottom[2] - top[2] < .3 * h:
                continue
            l, r = max(top[0], bottom[0]), min(top[1], bottom[1])
            if r - l < .16 * w or r - l < .15 * h:
                continue
            overlap = (r-l) / max(top[1]-top[0], bottom[1]-bottom[0])
            if overlap < .7:
                continue
            # Hough may return only the central part of a slanted rule.
            if abs(top[0]-bottom[0]) <= .12*w:
                l = min(top[0], bottom[0])
            if abs(top[1]-bottom[1]) <= .12*w:
                r = max(top[1], bottom[1])
            # Vertical borders must span most of the distance between horizontal rules.
            vs = [v for v in vert if v[0] <= top[2] + .12*h and v[1] >= bottom[2] - .12*h]
            tol = max(5, .035*w)
            left = [v for v in vs if abs(v[2]-l) <= tol]
            right = [v for v in vs if abs(v[2]-r) <= tol]
            if not left or not right:
                continue
            x0 = int(round(min(left, key=lambda v: abs(v[2]-l))[2]))
            x1 = int(round(min(right, key=lambda v: abs(v[2]-r))[2])) + 1
            y0, y1 = int(round(top[2])), int(round(bottom[2])) + 1
            boxes.append([max(0, x0), max(0, y0), min(w, x1), min(h, y1)])
    return boxes


def _frame(ink, boxes, x0, x1, horiz, vert):
    h, w = ink.shape
    width = x1 - x0
    # Detect shorter fragments within this leaf, then join fragments on the
    # same rule.  The local threshold retains faint rules on uneven paper.
    rules = _lines(ink[:, x0:x1], True, max(12, .10*width))
    rows = []
    for a, b, y in rules:
        a, b = a+x0, b+x0
        row = next((r for r in rows if abs(r[2]-y) <= max(4, .012*h)
                    and a <= r[1]+.25*width and b >= r[0]-.25*width), None)
        if row is None:
            rows.append([a, b, y])
        else:
            row[0], row[1] = min(row[0], a), max(row[1], b)
            row[2] = (row[2]+y)/2
    rules = [r for r in rows if r[1]-r[0] >= .4*width and .025*h < r[2] < .975*h]
    pairs = []
    for top in rules:
        for bottom in rules:
            overlap = min(top[1], bottom[1])-max(top[0], bottom[0])
            if bottom[2]-top[2] < .3*h or overlap < .25*min(top[1]-top[0], bottom[1]-bottom[0]):
                continue
            pairs.append((top, bottom))
    if pairs:
        bottom_y = max(b[2] for _, b in pairs)
        eligible = [(a, b) for a, b in pairs if b[2] >= bottom_y-.025*h]
        outer_top = min(a[2] for a, _ in eligible)
        top, bottom = max((pair for pair in eligible if pair[0][2] <= outer_top+.15*h),
                          key=lambda pair: pair[0][2])
        left, right = min(top[0], bottom[0]), max(top[1], bottom[1])
        spanning = [v for v in vert if x0 <= v[2] < x1 and
                    v[0] <= top[2]+.12*h and v[1] >= bottom[2]-.12*h]
        for v in spanning:
            if abs(v[2]-left) <= .04*width:
                left = int(round(v[2]))
            if abs(v[2]-right) <= .04*width:
                right = int(round(v[2]))+1
        # Body ink aligned near both rules can support a missing rule end.
        body = ink[max(0, int(top[2]+.04*h)):min(h, int(bottom[2]-.04*h)), x0:x1] > 0
        if body.size:
            projection = body.sum(axis=0)
            xs = np.flatnonzero(projection >= max(3, .025*body.shape[0]))
            if len(xs):
                left = min(left, x0+int(xs[0]))
                right = max(right, x0+int(xs[-1])+1)
        return [max(x0, left), int(round(top[2])), min(x1, right), int(round(bottom[2]))+1], 'rules'
    candidates = [b for b in boxes if b[0] >= x0 and b[2] <= x1
                  and b[2]-b[0] >= .25*width]
    if candidates:
        return max(candidates, key=lambda b: (b[2]-b[0])*(b[3]-b[1])), 'rules'
    # Conservative fallback: remove thin edge bands and use robust ink projections.
    sub = ink[:, x0:x1] > 0
    if not sub.any():
        return None, 'blank'
    hh, ww = sub.shape
    sub = sub.copy()
    sub[:max(1, int(.025*hh)), :] = False
    sub[-max(1, int(.025*hh)):, :] = False
    sub[:, :max(1, int(.025*ww))] = False
    sub[:, -max(1, int(.025*ww)):] = False
    xp, yp = sub.sum(axis=0), sub.sum(axis=1)
    xs = np.flatnonzero(xp >= max(2, .008*hh))
    ys = np.flatnonzero(yp >= max(2, .008*ww))
    if len(xs) < .04*ww or len(ys) < .08*hh:
        return None, 'insufficient_ink'
    return [x0+int(xs[0]), int(ys[0]), x0+int(xs[-1])+1, int(ys[-1])+1], 'projection'


def locate_frames(image):
    """Return right-first half pages and body frames, with half-open integer bounds.

    A spread requires two separate ruled rectangles, or a long spine extending
    beyond a ruled rectangle. Whitespace alone is never a spread signal.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError('image must be a nonempty BGR image')
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Otsu separates dark ruling from paper while excluding faint watermarks.
    threshold, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if threshold >= 245:
        ink = np.zeros_like(gray)
    # A continuous binding is independent of whether either page has a frame.
    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY_INV, 31, 13)
    spine_mask = cv2.morphologyEx(adaptive, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, int(.01*h)))))
    spine_mask = cv2.dilate(spine_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(round(.007*w))), 1)))
    if h >= 6:
        bands = np.array([part.mean(axis=0) / 255 for part in np.array_split(spine_mask, 6)])
        supported = (bands >= .55).all(axis=0)
    else:
        supported = np.zeros(w, dtype=bool)
    runs = np.flatnonzero(np.diff(np.r_[False, supported, False])).reshape(-1, 2)
    spines = [int((a+b)//2) for a, b in runs if .25*w <= (a+b)/2 <= .75*w]
    horizontal = _lines(ink, True, max(12, .14*w))
    vertical = _lines(ink, False, max(12, .3*h))
    boxes = _rectangles(horizontal, vertical, w, h)
    split, reason = None, 'insufficient_spread_evidence'
    pairs = []
    for a in boxes:
        for b in boxes:
            if a[2] > b[0]:
                continue
            gap = b[0]-a[2]
            mid = (a[2]+b[0]) // 2
            if not .25*w <= mid <= .75*w or gap > .22*w:
                continue
            if min(a[3], b[3])-max(a[1], b[1]) < .55*min(a[3]-a[1], b[3]-b[1]):
                continue
            pairs.append((min(a[2]-a[0], b[2]-b[0]) - gap, mid))
    # A rule crossing the candidate near both body boundaries indicates an
    # ordinary divider inside a single frame, rather than a binding.
    valid_spines = []
    for x in spines:
        tolerance = max(2, int(round(.007*w)))
        crossing = []
        nearby = []
        for q in horizontal:
            if not (q[0] < x-.1*w and q[1] > x+.1*w and .025*h < q[2] < .975*h):
                continue
            nearby.append(q)
            y = int(round(q[2]))
            strip = adaptive[max(0, y-3):min(h, y+4), max(0, x-tolerance):min(w, x+tolerance+1)]
            if strip.size and np.mean(np.any(strip > 0, axis=0)) >= .9:
                crossing.append(q)
        if any(b[2]-a[2] >= .3*h for a in crossing for b in crossing):
            continue
        # When Hough bridges a gap, require the binding itself to continue
        # above and below the apparent body rules.
        if nearby and max(q[2] for q in nearby)-min(q[2] for q in nearby) >= .3*h:
            top = int(min(q[2] for q in nearby))
            bottom = int(max(q[2] for q in nearby))
            above = spine_mask[max(0, top-int(.07*h)):max(0, top-int(.02*h)), x]
            below = spine_mask[min(h, bottom+int(.02*h)):min(h, bottom+int(.07*h)), x]
            if not len(above) or not len(below) or np.mean(above > 0) < .55 or np.mean(below > 0) < .55:
                continue
        valid_spines.append(x)
    if valid_spines:
        split, reason = min(valid_spines, key=lambda x: abs(x-w/2)), 'continuous_spine'
    elif pairs:
        split, reason = max(pairs)[1], 'paired_frames'
    else:
        # A spine must extend well outside a frame; a body ruling cannot qualify.
        candidates = []
        for box in boxes:
            for v in vertical:
                x = int(round(v[2]))
                if not .25*w <= x <= .75*w or box[0] < x < box[2]:
                    continue
                if min(abs(x-box[0]), abs(x-box[2])) > .18*w:
                    continue
                if v[0] <= box[1]-.07*h and v[1] >= box[3]+.07*h:
                    candidates.append(x)
        # Broad dark bands can be a binding shadow; require the same extension.
        dark = (gray < min(180, float(np.median(gray)) - 35)).mean(axis=0)
        runs = np.flatnonzero(np.diff(np.r_[False, dark > .8, False])).reshape(-1, 2)
        for a, b in runs:
            x = int((a+b)//2)
            if b-a < max(3, .006*w) or not .25*w <= x <= .75*w:
                continue
            if any(not box[0] < x < box[2] and min(abs(x-box[0]), abs(x-box[2])) <= .18*w
                   and box[1] >= .07*h and box[3] <= .93*h for box in boxes):
                candidates.append(x)
        if candidates:
            split, reason = min(candidates, key=lambda x: abs(x-w/2)), 'spine_outside_frame'
    ranges = [('single', 0, w)] if split is None else [('right', split, w), ('left', 0, split)]
    out = []
    for side, x0, x1 in ranges:
        frame, source = _frame(adaptive, boxes, x0, x1, horizontal, vertical)
        if source == 'projection':
            l, t, r, b = frame
            paper = float(np.median(gray[:, x0:x1]))
            contrast = paper - gray[t:b, l:r].astype(np.float32)
            p99 = np.percentile(contrast, 99)
            strong = np.mean(contrast >= 50)
            # Weak, broad connected patches are unlike repeated text strokes.
            # Measure the original contrast, not adaptive threshold outlines.
            mask = (contrast >= max(13, p99 * .5)).astype(np.uint8)
            count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
            isolated = False
            if count > 1 and mask.any():
                components = stats[1:]
                broad = ((components[:, cv2.CC_STAT_WIDTH] >= .15 * (x1-x0))
                         & (components[:, cv2.CC_STAT_HEIGHT] >= .08 * h))
                isolated = components[broad, cv2.CC_STAT_AREA].sum() >= .7 * mask.sum()
            if strong < .001 and (p99 < 35 or (p99 < .2 * paper and isolated)):
                frame, source = None, 'low_contrast'
        out.append({'side': side, 'bbox': [x0, 0, x1, h], 'frame': frame,
                    'evidence': {'split': reason, 'split_x': split, 'frame': source}})
    return out

