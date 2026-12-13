"""Rebuild a verified two-detection physical column, or abstain.

Coordinates are original-image half-open pixels. Group-external bands are
limited to short potential headings/whitespace; long unresolved bands are not
passed to the large-text recognizer.
"""
from dataclasses import replace
import math
import re

import cv2
import numpy as np

from app.schemas import Block
from .mixed_candidates import _valid_pair
from .mixed_rebuild import _box, _safe_cut, rebuild_block



def _without_edge_rules(image, ink, col, pitch):
    # Only long vertical structure close to the *outer* column edges qualifies.
    # Opening extracts the rule itself, leaving adjacent character strokes for
    # the ordinary crossing check, including where they touch the rule.
    kernel = np.ones((max(4, round(2 * pitch)), 1), np.uint8)
    lines = cv2.morphologyEx(ink.astype('uint8'), cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(lines, 8)
    rule = np.zeros_like(ink)
    edge = max(2, round(.15 * pitch))
    for i in range(1, count):
        x, y, width, height, area = map(int, stats[i])
        if (width <= edge and height >= 2 * pitch and
                (abs(x - col[0]) <= edge or abs(x + width - col[2]) <= edge)):
            rule |= labels == i
    # Recover faint or slightly sloping printed rules that have small breaks.
    # Restrict Hough candidates to a narrow outside strip and require the
    # original pixels along the line to support it over several glyph heights.
    for x0, x1 in ((max(0, col[0]-edge), min(ink.shape[1], col[0]+edge)),
                   (max(0, col[2]-edge), min(ink.shape[1], col[2]+edge))):
        strip = ink[:, x0:x1].astype('uint8')
        found = cv2.HoughLinesP(strip, 1, np.pi/360, max(10, round(pitch)),
                                minLineLength=round(2*pitch), maxLineGap=round(.3*pitch))
        if found is None:
            continue
        for xa, ya, xb, yb in found.reshape(-1, 4):
            span = abs(int(yb)-int(ya))
            if span < 2*pitch or abs(int(xb)-int(xa)) > .025*span+1:
                continue
            xs = np.rint(np.linspace(xa, xb, span+1)).astype(int)
            ys = np.rint(np.linspace(ya, yb, span+1)).astype(int)
            if strip[ys, xs].mean() < .6:
                continue
            line = np.zeros_like(strip)
            cv2.line(line, (int(xa), int(ya)), (int(xb), int(yb)), 1, 3)
            rule[:, x0:x1] |= line.astype(bool) & ink[:, x0:x1]
    clean = image.copy()
    clean[rule] = 255
    return clean, ink & ~rule


def _heading_gap(ink, col, lo, hi, seam, pitch):
    patch = ink[lo:hi, col[0]:col[2]]
    if patch.sum() < 8:
        return 0
    # Join short vertical breaks within one glyph while keeping inter-glyph
    # whitespace. Evaluate each glyph's actual ink, not the envelope length.
    occupied = (patch.sum(axis=1) >= max(3, round(.08*pitch))).astype('uint8')
    bridge = max(1, round(.06 * pitch))
    joined = cv2.morphologyEx(occupied[:, None], cv2.MORPH_CLOSE,
                              np.ones((bridge, 1), np.uint8)).ravel().astype(bool)
    starts = np.flatnonzero(joined & ~np.r_[False, joined[:-1]])
    ends = np.flatnonzero(joined & ~np.r_[joined[1:], False]) + 1
    bands = [(a, b) for a, b in zip(starts, ends) if patch[a:b].sum() >= 8]
    merged = []
    for idx, (a, b) in enumerate(bands):
        prefer_next = (b-a < .35*pitch and idx+1 < len(bands)
                       and bands[idx+1][1]-bands[idx+1][0] < .35*pitch
                       and bands[idx+1][0]-b <= .15*pitch)
        if (not prefer_next and merged and a - merged[-1][1] <= .15*pitch and
                (b-a < .35*pitch or merged[-1][1]-merged[-1][0] < .35*pitch) and
                b-merged[-1][0] <= .9*pitch):
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    bands = merged
    if not 1 <= len(bands) <= 4:
        return None
    for a, b in bands:
        glyph = patch[a:b]
        yy, xx = np.where(glyph)
        if (b-a < .35*pitch or b-a > 1.15*pitch or
                xx.max()-xx.min()+1 < .45*pitch or
                xx.min()+col[0] >= seam-.12*pitch or
                xx.max()+col[0] < seam+.12*pitch):
            return None
        # Two adjacent small tracks can fill the same row band. Require ink
        # through the central strip, rather than merely a wide union box.
        mid = int(round(seam-col[0]))
        radius = max(1, round(.10*pitch))
        if not glyph[:, max(0, mid-radius):min(glyph.shape[1], mid+radius+1)].any():
            return None
        joined_glyph = cv2.morphologyEx(glyph.astype('uint8'), cv2.MORPH_CLOSE,
                                        np.ones((1, 3), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(joined_glyph, 8)
        if not any(x < mid-.12*pitch and x+w > mid+.12*pitch
                   and w >= .45*pitch and area >= .04*pitch*pitch
                   for x, y, w, h, area in stats[1:]):
            return None
    return len(bands)

def rebuild_dense_pair(image, sources, groups, reader, pitch) -> Block | None:
    try:
        image = np.asarray(image)
        if image.ndim not in (2, 3) or not image.size:
            return None
        h, w = image.shape[:2]
        if isinstance(pitch, bool) or not math.isfinite(float(pitch)) or float(pitch) < 4:
            return None
        pitch = float(pitch)
        if len(sources) != 2 or not all(isinstance(s, Block) and s.kind == 'paragraph' for s in sources) or not groups:
            return None
        a, b = sources
        if not a.page_id or a.page_id != b.page_id or not a.line_id or not b.line_id or a.line_id == b.line_id:
            return None
        boxes = [_box(s.bbox) for s in sources]
        if any(x < 0 or y < 0 or X > w or Y > h for x, y, X, Y in boxes):
            return None
        right, left = sorted(boxes, key=lambda z: z[0] + z[2], reverse=True)
        if (right[0] + right[2] <= left[0] + left[2] or
            max(right[2], left[2]) - min(right[0], left[0]) > 1.35 * pitch or
            min(z[3]-z[1] for z in boxes) < 3*pitch or
            min(z[3] for z in boxes) - max(z[1] for z in boxes) < .8*max(z[3]-z[1] for z in boxes)):
            return None
        gray = image[..., :3].mean(axis=2) if image.ndim == 3 else image
        if gray.ndim != 2:
            return None
        ink = gray < 150
        seam = (right[0] + left[2]) / 2
        x1, x2 = max(0, int(seam)-2), min(w, int(seam)+3)
        top, bottom = max(z[1] for z in boxes), min(z[3] for z in boxes)
        if x1 < x2 and (ink[top:bottom, x1:x2].mean(axis=0) > .72).any():
            return None
        parsed = []
        seen = set()
        for g in groups:
            gid = g['group_id']
            if not isinstance(gid, str) or not gid or gid in seen:
                return None
            seen.add(gid)
            gb = _box(g['group_bbox'])
            if gb[0] < 0 or gb[1] < 0 or gb[2] > w or gb[3] > h:
                return None
            for side, src in (('right', right), ('left', left)):
                e = g[side]
                if e.get('side_status') not in ('ok', 'repaired'):
                    return None
                lane = _box(e['bbox'])
                if not (gb[0] <= lane[0] < lane[2] <= gb[2] and gb[1] <= lane[1] < lane[3] <= gb[3]):
                    return None
                if max(0, min(lane[2], src[2])-max(lane[0], src[0])) < .55*(lane[2]-lane[0]):
                    return None
                if max(0, min(lane[3], src[3])-max(lane[1], src[1])) < .65*(lane[3]-lane[1]):
                    return None
            if _valid_pair(ink, g['right'], g['left']) is None:
                return None
            r, l = _box(g['right']['bbox']), _box(g['left']['bbox'])
            if r[0] < l[2] or min(r[3], l[3]) <= max(r[1], l[1]):
                return None
            parsed.append(gb)
        col = [min(z[0] for z in boxes + parsed), min(z[1] for z in boxes + parsed),
               max(z[2] for z in boxes + parsed), max(z[3] for z in boxes + parsed)]
        if col[2]-col[0] > 1.35*pitch:
            return None
        parsed.sort(key=lambda z: z[1])
        if any(x[3] > y[1] for x, y in zip(parsed, parsed[1:])):
            return None
        gaps = [(col[1], parsed[0][1]), *[(x[3], y[1]) for x, y in zip(parsed, parsed[1:])], (parsed[-1][3], col[3])]
        seam = float(np.median([(_box(g['right']['bbox'])[0] + _box(g['left']['bbox'])[2]) / 2 for g in groups]))
        clean_image, clean_ink = _without_edge_rules(image, ink, col, pitch)
        heading_counts = {}
        for lo, hi in gaps:
            count = _heading_gap(clean_ink, col, lo, hi, seam, pitch) if hi > lo else 0
            if count is None:
                return None
            heading_counts[(lo, hi)] = count
            if not _safe_cut(clean_image, col, lo) or not _safe_cut(clean_image, col, hi):
                return None
        original = ''.join(s.text_original or s.text for s in sources)
        if not original:
            return None
        candidate = replace(a, bbox=col, text='', quote='', text_norm='', text_original=original, segments=[])
        class CheckedReader:
            def read(self, box, *, small, existing=None):
                if small:
                    return reader.read(box, small=True, existing=existing)
                text, confidence = reader.read(box, small=False)
                expected = heading_counts.get((box[1], box[3]), 0)
                if expected and len(re.findall(r'[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]', text)) != expected:
                    return '', 0.0
                return text, confidence
        result = rebuild_block(clean_image, candidate, groups, CheckedReader())
        if not result or not result.text or not any(s['seg_type'].startswith('dual_') for s in result.segments):
            return None
        return result
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError):
        return None
