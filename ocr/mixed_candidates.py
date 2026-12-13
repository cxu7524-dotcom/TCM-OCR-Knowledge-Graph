"""Choose geometrically credible paired tracks from Stage8 side evidence.

Coordinates are half-open image pixel boxes. The original evidence objects are
returned unchanged; recognition and conflicts with body text belong upstream.
"""
from collections import defaultdict

import cv2
import numpy as np


def _box(value, width, height):
    try:
        if len(value) != 4 or any(float(v) != int(v) for v in value):
            return None
        x1, y1, x2, y2 = map(int, value)
    except (TypeError, ValueError, OverflowError):
        return None
    if 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height:
        return x1, y1, x2, y2
    return None


def _rule_columns(ink, x1, x2, y1, y2, scale):
    # A real rule continues well outside the candidate, unlike a glyph stroke.
    h = ink.shape[0]
    pad = max(15, int(2 * scale), y2 - y1)
    a, b = max(0, y1 - pad), min(h, y2 + pad)
    if b - a < 2 * scale:
        return np.zeros(x2 - x1, dtype=bool)
    strip = ink[a:b, x1:x2]
    return strip.mean(axis=0) > 0.72


def _split_head_strokes(ink, right, left, scale):
    """Detect two near-seam, body-height vertical strokes in an asymmetric head.

    A single body glyph can have disconnected components; requiring long,
    aligned strokes in both inner halves avoids relying on OCR character names.
    """
    rh, lh = right[3] - right[1], left[3] - left[1]
    short, long = (right, left) if rh < lh else (left, right)
    sh, lhgt = short[3] - short[1], long[3] - long[1]
    if (sh > 1.4 * scale or lhgt < 2.2 * sh
            or abs(short[1] - long[1]) > 0.2 * scale):
        return False
    top, bottom = short[1], short[3]
    def runs(x1, x2):
        found = []
        for x in range(x1, x2):
            col = ink[top:bottom, x]
            starts = np.flatnonzero(col & ~np.r_[False, col[:-1]])
            ends = np.flatnonzero(col & ~np.r_[col[1:], False]) + 1
            found.extend((x, a, b) for a, b in zip(starts, ends)
                         if b - a >= 0.78 * scale)
        return found
    left_runs = runs(left[0] + (left[2] - left[0]) // 2, left[2])
    right_runs = runs(right[0], right[0] + (right[2] - right[0] + 1) // 2)
    return any(0 < rx - lx <= 0.5 * scale and
               min(lb, rb) - max(la, ra) >= 0.7 * scale
               for lx, la, lb in left_runs for rx, ra, rb in right_runs)


def _body_fragments(ink, r, l, scale, cols, gx1):
    """Reject body-sized fragments when the alleged seam lacks independence."""
    top, bottom = max(r[1], l[1]), min(r[3], l[3])
    x1, x2 = l[0], r[2]
    patch = ink[top:bottom, x1:x2].copy()
    patch[:, cols[x1-gx1:x2-gx1]] = False
    seam = int(round((l[2] + r[0]) / 2)) - x1
    active = patch.sum(axis=1) >= 3
    if not active.any() or not 0 < seam < patch.shape[1]:
        return False
    # Measure the seam only inside ink-bearing rows, not the white gaps
    # between glyphs. A short side must still cover body-height ink.
    seam_ink = patch[:, max(0, seam-2):min(patch.shape[1], seam+3)].any(axis=1)
    seam_fraction = float(seam_ink[active].mean())
    widths = (r[2]-r[0], l[2]-l[0])
    heights = (r[3]-r[1], l[3]-l[1])
    if (min(heights) >= 0.9 * scale and max(heights) >= 2 * min(heights)
            and max(widths) >= 1.5 * min(widths)
            and x2-x1 >= scale and seam_fraction >= 0.65):
        return True

    # A wide, body-sized lane beside a narrow stroke can span several body
    # glyphs. Require actual wide ink and several ink bands, plus ink at the
    # seam, so width or a single short track alone cannot reject a pair.
    wide = r if widths[0] > widths[1] else l
    wide_patch = ink[top:bottom, wide[0]:wide[2]].copy()
    wide_patch[:, cols[wide[0]-gx1:wide[2]-gx1]] = False
    yy, xx = np.where(wide_patch)
    if (not len(xx) or max(widths) < 2.2 * min(widths)
            or xx.max()-xx.min()+1 < 1.05 * scale
            or bottom-top < 2 * scale or seam_fraction < 0.17):
        return False
    rows = wide_patch.sum(axis=1) >= 2
    # Close tiny printing gaps, then count substantial ink bands.
    rows = cv2.morphologyEx(rows.astype(np.uint8).reshape(-1, 1), cv2.MORPH_CLOSE,
                            np.ones((max(1, int(0.12 * scale)), 1), np.uint8)).ravel().astype(bool)
    starts = np.flatnonzero(rows & ~np.r_[False, rows[:-1]])
    ends = np.flatnonzero(rows & ~np.r_[rows[1:], False]) + 1
    return sum(b-a >= 0.3 * scale for a, b in zip(starts, ends)) >= 2


def _valid_pair(ink, right, left):
    h, w = ink.shape
    boxes = [_box(e.get('bbox'), w, h) for e in (right, left)]
    if not all(boxes):
        return None
    r, l = boxes
    if (r[0] + r[2]) <= (l[0] + l[2]) or r[0] < l[0] or r[2] <= l[2]:
        return None
    rw, lw = r[2] - r[0], l[2] - l[0]
    if min(r[2], l[2]) - max(r[0], l[0]) > 0.25 * min(rw, lw):
        return None
    if r[0] - l[2] > max(4, 0.65 * max(rw, lw)):
        return None
    overlap = min(r[3], l[3]) - max(r[1], l[1])
    if overlap <= 0 or overlap < 0.3 * min(r[3]-r[1], l[3]-l[1]):
        return None
    scale = (right.get('basis') or {}).get('scale_used') or {}
    try:
        H = float(scale.get('H') or 0)
    except (TypeError, ValueError):
        H = 0
    if not np.isfinite(H) or H < 1:
        H = max(rw, lw) * 1.5
    # A short, very asymmetric pair can be a body glyph with punctuation
    # beside it, rather than two tracks. Do not compare either width with H.
    if max(rw, lw) > 2 * min(rw, lw) and max(r[3]-r[1], l[3]-l[1]) < 2 * H:
        return None
    gx1, gy1 = min(l[0], r[0]), min(l[1], r[1])
    gx2, gy2 = max(l[2], r[2]), max(l[3], r[3])
    cols = _rule_columns(ink, gx1, gx2, gy1, gy2, H)
    center_l, center_r = (l[0]+l[2]) / 2, (r[0]+r[2]) / 2
    if any(cols[x-gx1] for x in range(max(l[2], int(center_l)+1), min(r[0]+1, int(center_r)+1))):
        return None
    if _split_head_strokes(ink, r, l, H):
        return None
    if _body_fragments(ink, r, l, H, cols, gx1):
        return None
    # A broad connected stroke spanning both lanes indicates a split glyph,
    # even if the recognition stage labels its fragments as repaired.
    patch = ink[gy1:gy2, gx1:gx2].copy()
    patch[:, cols] = False
    # A bottom frame can connect otherwise independent lanes. Remove it only
    # when a horizontal line extends beyond both sides of the group.
    margin = max(3, int((gx2 - gx1) * 0.2))
    ax, bx = max(0, gx1 - margin), min(w, gx2 + margin)
    bottom = max(gy1, gy2 - max(3, int(H * 0.5)))
    for y in range(bottom, gy2):
        row = ink[y, ax:bx]
        if (gx1 - ax >= 2 and bx - gx2 >= 2
                and row[:gx1-ax].mean() >= 0.7
                and row[gx2-ax:].mean() >= 0.7
                and row.mean() >= 0.8):
            patch[y-gy1, :] = False
    _, _, components, _ = cv2.connectedComponentsWithStats(patch.astype(np.uint8), 8)
    seam = (l[2] + r[0]) / 2 - gx1
    for x, y, width, height, area in components[1:]:
        if (height >= 3 and area >= 8 and width >= 0.6 * (gx2-gx1)
                and x < seam - 0.2 * lw and x + width > seam + 0.2 * rw):
            return None
    for x1, y1, x2, y2 in boxes:
        patch = ink[y1:y2, x1:x2].copy()
        patch[:, cols[x1-gx1:x2-gx1]] = False
        if patch.sum() < max(4, patch.size * 0.012):
            return None
    return (gx1, gy1, gx2, gy2), boxes


def _contained_ink(ink, small, large):
    """Both corresponding lanes must cover nearly all of the smaller ink."""
    for s, b in zip(small, large):
        x1, y1, x2, y2 = s
        patch = ink[y1:y2, x1:x2]
        total = int(patch.sum())
        ix1, iy1, ix2, iy2 = max(x1,b[0]), max(y1,b[1]), min(x2,b[2]), min(y2,b[3])
        if not total or ix1 >= ix2 or iy1 >= iy2:
            return False
        if ink[iy1:iy2, ix1:ix2].sum() / total < 0.88:
            return False
    return True



def _is_boundary_repaired(e):
    return (e.get('side_status') == 'repaired'
            and e.get('bbox_source') == 'mixed_boundary_repaired'
            and isinstance(e.get('repair_evidence'), dict)
            and not e['repair_evidence'].get('unresolved'))


def _side_ready(e):
    status = e.get('side_status')
    if status not in ('ok', 'repaired'):
        return False
    if status == 'ok' and not str(e.get('text') or '').strip():
        return False
    repaired = _is_boundary_repaired(e)
    if e.get('bbox_source') == 'mixed_boundary_repaired' and not repaired:
        return False
    reasons = e.get('pending_reasons') or []
    if repaired:
        parts = [part for reason in reasons
                 for part in str(reason).removeprefix('final_validation:').split(';')]
        if (any(part not in ('cut_head', 'cut_tail') for part in parts)
                or e.get('validation_status') not in (None, '', 'accepted', 'pending', 'pending_validation')
                or set((e.get('boundary_review') or {}).get('unresolved') or ()) - {'cut_head', 'cut_tail'}):
            return False
    elif reasons or (e.get('validation_status') and e['validation_status'] != 'accepted') \
            or (e.get('boundary_review') or {}).get('unresolved'):
        return False
    return True


def select_groups(image, evidence):
    """Return reliable right/left pairs in page reading order.

    ``image`` is a grayscale or RGB/BGR numpy-compatible page image; evidence
    is an iterable of Stage8 side dictionaries. Invalid/incomplete records are
    ignored. ``repaired`` sides may have no recognized text.
    """
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[2] >= 3:
        image = image[:, :, :3].mean(axis=2)
    if image.ndim != 2 or not image.size:
        raise ValueError('image must be a nonempty grayscale or color image')
    ink = image < 150
    by_id = defaultdict(list)
    for item in evidence:
        if isinstance(item, dict) and item.get('group_id') is not None:
            by_id[item['group_id']].append(item)
    candidates = []
    for gid, rows in by_id.items():
        if len(rows) != 2 or {e.get('side') for e in rows} != {'right', 'left'}:
            continue
        sides = {e['side']: e for e in rows}
        if not all(_side_ready(e) for e in rows):
            continue
        result = _valid_pair(ink, sides['right'], sides['left'])
        if result is None:
            continue
        box, lanes = result
        declared = [_box(e.get('group_bbox'), ink.shape[1], ink.shape[0]) for e in rows]
        if any(b is None for b in declared) or declared[0] != declared[1]:
            continue
        if any(_is_boundary_repaired(e) for e in rows):
            old = declared[0]
            declared = [(min(old[0], box[0]), min(old[1], box[1]),
                         max(old[2], box[2]), max(old[3], box[3]))] * 2
        if any(b[0] > box[0] or b[1] > box[1] or b[2] < box[2] or b[3] < box[3] for b in declared):
            continue
        candidates.append(({'group_id': gid, 'group_bbox': list(declared[0]),
                            'right': sides['right'], 'left': sides['left']}, lanes))
    # Prefer the candidate that contains more actual ink in both lanes. Checking
    # each lane independently prevents a long neighbor suppressing a short one.
    candidates.sort(key=lambda c: -sum(int(ink[b[1]:b[3], b[0]:b[2]].sum()) for b in c[1]))
    selected = []
    for candidate in candidates:
        if not any(_contained_ink(ink, candidate[1], other[1]) for other in selected):
            selected.append(candidate)
    selected.sort(key=lambda c: (-c[0]['group_bbox'][2], c[0]['group_bbox'][1]))
    return [c[0] for c in selected]
