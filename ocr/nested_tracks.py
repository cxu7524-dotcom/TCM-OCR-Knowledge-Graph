"""Read a large heading followed by two DEIM-suppressed vertical tracks."""

from itertools import combinations
import math

import cv2
import numpy as np

from .column_jiazhu import _cjk_count, _clean_small_text
from .recognize import recognize_crop


def _box(value, width, height):
    try:
        if len(value) != 4 or not all(math.isfinite(float(v)) for v in value):
            return None
        box = [int(round(float(v))) for v in value]
    except (TypeError, ValueError, OverflowError):
        return None
    x1, y1, x2, y2 = box
    return box if 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height else None


def _intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _pair(a, b, parent):
    left, right = sorted((a, b), key=lambda box: box[0] + box[2])
    w = parent[2] - parent[0]
    lw, rw = left[2] - left[0], right[2] - right[0]
    lh, rh = left[3] - left[1], right[3] - right[1]
    overlap = min(left[3], right[3]) - max(left[1], right[1])
    gap = right[0] - left[2]
    union_w = right[2] - left[0]
    if not (left[0] < right[0] and left[2] < right[2]
            and .18 * w <= min(lw, rw) and max(lw, rw) <= .70 * w
            and min(lh / lw, rh / rw) >= 2.5
            and .65 * w <= union_w <= 1.12 * w
            and -.25 * min(lw, rw) <= gap <= .16 * w
            and overlap >= .80 * max(lh, rh)
            and abs(left[1] - right[1]) <= .18 * w
            and abs(left[3] - right[3]) <= .35 * w
            and min(left[1], right[1]) - parent[1] >= .65 * w):
        return None
    return left, right


def _ink(image, box):
    x1, y1, x2, y2 = box
    crop = image[y1:y2, x1:x2]
    if crop.ndim == 3:
        if crop.shape[2] not in (3, 4):
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGRA2GRAY if crop.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    elif crop.ndim == 2:
        gray = crop
    else:
        return None
    if gray.dtype != np.uint8:
        return None
    background = float(np.percentile(gray, 90))
    if background < 25:
        return None
    threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return gray < min(background - 20, max(float(threshold) + 1, background - 80))


def _has_ink(mask):
    return mask.size > 0 and int(mask.sum()) >= max(5, math.ceil(mask.size * .006))


def _covered(ink, parent, left, right, split):
    x, y = parent[:2]
    width = parent[2] - x
    local_split = split - y
    # Do not cut through a connected stroke of a large character.
    edge = math.ceil(.05 * width)
    if (0 < local_split < ink.shape[0]
            and np.any((ink[local_split - 1] & ink[local_split])[edge:width-edge])):
        return False
    if not _has_ink(ink[:local_split]):
        return False
    covered = np.zeros_like(ink, dtype=bool)
    for box in (left, right):
        x1, y1, x2, y2 = box
        x1, x2 = max(0, x1 - x), min(ink.shape[1], x2 - x)
        y1, y2 = max(0, y1 - y), min(ink.shape[0], y2 - y)
        region = ink[y1:y2, x1:x2]
        if not _has_ink(region):
            return False
        covered[y1:y2, x1:x2] = True
    # Allow small detector edge jitter, but never discard substantial trailing text.
    margin = max(1, round(.04 * width))
    covered = cv2.dilate(covered.astype(np.uint8), np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)).astype(bool)
    uncovered = ink[local_split:] & ~covered[local_split:]
    count = int(uncovered.sum())
    return count <= max(6, round(.015 * int(ink[local_split:].sum())))


def _read(image, box, kind, alignment, order, group):
    x1, y1, x2, y2 = box
    text, conf = recognize_crop(np.ascontiguousarray(np.rot90(image[y1:y2, x1:x2])))
    text = str(text or '').strip()
    try:
        conf = float(conf)
    except (TypeError, ValueError):
        return None
    cjk = _cjk_count(text)
    minimum = 1 if kind == 'large' else 2
    if (not math.isfinite(conf) or not .72 <= conf <= 1 or cjk < minimum
            or cjk / max(1, len(text)) < .8 or not _clean_small_text(text)):
        return None
    return {'seg_type': kind, 'alignment': alignment, 'bbox': list(box), 'text': text,
            'conf': conf, 'order': order, 'group_id': group}


def read_nested(image, bbox, detections, line_id):
    """Return a complete reading, or None when evidence does not cover the column.

    Coordinates are global image coordinates, with exclusive right/bottom edges.
    """
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
        return None
    height, width = image.shape[:2]
    parent = _box(bbox, width, height)
    if parent is None or not isinstance(detections, (list, tuple)):
        return None
    children = []
    for detection in detections:
        if not isinstance(detection, dict) or detection.get('status') != 'suppressed':
            continue
        source = _box(detection.get('parent_bbox'), width, height)
        child = _box(detection.get('bbox'), width, height)
        try:
            score = float(detection.get('score'))
        except (TypeError, ValueError):
            continue
        if (source is None or child is None or not math.isfinite(score) or not .25 <= score <= 1
                or _intersection(parent, source) / (_area(parent) + _area(source) - _intersection(parent, source)) < .9
                or child[0] < parent[0] - .06 * (parent[2] - parent[0])
                or child[2] > parent[2] + .06 * (parent[2] - parent[0])
                or child[1] < parent[1] or child[3] > parent[3]):
            continue
        children.append(child)
    pairs = [pair for a, b in combinations(children, 2) if (pair := _pair(a, b, parent))]
    if not pairs:
        return None
    ink = _ink(image, parent)
    if ink is None:
        return None
    candidates = []
    for left, right in pairs:
        split = math.ceil((left[1] + right[1]) / 2) + 1
        if _covered(ink, parent, left, right, split):
            candidates.append((left, right, split))
    # Ambiguous alternatives should not silently select different text regions.
    if len(candidates) != 1:
        return None
    left, right, split = candidates[0]
    group = f'{line_id or "column"}:dual:1'
    boxes = [([parent[0], parent[1], parent[2], split], 'large', 'center', None),
             (right, 'dual_right', 'right', group), (left, 'dual_left', 'left', group)]
    segments = []
    for order, (box, kind, alignment, group_id) in enumerate(boxes):
        segment = _read(image, box, kind, alignment, order, group_id)
        if segment is None:
            return None
        segments.append(segment)
    text = ''.join(s['text'] for s in segments)
    confidence = sum(len(s['text']) * s['conf'] for s in segments) / len(text)
    return {'text': text, 'conf': round(confidence, 4), 'segments': segments}
