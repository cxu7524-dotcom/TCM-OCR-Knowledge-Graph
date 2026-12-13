"""Evaluate small, manually annotated column regions without changing the inputs.

Boxes use half-open image coordinates. A block belongs to a region when it
overlaps vertically and covers at least half the width of both boxes. Empty
OCR text does not count as a recognized column or cover ink. Text anchors are
compared after the project's traditional/variant normalization and removal of
whitespace. Character omissions use ordered longest-common-subsequence matching.

All metrics contain numerator, denominator, and rate (None if undefined).
The ink metric counts foreground pixels inside the annotation but outside the
union of matched nonempty block boxes, after removal of long ruling lines and
connected components smaller than three pixels. Dual completeness requires an
adjacent right/left segment pair, matching group IDs when either ID is present.
An applied audit contributes each annotated head/tail that occurs in its
before_ocr on a matched line; its missing characters in applied_ocr are counted.
Overlapping annotated regions are deliberately counted independently.
"""

from __future__ import annotations

import unicodedata

import cv2
import numpy as np

from ocr.normalize import normalize_text, search_mapping


def _normalize(text):
    text = normalize_text(unicodedata.normalize("NFKC", text or ""))
    mapping = search_mapping()
    return "".join(mapping.get(c, c) for c in text if not c.isspace())


def _matched_length(expected, observed):
    """Length of an ordered character match, with linear auxiliary space."""
    previous = [0] * (len(expected) + 1)
    for char in observed:
        current = [0]
        for index, target in enumerate(expected, 1):
            current.append(previous[index - 1] + 1 if char == target
                           else max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def _metric(numerator=0, denominator=0):
    return {"numerator": int(numerator), "denominator": int(denominator),
            "rate": float(numerator / denominator) if denominator else None}


def _box(box, width, height):
    if len(box) != 4:
        raise ValueError("bbox must have four coordinates")
    x1, y1, x2, y2 = (int(v) for v in box)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox must have positive width and height")
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox must intersect the image")
    return x1, y1, x2, y2


def _same_column(region, box):
    x1, y1, x2, y2 = region
    a, b, c, d = box
    overlap = max(0, min(x2, c) - max(x1, a))
    return (min(y2, d) > max(y1, b) and overlap * 2 >= x2 - x1
            and overlap * 2 >= c - a)


def _ink(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    h, w = ink.shape
    for kernel in (np.ones((max(2, int(np.ceil(h * .8))), 1), np.uint8),
                   np.ones((1, max(2, int(np.ceil(w * .8)))), np.uint8)):
        lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
        ink[lines > 0] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 3
    return keep[labels]


def _dual_complete(blocks, expected):
    right, left = map(_normalize, expected)
    for block in blocks:
        segments = block.segments or []
        for a, b in zip(segments, segments[1:]):
            if a.get("seg_type") != "dual_right" or b.get("seg_type") != "dual_left":
                continue
            ag, bg = a.get("group_id"), b.get("group_id")
            if (ag is not None or bg is not None) and (ag is None or ag != bg):
                continue
            if right in _normalize(a.get("text", "")) and left in _normalize(b.get("text", "")):
                return True
    return False


def evaluate_regions(image, blocks, regions, audits=()):
    """Return JSON-compatible aggregate metrics and per-region diagnostics.

    `head` and `tail` contribute normalized character counts; `dual` contributes
    one pair. Audit denominators include only anchors fully present before an
    applied review. A missing/empty optional anchor is not evaluated.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("image must be a uint8 BGR ndarray")
    height, width = image.shape[:2]
    if not height or not width:
        raise ValueError("image must not be empty")
    blocks = list(blocks)
    audits = list(audits)
    names = ("column_miss_rate", "outside_ink_rate", "dual_completeness_rate",
             "head_miss_rate", "tail_miss_rate", "review_deletion_rate")
    totals = {name: [0, 0] for name in names}
    results = []
    for region in regions:
        bbox = _box(region["bbox"], width, height)
        selected = []
        for block in blocks:
            try:
                block_box = _box(block.bbox, width, height)
            except (ValueError, TypeError):
                continue
            if _same_column(bbox, block_box):
                selected.append((block, block_box))
        selected.sort(key=lambda pair: (pair[1][1], pair[1][0], pair[0].reading_order))
        recognized = [(b, box) for b, box in selected if _normalize(b.text)]
        text = _normalize("".join(b.text for b, _ in recognized))
        x1, y1, x2, y2 = bbox
        ink = _ink(image[y1:y2, x1:x2])
        covered = np.zeros(ink.shape, dtype=bool)
        for _, (a, b, c, d) in recognized:
            covered[max(b, y1)-y1:min(d, y2)-y1, max(a, x1)-x1:min(c, x2)-x1] = True
        metrics = {
            "column_miss_rate": _metric(not recognized, 1),
            "outside_ink_rate": _metric(np.count_nonzero(ink & ~covered), np.count_nonzero(ink)),
        }
        anchors = []
        for key in ("head", "tail"):
            anchor = _normalize(region.get(key, ""))
            if anchor:
                anchors.append(anchor)
            metrics[f"{key}_miss_rate"] = _metric(len(anchor) - _matched_length(anchor, text), len(anchor))
        dual = region.get("dual")
        if dual is not None and (not isinstance(dual, (list, tuple)) or len(dual) != 2
                                 or not all(isinstance(v, str) and _normalize(v) for v in dual)):
            raise ValueError("dual must contain nonempty right and left strings")
        metrics["dual_completeness_rate"] = _metric(int(_dual_complete([b for b, _ in recognized], dual)) if dual else 0, int(bool(dual)))
        matched_ids = {b.line_id for b, _ in selected if b.line_id}
        deleted = eligible = 0
        for audit in audits:
            if not audit.get("applied") or audit.get("line_id") not in matched_ids:
                continue
            before = _normalize(audit.get("before_ocr", ""))
            after = _normalize(audit.get("applied_ocr", ""))
            for anchor in anchors:
                if anchor in before:
                    eligible += len(anchor)
                    deleted += len(anchor) - _matched_length(anchor, after)
        metrics["review_deletion_rate"] = _metric(deleted, eligible)
        for name in names:
            totals[name][0] += metrics[name]["numerator"]
            totals[name][1] += metrics[name]["denominator"]
        results.append({"bbox": list(bbox), "line_ids": [b.line_id for b, _ in selected], "metrics": metrics})
    return {"metrics": {name: _metric(*totals[name]) for name in names}, "regions": results}
