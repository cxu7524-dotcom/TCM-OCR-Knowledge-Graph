"""Conservative recovery of unsegmented columns using full-page detections.

Reader segment boxes are in full-image coordinates. Detection dictionaries are
kept intact, including empty-read diagnostics when recovery cannot be adopted.
"""
from __future__ import annotations

from dataclasses import replace
from importlib import import_module
import math

import cv2
import numpy as np

from app.schemas import Block, source_hash_of


def _reader(name, image, bbox, detections, line_id):
    try:
        module = import_module('.' + name, __package__)
    except ModuleNotFoundError as exc:
        if exc.name == __package__ + '.' + name:
            return None
        raise
    return getattr(module, 'read_nested' if name == 'nested_tracks' else 'read_spaced')(
        image, bbox, detections, line_id)


def _box(box):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        b = tuple(float(x) for x in box)
    except (ValueError, TypeError):
        return None
    return b if all(math.isfinite(x) for x in b) and b[2] > b[0] and b[3] > b[1] else None


def _overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def _contains_text(before, after):
    # A subsequence retains every original character, including repetitions.
    remaining = iter(after)
    return all(any(char == candidate for candidate in remaining) for char in before)


def _contains_with_one_internal_substitution(before, after):
    if len(before) < 3:
        return _contains_text(before, after)
    # Match the endpoints exactly; only one interior character may differ.
    states = {(0, 0)}
    for char in after:
        next_states = set(states)
        for index, errors in states:
            if index < len(before):
                mismatch = char != before[index]
                if not mismatch or (errors == 0 and 0 < index < len(before) - 1):
                    next_states.add((index + 1, errors + mismatch))
        states = next_states
    return any(index == len(before) for index, _ in states)


def _complete_dual(segments):
    groups = {}
    for segment in segments:
        kind, group = segment.get('seg_type'), segment.get('group_id')
        if kind in ('dual_left', 'dual_right') and isinstance(group, str) and group:
            groups.setdefault(group, []).append(kind)
    return any(sorted(kinds) == ['dual_left', 'dual_right'] for kinds in groups.values())


def _valid(result, bbox, before='', confidence=0.0):
    if not isinstance(result, dict):
        return False
    text, segments = result.get('text'), result.get('segments')
    try:
        conf = float(result.get('conf'))
    except (ValueError, TypeError):
        return False
    if (not isinstance(text, str) or not text.strip() or not math.isfinite(conf)
            or not 0 <= conf <= 1
            or not isinstance(segments, list) or not segments):
        return False
    pieces = []
    margin = (bbox[2] - bbox[0]) * .06
    for segment in segments:
        if (not isinstance(segment, dict) or not isinstance(segment.get('text'), str)
                or not segment['text'].strip()):
            return False
        box = _box(segment.get('bbox'))
        if not box or not (bbox[0] - margin <= box[0] < box[2] <= bbox[2] + margin
                           and bbox[1] - margin <= box[1] < box[3] <= bbox[3] + margin):
            return False
        pieces.append(segment['text'])
    if ''.join(pieces) != text:
        return False
    if conf >= confidence and _contains_text(before, text):
        return True
    # A substantial, complete dual-track reading can trade a little confidence
    # for coverage, but cannot lose the original endpoints or more than one glyph.
    return (len(segments) >= 3 and _complete_dual(segments)
            and len(text) - len(before) >= max(3, math.ceil(len(before) / 2))
            and conf >= .72 and conf + .13 + 1e-9 >= confidence
            and _contains_with_one_internal_substitution(before, text))


def _ink_bands(image, bbox):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return []
    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    if gray.dtype != np.uint8 or gray.size == 0 or np.min(gray) == np.max(gray):
        return []
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    rows = np.count_nonzero(ink, axis=1) >= max(1, int((x2 - x1) * .03))
    edges = np.diff(np.r_[False, rows, False].astype(np.int8))
    return [(int(a + y1), int(b + y1)) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)) if b - a >= 2]


def _spaced_trigger(image, block, detections):
    box = _box(block.bbox)
    if not box:
        return False
    relevant = [d for d in detections if isinstance(d, dict) and
                (d.get('line_id') == block.line_id or
                 (_box(d.get('bbox')) and _overlap(box, _box(d['bbox'])) / _area(box) >= .8))]
    if any(d.get('retried') for d in relevant):
        return True
    width, height = box[2] - box[0], box[3] - box[1]
    if height / width >= 4 and len(block.text.strip()) <= max(1, int(height / width * .25)):
        return True
    bands = _ink_bands(image, box)
    for d in detections:
        if not isinstance(d, dict) or d.get('status') != 'suppressed':
            continue
        child, parent = _box(d.get('bbox')), _box(d.get('parent_bbox'))
        if not child or not parent or _overlap(box, parent) / _area(box) < .8:
            continue
        if (_overlap(box, child) / _area(child) < .95 or child[1] > box[1] + height * .25
                or child[3] >= box[3] - width):
            continue
        following = [a for a, _ in bands if a > child[3]]
        if following and min(following) - child[3] >= width * .5:
            return True
    return False


def _updated(block, result):
    text = result['text']
    boxes = [block.bbox] + [s['bbox'] for s in result['segments']]
    bbox = [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]
    return replace(block, bbox=bbox, text=text, quote=text, text_norm=text, conf=float(result['conf']),
                   segments=[dict(s) for s in result['segments']],
                   source_hash=source_hash_of(block.page_id, block.line_id, bbox, text))


def _fragmented_without_evidence(result, block, detections):
    segments = result['segments']
    if len(segments) < 2 or any(len(s['text'].strip()) != 1 for s in segments):
        return False
    if _complete_dual(segments):
        return False
    box = _box(block.bbox)
    return not any(isinstance(d, dict) and d.get('flipped') and
                   (d.get('line_id') == block.line_id or
                    (_box(d.get('bbox')) and _overlap(box, _box(d['bbox'])) / _area(box) >= .8))
                   for d in detections)


def recover_segments(image, blocks, detections) -> list[Block]:
    """Recover columns without changing inputs; failed detections remain available to the caller."""
    output = []
    for block in blocks:
        box = _box(block.bbox)
        if block.kind != 'paragraph' or block.segments or not box:
            output.append(block)
            continue
        nested = _reader('nested_tracks', image, block.bbox, detections, block.line_id)
        best = (nested if _valid(nested, box, block.text, float(block.conf or 0))
                and not _fragmented_without_evidence(nested, block, detections) else None)
        if _spaced_trigger(image, block, detections):
            spaced = _reader('spaced_read', image, block.bbox, detections, block.line_id)
            before = best['text'] if best else block.text
            confidence = float(best['conf']) if best else float(block.conf or 0)
            if (_valid(spaced, box, before, confidence)
                    and (best is None or (float(spaced['conf']) >= confidence
                                          and _contains_text(before, spaced['text'])))
                    and not _fragmented_without_evidence(spaced, block, detections)):
                best = spaced
        output.append(_updated(block, best) if best else block)

    used_ids = {b.line_id for b in output}
    for d in detections:
        if not isinstance(d, dict) or d.get('status') != 'empty':
            continue
        box = _box(d.get('bbox'))
        try:
            score = float(d.get('score', 0))
        except (TypeError, ValueError):
            continue
        if (not box or not math.isfinite(score) or score < .8
                or (box[3] - box[1]) / (box[2] - box[0]) < 4
                or len(_ink_bands(image, box)) < 2):
            continue
        if any(_box(b.bbox) and _overlap(box, _box(b.bbox)) > 0
               for b in output if b.kind == 'paragraph'):
            continue
        page_id = d.get('page_id') or (output[0].page_id if output else '')
        if not page_id:
            continue
        line_id = d.get('line_id') or 'recovered-' + source_hash_of(page_id, list(box))
        if line_id in used_ids:
            line_id = 'recovered-' + source_hash_of(page_id, list(box))
        if line_id in used_ids:
            continue
        result = _reader('spaced_read', image, d['bbox'], detections, line_id)
        if not _valid(result, box):
            continue
        text = result['text']
        boxes = [d['bbox']] + [s['bbox'] for s in result['segments']]
        union = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                 max(b[2] for b in boxes), max(b[3] for b in boxes)]
        block = Block(page_id=page_id, line_id=line_id, bbox=union, text=text,
                      quote=text, text_norm=text, conf=float(result['conf']),
                      segments=[dict(s) for s in result['segments']],
                      source_hash=source_hash_of(page_id, line_id, union, text))
        if _fragmented_without_evidence(result, block, [d]):
            continue
        output.append(block)
        used_ids.add(line_id)
    return output
