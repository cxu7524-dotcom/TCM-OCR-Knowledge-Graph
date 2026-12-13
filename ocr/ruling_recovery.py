"""Recover suppressed long detections inside physical ruled columns.

The reader receives page coordinates and a page-sized image with pixels outside
the selected sloping rules masked in the requested rectangle.  Its segment
coordinates are passed through unchanged.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
from math import ceil, floor, isfinite
import re

import cv2
import numpy as np

from app.schemas import Block, source_hash_of
from .ruled_columns import find_vertical_rulings
from .column_jiazhu import prepare_track_crop
from .column_segments import _bands
from .normalize import _align_normalize
from .recognize import recognize_crop


def _box(value):
    try:
        a, b, c, d = (float(v) for v in value)
        if all(isfinite(v) for v in (a, b, c, d)) and a < c and b < d:
            return a, b, c, d
    except (TypeError, ValueError):
        pass
    return None


def _inside(box, left, right):
    x1, y1, x2, y2 = box
    y = (y1 + y2) / 2
    l, r = left.at(y), right.at(y)
    overlap = max(0., min(x2, r) - max(x1, l))
    return l <= (x1 + x2) / 2 < r and overlap >= .55 * (x2 - x1)


def _ink_evidence(image, bbox, left, right, members):
    x1, y1, x2, y2 = bbox
    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 25, 10) > 0
    yy, xx = np.ogrid[y1:y2, x1:x2]
    margin = max(2., .08 * (right.at((y1 + y2) / 2) - left.at((y1 + y2) / 2)))
    ink &= (xx > left.at(yy) + margin) & (xx < right.at(yy) - margin)
    uncovered = ink.copy()
    for block in members:
        a, b, c, d = _box(block.bbox)
        uncovered[max(0, floor(b)-y1):min(y2-y1, ceil(d)-y1),
                  max(0, floor(a)-x1):min(x2-x1, ceil(c)-x1)] = False
    # Require both substantial ink and a meaningful vertical extent, rather
    # than mistaking a ruling stroke or isolated noise for omitted body text.
    rows = np.flatnonzero(uncovered.sum(axis=1) >= max(2, round(margin)))
    width = right.at((y1 + y2) / 2) - left.at((y1 + y2) / 2)
    missing = (len(rows) >= .30 * width and rows[-1] - rows[0] >= .75 * width
               and uncovered.sum() >= .08 * width * width) if len(rows) else False
    return bool(missing), ink


def _covered_result(result, ink, bbox, left, right):
    """Reject incomplete rereads before replacing the existing fragments."""
    try:
        text, conf, segments = result['text'], float(result['conf']), result['segments']
        if (not isinstance(text, str) or not text.strip() or not isfinite(conf)
                or not .6 <= conf <= 1 or not isinstance(segments, list) or not segments):
            return None
        x1, y1, x2, y2 = bbox
        covered = np.zeros_like(ink)
        for segment in segments:
            box = _box(segment['bbox'])
            score = float(segment['conf'])
            if (not box or not isfinite(score) or not .3 <= score <= 1
                    or not isinstance(segment['text'], str) or not segment['text'].strip()
                    or not _inside(box, left, right)
                    or box[0] < x1 or box[1] < y1 or box[2] > x2 or box[3] > y2):
                return None
            a, b, c, d = box
            covered[floor(b)-y1:ceil(d)-y1, floor(a)-x1:ceil(c)-x1] = True
        rows = np.flatnonzero(ink.any(axis=1))
        covered_rows = np.flatnonzero((ink & covered).any(axis=1))
        if (not len(rows) or not len(covered_rows) or (ink & covered).sum() < .5 * ink.sum()
                or covered_rows[-1] - covered_rows[0] < .5 * (rows[-1] - rows[0])):
            return None
        return text, conf, segments
    except (TypeError, ValueError, KeyError, OverflowError):
        return None


def _review_tail(image, masked, ink, bbox, left, right, accepted, line_id):
    """Confirm an omitted right-hand dose in the final recovered large segment."""
    text, conf, segments = accepted
    last = segments[-1]
    if last.get('seg_type') != 'large' or ''.join(s['text'] for s in segments) != text:
        return accepted
    x1, y1, x2, y2 = bbox
    a, b, c, d = (int(v) for v in last['bbox'])
    width = right.at((b+d)/2) - left.at((b+d)/2)
    local = ink[b-y1:d-y1, :].astype(np.uint8)
    bands = _bands(local, round(width))
    if len(bands) < 2:
        return accepted
    previous, tail = bands[-2:]
    if (len(bands) >= 3 and previous[1] == tail[0]
            and previous[1]-previous[0] < .85*width
            and tail[1]-tail[0] < .85*width
            and tail[1]-previous[0] <= 1.5*width):
        tail = (previous[0], tail[1])
        previous = bands[-3]
    if (tail[1]-tail[0] < .85*width or tail[0]-previous[1] < .04*width
            or previous[1] <= 0):
        return accepted
    split_y = b + previous[1]
    middle = round((left.at((split_y+d)/2) + right.at((split_y+d)/2)) / 2)
    if not x1 < middle < x2 or not b < split_y < d:
        return accepted
    tail_ink = ink[b+tail[0]-y1:b+tail[1]-y1]
    mid = middle-x1
    seam = max(1, round(.025*width))
    l_ink, r_ink = tail_ink[:, :mid].sum(), tail_ink[:, mid:].sum()
    if (not l_ink or not r_ink or min(l_ink, r_ink) < .14*max(l_ink, r_ink)
            or tail_ink[:, max(0, mid-seam):min(x2-x1, mid+seam+1)].mean() > .15
            or not ink[b-y1:split_y-y1].any()):
        return accepted

    def norm(value):
        return _align_normalize(value.strip())[0]

    def read(box, small, source, raw=False):
        xa, ya, xb, yb = box
        crop = source[ya:yb, xa:xb]
        prepared = (np.ascontiguousarray(np.rot90(crop)) if raw else
                    prepare_track_crop(crop, is_small=small, thin_mode='none'))
        value, score = recognize_crop(prepared)
        score = float(score)
        value = str(value or '').strip()
        if not value or not isfinite(score) or not .60 <= score <= 1:
            return None
        return value, score

    right_box = [middle, split_y, x2, d]
    left_edge = max(x1, ceil(max(left.at(split_y), left.at(d))))
    if left_edge >= middle:
        return accepted
    left_box = [left_edge, split_y, middle, d]
    prefix_box = [a, b, c, split_y]
    try:
        prefix = read(prefix_box, False, masked)
        raw_right, prepared_right = (read(right_box, True, image, raw=True),
                                     read(right_box, True, image))
        raw_left, prepared_left = (read(left_box, True, image, raw=True),
                                   read(left_box, True, image))
        if not all((prefix, raw_right, prepared_right, raw_left, prepared_left)):
            return accepted
        if (norm(raw_right[0]) != norm(prepared_right[0])
                or norm(raw_left[0]) != norm(prepared_left[0])
                or norm(prefix[0] + raw_left[0]) != norm(last['text'])
                or not re.search(r'[一二三四五六七八九十百千半\d]+[钱两分厘毫铢枚片斤升合寸]',
                                 norm(raw_right[0] + raw_left[0]))):
            return accepted
        group = f'{line_id or "column"}:tail:review'
        evidence = {'evidence_status': '待核', 'evidence_reason': '末带双行剂量复核'}
        prefix_segment = dict(last, bbox=prefix_box, text=prefix[0], conf=prefix[1])
        pair = []
        for box, kind, alignment, raw, prepared in (
                (right_box, 'dual_right', 'right', raw_right, prepared_right),
                (left_box, 'dual_left', 'left', raw_left, prepared_left)):
            pair.append(dict(seg_type=kind, alignment=alignment, bbox=box, text=raw[0],
                             conf=min(raw[1], prepared[1]), group_id=group,
                             raw_read=list(raw), prepared_read=list(prepared), **evidence))
        revised = [dict(s) for s in segments[:-1]] + [prefix_segment] + pair
        for order, segment in enumerate(revised):
            segment['order'] = order
        revised_text = ''.join(s['text'] for s in revised)
        revised_conf = sum(len(s['text'])*float(s['conf']) for s in revised) / len(revised_text)
        return revised_text, round(revised_conf, 4), revised
    except (ValueError, TypeError, IndexError, cv2.error):
        return accepted


def recover_rulings(image, blocks, detections) -> list[Block]:
    """Reread a suppressed long box only when ruled-column evidence supports it."""
    if image is None or not blocks or not detections:
        return list(blocks or [])
    heights, widths = image.shape[:2]
    candidates = []
    for detection in detections:
        box = _box(detection.get('bbox'))
        parent = _box(detection.get('parent_bbox'))
        if (detection.get('status') == 'suppressed' and detection.get('role') == 'long'
                and box and parent and box[3]-box[1] >= 1.25*(parent[3]-parent[1])):
            candidates.append((detection, box, parent))
    if not candidates:
        return list(blocks)
    widths_found = [box[2]-box[0] for d in detections
                    if (box := _box(d.get('bbox'))) and box[3]-box[1] >= 1.5*(box[2]-box[0])]
    if not widths_found:
        return list(blocks)
    pitch = float(np.median(widths_found))
    rules = sorted(find_vertical_rulings(image, pitch), key=lambda r: r.at(heights / 2))
    column_widths = [right.at(heights / 2) - left.at(heights / 2)
                     for left, right in pairwise(rules)
                     if .55 * pitch <= right.at(heights / 2) - left.at(heights / 2) <= 1.65 * pitch]
    median_width = float(np.median(column_widths)) if column_widths else pitch
    try:
        from .spaced_read import read_spaced
    except ImportError:
        return list(blocks)

    replacements, removed, used_columns = {}, set(), set()
    for detection, box, parent in sorted(candidates, key=lambda item: -(item[1][3]-item[1][1])):
        for column, (left, right) in enumerate(pairwise(rules)):
            mid = (box[1] + box[3]) / 2
            width = right.at(mid) - left.at(mid)
            if (column in used_columns or not .55*pitch <= width <= 1.65*pitch
                    or not _inside(box, left, right)
                    or min(parent[2], right.at((parent[1]+parent[3])/2))
                       - max(parent[0], left.at((parent[1]+parent[3])/2)) < .5 * (parent[2]-parent[0])
                    or min(parent[2], box[2]) <= max(parent[0], box[0])
                    or min(parent[3], box[3]) <= max(parent[1], box[1])
                    or min(right.at(y)-left.at(y) for y in (box[1], box[3])) < .55*width):
                continue
            indices = [i for i, block in enumerate(blocks)
                       if i not in removed and i not in replacements and block.kind == 'paragraph'
                       and (b := _box(block.bbox)) and _inside(b, left, right)
                       and b[3] > box[1] - .5 * width and b[1] < box[3] + .5 * width]
            if not indices:
                continue
            members = [blocks[i] for i in indices]
            top = max(0, floor(min(box[1], *(b.bbox[1] for b in members))))
            bottom = min(heights, ceil(max(box[3], *(b.bbox[3] for b in members))))
            if min(right.at(y) - left.at(y) for y in (top, bottom)) < .55 * width:
                continue
            x1 = max(0, floor(min(left.at(top), left.at(bottom))))
            x2 = min(widths, ceil(max(right.at(top), right.at(bottom))))
            if top >= bottom or x1 >= x2:
                continue
            bbox = [x1, top, x2, bottom]
            missing, ink = _ink_evidence(image, bbox, left, right, members)
            # Overlapping or separated fragments may already cover all the ink,
            # while still requiring reassembly into the confirmed column.
            spill = any((b.bbox[0] < left.at((b.bbox[1]+b.bbox[3])/2) - .12*width
                         or b.bbox[2] > right.at((b.bbox[1]+b.bbox[3])/2) + .12*width)
                        for b in members)
            ordered = sorted(members, key=lambda b: b.bbox[1])
            fragmented = any(a.bbox[3] > b.bbox[1] or b.bbox[1] - a.bbox[3] >= .15 * width
                             for a, b in pairwise(ordered))
            strong_fragmentation = (len(members) >= 2 and (spill or fragmented) and ink.sum() >= .5*width*width
                                    and box[3]-box[1] >= 2.5*width)
            if not missing and not strong_fragmentation:
                continue
            masked = image.copy()
            yy, xx = np.ogrid[top:bottom, x1:x2]
            primary_index = min(indices, key=lambda i: (blocks[i].bbox[1], i))
            primary = blocks[primary_index]
            accepted = None
            margins = (.06, .09) if width > median_width else (.09, .06)
            for fraction in margins:
                region = masked[top:bottom, x1:x2]
                region[:] = image[top:bottom, x1:x2]
                margin = np.maximum(1, np.rint(fraction * (right.at(yy) - left.at(yy))))
                region[(xx <= left.at(yy) + margin) | (xx >= right.at(yy) - margin)] = 255
                try:
                    accepted = _covered_result(read_spaced(masked, bbox, detections, primary.line_id),
                                               ink, bbox, left, right)
                except Exception:
                    accepted = None
                if accepted:
                    break
            if not accepted:
                continue
            accepted = _review_tail(image, masked, ink, bbox, left, right, accepted, primary.line_id)
            text, conf, segments = accepted
            before = ''.join(b.text_original or b.text for b in sorted(members, key=lambda b: b.bbox[1]))
            replacements[primary_index] = replace(primary, bbox=bbox, text=text, quote=text,
                text_norm=text, text_original=before, conf=conf, segments=segments,
                source_hash=source_hash_of(primary.page_id, primary.line_id, bbox, text))
            removed.update(i for i in indices if i != primary_index)
            used_columns.add(column)
            break
    return [replacements.get(i, b) for i, b in enumerate(blocks) if i not in removed]
