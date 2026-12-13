"""Recover fragmented body columns where the scan has visible vertical rules."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil, floor

import cv2
import numpy as np

from app.schemas import Block, source_hash_of
from .column_jiazhu import _cjk_count, _clean_small_text, prepare_track_crop, reassemble_column_block
from .column_segments import _bands, segment_column
from .deim_jiazhu_pair import _dual_tracks_complete
from .recognize import recognize_crop


@dataclass(frozen=True)
class Ruling:
    x: float
    y: float
    slope: float

    def at(self, y):
        return self.x + (y - self.y) * self.slope


def find_vertical_rulings(image: np.ndarray, pitch: float) -> list[Ruling]:
    """Measure nearly vertical ink that persists through the body of a leaf."""
    height, width = image.shape[:2]
    top, bottom = round(.16 * height), round(.89 * height)
    scale = min(1., 2000 / max(height, width))
    gray = image[top:bottom]
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, 25, 10)
    kernel = np.ones((max(5, round(.13 * pitch * scale)), 1), np.uint8)
    ink = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    ink = cv2.dilate(ink, np.ones((1, 3), np.uint8)) > 0
    rows, cols = np.ogrid[:ink.shape[0], :ink.shape[1]]
    mid = (ink.shape[0] - 1) / 2
    slopes = np.arange(-13, 14) * .002
    scores = []
    for slope in slopes:
        shifted = np.clip(cols + np.rint(slope * (rows - mid)).astype(int), 0, ink.shape[1] - 1)
        parts = np.array([part.mean(axis=0) for part in np.array_split(ink[rows, shifted], 4)])
        scores.append(.65 * parts.mean(axis=0) + .35 * np.median(parts, axis=0))
    best_slopes = np.argmax(scores, axis=0)
    strength = np.max(scores, axis=0)
    distance = max(4, round(.45 * pitch * scale))
    rulings = []
    while strength.max() >= .46:
        x = int(strength.argmax())
        # Average equally strong pixels across the stroke, then suppress nearby edges.
        first, last = max(0, x - 2), min(len(strength), x + 3)
        peak = np.flatnonzero(strength[first:last] >= strength[x] - .015)
        rulings.append(Ruling((first + float(np.median(peak))) / scale,
                              top + mid / scale, float(slopes[best_slopes[x]])))
        strength[max(0, x-distance):x+distance+1] = 0
    return sorted(rulings, key=lambda rule: rule.x)


def _groups(indices, blocks, pitch):
    groups = []
    for i in sorted(indices, key=lambda i: blocks[i].bbox[1]):
        y1, y2 = blocks[i].bbox[1::2]
        if not groups or y1 > end + 1.15 * pitch:
            groups.append([])
            end = y2
        groups[-1].append(i)
        end = max(end, y2)
    return groups


def _overlapping_fragments(members):
    for first, second in pairwise(members):
        a, b = first.bbox, second.bbox
        overlap = min(a[3], b[3]) - max(a[1], b[1])
        if overlap >= .12 * min(a[3] - a[1], b[3] - b[1]):
            return True
    return False


def _bound_crop(image, bbox, left, right):
    x1, y1, x2, y2 = bbox
    crop = image[y1:y2, x1:x2].copy()
    yy, xx = np.ogrid[y1:y2, x1:x2]
    margin = max(1, round(.022 * (right.x - left.x)))
    crop[(xx <= left.at(yy) + margin) | (xx >= right.at(yy) - margin)] = 255
    return crop


def _read_spaced_bands(crop, analysis, rec_fn, scale, thin_mode, line_id):
    x1, x2 = analysis.inner_x1, analysis.inner_x2
    width = x2 - x1
    if width < 10:
        return None
    clean = analysis.clean_bw[:, x1:x2]
    bands = [(a, b) for a, b in _bands(clean, width)
             if b-a >= .24*width and np.count_nonzero(clean[a:b]) >= .028*width**2]
    groups = []
    for a, b in bands:
        if not groups or a - groups[-1][-1][1] >= .40 * width:
            groups.append([])
        groups[-1].append((a, b))

    def read(box, kind='large', alignment='center', group=None):
        a, b, c, d = box
        prepared = prepare_track_crop(crop[b:d, a:c], is_small=kind != 'large',
                                      scale=scale, thin_mode=thin_mode)
        text, conf = rec_fn(prepared)
        return dict(seg_type=kind, bbox=box, alignment=alignment, group_id=group,
                    text=text, conf=conf)

    def read_prefix(group, top, bottom):
        prefix = read([x1, top, x2, bottom])
        if not (2 <= len(group) <= 3 and _cjk_count(prefix['text']) < len(group)
                and all(.58 * width <= b-a <= 1.18 * width for a, b in group)):
            return [prefix]
        cuts = [top, *((b+c)//2 for (_, b), (c, _) in pairwise(group)), bottom]
        glyphs = [read([x1, a, x2, b]) for a, b in pairwise(cuts)]
        if all(_cjk_count(g['text']) == len(g['text']) == 1 and g['conf'] >= .45 for g in glyphs):
            return glyphs
        return [prefix]

    entries = []
    pad = round(.07 * width)
    for j, group in enumerate(groups):
        top, bottom = group[0][0], group[-1][1]
        y1, y2 = max(0, top-pad), min(len(crop), bottom+pad)
        result = [read([x1, y1, x2, y2])]
        for i in range(max(1, len(group)-3), len(group)-1):
            start, first_end = group[i]
            if not (.75*width <= bottom-start <= 1.95*width and first_end-start <= .75*width):
                continue
            tail = clean[start:bottom] > 0
            mid = width // 2
            if tail[:, mid-2:mid+3].mean() > .12:
                mid = min(range(round(.38*width), round(.62*width)+1),
                          key=lambda x: tail[:, x-2:x+3].mean() + .003*abs(x-width/2))
            if tail[:, mid-2:mid+3].mean() > .15:
                continue
            left_ink, right_ink = tail[:, :mid].sum(), tail[:, mid:].sum()
            if min(left_ink, right_ink) < .14 * max(left_ink, right_ink):
                continue
            split = x1 + mid
            edge = (group[i-1][1] + start) // 2
            gid = f'{line_id}:tail:{j}'
            right = read([split, edge, x2, y2], 'dual_right', 'right', gid)
            left = read([x1, edge, split, y2], 'dual_left', 'left', gid)
            combined = right['text'] + left['text']
            if (min(right['conf'], left['conf']) < .84 or not right['text'] or not left['text']
                    or not 3 <= _cjk_count(combined) == len(combined) <= 6):
                continue
            whole_tail = read([x1, edge, x2, y2])
            if (whole_tail['conf'] >= .83 and _cjk_count(whole_tail['text']) == len(whole_tail['text'])
                    and Counter(whole_tail['text']) - Counter(combined)):
                continue
            prefix = read_prefix(group[:i], y1, edge)
            prefix_text = ''.join(s['text'] for s in prefix)
            if (np.mean([s['conf'] for s in prefix]) >= .55 and prefix_text
                    and _cjk_count(prefix_text) == len(prefix_text)
                    and len(prefix_text + combined) >= _cjk_count(result[0]['text'])):
                result = [*prefix, right, left]
                break
        if all(_cjk_count(s['text']) and _clean_small_text(s['text']) and s['conf'] >= .35 for s in result):
            entries.extend(result)
    if not entries:
        return None
    for order, segment in enumerate(entries):
        segment['order'] = order
    text = ''.join(s['text'] for s in entries)
    conf = sum(len(s['text']) * s['conf'] for s in entries) / len(text)
    return dict(text=text, conf=conf, segments=entries)


def repair_ruled_columns(image: np.ndarray, blocks: list[Block], *, scale: float = 2.0,
                         thin_mode: str = 'none', rec_fn=None) -> tuple[list[Block], list[dict]]:
    body = {i: b for i, b in enumerate(blocks) if b.kind == 'paragraph' and not b.segments
            and b.bbox[2] > b.bbox[0] and b.bbox[3] > b.bbox[1]}
    widths = [b.bbox[2] - b.bbox[0] for b in body.values()
              if b.bbox[3] - b.bbox[1] >= 1.7 * (b.bbox[2] - b.bbox[0])]
    if len(widths) < 6 or len(widths) < .55 * len(body):
        return blocks, []
    pitch = float(np.median(widths))
    rulings = find_vertical_rulings(image, pitch)
    adjacent = list(pairwise(rulings))
    regular = [(.72 * pitch <= right.x - left.x <= 1.28 * pitch) for left, right in adjacent]
    replacements, removed, audit = {}, set(), []
    height, width = image.shape[:2]
    fn = rec_fn or recognize_crop
    for j, (left, right) in enumerate(adjacent):
        if not regular[j] or not ((j > 0 and regular[j-1]) or (j+1 < len(regular) and regular[j+1])):
            continue
        col_w = right.x - left.x
        assigned, spills = [], set()
        for i, b in body.items():
            a, top, z, bottom = b.bbox
            mid = (top + bottom) / 2
            center = (a + z) / 2
            l, r = left.at(mid), right.at(mid)
            overlap = min(z, r) - max(a, l)
            if l <= center < r and overlap >= .55 * (z-a):
                assigned.append(i)
                if (z-a) - overlap >= .17 * col_w:
                    spills.add(i)
        for indices in _groups(assigned, blocks, pitch):
            members = [blocks[i] for i in indices]
            overlap = _overlapping_fragments(members)
            spilled = any(i in spills for i in indices)
            if not overlap and not spilled:
                continue

            top = max(0, min(b.bbox[1] for b in members) - round(.06 * pitch))
            bottom = min(height, max(b.bbox[3] for b in members) + round(.18 * pitch))
            if (bottom - top < 2.5 * col_w
                    or min(right.at(y)-left.at(y) for y in (top, bottom)) < .68 * col_w):
                continue
            preserve_crop = overlap and not spilled
            if preserve_crop:
                x1 = max(0, min(b.bbox[0] for b in members))
                x2 = min(width, max(b.bbox[2] for b in members))
            else:
                x1 = max(0, floor(min(left.at(top), left.at(bottom))))
                x2 = min(width, ceil(max(right.at(top), right.at(bottom))))
            bbox = [x1, top, x2, bottom]
            if x2 <= x1:
                continue
            crop = image[top:bottom, x1:x2] if preserve_crop else _bound_crop(image, bbox, left, right)
            analysis = segment_column(crop, keep_bw=True)
            primary = members[0]
            probe = replace(primary, bbox=[0, 0, x2-x1, bottom-top], text='', quote='', conf=0.)
            item = dict(line_ids=[b.line_id for b in members], bbox=bbox, adopted=False)
            audit.append(item)
            result, _ = reassemble_column_block(crop, probe, scale=scale, thin_mode=thin_mode,
                                                 rec_fn=fn, seg_fn=lambda *_a, **_k: analysis,
                                                 verified_column=True)
            if overlap and not spilled:
                if not result or not _dual_tracks_complete(analysis, result['segments'], probe.bbox):
                    item['reason'] = 'unconfirmed_dual_tracks'
                    continue
            elif spilled:
                independent = _read_spaced_bands(crop, analysis, fn, scale, thin_mode, primary.line_id)
                if independent and (not result or not _clean_small_text(result['text'])
                                    or (independent['conf'] >= result['conf'] - .08
                                        and _cjk_count(independent['text']) > _cjk_count(result['text']))):
                    result = independent

            before = ''.join(b.text for b in members)
            original_max = max(_cjk_count(b.text) for b in members)
            minimum = original_max + (2 if len(members) == 1 else 0)
            count = _cjk_count(result['text']) if result else 0
            if (not result or count < max(4, minimum, ceil(.58 * _cjk_count(before)))
                    or count > max(minimum + 12, ceil(1.65 * _cjk_count(before)))
                    or count < .75 * len(result['text']) or not _clean_small_text(result['text'])
                    or result['conf'] < max(.60, max(b.conf for b in members) - .16)
                    or (not overlap and count <= _cjk_count(before)
                        and not any(s['seg_type'] == 'dual_right' for s in result['segments']))):
                item['reason'] = 'recognition_guard'
                continue
            for segment in result['segments']:
                a, b, c, d = segment['bbox']
                segment['bbox'] = [a+x1, b+top, c+x1, d+top]
            text = result['text']
            replacements[indices[0]] = replace(
                primary, bbox=bbox, text=text, quote=text, text_norm=text, text_original=before,
                conf=round(result['conf'], 4), segments=result['segments'],
                source_hash=source_hash_of(primary.page_id, primary.line_id, bbox, text))
            removed.update(indices[1:])
            item['adopted'] = True
    return [replacements.get(i, b) for i, b in enumerate(blocks) if i not in removed], audit
