"""Conservative reconstruction of one physical column from vetted Stage8 groups."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import math
import re

from app.schemas import Block, source_hash_of
from ocr.normalize import normalize_text


def _box(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError('invalid bbox')
    if any(isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) or int(n) != n for n in value):
        raise ValueError('invalid coordinate')
    x1, y1, x2, y2 = map(int, value)
    if x1 >= x2 or y1 >= y2:
        raise ValueError('empty bbox')
    return [x1, y1, x2, y2]


def _inside(a, b):
    return b[0] <= a[0] < a[2] <= b[2] and b[1] <= a[1] < a[3] <= b[3]


def _overlap(a, b):
    return min(a[3], b[3]) > max(a[1], b[1])


def _chars(text):
    return Counter(c for c in _comparable(text) if c.isalnum())


def _comparable(text):
    # This is a glyph variant of the same unit, not a quantity conversion.
    return normalize_text(text).replace('銭', '钱')


def _read(reader, box, small, existing=None):
    try:
        if small:
            result = reader.read(list(box), small=True, existing=deepcopy(existing))
        else:
            result = reader.read(list(box), small=False)
    except Exception as exc:
        raise ValueError('reader failed') from exc
    text, conf = result
    if not isinstance(text, str) or not isinstance(conf, (int, float)) or not math.isfinite(conf) or not 0 <= conf <= 1:
        raise ValueError('invalid reader result')
    return text.strip(), float(conf)


def _safe_cut(image, box, y):
    """Reject a substantial connected stroke spanning both sides of a cut."""
    if y <= box[1] or y >= box[3]:
        return True
    import cv2
    import numpy as np
    a = np.asarray(image)
    if a.ndim not in (2, 3) or a.shape[0] < box[3] or a.shape[1] < box[2]:
        return False
    crop = a[max(box[1], y - 8):min(box[3], y + 8), box[0]:box[2]]
    if crop.ndim == 3:
        crop = crop[..., :3].mean(axis=2)
    mask = (crop < 128).astype('uint8')
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    seam = y - max(box[1], y - 8)
    for i in range(1, count):
        x, top, w, h, area = map(int, stats[i])
        if top <= seam - 3 and top + h >= seam + 3 and w >= 2 and area >= 8:
            # Thin edge rules are not character strokes.
            if w <= 2 and (x == 0 or x + w == mask.shape[1]):
                continue
            if (labels[seam - 1] == i).any() and (labels[seam] == i).any():
                return False
    return True


def _has_ink(image, box):
    import numpy as np
    a = np.asarray(image)[box[1]:box[3], box[0]:box[2]]
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2)
    return bool(np.count_nonzero(a < 128) >= 8)


def _weak_excess(image, old_box, new_box):
    """Accept only very weak marks in every part omitted by a shorter box."""
    import numpy as np
    a = np.asarray(image)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2)
    if a.ndim != 2 or old_box[0] < 0 or old_box[1] < 0 or old_box[2] > a.shape[1] or old_box[3] > a.shape[0]:
        return False
    crop = a[old_box[1]:old_box[3], old_box[0]:old_box[2]]
    mask = np.ones(crop.shape, dtype=bool)
    x1, y1 = max(old_box[0], new_box[0]), max(old_box[1], new_box[1])
    x2, y2 = min(old_box[2], new_box[2]), min(old_box[3], new_box[3])
    if x1 >= x2 or y1 >= y2:
        return False
    mask[y1-old_box[1]:y2-old_box[1], x1-old_box[0]:x2-old_box[0]] = False
    pixels = crop[mask]
    dark = np.count_nonzero(pixels < 128)
    marks = np.count_nonzero(pixels < 180)
    return bool(pixels.size and np.isfinite(pixels).all()
                and dark <= min(3, pixels.size * .005)
                and marks <= min(12, pixels.size * .02))


def _near_inside(inner, outer, tolerance):
    return (inner[0] >= outer[0] - tolerance and inner[1] >= outer[1] - tolerance
            and inner[2] <= outer[2] + tolerance and inner[3] <= outer[3] + tolerance)


def _reuse_glyphs(text, previous):
    """Reuse an unambiguous old spelling without changing the normalized read."""
    target = normalize_text(previous)
    matches = [(i, j) for i in range(len(text)) for j in range(i + 1, len(text) + 1)
               if normalize_text(text[i:j]) == target]
    if len(matches) == 1:
        i, j = matches[0]
        replacement = text[:i] + previous + text[j:]
        if normalize_text(replacement) == normalize_text(text):
            return replacement
    return text


def _retract_shared_tail(image, col, candidates, old, reader):
    """Recover one isolated body glyph without weakening the original guards."""
    import cv2
    import numpy as np
    quantity = r'[零〇一二两兩三四五六七八九十百千萬万半壹贰貳叁參肆伍陆陸柒捌玖拾0-9０-９钱銭錢分厘枚粒克斤升合斗]'
    additions = []
    for index, (gb, gid, sides) in enumerate(candidates):
        short = min(sides, key=lambda s: s[2][3])
        long = max(sides, key=lambda s: s[2][3])
        if short[2][3] + (col[2] - col[0]) > long[2][3]:
            continue
        following = [s for s in old if s['seg_type'] == 'large' and s['bbox'][1] == gb[3]]
        if len(following) != 1:
            continue
        following = following[0]
        peers = [s for s in old if s['seg_type'] in ('dual_left', 'dual_right') and _overlap(s['bbox'], gb)]
        if len(peers) != 2 or len({s.get('group_id') for s in peers}) != 1:
            continue
        by_side = {s['seg_type'][5:]: s for s in peers}
        if set(by_side) != {'left', 'right'}:
            continue
        a = np.asarray(image)
        if a.ndim == 3:
            a = a[..., :3].mean(axis=2)
        ink = a[short[2][3]:gb[3], gb[0]:gb[2]] < 128
        rows = np.flatnonzero(ink.any(axis=1)) + short[2][3]
        if not rows.size:
            continue
        # The final ink band must be separated from preceding small text by a
        # clear gap, and occupy both lanes as well as the seam.
        gaps = np.flatnonzero(np.diff(rows) >= max(5, round((gb[2]-gb[0]) * .18)))
        if not gaps.size:
            continue
        cut = int(rows[gaps[-1] + 1])
        if cut <= short[2][3] or cut >= gb[3] or cut - gb[1] < .8 * (gb[3] - gb[1]):
            continue
        if not _safe_cut(image, col, cut):
            continue
        if _has_ink(image, [short[2][0], short[2][3], short[2][2], cut]):
            continue
        body = a[cut:gb[3], gb[0]:gb[2]] < 128
        seam = (short[2][2] + long[2][0]) // 2 - gb[0] if short[0] == 'left' else (long[2][2] + short[2][0]) // 2 - gb[0]
        if not (0 < seam < body.shape[1] and body[:, :seam].sum() >= 8 and body[:, seam:].sum() >= 8
                and body[:, max(0, seam-2):min(body.shape[1], seam+2)].sum() >= 4):
            continue
        count, _, stats, _ = cv2.connectedComponentsWithStats(body.astype('uint8'), 8)
        if not any(int(x) < seam < int(x+w) and int(area) >= 8
                   for x, _, w, _, area in stats[1:count]):
            continue
        try:
            reads = {}
            new_sides = []
            for side, entry, sb in sides:
                nb = sb[:]; nb[3] = min(nb[3], cut)
                value, conf = _read(reader, nb, True)
                prior = _comparable(by_side[side]['text'])
                current = _comparable(value)
                suffix = prior[len(current):] if prior.startswith(current) else None
                if (not current or suffix is None or re.search(quantity, suffix) or conf < .85
                        or (side == long[0] and suffix)):
                    break
                reads[side] = (value, conf, nb)
                new_sides.append((side, dict(entry, text=value, conf=conf, bbox=nb), nb))
            else:
                expanded = [col[0], cut, col[2], following['bbox'][3]]
                whole, wc = _read(reader, expanded, False)
                glyph, gc = _read(reader, [col[0], cut, col[2], gb[3]], False)
                norm_old, norm_whole, norm_glyph = map(_comparable, (following['text'], whole, glyph))
                if (wc < .85 or gc < .85 or len(norm_glyph) != 1 or re.search(quantity, norm_glyph)
                        or norm_whole != norm_glyph + norm_old):
                    continue
                new_gb = gb[:]; new_gb[3] = cut
                candidates[index] = (new_gb, gid, new_sides)
                for side, previous in by_side.items():
                    value, conf, nb = reads[side]
                    previous['bbox'] = nb[:]
                    previous['text'] = value
                    previous['conf'] = conf
                additions.append((cut, gb[3], glyph, gc, peers, following))
        except (ValueError, TypeError, KeyError, IndexError):
            continue
    return additions


def rebuild_block(image, block: Block, groups, reader) -> Block | None:
    """Return an independent candidate, or None when geometry/evidence is unsafe.

    Boxes are absolute, half-open pixel coordinates. Existing segment IDs are
    retained; generated entries link to every intersected original segment.
    The caller decides whether to accept the returned candidate.
    """
    try:
        col = _box(block.bbox)
        if col[0] < 0 or col[1] < 0 or not groups:
            return None
        height, width = image.shape[:2]
        if col[2] > width or col[3] > height:
            return None
        base = block.block_ref or block.line_id or 'column'
        tolerance = max(2, round((col[2] - col[0]) * .15))
        old = []
        ids = set()
        for i, item in enumerate(block.segments or []):
            s = deepcopy(item)
            s['bbox'] = _box(s.get('bbox'))
            if not _near_inside(s['bbox'], col, tolerance) or s.get('seg_type') not in ('large', 'single_track', 'dual_right', 'dual_left') or not isinstance(s.get('text'), str) or not s['text'].strip():
                return None
            s['bbox'] = [max(s['bbox'][0], col[0]), max(s['bbox'][1], col[1]),
                         min(s['bbox'][2], col[2]), min(s['bbox'][3], col[3])]
            s['bbox'] = _box(s['bbox'])
            s['segment_id'] = s.get('segment_id') or f'{base}:original:{i}'
            if s['segment_id'] in ids:
                return None
            ids.add(s['segment_id'])
            old.append(s)
        candidates = []
        gids = set()
        for group in groups:
            gid = group.get('group_id')
            if not isinstance(gid, str) or not gid or gid in gids:
                return None
            gids.add(gid)
            gb = _box(group.get('group_bbox'))
            edge_tolerance = max(tolerance, round((col[2] - col[0]) * .3))
            if (gb[0] < col[0] - tolerance or gb[2] > col[2] + tolerance
                    or gb[1] < col[1] - edge_tolerance or gb[3] > col[3] + edge_tolerance
                    or gb[0] < 0 or gb[1] < 0 or gb[2] > width or gb[3] > height):
                return None
            sides = []
            for side in ('right', 'left'):
                entry = group.get(side)
                if not isinstance(entry, dict) or entry.get('side_status') not in ('ok', 'repaired'):
                    return None
                sb = _box(entry.get('bbox'))
                if not _inside(sb, gb):
                    return None
                sides.append((side, entry, sb))
            if sides[0][2][0] < sides[1][2][2]:
                return None
            candidates.append((gb, gid, sides))
        col = [min([col[0]] + [g[0][0] for g in candidates]), min([col[1]] + [g[0][1] for g in candidates]),
               max([col[2]] + [g[0][2] for g in candidates]), max([col[3]] + [g[0][3] for g in candidates])]
        candidates.sort(key=lambda x: x[0][1])
        if any(_overlap(a[0], b[0]) for a, b in zip(candidates, candidates[1:])):
            return None
        recovered = _retract_shared_tail(image, col, candidates, old, reader)
        # An old small segment may be replaced only as a whole by one group.
        kept = []
        affected_large = []
        for s in old:
            hits = [g for g in candidates if _overlap(s['bbox'], g[0])]
            if not hits:
                kept.append(s)
            elif s['seg_type'] == 'large':
                # A few pixels of detector disagreement do not invalidate the
                # located text on the other side of the boundary.
                if len(hits) == 2 and all(min(s['bbox'][3], g[0][3]) - max(s['bbox'][1], g[0][1]) <= tolerance for g in hits):
                    t = deepcopy(s)
                    t['bbox'][1] = max(t['bbox'][1], hits[0][0][3])
                    t['bbox'][3] = min(t['bbox'][3], hits[1][0][1])
                    if t['bbox'][1] >= t['bbox'][3]:
                        return None
                    kept.append(t)
                    continue
                overlap = min(s['bbox'][3], hits[0][0][3]) - max(s['bbox'][1], hits[0][0][1]) if len(hits) == 1 else 0
                glyphs = [c for c in _comparable(s['text']) if c.isalnum()]
                candidate_text = ''.join(_comparable(side[1].get('text', '')) for side in hits[0][2]) if len(hits) == 1 else ''
                tail_is_large = (len(hits) == 1 and len(glyphs) > 1
                                 and s['bbox'][1] < hits[0][0][1] < s['bbox'][3] <= hits[0][0][3]
                                 and overlap <= (s['bbox'][3] - s['bbox'][1]) / len(glyphs)
                                 and glyphs[-1] not in candidate_text)
                if len(hits) == 1 and (overlap <= tolerance or tail_is_large):
                    t = deepcopy(s)
                    if s['bbox'][1] < hits[0][0][1]:
                        t['bbox'][3] = hits[0][0][1]
                    else:
                        t['bbox'][1] = hits[0][0][3]
                    if t['bbox'][1] >= t['bbox'][3]:
                        return None
                    kept.append(t)
                else:
                    affected_large.append(s)
            elif len(hits) != 1 or not _near_inside(s['bbox'], hits[0][0], tolerance):
                return None
        for s in old:
            if s['seg_type'] in ('dual_right', 'dual_left') and s.get('group_id'):
                peers = [p for p in old if p.get('group_id') == s['group_id'] and p['seg_type'] in ('dual_right', 'dual_left')]
                assignments = [tuple(g[1] for g in candidates if _overlap(p['bbox'], g[0])) for p in peers]
                if any(a != assignments[0] for a in assignments):
                    return None
        # Unrelated retained segments must form unambiguous bands (paired tracks excepted).
        bands = []
        for s in kept:
            if s['seg_type'] in ('dual_right', 'dual_left') and s.get('group_id'):
                match = next((b for b in bands if b['key'] == ('dual', s['group_id'])), None)
            else:
                match = None
            if match:
                match['entries'].append(s)
                match['y1'] = min(match['y1'], s['bbox'][1]); match['y2'] = max(match['y2'], s['bbox'][3])
            else:
                bands.append(dict(key=('dual', s.get('group_id')) if s['seg_type'] in ('dual_right', 'dual_left') and s.get('group_id') else None, y1=s['bbox'][1], y2=s['bbox'][3], entries=[s]))
        for gb, gid, sides in candidates:
            for y in (gb[1], gb[3]):
                if not _safe_cut(image, col, y):
                    return None
            parents = [s['segment_id'] for s in old if _overlap(s['bbox'], gb)]
            entries = []
            for side, existing, sb in sides:
                text, conf = _read(reader, sb, True, existing)
                if not text:
                    return None
                sid = f'{base}:stage8:{gid}:{side}'
                if sid in ids:
                    if not recovered or not any(s['segment_id'] == sid and s.get('group_id') == gid
                                                and s['seg_type'] == 'dual_' + side for s in old):
                        return None
                    sid += ':rebuild'
                    if sid in ids:
                        return None
                ids.add(sid)
                entries.append(dict(segment_id=sid, parent_segment_ids=parents[:], parent_segment_id=parents[0] if len(parents) == 1 else None, group_id=gid, seg_type='dual_'+side, alignment=side, bbox=sb, text=text, conf=conf))
            for previous in old:
                if previous['seg_type'] == 'large' or not _overlap(previous['bbox'], gb):
                    continue
                side = previous['seg_type'].removeprefix('dual_')
                if side not in ('right', 'left'):
                    side = previous.get('alignment')
                matched = [e for e in entries if e['alignment'] == side] if side in ('right', 'left') else entries
                prior = _comparable(previous['text'])
                compatible = [e for e in matched if prior in _comparable(e['text']) or _comparable(e['text']) in prior]
                if not compatible:
                    return None
                chosen = compatible[0]
                new_text = _comparable(chosen['text'])
                # An extra quantity after a complete unit is a conflicting
                # dose, not evidence that a truncated reading was completed.
                prior_at = new_text.find(prior)
                if prior_at >= 0 and re.search(r'[钱分厘两枚粒克斤]$', prior) and re.match(r'[一二三四五六七八九十0-9]', new_text[prior_at + len(prior):]):
                    return None
                if new_text in prior and len(prior) >= len(new_text):
                    old_box, new_box = previous['bbox'], chosen['bbox']
                    if len(prior) > len(new_text) and not _inside(old_box, new_box):
                        old_conf = previous.get('conf')
                        suffix = prior[len(new_text):] if prior.startswith(new_text) else ''
                        quantity = r'[零〇一二两三四五六七八九十百千萬万半壹贰貳叁參肆伍陆陸柒捌玖拾0-9钱分厘两枚粒克斤升合斗钱銭錢]'
                        discard = (bool(suffix) and not re.search(quantity, suffix)
                                   and isinstance(old_conf, (int, float)) and not isinstance(old_conf, bool)
                                   and math.isfinite(old_conf) and 0 <= old_conf <= .8
                                   and chosen['conf'] >= .85 and chosen['conf'] - old_conf >= .1
                                   and _weak_excess(image, old_box, new_box))
                        if discard:
                            continue
                        other = next(e for e in entries if e is not chosen)
                        if not _inside(old_box, gb) or min(old_box[2], other['bbox'][2]) > max(old_box[0], other['bbox'][0]):
                            return None
                        chosen['bbox'] = old_box[:]
                    chosen['text'] = previous['text']
                    chosen['conf'] = previous.get('conf', chosen['conf'])
                elif prior in new_text:
                    chosen['text'] = _reuse_glyphs(chosen['text'], previous['text'])
            bands.append(dict(key=('new', gid), y1=gb[1], y2=gb[3], entries=entries))
        for y1, y2, glyph, conf, peers, following in recovered:
            parents = [s['segment_id'] for s in peers] + [following['segment_id']]
            sid = f'{base}:large:{y1}:{y2}'
            if sid in ids:
                return None
            ids.add(sid)
            entry = dict(segment_id=sid, parent_segment_ids=parents, parent_segment_id=None,
                         group_id=None, seg_type='large', alignment='center',
                         bbox=[col[0], y1, col[2], y2], text=glyph, conf=conf)
            bands.append(dict(key=None, y1=y1, y2=y2, entries=[entry]))
        bands.sort(key=lambda b: (b['y1'], b['y2']))
        if any(a['y2'] > b['y1'] for a, b in zip(bands, bands[1:])):
            return None
        if any(not _safe_cut(image, col, y) for band in bands for y in (band['y1'], band['y2'])):
            return None
        output = []
        pos = col[1]
        def read_gap(y1, y2):
            if y1 >= y2 or y2 - y1 <= tolerance:
                return
            # Old segment envelopes already account for their internal blank
            # spacing. Only re-read within them where an old large segment was
            # actually replaced and its remaining text must be recovered.
            if old:
                lo = min(s['bbox'][1] for s in old)
                hi = max(s['bbox'][3] for s in old)
                points = sorted({y1, y2, *[y for y in (lo, hi) if y1 < y < y2],
                                 *[y for s in affected_large for y in (s['bbox'][1], s['bbox'][3]) if y1 < y < y2]})
                if len(points) > 2:
                    for a, b in zip(points, points[1:]):
                        read_gap(a, b)
                    return
                if lo <= y1 and y2 <= hi and not any(s['bbox'][1] < y2 and s['bbox'][3] > y1 for s in affected_large):
                    return
            box = [col[0], y1, col[2], y2]
            text, conf = _read(reader, box, False)
            if not text and _has_ink(image, box):
                raise ValueError('empty read on ink')
            if text and re.search(r'[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]', text):
                parents = [s['segment_id'] for s in old if s['seg_type'] == 'large' and _overlap(s['bbox'], box)]
                sid = f'{base}:large:{y1}:{y2}'
                if sid in ids:
                    raise ValueError('duplicate segment id')
                ids.add(sid)
                output.append(dict(segment_id=sid, parent_segment_ids=parents, parent_segment_id=parents[0] if len(parents) == 1 else None, group_id=None, seg_type='large', alignment='center', bbox=box, text=text, conf=conf))
        for band in bands:
            read_gap(pos, band['y1'])
            entries = band['entries']
            if band['key'] and band['key'][0] == 'dual':
                if len(entries) > 2 or len({s['seg_type'] for s in entries}) != len(entries):
                    return None
                entries.sort(key=lambda s: s['seg_type'] != 'dual_right')
            output.extend(entries)
            pos = band['y2']
        read_gap(pos, col[3])
        text = ''.join(s['text'] for s in output)
        if not text:
            return None
        # Only located old large text is binding. Check each affected span
        # against its own overlapping candidate and newly read remainder.
        for previous in affected_large:
            relevant = ''.join(s['text'] for s in output if _overlap(s['bbox'], previous['bbox']))
            if _chars(previous['text']) - _chars(relevant):
                return None
        if not old and block.text and not any(s['seg_type'] == 'large' for s in output):
            return None
        for i, s in enumerate(output):
            s['order'] = i
            s.setdefault('parent_segment_ids', [])
            s.setdefault('parent_segment_id', None)
        return replace(block, bbox=col, text=text, quote=text, text_norm=normalize_text(text),
                       source_hash=source_hash_of(block.page_id, block.line_id, col, text), segments=output)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError):
        return None
