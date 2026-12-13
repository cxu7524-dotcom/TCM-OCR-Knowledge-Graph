"""Explicit, offline and review-only rereading of selected aligned regions.

Bounding boxes and track ink runs use page pixels. A call may overrun the time
limit; the limit prevents starting another call, it cannot interrupt a model.
Variant agreement is correlated evidence from one recognizer, not a vote.
"""
import math
import numbers
import time

import numpy as np

from .character_coverage import _variants
from .character_tail import crop_tail_track


def _box(box, outer):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(isinstance(v, int) and not isinstance(v, bool) for v in box)
            and outer[0] <= box[0] < box[2] <= outer[2]
            and outer[1] <= box[1] < box[3] <= outer[3])


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _partial(box, region, candidate):
    if candidate.get('partial') or candidate.get('status') == 'partial':
        return True
    for p in region.get('partial_ranges') or []:
        p = p.get('bbox', p.get('range')) if isinstance(p, dict) else p
        if isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(v, (int, float)) for v in p):
            if box[1] < p[1] and p[0] < box[3]:
                return True
        elif _box(p, region['bbox']) and _overlap(box, p):
            return True
    return False


def reread_regions(image, regions, *, max_calls=0, max_seconds=5.0,
                   recognize=None, include_context=False):
    """Return review evidence for caller-selected regions without mutating them.

    Context is limited to an explicitly selected two-character region, optionally
    with up to two independently located missing candidates. Track results are
    whole isolated vertical tracks; they are never treated as single characters.
    """
    if not isinstance(max_calls, numbers.Integral) or isinstance(max_calls, bool):
        raise TypeError('max_calls must be an integer')
    if max_calls < 0:
        raise ValueError('max_calls must be non-negative')
    if not isinstance(max_seconds, numbers.Real) or isinstance(max_seconds, bool):
        raise TypeError('max_seconds must be a real number')
    try:
        valid_seconds = math.isfinite(max_seconds) and max_seconds >= 0
    except OverflowError:
        valid_seconds = False
    if not valid_seconds:
        raise ValueError('max_seconds must be finite and non-negative')
    start = time.perf_counter()
    result = {'calls': 0, 'items': [], 'elapsed_seconds': 0.0}
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or not image.size:
        result['skip_reason'] = 'invalid_image'
        result['elapsed_seconds'] = time.perf_counter() - start
        return result
    h, w = image.shape[:2]
    cache = {}
    if recognize is None and max_calls > 0 and max_seconds > 0:
        from .recognize import recognize_crop
        recognize = recognize_crop

    def budget_reason():
        if time.perf_counter() - start >= max_seconds:
            return 'timeout'
        if max_calls == 0:
            return 'call_budget_exhausted'
        return None

    def add(region, candidate, kind, crop=None, reason=None):
        bbox = candidate.get('bbox')
        item = {'target_type': kind, 'bbox': list(bbox) if isinstance(bbox, (tuple, list)) else None,
                'source': candidate.get('source') or candidate.get('alignment_source') or region.get('source'),
                'source_region': region.get('region_id'), 'variants': [], 'reasons': [],
                'skip_reason': reason, 'requires_manual_review': True, 'adopted': False,
                'independent_evidence': False}
        if kind == 'tail_track':
            item['side'] = candidate.get('side')
        result['items'].append(item)
        if reason:
            return
        item['skip_reason'] = budget_reason()
        if item['skip_reason']:
            return
        if crop is None:
            x, y, X, Y = bbox
            crop = image[y:Y, x:X]
        variants = iter(_variants(crop))
        while True:
            if time.perf_counter() - start >= max_seconds:
                item['skip_reason'] = 'timeout'
                break
            try:
                name, variant = next(variants)
            except StopIteration:
                break
            key = (variant.shape, variant.dtype.str, variant.tobytes())
            if key in cache:
                value = dict(cache[key], cached=True)
            else:
                if time.perf_counter() - start >= max_seconds:
                    item['skip_reason'] = 'timeout'
                    break
                if result['calls'] >= max_calls:
                    item['skip_reason'] = 'call_budget_exhausted'
                    break
                result['calls'] += 1
                try:
                    text, conf = recognize(variant)
                    text = str(text) if text is not None else ''
                    conf = float(conf)
                    if not math.isfinite(conf):
                        conf = None
                    value = {'text': text, 'confidence': conf, 'error': None}
                except Exception as exc:
                    value = {'text': '', 'confidence': None, 'error': type(exc).__name__}
                cache[key] = value.copy()
                value['cached'] = False
            item['variants'].append({'name': name, **value})
            if value['error']:
                item['reasons'].append('exception')
            elif not value['text'].strip():
                item['reasons'].append('empty_result')
            else:
                if value['confidence'] is None or value['confidence'] < .5:
                    item['reasons'].append('low_confidence')
                if kind in ('local_gap_candidate', 'missing_candidate', 'character_doubt') and len(value['text'].strip()) != 1:
                    item['reasons'].append('multiple_characters')
            if time.perf_counter() - start >= max_seconds:
                item['reasons'].append('timeout')
                item['skip_reason'] = 'timeout'
                break
        texts = {v['text'].strip() for v in item['variants'] if v['text'].strip()}
        if len(texts) > 1:
            item['reasons'].append('conflict')
        item['reasons'] = list(dict.fromkeys(item['reasons']))

    for region in regions:
        if not isinstance(region, dict):
            continue
        rb = region.get('bbox')
        region_valid = _box(rb, [0, 0, w, h])
        tracks = region.get('tail_tracks') or []
        tracks = tracks if isinstance(tracks, list) else []
        mixed = region.get('region_type') not in ('vertical_text', 'large', 'single_track', 'dual_right', 'dual_left')
        def validate(c):
            b = c.get('bbox')
            if not region_valid or not _box(b, rb):
                return 'invalid_bbox'
            if (region.get('coordinate_basis') != 'page_pixels' or not region.get('region_id')
                    or not region.get('source') or c.get('coordinate_basis') != 'page_pixels'
                    or c.get('source_region') != region.get('region_id')):
                return 'invalid_source'
            if _partial(b, region, c):
                return 'partial'
            if len(str(c.get('char') or '')) > 1:
                return 'mixed_characters'
            for uncertainty in region.get('local_ink_uncertainties') or []:
                if not isinstance(uncertainty, dict):
                    continue
                ub = uncertainty.get('bbox')
                if (_box(ub, rb) and _overlap(b, ub) and
                        any(word in str(uncertainty.get('reason', ''))
                            for word in ('joined', 'mixed', 'partial'))):
                    return 'uncertain_ink'
            if any(isinstance(t, dict) and _box(t.get('bbox'), rb) and _overlap(b, t['bbox']) for t in tracks):
                return 'covered_by_tail_tracks'
            if mixed:
                return 'mixed_region'
            return None
        gaps = region.get('local_gap_candidates') or []
        for c in gaps:
            if isinstance(c, dict):
                why = validate(c)
                if not why and not c.get('source'):
                    why = 'invalid_source'
                add(region, c, 'local_gap_candidate', reason=why)
        alignment = region.get('alignment') or []
        for c in alignment:
            if not isinstance(c, dict):
                continue
            kind = ('missing_candidate' if c.get('status') == 'missing_candidate' else
                    'character_doubt' if c.get('status') == 'matched' and c.get('character_doubt') else None)
            if kind:
                why = validate(c)
                if kind == 'character_doubt' and len(str(c.get('char') or '')) != 1:
                    why = why or 'invalid_character'
                add(region, c, kind, reason=why)
        for track in tracks:
            if not isinstance(track, dict):
                continue
            b = track.get('bbox')
            why = None
            if not region_valid or not _box(b, rb):
                why = 'invalid_bbox'
            elif (region.get('coordinate_basis') != 'page_pixels' or not region.get('region_id')
                  or not region.get('source') or track.get('coordinate_basis') != 'page_pixels'
                  or track.get('side') not in ('left', 'right') or not track.get('evidence')):
                why = 'invalid_source'
            elif _partial(b, region, track):
                why = 'partial'
            crop = None
            if not why:
                why = budget_reason()
            if not why:
                try:
                    crop = crop_tail_track(image, track)
                except (ValueError, TypeError, IndexError):
                    why = 'invalid_track_evidence'
            if not why:
                # A shared pixel cannot be assigned to both tracks. Bounding
                # rectangles may overlap, so compare the original ink runs.
                for other in tracks:
                    if other is track or not isinstance(other, dict):
                        continue
                    why = budget_reason()
                    if why:
                        break
                    try:
                        crop_tail_track(image, other)  # validate before comparing
                        rows = {}
                        for row, left, right in other['ink_runs']:
                            rows.setdefault(row, []).append((left, right))
                        if any(left < end and begin < right
                               for row, left, right in track['ink_runs']
                               for begin, end in rows.get(row, ())):
                            why = 'overlapping_track_ink'
                            break
                    except (ValueError, TypeError, IndexError, KeyError):
                        why = 'invalid_track_evidence'
                        break
            add(region, track, 'tail_track', crop=crop, reason=why)
        if include_context and not mixed and not tracks and len(str(region.get('text') or '')) == 2:
            chars = [c for c in alignment if isinstance(c, dict) and c.get('status') == 'matched' and len(str(c.get('char') or '')) == 1]
            missing = [c for c in alignment if isinstance(c, dict) and c.get('status') == 'missing_candidate']
            parts = chars + missing
            if len(chars) == 2 and len(missing) <= 2 and all(validate(c) is None for c in parts):
                parts.sort(key=lambda c: c['bbox'][1])
                if all(a['bbox'][3] <= b['bbox'][1] for a, b in zip(parts, parts[1:])):
                    box = [min(c['bbox'][0] for c in parts), min(c['bbox'][1] for c in parts),
                           max(c['bbox'][2] for c in parts), max(c['bbox'][3] for c in parts)]
                    c = {'bbox': box, 'source': region['source'], 'coordinate_basis':'page_pixels', 'source_region':region['region_id']}
                    add(region, c, 'context', reason=validate(c))
    result['elapsed_seconds'] = time.perf_counter() - start
    return result
