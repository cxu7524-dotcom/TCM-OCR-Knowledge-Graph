"""Page-level ownership and transactional mixed-column replacement.

The four collaborators are imported at call time so each may be developed or
injected independently. Coordinates are half-open image coordinates.
"""
from copy import deepcopy
from collections import Counter
import math
import re


def _box(value):
    try:
        b = tuple(float(x) for x in value)
        if len(b) == 4 and all(math.isfinite(x) for x in b) and b[0] < b[2] and b[1] < b[3]:
            return b
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def _intersection(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def _union(boxes):
    return [math.floor(min(b[0] for b in boxes)), math.floor(min(b[1] for b in boxes)),
            math.ceil(max(b[2] for b in boxes)), math.ceil(max(b[3] for b in boxes))]


def _x_overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) / min(a[2]-a[0], b[2]-b[0])


def _owns(a, b):
    dy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return _x_overlap(a, b) >= .5 and dy >= .1 * min(a[3]-a[1], b[3]-b[1])



def _new_invasion(parent, neighbor, existing):
    """Measure only the part of a neighbor newly covered by the parent."""
    pieces = [(max(parent[0], neighbor[0]), max(parent[1], neighbor[1]),
               min(parent[2], neighbor[2]), min(parent[3], neighbor[3]))]
    for old in existing:
        remaining = []
        for x1, y1, x2, y2 in pieces:
            ix1, iy1 = max(x1, old[0]), max(y1, old[1])
            ix2, iy2 = min(x2, old[2]), min(y2, old[3])
            if ix1 >= ix2 or iy1 >= iy2:
                remaining.append((x1, y1, x2, y2))
            else:
                remaining.extend([(x1, y1, ix1, y2), (ix2, y1, x2, y2),
                                  (ix1, y1, ix2, iy1), (ix1, iy2, ix2, y2)])
        pieces = remaining
    min_width = max(3, .1 * min(parent[2]-parent[0], neighbor[2]-neighbor[0]))
    min_height = max(3, .1 * min(parent[3]-parent[1], neighbor[3]-neighbor[1]))
    return any(x2-x1 > min_width and y2-y1 > min_height for x1, y1, x2, y2 in pieces)


def _anchored_unsegmented(old_text, old_box, segments, groups):
    """Bind re-read outer gaps to the corresponding ends of the old text."""
    bands = sorted((_box(g['group_bbox']) for g in groups), key=lambda b: b[1])
    large = [s for s in segments if s.get('seg_type') == 'large' and _box(s.get('bbox'))]
    top = [s for s in large if _box(s['bbox'])[1] <= old_box[1] and _box(s['bbox'])[3] == bands[0][1]]
    bottom = [s for s in large if _box(s['bbox'])[1] == bands[-1][3] and _box(s['bbox'])[3] >= old_box[3]]
    # Intermediate gaps cannot be assigned unambiguously without old segments.
    if len(bands) != 1 or len(top) > 1 or len(bottom) > 1 or not (top or bottom):
        return False
    prefix = top[0]['text'].strip() if top else ''
    suffix = bottom[0]['text'].strip() if bottom else ''
    if len(prefix) + len(suffix) < 2 or len(prefix) + len(suffix) > len(old_text.strip()):
        return False
    text = old_text.strip()
    from .normalize import find_normalized_spans
    if prefix and not any(start == 0 for _, start, end in find_normalized_spans(text, prefix)):
        return False
    if suffix and not any(end == len(text) for _, start, end in find_normalized_spans(text, suffix)):
        return False
    if old_box[1] < bands[0][1] and not top:
        return False
    if old_box[3] > bands[-1][3] and not bottom:
        return False
    return True

def _plain_evidence(groups, originals, segments=None):
    """Require text evidence for a new pair within unsegmented body text."""
    from .normalize import normalize_text
    old = ''.join(getattr(b, 'text', '') or '' for b in originals)
    old_norm = normalize_text(old)
    for g in groups:
        entries = []
        for side in ('right', 'left'):
            entry = g[side]
            if segments is not None:
                entry = next((s for s in segments if s.get('group_id') == g['group_id']
                              and s.get('seg_type') == 'dual_' + side), {})
            text = normalize_text(str(entry.get('text') or '').strip())
            chars = ''.join(c for c in text if c.isalnum())
            conf = entry.get('conf')
            conf = float(conf) if isinstance(conf, (int, float)) and not isinstance(conf, bool) and math.isfinite(conf) and 0 <= conf <= 1 else None
            entries.append((chars, conf, _box(g[side]['bbox'])))
        # Test doubles and historical callers may provide geometry alone. Real
        # selected Stage8 sides always carry a status; do not infer evidence.
        if segments is None and not any('side_status' in g[side] for side in ('right', 'left')):
            continue
        if segments is None and any(g[side].get('side_status') != 'ok' for side in ('right', 'left')):
            continue  # Repaired boxes must be read before they can be judged.
        if any(not text or conf is None for text, conf, _ in entries):
            return 'unsegmented_missing_evidence'
        if all(conf < .85 for _, conf, _ in entries):
            return 'unsegmented_low_confidence'
        if any(len(text) >= 2 and (box[3]-box[1]) / len(text) >= 3.5 * (box[2]-box[0]) for text, _, box in entries):
            return 'unsegmented_character_count_mismatch'
        if any(len(text) >= 2 and text in old_norm for text, _, _ in entries):
            continue
        # Both independently legible multi-character tracks are positive
        # evidence; one-character fragments can be halves of a body glyph.
        if all(len(text) >= 2 and conf >= .85 for text, conf, _ in entries):
            continue
        # A short track may be only one character. Require a strong side and
        # a readable multi-character opposite side, plus a centered seam and
        # plausible character pitch on both tracks.
        strong = max(range(2), key=lambda i: entries[i][1])
        weak = 1 - strong
        if entries[strong][1] >= .9 and entries[weak][1] >= .6 and len(entries[weak][0]) >= 2:
            right, left = entries[0][2], entries[1][2]
            group = _box(g.get('group_bbox'))
            if group:
                width = group[2] - group[0]
                seam = (left[2] + right[0]) / 2
                geometry = (left[0] < right[0] and 0 <= right[0] - left[2] <= .2 * width
                            and abs(seam - (group[0] + group[2]) / 2) <= .15 * width
                            and all(.8 <= (box[3]-box[1]) / len(text) / (box[2]-box[0]) <= 2.5
                                    for text, _, box in entries))
                native = [normalize_text(str(g[side].get('text') or '').strip()) for side in ('right', 'left')]
                native_conf = [g[side].get('conf') for side in ('right', 'left')]
                stable = (segments is None or all(
                    isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c)
                    and (c >= .8 or (len(native[i]) >= 2 and native[i] == entries[i][0]))
                    for i, c in enumerate(native_conf)))
                if geometry and stable:
                    continue
        # Compare estimated per-character height to the original body's pitch.
        # This supplements readable multi-character text, not isolated strokes.
        body = next((b for b in originals if _box(getattr(b, 'bbox', None))
                     and len(normalize_text(getattr(b, 'text', '') or '')) >= 3), None)
        if body and all(len(text) >= 2 and conf >= .65 for text, conf, _ in entries):
            box = _box(body.bbox)
            pitch = (box[3] - box[1]) / len(normalize_text(body.text))
            if all((lane[3] - lane[1]) / len(text) <= .7 * pitch for text, _, lane in entries):
                continue
        return 'unsegmented_insufficient_evidence'
    return None



def _segmented_anchor_evidence(group, original, segments=None):
    """A located single track can anchor a longer read on the same side."""
    from .normalize import normalize_text
    gb = _box(group['group_bbox'])
    sides = []
    for side in ('right', 'left'):
        native = group[side]
        entry = native if segments is None else next((s for s in segments if
            s.get('group_id') == group['group_id'] and s.get('seg_type') == 'dual_' + side), {})
        text = ''.join(c for c in normalize_text(str(entry.get('text') or '')) if c.isalnum())
        conf = entry.get('conf')
        box = _box(native.get('bbox'))
        if (native.get('side_status') != 'ok' or not box or not text or
                not isinstance(conf, (int, float)) or isinstance(conf, bool) or
                not math.isfinite(conf) or not .0 <= conf <= 1):
            return False
        sides.append((side, text, conf, box))
    right, left = sides[0][3], sides[1][3]
    width = gb[2] - gb[0]
    seam = (left[2] + right[0]) / 2
    if not (left[0] < right[0] and 0 <= right[0] - left[2] <= .2 * width
            and abs(seam - (gb[0] + gb[2]) / 2) <= .15 * width
            and all(.8 <= (b[3]-b[1]) / len(t) / (b[2]-b[0]) <= 2.5
                    for _, t, _, b in sides)):
        return False
    for side, text, conf, box in sides:
        other = sides[1 if side == 'right' else 0]
        if len(text) < 2 or conf < .6 or len(other[1]) != 1 or other[2] < .9:
            continue
        for old in original.segments or []:
            ob = _box(old.get('bbox')) if isinstance(old, dict) else None
            prior = normalize_text(str(old.get('text') or '')) if ob else ''
            if (old.get('seg_type') == 'single_track' and old.get('alignment') == side
                    and len(prior) >= 2 and text.endswith(prior) and _intersection(ob, gb)
                    and _intersection(ob, box) >= .8 * (ob[2]-ob[0]) * (ob[3]-ob[1])):
                old_read = type('Read', (), {'text': old['text']})()
                new_read = type('Read', (), {'text': text + other[1]})()
                return _quantity_preserved([old_read], new_read) and _quantity_preserved([new_read], old_read)
    return False


def _preserve_unreplaced_segments(original, result, groups):
    """Restore retained old segments, including boundary boxes and metadata."""
    base = original.block_ref or original.line_id or 'column'
    for i, old in enumerate(original.segments or []):
        box = _box(old.get('bbox')) if isinstance(old, dict) else None
        if not box:
            return False
        hits = [g for g in groups if min(box[3], _box(g['group_bbox'])[3]) > max(box[1], _box(g['group_bbox'])[1])]
        if old.get('seg_type') == 'single_track' and hits:
            continue
        sid = old.get('segment_id') or f'{base}:original:{i}'
        matches = [j for j, s in enumerate(result.segments) if s.get('segment_id') == sid]
        if len(matches) != 1:
            return False
        j = matches[0]
        if result.segments[j].get('text') != old.get('text') or result.segments[j].get('seg_type') != old.get('seg_type'):
            return False
        result.segments[j] = deepcopy(old)
        result.segments[j]['order'] = j
    return True

def _quantity_preserved(originals, result):
    from .normalize import normalize_text
    # Preserve complete existing quantities; normalization handles script
    # variants but never invents or converts numerical values.
    quantity = re.compile(r'[0-9０-９]+(?:[.．][0-9０-９]+)?(?:[钱錢銭分厘毫两兩枚粒克斤升合斗]半?)?|[零〇一二三四五六七八九十百千两兩半壹贰貳叁參肆伍陆陸柒捌玖拾]+[钱錢銭分厘毫两兩枚粒克斤升合斗]半?')
    new = normalize_text(result.text).replace('銭', '钱')
    old_quantities = Counter()
    for old in originals:
        text = normalize_text(getattr(old, 'text', '') or '').replace('銭', '钱')
        old_quantities.update(m.group() for m in quantity.finditer(text))
    return not (old_quantities - Counter(m.group() for m in quantity.finditer(new)))


def _review_lanes(row, result):
    lanes = []
    for s in getattr(result, 'segments', None) or []:
        conf = s.get('conf') if isinstance(s, dict) else None
        if (s.get('seg_type') in ('dual_right', 'dual_left') and
                isinstance(conf, (int, float)) and not isinstance(conf, bool) and
                math.isfinite(conf) and 0 <= conf < .85):
            lanes.append({'group_id': s.get('group_id'), 'side': s['seg_type'][5:], 'conf': conf})
    if lanes:
        row['needs_manual_review'] = True
        row['low_confidence_lanes'] = lanes


def _rule_between(image, left, right, y1, y2):
    """A sustained dark vertical stroke across and beyond the band is a barrier."""
    import numpy as np
    a = np.asarray(image)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2)
    lo, hi = max(0, int(left)), min(a.shape[1], int(math.ceil(right)))
    pad = max(8, int(y2-y1))
    top, bottom = max(0, int(y1-pad)), min(a.shape[0], int(y2+pad))
    return bool(hi > lo and bottom-top >= 8 and ((a[top:bottom, lo:hi] < 150).mean(axis=0) > .72).any())


def _result_valid(result, originals, groups, parent_box, *, dense=False):
    box = _box(getattr(result, 'bbox', None))
    text = getattr(result, 'text', '')
    segments = getattr(result, 'segments', None)
    if not box or getattr(result, 'kind', None) != 'paragraph' or not isinstance(text, str) or not text.strip():
        return 'invalid_result'
    if tuple(box) != tuple(parent_box):
        return 'result_geometry_changed'
    if not isinstance(result, type(originals[0])):
        return 'invalid_result'
    if not isinstance(segments, list) or not segments or any(not isinstance(s, dict) or not isinstance(s.get('text'), str) for s in segments):
        return 'invalid_segments'
    if ''.join(s['text'] for s in segments) != text:
        return 'segment_text_mismatch'
    seen = set()
    positions = {}
    for index, s in enumerate(segments):
        if s.get('seg_type') in ('dual_left', 'dual_right'):
            key = (s.get('group_id'), s.get('seg_type'))
            if key in seen:
                return 'duplicate_lane'
            seen.add(key)
            positions[key] = index
    for g in groups:
        if not all((g['group_id'], side) in seen for side in ('dual_right', 'dual_left')):
            return 'incomplete_group'
        if positions[(g['group_id'], 'dual_right')] >= positions[(g['group_id'], 'dual_left')]:
            return 'invalid_segment_order'
    ordered = sorted(groups, key=lambda g: _box(g['group_bbox'])[1])
    if any(positions[(a['group_id'], 'dual_left')] >= positions[(b['group_id'], 'dual_right')] for a, b in zip(ordered, ordered[1:])):
        return 'invalid_segment_order'
    # Preserve independently identifiable segments outside the replaced bands.
    last = -1
    checked = []
    for old in originals:
        ob = _box(old.bbox)
        covered = sum(_intersection(ob, _box(g['group_bbox'])) for g in groups)
        area = (ob[2]-ob[0])*(ob[3]-ob[1])
        old_text = getattr(old, 'text', '') or ''
        old_segments = getattr(old, 'segments', None) or []
        if (not dense and not old_segments and old_text and covered < .8*area
                and Counter(old_text.strip()) - Counter(text)
                and not _anchored_unsegmented(old_text, ob, segments, groups)):
            return 'protected_original_text'
        for s in old_segments:
            if not isinstance(s, dict) or not s.get('text'):
                continue
            if s in checked:
                continue
            checked.append(s)
            sb = _box(s.get('bbox'))
            if sb and any(_intersection(sb, _box(g['group_bbox'])) > 0 for g in groups):
                continue
            matches = [i for i, candidate in enumerate(segments) if i > last and
                       all(candidate.get(k) == v for k, v in s.items() if k != 'order')]
            if not matches:
                return 'protected_large_text' if s.get('seg_type') == 'large' else 'protected_original_segment'
            last = matches[0]
    if dense:
        bands = sorted((_box(g['group_bbox']) for g in groups), key=lambda b: b[1])
        ids = set()
        last_y = -math.inf
        for s in segments:
            sb = _box(s.get('bbox'))
            sid = s.get('segment_id')
            if not sb or not isinstance(sid, str) or not sid or sid in ids or s.get('parent_segment_ids') != []:
                return 'invalid_segment_provenance'
            ids.add(sid)
            kind = s.get('seg_type')
            if kind in ('dual_right', 'dual_left'):
                group = next((g for g in groups if g['group_id'] == s.get('group_id')), None)
                if not group or sb != _box(group[kind[5:]]['bbox']):
                    return 'invalid_segment_geometry'
                y = _box(group['group_bbox'])[1]
            elif kind == 'large':
                if any(min(sb[3], band[3]) > max(sb[1], band[1]) for band in bands):
                    return 'invalid_segment_geometry'
                y = sb[1]
            else:
                return 'invalid_segments'
            if y < last_y:
                return 'invalid_segment_order'
            last_y = y
    for s in segments:
        if 'bbox' in s:
            sb = _box(s['bbox'])
            if not sb or _intersection(sb, box) != (sb[2]-sb[0])*(sb[3]-sb[1]):
                return 'invalid_segment_geometry'
            if s.get('seg_type') in ('dual_left', 'dual_right'):
                group = next((g for g in groups if g['group_id'] == s.get('group_id')), None)
                if group:
                    lane = _box(group[s['seg_type'][5:]]['bbox'])
                    if _intersection(sb, lane) < .8 * (lane[2]-lane[0]) * (lane[3]-lane[1]):
                        return 'invalid_segment_geometry'
    return None


def _protected(block, refs):
    return (getattr(block, 'kind', '') != 'paragraph'
            or getattr(block, 'block_ref', '') in refs
            or getattr(block, 'parent_block_ref', '')
            or getattr(block, 'evidence_role', '')
            or any(s.get('vlm_reviewed') for s in (getattr(block, 'segments', None) or [])
                   if isinstance(s, dict)))


def _continuity_pattern(block):
    segments = getattr(block, 'segments', None) or []
    return any([s.get('seg_type') if isinstance(s, dict) else None for s in segments[i:i+5]]
               == ['dual_right', 'dual_left', 'large', 'dual_right', 'dual_left']
               for i in range(len(segments)-4))


def _continuity_valid(old, result):
    """Accept only one five-to-two replacement with intact surrounding segments."""
    if not isinstance(result, type(old)) or not isinstance(result.segments, list):
        return False
    before, after = old.segments or [], result.segments
    if len(after) != len(before)-3 or not isinstance(result.text, str) or not result.text.strip():
        return False
    if any(not isinstance(s, dict) or not isinstance(s.get('text'), str) for s in after):
        return False
    if ''.join(s['text'] for s in after) != result.text or result.quote != result.text:
        return False
    ignored = {'segments', 'text', 'quote', 'text_norm', 'text_original', 'source_hash'}
    if any(getattr(result, k, None) != v for k, v in vars(old).items() if k not in ignored):
        return False
    def without_order(s):
        return {k: v for k, v in s.items() if k != 'order'}
    matches = []
    for i in range(len(before)-4):
        source = before[i:i+5]
        if [s.get('seg_type') for s in source] != ['dual_right', 'dual_left', 'large', 'dual_right', 'dual_left']:
            continue
        if ([without_order(s) for s in before[:i] + before[i+5:]] !=
                [without_order(s) for s in after[:i] + after[i+2:]]):
            continue
        pair = after[i:i+2]
        if (len(pair) != 2 or [s.get('seg_type') for s in pair] != ['dual_right', 'dual_left']
                or not pair[0].get('group_id') or pair[0].get('group_id') != pair[1].get('group_id')):
            continue
        base = old.block_ref or old.line_id or 'column'
        parents = [s.get('segment_id') or f'{base}:original:{i+j}' for j, s in enumerate(source)]
        if any(s.get('parent_segment_ids') != parents or not s.get('text', '').strip() for s in pair):
            continue
        bounds = _box(old.bbox)
        if not bounds or any(not _box(s.get('bbox')) or _intersection(_box(s['bbox']), bounds) !=
                             (_box(s['bbox'])[2]-_box(s['bbox'])[0])*(_box(s['bbox'])[3]-_box(s['bbox'])[1]) for s in after):
            continue
        matches.append(i)
    return len(matches) == 1


def fuse_mixed_columns(image, blocks, evidence, *, max_calls=24, max_seconds=4.0):
    """Return a new page and audit; failed transactions leave their sources intact."""
    originals = list(blocks)
    audit = []
    stats = {'type': 'stats', 'groups': 0, 'committed': 0, 'rejected': 0, 'calls': 0}
    try:
        from . import mixed_boundary, mixed_candidates, mixed_continuity, mixed_dense, mixed_geometry, mixed_read, mixed_rebuild
        working_image = image.copy()
        repaired = mixed_boundary.repair_pending_lanes(working_image, deepcopy(evidence))
        groups = mixed_candidates.select_groups(working_image, repaired)
        reader = mixed_read.MixedReader(working_image, max_calls=max_calls, max_seconds=max_seconds)
        height, width = working_image.shape[:2]
    except Exception as exc:
        stats.update(reason='setup_error', error=type(exc).__name__)
        return list(originals), [stats]
    stats['groups'] = len(groups)
    boxes = [_box(getattr(b, 'bbox', None)) for b in originals]
    refs = {getattr(b, 'parent_block_ref', '') for b in originals if getattr(b, 'parent_block_ref', '')}
    group_boxes = [_box(g.get('group_bbox')) if isinstance(g, dict) else None for g in groups]
    # Connected groups with the same physical x footprint share one transaction.
    pending = set(range(len(groups)))
    transactions = []
    while pending:
        seed = min(pending); pending.remove(seed); component = {seed}
        changed = True
        while changed:
            changed = False
            for j in sorted(pending):
                b = group_boxes[j]
                if b and any(group_boxes[k] and max(0, min(b[2], group_boxes[k][2])-max(b[0], group_boxes[k][0])) >= .5 * min(b[2]-b[0], group_boxes[k][2]-group_boxes[k][0]) for k in component):
                    component.add(j); pending.remove(j); changed = True
        transactions.append(sorted(component))
    claimed = set()
    # Old segmentation is stronger evidence than potentially incomplete Stage8
    # fragments. Both paths use the same image and page-wide reader budget.
    for i, original in enumerate(originals):
        if not _continuity_pattern(original) or _protected(original, refs):
            continue
        row = {'type': 'transaction', 'group_ids': [], 'adopted': False, 'method': 'continuity'}
        audit.append(row)
        try:
            if reader.exhausted:
                row['reason'] = 'budget_exhausted'
                continue
            result = mixed_continuity.repair_continuous_pairs(working_image, deepcopy(original), reader)
            if result is None:
                row['reason'] = 'continuity_rejected'
                continue
            if not _continuity_valid(original, result):
                row['reason'] = 'invalid_continuity_result'
                continue
            result.text_original = original.text_original or original.text
            row.update(adopted=True, reason='committed', source_indices=[i],
                       source_refs=[getattr(original, 'block_ref', '')],
                       target_ref=getattr(original, 'block_ref', ''))
            _review_lanes(row, result)
            row['_result'] = deepcopy(result)
            claimed.add(i)
        except Exception as exc:
            row.update(reason='processing_error', error=type(exc).__name__)
    pitches = {}
    for component in transactions:
        gs = [groups[i] for i in component]
        row = {'type': 'transaction', 'group_ids': [g.get('group_id') if isinstance(g, dict) else None for g in gs], 'adopted': False}
        audit.append(row)
        try:
            if any(group_boxes[i] is None or gs[n].get('group_id') is None for n, i in enumerate(component)):
                row['reason'] = 'invalid_group'; continue
            gb = [group_boxes[i] for i in component]
            if any(_intersection(a, b) and _x_overlap(a, b) >= .5 for n, a in enumerate(gb) for b in gb[n+1:]):
                row['reason'] = 'neighbor_group_conflict'; continue
            if any(sum(1 for other in groups if isinstance(other, dict) and other.get('group_id') == g['group_id']) != 1 for g in gs):
                row['reason'] = 'duplicate_group_id'; continue
            lanes = [(_box(g.get('left', {}).get('bbox')), _box(g.get('right', {}).get('bbox'))) for g in gs]
            if any(not left or not right or left[0] >= right[0] for left, right in lanes):
                row['reason'] = 'invalid_lanes'; continue
            if any(_rule_between(working_image, (left[0]+left[2])/2, (right[0]+right[2])/2, min(left[1], right[1]), max(left[3], right[3])) for left, right in lanes):
                row['reason'] = 'vertical_rule'; continue
            region = _union(gb)
            half = 0 if (region[0]+region[2])/2 < width/2 else 1
            frame = [0 if half == 0 else width/2, 0, width/2 if half == 0 else width, height]
            if region[0] < frame[0] or region[2] > frame[2]:
                row['reason'] = 'cross_half'; continue
            owners = [i for i, b in enumerate(boxes) if b and any(_owns(b, g) for g in gb)]
            if not owners:
                row['reason'] = 'no_owner'; continue
            if any(i in claimed for i in owners):
                row['reason'] = 'owner_already_claimed'; continue
            if any(_protected(originals[i], refs) for i in owners):
                row['reason'] = 'protected_block'; continue
            parent_box = _union([boxes[i] for i in owners] + gb)
            if len(owners) > 2:
                row['reason'] = 'ambiguous_owners'; continue
            dense = False
            if len(owners) == 2 and all(not (getattr(originals[i], 'segments', None) or []) for i in owners):
                first, second = (boxes[i] for i in owners)
                overlap_y = max(0, min(first[3], second[3]) - max(first[1], second[1]))
                distinct = abs((first[0]+first[2]) - (second[0]+second[2])) > 2
                long_pair = (min(first[3]-first[1], second[3]-second[1]) >= 3 * max(first[2]-first[0], second[2]-second[0])
                             and overlap_y >= .8 * max(first[3]-first[1], second[3]-second[1]) and distinct)
                # Fully covered single bands already have an ordinary safe path.
                unresolved = len(gb) > 1 or any(b[1] < gb[0][1] or b[3] > gb[0][3] for b in (first, second))
                dense = long_pair and unresolved
            if dense:
                row['method'] = 'dense'
                if half not in pitches:
                    value = mixed_geometry.estimate_physical_width(working_image, deepcopy(originals), frame)
                    pitches[half] = float(value) if value is not None and math.isfinite(float(value)) and float(value) > 0 else None
                pitch = pitches[half]
                row['pitch'] = pitch
                if pitch is None:
                    row['reason'] = 'unknown_physical_width'; continue
                right, left = (boxes[i] for i in owners)
                src_right, src_left = (originals[i] for i in owners)
                if (not getattr(src_right, 'page_id', None) or src_right.page_id != getattr(src_left, 'page_id', None)
                        or not getattr(src_right, 'line_id', None) or not getattr(src_left, 'line_id', None)
                        or src_right.line_id == src_left.line_id):
                    row['reason'] = 'invalid_sources'; continue
                if any(b[0] < frame[0] or b[2] > frame[2] or b[1] < 0 or b[3] > height for b in (right, left)):
                    row['reason'] = 'cross_half'; continue
                ro, lo = getattr(src_right, 'reading_order', 0), getattr(src_left, 'reading_order', 0)
                if (abs(owners[0]-owners[1]) != 1 or (right[0]+right[2]) <= (left[0]+left[2])
                        or (isinstance(ro, (int, float)) and isinstance(lo, (int, float))
                            and ro > 0 and lo > 0 and ro >= lo)):
                    row['reason'] = 'intervening_reading_order'; continue
                if (parent_box[2]-parent_box[0] > 1.35*pitch or
                        max(right[2]-right[0], left[2]-left[0]) > .9*pitch or
                        min(right[3]-right[1], left[3]-left[1]) < 3*pitch):
                    row['reason'] = 'lane_conflict'; continue
                def corresponds(source, other, lane):
                    center = (source[0]+source[2])/2
                    other_center = (other[0]+other[2])/2
                    lane_center = (lane[0]+lane[2])/2
                    intersect = max(0, min(source[2], lane[2])-max(source[0], lane[0]))
                    return (lane[0] <= center <= lane[2] and abs(center-lane_center) < abs(other_center-lane_center)
                            and intersect >= .55*(lane[2]-lane[0])
                            and max(0, min(source[3], lane[3])-max(source[1], lane[1])) >= .65*(lane[3]-lane[1]))
                if any(not corresponds(right, left, r) or not corresponds(left, right, l) for l, r in lanes):
                    row['reason'] = 'lane_conflict'; continue
                if _rule_between(working_image, (left[0]+left[2])/2, (right[0]+right[2])/2,
                                 max(left[1], right[1]), min(left[3], right[3])):
                    row['reason'] = 'vertical_rule'; continue
            # Strongly aligned boxes represent a regular column, including
            # overlapping fragments and a small box embedded in a wide one.
            aligned = len(owners) == 1 or _x_overlap(boxes[owners[0]], boxes[owners[1]]) >= .7
            if aligned and not dense:
                widest = max(boxes[i][2]-boxes[i][0] for i in owners)
                if parent_box[2]-parent_box[0] > 1.35 * widest:
                    row['reason'] = 'cross_column'; continue
            if len(owners) == 2:
                a, b = sorted((boxes[i] for i in owners), key=lambda x: x[0])
                if not aligned and not dense:
                    if half not in pitches:
                        value = mixed_geometry.estimate_physical_width(working_image, deepcopy(originals), frame)
                        pitches[half] = float(value) if value is not None and math.isfinite(float(value)) and float(value) > 0 else None
                    pitch = pitches[half]
                    if pitch is None:
                        row['reason'] = 'unknown_physical_width'; continue
                    if (parent_box[2]-parent_box[0] > 1.35*pitch or a[2]-a[0] > .75*pitch or b[2]-b[0] > .75*pitch or _rule_between(working_image, a[2], b[0], max(a[1], b[1]), min(a[3], b[3]))):
                        row['reason'] = 'lane_conflict'; continue
                if abs(owners[0]-owners[1]) != 1:
                    row['reason'] = 'intervening_reading_order'; continue
            if any(i not in owners and b and _owns(b, parent_box) and
                   _new_invasion(parent_box, b, [boxes[k] for k in owners]) for i, b in enumerate(boxes)):
                row['reason'] = 'neighbor_block_conflict'; continue
            if any(j not in component and b and _new_invasion(parent_box, b, [boxes[k] for k in owners])
                   for j, b in enumerate(group_boxes)):
                row['reason'] = 'neighbor_group_conflict'; continue
            plain = (not dense and any((getattr(originals[i], 'text', '') or '').strip()
                     and not any(isinstance(s, dict) and s.get('seg_type') in ('dual_right', 'dual_left')
                                 for s in (getattr(originals[i], 'segments', None) or [])) for i in owners))
            partial = plain and len(owners) == 1 and bool(getattr(originals[owners[0]], 'segments', None))
            if plain:
                sources = [originals[i] for i in owners]
                if partial:
                    old_segments = sources[0].segments
                    decisions = [(g, _plain_evidence([g], sources)) for g in gs]
                    rejected = [(g, reason) for g, reason in decisions if reason and not _segmented_anchor_evidence(g, sources[0])]
                    accepted = [g for g, reason in decisions if not reason or _segmented_anchor_evidence(g, sources[0])]
                    def hits(g):
                        b = _box(g['group_bbox'])
                        return {i for i, s in enumerate(old_segments) if isinstance(s, dict) and _box(s.get('bbox'))
                                and min(_box(s['bbox'])[3], b[3]) > max(_box(s['bbox'])[1], b[1])}
                    if rejected:
                        if (not accepted or any(not hits(g) for g, _ in rejected)
                                or any(hits(g) & hits(a) for g, _ in rejected for a in accepted)):
                            row['reason'] = rejected[0][1]; continue
                        row['filtered_groups'] = [{'group_id': g['group_id'], 'reason': reason} for g, reason in rejected]
                        gs = accepted
                else:
                    reason = _plain_evidence(gs, sources)
                    if reason:
                        row['reason'] = reason; continue
            if reader.exhausted:
                row['reason'] = 'budget_exhausted'; continue
            primary = min(owners)
            parent = deepcopy(originals[primary]); parent.bbox = parent_box
            if len(owners) == 2:
                # Preserve source order supplied by the page, not geometric order.
                parent.text = ''.join(getattr(originals[i], 'text', '') or '' for i in sorted(owners))
                parent.quote = parent.text; parent.text_norm = parent.text
                parent.text_original = ''.join(getattr(originals[i], 'text_original', '') or getattr(originals[i], 'text', '') or '' for i in sorted(owners))
                parent.segments = []
                for i in sorted(owners):
                    for segment in getattr(originals[i], 'segments', None) or []:
                        if segment not in parent.segments:
                            parent.segments.append(deepcopy(segment))
            original_text = parent.text_original
            sorted_groups = deepcopy(sorted(gs, key=lambda g: _box(g['group_bbox'])[1]))
            if dense:
                result = mixed_dense.rebuild_dense_pair(working_image, deepcopy([originals[i] for i in owners]), sorted_groups, reader, pitch)
            else:
                result = mixed_rebuild.rebuild_block(working_image, parent, sorted_groups, reader)
            if result is None:
                row['reason'] = 'dense_rejected' if dense else 'rebuild_rejected'; continue
            if partial and any('side_status' in g[side] for g in gs for side in ('right', 'left')) and not _preserve_unreplaced_segments(originals[primary], result, gs):
                row['reason'] = 'protected_original_segment'; continue
            reason = _result_valid(result, [originals[i] for i in owners], gs, parent_box, dense=dense)
            if reason:
                row['reason'] = reason; continue
            if plain and any('side_status' in g[side] for g in gs for side in ('right', 'left')):
                for g in gs:
                    reason = _plain_evidence([g], [originals[i] for i in owners], result.segments)
                    if reason and not (partial and _segmented_anchor_evidence(g, originals[primary], result.segments)):
                        row['reason'] = reason; break
                if reason and not (partial and _segmented_anchor_evidence(g, originals[primary], result.segments)):
                    continue
            if plain and not _quantity_preserved([originals[i] for i in owners], result):
                row['reason'] = 'unsegmented_quantity_changed'; continue
            if any(getattr(result, k, None) != getattr(originals[primary], k, None) for k in ('page_id', 'line_id', 'block_ref', 'reading_order', 'col_id')):
                row['reason'] = 'identity_changed'; continue
            result.text_original = original_text
            row.update(adopted=True, reason='committed', source_indices=sorted(owners), source_refs=[getattr(originals[i], 'block_ref', '') for i in sorted(owners)], target_ref=getattr(result, 'block_ref', ''))
            _review_lanes(row, result)
            claimed.update(owners)
            row['_result'] = deepcopy(result)
        except Exception as exc:
            row.update(reason='processing_error', error=type(exc).__name__)
    replacements = {row['source_indices'][0]: row['_result'] for row in audit if row.get('adopted')}
    removed = {i for row in audit if row.get('adopted') for i in row['source_indices'][1:]}
    output = [replacements.get(i, b) for i, b in enumerate(originals) if i not in removed]
    for row in audit:
        row.pop('_result', None)
    stats.update(committed=len(replacements), rejected=len(audit)-len(replacements), calls=getattr(reader, 'calls', 0), exhausted=bool(reader.exhausted))
    return output, audit + [stats]
