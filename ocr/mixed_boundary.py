"""Conservative, geometry-only repair of Stage8 pending lane boundaries.

Returns a deep copy of the evidence list; recognition is the caller's job.
"""
from copy import deepcopy
import math

import cv2
import numpy as np

from dual_track_track import page_ink
from dual_track_fix.ruling import vertical_rule_mask
from ocr.dual_track import (_DEFAULT_INK, _bbox_ok, _stage8_ink_components,
                            _stage8_review_lane, _stage8_validate_lane,
                            _crossing_ink_ids)



def _separate_rules(ink, box, side, H):
    """Mask only long, thin rules at the outside edge or a page-wide frame."""
    h, w = ink.shape
    x1, y1, x2, y2 = box
    mask = np.zeros_like(ink, dtype=bool)
    vertical = vertical_rule_mask(ink, H, min_height=2.0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(vertical.astype(np.uint8), 8)
    outer = x2 if side == 'right' else x1
    for i in range(1, count):
        x, y, rw, rh, _ = map(int, stats[i])
        if (rw <= max(2, round(.24 * H)) and rh >= 2 * H
                and x < x2 and x + rw > x1
                and abs((x + rw if side == 'right' else x) - outer) <= max(3, .22 * H)):
            mask |= labels == i
    # A printed bottom rule must extend far beyond both tracks; an ordinary
    # horizontal glyph stroke is never long enough to qualify.
    length = max(3, round(5 * H), 3 * (x2 - x1))
    opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened, 8)
    for i in range(1, count):
        x, y, rw, rh, _ = map(int, stats[i])
        if (rw >= length and rh <= max(3, round(.3 * H))
                and x <= x1 - H and x + rw >= x2 + H
                and abs(y - y2) <= H):
            mask |= labels == i
    return mask

def _retract_tail_beside_rule(ink, box, side, H, lo, hi):
    """Retract a blank tail only with a continuing, isolated outside rule."""
    height, _ = ink.shape
    x1, y1, x2, y2 = box
    strip = max(2, round(.24 * H))
    if x2 - x1 < 2 * strip or y2 + round(H) >= height:
        return None
    sx1, sx2 = (x2 - strip, x2) if side == 'right' else (x1, x1 + strip)
    cx1, cx2 = (x1, sx1) if side == 'right' else (sx2, x2)
    span = round(H)
    # A line ending at the cut, including a sloping bottom frame, is not proof.
    vertical = vertical_rule_mask(ink, H, min_height=2.0)
    if not vertical[y2-1:y2+1, sx1:sx2].any():
        return None
    if np.mean(np.any(vertical[y2:y2+span, sx1:sx2], axis=1)) < .75:
        return None
    outside = ink[y2:y2+span, sx1:sx2]
    if np.mean(np.any(outside, axis=1)) < .85:
        return None
    # Require a narrow, mostly continuous vertical stroke, not scattered ink.
    if max(np.mean(outside[:, j] != 0) for j in range(strip)) < .65:
        return None
    core = ink[:, cx1:cx2]
    gap = max(3, round(.3 * H))
    for end in range(y2, max(y1 + gap, y2 - span), -1):
        start = end - gap
        if core[start:end].any():
            continue
        new_y = (start + end) // 2
        discarded = core[new_y:y2]
        # Only isolated specks may occur beyond the separating blank band.
        count, _, stats, _ = cv2.connectedComponentsWithStats(discarded.astype(np.uint8), 8)
        if discarded.sum() > 2 or any(stats[i, cv2.CC_STAT_AREA] > 1 for i in range(1, count)):
            continue
        clean = ink.copy()
        clean[max(0, new_y-gap):min(height, y2+span), sx1:sx2] = 0
        new = list(box)
        new[3] = new_y
        labels, _ = _stage8_ink_components(clean)
        if (_crossing_ink_ids(labels, x1, x2, new_y)
                or not _stage8_validate_lane(new, clean, [], {'head_y': lo, 'tail_y': hi}, H)['ok']):
            continue
        return new, clean, {'before': list(box), 'after': new, 'unresolved': [],
                            'actions': [{'kind': 'tail_retracted_beside_rule',
                                         'from': y2, 'to': new_y}],
                            'head_bound': lo, 'tail_bound': hi,
                            'rule_strip': [sx1, sx2], 'core_gap': [start, end],
                            'discarded_core_specks': int(discarded.sum())}
    return None


def repair_pending_lanes(image, evidence):
    """Repair only cuts supported by complete connected glyph geometry.

    Input and output boxes use original-image, half-open coordinates. A unique,
    geometrically plausible opposite lane and measured local H are required.
    """
    result = deepcopy(evidence)
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or not image.size:
        return result
    height, width = image.shape[:2]
    ink = page_ink(image, deepcopy(_DEFAULT_INK))
    components = _stage8_ink_components(ink)
    labels, stats = components
    for source, item in zip(evidence, result):
        if source.get('side_status') != 'pending_validation':
            continue
        rv = source.get('review_evidence') or {}
        unresolved = rv.get('unresolved') or []
        if not unresolved or not set(unresolved) <= {'cut_head', 'cut_tail'}:
            continue
        reasons = source.get('pending_reasons') or []
        reason_parts = [part for r in reasons
                        for part in str(r).removeprefix('final_validation:').split(';')]
        status_reason = source.get('status_reason') or ''
        if (any(part not in {'cut_head', 'cut_tail'} for part in reason_parts)
                or (status_reason and any(part not in {'cut_head', 'cut_tail'}
                                          for part in status_reason.split(';')))):
            continue
        box = source.get('bbox')
        if not _bbox_ok(box, width, height)[0] or any(not isinstance(v, int) or isinstance(v, bool) for v in box):
            continue
        basis = source.get('basis') or {}
        scale = basis.get('scale_used') or {}
        try:
            H = float(scale['H'])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(H) or H < 4 or H > height / 2:
            continue
        side = source.get('side')
        peers = [e for e in evidence if e.get('group_id') == source.get('group_id')
                 and e.get('side') in ('left', 'right') and e.get('side') != side]
        if side not in ('left', 'right') or len(peers) != 1:
            continue
        peer = peers[0]
        pb = peer.get('bbox')
        if peer.get('side_status') != 'ok' or not _bbox_ok(pb, width, height)[0]:
            continue
        if not (box[2] <= pb[0] if side == 'left' else pb[2] <= box[0]):
            continue
        if min(box[3], pb[3]) - max(box[1], pb[1]) < H:
            continue
        boundary = basis.get('boundary_review') or {}
        if set(boundary.get('unresolved') or []) != set(unresolved):
            continue
        lo = max(0, int(boundary.get('head_bound') or 0))
        hi = min(height, int(boundary.get('tail_bound') or height))
        # Other groups in the same columns are hard barriers, including titles
        # represented by the earlier Stage8 following-title action.
        for other in evidence:
            ob = other.get('bbox')
            if other.get('group_id') == source.get('group_id') or not _bbox_ok(ob, width, height)[0]:
                continue
            if min(box[2], ob[2]) - max(box[0], ob[0]) <= 0.25 * min(box[2] - box[0], ob[2] - ob[0]):
                continue
            if ob[1] >= box[3]:
                hi = min(hi, int(ob[1]))
            elif ob[3] <= box[1]:
                lo = max(lo, int(ob[3]))
            else:
                lo, hi = 1, 0
        if not lo <= box[1] < box[3] <= hi:
            continue
        rule_mask = _separate_rules(ink, box, side, H)
        clean = ink.copy()
        clean[rule_mask] = 0
        clean_components = _stage8_ink_components(clean)
        clean_labels, _ = clean_components
        retracted = (_retract_tail_beside_rule(ink, box, side, H, lo, hi)
                     if unresolved == ['cut_tail'] else None)
        if retracted is not None:
            new, clean, review = retracted
            clean_components = _stage8_ink_components(clean)
            clean_labels, _ = clean_components
        else:
            # Ink touching a removed line at the contested edge may be a glyph
            # merged into it. Removing the line cannot certify that glyph.
            near_rule = cv2.dilate(rule_mask.astype(np.uint8), np.ones((3, 3), np.uint8))
            if any((near_rule[max(0, (box[1] if r == 'cut_head' else box[3])-round(H)):
                              min(height, (box[1] if r == 'cut_head' else box[3])+round(H)), box[0]:box[2]]
                    & clean[max(0, (box[1] if r == 'cut_head' else box[3])-round(H)):
                            min(height, (box[1] if r == 'cut_head' else box[3])+round(H)), box[0]:box[2]]).any()
                   for r in unresolved):
                continue
            # Only rule pixels may explain a cut that disappears on the copy.
            if any((box[1] if r == 'cut_head' else box[3]) in (0, height)
                   or not _crossing_ink_ids(labels, box[0], box[2], box[1] if r == 'cut_head' else box[3])
                   or (not _crossing_ink_ids(clean_labels, box[0], box[2], box[1] if r == 'cut_head' else box[3])
                       and not rule_mask[(box[1] if r == 'cut_head' else box[3])-1:(box[1] if r == 'cut_head' else box[3])+1, box[0]:box[2]].any())
                   for r in unresolved):
                continue
            seam = (box[0] + pb[2]) / 2 if side == 'right' else (pb[0] + box[2]) / 2
            new, review = _stage8_review_lane(box, clean, {'head_y': lo, 'tail_y': hi}, H,
                                              components=clean_components, side=side, seam_x=seam)
            action_kinds = {a['kind'] for a in review['actions']}
            if review['unresolved'] or any(
                not ({'head_complete'} if r == 'cut_head' else {'tail_complete', 'tail_complete_before_frame'}) & action_kinds
                and _crossing_ink_ids(clean_labels, box[0], box[2], box[1] if r == 'cut_head' else box[3])
                for r in unresolved):
                continue
            if any(a['kind'] not in {'head_complete', 'tail_complete', 'tail_complete_before_frame'} for a in review['actions']):
                continue
            if not _bbox_ok(new, width, height)[0] or not _stage8_validate_lane(new, clean, [], {'head_y': lo, 'tail_y': hi}, H)['ok']:
                continue
        joint = basis.get('joint') or {}
        title = joint.get('main_est') or (joint.get('trigger') or {}).get('title_band')
        if title and _bbox_ok(title, width, height)[0]:
            for a, b in ((new[1], box[1]), (box[3], new[3])):
                if a < b and min(new[2], title[2]) > max(new[0], title[0]) and min(b, title[3]) > max(a, title[1]):
                    break
            else:
                title = None
            if title is not None:
                continue
        if any(_crossing_ink_ids(clean_labels, new[0], new[2], y) for y in (new[1], new[3]) if 0 < y < height):
            continue
        # Completion cannot encroach on the opposite lane or a peer's vertical range
        # by more than one local glyph; larger disagreements remain for review.
        if (new[2] > pb[0] if side == 'left' else new[0] < pb[2]):
            continue
        if new[1] < min(box[1], pb[1] - H) or new[3] > max(box[3], pb[3] + H):
            continue
        # Preserve the incoming record for audit while clearing live rejection state.
        item['boundary_repair_audit'] = deepcopy({k: source.get(k) for k in (
            'pending_reasons', 'validation_status', 'validation_reason',
            'boundary_review', 'review_evidence', 'basis', 'text', 'conf') if k in source})
        item['pending_reasons'] = []
        item['validation_status'] = 'accepted'
        item['validation_reason'] = None
        if isinstance(item.get('boundary_review'), dict):
            item['boundary_review']['unresolved'] = []
        if isinstance(item.get('review_evidence'), dict):
            item['review_evidence']['unresolved'] = []
            item['review_evidence']['reason'] = None
        if isinstance((item.get('basis') or {}).get('boundary_review'), dict):
            item['basis']['boundary_review']['unresolved'] = []
        item['text'], item['conf'] = '', None
        for key in ('model', 'engine', 'crop', 'crop_path', 'crop_sha256'):
            if key in item:
                item[key] = None
        if 'low_confidence' in item:
            item['low_confidence'] = False
        peer_item = result[evidence.index(peer)]
        group = [min(new[0], pb[0]), min(new[1], pb[1]),
                 max(new[2], pb[2]), max(new[3], pb[3])]
        item['group_bbox'] = list(group)
        peer_item['group_bbox'] = list(group)
        item['bbox'] = new
        item['bbox_source'] = 'mixed_boundary_repaired'
        item['side_status'] = 'repaired'
        item['status_reason'] = 'boundary_verified_on_rule_separated_ink'
        item['original_bbox'] = list(box)
        item['repair_reason'] = 'boundary_verified_on_rule_separated_ink'
        review['separated_rule_pixels'] = int(rule_mask.sum())
        item['repair_evidence'] = review
    return result
