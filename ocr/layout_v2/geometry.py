"""Assemble half-page geometry from supplied evidence without running inference."""
from __future__ import annotations

from copy import deepcopy
import json
import math

from . import columns, deskew, frames, rules
from .schema import Region, stable_id
from .validation import project

_MODES = {'half', 'deskew', 'rules', 'scale', 'deim'}
_GROUP_BOXES = ('group_bbox', 'main_bbox', 'right_bbox', 'left_bbox')


def _corners(box):
    a, b, c, d = box
    return [[a, b], [c, b], [c, d], [a, d]]


def _envelope(points):
    return [min(p[0] for p in points), min(p[1] for p in points),
            max(p[0] for p in points), max(p[1] for p in points)]


def _valid_box(box):
    return (isinstance(box, (list, tuple)) and len(box) == 4 and
            all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box) and
            box[2] > box[0] and box[3] > box[1])


def _project_box(box, leaf, matrix):
    if not _valid_box(box):
        return None
    a, b, c, d = leaf
    clipped = [max(box[0], a), max(box[1], b), min(box[2], c), min(box[3], d)]
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        return None
    quad = project(_corners(clipped), matrix)
    return {'box': _envelope(quad), 'quad': quad, 'clipped_original_box': clipped}


def _safe_box(box, half):
    """Shrink the whole rectangle around an interior point of its valid intersection."""
    if not _valid_box(box):
        return None
    # Clip its polygon by the four affine inverse-image half-plane constraints.
    poly = _corners(box)
    inv = half.inverse
    if any(abs(inv[2][i] - v) > 1e-10 for i, v in enumerate((0, 0, 1))):
        raise ValueError('deskew inverse must be affine')
    x0, y0, x1, y1 = half.bbox
    constraints = [(inv[0][0], inv[0][1], inv[0][2]-x0),
                   (-inv[0][0], -inv[0][1], x1-inv[0][2]),
                   (inv[1][0], inv[1][1], inv[1][2]-y0),
                   (-inv[1][0], -inv[1][1], y1-inv[1][2])]
    for a, b, c in constraints:
        clipped = []
        for p, q in zip(poly, poly[1:] + poly[:1]):
            fp, fq = a*p[0]+b*p[1]+c, a*q[0]+b*q[1]+c
            if fp >= 0:
                clipped.append(p)
            if (fp < 0 <= fq) or (fq < 0 <= fp):
                t = fp / (fp-fq)
                clipped.append([p[0]+t*(q[0]-p[0]), p[1]+t*(q[1]-p[1])])
        poly = clipped
        if not poly:
            return None
    pivot = [sum(p[i] for p in poly)/len(poly) for i in (0, 1)]
    factor = 1.0
    for p in _corners(box):
        for a, b, c in constraints:
            start = a*pivot[0]+b*pivot[1]+c
            end = a*p[0]+b*p[1]+c
            if end < 0:
                factor = min(factor, max(0., start/(start-end)))
    if factor < 1:
        factor *= (1-1e-10)
    result = [pivot[0]+factor*(box[0]-pivot[0]), pivot[1]+factor*(box[1]-pivot[1]),
              pivot[0]+factor*(box[2]-pivot[0]), pivot[1]+factor*(box[3]-pivot[1])]
    if not _valid_box(result):
        return None
    return result, factor


def build_geometry(image, page_id, detections, stage8, mode='deim', *, corrected_cache=None,
                   work_image=None, located=None):
    """Return geometry; optionally retain corrected images in an empty dict."""
    if corrected_cache is not None:
        if type(corrected_cache) is not dict:
            raise TypeError('corrected_cache must be a dict')
        if corrected_cache:
            raise ValueError('corrected_cache must be empty')
    corrected_images = {} if corrected_cache is not None else None
    if mode not in _MODES:
        raise ValueError('unknown mode')
    detections = detections or []
    records = (stage8 or {}).get('records', [])
    # Each invalid candidate is counted once for the page, not once per leaf.
    geometry = {'mode': mode, 'degenerate_detections': sum(
        not _valid_box(d.get('box')) for d in detections), 'leaves': []}
    halves, regions = [], []
    leaves = frames.locate_frames(image) if located is None else located
    work_args = {'work_image': work_image} if work_image is not None else {}
    for leaf in leaves:
        kept_original = [d for d in detections if d.get('status') == 'kept' and
                         _project_box(d.get('box'), leaf['bbox'], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])]
        half, corrected, ev = deskew.deskew_half(
            image, leaf, kept_original if mode == 'deim' else [], page_id,
            enabled=mode != 'half', **work_args)
        if corrected_images is not None:
            corrected_images[half.half_page_id] = corrected
        halves.append(half)
        projected = []
        for index, detection in enumerate(detections):
            p = _project_box(detection.get('box'), leaf['bbox'], half.forward)
            if p is not None:
                item = {key: detection[key] for key in
                        ('detection_id', 'status', 'class_id', 'class_name', 'class', 'cls',
                         'category_id', 'category', 'label', 'score', 'confidence') if key in detection}
                item.update(input_index=index, box=p['box'], quad=p['quad'],
                            clipped_original_box=p['clipped_original_box'])
                projected.append(item)
        groups = []
        for index, record in enumerate(records):
            item = {'original': deepcopy(record), 'input_index': index}
            if 'group_id' in record:
                item['group_id'] = record['group_id']
            quads, clipped = {}, {}
            for key in _GROUP_BOXES:
                p = _project_box(record.get(key), leaf['bbox'], half.forward)
                item[key] = p['box'] if p else None
                quads[key] = p['quad'] if p else None
                clipped[key] = p['clipped_original_box'] if p else None
            if any(item[key] is not None for key in _GROUP_BOXES):
                item['quads'], item['clipped_original_boxes'] = quads, clipped
                groups.append(item)
        frame = ev.get('frame')
        found_rules = rules.find_rules(corrected, frame) if mode in {'rules', 'scale', 'deim'} and frame is not None else []
        if frame is None:
            result = {'columns': [], 'evidence': {'mode': mode, 'reason': 'no_frame'}}
        else:
            result = columns.recover_columns(corrected, frame, found_rules,
                [d for d in projected if d.get('status') == 'kept'] if mode == 'deim' else [],
                groups if mode in {'scale', 'deim'} else [], mode, side=leaf['side'])
        dropped = 0
        for index, col in enumerate(result['columns']):
            safe = _safe_box(col['bbox'], half)
            if safe is None:
                dropped += 1
                continue
            box, factor = safe
            quad = project(_corners(box), half.inverse)
            bbox = _envelope(quad)
            evidence = deepcopy(col.get('evidence', {}))
            seam = col.get('seam')
            if factor < 1 and isinstance(seam, (int, float)) and not isinstance(seam, bool):
                seam = box[0] + factor * (seam - col['bbox'][0])
            evidence.update(center=(box[0] + box[2]) / 2, width=box[2] - box[0], seam=seam)
            if factor < 1:
                evidence['geometry_shrink'] = {'original_deskew_bbox': list(col['bbox']),
                                               'factor': factor, 'reason': 'outside_leaf'}
            regions.append(Region(
                region_id=stable_id(page_id, half.half_page_id, 'column', index, box),
                region_type='column', bbox=bbox, quad=quad, deskew_bbox=box,
                layout_bbox=bbox[:], coordinate_space={'bbox': 'original', 'layout_bbox': 'original',
                                                       'quad': 'original', 'deskew_bbox': 'deskew'},
                half_page_id=half.half_page_id, transform_id=half.transform_id,
                evidence=evidence, status='pending', pending_reasons=list(col.get('uncertainty') or [])))
        model_evidence = deepcopy(result['evidence'])
        if dropped:
            model_evidence['out_of_domain_columns'] = dropped
        geometry['leaves'].append({'side': leaf['side'], 'half_page_id': half.half_page_id,
            'frame': deepcopy(frame), 'frame_evidence': deepcopy(leaf.get('evidence', {})),
            'deskew': deepcopy(ev), 'rules': deepcopy(found_rules), 'detections': projected,
            'groups': groups, 'evidence': model_evidence})
    json.dumps(geometry, allow_nan=False)
    if corrected_cache is not None:
        corrected_cache.update(corrected_images)
    return halves, regions, geometry
