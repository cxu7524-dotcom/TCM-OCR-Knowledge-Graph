"""Assemble segmentation candidates from half-page evidence."""
from __future__ import annotations

from copy import deepcopy
import json
import math

import numpy as np

from .schema import Region, stable_id
from .validation import project

_KEYS = ('group_bbox', 'main_bbox', 'right_bbox', 'left_bbox')
_LINE_CLASSES = frozenset(('line', 'text_line', 'textline', 'row',
                           'line_main', 'line_note', 'line_note_tochu'))


def _box(value):
    return (isinstance(value, (list, tuple)) and len(value) == 4 and
            all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value) and
            value[0] < value[2] and value[1] < value[3])


def _int_box(value, width, height):
    if not _box(value):
        raise ValueError('invalid column box')
    result = [max(0, math.ceil(value[0])), max(0, math.ceil(value[1])),
              min(width, math.floor(value[2])), min(height, math.floor(value[3]))]
    if not _box(result):
        raise ValueError('empty integer column')
    return result


def _integer_box(value, column):
    if not _box(value) or any(type(v) is not int for v in value):
        raise ValueError('expected positive integer box')
    if not (column[0] <= value[0] < value[2] <= column[2] and
            column[1] <= value[1] < value[3] <= column[3]):
        raise ValueError('box outside column')
    return list(value)


def _quad(box, half):
    x0, y0, x1, y1 = box
    q = project([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], half.inverse)
    a, b, c, d = half.bbox
    if any(x < a - 1e-5 or x > c + 1e-5 or y < b - 1e-5 or y > d + 1e-5 for x, y in q):
        raise ValueError('box projects outside source half')
    return q, [min(p[0] for p in q), min(p[1] for p in q),
               max(p[0] for p in q), max(p[1] for p in q)]


def _union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _ink(mask, box):
    x0, y0, x1, y1 = box
    ys, xs = np.nonzero(mask[y0:y1, x0:x1])
    if not len(xs):
        return None
    return [int(xs.min()) + x0, int(ys.min()) + y0,
            int(xs.max()) + x0 + 1, int(ys.max()) + y0 + 1]


def segment_page(page_id, halves, columns, geometry, corrected_cache, protect=True):
    """Return new regions, crop index and compact diagnostics; inputs are untouched."""
    from . import ink, bands, lanes

    if geometry.get('mode') != 'deim':
        raise ValueError('segmentation requires deim geometry')
    if type(protect) is not bool:
        raise ValueError('protect must be bool')
    half_map = {h.half_page_id: h for h in halves}
    leaves = {leaf['half_page_id']: leaf for leaf in geometry.get('leaves', [])}
    if len(half_map) != len(halves) or len(leaves) != len(geometry.get('leaves', [])):
        raise ValueError('duplicate half')
    if len({c.region_id for c in columns}) != len(columns):
        raise ValueError('duplicate column ID')
    if any(c.region_type != 'column' or c.half_page_id not in half_map or c.half_page_id not in leaves or
           c.transform_id != half_map[c.half_page_id].transform_id for c in columns):
        raise ValueError('invalid column reference')
    segments, index = [], []
    diagnostics = {'leaves': []}
    for half in halves:
        hid = half.half_page_id
        if hid not in leaves or hid not in corrected_cache:
            raise ValueError(f'missing leaf or corrected image: {hid}')
        leaf, image = leaves[hid], corrected_cache[hid]
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f'invalid corrected image: {hid}')
        height, width = image.shape[:2]
        if [width, height] != list(half.deskew_size):
            raise ValueError(f'corrected image size mismatch: {hid}')
        cols = [c for c in columns if c.half_page_id == hid]
        boxes = []
        for col in cols:
            try:
                boxes.append(_int_box(col.deskew_bbox, width, height))
            except ValueError as exc:
                raise ValueError(f'column {col.region_id}: {exc}') from exc
        # Work on copies: implementations of the supplied functions cannot mutate inputs.
        mask, mask_ev = ink.build_mask(image.copy(), deepcopy(leaf.get('frame')),
                                       deepcopy(leaf.get('rules', [])), deepcopy(boxes))
        if (not isinstance(mask, np.ndarray) or mask.shape != (height, width) or
                mask.dtype != np.uint8 or np.any(mask > 1)):
            raise ValueError(f'invalid ink mask: {hid}')
        assigned_groups = [[] for _ in cols]
        assigned_detections = [[] for _ in cols]
        unassigned = {'groups': [], 'detections': []}
        def assign(item, box, target, kind, identifier):
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            hits = [i for i, b in enumerate(boxes) if b[0] <= cx < b[2] and b[1] <= cy < b[3]]
            if hits:
                # Overlapping columns resolve deterministically by nearest centre, then ID.
                i = min(hits, key=lambda j: (abs(cx - (boxes[j][0] + boxes[j][2]) / 2), cols[j].region_id))
                target[i].append(item)
            else:
                unassigned[kind].append(identifier)
        for n, group in enumerate(leaf.get('groups', [])):
            box = group.get('group_bbox')
            ident = group.get('group_id', group.get('input_index', n))
            if not _box(box):
                unassigned['groups'].append(ident)
                continue
            clean = {'group_id': ident}
            clean.update({k: list(group[k]) if _box(group.get(k)) else None for k in _KEYS})
            assign(clean, box, assigned_groups, 'groups', ident)
        for n, detection in enumerate(leaf.get('detections', [])):
            if detection.get('status') != 'kept':
                continue
            name = detection.get('class_name')
            if not isinstance(name, str) or name.lower() not in _LINE_CLASSES:
                continue
            ident = detection.get('detection_id', detection.get('input_index', n))
            box = detection.get('box')
            if not _box(box):
                unassigned['detections'].append(ident)
                continue
            assign({'box': list(box), 'class_name': name}, box, assigned_detections, 'detections', ident)
        leaf_diag = {'half_page_id': hid, 'ink': deepcopy(mask_ev), 'unassigned': unassigned, 'columns': []}
        diagnostics['leaves'].append(leaf_diag)
        for col, column, groups, detections in zip(cols, boxes, assigned_groups, assigned_detections):
            try:
                found = bands.classify_bands(mask.copy(), column[:], deepcopy(groups), deepcopy(detections))
                col_diag = {'physical_column_id': col.region_id, 'bands': []}
                leaf_diag['columns'].append(col_diag)
                for n, band in enumerate(found):
                    state, hint = band['state'], band['hint']
                    y0, y1 = band['y0'], band['y1']
                    if (state not in ('LARGE', 'SMALL', 'GAP') or hint not in ('dual', 'single_right', 'single_left', 'unknown') or
                            type(y0) is not int or type(y1) is not int or not column[1] <= y0 < y1 <= column[3] or
                            not isinstance(band['reasons'], list) or any(not isinstance(s, str) for s in band['reasons']) or
                            not isinstance(band['evidence'], dict) or (band['seed'] is not None and not isinstance(band['seed'], dict))):
                        raise ValueError('invalid band')
                    json.dumps(band, allow_nan=False)
                    seed_id = band['seed'].get('group_id') if band['seed'] is not None else None
                    base = {'state': state, 'hint': hint, 'seed_id': seed_id, 'seam': None,
                            'reasons': list(dict.fromkeys(band['reasons'])), 'band_evidence': deepcopy(band['evidence'])}
                    col_diag['bands'].append(deepcopy(base))
                    area = [column[0], y0, column[2], y1]
                    def make(typ, layout, ink_box, crop, extra=None, parent=None, group=None):
                        layout = _integer_box(layout, area)
                        ink_box = _integer_box(ink_box, area) if ink_box is not None else None
                        crop = _integer_box(crop, area) if crop is not None else None
                        q, bbox = _quad(layout, half)
                        iq, ib = _quad(ink_box, half) if ink_box else (None, None)
                        cq, cb = _quad(crop, half) if crop else (None, None)
                        rid = stable_id(page_id, hid, col.region_id, n, typ, layout)
                        ev = deepcopy(base)
                        ev.update(extra or {})
                        ev.update(deskew_ink_bbox=ink_box, deskew_crop_bbox=crop, ink_quad=iq, crop_quad=cq)
                        reg = Region(region_id=rid, region_type=typ, bbox=bbox, quad=q,
                            deskew_bbox=layout, ink_bbox=ib, layout_bbox=bbox[:], crop_bbox=cb,
                            coordinate_space={'bbox': 'original', 'layout_bbox': 'original', 'quad': 'original',
                                              'ink_bbox': 'original', 'crop_bbox': 'original', 'deskew_bbox': 'deskew'},
                            half_page_id=hid, transform_id=half.transform_id, physical_column_id=col.region_id,
                            parent_region_id=parent, group_id=group, evidence=ev, status='pending',
                            pending_reasons=list(ev['reasons']))
                        segments.append(reg)
                        if crop is not None and typ not in ('double', 'blank'):
                            index.append({'region_id': rid, 'half_page_id': hid, 'region_type': typ,
                                          'deskew_crop_bbox': crop, 'crop_quad': cq, 'transform_id': half.transform_id})
                        return reg
                    if state == 'GAP':
                        make('blank', area, None, None)
                    elif state == 'LARGE':
                        ib = _ink(mask, area)
                        if ib is None:
                            base['reasons'] = list(dict.fromkeys(base['reasons'] + ['no_ink']))
                            make('unknown', area, None, None)
                        else:
                            make('main', area, ib, area)
                    else:
                        split = lanes.split_small(mask.copy(), column[:], deepcopy(band), protect)
                        base['seam'] = deepcopy(split['seam'])
                        base['reasons'] = list(dict.fromkeys(base['reasons'] + split['reasons']))
                        base['lane_evidence'] = deepcopy(split['evidence'])
                        col_diag['bands'][-1] = deepcopy(base)
                        tracks = split['tracks']
                        available = {side: tracks.get(side) for side in ('right', 'left') if tracks.get(side) is not None}
                        for track in available.values():
                            for key in ('ink', 'layout', 'crop'):
                                _integer_box(track[key], area)
                        if hint == 'dual' and len(available) == 2:
                            right, left = available['right'], available['left']
                            group = make('double', _union([right['layout'], left['layout']]),
                                         _union([right['ink'], left['ink']]), _union([right['crop'], left['crop']]))
                            group.group_id = group.region_id
                            for side in ('right', 'left'):
                                track = available[side]
                                child = make(side, track['layout'], track['ink'], track['crop'],
                                             {'reasons': list(dict.fromkeys(base['reasons'] + list(track['reasons']))),
                                              'track_evidence': deepcopy(track.get('evidence', {}))}, group.region_id, group.region_id)
                                setattr(group, side + '_id', child.region_id)
                        elif hint in ('single_right', 'single_left') and hint[7:] in available:
                            track = available[hint[7:]]
                            make(hint, track['layout'], track['ink'], track['crop'],
                                 {'reasons': list(dict.fromkeys(base['reasons'] + list(track['reasons']))),
                                  'track_evidence': deepcopy(track.get('evidence', {}))})
                        else:
                            base['reasons'] = list(dict.fromkeys(base['reasons'] + ['uncertain_tracks']))
                            ib = _ink(mask, area)
                            make('unknown', area, ib, area if ib else None)
            except Exception as exc:
                raise ValueError(f'column {col.region_id}: {exc}') from exc
    json.dumps([diagnostics, index, [r.to_dict() for r in segments]], allow_nan=False)
    return segments, index, diagnostics
