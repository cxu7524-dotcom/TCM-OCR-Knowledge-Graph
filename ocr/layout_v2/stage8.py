"""In-memory Stage 8 geometry, without OCR or frozen page data."""
from __future__ import annotations

import math
from types import SimpleNamespace

import cv2
import numpy as np

from ocr.vertical import split_columns, split_spread
from ocr import stage8_core
from dual_track_search import DEFAULT_CONFIG, plan_page
from dual_track_track import page_ink, rule_segments_for_region
from dual_track_fix.detect import detect
from dual_track_fix.settings import detect_options, effective_options


def _native(value):
    """Convert numerical results to strict JSON values; reject non-finite values."""
    if isinstance(value, np.ndarray):
        return _native(value.tolist())
    if isinstance(value, np.generic):
        return _native(value.item())
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('non-finite result')
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError('non-JSON result: ' + type(value).__name__)


def detect_stage8_geometry(image, page_id, config=None):
    """Detect geometry on a uint8 BGR page. Config contains Stage 8 overrides.

    Coordinates are page-relative half-open boxes. Failed pages or groups are
    reported explicitly; records retain the shared Stage 8 boundary review.
    """
    out = {'page_id': page_id, 'status': 'failed', 'records': [],
           'all_proposals': [], 'regions': [], 'halves': [], 'rule_lines': [],
           'audit': [], 'page_scale': {}, 'effective': None, 'slot_audit': [],
           'errors': []}
    step = 'input'
    try:
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim != 3 or image.shape[2] != 3
                or not image.shape[0] or not image.shape[1]):
            raise ValueError('image must be a nonempty uint8 BGR array')
        if not isinstance(page_id, str):
            raise TypeError('page_id must be a string')
        if not page_id.strip():
            raise ValueError('page_id must not be empty')
        if config is not None and not isinstance(config, dict):
            raise TypeError('config must be a dict or None')
        overrides = dict(config or {})
        overrides.setdefault('detector', 'stage8')
        step = 'settings'
        eff = effective_options(overrides, ocr_cfg=SimpleNamespace())
        if eff['detector'] not in ('stage8', 'stage8-v1', 'slot'):
            raise ValueError('detector must select Stage 8')
        out['effective'] = eff
        step = 'layout'
        h, w = image.shape[:2]
        halves = split_spread(image)
        cols = []
        for x0, x1 in halves:
            for col in split_columns(image[:, x0:x1]):
                a, b, c, d = col['bbox']
                cols.append({'bbox': [a + x0, b, c + x0, d],
                             'half': [x0, x1], 'wide_split': bool(col.get('wide_split'))})
        out['halves'] = halves
        out['columns'] = cols
        step = 'plan'
        ink = page_ink(image, {})
        plan = plan_page(page_id, '', ink * 255, (w, h), halves, cols,
                         DEFAULT_CONFIG, None, None).to_dict()
        plan.pop('timing_s', None)
        out['plan'] = plan
        out['page_scale'] = plan['page_scale']
        out['rule_lines'] = plan['rule_lines']
        out['halves'] = plan['halves']
        out['regions'] = plan['regions']
        step = 'detect'
        H = float((plan['page_scale'] or {}).get('H') or 20)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        d8 = detect(image, page_id, H, options=detect_options(eff), gray=gray)
        out['all_proposals'] = d8.get('all_proposals', d8['groups'])
        out['slot_audit'] = d8.get('slot_audit', [])
        out['dropped_duplicates'] = d8.get('dropped_duplicates', [])
        out['joint_candidates'] = d8.get('joint_candidates', [])
        out['typography'] = d8.get('typography')
        out['regions'] = list(d8['regions']) + list(plan['regions'])
        components = stage8_core._stage8_ink_components(ink)
        groups = stage8_core.select_stage8_groups(
            d8, ink, components, H, gray, plan['page_scale'], out['audit'])
        by_region = {r.get('region_id'): r for r in out['regions']}
        by_top = sorted(groups, key=lambda g: g['group_bbox'][1])
        step = 'review'
        for g in by_top:
            reg = by_region.get(g['region_id'])
            if reg is None:
                out['errors'].append({'group_id': g['group_id'], 'reason': 'region_missing'})
                continue
            try:
                segments = rule_segments_for_region(plan['rule_lines'], reg['bbox'])
                nb = stage8_core._neighbor_bounds(g, groups, reg['bbox'])
                rules = [(x1, y1, x2, y2) for x1, x2, y1, y2 in segments]
                following = [other for other in by_top
                             if other['group_bbox'][1] > g['group_bbox'][1]]
                rec = stage8_core._stage8_record(g, reg['bbox'], ink, rules, nb,
                                                  components, following)
                rec.update(neighbor_bounds=nb, region_bbox=list(reg['bbox']),
                           scale_used=g.get('scale_used'), confirmed_span=g.get('confirmed_span'),
                           main_bbox=g.get('main_bbox'), seam_x=(g.get('evidence') or {}).get('valley_x'),
                           group_bbox=rec['after']['group_bbox'],
                           right_bbox=rec['after']['right_bbox'], left_bbox=rec['after']['left_bbox'],
                           pending=bool(g.get('pending') or rec.get('pending_reasons')), detection=g)
                out['records'].append(rec)
            except Exception as exc:
                out['errors'].append({'group_id': g.get('group_id'), 'region_id': g.get('region_id'),
                                      'reason': type(exc).__name__, 'detail': str(exc)})
        out['status'] = 'partial' if out['errors'] else 'completed'
        return _native(out)
    except Exception as exc:
        out['status'] = 'failed'
        out['errors'].append({'stage': step, 'reason': type(exc).__name__, 'detail': str(exc)})
        try:
            return _native(out)
        except (TypeError, ValueError):
            return {'page_id': page_id if isinstance(page_id, str) else None,
                    'status': 'failed', 'records': [], 'all_proposals': [], 'regions': [],
                    'halves': [], 'rule_lines': [], 'audit': [], 'page_scale': {},
                    'effective': None, 'slot_audit': [],
                    'errors': [{'stage': step, 'reason': type(exc).__name__, 'detail': str(exc)}]}

