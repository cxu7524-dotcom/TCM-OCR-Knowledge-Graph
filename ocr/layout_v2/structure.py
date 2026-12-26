"""Deterministic vertical-book traversal, independent of text and recognition."""
from collections import Counter, defaultdict


def _horizontal(box, ident):
    return (-(box[0] + box[2]), box[1], ident)


def _column_key(column):
    if column.deskew_bbox is not None:
        return _horizontal(column.deskew_bbox, column.region_id)
    evidence = column.evidence
    if 'column_to_deskew_translation' in evidence:
        x, y = evidence['column_to_deskew_translation']
        return _horizontal([x, y, x + evidence['W'], y + evidence['H']], column.region_id)
    return _horizontal(column.bbox, column.region_id)


def _vertical(region):
    box = region.deskew_bbox or region.bbox
    start, end = region.evidence.get('column_y', (box[1], box[3]))
    return start, end, region.region_id


def _pending(region, reason):
    if reason not in region.pending_reasons:
        region.pending_reasons = [*region.pending_reasons, reason]


def track_state(region):
    if region.right_id and region.left_id:
        return 'complete'
    if region.right_id:
        return 'missing_left'
    return 'missing_right' if region.left_id else 'missing_both'


def reading_plan(result):
    """Yield (region, disposition). Incomplete groups are explicit review stops."""
    index = {r.region_id: r for r in result.regions}
    crops = {e['region_id'] for e in result.crop_index}
    for key in result.reading_order:
        region = index[key]
        if region.region_type == 'double':
            state = track_state(region)
            if state != 'complete':
                yield region, state
        elif region.region_type == 'single_unknown':
            yield region, 'direction_unknown'
        elif key not in crops:
            yield region, 'missing_crop'
        elif region.region_type in ('right', 'left') and track_state(index[region.group_id]) != 'complete':
            yield region, 'incomplete_group'
        else:
            yield region, 'review' if region.pending_reasons else 'ready'


def iter_reading_leaves(result):
    """Only actual crop leaves. No DOUBLE fallback, even for a missing track."""
    for region, state in reading_plan(result):
        if state in ('ready', 'review'):
            yield region


def build_structure(result):
    """Promote a single set of candidates. Never duplicate a region ID."""
    if result.regions or result.reading_order:
        raise ValueError('structure already populated')
    index = {r.region_id: r for r in result.candidates}
    if len(index) != len(result.candidates):
        raise ValueError('duplicate candidate')
    columns, bodies = defaultdict(list), defaultdict(list)
    for r in index.values():
        if r.region_type == 'column':
            columns[r.half_page_id].append(r)
        elif r.region_type not in ('right', 'left'):
            col = index.get(r.physical_column_id)
            if col is None or col.region_type != 'column' or col.half_page_id != r.half_page_id:
                r.physical_column_id = None
                _pending(r, 'unassigned_physical_column')
            bodies[r.physical_column_id].append(r)
    formal, order = [], []

    def emit(r):
        r.reading_order = len(order)
        order.append(r.region_id)
        formal.append(r)

    def visit(rows, previous, assigned):
        main = None
        for r in sorted(rows, key=_vertical):
            if r.region_type == 'main':
                r.parent_region_id = None
                main = r.region_id
            else:
                r.parent_region_id = main if assigned else None
                if assigned and main is None:
                    _pending(r, 'leading_small_without_same_column_main')
                    if previous is not None:
                        r.evidence['previous_column_main_candidate'] = previous
            emit(r)
            if r.region_type != 'double':
                continue
            if track_state(r) != 'complete':
                _pending(r, 'missing_reliable_track')
            for side in ('right', 'left'):
                cid = getattr(r, side + '_id')
                if cid is None:
                    continue
                child = index.get(cid)
                if (not child or child.region_type != side or child.parent_region_id != r.region_id
                        or child.group_id != r.region_id or child.half_page_id != r.half_page_id
                        or child.physical_column_id != r.physical_column_id):
                    raise ValueError('inconsistent double track')
                emit(child)
        return main

    for half in sorted(result.halves, key=lambda h: _horizontal(h.bbox, h.half_page_id)):
        previous = None
        for col in sorted(columns[half.half_page_id], key=_column_key):
            formal.append(col)
            col.reading_order = None
            previous = visit(bodies[col.region_id], previous, True)
    visit(bodies[None], None, False)
    if len(formal) != len(index) or len({r.region_id for r in formal}) != len(index):
        raise ValueError('unreachable or repeated node')
    result.regions, result.reading_order, result.candidates = formal, order, []
    stats = {
        'doubles': dict(Counter(track_state(r) for r in formal if r.region_type == 'double')),
        'plan': dict(Counter(state for _, state in reading_plan(result))),
        'review_nodes': sum(bool(r.pending_reasons) for r in formal),
        'guard_rejected': sum(bool(r.evidence.get('guard_rejected')) for r in formal),
    }
    result.audit['structure'] = stats
    result.status = 'partial' if (result.issues or not order or stats['guard_rejected']
                                  or set(stats['plan']) - {'review', 'ready'}) else 'completed'
    return {'status': result.status}
