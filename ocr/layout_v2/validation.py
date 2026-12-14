"""Validation and homogeneous projection for native Layout V2 results."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import math

from .schema import REGION_TYPES

_TOL = 1e-5


def _fail(message):
    raise ValueError(message)


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        _fail("expected a finite number")
    return float(value)


def _matrix(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3 or any(
        not isinstance(row, (list, tuple)) or len(row) != 3 for row in value
    ):
        _fail("matrix must be 3 x 3")
    return [[_number(x) for x in row] for row in value]


def project(points, matrix):
    """Project 2D points using a 3 x 3 homogeneous matrix."""
    m = _matrix(matrix)
    if not isinstance(points, (list, tuple)):
        _fail("points must be a sequence")
    result = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            _fail("point must have two coordinates")
        x, y = map(_number, point)
        v = [row[0] * x + row[1] * y + row[2] for row in m]
        if not all(math.isfinite(n) for n in v) or abs(v[2]) < 1e-12:
            _fail("point projects to infinity")
        p = [v[0] / v[2], v[1] / v[2]]
        if not all(math.isfinite(n) for n in p):
            _fail("non-finite projection")
        result.append(p)
    return result


def _close(a, b):
    return math.isclose(a, b, rel_tol=1e-7, abs_tol=_TOL)


def _same(a, b):
    return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))


def _size(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        _fail("size must contain two numbers")
    size = [_number(v) for v in value]
    if min(size) <= 0:
        _fail("size must be positive")
    return size


def _box(value, size):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        _fail("box must contain four numbers")
    x1, y1, x2, y2 = map(_number, value)
    if x2 <= x1 or y2 <= y1 or x1 < -_TOL or y1 < -_TOL or x2 > size[0] + _TOL or y2 > size[1] + _TOL:
        _fail("box must have positive area within its coordinate space")
    return [x1, y1, x2, y2]


def _corners(box):
    x1, y1, x2, y2 = box
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _envelope(points):
    return [min(p[0] for p in points), min(p[1] for p in points),
            max(p[0] for p in points), max(p[1] for p in points)]


def _mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _id(value):
    if not isinstance(value, str) or not value:
        _fail("ID must be a nonempty string")
    return value


def _record(value):
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if not isinstance(value, dict):
        _fail("expected a record")
    return value


def _validate_layout(result):
    r = _record(result)
    size = _size([r.get("image_width"), r.get("image_height")])
    if any(isinstance(r.get(k), bool) or not isinstance(r.get(k), int) for k in ("image_width", "image_height")):
        _fail("image dimensions must be integers")
    halves, transforms, all_ids = {}, {}, set()
    for raw in r.get("halves", []):
        h = _record(raw)
        hid, tid = _id(h.get("half_page_id")), _id(h.get("transform_id"))
        if hid in all_ids or tid in all_ids or hid == tid:
            _fail("duplicate ID")
        all_ids.update((hid, tid))
        if not _same(_size(h.get("original_size")), size):
            _fail("half original size mismatch")
        _box(h.get("bbox"), size)
        ds = _size(h.get("deskew_size"))
        a, b, f, inv = (_matrix(h.get(k)) for k in ("original_to_half", "half_to_deskew", "forward", "inverse"))
        identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        for actual, expected in ((_mul(b, a), f), (_mul(f, inv), identity), (_mul(inv, f), identity)):
            if any(not _same(x, y) for x, y in zip(actual, expected)):
                _fail("inconsistent transform matrices")
        _number(h.get("angle", 0))
        halves[hid] = (tid, ds, f, inv)
        transforms[tid] = hid

    for collection in ("candidates", "regions"):
        records = {}
        for raw in r.get(collection, []):
            region = _record(raw)
            rid = _id(region.get("region_id"))
            if rid in all_ids:
                _fail("duplicate ID")
            all_ids.add(rid)
            if region.get("region_type") not in REGION_TYPES:
                _fail("invalid region type")
            records[rid] = region
            hid, tid = region.get("half_page_id"), region.get("transform_id")
            if (hid is None) != (tid is None) or (hid is not None and (hid not in halves or transforms.get(tid) != hid)):
                _fail("invalid half/transform reference")
            half = halves.get(hid)
            spaces = region.get("coordinate_space") or {}
            if not isinstance(spaces, dict) or any(v not in ("original", "deskew") for v in spaces.values()):
                _fail("invalid coordinate space")
            def space(field, default="original"):
                value = spaces.get(field, default)
                if value == "deskew" and half is None:
                    _fail("deskew space requires transform")
                return size if value == "original" else half[1]
            bbox = _box(region.get("bbox"), space("bbox"))
            for key in ("ink_bbox", "layout_bbox", "crop_bbox"):
                if region.get(key) is not None:
                    _box(region[key], space(key))
            db = region.get("deskew_bbox")
            quad = region.get("quad")
            if db is not None:
                if half is None:
                    _fail("deskew geometry requires transform")
                db = _box(db, half[1])
            if quad is not None:
                if half is None or db is None or spaces.get("bbox", "original") != "original" or spaces.get("quad", "original") != "original":
                    _fail("quad requires original geometry and deskew box")
                if not isinstance(quad, (list, tuple)) or len(quad) != 4:
                    _fail("quad must contain four points")
                q = project(quad, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
                if any(x < -_TOL or y < -_TOL or x > size[0] + _TOL or y > size[1] + _TOL for x, y in q):
                    _fail("quad outside original image")
                if not all(_same(p, e) for p, e in zip(project(q, half[2]), _corners(db))):
                    _fail("quad order or forward projection mismatch")
                if not all(_same(p, e) for p, e in zip(project(_corners(db), half[3]), q)) or not _same(_envelope(q), bbox):
                    _fail("inverse projection or bbox mismatch")
            elif db is not None:
                _fail("deskew box requires quad")

        for rid, region in records.items():
            typ = region["region_type"]
            parent, group = region.get("parent_region_id"), region.get("group_id")
            if parent is not None and parent not in records:
                _fail("dangling parent")
            seen, current = set(), rid
            while current is not None:
                if current in seen:
                    _fail("parent cycle")
                seen.add(current)
                current = records[current].get("parent_region_id")
                if current is not None and current not in records:
                    _fail("dangling parent")
            column = region.get("physical_column_id")
            if column is not None and (column not in records or records[column]["region_type"] != "column"):
                _fail("invalid column reference")
            if typ == "double":
                if group != rid or (parent is not None and records[parent]["region_type"] != "main"):
                    _fail("invalid double group")
            elif typ in ("right", "left"):
                if group not in records or parent != group or records[group]["region_type"] != "double":
                    _fail("invalid track group")
            elif group is not None:
                _fail("invalid group reference")
            for side in ("right", "left"):
                target = region.get(side + "_id")
                if target is not None and (typ != "double" or target not in records or records[target]["region_type"] != side or records[target].get("parent_region_id") != rid or records[target].get("group_id") != rid):
                    _fail("invalid track reference")
            if typ == "double" and region.get("right_id") is not None and region.get("left_id") is not None:
                right, left = records[region["right_id"]], records[region["left_id"]]
                if right.get("half_page_id") != left.get("half_page_id"):
                    _fail("tracks belong to different halves")
                rb, lb = right.get("deskew_bbox"), left.get("deskew_bbox")
                if rb is None or lb is None:
                    if right.get("coordinate_space", {}).get("bbox", "original") != left.get("coordinate_space", {}).get("bbox", "original"):
                        _fail("track coordinate spaces differ")
                    rb, lb = right["bbox"], left["bbox"]
                if rb[0] + rb[2] <= lb[0] + lb[2]:
                    _fail("left and right tracks swapped")
            if typ in ("right", "left") and records[group].get(typ + "_id") != rid:
                _fail("track is not referenced by its group")
        if collection == "regions":
            formal = records
    order = r.get("reading_order", [])
    if not isinstance(order, list) or any(not isinstance(x, str) or x not in formal for x in order) or len(set(order)) != len(order):
        _fail("invalid reading order")
    positions = {}
    for rid, region in formal.items():
        n = region.get("reading_order")
        if n is not None:
            if isinstance(n, bool) or not isinstance(n, int) or n < 0 or n in positions:
                _fail("invalid region reading order")
            positions[n] = rid
    if positions and [rid for _, rid in sorted(positions.items())] != [rid for rid in order if formal[rid].get("reading_order") is not None]:
        _fail("contradictory reading order")
    if any(rid not in order for rid in positions.values()):
        _fail("region reading order missing from page order")


def validate_layout(result):
    """Validate a LayoutResult or its JSON-compatible dictionary; raise ValueError."""
    try:
        _validate_layout(result)
    except (TypeError, KeyError, AttributeError, OverflowError, IndexError) as exc:
        raise ValueError("malformed layout result") from exc
