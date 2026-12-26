"""Independent, conservative half-page deskew in original-image coordinates.

Angles are OpenCV rotation angles in degrees; a positive applied angle rotates
image content counter-clockwise. Bounds describe pixel edges and are half-open.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .schema import HalfPage, stable_id


def _summary(values, tolerance=0.65):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"angle": None, "count": 0, "spread": None}
    # Densest deterministic cluster resists unrelated strokes and components.
    ordered = np.sort(values)
    counts = (np.searchsorted(ordered, values + tolerance, side="right") -
              np.searchsorted(ordered, values - tolerance, side="left"))
    cluster = values[np.abs(values - values[int(np.argmax(counts))]) <= tolerance]
    median = float(np.median(cluster))
    return {"angle": median, "count": int(len(cluster)),
            "spread": float(np.median(np.abs(cluster - median)))}


def _lines(ink, bounds, *, outline=False):
    h, w = ink.shape
    length = max(25, int(min(h, w) * .22))
    # Remove small text components before Hough; short kernels retain tilted rules.
    kernel = max(9, round(.08 * length)) if outline else max(3, min(9, length // 4))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((kernel, 1), np.uint8))
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, kernel), np.uint8))
    line_ink = cv2.bitwise_or(vertical, horizontal)
    if outline:
        # 宽版框、装订阴影的内部像素会反复向同一条直线投票。只用轮廓提议直线，
        # 下方仍用未腐蚀的墨迹重新拟合方向，绝不修改高清裁片。
        line_ink = cv2.subtract(line_ink, cv2.erode(line_ink, np.ones((3, 3), np.uint8)))
    lines = cv2.HoughLinesP(line_ink, 1, np.pi / 1440, threshold=max(20, length // 2),
                            minLineLength=length, maxLineGap=max(3, length // 12))
    found = {"vertical": [], "horizontal": []}
    if lines is None:
        return {k: _summary([]) for k in found}
    x0, y0, x1, y1 = bounds
    for xa, ya, xb, yb in lines.reshape(-1, 4):
        dx, dy = int(xb)-int(xa), int(yb)-int(ya)
        if abs(dy) >= max(length, .45*h) and abs(dx) <= .09 * abs(dy):
            # A positive dx/dy requires a negative OpenCV rotation to become vertical.
            angle = -math.degrees(math.atan2(dx * (1 if dy >= 0 else -1), abs(dy)))
            ys, xs = np.nonzero(ink[max(0, min(ya, yb)):min(h, max(ya, yb)+1), max(0, min(xa, xb)-4):min(w, max(xa, xb)+5)])
            ys = ys + max(0, min(ya, yb))
            xs = xs + max(0, min(xa, xb)-4)
            keep = np.abs(xs - (xa + (ys-ya)*dx/dy)) <= 3
            if np.count_nonzero(keep) >= 20:
                angle = -math.degrees(math.atan(float(np.polyfit(ys[keep], xs[keep], 1)[0])))
            mid = ((xa + xb) / 2, (ya + yb) / 2)
            if x0 <= mid[0] <= x1 and y0 <= mid[1] <= y1:
                found["vertical"].append((mid[0], angle, abs(dy)))
        elif abs(dx) >= max(length, .45*w) and abs(dy) <= .09 * abs(dx):
            angle = math.degrees(math.atan2(dy * (1 if dx >= 0 else -1), abs(dx)))
            ys, xs = np.nonzero(ink[max(0, min(ya, yb)-4):min(h, max(ya, yb)+5), max(0, min(xa, xb)):min(w, max(xa, xb)+1)])
            ys = ys + max(0, min(ya, yb)-4)
            xs = xs + max(0, min(xa, xb))
            keep = np.abs(ys - (ya + (xs-xa)*dy/dx)) <= 3
            if np.count_nonzero(keep) >= 20:
                angle = math.degrees(math.atan(float(np.polyfit(xs[keep], ys[keep], 1)[0])))
            mid = ((xa + xb) / 2, (ya + yb) / 2)
            if x0 <= mid[0] <= x1 and y0 <= mid[1] <= y1:
                found["horizontal"].append((mid[1], angle, abs(dx)))
    # Hough emits repeated edges/segments of the same physical rule.
    result = {}
    for kind, entries in found.items():
        groups = []
        for pos, angle, span in sorted(entries):
            if groups and pos - groups[-1][-1][0] <= 4:
                groups[-1].append((pos, angle, span))
            else:
                groups.append([(pos, angle, span)])
        result[kind] = _summary([max(g, key=lambda v: v[2])[1] for g in groups])
    return result


def _boxes(detections, x0, y0, w, h):
    boxes = []
    seen = set()
    for det in detections:
        if str(det.get("status", "")).lower() in {"rejected", "removed", "invalid", "discarded"}:
            continue
        try:
            a, b, c, d = map(float, det["box"])
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (a, b, c, d)) or c <= a or d <= b:
            continue
        a, c = max(0., a-x0), min(float(w), c-x0)
        b, d = max(0., b-y0), min(float(h), d-y0)
        box = (a, b, c, d)
        if c-a >= 8 and d-b >= 20 and box not in seen:
            boxes.append(box)
            seen.add(box)
    return boxes


def _components(ink, boxes):
    _, _, stats, centers = cv2.connectedComponentsWithStats(ink, 8)
    stats, centers = stats[1:], centers[1:]
    order = np.argsort(centers[:, 0], kind="stable")
    stats, centers = stats[order], centers[order]
    xs = centers[:, 0]
    estimates = []
    for a, b, c, d in boxes:
        lo, hi = np.searchsorted(xs, [a, c])
        local_stats, local_centers = stats[lo:hi], centers[lo:hi]
        mask = ((local_centers[:, 1] >= b) & (local_centers[:, 1] < d) &
                (local_stats[:, 4] >= 4) & (local_stats[:, 2] >= 2) &
                (local_stats[:, 2] <= .8*(c-a)) & (local_stats[:, 3] >= 2) &
                (local_stats[:, 3] <= .25*(d-b)))
        points = local_centers[mask]
        if len(points) > 100:
            continue  # Dense or noisy neighborhoods do not provide reliable pairs.
        slopes = []
        for i, (x, y) in enumerate(points):
            for xx, yy in points[i+1:]:
                dy = yy-y
                if abs(dy) >= max(20, .2*(d-b)) and abs(xx-x) <= .09*abs(dy):
                    slopes.append(-math.degrees(math.atan((xx-x)/dy)))
        s = _summary(slopes)
        if s['count'] >= 3 and s['spread'] <= .4:
            estimates.append(s['angle'])
    return _summary(estimates)


def _projection(ink, boxes):
    # Each fixed detection-center neighborhood is split into bands; compare the
    # horizontal ink profiles by translations only, never by rotating the image.
    h, w = ink.shape
    estimates = []
    for a, b, c, d in boxes:
        cx = (a+c)/2
        radius = max(8, (c-a)*.6)
        left, right = max(0, int(cx-radius)), min(w, int(math.ceil(cx+radius)))
        top, bottom = max(0, int(b)), min(h, int(math.ceil(d)))
        if bottom-top < 80 or right-left < 16:
            continue
        crop = ink[top:bottom, left:right] > 0
        bands = np.array_split(crop, 4)
        profiles = [band.mean(axis=0).astype(float) for band in bands]
        shifts = []
        maxshift = min(int((bottom-top)*.09), len(profiles[0]) -
                       max(2, math.ceil(.65 * len(profiles[0]))))
        p, q = profiles[0], profiles[-1]
        if np.std(p) < .015 or np.std(q) < .015:
            continue
        for shift in range(-maxshift, maxshift+1):
            if shift >= 0:
                u, v = p[:len(p)-shift], q[shift:]
            else:
                u, v = p[-shift:], q[:len(q)+shift]
            if len(u) < .65*len(p) or np.std(u) < .01 or np.std(v) < .01:
                score = -1.
            else:
                score = float(np.corrcoef(u, v)[0, 1])
            shifts.append((score, shift))
        score, shift = max(shifts, key=lambda t: (t[0], -abs(t[1])))
        if score >= .65:
            estimates.append(-math.degrees(math.atan(shift / (.75*(bottom-top)))))
    return _summary(estimates, .8)


def _work_lines(work, size, box, bounds, threshold):
    """工作图估方向，角度回到原图的坐标系，再由高清半叶构造仿射矩阵。"""
    width, height = size
    sx, sy = work.shape[1] / width, work.shape[0] / height
    x, y, r, b = box
    l, t = round(x * sx), round(y * sy)
    crop = work[t:round(b * sy), l:round(r * sx)]
    ink = (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) < threshold).astype(np.uint8) * 255
    x0, y0, x1, y1 = bounds
    window = ((x0+x)*sx-l, (y0+y)*sy-t, (x1+x)*sx-l, (y1+y)*sy-t)
    lines = _lines(ink, window, outline=True)
    for kind, ratio in (('vertical', sy/sx), ('horizontal', sx/sy)):
        value = lines[kind]
        if value['count']:
            value['angle'] = math.degrees(math.atan(math.tan(math.radians(value['angle'])) * ratio))
    return lines


def deskew_half(image, leaf, detections, page_id, enabled=True, *, work_image=None):
    """Return (HalfPage, BGR crop, evidence). No OCR or model dependencies."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError('image must be a uint8 BGR array')
    height, width = image.shape[:2]
    box = leaf['bbox']
    if len(box) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in box):
        raise ValueError('leaf bbox must contain integer half-open bounds')
    x0, y0, x1, y1 = map(int, box)
    if not (0 <= x0 < x1 <= width and y0 == 0 and y1 == height):
        raise ValueError('leaf bbox must span image height and lie within image')
    crop = image[y0:y1, x0:x1].copy()
    h, w = crop.shape[:2]
    frame = leaf.get('frame')
    if frame is not None:
        if len(frame) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in frame):
            raise ValueError('frame must contain integer half-open bounds')
        fx0, fy0, fx1, fy1 = map(int, frame)
        if not (x0 <= fx0 < fx1 <= x1 and y0 <= fy0 < fy1 <= y1):
            raise ValueError('frame must lie within leaf')
        bounds = (fx0-x0, fy0-y0, fx1-x0, fy1-y0)
    else:
        bounds = (0, 0, w, h)
    evidence = {'enabled': bool(enabled), 'frame': None, 'measurements': {}, 'reason': None}
    angle = 0.
    if not enabled:
        evidence['reason'] = 'disabled'
    else:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        threshold = min(220, int(np.percentile(gray, 90)) - 20)
        ink = (gray < threshold).astype(np.uint8) * 255
        if np.count_nonzero(ink) < max(20, .0001*w*h):
            evidence['reason'] = 'blank'
        else:
            line = (_lines(ink, bounds) if work_image is None else
                    _work_lines(work_image, (width, height), box, bounds, threshold))
            boxes = _boxes(detections, x0, y0, w, h)
            measurements = {'vertical_rules': line['vertical'], 'horizontal_rules': line['horizontal'],
                            'component_centers': _components(ink, boxes),
                            'band_projection': _projection(ink, boxes), 'detection_count': len(boxes)}
            evidence['measurements'] = measurements
            valid = [measurements[k] for k in ('vertical_rules', 'horizontal_rules', 'component_centers', 'band_projection')
                     if measurements[k]['count'] >= 2 and measurements[k]['spread'] <= .45]
            rules_valid = any(measurements[k]['count'] >= 2 and measurements[k]['spread'] <= .45
                              for k in ('vertical_rules', 'horizontal_rules'))
            if not valid or (not rules_valid and len(valid) < 2):
                evidence['reason'] = 'low_evidence'
            elif len(valid) > 1 and max(v['angle'] for v in valid)-min(v['angle'] for v in valid) > .9:
                evidence['reason'] = 'direction_conflict'
            else:
                estimate = float(np.median([v['angle'] for v in valid]))
                evidence['estimated_angle'] = estimate
                if abs(estimate) < .2:
                    evidence['reason'] = 'small_angle'
                elif abs(estimate) > 4:
                    evidence['reason'] = 'angle_out_of_range'
                else:
                    angle = estimate
                    evidence['reason'] = 'corrected'
    a = np.array([[1., 0., -x0], [0., 1., -y0], [0., 0., 1.]])
    transform = np.eye(3)
    padding = [0., 0., 0., 0.]
    if angle:
        transform[:2] = cv2.getRotationMatrix2D((0, 0), angle, 1.)
        corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], dtype=float) @ transform.T
        lo = np.floor(corners[:, :2].min(axis=0))
        hi = np.ceil(corners[:, :2].max(axis=0))
        transform[:2, 2] -= lo
        out_w, out_h = map(int, hi-lo)
        padding = [float(-lo[0]), float(-lo[1]), float(hi[0]-w), float(hi[1]-h)]
        crop = cv2.warpAffine(crop, transform[:2], (out_w, out_h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    forward = transform @ a
    inverse = np.linalg.inv(forward)
    if frame is not None:
        pts = np.array([[fx0, fy0, 1], [fx1, fy0, 1], [fx1, fy1, 1], [fx0, fy1, 1]]) @ forward.T
        evidence['frame'] = [float(pts[:, 0].min()), float(pts[:, 1].min()),
                             float(pts[:, 0].max()), float(pts[:, 1].max())]
    hid = stable_id('half', page_id, leaf['side'], list(map(int, box)))
    tid = stable_id('deskew', hid, forward.tolist())
    half = HalfPage(hid, tid, list(map(float, box)), [float(width), float(height)],
                    [float(crop.shape[1]), float(crop.shape[0])], a.tolist(), transform.tolist(),
                    forward.tolist(), inverse.tolist(), float(angle),
                    transform[:2, 2].tolist(), padding)
    return half, crop, evidence



