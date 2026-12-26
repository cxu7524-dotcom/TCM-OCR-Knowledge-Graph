"""Image-only horizontal localization in a rectified physical column.

Boxes use pixel-edge coordinates. The vertical interval is clipped to the
column; fractional endpoints include every pixel cell they intersect.
"""

import math

import numpy as np
import cv2


def components(mask):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return labels, [(slice(y, y + h), slice(x, x + w)) for x, y, w, h, _ in stats[1:]]


def _expand(a, b, margin, minimum, width):
    a, b = a - margin * width, b + margin * width
    if b - a < minimum * width:
        center = (a + b) / 2
        a, b = center - minimum * width / 2, center + minimum * width / 2
    if a < 0:
        b -= a
        a = 0.0
    if b > width:
        a -= b - width
        b = float(width)
    return max(0.0, a), min(float(width), b)


def locate(clean, rules, y0, y1, version):
    """Locate ink using only masks and a local physical-column interval."""
    clean, rules = np.asarray(clean), np.asarray(rules)
    if (
        clean.ndim != 2
        or clean.dtype != np.bool_
        or rules.shape != clean.shape
        or rules.dtype != np.bool_
        or not all(clean.shape)
    ):
        raise ValueError("clean and rules must be nonempty, matching boolean 2D masks")
    if version not in ("G0", "G1", "G2", "G3"):
        raise ValueError("unknown version")
    h, w = clean.shape
    y0, y1 = float(y0), float(y1)
    if not math.isfinite(y0) or not math.isfinite(y1):
        raise ValueError("nonfinite interval")
    y0, y1 = max(0.0, y0), min(float(h), y1)
    if y0 >= y1:
        raise ValueError("empty interval")
    lo, hi = int(math.floor(y0)), int(math.ceil(y1))
    mask = clean[lo:hi]
    rule = rules[lo:hi]
    # Weight a center-straddling pixel equally between the two physical halves.
    left_weights = np.clip(w / 2 - np.arange(w), 0, 1)

    def counts(m):
        projection = m.sum(axis=0)
        left = float(projection @ left_weights)
        right = float(projection.sum() - left)
        return left, right

    left, right = counts(mask)
    total = left + right
    ys, xs = np.nonzero(mask)
    ink_bbox = (
        [
            int(xs.min()),
            max(y0, float(lo + ys.min())),
            int(xs.max()) + 1,
            min(y1, float(lo + ys.max() + 1)),
        ]
        if xs.size
        else None
    )
    side, reason = "unknown", "no_ink" if not total else "full_column"
    a, b = 0.0, float(w)
    filtered = mask
    removed_components = 0
    if version == "G1" and total:
        if left != right:
            side = "left" if left > right else "right"
            a, b = (0.0, w / 2) if side == "left" else (w / 2, float(w))
            reason = "majority_half"
        else:
            reason = "tie"
    elif version in ("G2", "G3") and total:
        if version == "G3":
            labels, boxes = components(mask)
            filtered = np.zeros_like(mask)
            minimum_area = max(2, int(math.ceil(w * (hi - lo) * 0.0001)))
            for i, sl in enumerate(boxes, 1):
                if sl is None:
                    continue
                component = labels[sl] == i
                area = int(component.sum())
                height, width = component.shape
                edge = sl[1].start < w * 0.15 or sl[1].stop > w * 0.85
                line = edge and height >= max(4, (hi - lo) * 0.2) and width <= max(2, w * 0.03)
                if area < minimum_area or line:
                    removed_components += 1
                else:
                    filtered[sl] |= component
            left, right = counts(filtered)
        candidate_total = left + right
        threshold = 0.62 if version == "G2" else 0.65
        if candidate_total and max(left, right) / candidate_total >= threshold:
            side = "left" if left > right else "right"
            if version == "G2":
                projection = filtered.sum(axis=0).astype(float)
                # Only the chosen half contributes to its horizontal quantiles.
                projection *= left_weights if side == "left" else 1 - left_weights
                cumulative = np.cumsum(projection)
                a = float(np.searchsorted(cumulative, cumulative[-1] * 0.01, side="left"))
                b = float(np.searchsorted(cumulative, cumulative[-1] * 0.99, side="left") + 1)
                a, b = _expand(a, b, 0.08, 0.40, w)
            else:
                labels, boxes = components(filtered)
                selected = np.zeros_like(filtered)
                for i, sl in enumerate(boxes, 1):
                    if sl is None:
                        continue
                    component = labels[sl] == i
                    c_left, c_right = counts(
                        np.pad(component, ((0, 0), (sl[1].start, w - sl[1].stop)))
                    )
                    if c_left >= c_right if side == "left" else c_right >= c_left:
                        selected[sl] |= component
                selected_x = np.nonzero(selected)[1]
                if selected_x.size:
                    a, b = _expand(
                        float(selected_x.min()), float(selected_x.max() + 1), 0.06, 0.42, w
                    )
                else:
                    side = "unknown"
            reason = "confident_majority" if side != "unknown" else "no_main_components"
        else:
            reason = "low_confidence" if candidate_total else "no_usable_ink"
    # Report raw clean-mask proportions, regardless of component filtering.
    raw_left, raw_right = counts(mask)
    overlap = np.clip(np.minimum(np.arange(w) + 1, b) - np.maximum(np.arange(w), a), 0, 1)
    retained = float(mask.sum(axis=0) @ overlap / total) if total else 0.0
    rule_left, rule_right = counts(rule)
    return {
        "side": side,
        "ink_bbox": ink_bbox,
        "layout_bbox": [float(a), y0, float(b), y1],
        "crop_bbox": [max(0.0, a - 0.04 * w), y0, min(float(w), b + 0.04 * w), y1],
        "reason": reason,
        "left_ink_ratio": raw_left / total if total else 0.0,
        "right_ink_ratio": raw_right / total if total else 0.0,
        "ink_retained": retained,
        "rule_evidence": {
            "pixels": int(rule.sum()),
            "left_pixels": rule_left,
            "right_pixels": rule_right,
            "removed_components": removed_components,
        },
    }


def project(box, inverse, image_width, image_height):
    """Project four corners; clip points and the envelope to image bounds.

    Invalid, horizon-crossing and empty clipped envelopes raise ValueError.
    """
    try:
        box = np.asarray(box, dtype=float)
        matrix = np.asarray(inverse, dtype=float)
        width, height = float(image_width), float(image_height)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid projection input") from exc
    if (
        box.shape != (4,)
        or matrix.shape != (3, 3)
        or not np.isfinite(box).all()
        or not np.isfinite(matrix).all()
        or not math.isfinite(width)
        or not math.isfinite(height)
        or width <= 0
        or height <= 0
        or box[0] >= box[2]
        or box[1] >= box[3]
    ):
        raise ValueError("invalid projection input")
    x0, y0, x1, y1 = box
    corners = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]])
    transformed = corners @ matrix.T
    denom = transformed[:, 2]
    if not np.isfinite(transformed).all() or denom.min() <= 0 <= denom.max():
        raise ValueError("projection crosses horizon")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        points = transformed[:, :2] / denom[:, None]
    if not np.isfinite(points).all():
        raise ValueError("invalid projected coordinates")
    # Clip the polygon itself, rather than its corner coordinates, when deciding
    # whether it intersects the image. This avoids false boxes at image corners.
    polygon = [tuple(p) for p in points]
    for axis, limit, lower in (
        (0, 0.0, True),
        (0, width, False),
        (1, 0.0, True),
        (1, height, False),
    ):
        result = []
        if not polygon:
            break
        previous = polygon[-1]
        prev_in = previous[axis] >= limit if lower else previous[axis] <= limit
        for current in polygon:
            curr_in = current[axis] >= limit if lower else current[axis] <= limit
            if curr_in != prev_in:
                t = (limit - previous[axis]) / (current[axis] - previous[axis])
                result.append(tuple(previous[j] + t * (current[j] - previous[j]) for j in (0, 1)))
            if curr_in:
                result.append(current)
            previous, prev_in = current, curr_in
        polygon = result
    if not polygon:
        raise ValueError("projection outside image")
    clipped = np.asarray(polygon)
    envelope = [
        float(clipped[:, 0].min()),
        float(clipped[:, 1].min()),
        float(clipped[:, 0].max()),
        float(clipped[:, 1].max()),
    ]
    if envelope[0] >= envelope[2] or envelope[1] >= envelope[3]:
        raise ValueError("empty projected region")
    points[:, 0] = np.clip(points[:, 0], 0, width)
    points[:, 1] = np.clip(points[:, 1], 0, height)
    return points.tolist(), envelope
