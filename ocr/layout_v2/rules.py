"""Detect visible, nearly vertical rules in a corrected half-page."""
from __future__ import annotations

import cv2
import numpy as np


def find_rules(image, frame):
    """Return measured rules in image coordinates; frame is (x0, y0, x1, y1).

    ``x`` is measured at the middle of the clipped frame, and ``slope`` is
    dx/dy. Endpoints describe the observed ink, not an extrapolated rule.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        return []
    try:
        box = np.asarray(frame, dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all():
            return []
        a, b, c, d = box
    except (TypeError, ValueError):
        return []
    h, w = image.shape[:2]
    if c <= a or d <= b:
        return []
    margin = max(3, round((c - a) * .025))
    x0, x1 = max(0, int(np.floor(a)) - margin), min(w, int(np.ceil(c)) + margin)
    y0, y1 = max(0, int(np.floor(b))), min(h, int(np.ceil(d)))
    if x1 - x0 < 10 or y1 - y0 < 60:
        return []
    gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    mid = (height - 1) / 2
    # A small offset retains light ink while ignoring uniform paper.
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 31, 3)
    opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                              np.ones((max(5, round(height * .03)), 1), np.uint8))
    # Long strokes supply independent evidence against repeated text strokes.
    # A narrow dilation tolerates small line slopes.
    long_ink = cv2.dilate(ink, np.ones((1, 3), np.uint8))
    long_ink = cv2.morphologyEx(long_ink, cv2.MORPH_OPEN,
                                np.ones((max(7, round(height * .055)), 1), np.uint8))
    lines = cv2.HoughLinesP(opened, 1, np.pi / 720,
                            threshold=max(10, round(height * .035)),
                            minLineLength=max(15, round(height * .045)),
                            maxLineGap=max(3, round(height * .025)))
    if lines is None:
        return []
    candidates = []
    for xa, ya, xb, yb in lines.reshape(-1, 4):
        if ya == yb:
            continue
        slope = float(xb - xa) / float(yb - ya)
        if abs(slope) > .04:
            continue
        center = float(xa + slope * (mid - ya))
        candidates.append((center, slope, abs(int(yb) - int(ya))))
    candidates.sort()
    # Collapse neighbouring stroke edges and double rules before verification.
    groups = []
    merge = max(3., min(8., width * .008))
    for candidate in candidates:
        if not groups or candidate[0] - groups[-1][0][0] > merge:
            groups.append([])
        groups[-1].append(candidate)
    results = []
    yy = np.arange(height)
    for group in groups:
        weights = np.asarray([v[2] for v in group], dtype=float)
        center = float(np.average([v[0] for v in group], weights=weights))
        slope = float(np.average([v[1] for v in group], weights=weights))
        xx = np.rint(center + slope * (yy - mid)).astype(int)
        # A few pixels of tolerance cover double strokes and slope quantization.
        radius = max(2, min(7, int(np.ceil((group[-1][0] - group[0][0]) / 2)) + 2))
        sample = np.zeros(height, dtype=bool)
        long_sample = np.zeros(height, dtype=bool)
        for dx in range(-radius, radius + 1):
            cols = np.clip(xx + dx, 0, width - 1)
            sample |= opened[yy, cols] != 0
            long_sample |= long_ink[yy, cols] != 0
        coverage = float(sample.mean())
        bands = np.array([part.mean() for part in np.array_split(sample, 6)])
        long_bands = np.array([part.mean() for part in np.array_split(long_sample, 6)])
        indices = np.flatnonzero(sample)
        # Require long-stroke evidence in separate bands and short-opening
        # support on the fitted slope. The score measures observed ink only.
        if (coverage < .15 or np.count_nonzero(bands >= .10) < 3 or
                long_sample.mean() < .10 or np.count_nonzero(long_bands >= .08) < 2 or
                indices.size == 0 or indices[-1] - indices[0] < .45 * height):
            continue
        results.append(dict(x=float(x0 + center), y0=float(y0 + indices[0]),
                            y1=float(y0 + indices[-1] + 1), slope=slope,
                            strength=min(1., coverage)))
    # Merge verified nearby detections with a fixed group extent, so a chain
    # of adjacent Hough segments cannot consume an entire text region.
    merged = []
    clusters = []
    for rule in results:
        if not clusters or rule['x'] - clusters[-1][0]['x'] > max(6., merge):
            clusters.append([])
        clusters[-1].append(rule)
    for cluster in clusters:
        weights = [rule['strength'] for rule in cluster]
        merged.append(dict(x=float(np.average([r['x'] for r in cluster], weights=weights)),
                           y0=min(r['y0'] for r in cluster),
                           y1=max(r['y1'] for r in cluster),
                           slope=float(np.average([r['slope'] for r in cluster], weights=weights)),
                           strength=max(weights)))
    return merged
