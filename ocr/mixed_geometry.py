"""Conservative physical-column pitch estimation for a single page frame.

A detector can split a physical column into two narrow, parallel tracks.  Box
spacing alone cannot distinguish that layout from ordinary single-track text;
we require a second, independent signal from persistent vertical ink.
"""
from __future__ import annotations

import cv2
import numpy as np


def estimate_physical_width(image, blocks, frame_bbox) -> float | None:
    """Estimate ruled column pitch in original-image pixels, or abstain.

    Only the supplied frame is examined.  Continuous (possibly slightly
    slanted or broken) rulings are compared at alternating inter-track gaps;
    comparable rulings at *every* gap support the single-track hypothesis.
    Unruled and irregular layouts intentionally produce no estimate.
    """
    if image is None or getattr(image, 'ndim', 0) not in (2, 3):
        return None
    try:
        x1, y1, x2, y2 = [int(round(float(v))) for v in frame_bbox]
    except (TypeError, ValueError, OverflowError):
        return None
    h, w = image.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 60 or y2 - y1 < 80:
        return None

    boxes = []
    for block in blocks:
        try:
            a, b, c, d = map(float, block.bbox)
        except (AttributeError, TypeError, ValueError):
            continue
        if not all(np.isfinite(v) for v in (a, b, c, d)):
            continue
        bw, bh = c - a, d - b
        cx = (a + c) / 2
        # Long body tracks, largely contained in this frame; exclude headings.
        if (bw > 2 and bh >= max(3 * bw, .24 * (y2-y1)) and
                x1 <= cx < x2 and max(0, min(d, y2)-max(b, y1)) >= .75 * bh):
            boxes.append((cx, bw, b, d))
    if len(boxes) < 8:
        return None
    boxes.sort()
    widths = np.array([b[1] for b in boxes])
    typical_width = float(np.median(widths))
    centers = np.array([b[0] for b in boxes])
    gaps = np.diff(centers)
    pitch = float(np.median(gaps))
    if (pitch < 5 or not .55 * typical_width <= pitch <= 1.1 * typical_width
            or np.count_nonzero((gaps >= .62*pitch) & (gaps <= 1.4*pitch)) < .8*len(gaps)):
        return None
    # Keep the expensive image analysis bounded even for very large scans.
    crop = image[y1:y2, x1:x2]
    if crop.ndim == 3:
        if crop.shape[2] not in (3, 4):
            return None
        crop = cv2.cvtColor(crop, cv2.COLOR_BGRA2GRAY if crop.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    if crop.dtype != np.uint8:
        return None
    scale = min(1., 1600 / max(crop.shape))
    if scale < 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    window = max(3, int(round(pitch * scale)) | 1)
    binary = cv2.adaptiveThreshold(crop, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, window, 10)
    length = max(5, round(.48 * pitch * scale))
    ink = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((length, 1), np.uint8))
    ink = cv2.dilate(ink, np.ones((1, 3), np.uint8)) > 0
    rows, cols = np.ogrid[:ink.shape[0], :ink.shape[1]]
    middle = (ink.shape[0] - 1) / 2
    scores = np.zeros(ink.shape[1], dtype=float)
    for slope in np.linspace(-.04, .04, 21):
        shifted = np.clip(cols + np.rint(slope * (rows-middle)).astype(int), 0, ink.shape[1]-1)
        scores = np.maximum(scores, ink[rows, shifted].mean(axis=0))

    strengths = []
    radius = max(1, round(.12 * pitch * scale))
    for left, right in zip(centers[:-1], centers[1:]):
        pos = round(((left + right)/2 - x1) * scale)
        lo, hi = max(0, pos-radius), min(len(scores), pos+radius+1)
        strengths.append(float(scores[lo:hi].max()) if lo < hi else 0.)
    even, odd = np.asarray(strengths[::2]), np.asarray(strengths[1::2])
    if min(len(even), len(odd)) < 3:
        return None
    # Require repeated independent marks and a clear alternating contrast.
    a, b = float(np.mean(even)), float(np.mean(odd))
    strong, weak = (even, odd) if a >= b else (odd, even)
    if (np.mean(strong) >= .24 and np.mean(strong)-np.mean(weak) >= .045
            and np.count_nonzero(strong >= .23) >= max(3, int(np.ceil(.6*len(strong))))):
        return 2. * pitch
    if (min(a, b) >= .42 and abs(a-b) < .10
            and np.count_nonzero(np.asarray(strengths) >= .35) >= .8*len(strengths)):
        return pitch
    return None
