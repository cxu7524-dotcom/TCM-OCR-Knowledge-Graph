"""Conservative foreground extraction in corrected half-page coordinates."""
import math

import cv2
import numpy as np


def _box(box, w, h):
    try:
        a, b, c, d = map(float, box)
        if not all(math.isfinite(v) for v in (a, b, c, d)):
            return None
        a, b, c, d = max(0, math.ceil(a)), max(0, math.ceil(b)), min(w, math.floor(c)), min(h, math.floor(d))
        return (a, b, c, d) if c > a and d > b else None
    except (TypeError, ValueError):
        return None


def build_mask(image, frame, rules, columns):
    """Return a full-size binary mask and JSON-compatible removal evidence."""
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('image must be a uint8 BGR array')
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    evidence = {'removed_lines': [], 'suspect_lines': [], 'foreground_pixels': 0}
    bounds = _box(frame, w, h)
    if bounds is None:
        return mask, evidence
    x0, y0, x1, y1 = bounds
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = max(9, int(round(min(x1-x0, y1-y0) * .06)) | 1)
    background = cv2.GaussianBlur(gray, (scale, scale), 0)
    diff = background.astype(np.int16) - gray.astype(np.int16)
    mask[y0:y1, x0:x1] = (diff[y0:y1, x0:x1] >= 9).astype(np.uint8)
    original = mask.copy()
    min_h = max(15, round((x1-x0) * .35))
    horizontal = cv2.morphologyEx(original, cv2.MORPH_OPEN, np.ones((1, min_h), np.uint8))
    edge = max(3, round((y1-y0) * .035))
    horizontal[y0+edge:y1-edge, :] = 0
    horizontal[:y0, :] = 0
    horizontal[y1:, :] = 0
    # Preserve crossings and nearby endpoints of perpendicular strokes.
    perpendicular = original - horizontal
    protect = cv2.dilate(perpendicular, np.ones((3, 3), np.uint8))
    erase = (horizontal != 0) & (protect == 0)
    mask[erase] = 0
    if np.any(horizontal):
        evidence['removed_lines'].append({'orientation': 'horizontal', 'pixels': int(erase.sum())})
    mid = (y0 + y1 - 1) / 2
    for rule in rules or []:
        try:
            x, slope = float(rule['x']), float(rule.get('slope', 0))
            a, b = max(y0, math.ceil(float(rule['y0']))), min(y1, math.floor(float(rule['y1'])))
            if not all(math.isfinite(v) for v in (x, slope)) or abs(slope) > .1 or b <= a:
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError):
            evidence['suspect_lines'].append({'reason': 'invalid_rule'})
            continue
        ys = np.arange(a, b)
        xs = np.rint(x + slope * (ys-mid)).astype(int)
        valid = (xs >= x0) & (xs < x1)
        support = np.zeros(len(ys), dtype=bool)
        for dx in (-1, 0, 1):
            xx = xs + dx
            ok = valid & (xx >= x0) & (xx < x1)
            support[ok] |= original[ys[ok], xx[ok]] != 0
        changes = np.diff(np.r_[False, support, False].astype(np.int8))
        runs = list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))
        minimum = max(20, round((y1-y0) * .20))
        runs = [(s, e) for s, e in runs if e-s >= minimum]
        removed = 0
        for s, e in runs:
            for i in range(s+2, e-2):
                yy, xx = int(ys[i]), int(xs[i])
                left, right = max(x0, xx-4), min(x1, xx+5)
                if np.any(original[max(y0, yy-1):min(y1, yy+2), left:max(left, xx-1)]) or np.any(original[max(y0, yy-1):min(y1, yy+2), min(right, xx+2):right]):
                    continue
                for dx in (-1, 0, 1):
                    if x0 <= xx+dx < x1 and mask[yy, xx+dx]:
                        mask[yy, xx+dx] = 0
                        removed += 1
        record = {'orientation': 'vertical', 'x': x, 'y0': int(a), 'y1': int(b), 'pixels': removed}
        (evidence['removed_lines'] if removed else evidence['suspect_lines']).append(record)
    evidence['foreground_pixels'] = int(mask.sum())
    return mask, evidence
