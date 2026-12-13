"""Budgeted, conservative re-reading of a single page's track crops."""
from __future__ import annotations

import math
import re
import time
import unicodedata

import cv2
import numpy as np

from .column_jiazhu import prepare_track_crop
from .recognize import recognize_crop


# A replacement character or control character is never useful OCR evidence.
def _clean(value, confidence):
    if not isinstance(value, str):
        return None
    text = value.strip()
    try:
        conf = float(confidence)
    except (TypeError, ValueError, OverflowError):
        return None
    if (not text or not math.isfinite(conf) or not 0 <= conf <= 1
            or any(c == '\ufffd' or ord(c) < 32 or 0x7f <= ord(c) < 0xa0
                   or 0xd800 <= ord(c) <= 0xdfff
                   or unicodedata.category(c) in {'So', 'Co', 'Cn'} for c in text)):
        return None
    return text, conf


_DOSE = re.compile(r'[0-9０-９一二三四五六七八九十百半两兩钱錢分厘毫升合斗枚个個粒克斤]+|[两兩钱錢分厘毫升合斗枚个個粒克斤]')


def _dose_conflict(a, b):
    return a != b and (bool(_DOSE.search(a)) or bool(_DOSE.search(b)))


def _possibly_truncated(crop, text):
    """Flag a dose-like ending only when visible ink extends beyond its capacity.

    Character count is an intentionally loose geometric signal, not a source of
    inferred characters. It is most useful on long vertical crops.
    """
    if not _DOSE.search(text):
        return False
    h, w = crop.shape[:2]
    if h <= 1.5 * w:
        return False
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mask = gray < min(220, float(np.median(gray)) - 20)
    rows = np.flatnonzero(mask.any(axis=1))
    # Long tracks often have generous inter-character spacing.  The tighter
    # short-reading guard still catches a dose read from only part of a crop.
    spacing = 2.5 if len(text) >= 8 else 1.5
    return bool(rows.size and (rows[-1] - rows[0] + 1) > max(1, len(text)) * w * spacing)


class MixedReader:
    """Read crops from one image; recognition and wall-clock budgets are per page.

    Time is checked before each recognition call. A call already running cannot
    be interrupted. Cached results include the supplied existing evidence.
    """

    def __init__(self, image, *, max_calls=24, max_seconds=4.0, rec_fn=None):
        self.image = image
        self.max_calls = max(0, int(max_calls))
        self.max_seconds = max(0.0, float(max_seconds))
        self.rec_fn = rec_fn if rec_fn is not None else recognize_crop
        self.calls = 0
        self._start = time.monotonic()
        self._cache = {}

    @property
    def exhausted(self):
        return self.calls >= self.max_calls or time.monotonic() - self._start >= self.max_seconds

    def read(self, bbox, *, small=True, existing=None):
        image = self.image
        if (not isinstance(image, np.ndarray) or image.ndim not in (2, 3)
                or image.size == 0 or image.dtype != np.uint8
                or (image.ndim == 3 and image.shape[2] != 3)):
            return '', 0.0
        try:
            if len(bbox) != 4:
                return '', 0.0
            values = tuple(float(v) for v in bbox)
            if not all(math.isfinite(v) and v.is_integer() for v in values):
                return '', 0.0
            x1, y1, x2, y2 = map(int, values)
        except (TypeError, ValueError, OverflowError):
            return '', 0.0
        h, w = image.shape[:2]
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            return '', 0.0
        crop = image[y1:y2, x1:x2]
        gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if not np.any(gray < min(220, float(np.median(gray)) - 20)):
            return '', 0.0
        existing = existing if isinstance(existing, dict) else {}
        status = existing.get('side_status')
        # A repaired box has different pixels from the box that produced any
        # inherited text.  It cannot supply either a fallback or a conflict.
        prior = (None if status == 'repaired' or existing.get('repaired')
                 or existing.get('bbox_source') == 'mixed_boundary_repaired'
                 else _clean(existing.get('text'), existing.get('conf')))
        key = (x1, y1, x2, y2, bool(small), prior, str(status),
               bool(existing.get('low_confidence')), bool(existing.get('repaired')),
               existing.get('bbox_source') == 'mixed_boundary_repaired')
        if key in self._cache:
            return self._cache[key]
        if (prior and prior[1] >= .85 and status == 'ok'
                and not existing.get('low_confidence') and not existing.get('repaired')
                and not _possibly_truncated(crop, prior[0])):
            self._cache[key] = prior
            return prior

        candidates = []
        # Padded original size first; raw and 2x are independent checks when needed.
        modes = ('padded',) if status == 'ok' and prior else ('padded', 'native', 'up2')
        for mode in modes:
            if self.exhausted:
                break
            if mode == 'padded':
                prepared = prepare_track_crop(crop, is_small=bool(small), scale=1, thin_mode='none')
            elif mode == 'native':
                prepared = np.ascontiguousarray(np.rot90(crop) if crop.shape[0] > crop.shape[1] else crop)
            else:
                # prepare_track_crop scales only small tracks.
                prepared = prepare_track_crop(crop, is_small=True, scale=2, thin_mode='none')
            if self.exhausted:
                break
            self.calls += 1
            try:
                result = self.rec_fn(prepared)
                candidate = _clean(*result)
            except Exception:
                candidate = None
            if candidate:
                candidates.append(candidate)
                if prior and _dose_conflict(prior[0], candidate[0]):
                    break
                if any(_dose_conflict(candidate[0], other[0]) for other in candidates[:-1]):
                    break
                if (candidate[1] >= .85 and not _possibly_truncated(crop, candidate[0])
                        and (prior is None or candidate[0] == prior[0])):
                    break
        conflict = any(_dose_conflict(a[0], b[0]) for i, a in enumerate(candidates)
                       for b in candidates[i + 1:])
        conflict |= bool(prior and any(_dose_conflict(prior[0], c[0]) for c in candidates))
        if conflict:
            result = prior or ('', 0.0)
        elif candidates:
            result = max(candidates + ([prior] if prior else []), key=lambda item: item[1])
        else:
            result = prior or ('', 0.0)
        self._cache[key] = result
        return result
