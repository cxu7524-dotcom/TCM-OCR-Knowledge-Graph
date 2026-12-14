"""Extract geometrically registered crops from native half-page records."""
from __future__ import annotations

import cv2
import numpy as np

from .schema import HalfPage, REGION_TYPES


def extract_crop(image, half, entry):
    """Return the integer deskew crop using at most one interpolation pass.

    The crop quadrilateral is ordered top-left, top-right, bottom-right,
    bottom-left in deskew coordinates and must project inside the source half.
    """
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('image must be a uint8 BGR array')
    if not isinstance(half, HalfPage) or not isinstance(entry, dict):
        raise ValueError('expected a native HalfPage and crop index entry')
    for name in ('region_id', 'half_page_id', 'transform_id'):
        if not isinstance(entry.get(name), str) or not entry[name]:
            raise ValueError('invalid reference')
    if entry['half_page_id'] != half.half_page_id or entry['transform_id'] != half.transform_id:
        raise ValueError('half or transform reference mismatch')
    if entry.get('region_type') not in REGION_TYPES:
        raise ValueError('invalid region type')

    def integers(value, count, allow_float=False):
        if not isinstance(value, (list, tuple)) or len(value) != count:
            raise ValueError('invalid integer coordinates')
        result = []
        for v in value:
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) or not np.isfinite(v) or int(v) != v or (not allow_float and not isinstance(v, (int, np.integer))):
                raise ValueError('invalid integer coordinates')
            result.append(int(v))
        return result

    h, w = image.shape[:2]
    if integers(half.original_size, 2, True) != [w, h]:
        raise ValueError('image size mismatch')
    x0, y0, x1, y1 = integers(half.bbox, 4, True)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError('half outside image')
    dw, dh = integers(half.deskew_size, 2, True)
    a, b, c, d = integers(entry.get('deskew_crop_bbox'), 4)
    if not (0 <= a < c <= dw and 0 <= b < d <= dh):
        raise ValueError('crop outside deskew image')
    try:
        matrices = [np.asarray(getattr(half, name), dtype=np.float64) for name in
                    ('original_to_half', 'half_to_deskew', 'forward', 'inverse')]
        quad = np.asarray(entry['crop_quad'], dtype=np.float64)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid geometry') from exc
    if any(m.shape != (3, 3) or not np.isfinite(m).all() for m in matrices) or quad.shape != (4, 2) or not np.isfinite(quad).all():
        raise ValueError('invalid geometry')
    original_to_half, transform, forward, inverse = matrices
    expected_half = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], dtype=float)
    close = lambda u, v: np.allclose(u, v, rtol=0, atol=1e-5)
    if (not close(original_to_half, expected_half) or not close(transform[2], [0, 0, 1]) or
            not close(forward, transform @ original_to_half) or
            not close(forward @ inverse, np.eye(3)) or not close(inverse @ forward, np.eye(3))):
        raise ValueError('inconsistent transforms')
    corners = np.array([[a, b, 1], [c, b, 1], [c, d, 1], [a, d, 1]], dtype=float)
    projected = corners @ inverse.T
    back = np.column_stack((quad, np.ones(4))) @ forward.T
    if (np.any(np.abs(projected[:, 2]) < 1e-12) or np.any(np.abs(back[:, 2]) < 1e-12) or
            not close(projected[:, :2] / projected[:, 2, None], quad) or
            not close(back[:, :2] / back[:, 2, None], corners[:, :2]) or
            np.any(quad[:, 0] < x0 - 1e-5) or np.any(quad[:, 0] > x1 + 1e-5) or
            np.any(quad[:, 1] < y0 - 1e-5) or np.any(quad[:, 1] > y1 + 1e-5)):
        raise ValueError('crop quad does not match source geometry')
    source = image[y0:y1, x0:x1]
    if np.array_equal(transform, np.eye(3)):
        return source[b:d, a:c].copy()
    shift = np.array([[1., 0., -a], [0., 1., -b], [0., 0., 1.]])
    return cv2.warpAffine(source, (shift @ transform)[:2], (c-a, d-b),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(255, 255, 255))

