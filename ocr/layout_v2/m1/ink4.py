import math
import numpy as np
import cv2


def opening(raw, shape):
    # Reflect the dilation anchor for even kernels, matching a centred binary opening.
    h, w = shape
    k = np.ones(shape, np.uint8)
    eroded = cv2.erode(raw.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return cv2.dilate(
        eroded,
        k,
        anchor=((w - 1) // 2, (h - 1) // 2),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)


def masks(gray):
    """Return dark ink, cleaned ink, and detected rule pixels, respectively."""
    image = np.asarray(gray)
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("gray must be a two-dimensional uint8 array")
    h, w = image.shape
    if not h or not w:
        empty = np.zeros((h, w), dtype=bool)
        return empty.copy(), empty.copy(), empty.copy()
    # Local paper estimate accommodates gradual shading. A modest contrast floor
    # rejects pale, low-contrast background markings without discarding faint ink.
    sy = min(h, max(3, min(31, h // 8 * 2 + 1)))
    sx = min(w, max(3, min(31, w // 2 * 2 + 1)))
    background = cv2.dilate(image, np.ones((sy, sx), np.uint8), borderType=cv2.BORDER_REPLICATE)
    contrast = background.astype(np.int16) - image.astype(np.int16)
    raw = ((contrast >= 14) & (image <= 245)) | (image <= 70)
    rules = np.zeros_like(raw)
    if w >= 12:
        length = max(12, int(math.ceil(w * 0.85)))
        rules |= opening(raw, (1, length))
    if h >= 16 and w >= 3:
        length = max(16, int(math.ceil(h * 0.20)))
        vertical = opening(raw, (length, 1))
        margin = max(1, int(math.ceil(w * 0.15)))
        edge = np.zeros_like(raw)
        edge[:, :margin] = True
        edge[:, w - margin :] = True
        rules |= vertical & edge
    return raw, raw & ~rules, rules
