import numpy as np


def _retained_for_slot(clean, box):
    height, width = clean.shape
    y0, y1 = float(box[1]), float(box[3])
    y0 = max(0.0, y0)
    y1 = min(float(height), y1)
    if y0 >= y1:
        return 0.0
    lo = int(np.floor(y0))
    hi = int(np.ceil(y1))
    lo = max(0, min(height - 1, lo))
    hi = max(lo + 1, min(height, hi))
    mask = clean[lo:hi]
    total = float(mask.sum())
    if not total:
        return 0.0
    a, b = float(box[0]), float(box[2])
    overlap = np.clip(
        np.minimum(np.arange(width) + 1.0, b) - np.maximum(np.arange(width), a),
        0.0,
        1.0,
    )
    return float(mask.sum(axis=0) @ overlap / total)


def _g4_local(local, clean):
    side = local.get("side")
    if side not in ("left", "right"):
        return local
    old_box = local["layout_bbox"]
    width = float(clean.shape[1])
    if side == "left":
        a, b = 0.0, width / 2.0
    else:
        a, b = width / 2.0, width
    updated = dict(local)
    updated["layout_bbox"] = [a, float(old_box[1]), b, float(old_box[3])]
    updated["ink_retained"] = _retained_for_slot(clean, updated["layout_bbox"])
    return updated
