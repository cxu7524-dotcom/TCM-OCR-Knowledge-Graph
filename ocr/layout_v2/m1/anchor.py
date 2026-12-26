import cv2
import numpy as np


def _components(a):
    """Return connected-component boxes and areas without Python pixel walks."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        np.ascontiguousarray(a, dtype=np.uint8), connectivity=8
    )
    return [
        ([int(x), int(y), int(x + w), int(y + h)], int(area)) for x, y, w, h, area in stats[1:count]
    ]


def _gap(a, b):
    return (max(0, a[0] - b[2], b[0] - a[2]), max(0, a[1] - b[3], b[1] - a[3]))


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def split_small(mask, column, band, protect=True, fixed=None):
    """Split one SMALL band into half-open, absolute lane boxes."""
    reasons = list(band.get("reasons", []))
    out = {"seam": None, "tracks": {}, "reasons": reasons, "evidence": {}}
    if band.get("state") != "SMALL":
        reasons.append("not_small")
        return out
    x0, cy0, x1, cy1 = map(int, column)
    y0, y1 = max(cy0, int(band["y0"])), min(cy1, int(band["y1"]))
    if x0 < 0 or y0 < 0 or x1 > mask.shape[1] or y1 > mask.shape[0] or x1 <= x0 or y1 <= y0:
        reasons.append("invalid_bounds")
        return out
    a = np.asarray(mask[y0:y1, x0:x1]) != 0
    h, w = a.shape
    if not a.any():
        reasons.append("no_ink")
        return out
    seed = band.get("seed") or {}
    hint = band.get("hint", "unknown")
    proj = a.sum(axis=0).astype(float)
    crossing = (a[:, :-1] & a[:, 1:]).sum(axis=0)
    if w < 2:
        reasons.append("column_too_narrow")
        return out

    # Square-root weights keep a short, faint lane visible beside a long one.
    weights = np.sqrt(proj)
    centers = None
    if hint not in ("single_left", "single_right") and np.count_nonzero(weights) >= 2:
        xs = np.arange(w, dtype=float) + 0.5
        c0, c1 = float(xs[weights > 0][0]), float(xs[weights > 0][-1])
        for _ in range(24):
            left = xs < (c0 + c1) / 2
            if not weights[left].sum() or not weights[~left].sum():
                break
            n0 = float(np.dot(xs[left], weights[left]) / weights[left].sum())
            n1 = float(np.dot(xs[~left], weights[~left]) / weights[~left].sum())
            if abs(n0 - c0) + abs(n1 - c1) < 0.01:
                c0, c1 = n0, n1
                break
            c0, c1 = n0, n1
        # A valley distinguishes two clusters from a single solid glyph.
        lo, hi = max(0, int(c0)), min(w, int(c1) + 1)
        if hi - lo >= max(3, w * 0.12):
            valley = float(proj[lo:hi].min())
            peak0 = float(proj[: max(1, int((c0 + c1) / 2))].max())
            peak1 = float(proj[min(w - 1, int((c0 + c1) / 2)) :].max())
            if valley <= 0.65 * min(peak0, peak1):
                centers = (c0, c1)

    seed_centers = []
    for side in ("left", "right"):
        box = seed.get(side + "_bbox")
        try:
            bx0, by0, bx1, by1 = map(float, box)
            valid = (
                x0 <= bx0 < bx1 <= x1
                and y0 <= by0 < by1 <= y1
                and np.isfinite([bx0, by0, bx1, by1]).all()
            )
            if valid:
                sx0, sx1 = max(0, int(bx0 - x0)), min(w, int(np.ceil(bx1 - x0)))
                sy0, sy1 = max(0, int(by0 - y0)), min(h, int(np.ceil(by1 - y0)))
                valid = bool(a[sy0:sy1, sx0:sx1].any())
            seed_centers.append((bx0 + bx1) / 2 - x0 if valid else None)
        except (TypeError, ValueError, OverflowError):
            seed_centers.append(None)
    if (
        hint not in ("single_left", "single_right")
        and all(v is not None for v in seed_centers)
        and seed_centers[1] - seed_centers[0] >= max(3, 0.12 * w)
    ):
        # Reject inconsistent seeds when the ink itself gives a clear pair.
        if centers is None or max(abs(seed_centers[i] - centers[i]) for i in (0, 1)) <= 0.2 * w:
            centers = tuple(seed_centers)

    prior = w / 2.0 if centers is None else sum(centers) / 2.0
    prior = max(1, min(w - 1, prior))
    candidates = range(1, w)
    if centers is not None:
        distance = centers[1] - centers[0]
        start = max(1, int(np.ceil(centers[0] + 0.15 * distance)))
        stop = min(w - 1, int(np.floor(centers[1] - 0.15 * distance)))
        if start <= stop:
            candidates = range(start, stop + 1)
    scale = max(1.0, float(h))
    if centers is not None:
        pivot = max(1, min(w - 1, int(round(prior))))
        left_mass, right_mass = float(proj[:pivot].sum()), float(proj[pivot:].sum())

    def cost(s):
        ink = (proj[s - 1] + proj[s]) / (2 * scale)
        score = ink + 2 * float(crossing[s - 1]) / scale + 0.06 * abs(s - prior) / w
        if centers is not None and left_mass and right_mass:
            lost_left = float(proj[s:pivot].sum()) / left_mass if s < pivot else 0.0
            lost_right = float(proj[pivot:s].sum()) / right_mass if s > pivot else 0.0
            score += lost_left + lost_right
        return score

    seam_local = min(candidates, key=lambda s: (cost(s), abs(s - prior), s))
    if fixed is not None:
        seam_local = fixed
    seam = x0 + seam_local
    out["seam"] = int(seam)
    out["evidence"] = {
        "seam_cost": float(cost(seam_local)),
        "crossing_pixels": int(crossing[seam_local - 1]),
        "prior_x": float(x0 + prior),
    }
    if crossing[seam_local - 1]:
        reasons.append("shared_stroke_review")
    for side, lo, hi in (("left", 0, seam_local), ("right", seam_local, w)):
        if hint == "single_left" and side == "right" or hint == "single_right" and side == "left":
            continue
        # Split before labeling so a shared stroke cannot transfer the other side's endpoints.
        pieces = []
        suppressed = []
        for box, area in _components(a[:, lo:hi]):
            box[0] += lo
            box[2] += lo
            bw, bh = box[2] - box[0], box[3] - box[1]
            if (bw >= 0.8 * w and bh <= max(1, w // 80)) or (
                bh >= 0.85 * h and bw <= max(1, w // 80)
            ):
                suppressed.append(box)
                continue
            pieces.append((box, area))
        if not pieces:
            continue

        largest = max(area for _, area in pieces)
        core = [i for i, (_, area) in enumerate(pieces) if area >= max(2, largest * 0.12)]
        if not core:
            continue
        seed_box = None
        raw = seed.get(side + "_bbox")
        try:
            sx0, sy0, sx1, sy1 = map(float, raw)
            if (
                np.isfinite([sx0, sy0, sx1, sy1]).all()
                and x0 + lo <= sx0 < sx1 <= x0 + hi
                and y0 <= sy0 < sy1 <= y1
            ):
                candidate = [sx0 - x0, sy0 - y0, sx1 - x0, sy1 - y0]
                if any(_overlap(candidate, pieces[i][0]) for i in core):
                    seed_box = candidate
        except (TypeError, ValueError, OverflowError):
            pass
        # A seed anchors this side independently; without one use its strongest component.
        anchors = [i for i in core if seed_box is not None and _overlap(seed_box, pieces[i][0])]
        if anchors:
            anchors = [max(anchors, key=lambda i: pieces[i][1])]
        else:
            anchors = [max(core, key=lambda i: pieces[i][1])]
        kept = set(anchors)
        # Normal character spacing is measured against the side's own glyph width,
        # never against the length of the opposite track.
        widths = sorted(pieces[i][0][2] - pieces[i][0][0] for i in anchors)
        unit = max(1, widths[len(widths) // 2])
        chain_gap = max(2, int(unit * 1.5))
        changed = True
        while changed:
            changed = False
            for i in core:
                if i in kept:
                    continue
                if any(
                    (lambda d: d[0] <= max(1, unit // 2) and d[1] <= chain_gap)(
                        _gap(pieces[i][0], pieces[j][0])
                    )
                    for j in kept
                ):
                    kept.add(i)
                    changed = True
        core_kept = set(kept)
        if protect:
            gap = max(1, int(min(w, h) * 0.08))
            for i, (box, _) in enumerate(pieces):
                if i not in kept and i not in core:
                    if any(max(_gap(box, pieces[j][0])) <= gap for j in core_kept):
                        kept.add(i)
        boxes = [pieces[i][0] for i in sorted(kept)]
        ink = [
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        ]
        margin = max(1, int((ink[2] - ink[0]) * 0.12))
        limits = [lo, 0, hi, h]
        # The structural band is bounded around accepted ink and a trusted side seed.
        layout = [
            max(lo, ink[0] - margin),
            max(0, ink[1] - margin),
            min(hi, ink[2] + margin),
            min(h, ink[3] + margin),
        ]
        if seed_box is not None:
            layout = [
                max(lo, min(layout[0], int(np.floor(seed_box[0])))),
                max(0, min(layout[1], max(ink[1] - chain_gap, int(np.floor(seed_box[1]))))),
                min(hi, max(layout[2], int(np.ceil(seed_box[2])))),
                min(h, max(layout[3], min(ink[3] + chain_gap, int(np.ceil(seed_box[3]))))),
            ]
        # Grow only through blank strips; adjacent unrelated ink blocks padding.
        crop = ink.copy()
        for direction in range(4):
            for _ in range(margin):
                trial = crop.copy()
                trial[direction] += -1 if direction < 2 else 1
                if (direction < 2 and trial[direction] < limits[direction]) or (
                    direction >= 2 and trial[direction] > limits[direction]
                ):
                    break
                if direction == 0:
                    strip = a[crop[1] : crop[3], trial[0] : crop[0]]
                elif direction == 1:
                    strip = a[trial[1] : crop[1], crop[0] : crop[2]]
                elif direction == 2:
                    strip = a[crop[1] : crop[3], crop[2] : trial[2]]
                else:
                    strip = a[crop[3] : trial[3], crop[0] : crop[2]]
                if strip.any():
                    break
                crop = trial

        def absolute(b):
            return [int(b[0] + x0), int(b[1] + y0), int(b[2] + x0), int(b[3] + y0)]

        lane_reasons = []
        discarded = [absolute(pieces[i][0]) for i in range(len(pieces)) if i not in kept]
        discarded.extend(absolute(box) for box in suppressed)
        if discarded:
            lane_reasons.append("possible_contamination_excluded")
        if crossing[seam_local - 1]:
            lane_reasons.append("shared_stroke_review")
        touches = [
            name
            for name, hit in zip(
                ("left", "top", "right", "bottom"),
                (ink[0] == lo, ink[1] == 0, ink[2] == hi, ink[3] == h),
            )
            if hit
        ]
        if touches:
            lane_reasons.append("boundary_touch_review")
        if kept != core_kept:
            lane_reasons.append("nearby_strokes_extended")
        out["tracks"][side] = {
            "ink": absolute(ink),
            "layout": absolute(layout),
            "crop": absolute(crop),
            "reasons": lane_reasons,
            "evidence": {
                "seed_used": seed_box is not None,
                "discarded": discarded,
                "touches": touches,
                "extended": [absolute(pieces[i][0]) for i in sorted(kept - core_kept)],
            },
        }
    if not out["tracks"]:
        reasons.append("no_reliable_ink")
    return out
