"""Frozen input and grouping variants. All lengths are fractions of column width."""

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Parameters:
    target_white: float = 244
    max_lift: float = 56
    ink_floor: float = 72
    ink_ramp: float = 64
    density_start: float = 0.28
    density_stop: float = 0.48
    c1_gap: float = 0.07
    c1_tail: float = 0.80
    c1_relative_tail: float = 0.75
    c2_small: float = 0.60
    c2_gap: float = 0.08
    c2_core: float = 0.20
    c2_minor_mass: float = 0.12


P = Parameters()
PARAMETERS = asdict(P)
SMALL = ("double", "single_unknown")


def support(page_size, col, valid, padded):
    """Track real source pixels through both transforms with an interpolation margin."""
    w, h = col["width"], col["height"]
    inverse = np.asarray(col["inverse"], dtype=float)
    inverse /= inverse[2, 2]
    # Evaluate the full bicubic footprint in the column crop plus a 2 px source margin.
    y, x = np.ogrid[:h, :w]
    x, y = x + 0.5, y + 0.5
    z = inverse[2, 0] * x + inverse[2, 1] * y + inverse[2, 2]
    sx = (inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2]) / z
    sy = (inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2]) / z
    inside = (sx >= 2) & (sx <= page_size[0] - 2) & (sy >= 2) & (sy <= page_size[1] - 2)
    # Transform the mask without interpolation. An invalid crop pixel within the
    # subsequent bicubic footprint invalidates the sampled model pixel.
    import cv2

    safe = cv2.erode(
        inside.astype(np.uint8), np.ones((5, 5), np.uint8), borderType=cv2.BORDER_REPLICATE
    )
    scaled = Image.fromarray(safe.astype(np.uint8)).transform(
        (64, valid),
        Image.Transform.AFFINE,
        (w / 64, 0, 0, 0, h / valid, 0),
        resample=Image.Resampling.NEAREST,
        fillcolor=0,
    )
    result = np.zeros((padded, 64), dtype=bool)
    result[:valid] = np.asarray(scaled, dtype=bool)
    return result


def tone(pixels, lift):
    gray = pixels.astype(np.float32)
    alpha = np.clip((gray - P.ink_floor) / P.ink_ramp, 0, 1)
    return np.minimum(255, gray + lift * alpha)


def transform(pixels, mask, valid, normalize):
    gray = pixels.astype(np.float32)
    if not normalize:
        x = 1.0 - gray / 255.0
        x[valid:] = 0
        return x, None
    source = pixels[mask]
    white = float(np.percentile(source, 75)) if source.size >= 64 else None
    density = float(np.mean(source <= white - 48)) if white is not None else None
    lift = 0.0
    if white is not None and source.size >= 0.5 * valid * pixels.shape[1]:
        attenuation = np.clip((P.density_stop - density) / (P.density_stop - P.density_start), 0, 1)
        lift = float(np.clip(P.target_white - white, 0, P.max_lift) * attenuation)
    new = tone(pixels, lift) if lift else gray
    x = 1.0 - np.where(mask, new, gray) / 255.0
    x[valid:] = 0
    pale = (source >= max(136, (white or 0) - 48)) & (source <= (white or 0) - 12)
    audit = dict(
        white_p75=white,
        density=density,
        lift=lift,
        valid_pixels=int(source.size),
        excluded_pixels=int(pixels.size - source.size),
        pale_pixels=int(pale.sum()),
        pale_clipped=int(np.sum(tone(source[pale], lift) >= 255)),
        dark_pixels=int(np.sum(source <= P.ink_floor)),
    )
    return x, audit


def runs(labels):
    boundaries = np.r_[0, np.flatnonzero(labels[:-1] != labels[1:]) + 1, len(labels)]
    return [(int(a), int(b), int(labels[a])) for a, b in zip(boundaries[:-1], boundaries[1:])]


def row_ink(clean, n):
    y = np.minimum(clean.shape[0] - 1, (np.arange(n) * clean.shape[0] / n).astype(int))
    mid = clean.shape[1] // 2
    return np.stack([clean[:, :mid].sum(1)[y], clean[:, mid:].sum(1)[y]], axis=1)


def mass(ink):
    sums = ink.sum(0)
    return sums / max(1, sums.sum())


def seam_ok(ink, first_end, second_start, side, scale):
    reach = max(1, int(0.23 / scale))
    left = np.flatnonzero(ink[max(0, first_end - reach) : first_end, side])
    right = np.flatnonzero(ink[second_start : second_start + reach, side])
    if not left.size or not right.size:
        return False
    last = max(0, first_end - reach) + left[-1]
    first = second_start + right[0]
    return (first - last - 1) * scale <= 0.18


def c1(labels, prob, ink, scale):
    out, events, claimed = labels.copy(), [], set()
    parts = runs(labels)
    for i, (a, b, kind) in enumerate(parts):
        if kind != 3:
            continue
        for step in (-1, 1):
            j = i + step
            if 0 <= j < len(parts) and parts[j][2] == 0:
                j += step
            if not 0 <= j < len(parts) or parts[j][2] != 2:
                continue
            c, d, _ = parts[j]
            gap = c - b if step == 1 else a - d
            start, end = min(a, c), max(b, d)
            fractions = mass(ink[a:b])
            side = int(fractions.argmax())
            edge_l, edge_r = (b, c) if step == 1 else (d, a)
            reasons = []
            if (b - a) * scale > P.c1_tail or b - a > P.c1_relative_tail * (d - c):
                reasons.append("long_tail")
            if gap * scale > P.c1_gap:
                reasons.append("gap")
            if fractions[side] < 0.68 or not seam_ok(ink, edge_l, edge_r, side, scale):
                reasons.append("ink_discontinuity")
            # Two anchors on either side of one SINGLE must never be joined by C1.
            other = i - step
            if 0 <= other < len(parts) and parts[other][2] == 0:
                other -= step
            if 0 <= other < len(parts) and parts[other][2] == 2:
                reasons.append("two_anchors")
            accepted = not reasons and i not in claimed
            if accepted:
                out[start:end] = 2
                claimed.add(i)
            events.append(
                dict(
                    span=[start, end],
                    anchor=[c, d],
                    tail=[a, b],
                    side=side,
                    accepted=accepted,
                    reasons=reasons,
                    result="double",
                )
            )
    return out, events


def regroup(segments, prob, clean, width, height, method):
    if method == "C0":
        return segments, []
    labels = np.zeros(len(prob), dtype=np.uint8)
    for s in segments:
        labels[s["y0"] : s["y1"]] = ("blank", "main", *SMALL).index(s["type"])
    fn = {"C1": c1}[method]
    out, events = fn(labels, prob, row_ink(clean, len(prob)), height / len(prob) / width)
    if np.array_equal(out, labels):
        return segments, events
    kinds = ("blank", "main", *SMALL)
    return [
        dict(type=kinds[k], y0=a, y1=b, confidence=float(prob[a:b, k].mean()))
        for a, b, k in runs(out)
        if k
    ], events
