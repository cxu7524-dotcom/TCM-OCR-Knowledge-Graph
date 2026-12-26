"""One deterministic, image-only evidence rule. No page identifiers, transcripts or OS reads in decisions."""

import numpy as np
import cv2 as cv

from .margin_ink import evaluate_margin


def make_region(w, h, frame, rules):
    import math

    valid = bool(
        rules
        and frame
        and 0 <= frame[0] < frame[2] <= w + 0.001
        and 12 <= frame[1] < frame[3] <= h + 0.001
        and frame[2] - frame[0] >= 0.55 * w
        and frame[3] - frame[1] >= 0.30 * h
        and math.ceil(frame[3]) <= h
    )
    if not valid:
        return [("full_fallback", [0, 0, w, h], [0, 0, w, h])]
    t = int(frame[1])
    d = math.ceil(frame[3])
    return [
        ("body", [0, t, w, d], [0, t - 5, w, min(h, d + 8)]),
        ("top_margin", [0, 0, w, t], [0, 0, w, min(h, t + 3)]),
    ]


def scale(w, h):
    return max(10, round(min(w / 18, h / 25)))


def source(gray, s):
    bg = cv.GaussianBlur(gray, (0, 0), max(2, s * 0.24))
    return cv.subtract(bg, gray)


def clean(delta, s, threshold):
    raw = (delta >= threshold).astype("uint8")
    k = max(19, round(s * 2.05))
    h = cv.morphologyEx(raw, cv.MORPH_OPEN, np.ones((1, k), np.uint8))
    v = cv.morphologyEx(raw, cv.MORPH_OPEN, np.ones((k, 1), np.uint8))
    rules = cv.dilate(h | v, np.ones((3, 3), np.uint8))
    return raw, raw & (1 - rules), rules


def components(mask, s):
    # Original pixels own a unique dilated label. Both masks share the same origin.
    radius = max(1, round(s / 25))
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    n, lab, bb, _ = cv.connectedComponentsWithStats(cv.dilate(mask, kernel), connectivity=8)
    weight = np.bincount(lab[mask > 0], minlength=n)
    assert not weight[0] and weight.sum() == mask.sum()
    return lab, np.c_[bb[1:], weight[1:]].tolist(), radius


def calibrate(pairs):
    samples = []
    for gray, wh in pairs:
        s = scale(*wh)
        a = source(gray, s)
        m = clean(a, s, 12)[1]
        h, w = m.shape
        m[:s] = 0
        m[-s:] = 0
        m[:, : w // 10] = 0
        m[:, -w // 10 :] = 0
        if m.sum() >= s * s:
            samples.append(float(np.percentile(a[m > 0], 87)))
    return dict(body_samples=samples, paper_contrast=float(np.clip(max(samples or [100]), 60, 170)))


def count(mask, k):
    return cv.boxFilter(mask, cv.CV_32F, (k, k), normalize=False, borderType=cv.BORDER_CONSTANT)


def evaluate(gray, kind, wh, ref, geom):
    if kind == "top_margin":
        return evaluate_margin(gray, wh, ref, geom)
    s = scale(*wh)
    h, w = gray.shape
    delta = source(gray, s)
    q = ref["paper_contrast"]
    raw, weak, ru = clean(delta, s, 10)
    strong = ((delta >= max(28, round(0.39 * q))) & (weak > 0)).astype("uint8")
    mid = ((delta >= max(17, round(0.23 * q))) & (weak > 0)).astype("uint8")
    _, comp, radius = components(weak, s)

    # Stroke starts on two axes. Grid hits at neighboring centers are consolidated, not counted as lines.
    def starts(m):
        return m & (1 - np.pad(m[:, :-1], ((0, 0), (1, 0)))), m & (
            1 - np.pad(m[:-1], ((1, 0), (0, 0)))
        )

    dx, dy = starts(mid)
    lx, ly = starts(weak)
    hits = []
    ambiguous = 0
    edge_hits = 0
    for fac in (0.67, 1.0, 1.25):
        k = max(7, round(s * fac))
        stride = max(2, k // 5)
        step = max(2, k // 6)
        if h < k or w < k:
            continue
        xi = np.arange(k // 2, w - k // 2, step)
        yi = np.arange(k // 2, h - k // 2, stride)

        def totals(m):
            return count(m, k)[np.ix_(yi, xi)]

        a, b, c, x, y, u, v = map(totals, [weak, mid, strong, dx, dy, lx, ly])
        plaus = (a >= 0.052 * k * k) & (a < 0.77 * k * k) & (u >= 0.92 * k) & (v >= 0.92 * k)
        # Blank requires lack of even weaker coherent 2D evidence. Edge candidates remain reviewable.
        weak_zone = (
            (yi[:, None] >= 0.55 * k)
            & (yi[:, None] < h - 0.55 * k)
            & (xi[None, :] >= 0.55 * k)
            & (xi[None, :] < w - 0.55 * k)
        )
        ambiguous += int((plaus & weak_zone).sum())
        core = (xi >= 0.087 * w) & (xi <= 0.913 * w)
        ycore = (yi >= max(0.58 * k, 0.045 * h)) & (yi <= h - max(0.62 * k, 0.04 * h))
        edge_hits += int((plaus & ~core[None, :] & ycore[:, None]).sum())
        qualified = (
            plaus
            & (c >= 0.053 * k * k)
            & (b >= 0.084 * k * k)
            & (b <= 0.57 * k * k)
            & (x >= 1.23 * k)
            & (y >= 1.23 * k)
            & (c >= a * 0.26)
            & (b >= a * 0.47)
            & ycore[:, None]
            & core[None, :]
        )
        # One sequence per x sample, no boxes are counted as independently recognized symbols.
        for j in np.where(qualified.any(0))[0]:
            pts = []
            group = []
            for r in np.where(qualified[:, j])[0]:
                yp = int(yi[r])
                if group and yp - group[-1][1] > k * 1.80:
                    pts.append(group)
                    group = []
                if not group or yp - group[-1][1] >= k * 0.83:
                    group.append([int(xi[j]), yp, int(c[r, j]), int(x[r, j]), int(y[r, j])])
            if group:
                pts.append(group)
            for g in pts:
                hits.append(
                    dict(k=k, x=int(xi[j]), centers=g, n=len(g), span=g[-1][1] - g[0][1] + k)
                )
    tracks = []
    for a in sorted(hits, key=lambda x: (-x["n"], -x["span"])):
        if all(abs(a["x"] - z["x"]) >= max(a["k"], z["k"]) * 0.9 for z in tracks):
            tracks.append(a)
    longest = max([a["n"] for a in tracks] or [0])
    runs = sum(a["n"] >= 2 for a in tracks)
    inner = weak.copy()
    inner[: max(2, round(0.44 * s))] = 0
    inner[-max(2, round(0.44 * s)) :] = 0
    inner[:, : max(2, round(0.04 * w))] = 0
    inner[:, -max(2, round(0.04 * w)) :] = 0
    _, icc, _ = components(inner, s)
    fragments = sum(z[-1] >= max(5, 0.018 * s * s) and min(z[2:4]) >= 0.16 * s for z in icc)
    # Compare a short row against the full image, including edge remnants. Avoid declaring thin glyphs blank.
    stroke = max([z[-1] for z in icc if max(z[2:4]) >= 0.4 * s and max(z[2:4]) < 2 * s] or [0])
    if kind == "full_fallback":
        state, why = "pending", "frame_unreliable_full_half"
    elif longest >= 5 or runs >= 3:
        state, why = "verified", "stable_dark_2d_strokes_in_vertical_sequence"
    elif (
        not raw.any()
        and gray.std() < 2
        and not geom.get("boxes")
        and not geom.get("count_columns")
    ):
        state, why = "blank", "flat_uniform_no_stroke_or_geometry_support"
    else:
        state = "pending"
        why = "body_insufficient_character_structure"
    ft = dict(
        scale=s,
        local_sigma=max(2, s * 0.24),
        reference=ref,
        thresholds=[10, max(17, round(0.23 * q)), max(28, round(0.39 * q))],
        paper_p90=float(np.percentile(gray, 90)),
        ink_p10=float(np.percentile(gray, 10)),
        sharpness=float(cv.Laplacian(gray, cv.CV_32F).var()),
        weak=int(weak.sum()),
        mid=int(mid.sum()),
        strong=int(strong.sum()),
        line_pixels=int((raw - weak).sum()),
        dark_ratio=float((gray < 100).mean()),
        dilation_radius=radius,
        components=len(comp),
        component_sum=sum(z[-1] for z in comp),
        weak_windows=ambiguous,
        edge_windows=edge_hits,
        interior_fragments=fragments,
        max_short_stroke=stroke,
        longest=longest,
        distinct_runs=runs,
        tracks=tracks,
        geometry_support=geom,
    )
    return dict(
        evidence_state=state,
        decision_reason=why,
        recognition_scheduled=state != "blank",
        evidence_features=ft,
    )
