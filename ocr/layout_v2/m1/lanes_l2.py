"""Column-local, half-open DOUBLEs. No page identity, labels or language in this interface."""

import numpy as np
import cv2
from .anchor import split_small as anchored, _components, _gap
from .lanes_v2 import expand


def peel(clean, rules, y, Y):
    a = clean[y:Y]
    h, w = a.shape
    extra = np.zeros_like(a)
    proof = []
    raw = clean | rules
    d = max(4, round(w * 0.10))
    for flip in [False, True]:
        view = lambda z: z[:, ::-1] if flip else z
        v = view(a)
        z = view(raw)
        ext = view(extra)
        # A ruled edge has a persistent core. Do not remove connected glyphs.
        for i in range(min(w // 4, d + 1)):
            rows = np.where(v[:, i])[0]
            if not rows.size:
                continue
            start, end = int(rows[0]), int(rows[-1]) + 1
            length = end - start
            outside = np.r_[z[max(0, y - 14) : y, i], z[Y : Y + 14, i]]
            continuation = int(outside.sum())
            aligned = int(view(rules)[max(0, y - 32) : Y + 32, max(0, i - 1) : i + 2].sum())
            fill = float(z[y + start : y + end, i].mean())
            if length < max(9, 0.45 * h) or fill < 0.77:
                continue
            if (
                continuation < 6
                and aligned < 5
                and not (i < d and length >= 0.81 * h and fill > 0.91)
            ):
                continue
            if i >= d and continuation < 10:
                continue
            stripe = v[start:end, i : min(w, i + d + 4)]
            independent = int((stripe.sum(1) <= d).sum())
            if independent < max(5, 0.35 * length):
                continue
            sel = v[:, i].copy()
            # Preserve transversals protruding into the text corridor.
            if i + d + 2 < w:
                sel &= ~v[:, i + 1 : i + d + 3].all(1)
            if not sel.any():
                continue
            ext[:, i] |= sel
            x = w - i - 1 if flip else i
            proof.append(
                dict(
                    box=[x, y + start, x + 1, y + end],
                    pixels=int(sel.sum()),
                    reason="vertical_edge_core",
                    outside=continuation,
                    aligned=aligned,
                    fill=round(fill, 3),
                )
            )
        # Strip only attached narrow burrs with no independent stroke support.
        if ext[:, : d + 1].any():
            for box, n in _components(v & ~ext):
                x, b, X, B = box
                if X > d + 2 or X - x > 3 or n > max(8, h * 0.18):
                    continue
                if ext[b:B, max(0, x - 1) : X + 1].any():
                    sel = v[b:B, x:X] & ~ext[b:B, x:X]
                    ext[b:B, x:X] |= sel
                    proof.append(
                        dict(
                            box=[w - X if flip else x, y + b, w - x if flip else X, y + B],
                            pixels=int(sel.sum()),
                            reason="rule_fringe",
                        )
                    )
    for k in set((0, h - 1)):
        row = a[k]
        points = np.flatnonzero(row)
        if len(points) < 0.72 * w or np.diff(points).max(initial=0) > 2:
            continue
        near = rules[max(0, y + k - 3) : y + k + 4].sum()
        if near < 0.55 * w:
            continue
        mark = row & ~extra[k] & ~a[1 if k == 0 and h > 1 else max(0, k - 1)]
        if mark.any():
            extra[k] |= mark
            proof.append(
                dict(
                    box=[0, k + y, w, k + y + 1],
                    pixels=int(mark.sum()),
                    reason="horizontal_continuation",
                    aligned=int(near),
                )
            )
    return extra, proof


def choose(a, hard=False):
    h, w = a.shape
    proj = a.sum(0)
    cum = np.r_[0, proj.cumsum()]
    n = int(cum[-1])
    if n < 10:
        return None, {}
    l, r = [int(np.searchsorted(cum, n * f)) for f in (0.02, 0.98)]
    l -= 1
    span = r - l
    if span < max(6, 0.29 * w):
        if (l >= 0.46 * w or r <= 0.54 * w) and span < 0.50 * w:
            return None, dict(span=[l, r])
        return None, {}
    if ((l >= 0.46 * w or r <= 0.54 * w) and span < 0.50 * w) or (
        span < 0.48 * w and (r < w * 0.61 or l > w * 0.39)
    ):
        # Two well formed, separated lanes can both be off-centre.
        blocks = [
            b
            for b, m in _components(a)
            if b[2] - b[0] >= 0.10 * w and b[3] - b[1] >= 0.25 * h and m >= 0.15 * n
        ]
        pairs = [
            (u, v)
            for u in blocks
            for v in blocks
            if v[0] - u[2] >= 0.06 * w and not proj[u[2] : v[0]].any()
        ]
        if not pairs:
            if (l >= 0.46 * w or r <= 0.54 * w) and span < 0.50 * w:
                return None, dict(span=[l, r])
            return None, {}
    prior = (l + r) / 2
    cross = (a[:, :-1] & a[:, 1:]).sum(0)
    scores = []
    for s in range(int(np.ceil(l + 0.25 * span)), int(np.floor(l + 0.75 * span)) + 1):
        mass = min(int(cum[s]), n - int(cum[s])) / n
        if hard and mass < 0.15:
            continue
        valley = (proj[s] + proj[s - 1]) / (2 * h)
        dist = abs(s - prior) / span
        penalty = 1.25 * max(0, 0.15 - mass)
        cost = (
            (2 * cross[s - 1] / h + valley) * 1 / (1 + min(1, proj.mean() / h))
            + (1.24 if n > 0.32 * w * h else 2.05) * dist
            + 0.24 * abs(s - w / 2) / w
            + penalty
        )
        if cross[s - 1] == 0 and valley == 0 and mass >= 0.075:
            cost -= 0.15
        scores.append((float(cost), dist, s, mass))
    for cost, _, s, mass in sorted(scores):

        def supported(z):
            return any(
                n >= max(4, w * 0.14) and (box[2] - box[0]) >= max(2, 0.11 * span)
                for box, n in _components(z)
            )

        if not supported(a[:, : s - 1]) or not supported(a[:, s + 1 :]):
            continue
        if (
            cross[s - 1] > 0.82 * h
            and min(proj[s - 1], proj[s]) > 0.91 * h
            and np.min(proj[l:r]) > 0.84 * h
        ):
            continue
        return s, dict(
            span=[l, r],
            balance=mass,
            seam_cost=cost,
            prior_x=prior,
            crossing_pixels=int(cross[s - 1]),
        )
    return None, dict(span=[l, r], prior_x=prior)


def recover(a, lo, hi, y, slot):
    h, w = a.shape
    pieces = [([b[0] + lo, b[1] + y, b[2] + lo, b[3] + y], n) for b, n in _components(a[:, lo:hi])]
    if not pieces:
        return
    lane = min(hi - lo, w / 2)
    peak = max(n for b, n in pieces)

    def center(b):
        return (b[0] + b[2]) / 2

    def fringe(b):
        x, t, X, T = b
        inner = hi - x if lo == 0 else X - lo
        return inner < lane * 0.32 or (
            inner < lane * 0.55 and (t == y or T == y + h) and T - t < lane * 0.5
        )

    def good(b, n):
        x, t, X, T = b
        dx = X - x
        if fringe(b) and n < 0.45 * peak:
            return False
        if (x == lo or X == hi) and dx <= max(2, 0.13 * lane):
            return False
        return n >= max(4, 0.12 * peak) or (dx >= 0.38 * lane and n >= lane * 0.36)

    possible = [(b, n) for b, n in pieces if good(b, n)]
    if not possible:
        return
    strong = [(b, n) for b, n in possible if n >= 0.15 * peak]
    if not strong:
        strong = [max(possible, key=lambda p: p[1])]
    mid = sum(center(b) * n for b, n in strong) / sum(n for b, n in strong)
    core = [
        b
        for b, n in possible
        if abs(center(b) - mid) <= 0.49 * lane
        and (n >= 0.15 * peak or min(_gap(b, t)[1] for t, _ in strong) <= 1.5 * lane)
    ]
    if not core:
        return
    # Exclude small end fragments at the seam after a genuine line gap.
    if len(core) > 1:
        base = max(strong, key=lambda pair: pair[1])[0]
        core = [
            b
            for b in core
            if not (
                b != base
                and b[3] == y + h
                and b[3] - b[1] < 0.47 * lane
                and _gap(b, base)[1] > 0.42 * lane
                and (hi - b[0] if lo == 0 else b[2] - lo) < 0.67 * lane
            )
        ]
        if not core:
            return
    weak = []
    for b, n in pieces:
        x, t, X, T = b
        if b in core or n < 2 or fringe(b):
            continue
        if T == y + h and T - t < 0.47 * lane and min(_gap(b, k)[1] for k in core) > 0.42 * lane:
            continue
        if (x == lo or X == hi) and X - x <= max(2, 0.14 * lane):
            continue
        if min(_gap(b, k)[1] for k in core) > max(3, 0.45 * lane):
            continue
        if abs(center(b) - mid) > 0.47 * lane and not any(_gap(b, k)[0] == 0 for k in core):
            continue
        if n < max(4, 0.06 * peak) and min(max(_gap(b, k)) for k in core) > max(2, 0.16 * lane):
            continue
        weak.append(b)
    keep = core + weak
    x, t, X, T = [f(b[i] for b in keep) for i, f in enumerate([min, min, max, max])]
    # A narrow seam-side projection beyond a clear break in the same-side
    # central corridor is often the overhang of the other, longer lane.
    if h > w and T - t > lane * 1.45 and T - t >= h * 0.75:
        region = a[t - y : T - y, x:X]
        corridor = (
            region[:, : max(1, round(0.63 * (X - x)))]
            if lo == 0
            else region[:, round(0.37 * (X - x)) :]
        )
        rows = np.flatnonzero(corridor.sum(1) >= max(2, 0.13 * lane))
        if len(rows) >= lane * 0.4 and len(region) - rows[-1] > lane * 0.68:
            tail = int(rows[-1]) + 1
            if region[tail:].sum() < 0.15 * region.sum() and not np.any(
                corridor[tail:].sum(1) > max(1, 0.08 * lane)
            ):
                T = t + tail
    m = max(1, int((X - x) * 0.12))
    layout = [max(lo, x - m), max(y, t - m), min(hi, X + m), min(y + h, T + m)]
    if slot and (h <= 0.84 * w or T - t < 0.40 * w) and not (h > w and T - t > 0.35 * w):
        # Structure includes the footprint of a thin glyph. Ink and crop stay physical.
        sidepad = max(m, round(lane * 0.19))
        top, bot = max(y, t - sidepad), min(y + h, T + sidepad)
        size = min(h, round(w * 0.64))
        if bot - top < size:
            top = max(y, min(y + h - size, round((t + T - size) / 2), top))
            bot = max(bot, top + size)
        layout = [max(lo, x - sidepad), top, min(hi, X + sidepad), bot]
    return dict(
        ink=[x, t, X, T],
        layout=layout,
        reasons=[],
        evidence=dict(core=core, extended=weak, discarded=[b for b, n in pieces if b not in keep]),
    )


def split_small(clean, column, band, *, raw=None, rules=None, arm="L2abc", axis=None):
    h, w = clean.shape
    assert column == [0, 0, w, h] and band["state"] == "SMALL"
    y, Y = band["y0"], band["y1"]
    if rules is None:
        rules = np.zeros_like(clean)
    if raw is None:
        raw = clean
    extra, proof = peel(clean, rules, y, Y)
    filtered = clean.copy()
    filtered[y:Y] &= ~extra
    a = filtered[y:Y]
    audit = dict(rules_extra=proof, removed=int(extra.sum()))
    if arm == "L2a":
        out = anchored(filtered, column, band)
        s = out["seam"]
    else:
        s, ev = choose(a, arm == "hard")
        if s is None:
            return dict(
                seam=None,
                reasons=["unsupported_separation_review"],
                tracks={},
                evidence={**audit, **ev},
            )
        # Thick horizontal deletions destroy per-component anchoring.
        # Keep previously supported central tracks on short, saturated bands.
        original = None
        if rules[y:Y].mean() > 0.12 and Y - y < 2 * w:
            old = anchored(clean, column, band)
            orig = old["seam"]
            if (
                orig
                and len(old["tracks"]) == 2
                and abs(orig - w / 2) < 0.1 * w
                and ev["span"][0] + 0.25 * (ev["span"][1] - ev["span"][0])
                <= orig
                <= ev["span"][0] + 0.75 * (ev["span"][1] - ev["span"][0])
            ):
                m = float(min(a[:, :orig].sum(), a[:, orig:].sum()) / a.sum())
                if (
                    m >= 0.15
                    and min(t["ink"][2] - t["ink"][0] for t in old["tracks"].values()) > 0.22 * w
                ):
                    original = old
                    s = orig
                    ev.update(
                        balance=m,
                        crossing_pixels=int((a[:, s - 1] & a[:, s]).sum()),
                        fallback="uncertain_rule_mask",
                    )
        if original is None and (rules[y:Y].mean() > 0.18 and ev["crossing_pixels"] > 0):
            alt = anchored(filtered, column, band)["seam"]
            if (
                alt is not None
                and abs(alt - w / 2) < 0.1 * w
                and abs(alt - ev["prior_x"]) <= 0.23 * (ev["span"][1] - ev["span"][0])
            ):
                bal = float(min(a[:, :alt].sum(), a[:, alt:].sum()) / a.sum())
                if bal >= 0.15:
                    s = alt
                    ev.update(
                        balance=bal,
                        crossing_pixels=int((a[:, s - 1] & a[:, s]).sum()),
                        fallback="dense_rule_original",
                    )
        if axis is not None:
            s = axis
            ev.update(
                balance=float(min(a[:, :s].sum(), a[:, s:].sum()) / a.sum()),
                crossing_pixels=int((a[:, s - 1] & a[:, s]).sum()),
                fallback="dense_axis",
                seam_cost=None,
            )
            original = None
        if original is not None and not extra.any():
            out = original
        elif arm in ("L2ab", "hard"):
            out = anchored(filtered, column, band, fixed=s)
        else:
            out = dict(
                seam=s,
                tracks={},
                evidence={},
                reasons=["shared_stroke_review"] if ev["crossing_pixels"] else [],
            )
            for side, lo, hi in [("left", 0, s), ("right", s, w)]:
                tr = recover(a, lo, hi, y, arm != "multi")
                if tr:
                    out["tracks"][side] = tr
        out["evidence"].update(ev)
        if ev["balance"] < 0.15:
            out["reasons"].append("seam_low_balance_review")
    out["evidence"].update(audit)
    for side, tr in out["tracks"].items():
        lo, hi = (0, s) if side == "left" else (s, w)
        x, t, X, T = tr["ink"]
        tr["crop"] = expand(
            tr["ink"], [lo, y, hi, Y], raw | clean | rules, max(1, int(0.12 * (X - x)))
        )
        if rules[t:T, x:X].any() or extra[t - y : T - y, x:X].any():
            tr["reasons"].append("rule_inside_ink_envelope_review")
        if out["evidence"].get("crossing_pixels") and "shared_stroke_review" not in tr["reasons"]:
            tr["reasons"].append("shared_stroke_review")
    if len(out["tracks"]) < 2:
        out["reasons"].append("unsupported_side_review")
    return out
