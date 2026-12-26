"""Guard an isolated full-width first stroke in a long column after multi-anchor selection."""

from .guarded import split_small as guarded
from .lanes_l2 import expand
import numpy as np


def split_small(clean, column, band, *, raw=None, rules=None, arm="L2p"):
    res = guarded(clean, column, band, raw=raw, rules=rules)
    y, Y = band["y0"], band["y1"]
    w = clean.shape[1]
    if Y - y < 2 * w:
        return res
    if rules is None:
        rules = np.zeros_like(clean)
    if raw is None:
        raw = clean
    s = res["seam"]
    for side, t in res["tracks"].items():
        lo, hi = (0, s) if side == "left" else (s, w)
        x, k, X, K = t["ink"]
        if k - y < 0.35 * w or K - k < w:
            continue
        # Protect a broad detached starter despite a much larger connected body.
        # Restrict to the top character cell, same horizontal corridor and ink
        # separated from the first strong glyph by less than one lane width.
        for b in t["evidence"].get("discarded", []):
            l, u, r, v = b
            if not (
                u - y <= 0.4 * w
                and v < k
                and k - v <= hi - lo
                and r - l >= 0.58 * (hi - lo)
                and r - l >= 1.9 * (v - u)
                and min(r, X) - max(l, x) >= 0.5 * (hi - lo)
            ):
                continue
            ink = [min(x, l), u, max(X, r), K]
            m = max(1, int((ink[2] - ink[0]) * 0.12))
            t["evidence"].update(
                guard="detached_wide_first_stroke", before_guard=t["ink"], restored=b
            )
            t["evidence"]["discarded"].remove(b)
            t["ink"] = ink
            t["layout"] = [max(lo, ink[0] - m), max(y, u - m), min(hi, ink[2] + m), min(Y, K + m)]
            t["crop"] = expand(ink, [lo, y, hi, Y], raw | clean | rules, m)
            t["reasons"].append("detached_starter_review")
            break
    return res
