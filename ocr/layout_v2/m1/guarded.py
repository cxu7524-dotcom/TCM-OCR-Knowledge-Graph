"""Guarded composition of A, soft B and C with an independent vertical fallback."""

import numpy as np
from .anchor import split_small as classic
from .lanes_l2 import split_small as full, peel, expand


def split_small(clean, column, band, *, raw=None, rules=None, arm="L2g"):
    out = full(clean, column, band, raw=raw, rules=rules)
    y, Y = band["y0"], band["y1"]
    w = clean.shape[1]
    if rules is None:
        rules = np.zeros_like(clean)
    if raw is None:
        raw = clean
    s = out["seam"]
    if not s:
        return out
    if Y - y >= 2 * w:
        e = out["evidence"]
        z = clean[y:Y]
        # When most rows are saturated, a trough may run through a glyph.
        # Use the foreground axis only with full-width support and high crossing.
        if (
            z.mean() > 0.42
            and abs(s - w / 2) > 0.095 * w
            and e["crossing_pixels"] > 0.32 * (Y - y)
            and e["span"][1] - e["span"][0] > 0.78 * w
        ):
            u = int(round((e["prior_x"] + w / 2) / 2))
            proposal = full(clean, column, band, raw=raw, rules=rules, axis=u)
            if len(proposal["tracks"]) == 2 and proposal["evidence"]["balance"] >= 0.15:
                proposal["reasons"].append("dense_axis_review")
                return proposal
        return out
    orig = classic(clean, column, band)
    if not orig["seam"] or abs(orig["seam"] - w / 2) > 0.13 * w or len(orig["tracks"]) != 2:
        return out
    # A plausible old side interval supplies a vertical guard only. No transfer
    # of endpoint estimates across tracks. Keep the balanced seam unchanged.
    dense = rules[y:Y].mean() > 0.12
    extra, _ = peel(clean, rules, y, Y)
    for side, t in out["tracks"].items():
        lo, hi = (0, s) if side == "left" else (s, w)
        prev = orig["tracks"][side]
        a, u, b, v = prev["ink"]
        x, k, X, K = t["ink"]
        if b - a < 0.23 * w or v - u < 0.33 * w:
            continue
        recover = dense and (k - u > 0.20 * w or v - K > 0.20 * w)
        if recover:
            # Retain the old vertical interval across wide missing mask strips.
            new = [min(x, max(lo, a)), min(k, u), max(X, min(b, hi)), max(K, v)]
            why = "rule_gap_vertical_fallback"
        elif K - v > 0.28 * w and abs(k - u) < 0.14 * w and v - u >= 0.4 * w and Y - y >= w:
            # A real additional glyph needs non-trivial same-corridor ink.
            pad = max(1, round((hi - lo) * 0.2))
            zone = (clean[y:Y] & ~extra)[v - y : K - y, lo + pad : hi - pad]
            tail = clean[v:K, lo:hi].sum() / max(1, clean[k:K, lo:hi].sum())
            if zone.size == 0 or (zone.mean() > 0.14 and tail >= 0.15):
                continue
            new = [x, k, X, v]
            why = "sparse_end_guard"
        else:
            continue
        m = max(1, int(0.12 * (new[2] - new[0])))
        t["evidence"].update(before_guard=t["ink"], vertical_anchor=[u, v], guard=why)
        t["ink"] = new
        t["layout"] = [
            max(lo, new[0] - m),
            max(y, new[1] - m),
            min(hi, new[2] + m),
            min(Y, new[3] + m),
        ]
        t["crop"] = expand(new, [lo, y, hi, Y], raw | clean | rules, m)
        t["reasons"].append(why + "_review")
    return out
