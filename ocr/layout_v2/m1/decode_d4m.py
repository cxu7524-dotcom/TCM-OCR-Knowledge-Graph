"""Apply MAIN-only filtering to the completed, sealed D4 segmentation."""

import math

import numpy as np

from . import decode4

VERSIONS = ("D4", "D4m-L", "D4m-LI")


def main_evidence(a, b, n, width, height, clean, rules):
    y0 = max(0, min(clean.shape[0] - 1, math.floor(a * clean.shape[0] / n)))
    y1 = max(y0 + 1, min(clean.shape[0], math.ceil(b * clean.shape[0] / n)))
    part = clean[y0:y1]
    total = int(part.sum())
    scale = height / n / width
    return dict(
        height_px=(b - a) * height / n,
        length=(b - a) * scale,
        density=float(part.mean()),
        row_fraction=float(np.any(part, axis=1).mean()),
        clean_count=total,
        rule_count=int(rules[y0:y1].sum()) if rules is not None else 0,
        edge=bool(a * scale < 0.20 or (n - b) * scale < 0.20),
    )


def filter_main(segments, n, width, height, clean, rules, version):
    if version not in VERSIONS:
        raise ValueError("unknown D4 variant")
    if version == "D4":
        return segments, []
    kept, removed = [], []
    for index, segment in enumerate(segments):
        if segment["type"] != "main":
            kept.append(segment)
            continue
        a, b = segment["y0"], segment["y1"]
        evidence = main_evidence(a, b, n, width, height, clean, rules)
        # D4 already consolidates consecutive MAIN rows. Only protect the
        # middle of three MAIN fragments when separated by tiny blank gaps.
        scale = height / n / width
        flank = (
            not evidence["edge"]
            and 0 < index < len(segments) - 1
            and segments[index - 1]["type"] == segments[index + 1]["type"] == "main"
            and (a - segments[index - 1]["y1"]) * scale <= 0.06
            and (segments[index + 1]["y0"] - b) * scale <= 0.06
        )
        reasons = []
        if evidence["length"] < 0.35 and not flank:
            reasons.append("short_isolated_main")
        if version == "D4m-LI":
            if evidence["density"] < 0.018 or evidence["row_fraction"] < 0.15:
                reasons.append("insufficient_ink")
            if (
                evidence["edge"]
                and evidence["rule_count"] > evidence["clean_count"]
                and evidence["length"] < 0.55
            ):
                reasons.append("edge_rule")
        if reasons:
            removed.append(dict(index=index, y0=a, y1=b, reasons=reasons, **evidence))
        else:
            kept.append(segment)
    return kept, removed


def decode(probs, width, height, version, clean, rules=None):
    segments, trace = decode4.decode(probs, width, height, "D4", clean, rules)
    filtered, removed = filter_main(segments, len(probs), width, height, clean, rules, version)
    return filtered, trace, removed
