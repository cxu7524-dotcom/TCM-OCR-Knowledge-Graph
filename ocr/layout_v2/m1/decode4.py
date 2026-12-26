import numpy as np
from . import decode553


_TYPES = ("blank", "main", "double", "single_unknown")


def _runs(labels):
    start = 0
    while start < len(labels):
        end = start + 1
        while end < len(labels) and labels[end] == labels[start]:
            end += 1
        yield start, end, int(labels[start])
        start = end


def decode(probs, width, height, version, clean=None, rules=None):
    """Decode row probabilities; intervals are half-open probability-row indices."""
    if version not in ("D0", "D1", "D2", "D3", "D4"):
        raise ValueError("version must be D0 through D4")
    # Delegate the probability contract to the sealed implementation.
    baseline = decode553.decode(probs)
    if not np.isfinite(width) or not np.isfinite(height) or width <= 0 or height <= 0:
        raise ValueError("width and height must be positive and finite")
    if version == "D4" and clean is None:
        raise ValueError("D4 requires clean")
    for name, mask in (("clean", clean), ("rules", rules)):
        if mask is not None and (
            not isinstance(mask, np.ndarray)
            or mask.ndim != 2
            or mask.dtype != np.bool_
            or 0 in mask.shape
        ):
            raise ValueError(name + " must be a nonempty boolean 2D array")
    if clean is not None and rules is not None and clean.shape != rules.shape:
        raise ValueError("clean and rules must have matching shapes")
    n = len(probs)
    if not n:
        return [], []
    values = probs.astype(np.float64, copy=False)
    padded = np.pad(values, ((1, 1), (0, 0)), mode="edge")
    smooth = (padded[:-2] + 2 * padded[1:-1] + padded[2:]) / 4
    raw = values.argmax(axis=1)
    labels = smooth.argmax(axis=1)
    reasons = [set() for _ in range(n)]
    evidence = [{} for _ in range(n)]
    scale = float(height) / n / float(width)

    if version == "D0":
        labels[:] = 0
        for seg in baseline:
            labels[seg["y0"] : seg["y1"]] = _TYPES.index(seg["type"])
    if version in ("D2", "D3", "D4"):
        # Only bridge a weak gap between equal small-type runs.
        runs = list(_runs(labels))
        for i in range(1, len(runs) - 1):
            a, b, lab = runs[i]
            left, right = runs[i - 1][2], runs[i + 1][2]
            if (
                left == right
                and left in (2, 3)
                and lab != left
                and (b - a) * scale <= 0.06
                and np.mean(values[np.arange(a, b), raw[a:b]]) < 0.75
            ):
                labels[a:b] = left
                for j in range(a, b):
                    reasons[j].add("弱间断桥接")

        # Decisions use the same bridged snapshot, avoiding order-dependent neighbors.
        snapshot = labels.copy()
        runs = list(_runs(snapshot))
        for i, (a, b, lab) in enumerate(runs):
            if lab not in (2, 3):
                continue
            length = (b - a) * scale
            mean = float(values[a:b, lab].mean())
            peak = float(values[a:b, lab].max())
            protected = length >= 0.25 and mean >= 0.85 and peak >= 0.95
            left = runs[i - 1][2] if i else None
            right = runs[i + 1][2] if i + 1 < len(runs) else None
            edge = a * scale < 0.2 or (n - b) * scale < 0.2
            threshold = 0.80 if edge or (left == right == 1 and length < 0.75) else 0.70
            other = np.max(np.delete(values[a:b], lab, axis=1), axis=1)
            core_mask = (values[a:b, lab] >= threshold) & (values[a:b, lab] - other >= 0.30)
            core = max((e - s for s, e, v in _runs(core_mask) if v), default=0) * scale
            ev = {
                "mean": mean,
                "peak": peak,
                "length": length,
                "core": core,
                "core_threshold": threshold,
                "protected": bool(protected),
                "ink": None,
            }
            failure = None
            if not protected and length < 0.50:
                failure = "小字长度不足"
            if version in ("D3", "D4") and not protected and core < 0.125:
                failure = "连续核心不足"
            if version == "D4":
                h, w = clean.shape
                y0 = max(0, min(h - 1, int(np.floor(a * h / n))))
                y1 = max(y0 + 1, min(h, int(np.ceil(b * h / n))))
                region = clean[y0:y1]
                density = float(region.mean())
                row_fraction = float(np.any(region, axis=1).mean())
                total = int(region.sum())
                mid = w // 2
                left_ink = float(region[:, :mid].sum() / total) if total else 0.0
                right_ink = float(region[:, mid:].sum() / total) if total else 0.0
                rule_count = int(rules[y0:y1].sum()) if rules is not None else 0
                ev["ink"] = {
                    "density": density,
                    "row_fraction": row_fraction,
                    "left_fraction": left_ink,
                    "right_fraction": right_ink,
                    "clean_count": total,
                    "rule_count": rule_count,
                }
                if density < 0.018 or row_fraction < 0.15:
                    failure = "墨迹不足判空"
                elif lab == 2 and (left_ink < 0.10 or right_ink < 0.10):
                    failure = "双轨单侧墨迹不足判空"
                elif edge and rules is not None and rule_count > total and density < 0.06:
                    failure = "边缘框线判空"
            for j in range(a, b):
                evidence[j] = ev
            if failure:
                # Explicit ink or probability blank evidence has priority over neighbors.
                blank_evidence = "判空" in failure or float(values[a:b, 0].mean()) > float(
                    values[a:b, 1].mean()
                )
                if blank_evidence:
                    replacement = 0
                    why = failure + "，空白证据优先"
                elif left == right == 1:
                    replacement = 1
                    why = failure + "，两侧大字合并"
                elif left in (0, 1) and left == right:
                    replacement = left
                    why = failure + "，同类近邻合并"
                else:
                    main_score = float(values[a:b, 1].mean()) + 0.05 * ((left == 1) + (right == 1))
                    blank_score = float(values[a:b, 0].mean()) + 0.05 * ((left == 0) + (right == 0))
                    replacement = 1 if main_score > blank_score else 0
                    why = failure + "，近邻及段内概率重判"
                labels[a:b] = replacement
                for j in range(a, b):
                    reasons[j].add(why)
            else:
                for j in range(a, b):
                    reasons[j].add("短段保护" if protected else "小字保留")

    segments = []
    for a, b, lab in _runs(labels):
        if lab:
            segments.append(
                {
                    "type": _TYPES[lab],
                    "y0": a,
                    "y1": b,
                    "confidence": float(values[a:b, lab].mean()),
                }
            )
    # Split raw runs wherever the final interval changes; carry final interval bounds.
    final_bounds = [None] * n
    for a, b, lab in _runs(labels):
        for j in range(a, b):
            final_bounds[j] = (a, b, lab)
    trace = []
    for a, b, raw_label in _runs(raw):
        pos = a
        while pos < b:
            fa, fb, lab = final_bounds[pos]
            end = min(b, fb)
            why = sorted({x for j in range(pos, end) for x in reasons[j]})
            if not why:
                why = ["保留" if raw_label == lab else "平滑或同类合并"]
            evs = [evidence[j] for j in range(pos, end) if evidence[j]]
            trace.append(
                {
                    "y0": a,
                    "y1": b,
                    "raw": _TYPES[raw_label],
                    "final": _TYPES[lab],
                    "start": fa,
                    "end": fb,
                    "reason": "；".join(why),
                    "evidence": {
                        "mean": float(values[pos:end, raw_label].mean()),
                        "peak": float(values[pos:end, raw_label].max()),
                        "length": (end - pos) * scale,
                        "core": evs[0]["core"] if evs else None,
                        "ink": evs[0]["ink"] if evs else None,
                        "small_runs": list({str(e): e for e in evs}.values()),
                    },
                }
            )
            pos = end
    return segments, trace
