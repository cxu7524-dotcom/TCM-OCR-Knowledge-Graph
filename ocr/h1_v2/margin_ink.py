"""天头独立门控。只读工作图，所有去线、遮挡操作只影响检测掩膜。"""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class MarginThresholds:
    """对比度以正文实墨为单位，尺寸以半叶估计字宽为单位。"""

    ink_contrast: float = 0.28
    strong_contrast: float = 0.50
    strong_share: float = 0.46
    min_width: float = 0.36
    max_width: float = 2.60
    rule_length: float = 1.8
    band_coverage: float = 0.68
    min_crossings: float = 1.08
    max_stroke_radius: float = 0.12


def _ink(gray, s, q, cfg):
    # 方框均值由 OpenCV 滑动累加。双尺度均有较强反差才记为实墨。
    def residual(radius):
        k = 2 * round(s * radius) + 1
        return cv.subtract(cv.blur(gray, (k, k)), gray)

    low = max(18, round(q * cfg.ink_contrast))
    high = max(32, round(q * cfg.strong_contrast))
    delta = residual(0.47)
    raw = (delta >= low).astype(np.uint8)
    z = max(9, round(s * cfg.rule_length))
    lines = cv.morphologyEx(raw, cv.MORPH_OPEN, np.ones((1, z), np.uint8))
    lines |= cv.morphologyEx(raw, cv.MORPH_OPEN, np.ones((z, 1), np.uint8))

    # 装订暗带要求纵向连续覆盖且有一定宽度，保留靠页边的独立文字。
    paper = float(np.percentile(gray[::3, ::3], 78))
    bands = ((gray < paper - 0.63 * q).mean(0) > cfg.band_coverage).astype(np.uint8)
    bands = cv.morphologyEx(
        bands[None, :], cv.MORPH_OPEN, np.ones((1, max(2, round(0.16 * s))), np.uint8)
    )
    lines |= bands
    # 双横框时，首条跨页横线以下可能是截断的版心字，勿据此判眉批。
    h = len(gray)
    rules = np.flatnonzero((raw.mean(1) > 0.45) & (np.arange(h) > 0.4 * h))
    if rules.size:
        lines[rules[0] :] = 1
    edge = max(1, round(s * 0.035))
    mask = raw & (1 - cv.dilate(lines, np.ones((2 * edge + 1,) * 2, np.uint8)))
    strong = (delta >= high) & (residual(0.27) >= low) & (mask > 0)
    info = dict(
        thresholds=[low, high],
        line_pixels=int(raw.sum() - mask.sum()),
        binding_width=int(bands.sum()),
        frame_y=int(rules[0]) if rules.size else None,
        weak=int(mask.sum()),
        strong=int(strong.sum()),
    )
    return mask, strong, info


def _candidate(ink, strong, s, cfg):
    """在未膨胀的笔画上量宽度、连通度及横纵扫描线的平均入墨次数。"""
    h, w = ink.shape
    area = int(ink.sum())
    density = area / (h * w)
    dark = int(np.count_nonzero(ink & strong))
    if not 0.09 <= density <= 0.50 or dark < max(8, 0.025 * s * s, cfg.strong_share * area):
        return None

    starts_x = np.count_nonzero(ink[:, 1:] > ink[:, :-1], axis=1) + ink[:, 0]
    starts_y = np.count_nonzero(ink[1:] > ink[:-1], axis=0) + ink[0]
    dx, dy = float(starts_x.mean()), float(starts_y.mean())
    # 孤立的圈点、方框、交叉划痕可能也有两个入墨段，要求部分切片存在更复杂的笔画。
    if max((starts_x >= 3).mean(), (starts_y >= 3).mean()) < 0.08:
        return None
    # 带小方框的双列注可能粘为一个宽连通域，此时要求两轴有更密集的交叉。
    minimum = 2.3 if w > 1.6 * s else cfg.min_crossings
    if min(dx, dy) < minimum or dx * dy < (1.75 if dark >= 0.68 * area else 2.0):
        return None

    # 单字可独立触发。细长区域则要求上下都有成组笔画，避免竖线或一串墨点。
    vertical = h > 1.65 * w
    if vertical:
        if dy < 2.0 or min(ink[: h // 2].sum(), ink[h // 2 :].sum()) < 0.24 * area:
            return None
    _, _, boxes, _ = cv.connectedComponentsWithStats(ink)
    # 防止膨胀把一簇孤立小污点误拼成单字。
    if not vertical and (boxes[1:, 2:4] / [w, h]).max() < 0.58:
        return None
    largest = int(boxes[1:, cv.CC_STAT_AREA].max())
    if largest < (0.14 if vertical else 0.28) * area:
        return None
    distance = cv.distanceTransform(ink, cv.DIST_L2, 3)
    radius = float(np.percentile(distance[ink > 0], 90))
    limit = cfg.max_stroke_radius
    if not vertical and w <= 1.6 * s:
        limit *= 2 / 3
    if radius > max(1.5, limit * s):
        return None
    return dict(
        vertical=vertical,
        ink=area,
        strong=dark,
        crossings=[round(dx, 2), round(dy, 2)],
        radius_p90=round(radius, 2),
        largest_component=largest,
    )


def evaluate_margin(gray, wh, ref, geom, thresholds=MarginThresholds()):
    """仅用于 top_margin。待定与空白都跳过，不影响正文及整叶回退。"""
    s = max(10, round(min(wh[0] / 18, wh[1] / 25)))
    mask, strong, features = _ink(gray, s, ref["paper_contrast"], thresholds)
    radius = max(1, round(0.065 * s))
    groups = cv.dilate(mask, np.ones((2 * radius + 1,) * 2, np.uint8))
    n, labels, boxes, _ = cv.connectedComponentsWithStats(groups)
    tracks = []
    for i, (x, y, w, h, _) in enumerate(boxes[1:].tolist(), 1):
        if not thresholds.min_width * s <= w <= thresholds.max_width * s:
            continue
        if h < max(thresholds.min_width * s, 0.62 * w):
            continue
        region = np.s_[y : y + h, x : x + w]
        ink = mask[region] & (labels[region] == i)
        candidate = _candidate(ink, strong[region], s, thresholds)
        if candidate:
            tracks.append(dict(bbox=[x, y, x + w, y + h], **candidate))

    if tracks:
        state, why = "verified", "clear_margin_character_strokes"
    elif features["weak"] < max(5, 0.02 * s * s):
        state, why = "blank", "rules_or_background_without_candidate"
    else:
        state, why = "pending", "no_clear_margin_character_structure"

    features.update(scale=s, reference=ref, components=n - 1, geometry_support=geom, tracks=tracks)
    return dict(
        evidence_state=state,
        decision_reason=why,
        recognition_scheduled=state == "verified",
        evidence_features=features,
    )
