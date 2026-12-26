"""M1 row spans to native regions and one-pass original-image crops."""

import math

import numpy as np

from . import decode4, decode_d4m, geo4, variants
from .g4 import _g4_local
from .projection import project
from ..schema import HalfPage, LayoutResult, Region, stable_id


def vertices(b):
    x, y, X, Y = b
    return np.array(((x, y), (X, y), (X, Y), (x, Y)), dtype=float)


def transform(points, matrix):
    m = np.column_stack((points, np.ones(len(points)))) @ np.asarray(matrix).T
    return m[:, :2] / m[:, 2, None]


def envelope(q):
    return [*np.min(q, axis=0).tolist(), *np.max(q, axis=0).tolist()]


def union(boxes):
    return envelope(np.concatenate([vertices(b) for b in boxes]))


def contains(outer, inner):
    return all(x <= y + 1e-7 for x, y in zip(outer[:2], inner[:2])) and all(
        x >= y - 1e-7 for x, y in zip(outer[2:], inner[2:])
    )


def identity_half(meta, box):
    w, h = meta["image_width"], meta["image_height"]
    x, y, X, Y = box
    part = stable_id(meta["page_id"], "reference-image-coordinates", box)
    a = [[1.0, 0.0, -x], [0.0, 1.0, -y], [0.0, 0.0, 1.0]]
    inv = [[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]]
    return HalfPage(
        part,
        stable_id(part, "identity"),
        list(box),
        [w, h],
        [X - x, Y - y],
        a,
        np.eye(3).tolist(),
        a,
        inv,
    )


def column_frame(meta, col):
    if col.get("half"):
        half = HalfPage.from_dict(col["half"])
    else:
        w, h = meta["image_width"], meta["image_height"]
        original = envelope(
            transform(vertices([0, 0, col["width"], col["height"]]), col["inverse"])
        )
        x, X = original[0], original[2]
        box = (
            (0, 0, w // 2, h) if X <= w // 2 else (w // 2, 0, w, h) if x >= w // 2 else (0, 0, w, h)
        )
        half = identity_half(meta, box)
    mapping = np.asarray(half.forward) @ np.asarray(col["inverse"])
    if not np.allclose(
        mapping,
        np.array([[1, 0, mapping[0, 2]], [0, 1, mapping[1, 2]], [0, 0, 1]]),
        atol=1e-6,
        rtol=0,
    ):
        raise ValueError("physical-column grid is not an integer translation of its deskew half")
    offset = mapping[[0, 1], 2]
    if not np.allclose(offset, np.rint(offset), atol=1e-6, rtol=0):
        raise ValueError("non-integer deskew crop origin")
    return half, np.rint(offset).astype(int).tolist()


def shifted(box, offset):
    return [v + offset[i % 2] for i, v in enumerate(box)]


def legal_box(box, half):
    lim = [0, 0, *half.deskew_size]
    if box[0] >= box[2] or box[1] >= box[3] or not contains(lim, box):
        return None
    q = transform(vertices(box), half.inverse)
    if not contains(half.bbox, envelope(q)):
        return None
    q[:, 0] = q[:, 0].clip(half.bbox[0], half.bbox[2])
    q[:, 1] = q[:, 1].clip(half.bbox[1], half.bbox[3])
    return q.tolist()


def decode(prob, col, clean, rules):
    segments, _ = decode4.decode(prob, col["width"], col["height"], "D4", clean, rules)
    segments, _ = decode_d4m.filter_main(
        segments, len(prob), col["width"], col["height"], clean, rules, "D4m-L"
    )
    return variants.regroup(segments, prob, clean, col["width"], col["height"], "C1")[0]


def bounds(b, limits):
    return [
        max(limits[0], math.floor(b[0])),
        max(limits[1], math.floor(b[1])),
        min(limits[2], math.ceil(b[2])),
        min(limits[3], math.ceil(b[3])),
    ]


def ink_box(mask, b):
    x, y, X, Y = b
    yy, xx = np.where(mask[y:Y, x:X])
    if len(xx):
        return [int(xx.min()) + x, int(yy.min()) + y, int(xx.max()) + x + 1, int(yy.max()) + y + 1]
    return None


def make_track(result, half, offset, col, kind, ident, parent, data, raw, rules):
    layout, ink, crop = (shifted(data[k], offset) for k in ("layout", "ink", "crop"))
    review = list(data.get("reasons", []))
    if not contains(layout, ink) or not contains(crop, ink):
        raise ValueError("three-frame containment violated")
    quad = legal_box(layout, half)
    if quad is None:
        return None
    cq = legal_box(crop, half)
    if cq is None:
        # Clipping a rotated crop would no longer represent this ink extent.
        review.append("crop_outside_half")
    evidence = dict(
        review_reasons=review,
        deskew_ink_bbox=ink,
        deskew_crop_bbox=crop,
        mask_evidence=data.get("evidence", {}),
    )
    x, y, X, Y = data["crop"]
    evidence["raw_crop_pixels"] = int(raw[y:Y, x:X].sum()) if raw is not None else None
    evidence["rule_crop_pixels"] = int(rules[y:Y, x:X].sum())
    evidence["seam_column_x"] = data.get("seam")
    region = Region(
        ident,
        kind,
        envelope(np.array(quad)),
        quad=quad,
        deskew_bbox=layout,
        layout_bbox=envelope(np.array(quad)),
        ink_bbox=envelope(transform(vertices(ink), half.inverse)),
        crop_bbox=envelope(np.array(cq)) if cq is not None else None,
        transform_id=half.transform_id,
        half_page_id=half.half_page_id,
        physical_column_id=col["id"],
        parent_region_id=parent,
        group_id=parent,
        evidence=evidence,
        pending_reasons=review,
        status="partial" if review else "ok",
    )
    if cq is not None:
        entry = dict(
            region_id=ident,
            region_type=kind,
            half_page_id=half.half_page_id,
            transform_id=half.transform_id,
            crop_quad=cq,
            deskew_crop_bbox=[int(i) for i in crop],
        )
        result.crop_index.append(entry)
    return region


def build(meta, columns, mask_inputs, segments, splitter):
    page = LayoutResult(**meta, engine_version="layout-v2/0.6.0")
    half_index = {}
    for i, col in enumerate(columns):
        half, offset = column_frame(meta, col)
        half_index[half.half_page_id] = half
        reg_args = dict(transform_id=half.transform_id, half_page_id=half.half_page_id)
        page.candidates.append(
            Region(
                col["id"],
                "column",
                col["box"],
                **reg_args,
                evidence={
                    "original_to_column": col["forward"],
                    "column_to_original": col["inverse"],
                    "column_to_deskew_translation": offset,
                    "W": col["width"],
                    "H": col["height"],
                    "valid": col.get("valid"),
                    "guard_rejected": col["reject"],
                }
            )
        )
        if col["reject"]:
            continue
        raw, clean, rules = mask_inputs[i]
        height, width = clean.shape
        seq = segments[i]
        parents = project(col, seq, col["valid"])[1:]
        for pred, seg in zip(parents, seq, strict=True):
            ident, kind = pred["region_id"], pred["region_type"]
            scale = col["valid"] / col["height"]
            y0, y1 = seg["y0"] / scale, seg["y1"] / scale
            local = [0, y0, col["width"], y1]
            band = bounds(local, [0, 0, width, height])
            evidence = {"probability_rows": [seg["y0"], seg["y1"]], "column_y": [y0, y1]}
            if kind == "single_unknown":
                g4 = _g4_local(geo4.locate(clean, rules, y0, y1, "G3"), clean)
                kind = "single_" + g4["side"]
                slot = g4["layout_bbox"]
                _, bbox = geo4.project(
                    slot, col["inverse"], meta["image_width"], meta["image_height"]
                )
                structure = shifted(slot, offset)
                sq = legal_box(structure, half)
                region = Region(
                    ident,
                    kind,
                    bbox,
                    **reg_args,
                    physical_column_id=col["id"],
                    layout_bbox=bbox,
                    evidence=evidence
                )
                if sq is not None and np.allclose(
                    envelope(np.asarray(sq)), bbox, atol=1e-5, rtol=0
                ):
                    region.quad, region.deskew_bbox = sq, structure
                inside = [
                    math.ceil(slot[0]),
                    math.ceil(slot[1]),
                    math.floor(slot[2]),
                    math.floor(slot[3]),
                ]
                ink = ink_box(clean, inside)
                if ink is not None:
                    tmp = make_track(
                        page,
                        half,
                        offset,
                        col,
                        kind,
                        ident,
                        None,
                        {
                            "layout": slot,
                            "ink": ink,
                            "crop": ink,
                            "reasons": ["single_side_unsure"] if kind == "single_unknown" else [],
                        },
                        raw,
                        rules,
                    )
                    if tmp:
                        region.ink_bbox, region.crop_bbox = tmp.ink_bbox, tmp.crop_bbox
                        region.evidence.update(tmp.evidence)
                        region.pending_reasons = tmp.pending_reasons
                if region.ink_bbox is None:
                    region.pending_reasons.append("single_no_reliable_ink")
                page.candidates.append(region)
                continue
            parent = Region(
                ident,
                kind,
                pred["bbox"],
                **reg_args,
                physical_column_id=col["id"],
                layout_bbox=pred["bbox"],
                evidence=evidence,
                group_id=ident if kind == "double" else None
            )
            page.candidates.append(parent)
            if kind == "main":
                rect = shifted(band, offset)
                quad = legal_box(rect, half)
                if quad is None:
                    # Integer enclosure may project one pixel past a rotated half.
                    # Move only the offending edge, never the structural rectangle.
                    for edge in (0, 2, 1, 3):
                        trial = rect.copy()
                        trial[edge] += 1 if edge < 2 else -1
                        quad = legal_box(trial, half)
                        if quad is not None:
                            rect = trial
                            parent.pending_reasons.append("main_crop_rounding_at_half_boundary")
                            break
                if quad is None:
                    parent.pending_reasons.append("main_crop_outside_half")
                else:
                    parent.crop_bbox = envelope(np.asarray(quad))
                    page.crop_index.append(
                        dict(
                            region_id=ident,
                            region_type=kind,
                            half_page_id=half.half_page_id,
                            transform_id=half.transform_id,
                            crop_quad=quad,
                            deskew_crop_bbox=rect,
                        )
                    )
            if kind != "double":
                continue
            res = splitter(
                clean,
                [0, 0, width, height],
                {"state": "SMALL", "y0": band[1], "y1": band[3]},
                raw=raw,
                rules=rules,
            )
            parent.pending_reasons = list(res["reasons"])
            parent.evidence.update(seam=res["seam"], seam_evidence=res["evidence"])
            tracks = []
            for side, part in res["tracks"].items():
                part = dict(part, seam=res["seam"])
                child = make_track(
                    page, half, offset, col, side, stable_id(ident, side), ident, part, raw, rules
                )
                if child:
                    setattr(parent, side + "_id", child.region_id)
                    tracks.append(child)
            if len(tracks) < 2:
                parent.pending_reasons.append("missing_reliable_track")
            page.candidates.extend(tracks)
    page.halves = list(half_index.values())
    return page
