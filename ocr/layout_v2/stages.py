"""Adapt supplied Stage 8 geometry without detecting, cropping, or recognizing."""
from __future__ import annotations

from .schema import HalfPage, Region, stable_id


def build_halves(page_id, width, height, stage8) -> list[HalfPage]:
    """Map original page coordinates into each supplied, right-first half."""
    halves = []
    for x0, x1 in stage8.get("halves", []):
        half_id = stable_id(page_id, "half", x0, x1)
        translate = [[1, 0, -x0], [0, 1, 0], [0, 0, 1]]
        identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        halves.append(HalfPage(
            half_page_id=half_id, transform_id=stable_id(half_id, "transform"),
            bbox=[x0, 0, x1, height], original_size=[width, height],
            deskew_size=[x1 - x0, height], original_to_half=translate,
            half_to_deskew=identity, forward=[row[:] for row in translate],
            inverse=[[1, 0, x0], [0, 1, 0], [0, 0, 1]],
            translation=[-x0, 0], padding=[0, 0, 0, 0],
        ))
    return halves


def stage8_candidates(page_id, stage8) -> list[Region]:
    """Convert each Stage 8 record into independent, pending candidates."""
    candidates = []
    for record in stage8.get("records", []):
        stage8_id = record["group_id"]
        ids = {role: stable_id(page_id, stage8_id, role)
               for role in ("main", "double", "right", "left")}
        has_main = record.get("main_bbox") is not None
        reasons = list(record.get("pending_reasons") or [])
        for role, key in (("main", "main_bbox"), ("double", "group_bbox"),
                          ("right", "right_bbox"), ("left", "left_bbox")):
            box = record.get(key)
            if box is None:
                continue
            is_child = role in ("right", "left")
            candidates.append(Region(
                region_id=ids[role], region_type=role, bbox=list(box),
                layout_bbox=list(box),
                coordinate_space={"bbox": "original", "layout_bbox": "original"},
                parent_region_id=(ids["double"] if is_child else
                                  ids["main"] if role == "double" and has_main else None),
                group_id=ids["double"] if role != "main" else None,
                right_id=ids["right"] if role == "double" and record.get("right_bbox") is not None else None,
                left_id=ids["left"] if role == "double" and record.get("left_bbox") is not None else None,
                evidence={"stage8_id": stage8_id, "source": "stage8"},
                status="pending", pending_reasons=reasons[:],
            ))
    return candidates


def segment_regions(*args, **kwargs):
    """Placeholder for segmentation; no formal regions are produced."""
    return {"regions": [], "status": "not_implemented",
            "reason": "region segmentation is not implemented"}


def build_structure(*args, **kwargs):
    """Promote M1 candidates only. Other modes keep their historical contract."""
    if args and getattr(args[0], 'config', {}).get('segmentation_mode') == 'm1_onnx':
        from .structure import build_structure as promote
        return promote(args[0])
    return {"regions": [], "reading_order": [], "status": "not_implemented",
            "reason": "structure construction is not implemented"}


def candidate_crop_index(candidates):
    """Index readable Region candidates in original coordinates; do not crop."""
    return [{"region_id": region.region_id, "region_type": region.region_type,
             "bbox": list(region.bbox), "coordinate_space": "original",
             "crop_bbox": None, "status": "pending", "reason": "crop_not_performed"}
            for region in candidates
            if region.region_type in
            {"main", "right", "left", "single_right", "single_left", "single_unknown"}]
