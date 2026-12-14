"""Side-effect-free projection of Layout V2 records into legacy contracts.

Returns {"blocks": list[Block], "layout": LayoutResult}. Readings are keyed
by region_id, with explicit "text" and "conf" fields. The native snapshot and
unrepresented regions remain available in layout.detail; this function does
not submit or persist anything.
"""
from __future__ import annotations

import math
import os
from copy import deepcopy

from app.schemas import Block, LayoutResult as LegacyLayoutResult, bbox_valid, source_hash_of
from .schema import LayoutResult


def resolve_engine():
    """Select the requested engine without modifying process configuration."""
    value = os.environ.get("TCM_OCR_LAYOUT_ENGINE", "")
    return value if value in {"legacy", "shadow", "v2"} else "legacy"


def adapt_layout(result, readings=None):
    """Project formal regions in reading order; never invent OCR evidence."""
    if not isinstance(result, LayoutResult):
        raise TypeError("result must be a layout_v2.schema.LayoutResult")
    if readings is not None and not isinstance(readings, dict):
        raise TypeError("readings must be a dict keyed by region_id")
    readings = readings or {}
    native = result.to_dict()
    regions = native["regions"]
    ids = [region["region_id"] for region in regions]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate region_id")
    by_id = {r["region_id"]: r for r in regions}
    order = native["reading_order"]
    if len(order) != len(set(order)) or any(region_id not in by_id for region_id in order):
        raise ValueError("duplicate or dangling reading_order")
    region_orders = [r["reading_order"] for r in regions if r["reading_order"] is not None]
    if len(region_orders) != len(set(region_orders)):
        raise ValueError("duplicate region reading_order")
    for region in regions:
        seen = set()
        current = region["region_id"]
        while current in by_id:
            if current in seen:
                raise ValueError("parent cycle")
            seen.add(current)
            current = by_id[current]["parent_region_id"]

    refs = {region_id: f"{result.page_id}:{region_id}" for region_id in ids}
    explicit = {region_id: index for index, region_id in enumerate(order)}
    indexed = list(enumerate(regions))
    indexed.sort(key=lambda item: (
        0, explicit[item[1]["region_id"]], item[0]
    ) if item[1]["region_id"] in explicit else (
        1, item[1]["reading_order"] if item[1]["reading_order"] is not None else float("inf"), item[0]
    ))
    pending, cols, eligible = [], [], {}
    for index, region in enumerate(regions):
        region_id = region["region_id"]
        parent = region["parent_region_id"]
        reading = readings.get(region_id)
        text = reading.get("text") if isinstance(reading, dict) else None
        conf = reading.get("conf") if isinstance(reading, dict) else None
        reasons = []
        kind = region["region_type"]
        if kind not in {"main", "right", "left", "single_right", "single_left"}:
            reasons.append("structural_or_unrepresentable_type")
        if region["status"] not in {"complete", "completed"} or region["pending_reasons"]:
            reasons.append("region_incomplete")
        if not isinstance(text, str) or not text.strip():
            reasons.append("missing_text")
        if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(conf) or not 0 <= conf <= 1:
            reasons.append("missing_or_invalid_confidence")
        if not bbox_valid(region["bbox"]) or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in region["bbox"]
        ):
            reasons.append("invalid_bbox")
        entry = {"region_id": region_id, "block_ref": refs[region_id],
                 "parent_region_id": parent, "region_type": kind,
                 "bbox": deepcopy(region["bbox"]),
                 "reading_order": region["reading_order"], "native_index": index}
        if kind == "column":
            cols.append(deepcopy(entry))
        if reasons:
            pending.append({**entry, "reasons": reasons, "reading": deepcopy(reading)})
        else:
            eligible[region_id] = (text, conf)

    blocks = []
    for _, region in indexed:
        region_id = region["region_id"]
        if region_id not in eligible:
            continue
        text, conf = eligible[region_id]
        parent = region["parent_region_id"]
        while parent in by_id and parent not in eligible:
            parent = by_id[parent]["parent_region_id"]
        parent_ref = refs[parent] if parent in eligible else ""
        kind = region["region_type"]
        ref = refs[region_id]
        role = {"single_right": "right", "single_left": "left"}.get(kind, kind)
        blocks.append(Block(
            page_id=result.page_id, bbox=deepcopy(region["bbox"]), line_id=region_id,
            reading_order=len(blocks), text=text, conf=conf, block_ref=ref,
            source_hash=source_hash_of(result.page_id, result.image_sha256, region_id),
            kind="small_column_evidence" if role in {"right", "left"} else "paragraph",
            evidence_role=role, parent_block_ref=parent_ref,
            segments=[{"region_id": region_id, "text": text, "conf": conf,
                       "bbox": deepcopy(region["bbox"]), "block_ref": ref}],
        ))
    layout = LegacyLayoutResult(
        page_id=result.page_id, cols=cols, block_order=[b.block_ref for b in blocks],
        engine="layout_v2", is_demo=False,
        note="Projection only; incomplete layouts must not be submitted to production.",
        detail={"native": native, "pending": pending,
                "production_ready": result.status in {"complete", "completed"} and not pending},
    )
    return {"blocks": blocks, "layout": layout}
