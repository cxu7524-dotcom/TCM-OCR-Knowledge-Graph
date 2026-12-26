"""Project human OCR decisions onto a fresh view, leaving the OCR snapshot untouched."""
import hashlib
import json


def _key(*fields):
    raw = json.dumps(fields, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _targets(page, alignment):
    layout = page.get("layout")
    detail = layout.get("detail") if isinstance(layout, dict) else None
    if not isinstance(detail, dict):
        return
    image = detail.get("image_sha256")
    seen = set()
    for source in ("raw_regions", "body_pending"):
        rows = detail.get(source)
        # Current H1 snapshots store the two pending summaries as strings.
        if not isinstance(rows, list):
            continue
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or not (row.get("review_required") or row.get("evidence_state") == "pending"):
                continue
            # 历史快照保留原始识别串及人工记录，只过滤派生的用户待核列表。
            if row.get("region_type") == "top_margin":
                continue
            identity = _key(row.get("region_id") or [row.get("half_id"), row.get("region_type"), row.get("source_bbox")])
            if identity in seen:
                continue
            seen.add(identity)
            key = _key("region", image, identity, row.get("region_type"), row.get("side"),
                       row.get("original_quad"), row.get("source_bbox"), row.get("parsed_text"),
                       row.get("review_reason") or row.get("decision_reason"))
            yield dict(key=key, source=source, index=index, can_locate=False), None

    for index, col in enumerate((alignment or {}).get("columns", [])):
        if not col.get("review_required"):
            continue
        # Parent offsets can move after a different column is edited. Bind the
        # decision to this column's own content, measured geometry and reason.
        key = _key("column", image, col["algorithm_version"], col["parent_block_ref"], col["column_id"],
                   col.get("original_range"), col["original_quad"], col["operation"], col["alignment_reasons"],
                   col.get("display_text"), [f["text"] for f in col["fragments"]])
        can_locate = bool(col["operation"] == "MATCH" and col["original_quad"] and col["source_ranges"]
                          and "outside_image" not in col["alignment_reasons"])
        yield dict(key=key, source="columns", index=index, can_locate=can_locate), col


def apply_decision(item, column, record):
    """Apply once to a newly derived column, so undo restores measured precision."""
    item.update(status=record.get("status") or "pending", revision=record.get("revision", 0))
    if column is not None:
        column["review_status"] = item["status"]
        if item["status"] == "confirmed" and item["can_locate"]:
            column.update(location_level="column", alignment_status="aligned", review_required=False)


def review_items(page, alignment, reviews):
    items = []
    for item, column in _targets(page, alignment):
        apply_decision(item, column, reviews.get("ocr", {}).get(item["key"], {}))
        items.append(item)
    if alignment is not None:
        alignment["review_count"] = sum(i["source"] == "columns" and i["status"] == "pending" for i in items)
    return items
