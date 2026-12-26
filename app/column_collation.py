"""Edit H1 columns while keeping the canonical OCR blocks and their citations."""
from collections import defaultdict

from ocr.h1_v2.column_alignment import partition_after_edit

from . import collation
from .ocr_columns import column_payload
from .schemas import Block, source_hash_of


def editor_rows(page, parents, version, resolve_image, reviews=None):
    """Only expose slices verified against this snapshot, never client-supplied offsets."""
    if page.get("engine") != "h1_v2":
        return parents
    payload = column_payload(page, parents, version, resolve_image, reviews=reviews)
    alignment = payload.get("column_alignment") or {}
    by_parent = defaultdict(list)
    for column in alignment.get("columns", []):
        if column.get("original_range") and column.get("source_ranges"):
            by_parent[column["parent_block_ref"]].append(column)
    result = []
    for parent in parents:
        ref = parent["block_ref"]
        original = parent["text_original"]
        columns = by_parent.get(ref)
        if not columns:
            result.append(parent)
            continue
        for column in columns:
            cid = column["column_id"]
            lo, hi = column["original_range"]
            ranges = column["source_ranges"]
            start, end = ranges[0][0], ranges[-1][1]
            text = parent["text"][start:end]
            # A page-local R01 alone could silently refer to different OCR after a rerun.
            key = source_hash_of(alignment["image_sha256"], ref, original, lo, hi, cid, column["original_quad"])
            box = column["original_bbox"]
            locatable = bool(box and "outside_image" not in column["alignment_reasons"])
            label = cid if column["physical_column_index"] else (
                ("右" if column["side"] == "right" else "左") + "未定位段" + str(column["reading_order"] + 1))
            result.append({
                **parent, "block_ref": "column:" + key, "parent_block_ref": ref,
                "parent_line_id": parent["line_id"], "line_id": label, "column_id": cid,
                "source_range": [start, end], "original_range": [lo, hi],
                "physical_ids": column.get("merged_columns", [cid]),
                "text": text, "quote": text, "text_original": original[lo:hi],
                "edited": text != original[lo:hi], "bbox": box if locatable else None,
                "locatable": locatable, "review_required": column["review_required"],
                "review_status": column.get("review_status"),
                "col_id": column["physical_column_index"], "reading_order": column["reading_order"],
            })
    return result


def parse_edits(raw, blocks, rows, *, draft=False):
    """Drafts retain individual reasons. Preview and confirmation use whole source blocks."""
    columns = {r["block_ref"]: r for r in rows if r.get("column_id")}
    if not columns:
        return collation.parse_changes(raw, blocks)
    virtual = [Block(block_ref=key, line_id=row["line_id"], text=row["text"])
               for key, row in columns.items()]
    edits = collation.parse_changes(raw, [*blocks, *virtual])
    whole = {c["block_ref"] for c in edits if c["block_ref"] not in columns}
    grouped = defaultdict(dict)
    for edit in edits:
        column = columns.get(edit["block_ref"])
        if not column:
            continue
        ref = column["parent_block_ref"]
        if ref in whole:
            raise collation.CollationInputError("同一半页不能同时提交整块和逐列修订")
        edit["column_id"] = column["column_id"]
        edit["parent_block_ref"] = ref
        grouped[ref][edit["block_ref"]] = edit

    combined = [c for c in edits if c["block_ref"] in whole]
    # Parent edits, including restored drafts, must use server-derived ranges.
    for edit in combined:
        source = [(r["physical_ids"], *r["source_range"]) for r in columns.values()
                  if r["parent_block_ref"] == edit["block_ref"]]
        partition = partition_after_edit(edit["before"], edit["after"], source)
        if partition:
            edit.update(column_spans=partition["spans"], column_groups=partition["groups"])
    for block in blocks:
        ref = block.block_ref
        if ref not in grouped:
            continue
        changes = grouped[ref]
        spans, parts, groups = {}, [], []
        cursor = offset = 0
        for key, row in columns.items():
            if row["parent_block_ref"] != ref:
                continue
            start, end = row["source_range"]
            groups.append(row["physical_ids"])
            separator = block.text[cursor:start]
            value = changes[key]["after"] if key in changes else row["text"]
            parts.extend((separator, value))
            offset += len(separator)
            spans[row["column_id"]] = [offset, offset + len(value)]
            offset += len(value)
            cursor = end
        after = "".join(parts) + block.text[cursor:]
        if len(after) > collation.MAX_BLOCK_TEXT:
            raise collation.CollationInputError(f"合并后的正文超过 {collation.MAX_BLOCK_TEXT} 字")
        if after == block.text:
            raise collation.CollationInputError("修订只移动了列边界，请核对各列文字")
        reasons = [f'{c["line_id"]} {c["reason"]}' for c in changes.values() if c["reason"]]
        change = dict(block_ref=ref, line_id=block.line_id, before=block.text, after=after,
                      reason="、".join(reasons)[:collation.MAX_REASON], column_changes=list(changes.values()),
                      column_spans=spans, column_groups=groups)
        annotations = {(c["annotation_id"], c["annotation_revision"])
                       for c in changes.values() if c.get("annotation_id")}
        if len(annotations) > 1:
            raise collation.CollationInputError("同一正文块请分次确认不同讨论结论")
        if annotations:
            change["annotation_id"], change["annotation_revision"] = annotations.pop()
        combined.append(change)
    return edits if draft else combined


def record_columns(ocr, changes, applied):
    """Save the approved partition in the same OCR payload transaction as the text."""
    if ocr.engine != "h1_v2":
        return
    originals = {b.block_ref: b.text_original for b in ocr.blocks}
    by_ref = {c["block_ref"]: c for c in changes}
    saved = ocr.layout.detail.setdefault("collated_columns", {})
    for change in applied:
        ref = change["block_ref"]
        edit = by_ref[ref]
        if "column_changes" in edit:
            change["column_changes"] = edit["column_changes"]
        # Restoring the immutable OCR text also restores its measured columns.
        if change["after"] == originals[ref] or "column_spans" not in edit:
            saved.pop(ref, None)
            continue
        saved[ref] = {"text": change["after"], "original": originals[ref], "spans": edit["column_spans"]}
        if any(len(g)>1 for g in edit.get("column_groups", [])):
            saved[ref]["groups"] = edit["column_groups"]
