"""Turn the workbench's *current* SQLite text into reversible physical leaves.

The semantic protocol counts leaves and columns from one. Real scan numbers,
block references and offsets live in origins, never in the provider request.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict

from app import book_generation, store
from app.ocr_columns import column_payload
from extract.deepseek_primary.verification import box
from extract.semantic_card.layout import Layout, TYPES
from extract.semantic_card.protocol import fingerprint


class SourceError(ValueError):
    """A user-correctable source problem. Only these messages may reach the UI."""


_DAMAGE = re.compile(r"[#＃□■�?？]|缺字|闕文|残损|殘缺|〔缺〕")


def source_flags(engine, conf, text, edited, digest, status, geometry):
    """H1 has no glyph score. Only concrete evidence defects require review."""
    flags = []
    if (conf is None and engine != "h1_v2") or (conf is not None and conf < .9):
        flags.append("low_confidence")
    if edited:
        flags.append("edited")
    if not digest or not geometry.get("bbox"):
        flags.append("missing_image")
    if status not in ("", "verified"):
        flags.append("evidence_review")
    if geometry.get("alignment") == "alignment_review":
        flags.append("alignment_review")
    if _DAMAGE.search(text):
        flags.append("damaged")
    return flags


def _image(row):
    path = store.allowed_page_image(row["image_path"] or "")
    if path:
        try:
            with path.open("rb") as stream:
                return path, hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError:
            pass
    return None, ""


def snapshot(conn, book_id, *, include_pages=False):
    """Caller owns one read transaction. No network or image alignment inside it."""
    book = conn.execute("SELECT title FROM books WHERE book_id=?", (book_id,)).fetchone()
    if not book:
        raise SourceError("书籍不存在。")
    epoch = conn.execute("SELECT epoch FROM semantic_epochs WHERE book_id=?", (book_id,)).fetchone()
    manifest = book_generation._manifest(conn, book_id)
    pages, revisions = [], []
    for pid, number, identity, version in manifest:
        row = conn.execute("SELECT * FROM pages WHERE page_id=?", (pid,)).fetchone()
        page, _ = store._effective_ocr_payload(row)
        blocks = [b.to_dict() for b in store._page_blocks(conn, pid, payload=page)]
        path, image_hash = _image(row)
        page.update(page_id=pid, page_no=number, content_version=version, engine=row["engine"],
                    width=row["width"], height=row["height"], is_demo=bool(row["is_demo"]))
        revisions.append([image_hash, fingerprint([blocks, page.get("layout"), page["engine"],
                           page["width"], page["height"], page["is_demo"], row["source_hash"]])])
        if include_pages:
            pages.append((page, blocks, path, image_hash))
    stamp = fingerprint([book_id, epoch[0] if epoch else 0, manifest, revisions])
    return dict(book_id=book_id, title=book[0], stamp=stamp, manifest=manifest, pages=pages)


def _box(bbox, page):
    value = box(bbox)
    if value and value[2] <= page["width"] and value[3] <= page["height"]:
        return value
    return None


def _geometry(page, b, region):
    bounds = _box(b.get("bbox"), page)
    if not bounds:
        return dict(precision="unavailable", bbox=None, quad=None)
    if page["engine"] == "h1_v2":
        level = "half" if region.get("side") in ("left", "right") else "block"
        return dict(precision=level, bbox=bounds, quad=region.get("original_quad"))
    return dict(precision="block", bbox=bounds, quad=None)


def _segments(page, block):
    """Never attach old character geometry to a new string."""
    segs = block.get("segments") or []
    if "".join(s.get("text", "") for s in segs) != block["text"]:
        return []
    out, start = [], 0
    for s in segs:
        if not s["text"]:
            return []
        end = start + len(s["text"])
        kind = s.get("seg_type")
        out.append(dict(s, seg_type=kind if kind in TYPES else "unknown",
                        bbox=_box(s.get("bbox"), page), range=[start, end]))
        start = end
    return out


def _parts(page, block, region, rows):
    """Use exact column partitions. Unassigned whitespace stays on its preceding column."""
    text = block["text"]
    parent = _geometry(page, block, region)
    fallback = [(0, len(text), parent, _segments(page, block))]
    original = block.get("text_original") or text
    if not rows:
        return fallback
    groups, cursor = [], 0
    for row in rows:
        spans = row.get("source_ranges") or []
        if not spans:
            continue
        for a, z in spans:
            if (not 0 <= cursor <= a < z <= len(text) or text[cursor:a].strip()):
                return fallback
            cursor = z
        groups.append((spans[0][0], row))
    if not groups or text[cursor:].strip():
        return fallback
    parts = []
    if original != text:
        # The partition was checked against both versions by the H1 alignment.
        # Require complete, ordered original coverage before slicing either text.
        prev = 0
        for _, row in groups:
            span = row.get("original_range")
            if not span or not 0 <= prev <= span[0] < span[1] <= len(original) or original[prev:span[0]].strip():
                return fallback
            prev = span[1]
        if original[prev:].strip():
            return fallback
    for i, (start, row) in enumerate(groups):
        lo = start if i else 0
        hi = groups[i+1][0] if i+1 < len(groups) else len(text)
        geo = dict(parent)
        if original != text:
            geo["original_range"] = [row["original_range"][0] if i else 0,
                                     groups[i+1][1]["original_range"][0] if i+1 < len(groups) else len(original)]
        # OpenCV alignment can return numpy scalar coordinates. Keep their
        # measured values, converting them to Python numbers for A6 and JSON.
        rect = row.get("original_bbox") or []
        bounds = _box([float(v) for v in rect], page)
        if (bounds and row.get("location_level") == "column" and not row.get("review_required")
                and row.get("alignment_status") == "aligned"):
            geo.update(precision="column", bbox=bounds, quad=row.get("original_quad"))
        geo.update(column_id=row.get("column_id"), alignment=row.get("alignment_status"),
                   alignment_reasons=row.get("alignment_reasons"), source_ranges=row["source_ranges"])
        parts.append((lo, hi, geo, []))
    return parts


def adapt(snap):
    """Validate before any paid request. Refuse to bridge an unresolved body gap."""
    pages = snap["pages"]
    if not pages:
        raise SourceError("请先上传扫描页并完成识别。")
    ident = "book-" + snap["stamp"][:40]
    item = dict(id=ident, document_id=ident, book_id=snap["book_id"], source_type="ocr",
                open_end=True, blocks=[], origins={}, scans=[], image_versions={})
    leaf_no = 0
    for page, blocks, path, digest in pages:
        pid, number, version = page["page_id"], page["page_no"], page["content_version"]
        if page["is_demo"] or page["engine"] == "stub":
            raise SourceError("请使用真实扫描页，示例正文不能进入整书语义抽取。")
        layout = page.get("layout") or {}
        detail = layout.get("detail") or {}
        h1 = page["engine"] == "h1_v2"
        if detail.get("body_barriers") or detail.get("status") == "body_review":
            raise SourceError(f"第 {number} 页存在待审正文断点，请先检查版面并重新识别。")
        if digest and detail.get("image_sha256") and digest != detail["image_sha256"]:
            raise SourceError(f"第 {number} 页原图与识别记录不符，请重新识别。")
        body = [b for b in blocks if b.get("kind") != "small_column_evidence"]
        if not body or not all(b.get("text", "").strip() for b in body):
            raise SourceError(f"第 {number} 页缺少有效正文，请先识别或校勘。")
        if len({b["block_ref"] for b in body if b["block_ref"]}) != len(body):
            raise SourceError(f"第 {number} 页正文块标识缺失或重复。")
        regions = {r["block_ref"]: r for r in detail.get("raw_regions", [])
                   if r.get("accepted_for_main_text") and r.get("block_ref")}
        alignment = column_payload(page, body, version, lambda _: path).get("column_alignment") or {}
        columns = defaultdict(list)
        if (alignment.get("content_version") == version and alignment.get("page_id") == pid
                and digest and alignment.get("image_sha256") == digest):
            for c in alignment.get("columns", []):
                columns[c["parent_block_ref"]].append(c)
        scan = dict(page_id=pid, page_no=number, content_version=version, image_version=digest,
                    engine=page["engine"], model=detail.get("recognizer") or page.get("rec_model"),
                    layout_version=layout.get("engine"), alignment_version=alignment.get("algorithm_version"),
                    width=page["width"], height=page["height"], leaves=[],
                    review_queue=detail.get("review_queue", []),
                    small_evidence=[b for b in blocks if b.get("kind") == "small_column_evidence"])
        item["scans"].append(scan)
        for index, b in enumerate(body):
            region = regions.get(b["block_ref"], {})
            if h1 and (not region or region.get("region_type") != "body"):
                raise SourceError(f"第 {number} 页无法核对正文的半叶来源，请检查原图。")
            if h1 or not index:
                leaf_no += 1
                leaf_id, col = f"leaf-{leaf_no}", 0
                item["image_versions"][leaf_id] = digest
                scan["leaves"].append(dict(leaf_id=leaf_id, order=leaf_no, side=region.get("side", "unknown"),
                                           half_id=region.get("half_id"), region_id=region.get("region_id"),
                                           transform=region.get("inverse_transform"), bbox=b["bbox"]))
            original = b.get("text_original") or b["text"]
            conf = None if h1 else b.get("conf")
            for a, z, geo, segs in _parts(page, b, region, columns[b["block_ref"]]):
                if not digest:
                    geo.update(precision="unavailable", bbox=None, quad=None)
                    segs = [dict(s, bbox=None) for s in segs]
                col += 1
                ref = f"{leaf_id}-part-{col}"
                text = b["text"][a:z]
                flags = source_flags(page["engine"], conf, text, original != b["text"],
                                     digest, b.get("evidence_status"), geo)
                review = bool(flags)
                item["blocks"].append(dict(
                    block_ref=ref, page_id=leaf_id, page_no=leaf_no, line_id=f"L{col}", col_id=col,
                    reading_order=len(item["blocks"]), text=text,
                    text_original=original[slice(*geo["original_range"])] if "original_range" in geo else (
                        original if original != b["text"] else text),
                    bbox=geo["bbox"] or [], conf=conf, segments=segs,
                    evidence_status="review" if review else b.get("evidence_status", ""),
                    ocr=dict(engine=page["engine"], source_review=review,
                             unscored_ocr=h1 and conf is None and not review, flags=flags,
                             evidence_status=b.get("evidence_status"), precision=geo["precision"])))
                item["origins"][ref] = dict(
                    page_id=pid, page_no=number, content_version=version, image_version=digest,
                    leaf_id=leaf_id, side=region.get("side", "unknown"), block_ref=b["block_ref"],
                    line_id=b["line_id"], col_id=b.get("col_id"), reading_order=b.get("reading_order"),
                    bbox=geo["bbox"], geometry=geo, start=a, end=z, source_hash=b.get("source_hash"))
    physical = Layout(item)
    expected = "".join(b["text"] for _, blocks, _, _ in pages for b in blocks
                       if b.get("kind") != "small_column_evidence")
    if physical.raw != expected:
        raise SourceError("列范围与当前正文不一致，已停止抽取。")
    return item


class Locations:
    """Public anchors use the live workbench block. Keep leaf-local coordinates for A6."""

    def __init__(self, item):
        self.origins = item["origins"]
        self.blocks = {b["block_ref"]: b for b in item["blocks"]}

    def resolve(self, ref, start, end):
        b = self.blocks.get(ref)
        if (not b or type(start) is not int or type(end) is not int
                or not 0 <= start < end <= len(b["text"])):
            raise SourceError("引文范围无效，请重新定位。")
        origin = self.origins[ref]
        geo = origin["geometry"]
        for s in b["segments"]:
            lo, hi = s["range"]
            if lo <= start < end <= hi and box(s.get("bbox")):
                geo = dict(precision="segment", bbox=s["bbox"])
                break
        return dict(page_id=origin["page_id"], page_no=origin["page_no"], line_id=origin["line_id"],
                    block_ref=origin["block_ref"], start=origin["start"]+start, end=origin["start"]+end,
                    quote=b["text"][start:end], precision=geo["precision"], bbox=geo["bbox"],
                    quad=geo.get("quad"), column_id=geo.get("column_id"), side=origin["side"],
                    content_version=origin["content_version"], image_version=origin["image_version"],
                    leaf_id=b["page_id"], leaf_ref=ref, leaf_start=start, leaf_end=end)

    def locate(self, evidence):
        result = []
        for e in evidence:
            p = self.resolve(e["block_ref"], e["start"], e["end"])
            if e["page_id"] != p["leaf_id"] or e["quote"] != p["quote"]:
                raise SourceError("引文与当前正文不符。")
            result.append(p)
        return result
