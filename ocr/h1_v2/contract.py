"""The OCR snapshot preserves evidence. Only accepted body halves become live Blocks."""

from datetime import datetime

from app.schemas import Block, LayoutResult, OCRResult, source_hash_of
from ..routing import H1_ENGINE, H1_MODEL
from .runtime import H1Error


def _join(parts):
    return "\n".join(x.strip() for x in parts if x.strip())


def assemble(path, pid, digest, width, height, regions, results):
    scheduled = {r["index"] for r in regions if r["recognition_scheduled"]}
    if set(results) != scheduled or len({r["index"] for r in regions}) != len(regions):
        raise H1Error("H1-v2 区域结果缺失、重复或多出。")
    raw, flow, blanks, queue, gaps = [], [], [], [], []
    blocks, spans, current, top, body_pending = [], [], [], [], []
    for region in sorted(regions, key=lambda r: r["reading_order"]):
        i = region["index"]
        v = results.get(i)
        state = region["evidence_state"]
        margin = region["region_type"] == "top_margin"
        # 正文待核仍保留识别串和阅读断点。天头待定只留证据，禁止发往模型。
        expected = state == "verified" if margin else state != "blank"
        if state not in {"verified", "pending", "blank"} or (v is not None) != expected:
            raise H1Error("三态门控结果与识别任务不一致。")
        if v is not None and (
            v["sha"] != region["file_sha"] or v["status"] not in {"ok", "partial"}
        ):
            raise H1Error("识别结果异常或与输入图像不匹配。")
        text = v["text"] if v else ""
        accept = bool(
            state == "verified"
            and v["status"] == "ok"
            and v["stop"] == "eos"
            and not v["empty"]
            and text.strip()
            and (not margin or any(ch.isalpha() for ch in text))
            and not v["cap"]
            and not v["repeat"]
        )
        action = "accept" if accept else "blank" if state == "blank" else (
            "skip" if margin else "review_barrier"
        )
        reason = (
            "incomplete_or_empty"
            if state == "verified" and not accept
            else region["decision_reason"]
        )
        r = dict(
            region,
            raw_text=v["raw"] if v else None,
            parsed_text=text if v else None,
            status=v["status"] if v else "skipped",
            stop=v["stop"] if v else None,
            tokens=v.get("tokens") if v else 0,
            image_hash=region.get("file_sha"),
            accepted_for_main_text=accept and not margin,
            accepted_for_associated_text=accept and margin,
            review_required=action == "review_barrier",
            review_reason=reason,
        )
        raw.append(r)
        flow.append(
            dict(
                region=i,
                stream="associated" if margin else "body",
                action=action,
                text=text if accept else None,
            )
        )
        if state == "blank":
            blanks.append(i)
        elif not accept and not margin:
            queue.append(i)
            body_pending.append(text)
            gaps.append(i)
        if margin:
            if accept:
                top.append(text)
            continue
        if not accept:
            if current:
                spans.append(_join(current))
                current = []
            continue
        current.append(text)
        l, t, right, bottom = r["source_bbox"]
        box = [max(0, l), max(0, t), min(width, right), min(height, bottom)]
        if box[0] >= box[2] or box[1] >= box[3]:
            raise H1Error("正文半叶坐标超出原图。")
        # Model line breaks can split a single dose. Keep the whole half and do not
        # manufacture line boxes, confidence scores or normalized substitutions.
        block = Block(
            page_id=pid,
            bbox=box,
            line_id="h1_" + r["region_id"],
            reading_order=i,
            col_id=i,
            text=text.strip(),
            evidence_role="main",
            evidence_status="verified",
            evidence_engine=H1_ENGINE,
            source_hash=source_hash_of(H1_ENGINE, digest, r["file_sha"], i, text),
        )
        r["block_ref"] = block.block_ref
        blocks.append(block)
    if current:
        spans.append(_join(current))
    status = "body_review" if gaps else "complete" if blocks else "no_body"
    detail = dict(
        status=status,
        engine=H1_ENGINE,
        recognizer=H1_MODEL,
        image_sha256=digest,
        main_text=_join(b.text for b in blocks),
        body_segments=spans,
        body_barriers=gaps,
        top_margin_verified=_join(top),
        top_margin_pending="",
        body_pending=_join(body_pending),
        blank_regions=blanks,
        raw_regions=raw,
        review_required=bool(queue),
        review_queue=queue,
        reading_order=flow,
        review_reasons=[r["review_reason"] for r in raw if r["review_required"]],
        source_geometry=[
            {
                k: r[k]
                for k in (
                    "half_id",
                    "original_quad",
                    "frame",
                    "forward_transform",
                    "inverse_transform",
                )
            }
            for r in raw
        ],
    )
    notes = [
        f"{H1_MODEL}，正文采信 {len(blocks)} 个半叶，正文待审 {len(gaps)} 个。"
        "定位精度为半叶，未提供逐字置信度。"
    ]
    if gaps:
        notes.append("正文存在待审半叶，跨页续读前请核对原图。")
    if not blocks:
        notes.append("本页无自动采信正文，请核查区域记录。")
    layout = LayoutResult(
        page_id=pid,
        engine="layout-v2-h1",
        is_demo=False,
        detail=detail,
        block_order=[b.block_ref for b in blocks],
        note=notes[0],
    )
    return OCRResult(
        page_id=pid,
        image_path=path,
        width=width,
        height=height,
        blocks=blocks,
        layout=layout,
        engine=H1_ENGINE,
        model_loaded=bool(results),
        is_demo=False,
        source_hash=source_hash_of(H1_ENGINE, pid, digest, detail["main_text"]),
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        notes=notes,
    )
