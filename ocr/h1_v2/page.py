"""H1-v2 original image → V2 geometry → separately gated bodies and top margins."""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import math
import os
from pathlib import Path
from threading import Lock

import cv2 as cv
import numpy as np
from PIL import Image

from ..layout_v2 import LayoutConfig, analyze_layout
from ..layout_v2.detector import Detector
from . import evidence
from .contract import assemble
from .runtime import DEIM_SHA, H1Error, worker

_page_lock = Lock()


def work_max_edge():
    """设为 0 可回到全分辨率版面分析，便于离线对照与排障。"""
    try:
        value = int(os.getenv("TCM_H1_WORK_MAX_EDGE", "2048"))
    except ValueError:
        value = -1
    if value != 0 and value < 1024:
        raise H1Error("TCM_H1_WORK_MAX_EDGE 应为 0 或不小于 1024 的整数。")
    return value


@lru_cache(maxsize=1)
def _detector(config_path):
    detector = Detector(config_path, threads=4)
    if detector.metadata["sha256"] != DEIM_SHA:
        raise H1Error("DEIM 权重与 H1-v2 验证版本不符。")
    return detector


def _quad(box, inverse):
    l, t, r, b = box
    points = [[l, t, 1], [r, t, 1], [r, b, 1], [l, b, 1]]
    return (np.asarray(points) @ np.asarray(inverse).T)[:, :2].tolist()


def padded_square(image):
    # The full-window, single-block TongGu crop has no foreign lines to mask.
    # 8E verified this RGB mean (truncated, not rounded) and PIL JPEG byte for byte.
    w, h = image.size
    d = math.ceil(1.1 * max(w, h))
    offset = [(d - w) // 2, (d - h) // 2]
    fill = np.asarray(image).reshape(-1, 3).mean(axis=0).astype("uint8").tolist()
    canvas = Image.new("RGB", (d, d), tuple(fill))
    canvas.paste(image, tuple(offset))
    buf = BytesIO()
    canvas.save(buf, format="JPEG")
    jpeg = buf.getvalue()
    return jpeg, dict(
        file_sha=sha256(jpeg).hexdigest(),
        offset=offset,
        shape=[d, d, 3],
        fill_rgb=fill,
        crop_size=[w, h],
    )


def _leaves(page, pixels):
    halves = sorted(page.halves, key=lambda h: -h.bbox[0])
    if not 1 <= len(halves) <= 2:
        raise H1Error("版面未能确定有效半叶，未写入识别结果。")
    for h, leaf in zip(halves, page.geometry["leaves"], strict=True):
        if h.half_page_id != leaf["half_page_id"]:
            raise H1Error("半叶坐标与版面顺序不匹配。")
        x, y, r, b = map(int, h.bbox)
        size = tuple(map(int, h.deskew_size))
        warped = pixels[y:b, x:r]
        if h.angle:
            warped = cv.warpAffine(
                warped,
                np.asarray(h.half_to_deskew)[:2],
                size,
                flags=cv.INTER_LINEAR,
                borderValue=(255, 255, 255),
            )
        cols = [
            v.deskew_bbox
            for v in page.candidates
            if v.region_type == "column" and v.half_page_id == h.half_page_id
        ]
        meta = dict(
            half=h.to_dict(),
            size=list(size),
            side=leaf["side"],
            frame=leaf["frame"],
            frame_evidence=leaf["frame_evidence"],
            rules=len(leaf["rules"]),
            boxes=leaf["deskew"]["measurements"].get("detection_count"),
            columns=cols,
            count_columns=len(cols),
        )
        # 旋转在高清半叶上做。缩小后的副本只计算笔画证据，不给模型。
        ww, wh = page.audit.get("work_size", (page.image_width, page.image_height))
        if ww < page.image_width or wh < page.image_height:
            shape = (max(1, round(size[0] * ww / page.image_width)),
                     max(1, round(size[1] * wh / page.image_height)))
            meta["work_gray"] = cv.cvtColor(
                cv.resize(warped, shape, interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY
            )
        yield meta, Image.fromarray(cv.cvtColor(warped, cv.COLOR_BGR2RGB))


def prepare(leaves):
    """Right and left bodies first, then separate top margins. Calibrate per page."""
    parts, samples = [], []
    for n, (leaf, image) in enumerate(leaves):
        size = leaf["size"]
        scheme = evidence.make_region(
            *size, leaf["frame"], leaf["frame_evidence"].get("frame") == "rules"
        )
        for kind, own, box in scheme:
            crop = image.crop(box)
            work = leaf.get("work_gray")
            if work is None:
                gray, wh, probe = np.asarray(crop.convert("L")), size, box
            else:
                h, w = work.shape
                # 半开框外扩取整，裁片窄边、版框边缘不会因缩放丢掉最后一行。
                x, y, r, b = box
                probe = [x*w//size[0], y*h//size[1],
                         math.ceil(r*w/size[0]), math.ceil(b*h/size[1])]
                x, y, r, b = probe
                gray, wh = work[y:b, x:r], [w, h]
            index = n + 2 * (kind == "top_margin")
            if kind != "top_margin":
                samples.append((gray, wh))
            parts.append((index, kind, leaf, box, own, crop, gray, wh, probe))
    reference = evidence.calibrate(samples)
    regions, pictures = [], {}
    for index, kind, leaf, box, own, crop, gray, wh, probe in sorted(parts):
        half = leaf["half"]
        support = {k: leaf[k] for k in ("boxes", "rules", "count_columns")}
        gate = evidence.evaluate(gray, kind, wh, reference, support)
        if kind == "body" and wh != leaf["size"] and gate["evidence_state"] != "verified":
            # 细字可能在缩小后变浅，保守地在高清正文复查，不对天头二次识别。
            wh, probe = leaf["size"], box
            gate = evidence.evaluate(np.asarray(crop.convert("L")), kind, wh, reference, support)
        gate["evidence_features"].update(half_size=wh, crop_bbox=probe)
        quad = _quad(box, half["inverse"])
        xs, ys = zip(*quad)
        region = dict(
            index=index,
            reading_order=index,
            region_type=kind,
            side=leaf["side"],
            region_id=leaf["side"] + "_" + kind,
            half_id=half["half_page_id"],
            half_size=leaf["size"],
            frame=leaf["frame"],
            actual_crop_bbox=box,
            effective_content_bbox=own,
            deskew_bbox=own,
            original_quad=quad,
            source_bbox=[min(xs), min(ys), max(xs), max(ys)],
            forward_transform=half["forward"],
            inverse_transform=half["inverse"],
            column_boxes_deskew=leaf["columns"] if kind != "top_margin" else [],
            **gate,
        )
        if gate["recognition_scheduled"]:
            pictures[index], canvas = padded_square(crop)
            region.update(canvas)
        regions.append(region)
    return regions, pictures


def prepare_page(path, page_id):
    """单次解码并保留文件字节摘要。诊断时可独立运行到模型输入为止。"""
    cfg = LayoutConfig(segmentation_mode="off")
    detector = _detector(cfg.model_path)
    limit = work_max_edge()
    file = Path(path)
    before = file.stat()
    data = file.read_bytes()
    digest = sha256(data).hexdigest()
    pixels = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR) if data else None
    if pixels is None:
        raise H1Error("无法按版面坐标解码原图。")
    del data
    parallel = os.getenv("TCM_H1_PARALLEL_FRAMES", "1").strip().lower() not in {"0", "false", "off"}
    page = analyze_layout(pixels, cfg, detector=detector, page_id=page_id,
                          work_max_edge=limit, parallel_frames=parallel)
    if page.audit["errors"] or page.status == "failed" or page.audit["counts"]["page_detect"] != 1:
        raise H1Error("H1-v2 版面检测失败，未写入识别结果。")
    regions, pictures = prepare(_leaves(page, pixels))
    after = file.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise H1Error("识别期间原图已发生变化。")
    return digest, page.image_width, page.image_height, regions, pictures


def consume_page(image_path, page_id):
    """Bound both CPU image memory and GPU work to one active page in this process."""
    with _page_lock:
        try:
            path = str(image_path)
            digest, width, height, regions, pictures = prepare_page(path, page_id)
            if not pictures:
                raise H1Error("页面仅有空白区域，已跳过识别，未写入正文。")
            results = worker.recognize(pictures)
            return assemble(
                path,
                page_id,
                digest,
                width,
                height,
                regions,
                results,
            )
        except H1Error:
            raise
        except Exception as exc:
            raise H1Error(f"H1-v2 无法处理该页（{type(exc).__name__}），请检查应用日志。") from exc
