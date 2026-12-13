"""离线比较人工双轨标注列的候选召回；不会访问数据库或模型。"""
from __future__ import annotations
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image
from app.schemas import Block
from ocr.local_suspect_ranker import _features, _gray
from ocr.vlm_review import select_vlm_candidates


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def overlap(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def distribution(values):
    if not values:
        return {"mean": None, "median": None, "p95": None}
    ordered = sorted(values)
    return {"mean": statistics.mean(values), "median": statistics.median(values),
            "p95": ordered[math.ceil(.95*len(ordered))-1]}


def image_path(record, book, page):
    path = Path(record.get("image_path", ""))
    if path.is_file():
        return path
    for base in (ROOT / "古籍评测集/医家类", ROOT / "古籍评测集/双轨小字页"):
        path = base / book / f"page_{page}.png"
        if path.is_file():
            return path
        for path in base.rglob(f"page_{page}.png"):
            if book in str(path):
                return path
    raise FileNotFoundError(f"找不到 {book} 第 {page} 页图像")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    pages = {}
    for key, row in load("output/ocr_cache_post_ab.json").items():
        prefix, number = key.split("-")
        pages[("思濟堂方書" if prefix == "SJT" else "温疫方論", int(number))] = row
    for key, row in load("output/small_columns_step3_hybrid/development_full_ocr.json").items():
        pages.setdefault(("思濟堂方書", int(key)), row)
    annotations = load("古籍评测集/双轨小字页/双轨坐标.json") + load("output/dual_tracks/stage2/annotations.json")["groups"]
    negatives = load("output/dual_tracks/stage2/negative_regions.json")["regions"]
    audit_path = ROOT / "output/top8_realshot_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else []
    audit_by_key = {(a["page"], a["line_id"]): a for a in audit}
    strategies = (("旧规则 Top-4", "legacy", 4), ("旧规则 Top-8", "legacy", 8), ("新规则 Top-8", "local_v2", 8))
    results = {name: {"hits": 0, "selected": 0, "unannotated_selected": 0, "negative_reference_selected": 0, "audit_margin_negative_selected": 0, "audit_confirmed_suspect_selected": 0, "unlabeled_or_pending_selected": 0, "page_ms": [], "projection_ms": []} for name, _, _ in strategies}
    total_columns = total_truth = 0
    false_samples, missed_samples, unmatched, skipped = [], [], [], []
    # The same annotated pages are used by every strategy, including confirmed negative-only pages.
    annotated_keys = {(a["book"], int(a["page"])) for a in annotations + negatives}
    covered = 0
    for (book, page), record in sorted(pages.items()):
        if (book, page) not in annotated_keys:
            continue
        try:
            img = Image.open(image_path(record, book, page)).convert("RGB")
        except (OSError, FileNotFoundError) as exc:
            skipped.append(str(exc)); continue
        blocks = [Block.from_dict(x) for x in record.get("blocks", []) if x.get("kind") == "paragraph"]
        truth = set()
        for a in annotations:
            if (a.get("book"), a.get("page")) != (book, page): continue
            boxes = [a.get("group_bbox")] if a.get("group_bbox") else [a.get("right_bbox"), a.get("left_bbox")]
            scores = [sum(overlap(b.bbox, box) for box in boxes if box) for b in blocks]
            if scores and max(scores) > 0: truth.add(max(range(len(scores)), key=scores.__getitem__))
            else: unmatched.append({"book": book, "page": page, "region": a.get("region")})
        neg = set()
        for a in negatives:
            if (a.get("book"), a.get("page")) == (book, page) and a.get("status") == "confirmed":
                neg.update(i for i, b in enumerate(blocks) if overlap(b.bbox, a["bbox"]) > 0)
        layout = record.get("layout") or {}
        layout_cols = layout.get("cols", []) if isinstance(layout, dict) else []
        gray = _gray(img)
        page_bg = float(np.percentile(gray, 85))
        covered += 1; total_columns += len(blocks); total_truth += len(truth)
        for name, mode, limit in strategies:
            result = results[name]
            # Legacy uses no projection; report a separately timed common diagnostic baseline.
            if mode == "legacy":
                for b in blocks:
                    t = time.perf_counter(); _features(gray, b.bbox, background=page_bg)
                    result["projection_ms"].append((time.perf_counter()-t)*1000)
            else:
                # Measure each projection independently, not a page average.
                for b in blocks:
                    t = time.perf_counter(); _features(gray, b.bbox, background=page_bg)
                    result["projection_ms"].append((time.perf_counter()-t)*1000)
            stats = {}; t = time.perf_counter()
            rows = select_vlm_candidates(blocks, (img.height, img.width), ranking_mode=mode,
                max_per_page=limit, image=img, layout_cols=layout_cols, stats_out=stats)
            result["page_ms"].append((time.perf_counter()-t)*1000)
            indices = {id(b): i for i, b in enumerate(blocks)}
            selected = {indices[id(r["block"])] for r in rows if r.get("block") is not None}
            result["hits"] += len(truth & selected); result["selected"] += len(rows)
            result["unannotated_selected"] += len(rows)-len(truth & selected)
            stage2_negative = (neg - truth) & selected
            audit_negative = {i for i in selected - truth if
                              (a := audit_by_key.get((f"{book}/{page}", blocks[i].line_id)))
                              and a["label"] == "确认负例" and a["region_type"] == "版心/书耳"}
            audit_suspect = {i for i in selected - truth if
                             (a := audit_by_key.get((f"{book}/{page}", blocks[i].line_id)))
                             and a["label"] == "确认疑点"}
            result["negative_reference_selected"] += len(stage2_negative)
            result["audit_margin_negative_selected"] += len(audit_negative)
            result["audit_confirmed_suspect_selected"] += len(audit_suspect)
            result["unlabeled_or_pending_selected"] += (len(rows) - len(truth & selected)
                - len(stage2_negative | audit_negative | audit_suspect))
            if mode == "local_v2":
                for row in rows:
                    idx = indices.get(id(row.get("block")))
                    if idx not in truth:
                        false_samples.append({"page": f"{book}/{page}", "line_id": row["line_id"], "text": (row["block"].text if row.get("block") else "")[:30], "labels": row["trigger_reasons"], "score": row["priority_score"], "negative_reference": idx in neg, "audit": audit_by_key.get((f"{book}/{page}", row["line_id"]))})
                for i in sorted(truth-selected):
                    missed_samples.append({"page": f"{book}/{page}", "line_id": blocks[i].line_id, "text": blocks[i].text[:30]})
    for result in results.values():
        result["hit_rate"] = result["hits"]/total_truth if total_truth else None
        result["projection_ms"] = distribution(result["projection_ms"])
        result["page_ms"] = distribution(result["page_ms"])
    report = {"pages": covered, "columns": total_columns, "annotated_suspect_columns": total_truth,
              "strategies": results, "unannotated_examples": false_samples[:20], "missed_examples": missed_samples,
              "unmatched_annotations": unmatched, "skipped_pages": skipped,
              "limitations": "核查确认疑点仅供参考，不计入双轨真值；stage2 负例参考与核查版心负例分别计数，可能重叠。未标注／待人工核对计数排除上述已知分类；全页 OCR 错字真值仍缺失，只能报告已标注范围内的统计结论。人工真值以双轨小字为主，未覆盖全页逐字校勘；非标注列可能包含真实 OCR 错字。负例区域仅作参考。旧规则本身不执行投影；投影时间是各策略共用的独立诊断测量。"}
    print(f"覆盖 {covered} 页，{total_columns} 列，人工标注疑点 {total_truth} 列")
    print("策略 | 已标注双轨疑点命中数/命中率 | 选中 | stage2 负例参考 | 核查版心负例 | 核查确认疑点 | 未标注/待人工核对 | 单列投影均值/中位/P95 ms | 整页排序均值/中位/P95 ms")
    for name, r in results.items():
        fmt = lambda d: "/".join("-" if d[k] is None else f"{d[k]:.2f}" for k in ("mean", "median", "p95"))
        rate = "-" if r["hit_rate"] is None else f"{r['hit_rate']:.1%}"
        print(f"{name} | {r['hits']}/{rate} | {r['selected']} | {r['negative_reference_selected']} | {r['audit_margin_negative_selected']} | {r['audit_confirmed_suspect_selected']} | {r['unlabeled_or_pending_selected']} | {fmt(r['projection_ms'])} | {fmt(r['page_ms'])}")
    print("新规则典型非标注占用：", json.dumps(false_samples[:20], ensure_ascii=False))
    print("新规则漏检：", json.dumps(missed_samples, ensure_ascii=False))
    print(report["limitations"])
    if unmatched or skipped: print(f"未映射标注 {len(unmatched)} 条，缺图页面 {len(skipped)} 页；详情见 JSON。")
    if args.json_out:
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
