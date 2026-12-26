"""仅运行到 JPEG 输入生成，不调用 TongGuOCR，不读取历史预测。"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ocr.h1_v2 import page

OUT = ROOT / "output/h1_perf"


def measure(path, edge, i):
    record = dict(i=i, path=path, limit=edge)
    analyze = page.analyze_layout

    def timed(*args, **kwargs):
        layout = analyze(*args, **kwargs)
        if layout.audit["errors"]:
            print(layout.audit["errors"], flush=True)
        record.update(layout=layout.audit["timings_s"], work=layout.audit.get("work_size"),
                      angle=[half.angle for half in layout.halves], errors=layout.audit["errors"],
                      groups=len(layout.stage8["records"]))
        return layout

    with patch.dict(os.environ, TCM_H1_WORK_MAX_EDGE=str(edge), TCM_H1_PARALLEL_FRAMES="0"), patch.object(page, "analyze_layout", timed):
        start = time.perf_counter()
        sha, w, h, regions, _ = page.prepare_page(path, f"layout-{i}")
        record.update(time=time.perf_counter() - start, sha=sha, size=[w, h])
    keys = ("region_id", "actual_crop_bbox", "original_quad", "column_boxes_deskew",
            "file_sha", "evidence_state", "recognition_scheduled", "half_size")
    record["regions"] = [{k: r.get(k) for k in keys} for r in regions]
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="geometry")
    parser.add_argument("--edges", type=int, nargs="+", default=[1600, 1920, 2048])
    parser.add_argument("--indices", type=int, nargs="+", default=list(range(10)))
    args = parser.parse_args()
    if os.name == "nt":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    cv2.setNumThreads(1)
    paths = json.loads((OUT / "inputs.json").read_text(encoding="utf8"))
    page._detector(page.LayoutConfig().model_path)
    with (OUT / (args.name + ".jsonl")).open("x", encoding="utf8") as log:
        for i in args.indices:
            for edge in args.edges:
                record = measure(paths[i], edge, i)
                print(json.dumps(record, ensure_ascii=False), file=log, flush=True)
                print(i, edge, round(record["time"], 2), record["angle"],
                      [len(r["column_boxes_deskew"]) for r in record["regions"]], flush=True)
