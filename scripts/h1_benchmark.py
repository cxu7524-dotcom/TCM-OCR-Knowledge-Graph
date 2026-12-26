"""本地真实上传基准。独立存储、随机请求 ID、逐页 GPU 实测，不读任何预测缓存。"""
import argparse
import asyncio
import ctypes
import io
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "output/h1_perf"
clock = time.perf_counter


def samples():
    manifest = OUT / "inputs.json"
    if manifest.exists():
        return [Path(s) for s in json.loads(manifest.read_text("utf8"))]
    group = sorted((ROOT / "data/uploads").glob("P2026122021*.png"), reverse=True)[:10]
    group += [ROOT / "data/uploads/P20261220163042-f07818.png"]
    labels = ROOT.parent / "output/LayoutV2_Stage55_20261214/08e_h1_v2_evidence_gate_and_validation/input_manifest.json"
    group += [Path(a["image_path"]) for a in json.loads(labels.read_text("utf8"))
              if a["name"] in ("思濟堂方書__page_42", "温疫方論__page_12", "溫疫方論__page_12")]
    assert len(group) >= 12 and all(p.is_file() for p in group)
    manifest.write_text(json.dumps(list(map(str, group)), ensure_ascii=False, indent=2), "utf8")
    return group


def single_leaf():
    """额外的单叶测试图。保留《思濟堂方書》原有左半叶像素，不改动输入页。"""
    from PIL import Image
    path = OUT / "single_leaf.png"
    if not path.exists():
        with Image.open(samples()[11]) as spread:
            spread.crop((0, 0, spread.width//2, spread.height)).save(path)
    return path


def memory(handle):
    buf = (ctypes.c_size_t * 10)()
    if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(handle), buf, ctypes.sizeof(buf)):
        return buf[2] / 2**20
    return 0


def monitor(stop, worker, peaks):
    while not stop.wait(0.25):
        if os.name == "nt":
            proc = worker.proc
            rss = memory(-1) + (memory(int(proc._handle)) if proc else 0)
            peaks["rss"] = max(peaks["rss"], rss)


def wrap(obj, name, key, post=None):
    original = getattr(obj, name)

    def timed(*args, **kwargs):
        start = clock()
        result = original(*args, **kwargs)
        elapsed = clock()-start
        times[key(*args) if callable(key) else key] += elapsed
        if post:
            post(result, start, start+elapsed)
        return result

    setattr(obj, name, timed)


def frozen(module_name, filename):
    spec = importlib.util.spec_from_file_location("ocr.h1_v2." + module_name, OUT/"original"/filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def attach(group):
    from app import main
    from ocr.h1_v2 import page
    from ocr.layout_v2 import geometry
    import cv2

    if group in ("A", "C"):
        # 原版 page 保留第二次解码。C 只换门控，B 只换双分辨率。
        legacy = frozen("_old_page", "page.py")
        page.consume_page = legacy.consume_page
        page = legacy
    if group in ("A", "B"):
        page.evidence = frozen("_old_evidence", "evidence.py")
        page.assemble = frozen("_old_contract", "contract.py").assemble

    def layout(result, *_):
        record["layout"] = result.audit["timings_s"]
        record["work_size"] = result.audit.get("work_size", [result.image_width, result.image_height])

    def page_done(result, start, end):
        record.update(start=start, end=end, page=result.to_dict())

    def recognized(results, *_):
        record["jobs"] = {k: v.pop("_profile") for k, v in results.items()}
        record["pid"] = page.worker.proc.pid

    wrap(main, "_run_ocr_without_review", "ocr", page_done)
    wrap(main, "_save_ocr_only", "save")
    wrap(page, "analyze_layout", "layout_total", layout)
    wrap(page, "_detector", "detector_load")
    wrap(page, "prepare", "prepare")
    wrap(page, "padded_square", "pad")
    wrap(page, "assemble", "assemble")
    wrap(page.evidence, "calibrate", "calibrate")
    wrap(page.evidence, "evaluate", lambda gray, kind, *_: "margin" if kind == "top_margin" else "body")
    wrap(page.worker, "recognize", "worker", recognized)
    wrap(geometry.frames, "locate_frames", "split")
    wrap(geometry.deskew, "deskew_half", "deskew")
    wrap(geometry.columns, "recover_columns", "columns")
    wrap(cv2, "imdecode", "decode")
    wrap(Path, "read_bytes", "read")
    original = subprocess.Popen

    def instrument(cmd, *a, **kw):
        if isinstance(cmd, list) and str(ROOT/"ocr/h1_v2/worker.py") in cmd:
            cmd = cmd.copy()
            idx = cmd.index(str(ROOT/"ocr/h1_v2/worker.py"))
            if group != "E":
                cmd[idx] = str(OUT/"original/worker.py")
            cmd.insert(idx, str(ROOT / "scripts/h1_profile_worker.py"))
        return original(cmd, *a, **kw)

    subprocess.Popen = instrument


async def bench(args, scratch):
    global times, record
    from app.config import CONFIG
    folder = Path(scratch)
    paths = replace(CONFIG.paths, data_dir=folder, store_dir=folder/"store",
                    uploads_dir=folder/"uploads", imports_dir=folder/"imports",
                    db_path=folder/"store/bench.sqlite3", reports_dir=folder/"reports")
    object.__setattr__(CONFIG, "paths", paths)
    from app import main, store
    from ocr.h1_v2.runtime import worker
    from fastapi import UploadFile
    assert store.PATHS.db_path == paths.db_path
    store.init_db()
    book = store.create_book("H1 Test")
    main.kick_rebuild = lambda: None
    attach(args.group)
    inputs = samples()
    indices = args.indices or list(range(len(inputs)))
    if 13 in indices:
        inputs.append(single_leaf())
    with (OUT / (args.name+".jsonl")).open("x", encoding="utf8") as log:
        for j, i in enumerate(indices):
            path = inputs[i]
            times, record = defaultdict(float), dict(i=i, path=str(path), run=args.name,
                                                    group=args.group, epoch=time.time())
            stop = threading.Event()
            sampler = threading.Thread(target=monitor, args=(stop, worker, times), daemon=True)
            sampler.start()
            print("start", i, path.name, time.ctime(), flush=True)
            cpu, start = time.process_time(), clock()
            file = UploadFile(io.BytesIO(path.read_bytes()), filename=path.name)
            uploaded = clock()
            result = await main._upload_to_book(book.book_id, str(j+1), None, file, "0", "0")
            if hasattr(result, "body"):
                result = json.loads(result.body)
            else:
                json.dumps(result, ensure_ascii=False)
            end = clock()
            stop.set()
            sampler.join()
            times.update(total=end-start, cpu=time.process_time()-cpu, upload=uploaded-start,
                         before=record.pop("start")-uploaded, after=end-record.pop("end"))
            record["t"] = times
            print(json.dumps(record, ensure_ascii=False), file=log, flush=True)
            assert record["jobs"] and result["page_id"] == record["page"]["page_id"]
            print(i, dict(times), record["jobs"], flush=True)
    worker.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("indices", nargs="*", type=int)
    parser.add_argument("--group", choices=list("ABCDE"), default="E")
    parser.add_argument("--edge", type=int)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ["TCM_OCR_LAYOUT_ENGINE"] = "h1_v2"
    if args.group != "E":
        os.environ["TCM_H1_PARALLEL_FRAMES"] = "0"
    if args.edge is not None:
        os.environ["TCM_H1_WORK_MAX_EDGE"] = str(args.edge)
    with tempfile.TemporaryDirectory(dir=OUT) as scratch:
        asyncio.run(bench(args, scratch))
