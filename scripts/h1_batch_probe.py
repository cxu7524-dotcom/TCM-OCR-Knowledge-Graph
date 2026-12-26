"""独立的小批量探针。只对等长输入比较串行和两半叶并行，不写业务数据库。"""
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/h1_perf"


def run_parent(indices):
    import subprocess
    import tempfile
    sys.path.insert(0, str(ROOT))
    from ocr.h1_v2 import page, runtime
    paths = json.loads((OUT/"inputs.json").read_text("utf8"))
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        for i in indices:
            _, _, _, regions, images = page.prepare_page(paths[i], "probe"+str(i))
            for k in (0, 1):
                assert regions[k]["region_type"] == "body"
                (Path(tmp)/f"{i}-{k}.jpg").write_bytes(images[k])
        root = runtime.check_files()
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
                   OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
        subprocess.run([str(runtime.interpreter(root)), "-I", "-B", "-X", "utf8", "-u",
                        __file__, "child", str(root), str(runtime.packages(root)), tmp,
                        *map(str, indices)], check=True, env=env)


def compare(root, packages, tmp, indices):
    sys.path.insert(0, str(ROOT/"ocr/h1_v2"))
    import worker
    model, prepare, decode, eos = worker._load_model(root, packages)
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    def generate(jpegs):
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        batches = [prepare(jpeg) for jpeg in jpegs]
        lengths = {b["input_ids"].shape[1] for b in batches}
        if len(lengths) > 1:
            return {"status": "input_size_mismatch"}
        skip = next(iter(lengths))
        inputs = {k: torch.cat([b[k] for b in batches], dim=0).to("cuda:0") for k in batches[0]}
        stops = [None]*len(batches)

        class Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                length = input_ids.shape[1]-skip
                elapsed = time.perf_counter()-start
                if length % 8 == 0 or elapsed >= 180:
                    for n, ids in enumerate(input_ids[:, skip:].tolist()):
                        if not stops[n] and not any(i in eos for i in ids):
                            stops[n] = worker.stop_reason(decode(ids)[1], elapsed, length)
                return torch.tensor([bool(s) for s in stops], device=input_ids.device)

        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=worker.MAX_TOKENS, do_sample=False,
                                 stopping_criteria=StoppingCriteriaList([Stop()]))
        rows = []
        for n, ids in enumerate(out[:, skip:].tolist()):
            end = next((k+1 for k, v in enumerate(ids) if v in eos), None)
            text = decode(ids[:end])[1]
            rows.append(dict(text=text, tokens=end, stop=stops[n] or ("eos" if end else "length"),
                             repeat=bool(worker.REPEAT.search("".join(text.split())))))
        return dict(seconds=time.perf_counter()-start, rows=rows, allocated=torch.cuda.max_memory_allocated()/2**20,
                    reserved=torch.cuda.max_memory_reserved()/2**20, grid=inputs["image_grid_thw"].tolist())

    dest = OUT/"batch_probe.jsonl"
    if dest.exists():
        dest = OUT/f"batch_probe_{time.time_ns()}.jsonl"
    print(dest, flush=True)
    with dest.open("x", encoding="utf8") as log:
        for j, i in enumerate(indices):
            images = [(tmp/f"{i}-{k}.jpg").read_bytes() for k in (0, 1)]
            if not j:
                generate(images[:1])
            serial = [generate([image]) for image in images]
            pair = generate(images)
            same = [r["rows"][0] for r in serial] == pair.get("rows")
            print(json.dumps(dict(i=i, serial=serial, pair=pair, same=same), ensure_ascii=False),
                  file=log, flush=True)
            print(i, same, sum(r["seconds"] for r in serial), pair.get("seconds"), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        compare(*map(Path, sys.argv[2:5]), list(map(int, sys.argv[5:])))
    else:
        run_parent(list(map(int, sys.argv[1:])) or [0, 11])
