"""交错检查并发收益和模型输入一致性，预加载 DEIM 后不启动识别 worker。"""
from h1_layout_benchmark import OUT, page
from hashlib import sha256
from unittest.mock import patch
from statistics import mean
import json
import os
import time


def check():
    paths = json.loads((OUT/"inputs.json").read_text("utf8"))
    page._detector(page.LayoutConfig().model_path)
    samples = []
    original = page.analyze_layout

    def layout(*args, **kwargs):
        result = original(*args, **kwargs)
        trial["timing"] = result.audit["timings_s"]
        return result

    for i, parallel in [(0,False),(0,True),(5,True),(5,False)]:
        trial = {"i":i,"parallel":parallel}
        with patch.dict(os.environ,TCM_H1_PARALLEL_FRAMES=str(int(parallel)),
                        TCM_H1_WORK_MAX_EDGE="2048"),patch.object(page,"analyze_layout",layout):
            start = time.perf_counter()
            _,_,_,regions,pictures = page.prepare_page(paths[i], f"pair{i}")
            trial.update(time=time.perf_counter()-start,
                         jpeg={k:sha256(v).hexdigest() for k,v in pictures.items()},
                         geometry=[r["column_boxes_deskew"] for r in regions])
        samples.append(trial)
        print(i,parallel,trial["time"],flush=True)
    for a,b in [samples[:2],samples[2:]]:
        assert a["jpeg"] == b["jpeg"] and a["geometry"] == b["geometry"]
    dest = OUT/"parallel.json"
    if dest.exists():
        dest = OUT/f"parallel_{time.time_ns()}.json"
    print(dest)
    with dest.open("x",encoding="utf8") as out:
        json.dump(samples,out,ensure_ascii=False)
    for status in (False,True):
        print(status, mean(x["time"] for x in samples if x["parallel"]==status))


if __name__=="__main__":
    check()
