"""Instrument the real isolated worker without changing its generation settings."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv.pop(1)).parent))
import worker

original = worker.load
prepare_io = worker.prepare_io
meta = {}


def profile_io(*args):
    prepare, decode = prepare_io(*args)

    def measured(jpeg):
        t = time.perf_counter()
        inputs = prepare(jpeg)
        meta.update(processor=time.perf_counter()-t, grid=inputs["image_grid_thw"][0].tolist(),
                    prompt_tokens=inputs["input_ids"].shape[1])
        return inputs

    return measured, decode


worker.prepare_io = profile_io


def measured_load(*args):
    t = time.perf_counter()
    recognize = original(*args)
    load_s = time.perf_counter() - t
    import torch

    def measured(jpeg):
        nonlocal load_s
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = recognize(jpeg)
        for row in result if isinstance(result, list) else [result]:
            row["_profile"] = dict(load=load_s, inference=time.perf_counter() - start,
                                   gpu=torch.cuda.max_memory_allocated()/2**20,
                                   reserved=torch.cuda.max_memory_reserved()/2**20, **meta)
            load_s = 0
        return result
    return measured


worker.load = measured_load
replies, sys.stdout = sys.stdout, sys.stderr
worker.serve(sys.stdin, replies, Path(sys.argv[1]), Path(sys.argv[2]))
