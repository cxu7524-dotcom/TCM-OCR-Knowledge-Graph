"""CPU runtime requiring a model bundle, original image and frozen columns."""

import hashlib
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from . import geometry, guard, ink4, prepare, variants


def validate_input(x, valid):
    if (
        x.ndim != 4
        or x.shape[0] < 1
        or x.shape[1] != 1
        or x.shape[2] < 1
        or x.shape[3] != 64
        or x.dtype != np.float32
        or valid.dtype != np.bool_
        or valid.shape != (x.shape[0], x.shape[2])
    ):
        raise ValueError("expected float32 [B,1,H,64] and bool [B,H]")
    if np.any(valid[:, 1:] & ~valid[:, :-1]) or not np.isfinite(x).all():
        raise ValueError("valid rows must form a prefix and input must be finite")


def chunked(forward, x, valid):
    h = x.shape[2]
    parts = []
    for start in range(0, h, 1024):
        end = min(start + 1024, h)
        left, right = max(0, start - 128), min(h, end + 128)
        part = forward(x[:, :, left:right, :], valid[:, left:right])
        parts.append(part[:, :, start - left : end - left])
    return np.concatenate(parts, axis=2)


def posterior(logits):
    a = np.exp(logits - logits.max(axis=1, keepdims=True))
    return a / a.sum(axis=1, keepdims=True)


from functools import lru_cache
from .selection import lane_split

FOLDS = {
    "541201fa3aa439e10ad33d739cf090f9b185999db3d89a2ac7eda00065373de9": 1,
    "d0ac067613dab460c07a4543a8925f219a524d3657460cb85fa8894fb3d2fd08": 2,
    "05735f6f27adca96112866f4cea7d906c7eb29cdf5566463822b943da1cb7262": 3,
    "4fdc6cd1d67b699e704d9078fd230a4949551b4cfb23b7a900798b45a84132e6": 4,
    "fe19cc9f109b8d205bec0822f8ad8a6a61d828b246a2be31a0c3dce08034e291": 5,
}


@lru_cache(maxsize=5)
def _session(blob):
    return Runtime(blob)


def load(path):
    # Validate the same immutable bytes consumed by ORT, even after path replacement.
    blob = Path(path).read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if digest not in FOLDS:
        raise ValueError("unrecognized E1-cosine-554 ONNX SHA-256")
    return _session(blob), dict(
        sha256=digest, fold=FOLDS[digest], threads=4, pipeline="N1/D4m-L/C1/L2p/B0"
    )


class Runtime:
    def __init__(self, model_path, threads=4):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            model_path, sess_options=options, providers=["CPUExecutionProvider"]
        )

    def run(self, x, valid):
        validate_input(x, valid)
        return self.session.run(["logits"], {"x": x, "valid": valid})[0]


def run_page(forward, image, meta, columns, gray=None):
    if image.dtype != np.uint8 or image.shape != (meta["image_height"], meta["image_width"], 3):
        raise ValueError("source must be original uint8 BGR")
    if gray is None:
        gray = Image.fromarray(image[:, :, ::-1]).convert("L")
    t = dict(preprocess=0.0, forward=0.0, decode=0.0, lanes=0.0)
    masks, segments = {}, {}
    actual = []
    for i, col in enumerate(columns):
        reject = guard.reject(col["width"], col["height"], meta["image_height"])
        actual.append(dict(col, reject=reject))
        if reject:
            continue
        start = time.perf_counter()
        p, raster, n = prepare.prepare(gray, col)
        support = variants.support(gray.size, col, n, len(p))
        x, _ = variants.transform(p, support, n, True)
        x = x[None, None]
        valid = np.arange(len(p))[None] < n
        masks[i] = raw, clean, rules = ink4.masks(raster)
        actual[i]["valid"] = n
        t["preprocess"] += time.perf_counter() - start
        start = time.perf_counter()
        logits = chunked(forward, x, valid) if len(p) > 2048 else forward(x, valid)
        t["forward"] += time.perf_counter() - start
        start = time.perf_counter()
        segments[i] = geometry.decode(posterior(logits)[0, :, :n].T, actual[i], clean, rules)
        t["decode"] += time.perf_counter() - start
    start = time.perf_counter()
    page = geometry.build(meta, actual, masks, segments, lane_split)
    t["lanes"] = time.perf_counter() - start
    return page, t
