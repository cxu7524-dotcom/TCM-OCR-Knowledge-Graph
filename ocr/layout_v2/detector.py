"""Evidence-preserving adapter for the DEIM detector.

parse_outputs also accepts a crop window [x1, y1, x2, y2] in page pixels;
model outputs are mapped into that window without performing another inference.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ocr.deim_det import DEIM_CLASSES, DEIM_LINE_CLASSES, DeimV2Detector, _suppressed_role

_INPUTS = ("images", "orig_target_sizes")
_OUTPUTS = ("labels", "boxes", "scores", "char_count")


def _thresholds(confidence, iou, overlap):
    values = tuple(float(x) for x in (confidence, iou, overlap))
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in values):
        raise ValueError("thresholds must be finite values in [0, 1]")
    return values


def parse_outputs(outputs, page_id, image_shape, input_shape, *, confidence=0.25,
                  iou=0.50, overlap=0.85, source="page", window=None):
    """Convert one inference's arrays to evidence records, in model order.

    image_shape is the full page (height, width); window is an integer crop in
    page coordinates. input_shape is the model (height, width). No inference.
    Non-finite data or inconsistent shapes fail the entire parse explicitly.
    """
    confidence, iou, overlap = _thresholds(confidence, iou, overlap)
    if not isinstance(page_id, str) or not page_id or not isinstance(source, str) or not source:
        raise ValueError("page_id and source must be nonempty strings")
    def dimensions(shape):
        if len(shape) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x <= 0 for x in shape):
            raise ValueError("shapes must contain two positive integers")
        return tuple(int(x) for x in shape)
    h, w = dimensions(image_shape)
    ih, iw = dimensions(input_shape)
    if window is None:
        window = (0, 0, w, h)
    if (len(window) != 4 or any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in window)):
        raise ValueError("window must contain four integer coordinates")
    x0, y0, xend, yend = map(int, window)
    if not (0 <= x0 < xend <= w and 0 <= y0 < yend <= h):
        raise ValueError("window must lie within the page")
    if len(outputs) != 4:
        raise ValueError("expected four named outputs")
    labels, boxes, scores, counts = (np.asarray(x) for x in outputs)
    # Accept exactly one batch, or unbatched arrays, never silently flatten batches.
    if labels.ndim == 2 and labels.shape[0] == 1:
        labels = labels[0]
    if scores.ndim == 2 and scores.shape[0] == 1:
        scores = scores[0]
    if counts.ndim == 2 and counts.shape[0] == 1:
        counts = counts[0]
    if boxes.ndim == 3 and boxes.shape[0] == 1:
        boxes = boxes[0]
    n = len(labels) if labels.ndim == 1 else -1
    if labels.ndim != 1 or scores.shape != (n,) or counts.shape != (n,) or boxes.shape != (n, 4):
        raise ValueError("inconsistent output shapes")
    try:
        labels = labels.astype(np.float64)
        scores = scores.astype(np.float64)
        counts = counts.astype(np.float64)
        boxes = boxes.astype(np.float64)
        if not all(np.isfinite(a).all() for a in (labels, scores, counts, boxes)):
            raise ValueError("non-finite output")
        if not np.equal(labels, np.trunc(labels)).all() or not np.equal(counts, np.trunc(counts)).all():
            raise ValueError("labels and char_count must be integers")
        scale = np.array([max(xend-x0, yend-y0) / iw, max(xend-x0, yend-y0) / ih] * 2)
        with np.errstate(over="raise", invalid="raise"):
            mapped = boxes * scale
        if not np.isfinite(mapped).all():
            raise ValueError("non-finite mapped box")
    except (TypeError, OverflowError, FloatingPointError) as exc:
        raise ValueError("invalid numeric output") from exc
    records = []
    for index in range(n):
        label, score = int(labels[index]), float(scores[index])
        cls = label - 1
        b = mapped[index].copy()
        b[[0, 2]] = np.clip(b[[0, 2]], 0, xend-x0) + x0
        b[[1, 3]] = np.clip(b[[1, 3]], 0, yend-y0) + y0
        box = b.tolist()
        identity = json.dumps([page_id, source, [x0, y0, xend, yend], index], ensure_ascii=False, separators=(",", ":"))
        reasons = []
        if not score > confidence:
            reasons.append("low_confidence")
        if cls not in DEIM_LINE_CLASSES:
            reasons.append("non_line")
        if not (box[2]-box[0] > 3 and box[3]-box[1] > 3):
            reasons.append("small_or_degenerate")
        records.append({"detection_id": hashlib.sha256(identity.encode("utf-8")).hexdigest(),
                        "page_id": page_id, "raw_index": index, "raw_label": label,
                        "class_index": cls, "class_name": DEIM_CLASSES.get(cls, str(cls)),
                        "confidence": score, "char_count": int(counts[index]),
                        "model_box": boxes[index].tolist(), "box": box,
                        "bbox": [math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3])],
                        "source": source, "offset": [x0, y0], "window": [x0, y0, xend, yend],
                        "reasons": reasons, "status": "ineligible" if reasons else None,
                        "parent_id": None, "role": None, "relation": None})
    kept = []
    for candidate in sorted((r for r in records if not r["reasons"]), key=lambda r: r["confidence"], reverse=True):
        x1, y1, x2, y2 = candidate["box"]
        area = (x2-x1)*(y2-y1)
        for parent in kept:
            a1, b1, a2, b2 = parent["box"]
            inter = max(0, min(x2, a2)-max(x1, a1))*max(0, min(y2, b2)-max(y1, b1))
            other_area = (a2-a1)*(b2-b1)
            if inter / (area+other_area-inter) >= iou or inter / min(area, other_area) >= overlap:
                candidate.update(status="suppressed", parent_id=parent["detection_id"],
                                 role=_suppressed_role(candidate["box"], parent["box"]))
                if candidate["box"] == parent["box"]:
                    candidate["relation"] = "exact_duplicate"
                elif inter == min(area, other_area):
                    candidate["relation"] = "nested"
                else:
                    candidate["relation"] = "overlap"
                break
        else:
            candidate.update(status="kept", role="primary")
            kept.append(candidate)
    return records


class _ThreadedDetector(DeimV2Detector):
    """Use the existing DEIM preprocessor with an explicitly bounded CPU session."""
    def __init__(self, path, threads):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        self.input_height, self.input_width = self.session.get_inputs()[0].shape[2:]
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self._inv_std = np.reciprocal(np.array([0.229, 0.224, 0.225], dtype=np.float32))


class Detector:
    def __init__(self, model_path, confidence=0.25, iou=0.50, overlap=0.85, *, threads=None):
        self.confidence, self.iou, self.overlap = _thresholds(confidence, iou, overlap)
        path = Path(model_path).resolve()
        digest = hashlib.sha256()
        with path.open("rb") as model:
            for chunk in iter(lambda: model.read(1024 * 1024), b""):
                digest.update(chunk)
        self._legacy = (DeimV2Detector(str(path), self.confidence, self.iou, self.overlap)
                        if threads is None else _ThreadedDetector(path, threads))
        self.session = self._legacy.session
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if tuple(x.name for x in inputs) != _INPUTS or tuple(x.name for x in outputs) != _OUTPUTS:
            raise ValueError("unexpected DEIM input/output names or order")
        self.metadata = {"model_path": str(path), "sha256": digest.hexdigest(),
                         "inputs": [{"name": x.name, "shape": list(x.shape), "type": x.type} for x in inputs],
                         "outputs": [{"name": x.name, "shape": list(x.shape), "type": x.type} for x in outputs],
                         "classes": dict(DEIM_CLASSES),
                         "thresholds": {"confidence": self.confidence, "iou": self.iou, "overlap": self.overlap}}

    def detect(self, image, page_id):
        tensor, h, w, _ = self._legacy.preprocess(image)
        outputs = self.session.run(list(_OUTPUTS), {_INPUTS[0]: tensor,
            _INPUTS[1]: np.array([[self._legacy.input_height, self._legacy.input_width]], dtype=np.int64)})
        return parse_outputs(outputs, page_id, (h, w), (self._legacy.input_height, self._legacy.input_width),
                             confidence=self.confidence, iou=self.iou, overlap=self.overlap)
