"""Local CPU ONNX inference for ndlocr-lite's DEIMv2 detector."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

DEIM_CLASSES = {
    0: "text_block", 1: "line_main", 2: "line_caption", 3: "line_ad",
    4: "line_note", 5: "line_note_tochu", 6: "block_fig", 7: "block_ad",
    8: "block_pillar", 9: "block_folio", 10: "block_rubi", 11: "block_chart",
    12: "block_eqn", 13: "block_cfm", 14: "block_eng", 15: "block_table",
    16: "line_title",
}
DEIM_LINE_CLASSES = frozenset({1, 2, 3, 4, 5, 16})
DEIM_TABLE_CLASSES = frozenset({11, 15})


class LineBoxes(list):
    """NMS polygons with all valid line candidates in confidence order.

    Candidate and parent bounding boxes are rounded to integer image coordinates;
    the polygons retain the original floating-point coordinates.
    """

    def __init__(self, polygons: list, detections: list[dict[str, Any]]):
        super().__init__(polygons)
        self.detections = detections


def _integer_bbox(box: list[float]) -> list[int]:
    return [int(round(value)) for value in box]


def _suppressed_role(box: list[float], parent: list[float]) -> str:
    """Classify relative size; a 20% margin tolerates detection jitter."""
    width, height = box[2] - box[0], box[3] - box[1]
    parent_width, parent_height = parent[2] - parent[0], parent[3] - parent[1]
    width_ratio, height_ratio = width / parent_width, height / parent_height
    if 0.8 <= width_ratio <= 1.25 and 0.8 <= height_ratio <= 1.25:
        return "duplicate"
    if height_ratio > 1.25 or (height_ratio >= 0.8 and width_ratio > 1.25):
        return "long"
    return "child"


class DeimV2Detector:
    def __init__(self, model_path: str, conf_threshold: float = 0.25,
                 iou_threshold: float = 0.50, overlap_threshold: float = 0.85):
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        self.input_names = [item.name for item in inputs]
        self.output_names = [item.name for item in self.session.get_outputs()]
        height, width = inputs[0].shape[2:]
        if not isinstance(height, int) or not isinstance(width, int) or height <= 0 or width <= 0:
            height, width = 800, 800
        self.input_height, self.input_width = height, width
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.overlap_threshold = overlap_threshold
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self._inv_std = np.reciprocal(np.array([0.229, 0.224, 0.225], dtype=np.float32))

    def preprocess(self, img_bgr: np.ndarray) -> tuple[np.ndarray, int, int, int]:
        if img_bgr.ndim == 2:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
        elif img_bgr.ndim == 3 and img_bgr.shape[2] == 4:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2RGB)
        else:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        max_wh = max(h, w)
        padded = np.zeros((max_wh, max_wh, 3), dtype=np.uint8)
        padded[:h, :w] = img_rgb
        resized = Image.fromarray(padded).resize((self.input_width, self.input_height))
        arr = np.asarray(resized, dtype=np.float32)
        arr = (arr / 255.0 - self._mean) * self._inv_std
        tensor = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        return tensor, h, w, max_wh

    def detect_raw(self, image_input: Any) -> list[dict[str, Any]]:
        if isinstance(image_input, (str, Path)):
            from .vertical import imread_unicode
            image_input = imread_unicode(str(image_input))
            if image_input is None:
                raise ValueError("Could not read image")
        tensor, h, w, max_wh = self.preprocess(image_input)
        outputs = self.session.run(self.output_names, {
            self.input_names[0]: tensor,
            self.input_names[1]: np.array([[self.input_height, self.input_width]], dtype=np.int64),
        })
        class_ids, bboxes, scores = outputs[:3]
        class_ids = np.asarray(class_ids).reshape(-1)
        bboxes = np.asarray(bboxes).reshape(-1, 4)
        scores = np.asarray(scores).reshape(-1)
        scale = np.array([max_wh / self.input_width, max_wh / self.input_height,
                          max_wh / self.input_width, max_wh / self.input_height])
        detections = []
        for label, box, score in zip(class_ids, bboxes, scores):
            if not score > self.conf_threshold:
                continue
            box = np.asarray(box, dtype=np.float64) * scale
            box[[0, 2]] = np.clip(box[[0, 2]], 0, w)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, h)
            class_index = int(label) - 1
            detections.append({"class_index": class_index,
                               "class_name": DEIM_CLASSES.get(class_index, str(class_index)),
                               "confidence": float(score), "box": box.tolist()})
        return detections

    def detect_line_boxes(self, image_input: Any, *, skip_if_table: bool = False) -> LineBoxes | None:
        raw = self.detect_raw(image_input)
        if skip_if_table and any(d["class_index"] in DEIM_TABLE_CLASSES for d in raw):
            return None
        candidates = [d for d in raw if d["class_index"] in DEIM_LINE_CLASSES
                      and d["box"][2] - d["box"][0] > 3
                      and d["box"][3] - d["box"][1] > 3]
        kept = []
        detections = []
        for candidate in sorted(candidates, key=lambda d: d["confidence"], reverse=True):
            x1, y1, x2, y2 = candidate["box"]
            area = (x2 - x1) * (y2 - y1)
            parent = None
            for other in kept:
                a1, b1, a2, b2 = other["box"]
                inter = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
                other_area = (a2 - a1) * (b2 - b1)
                if (inter / (area + other_area - inter) >= self.iou_threshold
                        or inter / min(area, other_area) >= self.overlap_threshold):
                    parent = other
                    break
            if parent is None:
                kept.append(candidate)
            detections.append({
                "bbox": _integer_bbox(candidate["box"]),
                "score": float(candidate["confidence"]),
                "status": "kept" if parent is None else "suppressed",
                "parent_bbox": None if parent is None else _integer_bbox(parent["box"]),
                "role": "primary" if parent is None else _suppressed_role(candidate["box"], parent["box"]),
            })
        polygons = [[[float(x1), float(y1)], [float(x2), float(y1)],
                     [float(x2), float(y2)], [float(x1), float(y2)]]
                    for x1, y1, x2, y2 in (d["box"] for d in kept)]
        return LineBoxes(polygons, detections)


_DETECTORS: dict = {}
_DETECTOR_LOCK = threading.Lock()


def get_deim_detector(model_path: str, conf_threshold: float = 0.25,
                      iou_threshold: float = 0.50,
                      overlap_threshold: float = 0.85) -> DeimV2Detector:
    key = (str(model_path), conf_threshold, iou_threshold, overlap_threshold)
    with _DETECTOR_LOCK:
        if key not in _DETECTORS:
            _DETECTORS[key] = DeimV2Detector(model_path, conf_threshold, iou_threshold, overlap_threshold)
        return _DETECTORS[key]
