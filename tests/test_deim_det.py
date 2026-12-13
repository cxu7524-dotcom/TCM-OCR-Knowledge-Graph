import os
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from app import config
from ocr import deim_det, frame, recognize


class DeimConfigTests(unittest.TestCase):
    def test_model_resolution_priority(self):
        self.assertEqual(config.DEIM_DET_CANDIDATES, ("模型权重/deim-s-1024x1024-261124.onnx",))
        with tempfile.TemporaryDirectory() as directory, patch.object(config, "PROJECT_ROOT", Path(directory)):
            root = Path(directory)
            model_dir = root / "模型权重"
            model_dir.mkdir()
            candidate = root / config.DEIM_DET_CANDIDATES[0]
            extra = model_dir / "deim-extra.onnx"
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(config._resolve_deim_det_model(), ("", "missing"))
                extra.touch()
                self.assertEqual(config._resolve_deim_det_model(), ("模型权重/deim-extra.onnx", "auto"))
                candidate.touch()
                self.assertEqual(config._resolve_deim_det_model(), (config.DEIM_DET_CANDIDATES[0], "auto"))
            for value in ("off", "none", "disabled", "OFF"):
                with self.subTest(value=value), patch.dict(os.environ, {"TCM_OCR_DEIM_DET_MODEL": value}):
                    self.assertEqual(config._resolve_deim_det_model(), ("", "disabled"))
            with patch.dict(os.environ, {"TCM_OCR_DEIM_DET_MODEL": "custom.onnx"}):
                self.assertEqual(config._resolve_deim_det_model(), ("custom.onnx", "env"))

    def test_backend_resolution(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch.object(config, "_DEIM_DET_PATH", "模型权重/deim.onnx"):
                self.assertEqual(config._resolve_det_backend(), "ndlocr_deimv2")
                with patch.dict(os.environ, {"TCM_OCR_DET_BACKEND": " RapidOCR "}):
                    self.assertEqual(config._resolve_det_backend(), "rapidocr")
            with patch.object(config, "_DEIM_DET_PATH", ""):
                self.assertEqual(config._resolve_det_backend(), "rapidocr")

    def test_backend_environment_and_summary(self):
        env = os.environ.copy()
        env.pop("TCM_OCR_DET_BACKEND", None)
        code = "from app.config import CONFIG; print(CONFIG.ocr.det_backend, CONFIG.summary()['ocr_det_backend'])"
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "deim.onnx"
            model.touch()
            env["TCM_OCR_DEIM_DET_MODEL"] = str(model)
            self.assertEqual(subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip(), "ndlocr_deimv2 ndlocr_deimv2")
            env["TCM_OCR_DET_BACKEND"] = "rapidocr"
            self.assertEqual(subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip(), "rapidocr rapidocr")
            env.pop("TCM_OCR_DET_BACKEND")
            env["TCM_OCR_DEIM_DET_MODEL"] = "off"
            self.assertEqual(subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip(), "rapidocr rapidocr")

    def test_confidence_default_and_override(self):
        env = os.environ.copy()
        env.pop("TCM_OCR_DEIM_CONF", None)
        code = "from app.config import CONFIG; print(CONFIG.ocr.deim_conf_thresh)"
        self.assertEqual(subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip(), "0.25")
        env["TCM_OCR_DEIM_CONF"] = "0.1"
        self.assertEqual(subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip(), "0.1")


class DeimDetectorTests(unittest.TestCase):
    def setUp(self):
        deim_det._DETECTORS.clear()
        self.addCleanup(deim_det._DETECTORS.clear)
        session = Mock()
        session.get_inputs.return_value = [SimpleNamespace(name="image", shape=[1, 3, 40, 80]), SimpleNamespace(name="size")]
        session.get_outputs.return_value = [SimpleNamespace(name="labels"), SimpleNamespace(name="boxes"), SimpleNamespace(name="scores")]
        self.session = session
        with patch.object(deim_det.ort, "InferenceSession", return_value=session):
            self.detector = deim_det.DeimV2Detector("fake.onnx", conf_threshold=0.5)

    def test_preprocess_rectangular_channels_and_padding(self):
        for shape in ((20, 40), (40, 20, 3), (20, 40, 4)):
            with self.subTest(shape=shape):
                image = np.full(shape, 255, dtype=np.uint8)
                tensor, h, w, square = self.detector.preprocess(image)
                self.assertEqual((h, w, square), (shape[0], shape[1], max(shape[:2])))
                self.assertEqual(tensor.shape, (1, 3, 40, 80))
                self.assertEqual(tensor.dtype, np.float32)
                self.assertTrue(tensor.flags.c_contiguous)
                # A padded corner is black after normalization; an image corner is white.
                self.assertLess(tensor[0, 0, -1, -1], 0)
                self.assertGreater(tensor[0, 0, 0, 0], 0)

    def test_raw_scaling_clipping_labels_and_strict_threshold(self):
        self.session.run.return_value = [np.array([[2, 17, 4]]),
            np.array([[[-10, 5, 100, 35], [20, 10, 40, 20], [0, 0, 10, 10]]]),
            np.array([[0.9, 0.5, 0.1]])]
        raw = self.detector.detect_raw(np.zeros((20, 40, 3), dtype=np.uint8))
        self.assertEqual(len(raw), 1)
        self.assertEqual(raw[0]["class_index"], 1)
        self.assertEqual(raw[0]["class_name"], "line_main")
        self.assertEqual(raw[0]["box"], [0, 5, 40, 20])
        args = self.session.run.call_args.args
        np.testing.assert_array_equal(args[1]["size"], [[40, 80]])

    def test_line_filter_and_class_agnostic_suppression(self):
        def detection(cls, box, confidence):
            return {"class_index": cls, "box": box, "confidence": confidence}
        raw = [detection(0, [50, 50, 80, 80], .99), detection(8, [50, 0, 80, 30], .99),
               detection(1, [0, 0, 20, 20], .8), detection(16, [1, 1, 21, 21], .95),
               detection(3, [5, 5, 10, 10], .7), detection(1, [30, 0, 33, 20], .9),
               detection(1, [30, 0, 40, 3], .9), detection(3, [40, 40, 50, 50], .6)]
        with patch.object(self.detector, "detect_raw", return_value=raw):
            self.assertEqual(self.detector.detect_line_boxes(None), [
                [[1., 1.], [21., 1.], [21., 21.], [1., 21.]],
                [[40., 40.], [50., 40.], [50., 50.], [40., 50.]]])

    def test_table_skip(self):
        line = {"class_index": 1, "box": [0, 0, 10, 10], "confidence": .8}
        for cls in (11, 15):
            with self.subTest(cls=cls), patch.object(self.detector, "detect_raw", return_value=[line, {"class_index": cls}]):
                self.assertIsNone(self.detector.detect_line_boxes(None, skip_if_table=True))
                self.assertEqual(len(self.detector.detect_line_boxes(None, skip_if_table=False)), 1)

    def test_line_candidates_include_suppressed_structure_and_parent(self):
        def detection(box, confidence, cls=1):
            return {"class_index": cls, "box": box, "confidence": confidence}

        raw = [detection([10.2, 20.2, 30.2, 60.2], .95),
               detection([10, 20, 30, 60], .9, 16),
               detection([10, 0, 30, 100], .85),
               detection([15, 25, 22, 55], .8),
               detection([50, 10, 70, 50], .75),
               detection([52, 12, 68, 48], .7),
               detection([0, 0, 3, 10], .99),
               detection([0, 0, 30, 30], .99, 0)]
        with patch.object(self.detector, "detect_raw", return_value=raw):
            result = self.detector.detect_line_boxes(None)

        self.assertIsInstance(result, list)
        self.assertEqual(result, [
            [[10.2, 20.2], [30.2, 20.2], [30.2, 60.2], [10.2, 60.2]],
            [[50., 10.], [70., 10.], [70., 50.], [50., 50.]],
        ])
        self.assertEqual(result.detections, [
            {"bbox": [10, 20, 30, 60], "score": .95, "status": "kept", "parent_bbox": None, "role": "primary"},
            {"bbox": [10, 20, 30, 60], "score": .9, "status": "suppressed", "parent_bbox": [10, 20, 30, 60], "role": "duplicate"},
            {"bbox": [10, 0, 30, 100], "score": .85, "status": "suppressed", "parent_bbox": [10, 20, 30, 60], "role": "long"},
            {"bbox": [15, 25, 22, 55], "score": .8, "status": "suppressed", "parent_bbox": [10, 20, 30, 60], "role": "child"},
            {"bbox": [50, 10, 70, 50], "score": .75, "status": "kept", "parent_bbox": None, "role": "primary"},
            {"bbox": [52, 12, 68, 48], "score": .7, "status": "suppressed", "parent_bbox": [50, 10, 70, 50], "role": "duplicate"},
        ])

    def test_empty_line_candidates_still_return_metadata(self):
        with patch.object(self.detector, "detect_raw", return_value=[]):
            result = self.detector.detect_line_boxes(None)
        self.assertEqual(result, [])
        self.assertEqual(result.detections, [])

    def test_cache_includes_all_parameters(self):
        with patch.object(deim_det, "DeimV2Detector", side_effect=lambda *args: object()) as factory:
            base = deim_det.get_deim_detector("a", .2, .5, .8)
            self.assertIs(base, deim_det.get_deim_detector("a", .2, .5, .8))
            for args in (("b", .2, .5, .8), ("a", .3, .5, .8), ("a", .2, .6, .8), ("a", .2, .5, .9)):
                self.assertIsNot(base, deim_det.get_deim_detector(*args))
            self.assertEqual(factory.call_count, 5)


class DeimIntegrationTests(unittest.TestCase):
    def configured(self, **kwargs):
        return replace(recognize.CONFIG, ocr=replace(recognize.CONFIG.ocr, **kwargs))

    def test_backend_aliases_and_resolution(self):
        aliases = {"deimv2": "ndlocr_deimv2", "ndlocr": "ndlocr_deimv2",
                   "ndlocr_deimv2": "ndlocr_deimv2", "deimv2_all": "ndlocr_deimv2_all",
                   "ndlocr_deimv2_all": "ndlocr_deimv2_all", " DEIMV2_ALL ": "ndlocr_deimv2_all"}
        for name in (*aliases, "rapidocr", "other", ""):
            with self.subTest(name=name), patch.object(recognize, "CONFIG", self.configured(det_backend=name)):
                self.assertEqual(recognize.det_backend_name(), aliases.get(name, "rapidocr"))
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "deim.onnx"
            model.touch()
            for backend in ("ndlocr_deimv2", "ndlocr_deimv2_all"):
                with self.subTest(backend=backend):
                    cfg = self.configured(det_backend=backend, deim_det_model=str(model), det_model="", det_model_source="bundled")
                    with patch.object(recognize, "CONFIG", cfg):
                        model.touch()
                        path, name, detail = recognize.resolve_det_model()
                        self.assertEqual((path, name), (str(model), "ndlocr-lite:deim.onnx"))
                        model.unlink()
                        path, name, detail = recognize.resolve_det_model()
                        self.assertEqual(path, "")
                        self.assertIn("ch_PP-OCRv4", name)
                        self.assertIn("DEIMv2 缺失回退", detail)

    def test_adapter_detection_and_fallback(self):
        adapter = recognize.RapidOcrAdapter()
        image = np.zeros((20, 30, 3), dtype=np.uint8)
        polys = [[[1, 2], [8, 2], [8, 9], [1, 9]]]
        detector = Mock()
        detector.detect_line_boxes.return_value = polys
        result = [(polys[0], "text", .9)]
        with patch.object(recognize, "resolve_deim_det_model", return_value=("model", "model", "env")), \
             patch.object(deim_det, "get_deim_detector", return_value=detector), \
             patch.object(adapter, "recognize_boxes", return_value=result) as rec:
            self.assertEqual(adapter.infer_deim(image, skip_if_table=True), result)
            detector.detect_line_boxes.assert_called_once_with(image, skip_if_table=True)
            rec.assert_called_once_with(image, polys)
            detector.detect_line_boxes.return_value = None
            self.assertIsNone(adapter.infer_deim(image, skip_if_table=True))
        with patch.object(recognize, "resolve_deim_det_model", return_value=("", "", "missing")):
            self.assertIsNone(adapter.infer_deim(image))
        engine = Mock(return_value=([[polys[0], " fallback ", .87]], None))
        with patch.object(recognize, "det_backend_name", return_value="ndlocr_deimv2"), \
             patch.object(adapter, "infer_deim", return_value=None) as infer, \
             patch.object(recognize, "_engine", return_value=engine), \
             patch.object(recognize, "_rerank_inference"):
            self.assertEqual(adapter.infer(image), [(polys[0], "fallback", .87)])
            infer.assert_not_called()
            engine.assert_called_once()
        engine.reset_mock()
        with patch.object(recognize, "det_backend_name", return_value="ndlocr_deimv2_all"), \
             patch.object(adapter, "infer_deim", return_value=None) as infer, \
             patch.object(recognize, "_engine", return_value=engine), \
             patch.object(recognize, "_rerank_inference"):
            self.assertEqual(adapter.infer(image), [(polys[0], "fallback", .87)])
            infer.assert_called_once_with(image, skip_if_table=True)
            engine.assert_called_once()
        with patch.object(recognize, "det_backend_name", return_value="ndlocr_deimv2_all"), \
             patch.object(adapter, "infer_deim", return_value=result) as infer, \
             patch.object(recognize, "_engine") as engine_factory:
            self.assertEqual(adapter.infer(image), result)
            infer.assert_called_once_with(image, skip_if_table=True)
            engine_factory.assert_not_called()

    def test_frame_body_and_margin_routing(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        poly = [[5, 5], [15, 5], [15, 15], [5, 15]]
        class Adapter:
            def __init__(self):
                self.body = Mock(return_value=[(poly, "body", .9)])
                self.margin = Mock(return_value=[(poly, "margin", .8)])
            def infer(self, crop):
                return self.margin(crop)
            def infer_deim(self, crop, **kwargs):
                return self.body(crop, **kwargs)
        adapter = Adapter()
        cfg = replace(frame.CONFIG, ocr=replace(frame.CONFIG.ocr, rotate_det=False, remove_grid=False, strip_kunten=False))
        with patch.object(frame, "CONFIG", cfg), patch.object(frame, "imread_unicode", return_value=image), \
             patch.object(frame, "detect_body_frames", return_value=[{"bbox": [10, 20, 90, 90], "top_y": 20, "bot_y": 90}]), \
             patch.object(frame, "det_backend_name", return_value="ndlocr_deimv2"), \
             patch.object(frame, "resolve_det_model", return_value=("model", "ndlocr-lite:deim.onnx", "env")):
            result = frame.recognize_with_frame_isolation("image", "P", adapter.infer)
        self.assertIsNotNone(result)
        self.assertEqual(adapter.body.call_count, 1)
        self.assertEqual(adapter.body.call_args.kwargs, {"skip_if_table": False})
        self.assertEqual(adapter.body.call_args.args[0].shape, (66, 76, 3))
        self.assertEqual(adapter.margin.call_count, 1)
        self.assertEqual(adapter.margin.call_args.args[0].shape, (18, 100, 3))
        self.assertEqual([b.kind for b in result.blocks], ["paragraph", "margin_note"])
        self.assertTrue(any("ndlocr-lite:deim.onnx" in note for note in result.notes))
        with patch.object(frame, "det_backend_name", return_value="ndlocr_deimv2_all"):
            frame._infer_body_crop(image, adapter.infer, rotate_det=False)
        self.assertEqual(adapter.body.call_count, 2)
        self.assertEqual(adapter.body.call_args.kwargs, {"skip_if_table": False})


if __name__ == "__main__":
    unittest.main()
