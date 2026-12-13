import os
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from app import config
from ocr import recognize


class OcrConfigDefaultsTests(unittest.TestCase):
    def test_model_candidates_and_fallback(self):
        self.assertEqual(config.REC_MODEL_CANDIDATES, (
            "模型权重/PP-OCRv5_server_rec_official.onnx",
            "模型权重/ch_PP-OCRv5_rec_mobile.onnx",
        ))
        with tempfile.TemporaryDirectory() as directory, patch.object(config, "PROJECT_ROOT", Path(directory)), \
                patch.dict(os.environ, {"TCM_OCR_REC_MODEL": ""}):
            server, mobile = (Path(directory) / path for path in config.REC_MODEL_CANDIDATES)
            server.parent.mkdir()
            self.assertEqual(config._resolve_rec_model(), ("", "bundled"))
            mobile.touch()
            self.assertEqual(config._resolve_rec_model(), (config.REC_MODEL_CANDIDATES[1], "auto"))
            server.touch()
            self.assertEqual(config._resolve_rec_model(), (config.REC_MODEL_CANDIDATES[0], "auto"))

    def test_det_model_candidates_and_three_level_resolution(self):
        candidates = (
            "模型权重/PP-OCRv5_server_det_official.onnx",
            "模型权重/PP-OCRv5_server_det.onnx",
        )
        self.assertEqual(config.DET_MODEL_CANDIDATES, candidates)
        with tempfile.TemporaryDirectory() as directory, patch.object(config, "PROJECT_ROOT", Path(directory)):
            root = Path(directory)
            model_dir = root / "模型权重"
            model_dir.mkdir()
            official, regular = (root / name for name in candidates)
            extra = model_dir / "PP-OCRv5_server_det_extra.onnx"
            with patch.dict(os.environ, {"TCM_OCR_DET_MODEL": "auto"}, clear=True):
                self.assertEqual(config._resolve_det_model(), ("", "bundled"))
                extra.touch()
                self.assertEqual(config._resolve_det_model(), ("模型权重/" + extra.name, "auto"))
                regular.touch()
                self.assertEqual(config._resolve_det_model(), (candidates[1], "auto"))
                official.touch()
                self.assertEqual(config._resolve_det_model(), (candidates[0], "auto"))
            for env in ({}, {"TCM_OCR_DET_MODEL": ""}):
                with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                    self.assertEqual(config._resolve_det_model(), ("", "bundled"))
            with patch.dict(os.environ, {"TCM_OCR_DET_AUTO": "1"}, clear=True):
                self.assertEqual(config._resolve_det_model(), (candidates[0], "auto"))
            with patch.dict(os.environ, {"TCM_OCR_DET_MODEL": "bundled", "TCM_OCR_DET_AUTO": "1"}, clear=True):
                self.assertEqual(config._resolve_det_model(), ("", "bundled"))
            with patch.dict(os.environ, {"TCM_OCR_DET_MODEL": "/custom/det.onnx"}, clear=True):
                self.assertEqual(config._resolve_det_model(), ("/custom/det.onnx", "env"))

    def test_rotate_det_environment_and_summary(self):
        env = os.environ.copy()
        env.pop("TCM_OCR_ROTATE_DET", None)
        env["TCM_OCR_DET_MODEL"] = "bundled"
        code = (
            "from app.config import CONFIG, BUNDLED_DET_MODEL; "
            "s = CONFIG.summary(); "
            "print(int(CONFIG.ocr.rotate_det), int(s['ocr_rotate_det']), "
            "int(s['ocr_det_model'] == BUNDLED_DET_MODEL), s['ocr_det_model_source'])"
        )
        self.assertEqual(subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip(), "0 0 1 bundled")
        env["TCM_OCR_ROTATE_DET"] = "1"
        self.assertEqual(subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip(), "1 1 1 bundled")
        env["TCM_OCR_DET_MODEL"] = "custom-det.onnx"
        code = "from app.config import CONFIG; s=CONFIG.summary(); print(s['ocr_det_model'], s['ocr_det_model_source'])"
        self.assertEqual(subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip(), "custom-det.onnx env")

    def test_flag_defaults_and_rerank_opt_out(self):
        env = os.environ.copy()
        for key in ("CTC_RERANK", "FRAME_ISOLATE", "REMOVE_GRID", "STRIP_KUNTEN", "MERGE_JIAZHU", "COL_SEG_JIAZHU", "DESHOWTHROUGH"):
            env.pop("TCM_OCR_" + key, None)
        code = (
            "from app.config import CONFIG; "
            "o = CONFIG.ocr; "
            "print(int(o.ctc_rerank), int(o.frame_isolate), int(o.remove_grid), "
            "int(o.strip_kunten), int(o.merge_jiazhu), int(o.col_seg_jiazhu), "
            "int(CONFIG.summary()['ocr_col_seg_jiazhu']), int(o.deshowthrough), "
            "int(CONFIG.summary()['ocr_deshowthrough']))"
        )
        self.assertEqual(subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip(), "1 1 0 0 0 1 1 1 1")
        env["TCM_OCR_CTC_RERANK"] = "0"
        env["TCM_OCR_FRAME_ISOLATE"] = "0"
        env["TCM_OCR_COL_SEG_JIAZHU"] = "0"
        env["TCM_OCR_DESHOWTHROUGH"] = "0"
        self.assertEqual(subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip(), "0 0 0 0 0 0 0 0 0")


class RecognizeKeysTests(unittest.TestCase):
    def setUp(self):
        config_patch = patch.object(recognize, "CONFIG", replace(recognize.CONFIG, ocr=replace(recognize.CONFIG.ocr, det_backend="rapidocr", det_model="", det_model_source="bundled")))
        config_patch.start()
        self.addCleanup(config_patch.stop)
        recognize._ENGINES.clear()
        self.addCleanup(recognize._ENGINES.clear)
        self.env = patch.dict(os.environ, {"TCM_OCR_REC_KEYS": ""})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.model = Path(self.temp.name) / "model.onnx"
        self.model.touch()
        self.keys = self.model.with_suffix(".keys.txt")
        rapid_patcher = patch("rapidocr_onnxruntime.RapidOCR")
        self.rapid = rapid_patcher.start()
        self.addCleanup(rapid_patcher.stop)

    def test_companion_keys(self):
        self.keys.touch()
        self.assertEqual(recognize._resolve_rec_keys(str(self.model)), str(self.keys.resolve()))
        recognize._engine(str(self.model))
        self.rapid.assert_called_once_with(rec_model_path=str(self.model), rec_keys_path=str(self.keys.resolve()))

    def test_without_keys(self):
        self.assertEqual(recognize._resolve_rec_keys(str(self.model)), "")
        recognize._engine(str(self.model))
        self.rapid.assert_called_once_with(rec_model_path=str(self.model))

    def test_environment_takes_precedence_and_cache_tracks_keys(self):
        self.keys.touch()
        other = Path(self.temp.name) / "other.txt"
        other.touch()
        recognize._engine(str(self.model))
        with patch.dict(os.environ, {"TCM_OCR_REC_KEYS": str(other)}):
            self.assertEqual(recognize._resolve_rec_keys(str(self.model)), str(other.resolve()))
            recognize._engine(str(self.model))
        self.assertEqual(self.rapid.call_count, 2)
        self.rapid.assert_called_with(rec_model_path=str(self.model), rec_keys_path=str(other.resolve()))

    def test_relative_environment_and_missing_override(self):
        root = Path(recognize.__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=root) as directory:
            keys = Path(directory) / "keys.txt"
            keys.touch()
            with patch.dict(os.environ, {"TCM_OCR_REC_KEYS": str(keys.relative_to(root))}):
                self.assertEqual(recognize._resolve_rec_keys(str(self.model)), str(keys.resolve()))
        self.keys.touch()
        with patch.dict(os.environ, {"TCM_OCR_REC_KEYS": "missing-keys.txt"}):
            self.assertEqual(recognize._resolve_rec_keys(str(self.model)), str(self.keys.resolve()))

    def test_empty_model_uses_default_arguments(self):
        with patch.dict(os.environ, {"TCM_OCR_REC_KEYS": str(self.model)}):
            self.assertEqual(recognize._resolve_rec_keys(""), "")
            recognize._engine("")
        self.rapid.assert_called_once_with()

    def test_resolve_det_model_and_name(self):
        for raw, source, expected_path, expected_name, detail in (
            (str(self.model), "env", str(self.model), self.model.name, "来源=env"),
            (str(self.model.parent / "missing.onnx"), "auto", "", "ch_PP-OCRv4_det_infer.onnx\uff08\u5305\u5185\u9ed8\u8ba4\uff09", "回退"),
            ("bundled", "bundled", "", "ch_PP-OCRv4_det_infer.onnx\uff08\u5305\u5185\u9ed8\u8ba4\uff09", "来源=bundled"),
        ):
            with self.subTest(raw=raw), patch.object(recognize, "CONFIG", replace(
                    recognize.CONFIG, ocr=replace(recognize.CONFIG.ocr, det_model=raw, det_model_source=source))):
                path, name, explanation = recognize.resolve_det_model()
                self.assertEqual((path, name), (expected_path, expected_name))
                self.assertIn(detail, explanation)
                self.assertEqual(recognize.det_model_name(), expected_name)

    def test_engine_cache_tracks_detector_and_v5_normalization(self):
        v5 = self.model.parent / "PP-OCRv5_server_det.onnx"
        v5.touch()
        other = self.model.parent / "other-det.onnx"
        other.touch()
        self.rapid.side_effect = lambda **kwargs: object()
        bundled = recognize._engine("", "bundled")
        custom = recognize._engine("", str(v5))
        other_engine = recognize._engine("", str(other))
        self.assertIsNot(bundled, custom)
        self.assertIsNot(custom, other_engine)
        self.assertIs(recognize._engine("", str(v5)), custom)
        self.assertIs(recognize._engine("", "bundled"), bundled)
        self.assertIs(recognize._engine("", str(self.model.parent / "missing.onnx")), bundled)
        self.assertEqual(self.rapid.call_count, 3)
        self.assertEqual(self.rapid.call_args_list[0].kwargs, {})
        self.assertEqual(self.rapid.call_args_list[1].kwargs, {
            "det_model_path": str(v5), "det_mean": [0.485, 0.456, 0.406],
            "det_std": [0.229, 0.224, 0.225],
        })
        self.assertEqual(self.rapid.call_args_list[2].kwargs, {"det_model_path": str(other)})

    def test_adapter_recognize_reports_detector(self):
        adapter = recognize.RapidOcrAdapter()
        with patch.object(adapter, "infer", return_value=[]), patch.object(recognize, "_image_size", return_value=(20, 30)):
            result = adapter.recognize("image", "P")
        self.assertTrue(any("检测模型：" in note and "ch_PP-OCRv4_det_infer.onnx\uff08\u5305\u5185\u9ed8\u8ba4\uff09" in note for note in result.notes))


if __name__ == "__main__":
    unittest.main()
