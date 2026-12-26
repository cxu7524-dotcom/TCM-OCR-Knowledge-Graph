"""无模型的双分辨率回归。工作图只供判定，实际识别仍应拿到高清原片。"""

from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

from ocr.h1_v2 import page
from ocr.h1_v2.runtime import H1Error
from ocr.layout_v2 import deskew, engine, geometry
from ocr.layout_v2.work_image import fit_size, source_groups, working_image


class WorkImageTests(TestCase):
    def test_limits_and_no_upscale(self):
        array = np.zeros((300, 100, 3), np.uint8)
        self.assertIs(working_image(array, 0), array)
        self.assertIs(working_image(array, 1600), array)
        for limit in (1600, 1920, 2048):
            w, h = fit_size(4200, 3854, limit)
            self.assertEqual(w, limit)
            self.assertLessEqual(abs(h - limit * 3854 / 4200), .5)
            self.assertEqual(fit_size(3854, 4200, limit), (h, w))
        for value in ("-1", "800", "abc"):
            with patch.dict(os.environ, TCM_H1_WORK_MAX_EDGE=value), self.assertRaises(H1Error):
                page.work_max_edge()

    def test_work_groups_then_hd_translation_rotation_and_roundtrip(self):
        # 非整数且略不等的两个比例，组在右叶，左右小字不能交换。
        image = np.full((271, 407, 3), 255, np.uint8)
        image[50:180, 300:350] = 0
        work = working_image(image, 160)
        ww, wh = work.shape[1], work.shape[0]
        rec = dict(group_id="g", group_bbox=[100, 25, 120, 80],
                   right_bbox=[110, 25, 120, 80], left_bbox=[100, 25, 108, 80])
        mapped = source_groups({"records": [rec]}, (407, 271), (ww, wh))
        leaf = dict(side="right", bbox=[203, 0, 407, 271], frame=[207, 20, 402, 240])
        probes = {k: dict(angle=1., count=3, spread=0.) for k in ("horizontal", "vertical")}
        with patch.object(geometry.frames, "locate_frames", return_value=[leaf]), \
             patch.object(deskew, "_lines", return_value=probes):
            halves, _, meta = geometry.build_geometry(image, "i", [], mapped, work_image=work)
        half = halves[0]
        self.assertAlmostEqual(half.angle, 1., places=3)
        group = meta["leaves"][0]["groups"][0]
        self.assertGreater(group["right_bbox"][0], group["left_bbox"][0])
        quad = np.array(group["quads"]["group_bbox"])
        original = np.c_[quad, np.ones(4)] @ np.array(half.inverse).T
        np.testing.assert_allclose(original[:, :2] * [ww/407, wh/271],
                                   [[100, 25], [120, 25], [120, 80], [100, 80]], atol=1e-7)
        self.assertEqual(rec["left_bbox"], [100, 25, 108, 80])

    def test_sparse_work_image_has_no_line_evidence(self):
        work = np.full((103, 105, 3), 255, np.uint8)
        lines = deskew._work_lines(work, (411, 404), [201, 0, 411, 404], [2, 30, 200, 350], 190)
        self.assertEqual([v["count"] for v in lines.values()], [0, 0])

    def test_hough_on_tilted_frame(self):
        source = np.full((1623, 1249, 3), 244, np.uint8)
        for x in range(100, 1181, 100):
            cv.line(source, (x, 180), (x, 1480), (22,) * 3, 4)
        for y in (180, 1480):
            cv.line(source, (100, y), (1100, y), (22,) * 3, 4)
        leaf = dict(side="single", bbox=[0, 0, 1249, 1623], frame=[50, 80, 1200, 1570])
        for angle in (0., 1.5, -2.2):
            matrix = cv.getRotationMatrix2D((620, 810), angle, 1.)
            image = cv.warpAffine(source, matrix, (1249, 1623), borderValue=(255,) * 3)
            half, _, _ = deskew.deskew_half(image, leaf, [], "i", work_image=working_image(image, 1024))
            self.assertAlmostEqual(half.angle, -angle, delta=.12)

    def test_parallel_and_serial_use_same_original_frame_once(self):
        image = np.full((807, 1249, 3), 255, np.uint8)
        packet = dict(status="completed", errors=[], records=[{
            "group_id": "g", "group_bbox": [50, 50, 150, 300],
            "left_bbox": [50, 50, 99, 300], "right_bbox": [100, 50, 150, 300],
        }])
        detector = SimpleNamespace(detect=lambda image, pid: [])
        results = []
        for parallel in (False, True):
            with patch.object(geometry.frames, "locate_frames", wraps=geometry.frames.locate_frames) as split, \
                 patch.object(engine, "detect_stage8_geometry", return_value=packet) as stage8:
                result = engine.analyze_layout(image, detector=detector, page_id="i", work_max_edge=1024,
                                               parallel_frames=parallel)
                self.assertEqual(result.audit["errors"], [])
                split.assert_called_once()
                stage8.assert_called_once()
                self.assertIs(split.call_args.args[0], image)
                self.assertEqual(stage8.call_args.args[0].shape, (662, 1024, 3))
                self.assertEqual(result.stage8["size"], [1024, 662])
                self.assertAlmostEqual(result.candidates[0].bbox[0], 50 * 1249 / 1024)
                self.assertAlmostEqual(result.candidates[0].bbox[3], 300 * 807 / 662)
                results.append((result.halves, result.geometry, result.candidates))
        self.assertEqual(*results)

    def test_working_gray_does_not_change_jpeg_or_body_fallback(self):
        rgb = np.random.default_rng(42).integers(0, 256, size=(303, 203, 3), dtype=np.uint8)
        image = Image.fromarray(rgb)
        eye = np.eye(3).tolist()
        leaf = dict(
            size=[203, 303], side="single", frame=[8, 70, 192, 274], frame_evidence={"frame": "rules"},
            boxes=1, rules=2, count_columns=1, columns=[[24, 80, 44, 265]],
            half=dict(half_page_id="h", forward=eye, inverse=eye),
            work_gray=np.zeros((151, 101), np.uint8),
        )
        calls = []

        def gate(gray, kind, wh, *_):
            calls.append((kind, wh, gray.shape))
            ok = wh == leaf["size"]
            return dict(evidence_state="verified" if ok else "pending",
                        recognition_scheduled=ok, evidence_features={})

        with patch.object(page.evidence, "evaluate", gate):
            regions, pictures = page.prepare([(leaf, image)])
        self.assertEqual(calls, [("body", [101, 151], (109, 101)),
                                 ("body", [203, 303], (217, 203)),
                                 ("top_margin", [101, 151], (37, 101))])
        self.assertEqual(regions[0]["actual_crop_bbox"], [0, 65, 203, 282])
        self.assertEqual(pictures, {0: page.padded_square(image.crop((0, 65, 203, 282)))[0]})

    def test_single_decode_preserves_upload_hash_and_detects_change(self):
        with TemporaryDirectory() as folder, patch.object(page, "_detector"), \
             patch.object(page, "prepare", return_value=([], {})), patch.object(page, "_leaves"):
            path = Path(folder) / "image.png"
            Image.new("RGB", (301, 203), "#986cc7").save(path)
            original = path.read_bytes()
            layout = SimpleNamespace(image_width=301, image_height=203, status="ok",
                                     audit=dict(errors=[], counts=dict(page_detect=1)))
            with patch.object(page, "analyze_layout", return_value=layout), \
                 patch.object(cv, "imdecode", wraps=cv.imdecode) as decode:
                digest, width, height, _, _ = page.prepare_page(str(path), "id")
                self.assertEqual((digest, width, height), (sha256(original).hexdigest(), 301, 203))
                decode.assert_called_once()
                self.assertEqual(original, path.read_bytes())

            def change(*args, **kwargs):
                path.write_bytes(original + b"changed")
                return layout

            with patch.object(page, "analyze_layout", side_effect=change), self.assertRaises(H1Error):
                page.prepare_page(str(path), "id")
