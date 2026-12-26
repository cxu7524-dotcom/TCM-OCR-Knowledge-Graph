"""只验证天头门控。无网络、无模型、无用户存储依赖。"""

import json
from pathlib import Path
import unittest

import cv2 as cv
import numpy as np
from PIL import Image

from ocr.h1_v2.margin_ink import MarginThresholds, evaluate_margin


ROOT = Path(__file__).resolve().parents[1] / "古籍评测集" / "医家类"


def gate(gray, q=100, **kw):
    return evaluate_margin(gray, (gray.shape[1], 900), {"paper_contrast": q}, {}, **kw)


def ink_sample(x=5, count=1):
    # 手工画出“妙”的左右部件，避免测试依赖系统字体。
    paper = np.full((160, 540), 215, np.uint8)
    for i in range(count):
        for path in (
            [(5, 1), (1, 12), (8, 17)],
            [(0, 7), (9, 6), (6, 14), (0, 20)],
            [(14, 0), (14, 12)],
            [(11, 4), (9, 10)],
            [(17, 4), (20, 9)],
            [(19, 11), (15, 16), (9, 20)],
        ):
            pts = np.array(path, np.int32) + (x, 34 + 24 * i)
            cv.polylines(paper, [pts.astype(np.int32)], False, 30, 1, cv.LINE_AA)
    return paper


class MarginInkTests(unittest.TestCase):
    def test_single_and_short_near_either_edge(self):
        for x, count in ((5, 1), (512, 2), (257, 3)):
            with self.subTest(x=x, count=count):
                a = ink_sample(x, count)
                before = a.copy()
                r = gate(a)
                self.assertTrue(r["recognition_scheduled"])
                self.assertEqual(r["evidence_state"], "verified")
                self.assertTrue(r["evidence_features"]["tracks"])
                self.assertEqual(json.loads(json.dumps(r)), r)
                np.testing.assert_array_equal(a, before)

    def test_background_binding_noise_and_frame_are_skipped(self):
        a = ink_sample(count=0)
        self.assertEqual(gate(a)["evidence_state"], "blank")
        rng = np.random.default_rng(328)
        a[:, :43] = rng.integers(10, 74, (160, 43), dtype=np.uint8)
        a[:, -3:] = 20
        a[103:107] = 20
        a[152:] = 16
        a[110:140, 60:120] = ink_sample()[30:60, 0:60]
        a[rng.random(a.shape) < 0.01] = 90
        cv.circle(a, (201, 40), 8, 34, 2)
        cv.rectangle(a, (300, 53), (333, 86), 23, 1)
        cv.circle(a, (260, 66), 3, 20, -1)
        r = gate(a)
        self.assertFalse(r["recognition_scheduled"])
        self.assertGreater(r["evidence_features"]["binding_width"], 0)
        self.assertEqual(r["evidence_features"]["frame_y"], 103)

    def test_faint_and_contrast_threshold(self):
        a = ink_sample()
        ghost = cv.addWeighted(a, 0.16, np.full_like(a, 215), 0.84, 0)
        self.assertFalse(gate(ghost)["recognition_scheduled"])
        strict = MarginThresholds(strong_contrast=2.1)
        self.assertFalse(gate(a, thresholds=strict)["recognition_scheduled"])

    @unittest.skipUnless(
        (ROOT / "温疫方論" / "page_12.png").exists()
        and (ROOT / "思濟堂方書" / "page_46.png").exists(),
        "本机未安装古籍评测集",
    )
    def test_real_short_annotations_and_print_through(self):
        for book, page, region, q, expected in (
            ("温疫方論", 12, (508, 0, 1024, 180), 70, True),
            ("温疫方論", 12, (0, 0, 508, 181), 70, True),
            ("思濟堂方書", 46, (512, 0, 1024, 194), 81, False),
            ("思濟堂方書", 46, (0, 0, 512, 190), 81, True),
        ):
            with self.subTest(book=book, page=page, region=region):
                with Image.open(ROOT / book / f"page_{page}.png") as scan:
                    gray = np.asarray(scan.crop(region).convert("L"))
                self.assertEqual(gate(gray, q)["recognition_scheduled"], expected)
