import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from app.schemas import Block, source_hash_of
from ocr import frame, layout
from ocr.frame import (_find_spread_split_x, detect_body_frames, recognize_with_frame_isolation,
                       rotate_ccw90, map_box_from_ccw90)


def make_block(name, bbox, kind="paragraph"):
    return Block(page_id="P", bbox=bbox, line_id=name, quote=name,
                 source_hash=source_hash_of("test", name), text=name, text_norm=name,
                 kind=kind, conf=.9, col_id=0, block_ref="P:" + name)


def box(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


class TestFrameIsolation(unittest.TestCase):
    def setUp(self):
        self.img = np.full((600, 1000, 3), 255, np.uint8)
        for x1, x2 in ((2, 480), (520, 998)):
            cv2.rectangle(self.img, (x1, 100), (x2, 540), (0, 0, 0), 1)
        cv2.putText(self.img, "NOTE", (100, 50), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
        cv2.rectangle(self.img, (8, 150), (16, 200), (0, 0, 0), -1)

    def test_detect_two_frames(self):
        frames = detect_body_frames(self.img)
        self.assertEqual([f["half"] for f in frames], ["R", "L"])
        for frame, expected in zip(frames, ([520, 100, 998, 540], [2, 100, 480, 540])):
            for actual, target in zip(frame["bbox"], expected):
                self.assertLessEqual(abs(actual - target), 5)

    def test_offset_gutter_preserves_both_frames(self):
        for left_end, right_start in ((430, 470), (530, 570)):
            with self.subTest(left_end=left_end):
                img = np.full((600, 1000, 3), 255, np.uint8)
                for x0, x1 in ((20, left_end), (right_start, 980)):
                    cv2.rectangle(img, (x0, 100), (x1, 540), (0, 0, 0), 1)
                frames = detect_body_frames(img)
                self.assertEqual([f['half'] for f in frames], ['R', 'L'])
                self.assertLessEqual(abs(frames[0]['bbox'][0] - right_start), 5)
                self.assertLessEqual(abs(frames[1]['bbox'][2] - left_end), 5)
                self.assertLess(frames[1]['bbox'][2], frames[0]['bbox'][0])

    def test_no_evidence_for_gutter_falls_back_to_center(self):
        binary = np.zeros((600, 1000), np.uint8)
        self.assertEqual(_find_spread_split_x(binary, binary, 600, 1000), 500)
        binary[24:72, 445:455] = 255
        self.assertEqual(_find_spread_split_x(binary, np.zeros_like(binary), 600, 1000), 500)
        binary[552:588, 445:455] = 255
        self.assertEqual(_find_spread_split_x(binary, np.zeros_like(binary), 600, 1000), 450)
        self.assertEqual(detect_body_frames(np.full((600, 1000), 255, np.uint8)), [])

    def test_broken_corners_recover_outer_bounds(self):
        img = np.full((600, 1000, 3), 255, np.uint8)
        for x0, x1 in ((20, 480), (520, 980)):
            for x in (x0, x1):
                cv2.line(img, (x, 100), (x, 540), (0, 0, 0), 2)
            for y in (100, 540):
                cv2.line(img, (x0, y), (x0 + 42, y + 2), (0, 0, 0), 2)
                cv2.line(img, (x0 + 52, y + 2), (x1 - 52, y + 2), (0, 0, 0), 2)
                cv2.line(img, (x1 - 42, y + 2), (x1, y), (0, 0, 0), 2)
        frames = detect_body_frames(img)
        self.assertEqual(len(frames), 2)
        for frame, (left, right) in zip(frames, ((520, 980), (20, 480))):
            self.assertLessEqual(frame["bbox"][0], left + 4)
            self.assertGreaterEqual(frame["bbox"][2], right - 4)

    def test_short_border_fragment_does_not_expand_without_corner_evidence(self):
        img = np.full((600, 1000, 3), 255, np.uint8)
        for x0, x1 in ((65, 435), (565, 935)):
            cv2.rectangle(img, (x0, 100), (x1, 540), (0, 0, 0), 2)
        # A short vertical remnant and an unrelated line only at the top.
        cv2.line(img, (20, 220), (20, 300), (0, 0, 0), 2)
        cv2.line(img, (20, 100), (55, 100), (0, 0, 0), 2)
        frames = detect_body_frames(img)
        self.assertGreaterEqual(frames[1]["bbox"][0], 60)

    def test_watermark_breaks_long_seed_but_frame_is_recovered(self):
        img = np.full((600, 1000, 3), 255, np.uint8)
        for x0, x1 in ((20, 480), (520, 980)):
            for x in (x0, x1):
                cv2.line(img, (x, 100), (x, 540), (0, 0, 0), 2)
            for y in (100, 540):
                cv2.line(img, (x0, y), (x0 + 285, y), (0, 0, 0), 2)
                # Short, nearly joined segments simulate ink weakened by a watermark.
                for x in range(x0 + 290, x1, 45):
                    cv2.line(img, (x, y), (min(x + 40, x1), y), (0, 0, 0), 2)
            cv2.rectangle(img, (x1 - 35, 180), (x1 - 5, 300), (0, 0, 0), 2)
        frames = detect_body_frames(img)
        self.assertEqual([f["half"] for f in frames], ["R", "L"])
        for frame, (x0, x1) in zip(frames, ((520, 980), (20, 480))):
            self.assertLessEqual(frame["bbox"][0], x0 + 4)
            self.assertGreaterEqual(frame["bbox"][2], x1 - 4)

    def test_uploaded_page_frame_regression(self):
        path = Path("data/uploads/P20261209194447-f31d43.png")
        if not path.is_file():
            self.skipTest("page image unavailable")
        from ocr.vertical import imread_unicode
        frames = detect_body_frames(imread_unicode(str(path)))
        self.assertEqual([f["half"] for f in frames], ["R", "L"])
        right, left = (f["bbox"] for f in frames)
        for bbox, limits in ((left, (145, 1325, 512, 2215)),
                             (right, (1490, 2745, 515, 2225))):
            self.assertLessEqual(bbox[0] + 2, limits[0])
            self.assertGreaterEqual(bbox[2] - 2, limits[1])
            self.assertLessEqual(bbox[1] + 2, limits[2])
            self.assertGreaterEqual(bbox[3] - 2, limits[3])

    def test_uploaded_page_right_edge_real_ocr(self):
        path = Path("data/uploads/P20261209194447-f31d43.png")
        if not path.is_file():
            self.skipTest("page image unavailable")
        from ocr.recognize import get_adapter
        adapter, _ = get_adapter("rapidocr")
        if adapter.name != "rapidocr" or not adapter.available():
            self.skipTest("real OCR model unavailable")
        result = recognize_with_frame_isolation(str(path), "P", adapter.infer)
        self.assertIsNotNone(result)
        texts = [b.text for b in result.blocks if 1180 <= b.bbox[0] <= 1350]
        self.assertTrue(any("生姜" in text and "去渣" in text for text in texts), texts)

    def test_no_frame(self):
        img = np.full((600, 500, 3), 255, np.uint8)
        cv2.putText(img, "ordinary text", (30, 180), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 2)
        self.assertEqual(detect_body_frames(img), [])

    def test_spread_with_only_one_frame_is_rejected(self):
        img = np.full((600, 1000, 3), 255, np.uint8)
        cv2.rectangle(img, (520, 100), (980, 540), (0, 0, 0), 1)
        self.assertEqual(detect_body_frames(img), [])

    def test_nearly_square_spread_detects_both_frames(self):
        img = np.full((1000, 1050, 3), 255, np.uint8)
        for x1, x2 in ((20, 500), (550, 1030)):
            cv2.rectangle(img, (x1, 150), (x2, 900), (0, 0, 0), 1)
        self.assertEqual([f["half"] for f in detect_body_frames(img)], ["R", "L"])

    def test_spread_with_misaligned_frames_is_rejected(self):
        img = np.full((1000, 1400, 3), 255, np.uint8)
        cv2.rectangle(img, (30, 80), (670, 900), (0, 0, 0), 1)
        cv2.rectangle(img, (730, 250), (1370, 900), (0, 0, 0), 1)
        self.assertEqual(detect_body_frames(img), [])

    def test_portrait_table_grid_is_rejected(self):
        img = np.full((1000, 700, 3), 255, np.uint8)
        cv2.line(img, (100, 80), (600, 80), (0, 0, 0), 1)
        cv2.rectangle(img, (50, 180), (650, 900), (0, 0, 0), 1)
        cv2.line(img, (50, 500), (650, 500), (0, 0, 0), 1)
        self.assertEqual(detect_body_frames(img), [])

    def test_portrait_outer_border_with_header_underline_is_rejected(self):
        img = np.full((1200, 900, 3), 255, np.uint8)
        cv2.rectangle(img, (30, 30), (870, 1170), (0, 0, 0), 1)
        cv2.line(img, (30, 118), (870, 118), (0, 0, 0), 1)
        self.assertEqual(detect_body_frames(img), [])

    def test_portrait_frame_requires_both_vertical_borders(self):
        img = np.full((1000, 700, 3), 255, np.uint8)
        cv2.rectangle(img, (50, 150), (650, 900), (0, 0, 0), 1)
        self.assertEqual([f["half"] for f in detect_body_frames(img)], ["ALL"])
        cv2.line(img, (650, 151), (650, 899), (255, 255, 255), 3)
        self.assertEqual(detect_body_frames(img), [])

    def test_recognize_and_map(self):
        frames = detect_body_frames(self.img)
        def infer(crop):
            if crop.shape[0] < 100:
                return [(box(50, 10, 80, 30), "note", .8)]
            if infer.calls == 0:
                infer.calls += 1
                return [(box(20, 10, 40, 90), "body", .9)]
            return [(box(4, 20, 12, 80), "spine", .7)]
        infer.calls = 0
        with patch("ocr.frame.imread_unicode", return_value=self.img):
            result = recognize_with_frame_isolation("image", "P", infer)
        self.assertEqual([b.kind for b in result.blocks], ["paragraph", "spine", "margin_note"])
        right, left = [f["bbox"] for f in frames]
        self.assertEqual(result.blocks[0].bbox, [right[0]+22, right[1]+12, right[0]+42, right[1]+92])
        self.assertEqual(result.blocks[1].bbox, [left[0]+6, left[1]+22, left[0]+14, left[1]+82])
        self.assertEqual(result.blocks[2].bbox, [50, 10, 80, 30])

    def test_rotation_and_mapping_preserve_rectangular_pixels(self):
        for height, width in ((3, 7), (8, 4)):
            with self.subTest(height=height, width=width):
                image = np.arange(height * width, dtype=np.uint8).reshape(height, width)
                rotated = rotate_ccw90(image)
                self.assertEqual(rotated.shape, (width, height))
                self.assertTrue(rotated.flags.c_contiguous)
                points = [[x, y] for y in range(width) for x in range(height)]
                mapped = map_box_from_ccw90(points, width)
                for (rx, ry), (x, y) in zip(points, mapped):
                    self.assertEqual((x, y), (width - 1 - ry, rx))
                    self.assertEqual(rotated[ry, rx], image[int(y), int(x)])
                np.testing.assert_array_equal(np.rot90(rotated, -1), image)

    def test_rotated_detection_uses_original_crop_for_recognition(self):
        image = np.arange(50 * 60 * 3, dtype=np.uint8).reshape(50, 60, 3)
        frames = [{"bbox": [10, 10, 40, 30], "top_y": 10}]
        crop = image[12:28, 12:38]
        rotated_box = box(2, 3, 8, 10)
        mapped_box = [[22.0, 2.0], [22.0, 8.0], [15.0, 8.0], [15.0, 2.0]]

        class Adapter:
            def __init__(self):
                self.detected = []
                self.recognized = []
                self.margins = []

            def detect_boxes(self, img):
                self.detected.append(img.copy())
                return [rotated_box]

            def recognize_boxes(self, img, boxes):
                self.recognized.append((img.copy(), boxes))
                return [(boxes[0], "body", .9)]

            def infer(self, img):
                self.margins.append(img.copy())
                return [(box(1, 1, 5, 4), "note", .8)]

        adapter = Adapter()
        settings = replace(frame.CONFIG, ocr=replace(frame.CONFIG.ocr, rotate_det=True, remove_grid=False, strip_kunten=False))
        with patch.object(frame, "CONFIG", settings), patch.object(frame, "imread_unicode", return_value=image), \
                patch.object(frame, "detect_body_frames", return_value=frames):
            result = recognize_with_frame_isolation("image", "P", adapter.infer)
        self.assertEqual(len(adapter.detected), 1)
        np.testing.assert_array_equal(adapter.detected[0], np.rot90(crop))
        self.assertEqual(len(adapter.recognized), 1)
        np.testing.assert_array_equal(adapter.recognized[0][0], crop)
        self.assertEqual(adapter.recognized[0][1], [mapped_box])
        self.assertEqual(len(adapter.margins), 1)
        np.testing.assert_array_equal(adapter.margins[0], image[:8, :])
        self.assertEqual([(b.kind, b.bbox) for b in result.blocks],
                         [("paragraph", [27, 14, 34, 20]), ("margin_note", [1, 1, 5, 4])])
        self.assertTrue(any("检测模型：" in note for note in result.notes))
        self.assertTrue(any("检测旋转：" in note for note in result.notes))

    def test_rotated_plain_infer_maps_boxes_to_page(self):
        image = np.arange(50 * 60 * 3, dtype=np.uint8).reshape(50, 60, 3)
        frames = [{"bbox": [10, 10, 40, 30], "top_y": 10}]
        calls = []

        def infer(img):
            calls.append(img.copy())
            return [(box(2, 3, 8, 10), "body", .9)] if len(calls) == 1 else []

        settings = replace(frame.CONFIG, ocr=replace(frame.CONFIG.ocr, rotate_det=True, remove_grid=False, strip_kunten=False))
        with patch.object(frame, "CONFIG", settings), patch.object(frame, "imread_unicode", return_value=image), \
                patch.object(frame, "detect_body_frames", return_value=frames):
            result = recognize_with_frame_isolation("image", "P", infer)
        np.testing.assert_array_equal(calls[0], np.rot90(image[12:28, 12:38]))
        np.testing.assert_array_equal(calls[1], image[:8, :])
        self.assertEqual(result.blocks[0].bbox, [27, 14, 34, 20])

    def test_layout_keeps_auxiliary_separate(self):
        def body():
            return [make_block("left", [100, 100, 120, 300]), make_block("right", [300, 100, 320, 300])]
        baseline, _ = layout.analyze_layout(body(), "P", direction="vertical-rtl")
        items, lay = layout.analyze_layout(body() + [make_block("note", [100, 10, 320, 40], "margin_note"),
                                                      make_block("spine", [1, 100, 12, 300], "spine")],
                                           "P", direction="vertical-rtl")
        self.assertEqual([(b.text, b.col_id, b.reading_order) for b in items[:2]],
                         [(b.text, b.col_id, b.reading_order) for b in baseline])
        self.assertEqual([(b.kind, b.col_id, b.reading_order) for b in items[2:]],
                         [("margin_note", -2, 3), ("spine", -3, 4)])
        self.assertEqual(lay.block_order, [b.block_ref for b in items])

    def test_pipeline_uses_isolation_and_falls_back(self):
        from types import SimpleNamespace
        from ocr import pipeline
        from ocr.recognize import RecognizeResult
        adapter = SimpleNamespace(name="rapidocr", infer=lambda image: [])
        isolated = RecognizeResult(blocks=[make_block("body", [10, 20, 30, 40])])
        fallback = RecognizeResult()
        config = SimpleNamespace(ocr=SimpleNamespace(frame_isolate=True, vertical_split=False, pick="auto"))
        with patch.object(pipeline, "CONFIG", config), \
             patch("ocr.recognize.get_adapter", return_value=(adapter, [])), \
             patch("ocr.frame.recognize_with_frame_isolation", return_value=isolated), \
             patch.object(pipeline, "recognize", return_value=fallback) as whole:
            self.assertIs(pipeline._recognize_page("image", "P", None), isolated)
            whole.assert_not_called()
        with patch.object(pipeline, "CONFIG", config), \
             patch("ocr.recognize.get_adapter", return_value=(adapter, [])), \
             patch("ocr.frame.recognize_with_frame_isolation", return_value=None), \
             patch.object(pipeline, "recognize", return_value=fallback) as whole:
            self.assertIs(pipeline._recognize_page("image", "P", None), fallback)
            whole.assert_called_once()

    def test_spread_without_body_frames_uses_deim_on_both_leaves(self):
        from ocr import pipeline, recognize
        from ocr.vertical import split_spread

        image = np.full_like(self.img, 255)
        for x in (70, 150, 230, 310, 610, 690, 770, 850, 930):
            for y in range(100, 500, 36):
                cv2.rectangle(image, (x, y), (x + 17, y + 20), (0, 0, 0), -1)
        self.assertEqual(detect_body_frames(image), [])
        right, left = split_spread(image)
        settings = replace(pipeline.CONFIG, ocr=replace(pipeline.CONFIG.ocr,
            det_backend='ndlocr_deimv2', frame_isolate=True, rotate_det=False,
            remove_grid=False, strip_kunten=False))
        adapter = recognize.RapidOcrAdapter()
        raw_right = [(box(60, 100, 80, 300), '右葉正文', .9)]
        raw_left = [(box(60, 100, 80, 300), '左葉正文', .9)]
        with patch.object(pipeline, 'CONFIG', settings), patch.object(frame, 'CONFIG', settings), \
             patch.object(recognize, 'CONFIG', settings), \
             patch.object(recognize, 'get_adapter', return_value=(adapter, [])), \
             patch.object(frame, 'imread_unicode', return_value=image), \
             patch.object(adapter, 'infer_deim', side_effect=[raw_right, raw_left]) as deim, \
             patch.object(adapter, '_infer_with_backend') as rapid, \
             patch.object(pipeline, 'recognize', return_value=recognize.RecognizeResult()) as whole:
            result = pipeline._recognize_page('image', 'P', None)

        self.assertEqual(result.det_halves, {'R': 'ndlocr_deimv2', 'L': 'ndlocr_deimv2'})
        self.assertEqual([b.bbox for b in result.blocks],
                         [[right[0] + 60, 100, right[0] + 80, 300], [60, 100, 80, 300]])
        self.assertEqual(deim.call_count, 2)
        for call, (x0, x1) in zip(deim.call_args_list, (right, left)):
            np.testing.assert_array_equal(call.args[0], image[:, x0:x1])
        rapid.assert_not_called()
        whole.assert_not_called()

    def test_frame_isolation_tracks_actual_det_backend_per_half(self):
        raw = [(box(20, 10, 40, 90), '正文', .9)]
        settings = replace(frame.CONFIG, ocr=replace(frame.CONFIG.ocr,
            det_backend='ndlocr_deimv2', rotate_det=False, remove_grid=False, strip_kunten=False))
        cases = [([raw, raw], {'R': 'ndlocr_deimv2', 'L': 'ndlocr_deimv2'}),
                 ([raw, None], {'R': 'ndlocr_deimv2', 'L': 'rapidocr'}),
                 ([None, None], {'R': 'rapidocr', 'L': 'rapidocr'})]
        for deim_results, expected in cases:
            with self.subTest(expected=expected):
                class Adapter:
                    def __init__(self):
                        self.infer_deim = Mock(side_effect=deim_results)
                        self.infer_mock = Mock(return_value=raw)
                    def infer(self, crop):
                        return self.infer_mock(crop)
                adapter = Adapter()
                with patch.object(frame, 'CONFIG', settings), \
                     patch.object(frame, 'det_backend_name', return_value='ndlocr_deimv2'), \
                     patch.object(frame, 'imread_unicode', return_value=self.img), \
                     patch.object(frame, 'resolve_det_model', return_value=('deim', 'ndlocr-lite:fake.onnx', 'test')), \
                     patch.object(frame, '_resolve_rapid_det_model', return_value=('rapid', 'rapidocr', 'test')), \
                     patch.object(frame, 'resolve_rec_model', return_value=('rec', 'recognizer', 'test')):
                    result = recognize_with_frame_isolation('image', 'P', adapter.infer)
                self.assertIsNotNone(result)
                self.assertEqual(result.det_halves, expected)
                self.assertEqual(adapter.infer_deim.call_count, 2)
                # One additional infer call handles the top margin.
                self.assertEqual(adapter.infer_mock.call_count, 1 + sum(v == 'rapidocr' for v in expected.values()))
                notes = '\n'.join(result.notes)
                if expected['R'] == expected['L'] == 'ndlocr_deimv2':
                    self.assertIn('ndlocr-lite:', notes)
                elif expected['R'] == 'ndlocr_deimv2':
                    self.assertIn('ndlocr-lite:', notes)
                    self.assertIn('半叶=R', notes)
                    self.assertIn('半叶=L', notes)
                    self.assertIn('回退', notes)
                else:
                    self.assertIn('DEIMv2 回退 RapidOCR', notes)
                    self.assertNotIn('ndlocr-lite:', notes)

    def test_no_body_results_fall_back(self):
        with patch("ocr.frame.imread_unicode", return_value=self.img):
            self.assertIsNone(recognize_with_frame_isolation("image", "P", lambda crop: []))


if __name__ == "__main__":
    unittest.main()
