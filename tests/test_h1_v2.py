"""Offline contract and routing tests. No detector, model, database or live uploads."""

import asyncio
from dataclasses import replace
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image

from app.schemas import OCRResult
from ocr import pipeline
from ocr.h1_v2 import page, runtime
from ocr.h1_v2.contract import assemble
from ocr.h1_v2.worker import stop_reason
from ocr.routing import H1_MODEL, configured_engine


def region(i, state="verified", kind="body"):
    return dict(
        index=i,
        reading_order=i,
        region_type=kind,
        evidence_state=state,
        decision_reason="synthetic",
        recognition_scheduled=state == "verified" if kind == "top_margin" else state != "blank",
        region_id=str(i),
        file_sha=str(i),
        source_bbox=[0, 0, 55, 103],
        half_id=str(i),
        frame=None,
        original_quad=[],
        forward_transform=[],
        inverse_transform=[],
    )


def answer(i, text, **kwargs):
    data = dict(
        text=text,
        raw=text,
        status="ok",
        stop="eos",
        empty=not text.strip(),
        cap=False,
        repeat=False,
        sha=str(i),
    )
    return {**data, **kwargs}


def snapshot(regions, outputs):
    return assemble("example.png", "demo-id", "sha", 100, 100, regions, outputs)


class H1Tests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        for key in ("TCM_OCR_LAYOUT_ENGINE", "TCM_OCR_BACKEND"):
            os.environ.pop(key, None)
        self.enterContext(patch.object(page, "_detector", side_effect=AssertionError("model")))
        self.enterContext(
            patch.object(page.worker, "recognize", side_effect=AssertionError("model"))
        )

    def test_default_and_explicit_routes(self):
        with (
            patch.object(page, "consume_page", return_value="H1") as h1,
            patch.object(pipeline, "_legacy_ocr", return_value="old") as legacy,
        ):
            self.assertEqual(configured_engine(), "h1_v2")
            self.assertEqual(pipeline.run_ocr("scan.png", "a"), "H1")
            h1.assert_called_once_with("scan.png", "a")
            self.assertEqual(pipeline.run_ocr("scan.png", "a", "stub"), "old")
            self.assertEqual(pipeline.run_ocr("scan.png", "a", "rapidocr"), "old")
            os.environ["TCM_OCR_LAYOUT_ENGINE"] = "legacy"
            self.assertEqual(pipeline.run_ocr("scan.png", "a"), "old")
            self.assertEqual(legacy.call_count, 3)
            os.environ["TCM_OCR_LAYOUT_ENGINE"] = "v2"
            self.assertEqual(configured_engine(), "v2")
            os.environ["TCM_OCR_LAYOUT_ENGINE"] = "bad"
            with self.assertRaises(ValueError):
                pipeline.run_ocr("scan.png")

    def test_body_and_margin_ownership(self):
        regions = [
            region(3, "pending", "top_margin"),
            region(0),
            region(1),
            region(2, "verified", "top_margin"),
        ]
        results = {
            0: answer(0, "黄芩\n六\n分"),
            1: answer(1, "川芎"),
            2: answer(2, "題"),
        }
        result = snapshot(regions, results)
        self.assertFalse(result.validate())
        detail = result.layout.detail
        self.assertEqual(detail["body_segments"], ["黄芩\n六\n分\n川芎"])
        self.assertEqual(detail["body_barriers"], [])
        self.assertEqual([b.text_original for b in result.blocks], ["黄芩\n六\n分", "川芎"])
        self.assertEqual(result.blocks[0].bbox, [0, 0, 55, 100])
        self.assertEqual(detail["top_margin_verified"], "題")
        self.assertEqual(detail["top_margin_pending"], "")
        self.assertEqual(detail["review_queue"], [])
        self.assertEqual(detail["raw_regions"][3]["status"], "skipped")
        self.assertIsNone(detail["raw_regions"][3]["parsed_text"])
        self.assertFalse(detail["review_required"])
        self.assertNotIn("天头待审", result.notes[0])
        saved = json.loads(json.dumps(result.to_dict()))
        self.assertEqual(OCRResult.from_dict(saved).to_dict(), saved)

    def test_no_margin_review_for_incomplete_or_punctuation(self):
        for output in (answer(2, "。"), answer(2, "此", status="partial"), answer(2, "")):
            detail = snapshot([region(2, "verified", "top_margin")], {2: output}).layout.detail
            self.assertFalse(detail["top_margin_verified"])
            self.assertFalse(detail["review_queue"])
            self.assertFalse(detail["raw_regions"][0]["review_required"])
        pending = region(2, "pending", "top_margin")
        pending["recognition_scheduled"] = True
        with self.assertRaises(runtime.H1Error):
            snapshot([pending], {2: answer(2, "误")})

    def test_pending_full_half_and_partial_results(self):
        for bad in (
            dict(stop="timeout"),
            dict(status="partial"),
            dict(cap=True),
            dict(empty=True),
            dict(repeat=True),
        ):
            result = snapshot(
                [
                    region(0),
                    region(1, "pending", "full_fallback"),
                    region(2, "blank", "top_margin"),
                ],
                {0: answer(0, "片段", **bad), 1: answer(1, "待核")},
            )
            self.assertFalse(result.blocks)
            self.assertEqual(result.layout.detail["body_barriers"], [0, 1])
            self.assertEqual(result.layout.detail["blank_regions"], [2])
            self.assertEqual(result.layout.detail["body_pending"], "片段\n待核")

    def test_invalid_or_missing_response_never_falls_back(self):
        for outputs in ({}, {0: answer(0, "字", sha="other")}, {0: answer(0, "", status="error")}):
            with self.assertRaises(runtime.H1Error):
                snapshot([region(0)], outputs)
        with (
            patch.object(page, "consume_page", side_effect=runtime.H1Error("失败")),
            patch.object(pipeline, "_legacy_ocr") as legacy,
        ):
            with self.assertRaises(runtime.H1Error):
                pipeline.run_ocr("scan.png", "a")
            legacy.assert_not_called()

    def test_flat_paper_and_unreliable_frame(self):
        image = Image.new("RGB", (200, 300), "white")
        unit = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        leaf = dict(
            size=[200, 300],
            side="right",
            frame=[10, 70, 190, 270],
            frame_evidence=dict(frame="rules"),
            boxes=0,
            rules=4,
            count_columns=0,
            columns=[],
            half=dict(half_page_id="r", forward=unit, inverse=unit),
        )
        parts, pictures = page.prepare([(leaf, image)])
        self.assertEqual([r["evidence_state"] for r in parts], ["blank", "blank"])
        self.assertFalse(pictures)
        leaf["frame"] = None
        parts, pictures = page.prepare([(leaf, image)])
        self.assertEqual(parts[0]["region_type"], "full_fallback")
        self.assertEqual(parts[0]["evidence_state"], "pending")
        self.assertEqual(Image.open(BytesIO(pictures[0])).size, (330, 330))

    def test_parallel_frames_and_stage8_merge_once(self):
        import numpy as np
        from ocr.layout_v2 import engine
        data = np.full((300, 400, 3), 220, np.uint8)
        detector = Mock(metadata={})
        detector.detect.return_value = []
        leaves = [{"side": "single", "bbox": [0, 0, 400, 300], "frame": None,
                   "evidence": {"frame": "blank"}}]
        detection = {"status": "completed", "errors": [], "records": []}
        with patch.object(engine.frames, "locate_frames", return_value=leaves) as locate, \
             patch.object(engine, "detect_stage8_geometry", return_value=detection) as detect:
            layout = engine.analyze_layout(data, detector=detector, page_id="t",
                                           work_max_edge=160, parallel_frames=True)
        self.assertFalse(layout.audit["errors"])
        locate.assert_called_once()
        self.assertIs(locate.call_args.args[0], data)
        self.assertEqual(detect.call_args.args[0].shape, (120, 160, 3))
        self.assertEqual(layout.audit["work_size"], [160, 120])
        self.assertEqual(layout.halves[0].bbox, [0, 0, 400, 300])

    def test_guards(self):
        # 8E also catches a single glyph via the repeated two-character group.
        self.assertIsNone(stop_reason("方" * 31, 179, 8191))
        self.assertEqual(stop_reason("方" * 32, 0, 32), "repeat")
        self.assertEqual(stop_reason("方 " * 64, 0, 64), "repeat")
        self.assertEqual(stop_reason("一錢" * 16, 0, 32), "repeat")
        self.assertEqual(stop_reason("字", 180, 1), "timeout")
        self.assertEqual(stop_reason("字", 0, 8192), "length")

    def test_safety_checks_incomplete_last_interval(self):
        from contextlib import nullcontext
        import sys
        import numpy as np
        from ocr.h1_v2 import worker

        class Tokens(np.ndarray):
            device = "test"

            def to(self, *_):
                return self

        def generate(input_ids, stopping_criteria, **kwargs):
            # 第九步才到 EOS。末段也必须执行重复检测，即使上一轮八步检查正常。
            for n in range(1, 10):
                result = np.array([[1] + [2] * n]).view(Tokens)
                self.assertFalse(stopping_criteria[0](result, None)[0])
            return result

        def decode(ids):
            return "", "字" * (32 if len(ids) == 9 else len(ids))

        def prepare(_):
            return {"input_ids": np.array([[1]]).view(Tokens)}

        fake = SimpleNamespace(generate=generate)
        decoder = Mock(side_effect=decode)
        libs = dict(torch=SimpleNamespace(inference_mode=nullcontext, bool=bool,
                                         full=lambda shape, v, **kw: np.full(shape, v)),
                    transformers=SimpleNamespace(StoppingCriteria=object, StoppingCriteriaList=list))
        with patch.dict(sys.modules, libs), patch.object(
            worker, "_load_model", return_value=(fake, prepare, decoder, [2])
        ):
            result = worker.load(None, None)(b"image")
        self.assertEqual(decoder.call_count, 2)
        self.assertTrue(result["repeat"])
        self.assertEqual(result["stop"], "repeat")
        self.assertEqual(result["status"], "partial")

    def test_workbench_upload_uses_new_route(self):
        from app import main

        image = BytesIO()
        Image.new("RGB", (90, 120), "white").save(image, "PNG")
        upload = SimpleNamespace(filename="test.png", read=AsyncMock(return_value=image.getvalue()))
        result = snapshot([region(0)], {0: answer(0, "原文")})
        with TemporaryDirectory() as folder:
            config = replace(
                main.CONFIG, paths=replace(main.CONFIG.paths, uploads_dir=Path(folder))
            )
            with (
                patch.object(main, "CONFIG", config),
                patch.object(main, "check_h1_files"),
                patch.object(main, "get_adapter", side_effect=AssertionError("legacy")),
                patch.object(page, "consume_page", return_value=result) as h1,
                patch.object(
                    main, "_save_and_maybe_extract", new=AsyncMock(return_value={})
                ) as save,
            ):
                asyncio.run(
                    main.upload_page(file=upload, demo="0", page_id="demo-id", auto_extract="0")
                )
                h1.assert_called_once()
                self.assertEqual(save.await_args.args[0].blocks[0].text, "原文")
                self.assertIn(H1_MODEL, result.notes[-1])
                self.assertIn(H1_MODEL, main._flags_for(result)["badge"])
                self.assertNotEqual(
                    main._ocr_model(OCRResult(engine="rapidocr", is_demo=False)), H1_MODEL
                )

    def test_workbench_error_and_existing_page_protection(self):
        from app import main

        with patch.object(main, "check_h1_files", side_effect=runtime.H1Error("missing")):
            with self.assertRaises(main.HTTPException) as caught:
                main._check_ocr_adapter()
            self.assertEqual(caught.exception.status_code, 503)
        result = snapshot([region(0, "pending")], {0: answer(0, "待審")})
        store = Mock()
        store.BookValidationError = main.store.BookValidationError
        store.issue_page_rerun.return_value = {"is_demo": False, "image_path": "test.png"}
        with (
            patch.object(main, "store", store),
            patch.object(main, "check_h1_files"),
            patch.object(main, "_page_image_path", return_value=Path("test.png")),
            patch.object(page, "consume_page", return_value=result),
            patch.object(main, "_save_ocr_only") as save,
        ):
            with self.assertRaises(main.HTTPException) as caught:
                asyncio.run(main.rerun_page("demo-id"))
            self.assertEqual(caught.exception.status_code, 422)
            save.assert_not_called()

    def test_imported_pdf_and_zip_use_identical_routing(self):
        from app import main

        image = BytesIO()
        Image.new("RGB", (90, 120), "white").save(image, "PNG")
        for source in ("pdf", "zip"):
            with self.subTest(source=source), TemporaryDirectory() as folder:
                result = snapshot([region(0)], {0: answer(0, "主文")})
                job = Mock(
                    source_kind=source,
                    storage_path="test",
                    dpi=150,
                    auto_extract=False,
                    filename="book",
                    status="running",
                    pending_count=1,
                )
                item = Mock(
                    page_id="",
                    item_index=0,
                    item_id="x",
                    source_page_no=1,
                    source_label="1",
                    member_name="p.png",
                )
                store = Mock(BookValidationError=main.store.BookValidationError)
                store.claim_next_import_item.return_value = dict(
                    job=job, item=item, done=False, already_succeeded=False
                )
                store.finish_import_item.return_value = dict(job=job, item=item)
                store.get_page_metadata.return_value = {"page_no": 1}
                store.next_page_no.return_value = 1
                store.image_is_referenced.return_value = True
                reader = "render_pdf_page" if source == "pdf" else "extract_zip_image"
                with (
                    patch.object(main, "store", store),
                    patch.object(main, "check_h1_files"),
                    patch.object(main, "_import_receipt_page", return_value=""),
                    patch.object(main, "_book_uploads_dir", return_value=Path(folder)),
                    patch.object(main.book_import, reader, return_value=(image.getvalue(), ".png")),
                    patch.object(
                        main, "_save_ocr_only", return_value={"page_id": "demo-id"}
                    ) as save,
                    patch.object(main, "get_ocr", return_value={}),
                    patch.object(main, "_refresh_books"),
                    patch.object(main, "_knowledge"),
                    patch.object(main, "_book_summary"),
                    patch.object(page, "consume_page", return_value=result) as h1,
                ):
                    data = asyncio.run(main._process_import_step("book", "job"))
                    self.assertTrue(data["ok"], data.get("error"))
                    h1.assert_called_once()
                    self.assertEqual(save.call_args.args[0].engine, "h1_v2")
                    self.assertIn(H1_MODEL, result.notes[-1])

    def test_local_worker_protocol_without_child_or_gpu(self):
        from queue import Queue

        runner = runtime.LocalWorker()
        self.addCleanup(runner.close)
        fake = Mock()
        fake.poll.return_value = None
        fake.stdin = StringIO()
        runner.root, runner.proc, runner.replies = "test", fake, Queue()
        runner.replies.put(json.dumps(answer(0, "試")))
        runner.replies.put(json.dumps({"error": "synthetic failure"}))
        with (
            patch.object(runtime, "check_files", return_value="test"),
            patch.object(runner, "_start", side_effect=AssertionError("child")),
        ):
            self.assertEqual(runner.recognize({0: b"abc"})[0]["text"], "試")
            self.assertEqual(fake.stdin.getvalue(), "YWJj\n")
            with self.assertRaises(runtime.H1Error):
                runner.recognize({1: b"next"})
            self.assertIsNone(runner.proc)
            fake.terminate.assert_called_once()

    def test_worker_reuses_model_and_handles_unicode(self):
        from ocr.h1_v2 import worker

        stream = StringIO()
        with patch.object(worker, "load", return_value=lambda b: answer(0, b.hex() + "𦜉")) as load:
            worker.serve(StringIO("YWJj\nZA==\n"), stream, "root", "packages")
            load.assert_called_once()
            self.assertEqual(
                [json.loads(s)["text"] for s in stream.getvalue().splitlines()],
                ["616263𦜉", "64𦜉"],
            )

    def test_health_and_meta_describe_default_without_recognizing(self):
        from app import main

        with (
            patch.object(main, "store"),
            patch.object(main, "check_h1_files"),
            patch.object(main, "vlm_connection_status"),
            patch.object(main, "dictionary_stats"),
            patch.object(main.book_import, "pdf_backend_status", return_value={}),
            patch.object(main, "load_demo_questions"),
            patch.dict(main._STATE, ocr=None),
        ):
            h = main.health()
            self.assertEqual(h["config"]["ocr_backend"], "h1_v2")
            self.assertEqual(h["modules"]["ocr"]["rec_model_name"], H1_MODEL)
            self.assertFalse(h["modules"]["ocr"]["model_loaded"])
            self.assertEqual(main.meta()["rec_model_name"], H1_MODEL)
            os.environ["TCM_OCR_LAYOUT_ENGINE"] = "legacy"
            self.assertNotEqual(main.health()["modules"]["ocr"]["rec_model_name"], H1_MODEL)

    def test_snapshot_survives_database_roundtrip(self):
        from app import main, store

        with TemporaryDirectory() as folder:
            root = Path(folder)
            paths = replace(
                store.PATHS,
                root=root,
                data_dir=root,
                store_dir=root,
                samples_dir=root,
                imports_dir=root,
                reports_dir=root,
                uploads_dir=root,
                annotation_dir=root,
                demo_dir=root,
                web_dir=root,
                eval_dir=root,
                db_path=root / "isolated.sqlite3",
            )
            with (
                patch.object(store, "PATHS", paths),
                patch.object(main, "_vlm_review_items_payload"),
                patch.object(main.book_generation, "page_view", return_value={}),
            ):
                result = snapshot(
                    [region(0, "pending"), region(1), region(2, "pending", "top_margin")],
                    {0: answer(0, "疑"), 1: answer(1, "藥\n一錢")},
                )
                result.image_path = str(root / "image.png")
                store.save_ocr_page(result)
                payload = main.get_ocr(result.page_id)
                self.assertEqual(payload["rec_model"], H1_MODEL)
                self.assertEqual([b["text"] for b in payload["blocks"]], ["藥\n一錢"])
                self.assertEqual(payload["page"]["layout"]["detail"]["body_barriers"], [0])
                self.assertEqual(payload["page"]["layout"]["detail"]["top_margin_pending"], "")
                self.assertEqual(payload["page"]["layout"]["detail"]["review_queue"], [0])


if __name__ == "__main__":
    unittest.main()
