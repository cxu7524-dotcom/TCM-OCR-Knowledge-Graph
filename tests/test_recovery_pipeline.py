import sys
from dataclasses import replace
from types import SimpleNamespace

from app.schemas import Block, OCRResult
from ocr import layout, pipeline, vertical
from ocr.recognize import RecognizeResult


def _block(line_id, y, conf=0.95):
    return Block(page_id="sample", line_id=line_id, bbox=[10, y, 20, y + 20],
                 text=line_id, conf=conf)


def _configure_ocr(monkeypatch, **changes):
    config = pipeline.CONFIG
    monkeypatch.setattr(pipeline, "CONFIG", replace(config, ocr=replace(config.ocr, **changes)))


def _prepare(monkeypatch, rec, *, split=False):
    monkeypatch.setattr(pipeline, "_recognize_page", lambda *_: rec)
    monkeypatch.setattr(pipeline, "_write_review_queue", lambda *_: "queue")
    monkeypatch.setattr(vertical, "imread_unicode", lambda _: object())
    monkeypatch.setattr(pipeline, "_attach_dual_track", lambda *_: {})
    monkeypatch.setattr(pipeline, "_apply_vlm_review", lambda _p, b, _d, _det=None: (b, {}))
    _configure_ocr(monkeypatch, col_seg_jiazhu=False, deim_jiazhu_pair=False,
                   merge_jiazhu=False, deshowthrough=False,
                   cross_column_split=split, min_conf=0.5)

    def postprocess(blocks, pid, notes, is_demo, image_path):
        blocks, lay = layout.analyze_layout(blocks, page_id=pid, direction="vertical-rtl")
        return blocks, lay, []

    monkeypatch.setattr(pipeline, "_postprocess", postprocess)


def test_recovery_order_filter_persistence_and_segment_protection(monkeypatch):
    rec = RecognizeResult(blocks=[_block("a", 0), _block("low", 30, 0.1)],
                          detections=[{"id": "evidence"}], width=50, height=80,
                          model_loaded=True, is_demo=False)
    _prepare(monkeypatch, rec, split=True)
    _configure_ocr(monkeypatch, col_seg_jiazhu=True)
    calls = []

    def ruling(image, blocks, detections):
        calls.append(("ruling", [b.line_id for b in blocks], detections))
        blocks[0].text = "recovered"
        return blocks

    def segments(image, blocks, detections):
        calls.append(("segments", blocks[0].text, detections))
        blocks[0].segments = [{"text": blocks[0].text}]
        return blocks

    monkeypatch.setitem(sys.modules, "ocr.ruling_recovery", SimpleNamespace(recover_rulings=ruling))
    monkeypatch.setitem(sys.modules, "ocr.detection_recovery", SimpleNamespace(recover_segments=segments))
    import ocr.cross_column_split as splitter
    monkeypatch.setattr(splitter, "split_cross_column_blocks", lambda _i, b: ([], [{"adopted": True}]))

    result = pipeline.run_ocr("image", "sample")
    assert calls == [("ruling", ["a"], rec.detections), ("segments", "recovered", rec.detections)]
    assert result.blocks[0].segments[0]["text"] == "recovered"
    assert result.detections == rec.detections
    assert OCRResult.from_dict(result.to_dict()).detections == rec.detections
    assert any("保留已有分段" in note for note in result.notes)


def test_recovery_failure_isolated_and_next_stage_runs(monkeypatch):
    rec = RecognizeResult(blocks=[_block("a", 0)], detections=[{"id": 1}],
                          width=50, height=80, model_loaded=True, is_demo=False)
    _prepare(monkeypatch, rec)
    _configure_ocr(monkeypatch, col_seg_jiazhu=True)

    def failing(image, blocks, detections):
        blocks.clear()
        detections.clear()
        raise RuntimeError("failure")

    def segments(image, blocks, detections):
        assert len(blocks) == len(detections) == 1
        blocks[0].segments = [{"text": blocks[0].text}]
        return blocks

    monkeypatch.setitem(sys.modules, "ocr.ruling_recovery", SimpleNamespace(recover_rulings=failing))
    monkeypatch.setitem(sys.modules, "ocr.detection_recovery", SimpleNamespace(recover_segments=segments))
    result = pipeline.run_ocr("image", "sample")
    assert result.blocks[0].segments
    assert result.detections == [{"id": 1}]
    assert any("界行恢复" in note and "RuntimeError" in note for note in result.notes)


def test_layout_sync_after_fragment_merge_and_legacy_detections(monkeypatch):
    rec = SimpleNamespace(blocks=[_block("a", 0), _block("b", 21)], notes=[],
                          width=50, height=80, model_loaded=True, is_demo=False,
                          engine="test")
    _prepare(monkeypatch, rec)
    result = pipeline.run_ocr("image", "sample")
    assert len(result.blocks) == 1
    assert result.layout.cols[0]["block_count"] == 1
    assert result.layout.block_order == [result.blocks[0].block_ref]
    assert result.detections == []
    assert OCRResult.from_dict({}).detections == []


def test_recovery_disabled_with_detections(monkeypatch):
    rec = RecognizeResult(blocks=[_block("a", 0)], detections=[{"id": 1}],
                          width=50, height=80, model_loaded=True, is_demo=False)
    _prepare(monkeypatch, rec)
    def unexpected(*_args):
        raise AssertionError("recovery should be disabled")
    monkeypatch.setitem(sys.modules, "ocr.ruling_recovery", SimpleNamespace(recover_rulings=unexpected))
    monkeypatch.setitem(sys.modules, "ocr.detection_recovery", SimpleNamespace(recover_segments=unexpected))
    result = pipeline.run_ocr("image", "sample")
    assert not any("恢复" in note for note in result.notes)
    assert result.detections == rec.detections


def test_run_ocr_review_call_compatible_with_empty_and_present_detections(monkeypatch):
    rec = RecognizeResult(blocks=[_block("a", 0)], width=50, height=80,
                          model_loaded=True, is_demo=False)
    _prepare(monkeypatch, rec)
    calls = []

    def review(*args):
        calls.append(args)
        return args[1], {}

    monkeypatch.setattr(pipeline, "_apply_vlm_review", review)
    empty_result = pipeline.run_ocr("image", "sample")
    rec.detections = [{"id": "evidence"}]
    detected_result = pipeline.run_ocr("image", "sample")

    assert not empty_result.is_demo and not detected_result.is_demo
    assert len(calls[0]) == 3
    assert len(calls[1]) == 4 and calls[1][3] == rec.detections


def test_review_paths_forward_detections_and_preserve_explicit_columns(monkeypatch):
    from ocr import vlm_review
    detections = [
        {"status": "empty", "score": .8, "bbox": [1, 2, 5, 9]},
        {"status": "low", "score": .9, "bbox": [6, 2, 9, 9]},
        {"status": "kept", "score": .9, "bbox": [1, 2, 5, 9]},
        {"status": "empty", "score": .799, "bbox": [1, 2, 5, 9]},
        {"status": "low", "score": .9, "bbox": [1, 2, 1, 9]},
        {"status": "empty", "score": 1.01, "bbox": [1, 2, 5, 9]},
    ]
    seen = []
    monkeypatch.setattr(vertical, "imread_unicode", lambda _: object())
    monkeypatch.setattr(vlm_review, "run_vlm_review", lambda *args, **kw: (seen.append(kw['layout_cols']) or ("completed", [])))
    _configure_ocr(monkeypatch, vlm_review_enabled=True)
    pipeline._apply_vlm_review("image", [], {}, detections)
    result = OCRResult(detections=detections)
    pipeline.review_ocr_with_vlm(result, "image")
    explicit = []
    pipeline.review_ocr_with_vlm(result, "image", layout_cols=explicit)
    pipeline._apply_vlm_review("image", [], {}, [])
    pipeline._apply_vlm_review("image", [], {}, detections[3:4])
    pipeline.review_ocr_with_vlm(OCRResult(detections=detections[3:4]), "image")
    assert seen == [detections[:2], detections[:2], explicit, None, None, None]
    assert seen[2] is explicit
