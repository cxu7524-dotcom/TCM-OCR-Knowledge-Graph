"""Recognition consumer for the frozen vertical layout. No feedback to geometry."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path
import hashlib
import logging
import math
import threading

import cv2
import numpy as np

from app.config import CONFIG
from app.schemas import Block, LayoutResult, OCRResult, source_hash_of
from . import correct, normalize
from . import recognize as recognition
from .layout_v2 import LayoutConfig, analyze_layout, create_detector, reading_plan
from .layout_v2.crops import extract_crop


_LOCK = threading.Lock()
_cached = None
_LEAVES = {'main', 'right', 'left', 'single_right', 'single_left'}


def _detector(config):
    """Publish only a fully initialized detector. ORT sessions support concurrent run()."""
    global _cached
    path = Path(config.model_path).resolve()
    with _LOCK:
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        key = (path, digest, config.confidence, config.iou, config.overlap)
        if _cached is None or _cached[0] != key:
            detector = create_detector(config)
            if detector.metadata['sha256'] != digest:
                raise RuntimeError('DEIM changed while opening the model')
            _cached = key, detector
        return _cached[1]


def _require_model():
    path, name, _ = recognition.resolve_rec_model()
    if not path or 'pp-ocrv5' not in name.lower():
        raise RuntimeError('local PP-OCRv5 recognition model required')
    engine = recognition._engine()
    reader = recognition._text_recognizer(engine)
    if not getattr(reader.postprocess_op, 'character', None):
        raise RuntimeError('missing recognition character table')
    return name


class _InferenceErrors(logging.Handler):
    """recognize_crop reports exceptions via the module logger and returns an empty tuple."""
    def __init__(self):
        super().__init__(logging.WARNING)
        self.owner = threading.get_ident()
        self.messages = []

    def emit(self, record):
        if record.thread == self.owner and record.getMessage().startswith('Crop OCR failed'):
            self.messages.append(record.getMessage())


def _cuts(crop, kind):
    """Partition long main crops only on blank rows. Never force a cut."""
    height = crop.shape[0]
    cuts = [0]
    if kind == 'main' and height > 220:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ink = gray <= threshold
        ink[:, ink.mean(axis=0) > .86] = False
        blank = np.flatnonzero(~ink.any(axis=1))
        while height - cuts[-1] > 220:
            start = cuts[-1]
            candidates = blank[(blank > start + 100) & (blank < min(height - 64, start + 230))]
            if not len(candidates):
                break
            cuts.append(int(candidates[np.argmin(abs(candidates - start - 182))]))
    return cuts + [height]


def _read(crop, row):
    h, w = crop.shape[:2]
    rotate = row['kind'] == 'main' or h > 2 * w
    cuts = _cuts(crop, row['kind'])
    row.update(crop_sha256=hashlib.sha256(crop.tobytes()).hexdigest(),
               shape=[h, w], rotation_ccw=90 if rotate else 0, zoom=1, parts=[])
    logger = logging.getLogger(recognition.__name__)
    watch = _InferenceErrors()
    logger.addHandler(watch)
    try:
        for start, end in zip(cuts, cuts[1:]):
            piece = crop[start:end]
            if rotate:
                piece = np.rot90(piece)
            part = {'y': [start, end]}
            row['parts'].append(part)
            try:
                text, conf = recognition.recognize_crop(np.ascontiguousarray(piece), min_conf=0.0)
                if not math.isfinite(conf):
                    raise ValueError('nonfinite recognition score')
                part.update(text=text, conf=conf)
                if watch.messages:
                    raise RuntimeError(watch.messages[-1])
                if not text and (logger.disabled or not logger.isEnabledFor(logging.WARNING)):
                    part['empty_or_error'] = True
            except Exception as exc:
                part['error'] = str(exc)
                raise
    finally:
        logger.removeHandler(watch)
        watch.close()
    text = ''.join(p['text'] for p in row['parts'])
    confidence = sum(len(p['text']) * p['conf'] for p in row['parts']) / max(1, len(text))
    row.update(raw=text, conf=confidence)
    if any(p.get('empty_or_error') for p in row['parts']):
        return 'empty_or_error'
    if not text:
        return 'raw_empty'
    if any(not p['text'] for p in row['parts']):
        row['reasons'].append('empty_fragment')
    return 'accepted' if confidence >= CONFIG.ocr.min_conf else 'low_conf'


def _consume(page, pixels, result, queue):
    detail = result.layout.detail
    nodes = {r.region_id: r for r in page.regions}
    halves = {h.half_page_id: h for h in page.halves}
    entries = {e['region_id']: e for e in page.crop_index}
    columns = {}
    for r in page.regions:
        if r.region_type == 'column':
            col = dict(col_id=len(columns), region_id=r.region_id,
                       x_range=[r.bbox[0], r.bbox[2]], block_refs=[])
            result.layout.cols.append(col)
            columns[r.region_id] = col
    detail.update(layout_status=page.status, layout_version=page.engine_version,
                  issues=list(page.issues), reading_order=list(page.reading_order),
                  model=page.audit.get('m1'), threshold=CONFIG.ocr.min_conf,
                  groups=[r.to_dict() for r in page.regions if r.region_type == 'double'],
                  plan=[], structure=page.audit.get('structure', {}))
    low, accepted = [], {}
    for r, state in reading_plan(page):
        key = r.region_id
        row = dict(region_id=key, kind=r.region_type, order=r.reading_order,
                   parent_region_id=r.parent_region_id, group_id=r.group_id,
                   physical_column_id=r.physical_column_id, half_page_id=r.half_page_id,
                   reasons=list(r.pending_reasons), bbox=r.bbox, quad=r.quad,
                   entry=entries.get(key), state=state, status='skipped', block_ref=None)
        detail['plan'].append(row)
        if state not in ('ready', 'review') or r.region_type not in _LEAVES:
            continue
        try:
            entry = entries[key]
            if entry['region_type'] != r.region_type or entry['half_page_id'] != r.half_page_id:
                raise ValueError('mismatched crop entry')
            cut = extract_crop(pixels, halves[r.half_page_id], entry)
            row['status'] = _read(cut, row)
        except Exception as exc:
            row.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            continue
        if row['status'] not in ('low_conf', 'accepted'):
            continue
        anchor = nodes.get(r.parent_region_id)
        if anchor and anchor.region_type == 'double':
            anchor = nodes.get(anchor.parent_region_id)
        ref = accepted.get(anchor.region_id, '') if anchor and anchor.region_type == 'main' else ''
        column = columns.get(r.physical_column_id)
        line = 'v2-' + hashlib.sha256(key.encode()).hexdigest()[:24]
        block = Block(page_id=page.page_id, line_id=line, bbox=list(r.bbox),
                      text=row['raw'], conf=row['conf'], reading_order=r.reading_order,
                      col_id=column['col_id'] if column else -1,
                      parent_block_ref=ref, evidence_role=r.region_type,
                      evidence_engine=detail['recognizer'],
                      evidence_status='review' if row['reasons'] or state=='review' else 'ready',
                      source_hash=source_hash_of(page.image_sha256, key, row['crop_sha256'], row['raw']))
        if row['status'] == 'low_conf':
            low.append(block)
            continue
        accepted[key] = row['block_ref'] = block.block_ref
        result.blocks.append(block)
        if column:
            column['block_refs'].append(block.block_ref)
    if low:
        result.notes.append(f'低置信复核 {len(low)} 块，队列 {queue(page.page_id, result.image_path, low)}')
    if CONFIG.ocr.correct_enabled and result.blocks:
        result.blocks, corrections = correct.correct_blocks(result.blocks)
        detail['corrections'] = corrections
        if corrections:
            correct.write_trace(corrections)
    if CONFIG.ocr.normalize_enabled:
        result.blocks = normalize.normalize_blocks(result.blocks)
    else:
        for block in result.blocks:
            block.text_norm = block.text
    result.layout.block_order = [b.block_ref for b in result.blocks]
    counts = Counter(x['status'] for x in detail['plan'])
    detail.update(counts=dict(counts), states=dict(Counter(x['state'] for x in detail['plan'])))
    result.notes.append(f"Layout V2 消费 {dict(counts)}，计划状态 {detail['states']}")
    n = sum(counts[k] for k in ('accepted', 'low_conf', 'raw_empty'))
    if not n:
        return 'inference_failed' if counts['failed'] or counts['empty_or_error'] else 'no_consumable_leaf'
    if counts['failed'] or counts['empty_or_error'] or page.status == 'partial' or counts['skipped']:
        return 'partial'
    return 'completed'


def consume_page(image_path, pid, config, queue, reasons):
    """Explicit V2 failures never become demo text or a second engine's output."""
    config = config or LayoutConfig(segmentation_mode='m1_onnx')
    if config.segmentation_mode != 'm1_onnx':
        raise ValueError('V2 consumption requires m1_onnx')
    path = str(image_path)
    layout = LayoutResult(page_id=pid, engine='layout-v2', is_demo=False, detail={'plan': []})
    result = OCRResult(page_id=pid, image_path=path, layout=layout, is_demo=False,
                       engine='rapidocr', notes=list(reasons),
                       source_hash=source_hash_of('ocr', pid, path, 'layout-v2'),
                       created_at=datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    stage = 'detector_load_failed'
    try:
        detector = _detector(config)
        stage = 'layout_failed'
        page = analyze_layout(path, config, detector=detector, page_id=pid)
        result.width, result.height = page.image_width, page.image_height
        layout.detail.update(issues=page.issues, errors=page.audit.get('errors', []))
        if page.audit.get('errors') or page.status == 'failed' or any(
                'failed' in issue for issue in page.issues):
            raise RuntimeError(f'upstream issues {page.issues}')
        if not page.regions:
            stage = 'no_regions'
            raise RuntimeError('no regions')
        stage = 'recognizer_load_failed'
        layout.detail['recognizer'] = _require_model()
        result.model_loaded = True
        stage = 'image_failed'
        blob = Path(path).read_bytes()
        if hashlib.sha256(blob).hexdigest() != page.image_sha256:
            raise ValueError('source changed during analysis')
        pixels = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        if pixels is None:
            raise ValueError('image decode failed')
        stage = 'consumption_failed'
        status = _consume(page, pixels, result, queue)
        layout.detail['status'] = status
        layout.note = 'Layout V2 ' + status
    except Exception as exc:
        if stage == 'layout_failed' and isinstance(exc, (FileNotFoundError, PermissionError)):
            stage = 'layout_model_or_source_unavailable'
        layout.detail.update(status=stage, error=f'{type(exc).__name__}: {exc}')
        result.notes.append(f'Layout V2 {stage}: {exc}')
        layout.note = 'Layout V2 ' + stage
    return result
