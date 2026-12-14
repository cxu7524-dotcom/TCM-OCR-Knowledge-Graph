from __future__ import annotations

import hashlib
import json
import math
import numbers
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .detector import Detector
from .schema import LayoutResult
from .stage8 import detect_stage8_geometry
from . import stages
from .geometry import build_geometry
from .validation import validate_layout


@dataclass
class LayoutConfig:
    model_path: str = str(Path(__file__).resolve().parents[2] / '模型权重' / 'deim-s-1024x1024-261124.onnx')
    confidence: float = 0.25
    iou: float = 0.5
    overlap: float = 0.85
    geometry_mode: str = 'deim'
    stage8_enabled: bool = True
    stage8_config: dict = field(default_factory=dict)
    segmentation_mode: str = 'off'


def create_detector(config=None):
    config = config if config is not None else LayoutConfig()
    if not isinstance(config, LayoutConfig):
        raise TypeError('config must be LayoutConfig or None')
    _validate_config(config)
    return Detector(config.model_path, config.confidence, config.iou, config.overlap)


def _json_native(value):
    if isinstance(value, np.ndarray):
        return _json_native(value.tolist())
    if isinstance(value, np.generic):
        return _json_native(value.item())
    if isinstance(value, dict):
        return {str(k): _json_native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_native(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _validate_config(config):
    if not isinstance(config.segmentation_mode, str) or config.segmentation_mode not in {'off', 'split', 'protect'}:
        raise ValueError('invalid segmentation_mode')
    if config.segmentation_mode != 'off' and config.geometry_mode != 'deim':
        raise ValueError('segmentation requires geometry_mode deim')
    if not isinstance(config.geometry_mode, str) or config.geometry_mode not in {'half', 'deskew', 'rules', 'scale', 'deim', 'off'}:
        raise ValueError('invalid geometry_mode')
    if type(config.stage8_enabled) is not bool:
        raise ValueError('stage8_enabled must be a bool')
    if not isinstance(config.model_path, (str, Path)) or not str(config.model_path).strip():
        raise ValueError('model_path must be a nonempty path')
    for name in ('confidence', 'iou', 'overlap'):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'{name} must be a finite number in [0, 1]')
    if not isinstance(config.stage8_config, dict):
        raise ValueError('stage8_config must be a dictionary')
    try:
        json.dumps(config.stage8_config, allow_nan=False)
        json.dumps(_json_native(asdict(config)), allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('config must be JSON serializable with finite numbers') from exc


def _check_detector(config, detector):
    if isinstance(detector, Detector):
        metadata = detector.metadata
        if (Path(metadata['model_path']).resolve() != Path(config.model_path).resolve() or
                any(getattr(detector, name) != getattr(config, name) or
                    metadata['thresholds'][name] != getattr(detector, name)
                    for name in ('confidence', 'iou', 'overlap'))):
            raise ValueError('detector model or thresholds do not match config')


def _memory():
    try:
        import psutil
        info = psutil.Process().memory_info()
        if hasattr(info, 'peak_wset'):
            return {'bytes': info.peak_wset, 'measure': 'process_peak_wset'}
        return {'bytes': info.rss, 'measure': 'process_rss_sample_at_end'}
    except (ImportError, OSError, AttributeError):
        return {'bytes': None, 'measure': 'unavailable'}


def analyze_layout(image, config=None, *, detector=None, page_id=None):
    config = config if config is not None else LayoutConfig()
    if not isinstance(config, LayoutConfig):
        raise TypeError('config must be LayoutConfig or None')
    _validate_config(config)
    if detector is not None:
        _check_detector(config, detector)
    if page_id is not None and (not isinstance(page_id, str) or not page_id.strip()):
        raise ValueError('page_id must be a nonempty string')
    start = time.perf_counter()
    read_start = start
    if isinstance(image, (str, Path)):
        data = Path(image).read_bytes()
        if not data:
            raise ValueError('image file is empty')
        digest = hashlib.sha256(data).hexdigest()
        pixels = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        hash_kind = 'file_bytes_sha256'
    elif isinstance(image, np.ndarray):
        pixels = image
        if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3 or not pixels.shape[0] or not pixels.shape[1]:
            raise ValueError('image must be a nonempty uint8 BGR array')
        pixels = np.ascontiguousarray(pixels)
        digest = hashlib.sha256(pixels.tobytes()).hexdigest()
        hash_kind = 'bgr_pixel_bytes_sha256'
    else:
        raise TypeError('image must be a path or uint8 BGR ndarray')
    if pixels is None or pixels.size == 0:
        raise ValueError('image could not be decoded')
    read_time = time.perf_counter() - read_start
    page_id = page_id if page_id is not None else digest
    h, w = pixels.shape[:2]
    enabled = config.segmentation_mode != 'off'
    result_config = asdict(config)
    if not enabled:
        result_config.pop('segmentation_mode')
    result = LayoutResult(page_id=page_id, image_sha256=digest, image_width=w, image_height=h,
                          engine_version='layout-v2/0.5.0' if enabled else 'layout-v2/0.4.0',
                          config=_json_native(result_config))
    timings = {'read_image': read_time, 'load_detector': 0.0, 'detect': 0.0,
               'stage8': 0.0, 'build_halves': 0.0, 'build_geometry': 0.0, 'stage8_candidates': 0.0,
               'segment_regions': 0.0, 'build_structure': 0.0, 'candidate_crop_index': 0.0,
               'validate_layout': 0.0}
    audit = {'image_hash_kind': hash_kind, 'detector_reused': detector is not None,
             'counts': {'image_read': int(isinstance(image, (str, Path))),
                        'image_decode': int(isinstance(image, (str, Path))),
                        'detector_load': 0, 'page_detect': 0, 'extra_detect': 0,
                        'stage8_geometry': 0, 'build_geometry': 0, 'deskew_applied': 0, 'ocr': 0, 'vlm': 0}, 'timings_s': timings}
    result.audit = audit
    errors = []
    detector_succeeded = False
    stage8_succeeded = False
    def run(name, fn):
        t = time.perf_counter()
        try:
            return fn()
        finally:
            timings[name] += time.perf_counter() - t

    try:
        if detector is None:
            audit['counts']['detector_load'] += 1
            detector = run('load_detector', lambda: create_detector(config))
        audit['detector_metadata'] = _json_native(getattr(detector, 'metadata', {}))
        audit['counts']['page_detect'] += 1
        result.detections = _json_native(run('detect', lambda: detector.detect(pixels, page_id)))
        detector_succeeded = True
    except Exception as exc:
        errors.append({'stage': 'detector', 'reason': type(exc).__name__, 'detail': str(exc)})
        result.issues.append('detector_failed')

    if config.stage8_enabled:
        try:
            audit['counts']['stage8_geometry'] += 1
            result.stage8 = _json_native(run('stage8', lambda: detect_stage8_geometry(pixels, page_id, config.stage8_config)))
            stage8_succeeded = result.stage8.get('status') == 'completed'
            if result.stage8.get('status') != 'completed' or result.stage8.get('errors'):
                result.issues.append('stage8_' + str(result.stage8.get('status', 'unknown')))
                errors.extend(_json_native(result.stage8.get('errors') or [{'stage': 'stage8', 'reason': 'incomplete'}]))
        except Exception as exc:
            result.stage8 = {'status': 'failed', 'errors': [{'stage': 'stage8', 'reason': type(exc).__name__, 'detail': str(exc)}]}
            errors.extend(result.stage8['errors'])
            result.issues.append('stage8_failed')
    else:
        result.stage8 = {'status': 'disabled', 'errors': []}
        result.issues.append('stage8_disabled')
    corrected_cache = {} if enabled else None
    geometry_succeeded = False
    if config.geometry_mode == 'off':
        try:
            result.halves = run('build_halves', lambda: stages.build_halves(page_id, w, h, result.stage8))
        except Exception as exc:
            errors.append({'stage': 'build_halves', 'reason': type(exc).__name__, 'detail': str(exc)})
            result.issues.append('build_halves_failed')
    else:
        try:
            audit['counts']['build_geometry'] += 1
            def make_geometry():
                args = (pixels, page_id, result.detections, result.stage8, config.geometry_mode)
                return build_geometry(*args, corrected_cache=corrected_cache) if enabled else build_geometry(*args)
            halves, columns, geometry = run('build_geometry', make_geometry)
            result.halves, result.geometry = halves, _json_native(geometry)
            audit['counts']['deskew_applied'] = sum(half.angle != 0 for half in halves)
            geometry_succeeded = True
        except Exception as exc:
            columns = []
            audit['counts']['deskew_applied'] = None  # Work before an exception is unknown.
            errors.append({'stage': 'build_geometry', 'reason': type(exc).__name__, 'detail': str(exc)})
            result.issues.append('build_geometry_failed')
    native_candidates = []
    if enabled:
        result.candidates = list(columns)
        if geometry_succeeded:
            try:
                def segment():
                    from .segmentation import segment_page
                    return segment_page(page_id, halves, columns, geometry, corrected_cache,
                                        protect=config.segmentation_mode == 'protect')
                segments, crop_index, diagnostics = run('segment_regions', segment)
                crop_index = _json_native(crop_index)
                diagnostics = _json_native(diagnostics)
                result.candidates.extend(segments)
                result.crop_index = crop_index
                result.geometry['segmentation'] = diagnostics
                audit['segment_regions_status'] = 'completed'
            except Exception as exc:
                errors.append({'stage': 'segment_regions', 'reason': type(exc).__name__, 'detail': str(exc)})
                result.issues.append('segment_regions_failed')
                audit['segment_regions_status'] = 'failed'
        else:
            audit['segment_regions_status'] = 'skipped_geometry_failed'
            result.issues.append('segment_regions_skipped_geometry_failed')
    else:
        try:
            result.candidates = run('stage8_candidates', lambda: stages.stage8_candidates(page_id, result.stage8))
        except Exception as exc:
            errors.append({'stage': 'stage8_candidates', 'reason': type(exc).__name__, 'detail': str(exc)})
            result.issues.append('stage8_candidates_failed')
        native_candidates = result.candidates[:]
        if config.geometry_mode != 'off':
            result.candidates.extend(columns)
        for name, fn in (
            ('segment_regions', lambda: stages.segment_regions()),
            ('build_structure', lambda: stages.build_structure()),
            ('candidate_crop_index', lambda: stages.candidate_crop_index(native_candidates)),
        ):
            try:
                value = run(name, fn)
                if name == 'candidate_crop_index':
                    result.crop_index = value
                else:
                    audit[name + '_status'] = value.get('status')
            except Exception as exc:
                errors.append({'stage': name, 'reason': type(exc).__name__, 'detail': str(exc)})
                result.issues.append(name + '_failed')
    if enabled:
        try:
            value = run('build_structure', lambda: stages.build_structure())
            audit['build_structure_status'] = value.get('status')
        except Exception as exc:
            errors.append({'stage': 'build_structure', 'reason': type(exc).__name__, 'detail': str(exc)})
            result.issues.append('build_structure_failed')
        result.issues.extend(['column_assignment_not_implemented', 'structure_not_implemented'])
    else:
        result.issues.extend(['column_assignment_not_implemented',
                              'segmentation_not_implemented', 'structure_not_implemented'])
    if config.geometry_mode == 'off':
        result.issues.append('deskew_not_implemented')
    elif config.geometry_mode == 'half':
        result.issues.append('deskew_disabled')
    audit['errors'] = errors
    if not (detector_succeeded or stage8_succeeded or native_candidates or
            (config.geometry_mode == 'off' and result.halves)):
        result.status = 'failed'
    run('validate_layout', lambda: validate_layout(result))
    audit['timings_s']['total'] = time.perf_counter() - start
    audit['memory'] = _memory()
    return result
