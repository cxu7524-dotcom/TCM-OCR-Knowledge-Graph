from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .engine import LayoutConfig, analyze_layout, create_detector
from . import crops
from .schema import HalfPage


KINDS = {'column', 'main', 'double', 'single_right', 'single_left', 'single_unknown'}


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON field: {key}')
        result[key] = value
    return result


def _manifest(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=_pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f'invalid number: {x}')))
    if not isinstance(data, dict) or set(data) != {'pages'} or not isinstance(data['pages'], list) or not data['pages']:
        raise ValueError('manifest must contain only a nonempty pages array')
    seen = set()
    for page in data['pages']:
        if not isinstance(page, dict) or set(page) != {'page_id', 'image_path', 'image_sha256'}:
            raise ValueError('invalid manifest page fields')
        if any(not isinstance(page[k], str) or not page[k].strip() for k in page):
            raise ValueError('manifest values must be nonempty strings')
        if page['page_id'] in seen:
            raise ValueError('duplicate page_id')
        seen.add(page['page_id'])
        if not re.fullmatch(r'[0-9a-fA-F]{64}', page['image_sha256']):
            raise ValueError('invalid image_sha256')
    return data['pages']


def _write(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def _layer(items):
    by_id = {r['region_id']: r for r in items}
    output = []
    for region in items:
        if region['region_type'] not in KINDS:
            continue
        item = {k: region[k] for k in ('region_id', 'region_type', 'bbox', 'parent_region_id',
                'reading_order', 'status', 'pending_reasons') if region.get(k) is not None}
        if region.get('quad') is not None:
            item['polygon'] = region['quad']
        if region['region_type'] == 'column' and region.get('quad') is not None:
            item['half_page_id'] = region.get('half_page_id')
        stage8_id = region.get('evidence', {}).get('stage8_id')
        if stage8_id is not None:
            item['stage8_id'] = stage8_id
        if region['region_type'] == 'double':
            for side in ('right', 'left'):
                child = by_id.get(region.get(side + '_id'))
                if child is not None:
                    item[side + '_bbox'] = child['bbox']
                    if child.get('crop_bbox') is not None:
                        item[side + '_crop_bbox'] = child['crop_bbox']
                    if child.get('quad') is not None:
                        item[side + '_polygon'] = child['quad']
                    if child.get('evidence', {}).get('crop_quad') is not None:
                        item[side + '_crop_polygon'] = child['evidence']['crop_quad']
        output.append(item)
    return output


def _visualizations(path, result, overlay_out, detector_out, segmentation_mode='off'):
    original = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if original is None:
        raise ValueError('visualization image could not be decoded')

    colors = {'half': (255, 255, 0), 'main': (0, 200, 255),
              'double': (255, 0, 255), 'right': (0, 0, 255),
              'left': (255, 0, 0), 'single_right': (0, 0, 255),
              'single_left': (255, 0, 0), 'single_unknown': (180, 180, 180),
              'column': (255, 180, 0)}

    def render(items, title, out):
        # An added margin holds every label, including coincident boxes.
        height, width = original.shape[:2]
        canvas = np.full((max(height, 45 + 18 * len(items)), width + 420, 3), 255, dtype=np.uint8)
        canvas[:height, :width] = original.copy()
        cv2.putText(canvas, title, (width + 8, 18), cv2.FONT_HERSHEY_SIMPLEX,
                    .45, (0, 0, 0), 1, cv2.LINE_AA)
        for i, (bbox, color, label) in enumerate(items, 1):
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            x0, y0, x1, y1 = (int(round(float(v))) for v in bbox)
            cv2.rectangle(canvas[:height, :width], (x0, y0),
                          (max(x0, x1 - 1), max(y0, y1 - 1)), color, 2)
            y = 37 + 18 * (i - 1)
            cv2.rectangle(canvas, (width + 8, y - 9), (width + 18, y + 1), color, -1)
            text = f'{i} {label} [{x0},{y0},{x1},{y1}]'
            cv2.putText(canvas, text, (width + 23, y), cv2.FONT_HERSHEY_SIMPLEX,
                        .38, (0, 0, 0), 1, cv2.LINE_AA)
        ok, encoded = cv2.imencode('.png', canvas)
        if not ok:
            raise ValueError('visualization encoding failed')
        with out.open('xb') as f:
            f.write(encoded.tobytes())

    overlay = [(half.get('bbox'), colors['half'], 'half')
               for half in result.get('halves', [])]
    records = result.get('regions' if segmentation_mode == 'm1_onnx' else 'candidates', [])
    for region in records:
        kind = region.get('region_type', '?')
        status = region.get('status', '')
        label = kind + (' PENDING (not final)' if status == 'pending' else '')
        overlay.append((region.get('bbox'), colors.get(kind, (180, 180, 180)), label))
    title = 'Stage8 candidates / halves' if segmentation_mode == 'off' else 'Segmentation candidates / halves'
    render(overlay, 'M1 regions / halves' if segmentation_mode == 'm1_onnx' else title, overlay_out)
    detections = [(det.get('bbox'), (0, 180, 0),
                   str(det.get('class_name') or ('raw ' + str(det.get('raw_index', '?')))))
                  for det in result.get('detections', []) if det.get('status') == 'kept']
    render(detections, 'Detector: kept', detector_out)
    if segmentation_mode != 'off':
        halves = {half['half_page_id']: HalfPage.from_dict(half) for half in result.get('halves', [])}
        candidates = {region['region_id']: region for region in records}
        entries = result.get('crop_index', [])
        seen = set()
        def crop_name(key):
            # M1 IDs contain # and may include a page path. Never use them as paths.
            return hashlib.sha256(key.encode()).hexdigest() if segmentation_mode == 'm1_onnx' else key
        for entry in entries:
            region_id = entry.get('region_id')
            if not isinstance(region_id, str) or not region_id:
                raise ValueError('invalid crop region_id')
            filename = crop_name(region_id)
            if (not re.fullmatch(r'[A-Za-z0-9_-]+', filename)
                    or region_id.upper() in {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}
                    or region_id.casefold() in seen):
                raise ValueError('invalid or duplicate crop region_id')
            seen.add(region_id.casefold())
            region = candidates.get(region_id)
            if (region is None or region.get('half_page_id') != entry.get('half_page_id')
                    or region.get('region_type') != entry.get('region_type')
                    or region.get('transform_id') != entry.get('transform_id')):
                raise ValueError('crop candidate reference mismatch')
        if entries:
            crop_dir = overlay_out.parent / 'crops'
            crop_dir.mkdir(exist_ok=True)
            for entry in entries:
                half = halves.get(entry['half_page_id'])
                crop = crops.extract_crop(original, half, entry)
                ok, encoded = cv2.imencode('.png', crop)
                if not ok:
                    raise ValueError('crop encoding failed')
                with (crop_dir / (crop_name(entry['region_id']) + '.png')).open('xb') as f:
                    f.write(encoded.tobytes())


def main(argv=None):
    parser = argparse.ArgumentParser(description='Layout V2 inference and evaluation export')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image')
    source.add_argument('--manifest')
    parser.add_argument('--page-id')
    parser.add_argument('--out', required=True)
    parser.add_argument('--model')
    parser.add_argument('--geometry-mode', choices=('half', 'deskew', 'rules', 'scale', 'deim', 'off'), default='deim')
    parser.add_argument('--segmentation-mode', choices=('off', 'split', 'protect', 'm1_onnx'), default='off')
    parser.add_argument('--m1-model', help='Override frozen M1 ONNX path in m1_onnx mode')
    args = parser.parse_args(argv)
    if args.m1_model and args.segmentation_mode != 'm1_onnx':
        parser.error('--m1-model requires m1_onnx')
    if args.manifest and args.page_id is not None:
        parser.error('--page-id requires --image')
    if args.page_id is not None and not args.page_id.strip():
        parser.error('--page-id must be nonempty')
    if args.segmentation_mode != 'off' and args.geometry_mode != 'deim':
        parser.error('--segmentation-mode requires --geometry-mode deim')
    try:
        pages = _manifest(args.manifest) if args.manifest else [{'page_id': args.page_id, 'image_path': args.image}]
        out = Path(args.out)
        out.mkdir(parents=False, exist_ok=False)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f'input error: {exc}', file=sys.stderr)
        return 1
    config = LayoutConfig(geometry_mode=args.geometry_mode, **({'model_path': args.model} if args.model else {}),
                          **({'segmentation_mode': args.segmentation_mode} if args.segmentation_mode != 'off' else {}))
    if args.m1_model:
        config.m1_model_path = args.m1_model
    else:
        del args.m1_model
    summary = {'arguments': vars(args), 'model': {'path': config.model_path, 'load_count': 0, 'load_time_s': 0.0},
               'visualization_image_reads': 0, 'pages': []}
    predictions = {'pages': []}
    failed = False
    start = time.perf_counter()
    try:
        summary['model']['load_count'] += 1
        detector = create_detector(config)
    except Exception as exc:
        detector = None
        failed = True
        summary['model']['error'] = {'reason': type(exc).__name__, 'detail': str(exc)}
    finally:
        summary['model']['load_time_s'] = time.perf_counter() - start
    if detector is None:
        summary['pages'] = [{'index': i, 'page_id': page['page_id'], 'image_path': page['image_path'],
                             'status': 'failed', 'failure': {'reason': 'detector_load_failed',
                             'detail': summary['model']['error']}} for i, page in enumerate(pages, 1)]
    if detector is not None:
        for index, page in enumerate(pages, 1):
            entry = {'index': index, 'page_id': page['page_id'], 'image_path': page['image_path']}
            summary['pages'].append(entry)
            try:
                directory = out / f'{index:04d}'
                directory.mkdir()
                result = analyze_layout(page['image_path'], config, detector=detector, page_id=page['page_id'])
                native = result.to_dict()
                entry['page_id'] = native['page_id']
                entry['audit'] = native['audit']
                entry['status'] = native['status']
                _write(directory / 'layout.json', native)
                _write(directory / 'crops.json', native['crop_index'])
                if page.get('image_sha256') and native['image_sha256'].lower() != page['image_sha256'].lower():
                    raise ValueError('image_sha256 mismatch')
                summary['visualization_image_reads'] += 1
                _visualizations(Path(page['image_path']), native, directory / 'overlay.png', directory / 'detector.png', args.segmentation_mode)
                predictions['pages'].append({k: native[k] for k in ('page_id', 'image_sha256', 'image_width', 'image_height')} | {
                    'candidates': _layer(native['candidates']), 'regions': _layer(native['regions'])})
                if native['audit'].get('errors'):
                    failed = True
                    entry['failure'] = {'reason': 'engine_errors', 'detail': native['audit']['errors']}
            except Exception as exc:
                failed = True
                entry['status'] = 'failed'
                entry['failure'] = {'reason': type(exc).__name__, 'detail': str(exc)}
    _write(out / 'predictions.json', predictions)
    _write(out / 'summary.json', summary)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())

