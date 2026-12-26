"""Bridge native Stage 4 columns and independently supplied rectified frames."""
import math
import time

from . import runtime
from ..structure import build_structure
from ..validation import validate_layout


def frames(result, columns):
    halves = {h.half_page_id: h for h in result.halves}
    for column in columns:
        half = halves[column.half_page_id]
        if column.transform_id != half.transform_id:
            raise ValueError('column and half transform mismatch')
        x, y, x1, y1 = column.deskew_bbox
        x, y = math.floor(x), math.floor(y)
        forward = [row[:] for row in half.forward]
        forward[0][2] -= x
        forward[1][2] -= y
        a, b, c = forward[0]
        d, e, f = forward[1]
        det = a * e - b * d
        if abs(det) < 1e-12:
            raise ValueError('singular column transform')
        inverse = [[e/det, -b/det, (b*f-e*c)/det], [-d/det, a/det, (d*c-a*f)/det], [0., 0., 1.]]
        yield dict(id=column.region_id, box=column.bbox, half=half.to_dict(),
                   width=math.ceil(x1)-x, height=math.ceil(y1)-y, forward=forward, inverse=inverse,
                   image_width=result.image_width, image_height=result.image_height)


def segment(image, meta, columns, model_path):
    start = time.perf_counter()
    model, identity = runtime.load(model_path)
    load_time = time.perf_counter() - start
    page, times = runtime.run_page(model.run, image, meta, columns)
    times['load_m1'] = load_time
    page.audit.update(m1=identity, timings_s=times)
    return page


def segment_native(result, image, columns, model_path):
    meta = {key: getattr(result, key) for key in ('page_id', 'image_width', 'image_height', 'image_sha256')}
    page = segment(image, meta, frames(result, columns), model_path)
    # Restore Stage 4 quadrilaterals and provenance without changing M1 body geometry.
    original = {c.region_id: c for c in columns}
    for region in page.candidates:
        if region.region_type == 'column':
            source = original[region.region_id]
            region.deskew_bbox, region.quad = source.deskew_bbox, source.quad
            region.layout_bbox, region.coordinate_space = source.layout_bbox, source.coordinate_space
            region.evidence['source_column'] = source.evidence
    result.candidates, result.crop_index = page.candidates, page.crop_index
    result.audit['m1'] = page.audit['m1']
    result.audit['timings_s'].update(page.audit['timings_s'])


def analyze_columns(image, meta, columns, config):
    """Evaluate supplied frames, without re-running the detector or Stage 8."""
    if config.segmentation_mode != 'm1_onnx':
        raise ValueError('expected m1_onnx')
    page = segment(image, meta, columns, config.m1_model_path)
    page.config = dict(segmentation_mode='m1_onnx', m1_model_path=str(config.m1_model_path))
    page.audit['counts'] = {'ocr': 0, 'vlm': 0}
    for name, fn in [('build_structure', build_structure), ('validate_layout', validate_layout)]:
        start = time.perf_counter()
        fn(page)
        page.audit['timings_s'][name] = time.perf_counter()-start
    return page
