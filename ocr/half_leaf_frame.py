"""Adaptive geometric filtering for OCR columns on a physical half leaf."""
import math


def _quantile(values, q):
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def filter_half_leaf_columns(page_key, line_number, row, *, outer_margin_ratio=0.045,
                             seam_cross_ratio=0.15, raised_heading_ratio=0.08):
    """Return text and an assemble-compatible audit record, without book-specific frames."""
    page, side = page_key
    if side not in ('L', 'R'):
        raise ValueError('invalid physical side')
    if not (0 <= outer_margin_ratio < .5 and 0 <= seam_cross_ratio < .5
            and 0 <= raised_heading_ratio <= 1):
        raise ValueError('invalid ratio')
    source = row.get('source', {})
    if (source.get('kind') not in ('real_ocr_saved_by_evaluation_run', 'real_ocr_cache', 'real_ocr_historical_page_snapshot')
            or source.get('mapping_evidence', {}).get('physical_side') != side
            or source.get('coordinate_system') != 'original_image_pixels_xyxy'):
        raise ValueError('unverified OCR source or physical side')
    size = source.get('image_size')
    valid = lambda n: isinstance(n, (int, float)) and not isinstance(n, bool) and math.isfinite(n)
    if not isinstance(size, list) or len(size) != 2 or not all(valid(n) and n > 0 for n in size):
        raise ValueError('invalid image size')
    width, height = size
    split = source.get('split_x_approx')
    if not valid(split) or not 0 < split < width:
        raise ValueError('invalid split')
    cols = row.get('cols')
    if not isinstance(cols, list) or not cols:
        raise ValueError('empty OCR columns')
    candidates, excluded, review = [], [], []
    for index, col in enumerate(cols):
        if not isinstance(col, dict) or not isinstance(col.get('text'), str):
            raise ValueError('invalid OCR column')
        box = col.get('bbox')
        if (not isinstance(box, (list, tuple)) or len(box) != 4 or not all(valid(n) for n in box)):
            raise ValueError('invalid bbox')
        x0, y0, x1, y1 = box
        if not (0 <= x0 <= x1 <= width and 0 <= y0 <= y1 <= height):
            raise ValueError('bbox out of bounds')
        cx, cy = (x0+x1)/2, (y0+y1)/2
        entry = {'source_column_index': index, 'source_reading_order': col.get('reading_order'),
                 'bbox': box, 'center': [cx, cy], 'column': col}
        if x0 < split < x1 and min(split-x0, x1-split) > seam_cross_ratio*(x1-x0):
            entry['reason'] = 'crosses_center_seam'; review.append(entry)
        elif (side == 'L' and cx < outer_margin_ratio*width and x1 <= (outer_margin_ratio+.01)*width
              or side == 'R' and cx > (1-outer_margin_ratio)*width and x0 >= (1-outer_margin_ratio-.01)*width):
            entry['reason'] = 'outside_outer_margin'; excluded.append(entry)
        elif (cx < split) != (side == 'L'):
            entry['reason'] = 'opposite_half_leaf'; review.append(entry)
        else:
            candidates.append(entry)
    if not candidates:
        raise ValueError('no non-margin OCR columns')
    tall = [e for e in candidates if e['bbox'][3]-e['bbox'][1] >= .12*height]
    basis = tall if len(tall) >= 2 else candidates
    body_y0 = _quantile([e['bbox'][1] for e in basis], .25)
    body_y1 = _quantile([e['bbox'][3] for e in basis], .90)
    frame = [outer_margin_ratio*width if side == 'L' else split, body_y0,
             split if side == 'L' else (1-outer_margin_ratio)*width, body_y1]
    kept = []
    for entry in candidates:
        _, y0, _, y1 = entry['bbox']; cy = entry['center'][1]
        protected = y0 >= body_y0-raised_heading_ratio*height and y1 > body_y0+.03*height
        if not protected and y1 <= body_y0+.01*height and cy < body_y0-.03*height:
            entry['reason'] = 'top_marginalia'; excluded.append(entry)
        elif y0 >= body_y1+.04*height:
            entry['reason'] = 'bottom_margin'; excluded.append(entry)
        else:
            kept.append(entry)
    groups = []
    for entry in sorted(kept, key=lambda e: (-e['center'][0], e['bbox'][1], e['source_column_index'])):
        x0, _, x1, _ = entry['bbox']; matches = []
        for group in groups:
            overlap = min(x1, group['x1'])-max(x0, group['x0'])
            if overlap > 0 and overlap >= .5*min(x1-x0, group['x1']-group['x0']):
                matches.append((overlap, group))
        if matches:
            group = max(matches, key=lambda m: m[0])[1]
            group['x0'] = max(group['x0'], x0); group['x1'] = min(group['x1'], x1)
            group['entries'].append(entry)
        else:
            groups.append({'x0': x0, 'x1': x1, 'entries': [entry]})
    groups.sort(key=lambda g: -(g['x0']+g['x1'])/2)
    kept = [e for g in groups for e in sorted(g['entries'], key=lambda e: (e['bbox'][1], -e['center'][0], e['source_column_index']))]
    for i, entry in enumerate(kept): entry['output_column_index'] = i
    text = '\n'.join(e['column']['text'] for e in kept)
    if not text.strip(): raise ValueError('empty filtered OCR text')
    return text, {'half_id': row.get('half_id', f'{page:04d}-{side}'), 'ocr_jsonl_line': line_number,
                  'frame_xyxy': frame, 'raw_ocr_record': row, 'kept_columns': kept,
                  'excluded_columns': excluded, 'review_columns': review}
