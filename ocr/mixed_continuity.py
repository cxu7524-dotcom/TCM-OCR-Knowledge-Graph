"""Conservative repair of a short false large band between two lane pairs."""
from copy import deepcopy
from dataclasses import replace
import math

import cv2
import numpy as np

from app.schemas import Block, source_hash_of
from ocr.normalize import normalize_text


def _box(value, width, height):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or
           not math.isfinite(v) or int(v) != v for v in value):
        raise ValueError
    x1, y1, x2, y2 = map(int, value)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError
    return [x1, y1, x2, y2]


def _evidence(gray, band, seam, lane_width):
    x1, y1, x2, y2 = band
    crop = gray[y1:y2, x1:x2]
    # A genuine large character normally occupies the central corridor. The
    # false band must instead contain ink in both lanes and a quiet corridor.
    threshold = min(200, float(np.median(crop)) - 25)
    ink = crop < threshold
    s = seam - x1
    radius = max(1, round(lane_width * .18))
    if s-radius <= 0 or s+radius >= crop.shape[1]:
        return False
    left, middle, right = ink[:, :s-radius], ink[:, s-radius:s+radius], ink[:, s+radius:]
    a, b, c = (float(x.mean()) for x in (left, middle, right))
    return (min(a, c) >= .035 and b <= .8 * min(a, c)
            and np.count_nonzero(left.any(axis=1)) >= .18 * len(crop)
            and np.count_nonzero(right.any(axis=1)) >= .18 * len(crop))


def repair_continuous_pairs(image, block: Block, reader) -> Block | None:
    """Re-read one strongly supported pair/short-band/pair as two full lanes.

    Coordinates are original-image half-open boxes. Ambiguity, exhausted OCR,
    or missing evidence returns None; neither input is changed.
    """
    try:
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
                image.ndim not in (2, 3) or image.size == 0 or
                (image.ndim == 3 and image.shape[2] != 3) or
                getattr(reader, 'image', None) is not image):
            return None
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        col = _box(block.bbox, w, h)
        segments = deepcopy(block.segments or [])
        boxes = [_box(s['bbox'], w, h) for s in segments]
        if any(not (col[0] <= b[0] < b[2] <= col[2] and col[1] <= b[1] < b[3] <= col[3]) for b in boxes):
            return None
        matches = []
        for i in range(len(segments)-4):
            ss, bb = segments[i:i+5], boxes[i:i+5]
            if [s.get('seg_type') for s in ss] != ['dual_right', 'dual_left', 'large', 'dual_right', 'dual_left']:
                continue
            if (not ss[0].get('group_id') or ss[0].get('group_id') != ss[1].get('group_id') or
                    not ss[3].get('group_id') or ss[3].get('group_id') != ss[4].get('group_id') or
                    ss[0]['group_id'] == ss[3]['group_id']):
                continue
            r1, l1, mid, r2, l2 = bb
            lane = min(r1[2]-r1[0], l1[2]-l1[0], r2[2]-r2[0], l2[2]-l2[0])
            if lane < 8 or abs(r1[0]-l1[2]) > .12*lane or abs(r2[0]-l2[2]) > .12*lane:
                continue
            seam = round((r1[0]+l1[2]+r2[0]+l2[2])/4)
            if (abs(r1[0]-r2[0]) > .18*lane or mid[3]-mid[1] > 1.75*lane or
                    max(abs(r1[3]-mid[1]), abs(l1[3]-mid[1]), abs(r2[1]-mid[3]), abs(l2[1]-mid[3])) > .25*lane or
                    min(r1[3]-r1[1], l1[3]-l1[1], r2[3]-r2[1], l2[3]-l2[1]) < 2*lane):
                continue
            if abs(mid[0]-min(l1[0], l2[0])) > .3*lane or abs(mid[2]-max(r1[2], r2[2])) > .3*lane:
                continue
            if not _evidence(gray, mid, seam, lane):
                continue
            # Both tracks must also carry ink immediately above and below the
            # suspect band; this rejects isolated marks and blank interruptions.
            if any(not _evidence(gray, [mid[0], a, mid[2], b], seam, lane)
                   for a, b in ((max(r1[1], l1[1], mid[1]-int(lane)), mid[1]),
                                (mid[3], min(r2[3], l2[3], mid[3]+int(lane)))) if b > a):
                continue
            matches.append((i, bb, seam))
        if len(matches) != 1 or reader.exhausted:
            return None
        i, bb, seam = matches[0]
        r1, l1, mid, r2, l2 = bb
        affected_top, affected_bottom = min(r1[1], l1[1]), max(r2[3], l2[3])
        if any(b[1] < affected_bottom and b[3] > affected_top
               for j, b in enumerate(boxes) if not i <= j < i+5):
            return None
        y1, y2 = min(r1[1], l1[1]), max(r2[3], l2[3])
        lane_boxes = [[min(r1[0], r2[0]), y1, max(r1[2], r2[2]), y2],
                      [min(l1[0], l2[0]), y1, max(l1[2], l2[2]), y2]]
        originals = segments[i:i+5]
        base = block.block_ref or block.line_id or 'column'
        gid = f'{base}:continuous:{y1}:{y2}'
        parents = [s.get('segment_id') or f'{base}:original:{i+j}' for j, s in enumerate(originals)]
        if any(s.get('group_id') == gid for s in segments):
            return None
        new = []
        for side, box, template in zip(('right', 'left'), lane_boxes, (originals[0], originals[1])):
            if reader.exhausted:
                return None
            text, conf = reader.read(box, small=True)
            if not isinstance(text, str) or not text.strip() or not isinstance(conf, (int, float)) or not math.isfinite(conf) or not 0 <= conf <= 1:
                return None
            entry = deepcopy(template)
            entry.update(seg_type='dual_'+side, alignment=side, bbox=box, text=text.strip(),
                         text_norm=normalize_text(text.strip()), conf=float(conf), group_id=gid,
                         segment_id=f'{gid}:{side}', parent_segment_ids=parents[:], parent_segment_id=None)
            new.append(entry)
        output = segments[:i] + new + segments[i+5:]
        # Preserve every non-involved segment verbatim apart from its ordering.
        for order, segment in enumerate(output):
            segment['order'] = order
        text = ''.join(s['text'] for s in output)
        return replace(block, segments=output, text=text, quote=text, text_norm=normalize_text(text),
                       source_hash=source_hash_of(block.page_id, block.line_id, block.bbox, text))
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError, cv2.error):
        return None
