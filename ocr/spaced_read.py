"""Read sparse mixed-size vertical columns without changing the OCR pipeline."""

from __future__ import annotations

import math

import numpy as np

from .column_jiazhu import load_tcm_lexicon, prepare_track_crop
from .column_segments import _bands, segment_column
from .normalize import normalize_text
from .recognize import recognize_crop


def _characters(text):
    return sum('\u3400' <= c <= '\u9fff' or '\uf900' <= c <= '\ufaff' for c in text)


def read_spaced(image, bbox, detections, line_id):
    """Return ordered full-image segments for a sparse mixed column, or None."""
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = (int(v) for v in bbox)
    except (TypeError, ValueError, OverflowError):
        return None
    h, w = image.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1 or y2-y1 < 2 * (x2-x1):
        return None
    crop = image[y1:y2, x1:x2]
    analysis = segment_column(crop, keep_bw=True)
    width = analysis.inner_x2 - analysis.inner_x1
    if width < 4:
        return None
    segments = sorted(analysis.segments, key=lambda s: (s.y1, s.y2))
    if (not any(s.seg_type == 'large' for s in segments)
            or not any(s.seg_type in ('dual_track', 'single_track') for s in segments)
            or not any(b.y1-a.y2 >= .4*width for a, b in zip(segments, segments[1:]))):
        return None

    def read(box, kind, alignment, group=None, raw=False, enhance=False):
        a, b, c, d = (int(v) for v in box)
        a, b, c, d = max(0, a), max(0, b), min(x2-x1, c), min(y2-y1, d)
        if c <= a or d <= b:
            return None
        part = crop[b:d, a:c]
        if enhance:
            part = np.clip(255-(255-part.astype(float))*4, 0, 255).astype(np.uint8)
        prepared = (np.ascontiguousarray(np.rot90(part)) if raw else
                    prepare_track_crop(part, is_small=kind != 'large', thin_mode='none'))
        text, conf = recognize_crop(prepared)
        text = str(text or '').strip()
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            return None
        if not text or not _characters(text) or not math.isfinite(conf) or conf < .3:
            return None
        return dict(seg_type=kind, alignment=alignment, bbox=[x1+a, y1+b, x1+c, y1+d],
                    text=text, conf=conf, order=0, group_id=group)

    def prefix(box):
        a, b, c, d = box
        expected = 2 if d-b >= 1.5*width else 1
        choices = []
        for det in detections or []:
            try:
                da, db, dc, dd = (int(v) for v in det['bbox'])
                score = float(det.get('score', 0))
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            tolerance = .06*(x2-x1)
            if (da < x1-tolerance or dc > x2+tolerance
                    or db < y1-tolerance or dd > y2+tolerance):
                continue
            da, db, dc, dd = max(da, x1), max(db, y1), min(dc, x2), min(dd, y2)
            dh = dd-db
            overlap = max(0, min(dc, x2)-max(da, x1))
            vertical = max(0, min(dd, y1+d)-max(db, y1+b))
            if (not math.isfinite(score) or score <= 0 or dc <= da or dh <= 0
                    or overlap < .8*(dc-da) or not .75*(d-b) <= dh <= 1.3*(d-b)
                    or vertical < .8*(d-b)):
                continue
            choices.append((score, [da-x1, db-y1, dc-x1, dd-y1], det.get('text')))
        # Suppressed child detections are useful too; their geometry, not NMS status,
        # determines whether they independently cover the complete prefix.
        for _, candidate, initial_text in sorted(choices, key=lambda item: -item[0]):
            results = [read(candidate, 'large', 'center', raw=True),
                       read(candidate, 'large', 'center')]
            valid = [r for r in results if r and _characters(r['text']) >= expected]
            if valid:
                raw, padded = results
                if (isinstance(initial_text, str) and len(initial_text) == 2
                        and _characters(initial_text) == 2
                        and candidate[3]-candidate[1] >= 1.4*(candidate[2]-candidate[0])
                        and raw and raw['text'] == initial_text and raw['conf'] >= .60
                        and padded and _characters(padded['text']) == 1):
                    return verify_last(raw, candidate)
                result = max(valid, key=lambda r: (r['conf'], _characters(r['text'])))
                return verify_last(result, candidate)
        result = read(box, 'large', 'center')
        return result if result and _characters(result['text']) >= expected else None

    def verify_last(original, candidate):
        """Corroborate a two-character prefix within a recovered ruled column."""
        a, b, c, d = candidate
        text = original['text']
        if (segments[0].seg_type != 'large' or b > segments[0].y2
                or len(text) != 2 or _characters(text) != 2
                or not 1.65 <= (d-b)/(c-a) <= 2.3
                or normalize_text(text) in load_tcm_lexicon()):
            return original
        # The long suppressed box must cover this column, and its short parent
        # must cover the prefix. A nearby unrelated long detection is not enough.
        prefix_box = [x1+a, y1+b, x1+c, y1+d]

        def overlap(first, second):
            return (max(0, min(first[2], second[2])-max(first[0], second[0]))
                    * max(0, min(first[3], second[3])-max(first[1], second[1])))

        confirmed = False
        for det in detections or []:
            if not isinstance(det, dict) or det.get('status') != 'suppressed' or det.get('role') != 'long':
                continue
            try:
                long_box = [float(v) for v in det['bbox']]
                parent = [float(v) for v in det['parent_bbox']]
                if (len(long_box) != 4 or len(parent) != 4
                        or not all(math.isfinite(v) for v in long_box + parent)):
                    continue
                lw, lh = long_box[2]-long_box[0], long_box[3]-long_box[1]
                pw, ph = parent[2]-parent[0], parent[3]-parent[1]
                area = (c-a)*(d-b)
                if (min(lw, lh, pw, ph) > 0 and lh >= 1.25*ph
                        and overlap(long_box, [x1, y1, x2, y2]) >= .8*lw*lh
                        and overlap(long_box, prefix_box) >= .8*area
                        and overlap(parent, prefix_box) >= .8*area):
                    confirmed = True
                    break
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
        if not confirmed:
            return original

        inset = max(1, round(.07*(c-a)))
        whole = read([a+inset, b, c-inset, d], 'large', 'center')
        last = read([a, b+(d-b)//2, c, d], 'large', 'center')
        original['last_char_verification'] = {
            'original': {k: original[k] for k in ('text', 'conf', 'bbox')},
            'inset': whole, 'last_char': last,
        }
        if (whole and last and len(whole['text']) == 2 and _characters(whole['text']) == 2
                and len(last['text']) == 1 and _characters(last['text']) == 1
                and whole['text'][0] == text[0] and whole['text'][1] != text[1]
                and last['text'] == whole['text'][1] and whole['conf'] >= .75
                and abs(whole['conf']-original['conf']) <= .15 + 1e-9):
            original['text'], original['conf'] = whole['text'], whole['conf']
        return original

    entries = []
    first_large = True
    for index, seg in enumerate(segments):
        if seg.seg_type == 'dual_track':
            if seg.right_box is None or seg.left_box is None:
                return None
            group = f'{line_id or "column"}:dual:{index}'
            pair = [read(seg.right_box, 'dual_right', 'right', group),
                    read(seg.left_box, 'dual_left', 'left', group)]
            if any(item is None for item in pair):
                return None
            entries.extend(pair)
        elif seg.seg_type == 'single_track':
            item = read((seg.x1, seg.y1, seg.x2, seg.y2), 'single_track', seg.alignment)
            if item is None:
                return None
            entries.append(item)
        elif seg.seg_type == 'large':
            # A merged large segment can still contain widely separated glyphs.
            bands = _bands(analysis.clean_bw[seg.y1:seg.y2, analysis.inner_x1:analysis.inner_x2], width)
            splits = [(seg.y1+a, seg.y1+b) for a, b in bands]
            groups = []
            for a, b in splits:
                if not groups or a-groups[-1][1] >= .4*width:
                    groups.append([a, b])
                else:
                    groups[-1][1] = b
            if not groups:
                groups = [[seg.y1, seg.y2]]
            for a, b in groups:
                box = [analysis.inner_x1, a, analysis.inner_x2, b]
                item = prefix(box) if first_large else read(box, 'large', seg.alignment)
                if (not first_large and item and
                        (_characters(item['text']) < (b-a)/width*1.1 or item['conf'] < .70)):
                    candidate = read(box, 'large', seg.alignment, enhance=True)
                    if candidate:
                        original, revised = item['text'], candidate['text']
                        added = revised.replace(original, '', 1) if original in revised else ''
                        if (len(revised) == len(original)+1 and len(added) == 1
                                and _characters(added) == 1
                                and _characters(revised) <= math.ceil((b-a)/width*1.1)
                                and candidate['conf'] >= .60
                                and candidate['conf'] >= item['conf']-.10):
                            item = candidate
                first_large = False
                if item is None:
                    return None
                entries.append(item)
        else:
            return None
    if not entries:
        return None
    for order, item in enumerate(entries):
        item['order'] = order
    text = ''.join(item['text'] for item in entries)
    conf = sum(len(item['text'])*item['conf'] for item in entries) / len(text)
    return dict(text=text, conf=round(conf, 4), segments=entries)
