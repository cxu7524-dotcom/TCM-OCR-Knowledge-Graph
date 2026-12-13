"""Local, image-backed ranking of OCR review candidates."""
from __future__ import annotations

import re
import math
import statistics
import time
import threading
import numpy as np
from PIL import Image
from extract.schema import HERBS
from .column_jiazhu import has_herb_entity

LOCAL_SUSPECT_LABELS_ZH = dict(
    detected_dual_jiazhu="已检出双列夹注", weak_track_disagrees_with_column="低置信小字分段与整列初识不一致",
    ultra_short_dual_column="超短并排双列", ink_height_ratio_high="有效墨迹字高偏大",
    ink_height_ratio_low="有效墨迹字高偏小", severe_ink_underread="高墨迹极少识字",
    top_inverted_or_circle="列首阴文或圈点", near_border_or_banxin="邻近边栏或版心",
    fragmented_column_slot="同列槽纵向碎裂", empty_read_layout_column="版面列框空读",
    dose_unit_missing_numeral="剂量单位缺数词", dose_shared_missing_value="各／俱／並后缺合法剂量",
    dose_similar_wrong_unit="数词后形近错单位", dose_rufen_corruption="疑似入分错字",
    unknown_between_herbs="药间未知短片段", truncated_formula_title="疑似残缺方题",
    truncated_processing_term="炮制词断尾", isolated_radical_or_noise="孤立偏旁或杂符密集",
    formula_composition_zone="方剂组成区加权", regular_multi_gaps="多段规整留白",
    trailing_right_small_char="末位偏右小字")
CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f]")
NUM = "一二三四五六七八九十百千半零〇兩两"
UNIT = "錢钱分兩两厘釐毫枚個个片升合盞盏"
PROCESS = ("去皮", "去心", "炮", "炒", "炙", "酒", "薑汁", "姜汁", "麩", "麸", "鹽", "盐", "蜜", "醋", "煨", "製", "制")
HERB_LIST = sorted((h for h in HERBS if len(h) >= 2), key=len, reverse=True)
HERB_RE = re.compile("|".join(map(re.escape, HERB_LIST))) if HERB_LIST else re.compile(r"(?!)")


def _gray(image):
    if image is None:
        return None
    a = np.asarray(image.convert('L') if isinstance(image, Image.Image) else image)
    if a.ndim == 3:
        a = np.mean(a[:, :, :3], axis=2)
    return a


def _ink(gray, background=None):
    # The cap removes pale show-through even on bright paper.
    if gray.size == 0:
        return np.zeros_like(gray, dtype=bool)
    if background is None:
        background = float(np.percentile(gray, 85))
    if background < 100.0:
        return np.zeros_like(gray, dtype=bool)
    return gray < min(160.0, background - 65.0)


def _runs(mask):
    edge = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)))


def _features(gray, box, background=None):
    h, w = gray.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = gray[y1:y2, x1:x2]
    if background is None:
        background = float(np.percentile(gray, 85))
    ink = _ink(crop, background=background); width = x2-x1
    rows = ink.sum(axis=1); occupied = rows >= max(1, round(width * .025))
    nz = np.flatnonzero(occupied)
    if not nz.size:
        return dict(ink=ink, height=0, gaps=[], dual=False, top=False, trailing=False)
    gaps = [(a,b) for a,b in _runs(~occupied) if a > nz[0] and b <= nz[-1]]
    height = int(nz[-1]-nz[0]+1 - sum(b-a for a,b in gaps if b-a > .5*width))
    # Sliding windows use a vertical integral image; no pixel-level Python loops.
    win = min(len(rows), max(2, round(width)))
    cs = np.vstack((np.zeros((1, width), dtype=np.int32), np.cumsum(ink, axis=0, dtype=np.int32)))
    projections = cs[win:] - cs[:-win]
    l, r = max(1, int(width*.45)), min(width-1, int(np.ceil(width*.55)))
    dual = False
    if r > l and len(projections):
        left = projections[:, :l].sum(axis=1); right = projections[:, r:].sum(axis=1)
        center = projections[:, l:r].sum(axis=1)
        dual = bool(np.any((left >= win*.55) & (right >= win*.55) & (center <= win*.08)))
        # Require a tall continuous white central channel, not disconnected gaps.
        mid_clear = ~ink[:, l:r].any(axis=1)
        dual = dual and any(b-a >= .6*width and ink[a:b, :l].sum() >= .4*width and ink[a:b, r:].sum() >= .4*width for a,b in _runs(mid_clear))
    # Inspect connected ink rather than treating every short first stroke as a mark.
    import cv2
    top = ink[:max(1, round(1.3 * width))]
    count, labels, bounds, _ = cv2.connectedComponentsWithStats(top.astype(np.uint8), 8)
    components = []
    inverted = False
    for j in range(1, count):
        x, y, cw, ch, area = map(int, bounds[j])
        if area < 3:
            continue
        components.append((y, x, cw, ch, j))
        if ch < .55*width:
            continue
        rect = top[y:y+ch, x:x+cw]
        if rect.mean() < .50:
            continue
        # White pixels must be enclosed by the component, not surrounding paper.
        component = (labels[y:y+ch, x:x+cw] == j).astype(np.uint8)
        flood = np.pad(1-component, 1, constant_values=1)
        cv2.floodFill(flood, None, (0, 0), 2)
        holes = flood[1:-1, 1:-1] == 1
        if holes.mean() >= .08:
            inverted = True
    circle = False
    if components:
        y, x, cw, ch, j = min(components)
        below = np.flatnonzero(occupied[y+ch:])
        gap = int(below[0]) if below.size else 0
        circle = (.18*width <= ch <= .52*width and cw <= .55*width
                  and .55 <= cw/ch <= 1.8 and gap >= .14*width)
    a,b = _runs(occupied)[-1]; ys, xs = np.nonzero(ink[a:b])
    trailing = bool(xs.size and b-a <= .65*width and xs.max()-xs.min()+1 <= .65*width and xs.mean() > .6*width)
    character_runs = [b-a for a,b in _runs(occupied)]
    small_scale = len(character_runs) >= 2 and statistics.median(character_runs) <= .65*width
    return dict(ink=ink, height=height, gaps=gaps, dual=dual, small_scale=small_scale, ordinary_scale=bool(character_runs and min(character_runs) >= .72*width), top=inverted or circle, trailing=trailing)


def _layout_columns(image):
    # Layout detection is best effort; a slow detector must not block review.
    result = []
    def detect():
        try:
            from .vertical import split_spread, split_columns
            arr = np.asarray(image)
            if isinstance(image, Image.Image):
                arr = np.asarray(image.convert('RGB'))[:, :, ::-1].copy()
            result.extend(dict(bbox=[c['bbox'][0]+x1, c['bbox'][1], c['bbox'][2]+x1, c['bbox'][3]])
                          for x1,x2 in split_spread(arr) for c in split_columns(arr[:, x1:x2]))
        except Exception:
            pass
    worker = threading.Thread(target=detect, daemon=True)
    worker.start()
    worker.join(.5)
    return [] if worker.is_alive() else result


def detect_empty_read_layout_candidates(image, blocks, layout_cols=None, r_med=None, col_width=None):
    gray = _gray(image)
    if gray is None:
        return []
    page_bg = float(np.percentile(gray, 85)) if gray.size else 255.0
    cols = _layout_columns(image) if layout_cols is None else layout_cols
    detections = []
    if isinstance(cols, dict):
        detections = cols.get('detections', []) or []
        cols = cols.get('cols', []) or []
    # A list may also directly contain detection dictionaries.
    detections = list(detections) + [c for c in cols if isinstance(c, dict) and 'status' in c]
    cols = [c for c in cols if not isinstance(c, dict) or 'status' not in c]
    result = []
    for i, det in enumerate(detections):
        if not isinstance(det, dict) or det.get('status') not in ('empty', 'low'):
            continue
        try:
            score = float(det.get('score'))
            box = [float(v) for v in det.get('bbox', ())]
        except (TypeError, ValueError):
            continue
        if (len(box) != 4 or not all(math.isfinite(v) for v in box) or
                not math.isfinite(score) or not .8 <= score <= 1 or
                not (0 <= box[0] < box[2] <= gray.shape[1] and 0 <= box[1] < box[3] <= gray.shape[0])):
            continue
        def overlaps(other):
            a, b, c, d = other
            intersection = max(0, min(box[2], c)-max(box[0], a)) * max(0, min(box[3], d)-max(box[1], b))
            return intersection > 0
        if any(overlaps(b.bbox) for b in blocks) or any(overlaps(c['bbox']) for c in result):
            continue
        f = _features(gray, box, background=page_bg)
        if not f:
            continue
        ink = f['ink']
        # Accept separated strokes or a substantial glyph-shaped connected component.
        bands = [(a, b) for a, b in _runs(ink.sum(axis=1) >= max(2, round(ink.shape[1] * .05)))
                 if b-a >= 2 and ink[a:b].sum() >= 6]
        if len(bands) < 2:
            import cv2
            _, _, components, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
            if not any(cw >= 3 and ch >= 3 and area >= 9 and .2 <= cw/ch <= 5
                       for _, _, cw, ch, area in components[1:]):
                continue
        result.append(dict(block=None, has_writable_block=False, line_id=f'DEIM-{i}', block_ref='',
                           reading_order=i, bbox=list(box), trigger_reasons=['empty_read_layout_column', 'severe_ink_underread'],
                           priority_score=320, gate_reason='empty_read_detection_candidate',
                           detection_score=score, blind_transcribe=True))
    widths = [b.bbox[2]-b.bbox[0] for b in blocks if b.bbox[2] > b.bbox[0]]
    typical = col_width or (statistics.median(widths) if widths else None)
    for i, col in enumerate(cols or []):
        box = col.get('bbox') if isinstance(col, dict) else col
        if not box or len(box) != 4: continue
        x1,y1,x2,y2 = box; w = x2-x1
        if w <= 0 or y2 <= y1 or (typical and w < .55*typical) or w < 5: continue
        if x1 <= 1 or x2 >= gray.shape[1]-1: continue
        covered = False
        for b in blocks:
            if not (b.text or '').strip(): continue
            a,c,d,e = b.bbox
            ix = max(0, min(x2,d)-max(x1,a)); iy = max(0, min(y2,e)-max(y1,c))
            if ix >= .2*min(w,max(1,d-a)) and iy >= .2*min(y2-y1,max(1,e-c)):
                covered = True; break
        if covered or any(max(0, min(x2, c['bbox'][2])-max(x1, c['bbox'][0])) *
                          max(0, min(y2, c['bbox'][3])-max(y1, c['bbox'][1])) > 0 for c in result): continue
        f = _features(gray, box, background=page_bg)
        if not f or f['height'] <= (3*r_med if r_med else 2.2*w): continue
        # Tall, very narrow continuous strokes are frame rules, not text columns.
        if w < .12*(y2-y1) and f['ink'].any(axis=1).mean() > .85: continue
        result.append(dict(block=None, has_writable_block=False, line_id=f'COL-{i}', block_ref='',
                           reading_order=i, bbox=list(box), trigger_reasons=['empty_read_layout_column','severe_ink_underread'],
                           priority_score=320, gate_reason='empty_read_layout_candidate'))
    return result


def _is_margin_banxin_or_shuer(box, text, page_w, medwidth, border_xs, herb, has_dose):
    """识别版框外、无药名和剂量的窄版面列。"""
    x1, _, x2, _ = box
    xc, width = (x1 + x2) / 2.0, x2 - x1
    borders = np.asarray(border_xs)
    left = borders[borders < .20 * page_w]
    right = borders[borders > .80 * page_w]
    left_frame = left.min() if left.size else .035 * page_w
    right_frame = right.max() if right.size else .965 * page_w
    outside = (xc < left_frame or xc > right_frame or
               xc < .035 * page_w or xc > .965 * page_w)
    narrow = (medwidth > 0 and width < .78 * medwidth) or width < .038 * page_w
    return bool(outside and narrow and not herb and not has_dose)


def rank_local_suspects(blocks, image_shape, *, image=None, layout_cols=None, extra_line_ids=None,
                        dual_track_evidence=None, dual_track_audit=None, extra_suspects=None,
                        confirmed_block_refs=None, skip_human_confirmed=True, stats_out=None):
    from .vlm_review import _evidence_hits, _targeted_hits
    start = time.perf_counter(); projection_ms = 0.0
    gray = _gray(image); extra = set(extra_line_ids or ()); confirmed = set(confirmed_block_refs or ())
    page_bg = float(np.percentile(gray, 85)) if gray is not None and gray.size else 255.0
    widths = [b.bbox[2]-b.bbox[0] for b in blocks if b.kind == 'paragraph' and b.bbox[2] > b.bbox[0]]
    medwidth = statistics.median(widths) if widths else 0
    features = []
    for b in blocks:
        t = time.perf_counter(); f = _features(gray, b.bbox, background=page_bg) if gray is not None else None
        projection_ms += (time.perf_counter()-t)*1000; features.append(f)
    def dual(b):
        return any(any(s.get(k) in ('dual_right','dual_left','single_track','annotation') for k in ('seg_type','kind','type','role','track')) for s in (b.segments or []) if isinstance(s,dict))
    refs = [f['height']/len(CJK.findall(b.text or '')) for b,f in zip(blocks,features) if f and f['height'] and len(CJK.findall(b.text or '')) >= 6 and not dual(b)]
    r_med = statistics.median(refs) if len(refs) >= 2 else None
    zones = set()
    try:
        from extract import formula_segments
        fn = getattr(formula_segments, 'extract_formula_segments', None) or formula_segments.extract_formula_candidates
        segments = fn(blocks)
        def collect(obj):
            if isinstance(obj, dict):
                if obj.get('block_ref'): zones.add(obj['block_ref'])
                for v in obj.values(): collect(v)
            elif isinstance(obj, (list,tuple)):
                for v in obj: collect(v)
        for item in segments.get('candidates', []): collect(item.get('composition', {}))
        for item in segments.get('continuation_hints', []): collect(item.get('passage', {}))
    except Exception:
        pass
    page_h, page_w = image_shape[:2]; rows = []
    border = np.flatnonzero(_ink(gray, background=page_bg).sum(axis=0) >= .65*page_h) if gray is not None else np.array([])
    for i,(b,f) in enumerate(zip(blocks,features)):
        if skip_human_confirmed and b.block_ref in confirmed and b.line_id not in extra and b.block_ref not in extra: continue
        text = b.text or ''; n = len(CJK.findall(text)); width = max(1,b.bbox[2]-b.bbox[0]); score = 0; reasons = []
        margin = False
        def add(reason, value):
            nonlocal score
            if margin and reason in {'jiazhu_or_ocr_anomaly', 'near_border_or_banxin', 'top_inverted_or_circle', 'ultra_short_dual_column'}:
                return
            if reason not in reasons: reasons.append(reason); score += value
        kinds = {s.get('kind') for s in extra_suspects or [] if isinstance(s,dict) and ((b.block_ref and s.get('block_ref') == b.block_ref) or (b.line_id and s.get('line_id') == b.line_id))}
        segments = [s for s in (b.segments or []) if isinstance(s, dict)]
        char_focus = None
        if segments and text == ''.join(str(s.get('text') or '') for s in segments):
            start = 0
            for segment in segments:
                stop = start + len(str(segment.get('text') or ''))
                detail = segment.get('character_coverage')
                bbox = segment.get('bbox')
                if (isinstance(detail, dict) and detail.get('needs_rerecognition')
                        and isinstance(bbox,(list,tuple)) and len(bbox)==4
                        and detail.get('expected_count_min',0) > detail.get('recognized_char_count',0)):
                    char_focus = (start,stop,bbox,detail)
                    add('character_ink_underread',200)
                    break
                start = stop
        if 'omission' in kinds: add('llm_suspect_omission',180)
        if kinds & {'typo','garbled'}: add('llm_suspect_ocr',150)
        if b.line_id in extra or b.block_ref in extra: add('herb_missing_dose_callback',1000)
        if b.kind != 'paragraph' and not reasons: continue
        evidence_hit = _evidence_hits(b, (dual_track_evidence or [])+(dual_track_audit or []))
        if dual(b) or evidence_hit: add('detected_dual_jiazhu',140)
        conf = float(b.conf or 0)
        track_anomaly = any(
            s.get('seg_type') in ('dual_right', 'dual_left') and conf < .92
            or s.get('seg_type') == 'single_track' and conf < .86
            for s in (b.segments or []) if isinstance(s, dict))
        herb = has_herb_entity(text)
        has_dose = bool(re.search('[' + NUM + ']+[' + UNIT + ']', text))
        margin = (_is_margin_banxin_or_shuer(b.bbox, text, page_w, medwidth, border, herb, has_dose)
                  and not (b.line_id in extra or b.block_ref in extra)
                  and not any(isinstance(s, dict) and ((b.block_ref and s.get('block_ref') == b.block_ref)
                              or (b.line_id and s.get('line_id') == b.line_id)) for s in extra_suspects or [])
                  and not dual(b) and not evidence_hit)
        if not margin and (track_anomaly or evidence_hit or medwidth and width < .72*medwidth and conf < .86):
            add('jiazhu_or_ocr_anomaly', 100)
        if any(s.get('seg_type') in ('dual_right','dual_left','single_track') and isinstance(s.get('conf'),(float,int)) and s['conf'] < .7 for s in (b.segments or []) if isinstance(s,dict)) and b.text_original and b.text_original != text: add('weak_track_disagrees_with_column',120)
        zone = (b.block_ref or b.line_id) in zones and not margin
        context = herb or zone or bool(re.search('['+UNIT+']|炮|炙|炒|去皮',text)) or dual(b)
        if text.startswith(('○', '●', '◎', '◯')): add('top_inverted_or_circle',70)
        if f:
            if f['dual'] and (context or f.get('small_scale')) and not (f.get('ordinary_scale') and not (zone or dual(b) or herb and re.search('['+UNIT+']', text))): add('ultra_short_dual_column',130)
            if r_med and n <= 2 and f['height'] > 3*r_med: add('severe_ink_underread',320)
            if r_med and n > 3:
                ratio = f['height']/n/r_med
                if ratio > 1.35: add('ink_height_ratio_high',95)
                if ratio < .72: add('ink_height_ratio_low',95)
            if f['top'] or (n <= 2 and f['height'] > 1.8*width): add('top_inverted_or_circle',70)
            gaps = [b1-a for a,b1 in f['gaps'] if .55*width <= b1-a <= 2.8*width]
            if len(gaps) >= 2 and max(gaps) <= 2*min(gaps) and (reasons or context): add('regular_multi_gaps',20)
            if f['trailing'] and (reasons or context): add('trailing_right_small_char',20)
        if gray is not None:
            x1,_,x2,_ = b.bbox
            if border.size and np.min(np.abs(border[:,None]-np.array([x1,x2]))) < .3*width: add('near_border_or_banxin',50)
        short_neighbors = sum(1 for other in blocks if other.kind == 'paragraph' and (other.bbox[3]-other.bbox[1] < .35*page_h or len(CJK.findall(other.text or '')) <= 6) and abs((other.bbox[0]+other.bbox[2]-b.bbox[0]-b.bbox[2])/2) < .45*width)
        if short_neighbors >= 3: add('fragmented_column_slot',65)
        if (herb or '水片' in text) and re.search(r'(?<!水)(?<!['+NUM+r'])[錢钱分兩两](?!別|别|旁|側|侧)',text): add('dose_unit_missing_numeral',120)
        if re.search(r'[各俱並并](?!等分|['+NUM+r']+['+UNIT+r'])',text) and herb: add('dose_shared_missing_value',120)
        if re.search(r'['+NUM+r'][雨丙务務刃]|[錢钱分兩两][−-]',text): add('dose_similar_wrong_unit',120)
        if '入分' in text: add('dose_rufen_corruption',120)
        hits = list(HERB_RE.finditer(text))
        for left,right in zip(hits,hits[1:]):
            middle = text[left.end():right.start()]
            if 1 <= len(middle) <= 4 and not re.fullmatch(r'['+NUM+UNIT+r'各俱並并等，、；;。\s]+',middle) and not any(p in middle for p in PROCESS): add('unknown_between_herbs',75)
        conf = float(b.conf or 0)
        if n <= 6 and (text.endswith(('湯','汤','散','丸','方')) and conf < .85 or f and f['top'] and n <= 3 and conf < .8): add('truncated_formula_title',65)
        if herb and re.search(r'(去皮心|去|酒|薑汁|姜汁|麩|麸|鹽|盐|蜜|醋|炒)$',text): add('truncated_processing_term',65)
        noise = sum(1 for ch in text if ch in '氵亻扌艹阝辶�' or ord(ch)<128 and not ch.isspace())
        if noise and (len(text) <= 2 or noise/len(text) >= .25): add('isolated_radical_or_noise',55)
        if conf < .78: add('low_confidence_or_noise',20)
        for reason, value, _, _ in _targeted_hits(b): add(reason,value)
        if margin:
            score *= .1
            if score < 20:
                score = 0
        if score and zone: score *= 1.5; reasons.append('formula_composition_zone')
        if not context and (any(x in text for x in ('序','自序','凡例','跋','目錄','目录','卷之','卷第','篇目')) or len(text)>12 and any(x in text for x in ('論曰','论曰','夫','蓋','盖','脈','脉','之所以'))): score *= .5
        if score:
            row = dict(block=b, has_writable_block=True, line_id=b.line_id, block_ref=b.block_ref, bbox=list(b.bbox), reading_order=b.reading_order or 0, trigger_reasons=reasons, priority_score=score, _order=i)
            if 'omission' in kinds: row['expand_for_omission'] = True
            hits2 = _targeted_hits(b)
            if hits2: _,_,row['focus_span'],row['focus_bbox'] = max(hits2,key=lambda h:h[1])
            if char_focus is not None:
                start,stop,bbox,detail = char_focus
                row.update(focus_span=(start,stop), focus_bbox=list(bbox),
                           character_focus={"expected_min":detail['expected_count_min'],
                                            "expected_max":detail['expected_count_max'],
                                            "candidates":[c['text'] for c in detail.get('candidates',[])][:5]})
            rows.append(row)
    if gray is not None:
        for c in detect_empty_read_layout_candidates(image, blocks, layout_cols, r_med, medwidth):
            c['_order'] = len(blocks)+len(rows); rows.append(c)
    rows.sort(key=lambda x:(-x['priority_score'],x.get('reading_order',0),x['_order']))
    for row in rows: row.pop('_order',None)
    if stats_out is not None: stats_out.update(projection_ms=round(projection_ms,3), ranking_ms=round((time.perf_counter()-start)*1000,3), r_med=r_med)
    return rows
