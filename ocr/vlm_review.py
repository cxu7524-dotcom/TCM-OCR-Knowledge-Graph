"""Opt-in targeted visual review; selection and transport are independently testable."""
from __future__ import annotations

import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import statistics
import tempfile
import time
import unicodedata
from urllib.parse import urlsplit
import urllib.request

from PIL import Image
from app.config import CONFIG, PROJECT_ROOT
from .column_jiazhu import has_herb_entity
from .normalize import normalize_text

PROMPT_VERSION = 'targeted-vlm-v4'
_FORMULA_TITLE_RE = re.compile(r'^[\u3400-\u9fff\uf900-\ufaff]{1,15}[湯汤散丸膏丹飲饮方劑剂][加減减]?$')
NOISE = re.compile(r'[A-Za-z0-9!?/\\()\-\ufffd]')
UNITS = re.compile(r'[兩两錢钱分厘銖铢升合斗枚粒片箇个斤盞盏]')
CJK = re.compile(r'[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f]')
PUNCT = re.compile(r'[，。、；：？！「」『』《》〈〉（）]')
SYSTEM = '逐字对照裁剪原图与原 OCR，仅修正肉眼清晰可辨的错字或漏识的双行小字夹注。裁剪图左右边缘若露出相邻列残字，严禁抄录相邻列，仅对照并修正原 OCR 对应的主列文本。按古籍竖排从右到左、从上到下输出，after_ocr 必须输出单行连续文本，不含换行符和多余空格，不含解释。模糊或不可辨字符保留原 OCR 或设 needs_review 为 true。严禁凭医学常识脑补图上没有的药材或剂量。只返回严格 JSON：{"after_ocr":"...","changed":true,"needs_review":false,"confidence":0.9,"notes":"..."}。'


SYSTEM += '原图无标点时严禁自行添加逗号、句号、顿号、问号等现代标点符号。严格保持原图繁简字形，不要将原图繁体字擅自改为简体字。若遇双行小字夹注，按先右小行、后左小行依次输出。'
SYSTEM += '请开放转写可见字形，不要从预设词表强制选择。原图模糊或无法确定时必须返回 needs_review: true，且 after_ocr 保持原 OCR。'

_NUM = '一二三四五六七八九十半'
_DOSE_UNIT = re.compile(r'[' + _NUM + r']雨|雨[' + _NUM + r']|[' + _NUM + r']丙|[錢钱分兩两][−\-]')
_DOSE_ORDER = re.compile(r'入各|各入|雨[' + _NUM + r']|[錢钱分片][' + _NUM + r']')
_XREF = re.compile(r'小見(?=.{0,8}(?:門|急驚))')


def _targeted_hits(block):
    text = block.text or ''
    hits = []
    for pattern, reason, score in ((_DOSE_UNIT, 'dose_unit_glyph_confusion', 220),
                                   (_DOSE_ORDER, 'dose_order_or_numeral_confusion', 200)):
        for match in pattern.finditer(text):
            start, end = match.span()
            if start and text[start-1] in _NUM and text[start] in '錢钱分片':
                continue
            if len(text) > 4 and (end != len(text) or not has_herb_entity(text[:start])):
                continue
            hits.append((reason, score, match.span()))
    if any(x in text for x in ('方見', '詳見', '卷')) or re.search(r'見.{0,12}門', text):
        hits.extend(('xref_jiazhu_glyph_confusion', 160, m.span()) for m in _XREF.finditer(text))
    result = []
    for reason, score, span in hits:
        bbox = None
        offset = 0
        segments = block.segments or []
        if ''.join(str(seg.get('text', '')) for seg in segments) == text:
            for seg in segments:
                segtext = seg.get('text', '')
                if offset <= span[0] and span[1] <= offset + len(segtext) and len(seg.get('bbox') or []) == 4:
                    bbox = list(seg['bbox'])
                    break
                offset += len(segtext)
        if bbox is None:
            x1, y1, x2, y2 = block.bbox
            if len(text) <= 4:
                bbox = list(block.bbox)
            else:
                height = y2 - y1
                bbox = [x1, max(y1, math.floor(y1 + height * span[0] / len(text)) - 6),
                        x2, min(y2, math.ceil(y1 + height * span[1] / len(text)) + 6)]
        result.append((reason, score, span, bbox))
    return result


def _evidence_hits(block, evidence):
    for item in evidence or []:
        if not isinstance(item, dict):
            continue
        status = ' '.join(str(item.get(k, '')) for k in ('status', 'reason', 'kind', 'error', 'evidence_status')).lower()
        if not any(x in status for x in ('conflict', 'fail', 'error', '冲突', '失败')):
            continue
        if block.line_id and block.line_id in (item.get('line_id'), item.get('parent_line_id')) or block.block_ref and block.block_ref in (item.get('block_ref'), item.get('parent_block_ref')):
            return True
        box = item.get('bbox') or item.get('main_bbox')
        if isinstance(box, (list, tuple)) and len(box) == 4:
            b = block.bbox
            if min(b[2], box[2]) > max(b[0], box[0]) and min(b[3], box[3]) > max(b[1], box[1]):
                return True
    return False


def select_vlm_candidates(blocks, image_shape, *, extra_line_ids=None, dual_track_evidence=None, dual_track_audit=None, max_per_page=4):
    if max_per_page < 0:
        raise ValueError('max_per_page must be nonnegative')
    paragraphs = [b for b in blocks if b.kind == 'paragraph']
    widths = [b.bbox[2] - b.bbox[0] for b in paragraphs if b.bbox[2] > b.bbox[0]]
    med = statistics.median(widths) if widths else 0
    extra = set(extra_line_ids or [])
    selected = []
    for i, b in enumerate(blocks):
        text = b.text or ''
        conf = float(b.conf or 0)
        reasons, score = [], 0
        if b.line_id in extra or b.block_ref in extra:
            reasons.append('herb_missing_dose_callback'); score += 1000
        if b.kind != 'paragraph':
            if reasons:
                selected.append({'block': b, 'line_id': b.line_id, 'block_ref': b.block_ref, 'bbox': list(b.bbox), 'trigger_reasons': reasons, 'priority_score': score, '_order': i})
            continue
        segment_types = {s.get(k) for s in b.segments or [] if isinstance(s, dict) for k in ('seg_type', 'kind', 'type', 'role', 'track') if isinstance(s.get(k), str)}
        dual_tracks = bool(segment_types & {'dual_right', 'dual_left'})
        single_track = 'single_track' in segment_types
        if (dual_tracks and conf < .92) or (single_track and conf < .86) or _evidence_hits(b, (dual_track_evidence or []) + (dual_track_audit or [])) or (med and b.bbox[2] - b.bbox[0] < .72 * med):
            reasons.append('jiazhu_or_ocr_anomaly'); score += 100
        uncommon = any(unicodedata.category(ch) in ('Co', 'Cn') or 0xf900 <= ord(ch) <= 0xfaff or 0x3400 <= ord(ch) < 0x4e00 or ch == '\ufffd' for ch in text)
        if _FORMULA_TITLE_RE.fullmatch(text.strip()) and (conf < .94 or uncommon or NOISE.search(text)):
            reasons.append('suspected_typo_formula_title'); score += 50
        if conf < .88 and has_herb_entity(text) and not UNITS.search(text):
            reasons.append('herb_missing_dose'); score += 40
        if conf < .78 or NOISE.search(text):
            reasons.append('low_confidence_or_noise'); score += 20
        hits = _targeted_hits(b)
        for reason, weight, _, _ in hits:
            if reason not in reasons:
                reasons.append(reason); score += weight
        if reasons:
            row = {'block': b, 'line_id': b.line_id, 'block_ref': b.block_ref, 'bbox': list(b.bbox), 'trigger_reasons': reasons, 'priority_score': score, '_order': i}
            if hits:
                _, _, row['focus_span'], row['focus_bbox'] = max(hits, key=lambda h: h[1])
            selected.append(row)
    selected.sort(key=lambda x: (-x['priority_score'], x['_order']))
    for row in selected:
        del row['_order']
    return selected[:max_per_page]


def crop_block_for_vlm(image, block, all_blocks, *, pad_x=8, pad_y=16):
    if min(pad_x, pad_y) < 0:
        raise ValueError('padding must be nonnegative')
    if not isinstance(image, Image.Image):
        # OpenCV pipeline images are BGR; channel order does not affect crop geometry.
        import cv2
        image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(image.shape) == 3 else image)
    w, h = image.size
    x1, y1, x2, y2 = block.bbox
    left, right = 0, w
    for nb in all_blocks:
        if nb is block or nb.kind != 'paragraph':
            continue
        a, c, d, e = nb.bbox
        if min(y2, e) <= max(y1, c):
            continue
        if d <= x1:
            left = max(left, math.ceil((d + x1) / 2))
        if a >= x2:
            right = min(right, math.floor((x2 + a) / 2))
    bounds = [max(left, 0, math.floor(x1-pad_x)), max(0, math.floor(y1-pad_y)), min(right, w, math.ceil(x2+pad_x)), min(h, math.ceil(y2+pad_y))]
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        raise ValueError('empty crop')
    data = io.BytesIO(); image.crop(bounds).save(data, format='PNG')
    return bounds, data.getvalue()


def crop_focus_for_vlm(image, focus_bbox, *, pad=6, scale=3):
    if pad < 0 or scale <= 0:
        raise ValueError('invalid focus crop parameters')
    if not isinstance(image, Image.Image):
        import cv2
        image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(image.shape) == 3 else image)
    x1, y1, x2, y2 = focus_bbox
    bounds = [max(0, math.floor(x1-pad)), max(0, math.floor(y1-pad)),
              min(image.width, math.ceil(x2+pad)), min(image.height, math.ceil(y2+pad))]
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        raise ValueError('empty focus crop')
    crop = image.crop(bounds)
    crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS)
    data = io.BytesIO(); crop.save(data, format='PNG')
    return bounds, data.getvalue()


def apply_vlm_guard(before_ocr, response_obj, *, min_conf=.70, focus_span=None, trigger_reasons=None):
    r = response_obj if isinstance(response_obj, dict) else {}
    after, conf = r.get('after_ocr'), r.get('confidence')
    reason = None
    if r.get('changed') is not True: reason = 'changed_not_true'
    elif r.get('needs_review') is not False: reason = 'needs_review_or_missing'
    elif isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(conf) or not min_conf <= conf <= 1: reason = 'invalid_or_low_confidence'
    elif not isinstance(after, str) or not after.strip(): reason = 'empty_or_multiline'
    elif any(s in after for s in ('不可辨','无法辨认','无法判断','模糊','原图','无法识别','无法确定','看不清','识别结果','以下是','这是','修正后','修改后','可能是','解释','说明','```','`','**','##')): reason = 'explanation_or_markdown'
    elif len(after) > max(3 * len(before_ocr) + 16, 48): reason = 'excessive_length'
    else:
        after = re.sub(r'\s+', '', after)
        before = re.sub(r'\s+', '', before_ocr)
        if not PUNCT.search(before):
            after = PUNCT.sub('', after)
        bc, ac = len(CJK.findall(before)), len(CJK.findall(after))
        if not after: reason = 'empty_or_multiline'
        elif after == before: reason = 'unchanged_text'
        elif bc in (2, 3, 4) and ((bc <= 3 and ac < bc) or (bc == 4 and ac < 2)): reason = 'short_block_truncation'
        elif bc in (2, 3, 4) and len(before) == bc and len(after) != ac: reason = 'cjk_ratio_drop_or_ascii_noise'
        elif focus_span is not None and bc >= 6 and (not after.startswith(before_ocr[:focus_span[0]]) or not after.endswith(before_ocr[focus_span[1]:])): reason = 'non_target_body_modified'
        elif bc >= 6 and len(NOISE.findall(before)) / max(len(before), 1) < .5 and len(after) < .45 * len(before): reason = 'excessive_truncation'
        elif normalize_text(after) == normalize_text(before): reason = 'variant_only'
        elif (Counter(NOISE.findall(after)) - Counter(NOISE.findall(before))) or ac == 0 or (ac / max(len(after), 1) < bc / max(len(before), 1) - .15 and ac / max(len(after), 1) < .75): reason = 'cjk_ratio_drop_or_ascii_noise'
    from difflib import SequenceMatcher
    proposed = after if isinstance(after, str) else before_ocr
    dose_chars = set('一二三四五六七八九十百千半兩两錢钱分厘銖铢升合斗枚粒片箇个斤盞盏雨入')
    mutation = any(set(before_ocr[i:j] + proposed[k:l]) & dose_chars for tag, i, j, k, l in SequenceMatcher(None, before_ocr, proposed).get_opcodes() if tag != 'equal')
    return {'applied_ocr': before_ocr if reason else after, 'applied': reason is None, 'fallback_reason': reason, 'dose_mutation': bool(mutation)}


def _connection():
    base = os.getenv('TCM_VLM_BASE_URL', '').strip()
    model = os.getenv('TCM_VLM_MODEL', '').strip()
    key = os.getenv('TCM_VLM_API_KEY', '').strip()
    try:
        url = urlsplit(base)
        valid = (url.scheme == 'https' or url.scheme == 'http' and url.hostname in ('127.0.0.1', 'localhost')) and url.hostname and not url.username and not url.password and not url.query and not url.fragment and url.port != 0
    except ValueError:
        valid = False
    return (base, model, key) if valid and model and key else None


def _atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.vlm_', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(obj, f, ensure_ascii=False); f.flush(); os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name): os.unlink(name)


def run_vlm_review(image, blocks, *, extra_line_ids=None, dual_track_evidence=None, dual_track_audit=None, max_per_page=4, pad_x=8, pad_y=16, min_conf=.70, timeout=60, workers=4, cache_dir=None, transport=None):
    shape = (image.height, image.width) if isinstance(image, Image.Image) else image.shape
    candidates = select_vlm_candidates(blocks, shape, extra_line_ids=extra_line_ids, dual_track_evidence=dual_track_evidence, dual_track_audit=dual_track_audit, max_per_page=max_per_page)
    if not candidates: return 'completed', []
    connection = _connection()
    if connection is None and transport is None:
        return 'skipped', [dict(line_id=c['line_id'], block_ref=c['block_ref'], bbox=c['bbox'], padded_bbox=None, trigger_reasons=c['trigger_reasons'], priority_score=c['priority_score'], before_ocr=c['block'].text, after_ocr=None, applied_ocr=c['block'].text, applied=False, fallback_reason='missing_or_invalid_configuration', confidence=None, cache_hit=False, latency_ms=0, prompt_tokens=0, completion_tokens=0, focus_bbox=c.get('focus_bbox'), focus_span=c.get('focus_span'), dual_image=False, dose_mutation=False) for c in candidates]
    base, model, key = connection or ('', os.getenv('TCM_VLM_MODEL', '').strip() or 'mock', '')
    cache = Path(cache_dir or CONFIG.ocr.vlm_review_cache_dir)
    if not cache.is_absolute(): cache = PROJECT_ROOT / cache
    def one(c):
        start = time.perf_counter(); b = c['block']; before = b.text
        row = dict(line_id=b.line_id, block_ref=b.block_ref, bbox=list(b.bbox), padded_bbox=None, trigger_reasons=c['trigger_reasons'], priority_score=c['priority_score'], before_ocr=before, after_ocr=None, applied_ocr=before, applied=False, fallback_reason=None, confidence=None, cache_hit=False, latency_ms=0, prompt_tokens=0, completion_tokens=0, focus_bbox=c.get('focus_bbox'), focus_span=c.get('focus_span'), dual_image=False, dose_mutation=False)
        try:
            bounds, raw = crop_block_for_vlm(image, b, blocks, pad_x=pad_x, pad_y=pad_y); row['padded_bbox'] = bounds
            digest = hashlib.sha256(raw).hexdigest()
            focus_raw = None
            if c.get('focus_bbox') is not None:
                _, focus_raw = crop_focus_for_vlm(image, c['focus_bbox'])
                row['dual_image'] = True
            focus_digest = hashlib.sha256(focus_raw).hexdigest() if focus_raw else None
            cache_key = hashlib.sha256(json.dumps([model, digest, focus_digest, c.get('focus_bbox'), before, c['trigger_reasons'], PROMPT_VERSION], ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
            path = cache / (cache_key + '.json')
            if path.exists():
                saved = json.loads(path.read_text(encoding='utf-8')); response = saved['response']; usage = saved.get('usage', {}); row['cache_hit'] = True
            else:
                payload = {'model': model, 'temperature': 0, 'response_format': {'type': 'json_object'}, 'messages': [{'role':'system','content':SYSTEM}, {'role':'user','content':[{'type':'text','text':'原 OCR 文本：'+before+'\n请输出规定 JSON。'}, {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(raw).decode('ascii')}}]}]}
                if focus_raw:
                    content = payload['messages'][1]['content']
                    content[0]['text'] += '\n第二张为重点区域放大图；重点核对原文位置 %s，按右起从上到下开放转写整列。' % (c['focus_span'],)
                    content.append({'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(focus_raw).decode('ascii')}})
                if transport is not None: result = transport(payload)
                else:
                    req = urllib.request.Request(base.rstrip('/')+'/chat/completions', data=json.dumps(payload, ensure_ascii=False).encode('utf-8'), headers={'Content-Type':'application/json','Authorization':'Bearer '+key}, method='POST')
                    with urllib.request.urlopen(req, timeout=timeout) as f: result = json.load(f)
                usage = result.get('usage', {})
                content = result['choices'][0]['message']['content'].strip()
                content = re.sub(r'^```(?:json)?\s*\n([\s\S]*?)\n```\s*$', r'\1', content, flags=re.I)
                response = json.loads(content)
                if not isinstance(response, dict): raise ValueError('response is not an object')
                _atomic_json(path, {'response':response, 'usage':usage})
            row.update(after_ocr=response.get('after_ocr'), confidence=response.get('confidence'), prompt_tokens=usage.get('prompt_tokens', 0), completion_tokens=usage.get('completion_tokens', 0))
            row.update(apply_vlm_guard(before, response, min_conf=min_conf, focus_span=c.get('focus_span'), trigger_reasons=c['trigger_reasons']))
        except Exception as exc:
            row['fallback_reason'] = 'request_or_response_error:' + type(exc).__name__
        row['latency_ms'] = round((time.perf_counter()-start)*1000, 2)
        return row
    with ThreadPoolExecutor(max_workers=workers) as pool:
        audits = list(pool.map(one, candidates))
    failures = sum((a['fallback_reason'] or '').startswith('request_or_response_error:') for a in audits)
    return ('failed' if failures == len(audits) else 'partial' if failures else 'completed'), audits
