import json
import io
import os
from dataclasses import replace
from pathlib import Path
import socket
import tempfile
import shutil
import uuid
from contextlib import contextmanager
import unittest
from unittest.mock import patch

from PIL import Image
from app.schemas import Block, OCRResult
from ocr import pipeline
from ocr.vlm_review import apply_vlm_guard, crop_block_for_vlm, run_vlm_review, select_vlm_candidates


@contextmanager
def writable_tempdir():
    # Windows sandbox denies access to tempfile.mkdtemp's restrictive ACL.
    path = Path(tempfile.gettempdir()) / ('vlm_test_' + uuid.uuid4().hex)
    path.mkdir()
    try:
        yield str(path)
    finally:
        shutil.rmtree(path)


def block(line='a', text='甘草黃芩', bbox=None, conf=.6):
    return Block(page_id='p', line_id=line, text=text, bbox=bbox or [20, 10, 30, 90], conf=conf)


def response(text):
    return {'after_ocr': text, 'changed': True, 'needs_review': False, 'confidence': .9}


def transport_result(obj):
    return {'choices': [{'message': {'content': json.dumps(obj, ensure_ascii=False)}}], 'usage': {'prompt_tokens': 2, 'completion_tokens': 3}}


class VlmReviewTests(unittest.TestCase):
    def test_targeted_triggers_and_focus(self):
        b = block(text='雨二', bbox=[10, 10, 40, 70], conf=.99)
        row = select_vlm_candidates([b], (1200, 100))[0]
        self.assertIn('dose_unit_glyph_confusion', row['trigger_reasons'])
        self.assertIn('dose_order_or_numeral_confusion', row['trigger_reasons'])
        self.assertEqual((row['focus_bbox'], row['focus_span']), (b.bbox, (0, 2)))
        b = block(text='白芍人參半夏石膏麥冬入各', bbox=[10, 0, 40, 1156], conf=.99)
        row = select_vlm_candidates([b], (1200, 100))[0]
        self.assertIn('dose_order_or_numeral_confusion', row['trigger_reasons'])
        self.assertEqual(row['focus_span'], (len(b.text)-2, len(b.text)))
        self.assertGreater(row['focus_bbox'][1], 800)
        b = block(text='亦權宜之用方見小見急驚門', conf=.99)
        b.segments = [{'seg_type':'large', 'text':'亦權宜之用', 'bbox':[10, 0, 40, 40]},
                      {'seg_type':'dual_right', 'text':'方見小見急驚門', 'bbox':[25, 40, 40, 90]}]
        row = select_vlm_candidates([b], (100, 100))[0]
        self.assertIn('xref_jiazhu_glyph_confusion', row['trigger_reasons'])
        self.assertEqual(row['focus_bbox'], [25, 40, 40, 90])
        self.assertEqual(b.text[slice(*row['focus_span'])], '小見')
        for text in ['雨水', '雨後', '為末入藥溫服', '方見本門', '二兩', '各八', '小兒', '方見小兒急驚門', '一錢二分', '三分五厘', '二兩五錢']:
            with self.subTest(text=text):
                rows = select_vlm_candidates([block(text=text, conf=.99)], (100, 100))
                self.assertFalse(any('glyph_confusion' in r or r == 'dose_order_or_numeral_confusion' for row in rows for r in row['trigger_reasons']))

    def test_focus_guard_and_mutation(self):
        self.assertEqual(apply_vlm_guard('雨二', response('二'))['fallback_reason'], 'short_block_truncation')
        self.assertFalse(apply_vlm_guard('雨二', response('不可辨二'))['applied'])
        r = response('二兩'); r['needs_review'] = True
        self.assertFalse(apply_vlm_guard('雨二', r)['applied'])
        self.assertTrue(apply_vlm_guard('雨二', response('二兩'))['dose_mutation'])
        self.assertFalse(apply_vlm_guard('方見小見', response('方見小兒'))['dose_mutation'])
        before = '白芍人參半夏石膏麥冬入各'
        r = apply_vlm_guard(before, response('人參半夏石膏麥冬各八'), focus_span=(len(before)-2, len(before)))
        self.assertEqual(r['fallback_reason'], 'non_target_body_modified')

    def test_dual_images_and_cache_inputs(self):
        image = Image.new('RGB', (100, 100), 'white'); b = block(text='雨二', conf=.99)
        calls = []
        def send(payload):
            calls.append(payload); return transport_result(response('二兩'))
        with writable_tempdir() as tmp:
            _, first = run_vlm_review(image, [b], cache_dir=tmp, transport=send)
            _, cached = run_vlm_review(image, [b], cache_dir=tmp, transport=send)
            self.assertTrue(first[0]['dual_image']); self.assertTrue(cached[0]['cache_hit'])
            content = calls[0]['messages'][1]['content']
            images = [item for item in content if item['type'] == 'image_url']
            self.assertEqual(len(images), 2)
            import base64
            focused = Image.open(io.BytesIO(base64.b64decode(images[1]['image_url']['url'].split(',')[1])))
            self.assertEqual(focused.size, (66, 276))
            with patch('ocr.vlm_review.crop_focus_for_vlm', return_value=([0, 0, 1, 1], b'changed')):
                run_vlm_review(image, [b], cache_dir=tmp, transport=send)
            with patch('ocr.vlm_review.PROMPT_VERSION', 'another-version'):
                run_vlm_review(image, [b], cache_dir=tmp, transport=send)
            self.assertEqual(len(calls), 3)

    def test_pipeline_segment_sync_and_unsafe_alignment(self):
        b = block(text='亦權宜之用方見小見急驚門')
        b.segments = [{'text':'亦權宜之用'}, {'text':'方見小見急驚門', 'seg_type':'dual_right'}]
        cfg = replace(pipeline.CONFIG.ocr, vlm_review_enabled=True)
        review = {'line_id':'a', 'block_ref':b.block_ref, 'before_ocr':b.text, 'applied_ocr':'亦權宜之用方見小兒急驚門', 'applied':True}
        with patch.object(pipeline, 'CONFIG', replace(pipeline.CONFIG, ocr=cfg)), patch('ocr.vertical.imread_unicode', return_value=Image.new('RGB', (100,100))), patch('ocr.vlm_review.run_vlm_review', return_value=('completed', [review])):
            updated, fields = pipeline._apply_vlm_review('unused', [b], {})
        self.assertEqual(''.join(s['text'] for s in updated[0].segments), updated[0].text)
        self.assertTrue(updated[0].segments[1]['vlm_reviewed'])
        self.assertEqual(updated[0].segments[1]['text_norm'], pipeline.normalize.normalize_text('方見小兒急驚門'))
        b.segments[0]['text'] = '不匹配'
        with patch.object(pipeline, 'CONFIG', replace(pipeline.CONFIG, ocr=cfg)), patch('ocr.vertical.imread_unicode', return_value=Image.new('RGB', (100,100))), patch('ocr.vlm_review.run_vlm_review', return_value=('completed', [review])):
            updated, fields = pipeline._apply_vlm_review('unused', [b], {})
        self.assertEqual(updated[0].text, b.text)
        self.assertEqual(fields['vlm_review_audit'][0]['fallback_reason'], 'segment_alignment_failed')
    def test_guard_cases(self):
        before = '甘草黃芩人參白术'
        cases = [({'changed': False}, 'changed_not_true'), ({'needs_review': True}, 'needs_review_or_missing'), ({'confidence': .4}, 'invalid_or_low_confidence'), ({'confidence': True}, 'invalid_or_low_confidence'), ({'confidence': float('nan')}, 'invalid_or_low_confidence'), ({'after_ocr': '解释：这是甘草'}, 'explanation_or_markdown'), ({'after_ocr': '```甘草```'}, 'explanation_or_markdown'), ({'after_ocr': '甘' * 100}, 'excessive_length'), ({'after_ocr': '甘草'}, 'excessive_truncation'), ({'after_ocr': '甘草黃芩人參白术A'}, 'cjk_ratio_drop_or_ascii_noise'), ({'after_ocr': '！！！！！！！！'}, 'empty_or_multiline')]
        for change, reason in cases:
            with self.subTest(reason=reason, change=change):
                r = response('甘草黃芩人參白朮'); r.update(change)
                got = apply_vlm_guard(before, r)
                self.assertFalse(got['applied']); self.assertEqual(got['fallback_reason'], reason); self.assertEqual(got['applied_ocr'], before)
        self.assertEqual(apply_vlm_guard('甘草兩錢', response('甘草两钱'))['fallback_reason'], 'variant_only')
        self.assertTrue(apply_vlm_guard('甘草黃芩', response('甘草黃連'))['applied'])

    def test_guard_punctuation(self):
        unchanged = apply_vlm_guard('甘草黃芩', response('甘草，黃芩。'))
        self.assertFalse(unchanged['applied'])
        self.assertEqual(unchanged['fallback_reason'], 'unchanged_text')

        variant = apply_vlm_guard('甘草三錢', response('甘草三钱。'))
        self.assertFalse(variant['applied'])
        self.assertEqual(variant['fallback_reason'], 'variant_only')

        corrected = apply_vlm_guard('甘草黃芩', response('甘草，黃连。'))
        self.assertTrue(corrected['applied'])
        self.assertEqual(corrected['applied_ocr'], '甘草黃连')

        existing = apply_vlm_guard('甘草，黃芩', response('甘草，黃连。'))
        self.assertTrue(existing['applied'])
        self.assertEqual(existing['applied_ocr'], '甘草，黃连。')
        self.assertEqual(apply_vlm_guard('甘草', response('，。'))['fallback_reason'], 'empty_or_multiline')

    def test_crop_neighbours(self):
        center = block(bbox=[20, 10, 30, 90]); left = block('l', bbox=[8, 10, 18, 90]); right = block('r', bbox=[32, 10, 42, 90])
        bounds, png = crop_block_for_vlm(Image.new('RGB', (60, 100)), center, [left, center, right], pad_x=20)
        self.assertEqual(bounds, [19, 0, 31, 100]); self.assertTrue(png.startswith(b'\x89PNG'))

    def test_selection_and_limit(self):
        a = block('a', '普通文字', [0, 0, 20, 80], .3)
        b = block('b', '甘草黃芩', [30, 0, 50, 80], .6)
        c = block('c', '正常文字', [60, 0, 80, 80], .99)
        rows = select_vlm_candidates([a, b, c], (100, 100), extra_line_ids=['c'], max_per_page=2)
        self.assertEqual(len(rows), 2); self.assertEqual(rows[0]['line_id'], 'c'); self.assertGreater(rows[0]['priority_score'], rows[1]['priority_score'])
        a.segments = [{'seg_type': 'dual_right'}]
        self.assertIn('jiazhu_or_ocr_anomaly', select_vlm_candidates([a], (100, 100))[0]['trigger_reasons'])

    def test_track_confidence_thresholds(self):
        for track, confidence, expected in [('dual_right', .85, True), ('dual_right', .95, False),
                                             ('dual_left', .91, True), ('dual_left', .92, False),
                                             ('single_track', .85, True), ('single_track', .86, False)]:
            with self.subTest(track=track, confidence=confidence):
                b = block(text='普通文字', conf=confidence)
                b.segments = [{'seg_type': track}]
                rows = select_vlm_candidates([b], (100, 100))
                reasons = [reason for row in rows for reason in row['trigger_reasons']]
                self.assertEqual('jiazhu_or_ocr_anomaly' in reasons, expected)

    def test_cache_and_errors(self):
        im = Image.new('RGB', (100, 100)); b = block(); calls = []
        def mock(payload):
            calls.append(payload); return transport_result(response('甘草黃連'))
        with writable_tempdir() as tmp:
            status, first = run_vlm_review(im, [b], cache_dir=tmp, transport=mock)
            status2, second = run_vlm_review(im, [b], cache_dir=tmp, transport=mock)
            self.assertEqual((status, status2), ('completed', 'completed')); self.assertEqual(len(calls), 1)
            self.assertFalse(first[0]['cache_hit']); self.assertTrue(second[0]['cache_hit']); self.assertTrue(second[0]['applied'])
        for fn, error in [(lambda p: {'choices':[{'message':{'content':'{'}}]}, 'JSONDecodeError'), (lambda p: (_ for _ in ()).throw(TimeoutError()), 'TimeoutError')]:
            with writable_tempdir() as tmp:
                status, audit = run_vlm_review(im, [b], cache_dir=tmp, transport=fn)
                self.assertEqual(status, 'failed'); self.assertEqual(audit[0]['fallback_reason'], 'request_or_response_error:' + error); self.assertFalse(audit[0]['applied'])

    def test_missing_config(self):
        with patch.dict(os.environ, {'TCM_VLM_BASE_URL': 'http://example.com', 'TCM_VLM_MODEL':'m', 'TCM_VLM_API_KEY':'x'}):
            status, audit = run_vlm_review(Image.new('RGB', (100, 100)), [block()])
            self.assertEqual(status, 'skipped'); self.assertFalse(audit[0]['applied'])

    def test_pipeline_contract(self):
        b = block(); b.text_original = ''; cfg = replace(pipeline.CONFIG.ocr, vlm_review_enabled=True)
        self.assertFalse(b.text_original)
        review = {'line_id':'a', 'block_ref':b.block_ref, 'before_ocr':b.text, 'applied_ocr':'甘草黃連', 'applied':True}
        with patch.object(pipeline, 'CONFIG', replace(pipeline.CONFIG, ocr=cfg)), patch('ocr.vertical.imread_unicode', return_value=Image.new('RGB', (100,100))), patch('ocr.vlm_review.run_vlm_review', return_value=('completed', [review])):
            updated, fields = pipeline._apply_vlm_review('unused', [b], {})
            b.text_original = '原始識別文本'
            preserved, _ = pipeline._apply_vlm_review('unused', [b], {})
        self.assertEqual(updated[0].text_original, b.text); self.assertEqual(updated[0].text, '甘草黃連'); self.assertNotEqual(updated[0].source_hash, b.source_hash)
        self.assertEqual(preserved[0].text_original, '原始識別文本'); self.assertEqual(preserved[0].text, '甘草黃連')
        result = OCRResult(page_id='p', blocks=updated, **fields)
        self.assertEqual(OCRResult.from_dict(result.to_dict()).to_dict(), result.to_dict())
        old = result.to_dict(); old.pop('vlm_review_status'); old.pop('vlm_review_audit')
        loaded = OCRResult.from_dict(old); self.assertEqual(loaded.vlm_review_status, 'not_run'); self.assertIsNone(loaded.vlm_review_audit)

    def test_disabled_offline(self):
        cfg = replace(pipeline.CONFIG.ocr, vlm_review_enabled=False)
        with patch.object(pipeline, 'CONFIG', replace(pipeline.CONFIG, ocr=cfg)), patch.object(socket, 'socket', side_effect=AssertionError('network')), patch.object(socket, 'create_connection', side_effect=AssertionError('network')):
            with patch.object(pipeline, '_apply_vlm_review', side_effect=lambda path, blocks, dual: (blocks, {'vlm_review_status':'not_run','vlm_review_audit':None})):
                baseline = pipeline.run_ocr('', page_id='test', backend='stub').to_dict()
            actual = pipeline.run_ocr('', page_id='test', backend='stub').to_dict()
        baseline.pop('created_at'); actual.pop('created_at')
        self.assertEqual(json.dumps(baseline, ensure_ascii=False, sort_keys=True), json.dumps(actual, ensure_ascii=False, sort_keys=True))
        self.assertEqual(actual['vlm_review_status'], 'not_run'); self.assertIsNone(actual['vlm_review_audit'])


if __name__ == '__main__': unittest.main()
