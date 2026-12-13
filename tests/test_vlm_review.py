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
    def test_suspects_crop_and_blind_guard(self):
        b = block('target', '甘草一錢', [30, 60, 50, 100], .99)
        b.kind = 'title'
        left = block('left', '普通', [10, 60, 20, 100], .99)
        right = block('right', '普通', [54, 60, 64, 100], .99)
        suspects = [{'line_id': 'target', 'kind': 'typo', 'suggested_text': '锚定文本'},
                    {'block_ref': b.block_ref, 'kind': 'omission'}]
        row = select_vlm_candidates([left, b, right], (200, 100), extra_suspects=suspects)[0]
        self.assertEqual(row['priority_score'], 330)
        self.assertTrue(row['expand_for_omission'])
        self.assertEqual(set(row['trigger_reasons']), {'llm_suspect_ocr', 'llm_suspect_omission'})
        image = Image.new('RGB', (100, 200))
        bounds, _ = crop_block_for_vlm(image, b, [left, b, right], expand_for_omission=True)
        self.assertEqual(bounds, [25, 20, 52, 140])
        calls = []
        def send(payload):
            calls.append(payload)
            return transport_result({'transcript': '甘草二錢', 'needs_review': False, 'confidence': .9})
        with writable_tempdir() as tmp:
            _, audit = run_vlm_review(image, [left, b, right], extra_suspects=suspects,
                                      prompt_mode='blind_compare', cache_dir=tmp, transport=send)
            serialized = json.dumps(calls[0], ensure_ascii=False)
            self.assertNotIn(b.text, serialized)
            self.assertNotIn('原 OCR 文本', serialized)
            self.assertNotIn('锚定文本', serialized)
            self.assertEqual(audit[0]['fallback_reason'], 'dose_mutation_requires_review')
            self.assertTrue(audit[0]['expand_for_omission'])
            self.assertTrue(audit[0]['requires_manual_review'])
            run_vlm_review(image, [left, b, right], extra_suspects=suspects,
                           cache_dir=tmp, transport=send)
            self.assertEqual(len(calls), 2)
        with self.assertRaises(ValueError):
            run_vlm_review(image, [], prompt_mode='bad')

    def test_ab_guardrails(self):
        from tools.eval_vlm_suspect_ab import compare_vlm_arms, render_ab_report
        from copy import deepcopy
        baseline = {scope: {'indication': {'f1': .8}, 'composition': {'f1': .7}}
                    for scope in ('end_to_end', 'in_ocr')}
        baseline['added_wrong'] = 1
        candidate = deepcopy(baseline)
        self.assertTrue(compare_vlm_arms(baseline, candidate)['guardrail_passed'])
        candidate['in_ocr']['indication']['f1'] = .7
        self.assertFalse(compare_vlm_arms(baseline, candidate)['guardrail_passed'])
        candidate = deepcopy(baseline); candidate['added_wrong'] = 2
        report = compare_vlm_arms(baseline, candidate)
        self.assertFalse(report['guardrail_passed'])
        self.assertIn('added_wrong_increase', render_ab_report(report))

    def test_clean_short_title_competes_with_split_disagreement(self):
        title = block('title', '通關散', [0, 0, 25, 85], .8796)
        title.text_original = title.text
        split = block('split', '土寓巴海不止', [40, 0, 76, 100], .94)
        split.text_original = '吐瀉不止'
        split.segments = [{'seg_type': 'dual_left', 'conf': .3985}]
        normal = block('normal', '正文', [90, 0, 126, 50], .98)
        rows = select_vlm_candidates([title, split, normal], (100, 130))
        self.assertEqual([row['line_id'] for row in rows], ['split'])
        title.conf = .68
        self.assertTrue(select_vlm_candidates([title], (100, 130)))

    def test_recover_false_split_only_with_matching_baseline(self):
        for baseline, expected in [('吐瀉不止摇頭', True), ('吐血不止摇頭', False)]:
            with self.subTest(baseline=baseline):
                b = block(text='土寓巴海不止摇頭')
                b.text_original = baseline
                b.segments = [
                    dict(seg_type='dual_right', group_id='g', text='土寓', bbox=[16, 0, 30, 50], conf=.76),
                    dict(seg_type='dual_left', group_id='g', text='巴海', bbox=[1, 0, 16, 50], conf=.40),
                    dict(seg_type='large', text='不止摇頭', bbox=[1, 51, 30, 100]),
                ]
                review = dict(block_ref=b.block_ref, applied=True, before_ocr=b.text, applied_ocr='吐瀉不止搖頭')
                pipeline._apply_vlm_audit([b], [review])
                self.assertEqual(review['applied'], expected)
                self.assertEqual(''.join(s['text'] for s in b.segments), b.text)
                self.assertEqual(b.text_original, baseline)
                if expected:
                    self.assertEqual(b.segments[0]['bbox'], [1, 0, 30, 50])
                    self.assertEqual(b.text, '吐瀉不止搖頭')
                else:
                    self.assertEqual(len(b.segments), 3)

    def test_vlm_connection_status(self):
        from ocr.vlm_review import vlm_connection_status
        for base, model, key, configured, local in [
            ('', '', '', False, False), ('http://example.com', 'm', 'secret-key', False, False),
            ('https://example.com/v1', 'cloud', 'secret-key', True, False),
            ('http://127.0.0.1:11434/v1', 'local', 'secret-key', True, True),
        ]:
            with self.subTest(base=base), patch.dict(os.environ, {
                'TCM_VLM_BASE_URL': base, 'TCM_VLM_MODEL': model, 'TCM_VLM_API_KEY': key
            }):
                result = vlm_connection_status()
                self.assertEqual(set(result), {'configured', 'model', 'is_local', 'note'})
                self.assertEqual((result['configured'], result['is_local']), (configured, local))
                self.assertEqual(result['model'], model if configured else '')
                self.assertNotIn('secret-key', json.dumps(result, ensure_ascii=False))

    def test_review_ocr_with_vlm_on_demand(self):
        b = block(text='甘草凡列')
        b.segments = [{'text': '甘草'}, {'text': '凡列'}]
        b.text_original = '原始基线'
        original = OCRResult(page_id='p', blocks=[b], source_hash='old')
        snapshot = original.to_dict()
        with writable_tempdir() as tmp:
            img_path = str(Path(tmp) / 'page.png')
            Image.new('RGB', (100, 100), 'white').save(img_path)
            cfg = replace(pipeline.CONFIG.ocr, vlm_review_enabled=False, vlm_review_cache_dir=tmp)
            with patch.object(pipeline, 'CONFIG', replace(pipeline.CONFIG, ocr=cfg)), patch.dict(os.environ, {
                'TCM_VLM_BASE_URL': '', 'TCM_VLM_MODEL': '', 'TCM_VLM_API_KEY': ''
            }):
                reviewed = pipeline.review_ocr_with_vlm(original, img_path, transport=lambda p: transport_result(response('甘草凡例')))
                self.assertEqual(reviewed.blocks[0].text, '甘草凡例')
                self.assertEqual(''.join(x['text'] for x in reviewed.blocks[0].segments), '甘草凡例')
                self.assertTrue(reviewed.blocks[0].segments[1]['vlm_reviewed'])
                self.assertEqual(reviewed.blocks[0].text_original, '原始基线')
                self.assertNotEqual(reviewed.blocks[0].source_hash, b.source_hash)
                self.assertNotEqual(reviewed.source_hash, original.source_hash)
                self.assertIn('核验 1 块，采纳 1 块', reviewed.notes[-1])
                self.assertEqual(original.to_dict(), snapshot)
                safe = OCRResult(page_id='p', blocks=[block(text='普通文字', conf=.99)])
                no_candidates = pipeline.review_ocr_with_vlm(safe, img_path)
                self.assertEqual((no_candidates.vlm_review_status, no_candidates.vlm_review_audit), ('completed', []))
                self.assertEqual(no_candidates.blocks[0].text, safe.blocks[0].text)
                bad = OCRResult(page_id='p', blocks=[block(text='甘草凡列')])
                bad.blocks[0].segments = [{'text': '不匹配'}]
                fallback = pipeline.review_ocr_with_vlm(bad, img_path, transport=lambda p: transport_result(response('甘草凡例')))
                self.assertEqual(fallback.vlm_review_audit[0]['fallback_reason'], 'segment_alignment_failed')
                self.assertEqual(fallback.blocks[0].text, bad.blocks[0].text)
                skipped = pipeline.review_ocr_with_vlm(original, img_path)
                self.assertEqual(skipped.vlm_review_status, 'skipped')
                self.assertEqual(skipped.blocks[0].text, b.text)
                with self.assertRaisesRegex(ValueError, 'image unavailable'):
                    pipeline.review_ocr_with_vlm(original, str(Path(tmp) / 'missing.png'))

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
        displaced=apply_vlm_guard('甘草黃芩', response('甘草黃連'))
        self.assertFalse(displaced['applied'])
        self.assertTrue(displaced['requires_manual_review'])
        self.assertTrue(apply_vlm_guard('凡列小見', response('凡列小兒'))['applied'])

    def test_manual_review_grading(self):
        for before, after in [('二雨', '二兩'), ('雨二', '二兩'), ('雨三', '三兩'), ('入各', '各八'), ('各入', '各八'), ('五务', '五分')]:
            with self.subTest(before=before):
                result = apply_vlm_guard(before, response(after))
                self.assertTrue(result['applied'])
                self.assertTrue(result['dose_mutation'])
                self.assertFalse(result['requires_manual_review'])
        for before, after, reason in [('甘草三錢', '甘草二錢', 'dose_mutation_requires_review'),
                                      ('甘草一斤', '甘草一盞', 'dose_mutation_requires_review'),
                                      ('甘草', '甘草桂枝', 'herb_insertion_requires_review')]:
            with self.subTest(before=before):
                result = apply_vlm_guard(before, response(after))
                self.assertFalse(result['applied'])
                self.assertEqual(result['applied_ocr'], before)
                self.assertEqual(result['fallback_reason'], reason)
                self.assertTrue(result['requires_manual_review'])
                self.assertEqual(result['proposed_ocr'], after)
        displaced=apply_vlm_guard('甘草黃芩', response('甘草黃連'))
        self.assertFalse(displaced['applied'])
        self.assertTrue(displaced['requires_manual_review'])
        self.assertTrue(apply_vlm_guard('凡列小見', response('凡列小兒'))['applied'])
        self.assertTrue(apply_vlm_guard('甘草三錢', response('甘草二錢'), allow_dose_mutation=True)['applied'])

    def test_guard_punctuation(self):
        unchanged = apply_vlm_guard('甘草黃芩', response('甘草，黃芩。'))
        self.assertFalse(unchanged['applied'])
        self.assertEqual(unchanged['fallback_reason'], 'unchanged_text')

        variant = apply_vlm_guard('甘草三錢', response('甘草三钱。'))
        self.assertFalse(variant['applied'])
        self.assertEqual(variant['fallback_reason'], 'variant_only')

        corrected = apply_vlm_guard('甘草凡列', response('甘草，凡例。'))
        self.assertTrue(corrected['applied'])
        self.assertEqual(corrected['applied_ocr'], '甘草凡例')

        existing = apply_vlm_guard('甘草，凡列', response('甘草，凡例。'))
        self.assertTrue(existing['applied'])
        self.assertEqual(existing['applied_ocr'], '甘草，凡例。')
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
        im = Image.new('RGB', (100, 100)); b = block(text='甘草凡列'); calls = []
        def mock(payload):
            calls.append(payload); return transport_result(response('甘草凡例'))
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
