import json
import base64
import io
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from app.schemas import Block
from ocr.vlm_review import apply_vlm_guard, run_vlm_review


def response(text):
    return {'after_ocr': text, 'changed': True, 'needs_review': False, 'confidence': .95}


class SegmentGuardTests(unittest.TestCase):
    def test_partial_boundary_deletions_require_review(self):
        segments = [{'text': '天地'}, {'text': '玄黃宇宙'}, {'text': '洪荒'}]
        before = ''.join(s['text'] for s in segments)
        for after in ('地玄黃宇宙洪荒', '玄黃宇宙洪荒', '天地玄黃宇宙洪'):
            with self.subTest(after=after):
                result = apply_vlm_guard(before, response(after), segments=segments)
                self.assertFalse(result['applied'])
                self.assertTrue(result['requires_manual_review'])
                self.assertEqual(result['fallback_reason'], 'boundary_segment_deleted_requires_review')
                self.assertEqual(result['applied_ocr'], before)
                self.assertEqual(result['proposed_ocr'], after)
        self.assertTrue(apply_vlm_guard(before, response('天人玄黃宇宙洪荒'),
                                        segments=segments)['applied'])
        bad_segments = [{'text': '天'}, {'text': '不匹配'}]
        self.assertTrue(apply_vlm_guard(before, response('地玄黃宇宙洪荒'),
                                        segments=bad_segments)['requires_manual_review'])
        self.assertTrue(apply_vlm_guard(before, response('天人玄黃宇宙洪荒'),
                                       segments=bad_segments)['applied'])

    def test_boundary_deletions_and_normal_edit(self):
        segments = [{'text': '天地'}, {'text': '玄黃宇宙'}, {'text': '洪荒'}]
        before = ''.join(s['text'] for s in segments)
        for after in ('玄黃宇宙洪荒', '天地玄黃宇宙'):
            result = apply_vlm_guard(before, response(after), segments=segments)
            self.assertFalse(result['applied'])
            self.assertTrue(result['requires_manual_review'])
            self.assertEqual(result['fallback_reason'], 'boundary_segment_deleted_requires_review')
            self.assertEqual(result['proposed_ocr'], after)
            self.assertEqual(result['applied_ocr'], before)
        self.assertTrue(apply_vlm_guard(before, response('天地玄黃宇宙洪蒙'), segments=segments)['applied'])
        malformed = apply_vlm_guard(before, response('玄黃宇宙洪荒'), segments=[{'text': '不匹配'}])
        self.assertFalse(malformed['applied'])
        self.assertTrue(malformed['requires_manual_review'])

    def test_dual_track_reversed(self):
        segments = [{'text': '天地'}, {'text': '玄黃', 'seg_type': 'dual_right'},
                    {'text': '宇宙', 'seg_type': 'dual_left'}, {'text': '洪荒'}]
        before = ''.join(s['text'] for s in segments)
        result = apply_vlm_guard(before, response('天地宇宙玄黃洪荒'), segments=segments)
        self.assertFalse(result['applied'])
        self.assertTrue(result['requires_manual_review'])
        self.assertEqual(result['fallback_reason'], 'dual_track_order_requires_review')

    def test_omitted_middle_and_shared_boundary_characters(self):
        for parts, after in [(['羌活', '款冬花', '玄黃'], '款冬花玄黃'),
                             (['天地', '玄黃', '宇宙'], '天地宇宙'),
                             (['甲乙', '乙丙', '丙丁'], '甲乙丙丁')]:
            segments = [{'text': part} for part in parts]
            result = apply_vlm_guard(''.join(parts), response(after), segments=segments)
            self.assertFalse(result['applied'])
            self.assertTrue(result['requires_manual_review'])

    def test_reversed_tracks_with_variant_glyph(self):
        segments = [{'text': '天地'}, {'text': '玄黃', 'seg_type': 'dual_right'},
                    {'text': '宇宙', 'seg_type': 'dual_left'}, {'text': '洪荒'}]
        result = apply_vlm_guard(''.join(s['text'] for s in segments),
                                 response('天地宇宙玄黄洪荒'), segments=segments)
        self.assertEqual(result['fallback_reason'], 'dual_track_order_requires_review')
        self.assertTrue(result['requires_manual_review'])

    def test_rejected_text_never_becomes_manual_candidate(self):
        segments = [{'text': '天地'}, {'text': '玄黃'}, {'text': '宇宙'}]
        before = ''.join(s['text'] for s in segments)
        for reply, reason in [(response('天地宇宙**'), 'explanation_or_markdown'),
                              ({**response('天地宇宙'), 'confidence': .1}, 'invalid_or_low_confidence')]:
            result = apply_vlm_guard(before, reply, segments=segments)
            self.assertEqual(result['fallback_reason'], reason)
            self.assertFalse(result['applied'])
            self.assertFalse(result['requires_manual_review'])
            self.assertIsNone(result['proposed_ocr'])

    def test_dose_change_requires_review(self):
        result = apply_vlm_guard('天地二錢宇宙', response('天地三錢宇宙'))
        self.assertEqual(result['fallback_reason'], 'dose_mutation_requires_review')
        self.assertTrue(result['requires_manual_review'])

    def test_omission_candidate_receives_focus_image(self):
        block = Block(page_id='p', line_id='a', text='天地玄黃', bbox=[20, 10, 40, 90], conf=.9)
        candidate = {'block': block, 'line_id': block.line_id, 'block_ref': block.block_ref,
                     'bbox': block.bbox, 'trigger_reasons': ['llm_suspect_omission'],
                     'priority_score': 180, 'expand_for_omission': True}
        calls = []
        def transport(payload):
            calls.append(payload)
            return {'choices': [{'message': {'content': json.dumps(response('天地玄黃'), ensure_ascii=False)}}]}
        with tempfile.TemporaryDirectory() as tmp, patch('ocr.vlm_review.select_vlm_candidates', return_value=[candidate]):
            _, rows = run_vlm_review(Image.new('RGB', (100, 100)), [block], cache_dir=tmp, transport=transport)
        self.assertTrue(rows[0]['dual_image'])
        self.assertEqual(rows[0]['focus_bbox'], block.bbox)
        self.assertEqual(len(calls[0]['messages'][1]['content']), 3)

    def test_long_omission_views_use_local_segment_ends(self):
        segments = [{'text': '天地', 'bbox': [20, 10, 40, 210]},
                    {'text': '玄黃', 'bbox': [20, 2700, 40, 2990]}]
        block = Block(page_id='p', line_id='a', text='天地玄黃', bbox=[20, 10, 40, 2990], conf=.9, segments=segments)
        candidate = {'block': block, 'line_id': block.line_id, 'block_ref': block.block_ref,
                     'bbox': block.bbox, 'trigger_reasons': ['llm_suspect_omission'],
                     'priority_score': 180, 'expand_for_omission': True}
        calls = []
        def transport(payload):
            calls.append(payload)
            return {'choices': [{'message': {'content': json.dumps(response('天地玄黃'), ensure_ascii=False)}}]}
        with tempfile.TemporaryDirectory() as tmp, patch('ocr.vlm_review.select_vlm_candidates', return_value=[candidate]):
            _, rows = run_vlm_review(Image.new('RGB', (100, 3000)), [block], cache_dir=tmp, transport=transport)
        self.assertEqual(len(rows[0]['focus_bboxes']), 2)
        self.assertEqual(rows[0]['focus_bboxes'][0][1], 10)
        self.assertEqual(rows[0]['focus_bboxes'][1][3], 2990)
        for item in calls[0]['messages'][1]['content'][2:]:
            raw = base64.b64decode(item['image_url']['url'].split(',', 1)[1])
            self.assertLessEqual(Image.open(io.BytesIO(raw)).height, (160 + 12) * 3)


if __name__ == '__main__':
    unittest.main()
