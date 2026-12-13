"""Optional, offline regression against the original QXLF page images.

Set TCM_QXLF_PAGE8 and/or TCM_QXLF_PAGE9 to opt in. Local OCR models must
already be installed; missing images are skipped, but OCR fallback is a failure.
"""

import os
import re
import socket
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch


_VARIANTS = str.maketrans({
    '鳖': '鼈', '鱉': '鼈', '龞': '鼈', '参': '參', '当': '當',
    '归': '歸', '黄': '黃', '钱': '錢',
})


def _text(value):
    return re.sub(r'[^\u3400-\u9fff]', '', value.translate(_VARIANTS))


def _response(value):
    return {'after_ocr': value, 'changed': True, 'needs_review': False,
            'confidence': 0.99}


class RealRecoveryTests(unittest.TestCase):
    @staticmethod
    def _run(env_name):
        path = os.environ.get(env_name, '').strip()
        if not path:
            raise unittest.SkipTest(f'{env_name} is not set to an original page image')
        if not Path(path).is_file():
            raise AssertionError(f'{env_name} image does not exist: {path}')

        import app.main  # Install the same review wrapper used by the application.
        from ocr import frame, pipeline, recognize

        config = replace(pipeline.CONFIG, ocr=replace(
            pipeline.CONFIG.ocr, vlm_review_enabled=False, dual_track_crop_dir='',
            det_backend='ndlocr_deimv2', col_seg_jiazhu=True,
            deim_jiazhu_pair=True))
        with patch.object(pipeline, 'CONFIG', config), \
             patch.object(recognize, 'CONFIG', config), \
             patch.object(frame, 'CONFIG', config), \
             patch.object(pipeline, '_write_review_queue', return_value='disabled'), \
             patch.object(pipeline.correct, 'write_trace', return_value='disabled'), \
             patch.object(socket, 'create_connection', side_effect=RuntimeError('network disabled')), \
             patch.object(socket.socket, 'connect', side_effect=RuntimeError('network disabled')), \
             patch.object(socket.socket, 'connect_ex', side_effect=RuntimeError('network disabled')):
            result = pipeline.run_ocr(path)
        if result.is_demo or not result.model_loaded:
            raise AssertionError(f'Real OCR unavailable: {result.notes}')
        return result

    def test_app_review_entry_accepts_detection_argument(self):
        import app.main as main
        from ocr import pipeline

        config = replace(pipeline.CONFIG, ocr=replace(
            pipeline.CONFIG.ocr, vlm_review_enabled=False))
        blocks = []
        with patch.object(pipeline, 'CONFIG', config):
            for args in (('image', blocks, {}),
                         ('image', blocks, {}, [{'sentinel': True}])):
                returned, review = main._apply_vlm_for_request(*args)
                self.assertIs(returned, blocks)
                self.assertEqual(review['vlm_review_status'], 'not_run')
                self.assertIsNone(review['vlm_review_audit'])

    def _column(self, result, x):
        columns = {}
        for block in result.blocks:
            if block.col_id >= 0 and block.bbox:
                columns.setdefault(block.col_id, []).append(block)
        self.assertTrue(columns, 'No OCR columns')
        def distance(blocks):
            return min(abs((b.bbox[0] + b.bbox[2]) / 2 - x) for b in blocks)
        col_id, blocks = min(columns.items(), key=lambda item: distance(item[1]))
        self.assertLessEqual(distance(blocks), 100, (x, [(b.bbox, b.text) for b in blocks]))
        return col_id, sorted(blocks, key=lambda b: b.bbox[1])

    def test_page8_columns_and_coverage(self):
        result = self._run('TCM_QXLF_PAGE8')
        right_id, right = self._column(result, 3500)
        middle_id, middle = self._column(result, 3350)
        left_id, left = self._column(result, 840)
        self.assertEqual(len({right_id, middle_id, left_id}), 3)
        self.assertLessEqual(min(b.bbox[1] for b in right), 1055 + 20)
        self.assertGreaterEqual(max(b.bbox[3] for b in right), 3170 - 20)
        self.assertGreaterEqual(max(b.bbox[3] for b in middle), 3290 - 20)
        for blocks, herbs in ((right, ('鼈甲', '人參', '當歸')),
                              (middle, ('紫苑', '半夏', '甘草', '地骨皮')),
                              (left, ('附子', '款冬花', '半夏', '甘草'))):
            text = _text(''.join(b.text for b in blocks))
            for herb in herbs:
                self.assertIn(_text(herb), text, (herb, text))

    def test_page9_reading_order_and_guard(self):
        from ocr.vlm_review import apply_vlm_guard

        result = self._run('TCM_QXLF_PAGE9')
        texts = [_text(b.text) for b in result.blocks]
        self.assertTrue(any('鼈甲去裙米醋炙黃一錢' in text for text in texts), texts)
        opening = [b for b in result.blocks if _text(b.text).startswith('羌活款冬花')]
        self.assertTrue(opening, texts)
        before = opening[0].text
        first_character = re.search(r'[\u3400-\u9fff]', before)
        self.assertIsNotNone(first_character, before)
        deleted = before[:first_character.start()] + before[first_character.end():]
        rejected = apply_vlm_guard(before, _response(deleted), segments=opening[0].segments)
        self.assertFalse(rejected['applied'], rejected)
        self.assertEqual(rejected['applied_ocr'], before)

        candidates = []
        for block in result.blocks:
            if '鼈甲去裙米醋炙黃一錢' not in _text(block.text):
                continue
            segments = block.segments or []
            for index, (right, left) in enumerate(zip(segments, segments[1:])):
                if (right.get('seg_type') == 'dual_right'
                        and left.get('seg_type') == 'dual_left'
                        and '去裙米醋' in _text(right.get('text', ''))
                        and '炙黃一錢' in _text(left.get('text', ''))):
                    candidates.append((block, index))
        self.assertTrue(candidates, [(b.text, b.segments) for b in result.blocks if b.segments])
        block, index = candidates[0]
        segments = block.segments
        before = block.text
        self.assertEqual(before, ''.join(s['text'] for s in segments))
        swapped = list(segments)
        swapped[index], swapped[index + 1] = swapped[index + 1], swapped[index]
        reversed_text = ''.join(s['text'] for s in swapped)
        rejected = apply_vlm_guard(before, _response(reversed_text), segments=segments)
        self.assertFalse(rejected['applied'], rejected)
        self.assertEqual(rejected['applied_ocr'], before)
        self.assertEqual(rejected['fallback_reason'], 'dual_track_order_requires_review')


if __name__ == '__main__':
    unittest.main()
