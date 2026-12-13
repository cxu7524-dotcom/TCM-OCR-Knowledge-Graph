"""Small, offline simulations of detection-backed empty-read review."""
import json
import tempfile
import unittest

import numpy as np

from app.schemas import Block
from ocr.local_suspect_ranker import detect_empty_read_layout_candidates
from ocr.vlm_review import run_vlm_review


def page():
    image = np.full((160, 160), 255, dtype=np.uint8)
    image[30:38, 52:65] = 20
    image[55:63, 52:65] = 20
    return image


def detection(**kwargs):
    return dict({'status': 'empty', 'score': .93, 'bbox': [48, 20, 70, 80]}, **kwargs)


class EmptyCandidateReviewTests(unittest.TestCase):
    def test_detection_gates_and_existing_blocks(self):
        image = page()
        rows = detect_empty_read_layout_candidates(image, [], {'detections': [detection(), detection(status='low')]})
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]['blind_transcribe'])
        self.assertFalse(rows[0]['has_writable_block'])
        for item in (detection(score=.4), detection(status='ok'), detection(bbox=[80, 20, 100, 80]),
                     detection(score=float('nan')), detection(bbox=[-1, 20, 70, 80])):
            self.assertEqual(detect_empty_read_layout_candidates(image, [], [item]), [])
        existing = Block(page_id='p', line_id='a', text='', bbox=[48, 20, 70, 80])
        self.assertEqual(detect_empty_read_layout_candidates(image, [existing], [detection()]), [])

    def test_blind_transport_cache_and_readonly_result(self):
        calls = []
        def transport(payload):
            calls.append(payload)
            content = json.dumps({'transcript': '天地玄黃', 'confidence': .9, 'needs_review': False}, ensure_ascii=False)
            return {'choices': [{'message': {'content': content}}], 'usage': {'prompt_tokens': 2}}

        with tempfile.TemporaryDirectory() as cache:
            kwargs = dict(layout_cols={'detections': [detection()]}, cache_dir=cache, transport=transport)
            status, first = run_vlm_review(page(), [], **kwargs)
            _, second = run_vlm_review(page(), [], **kwargs)
        self.assertEqual(status, 'completed')
        self.assertEqual(len(calls), 1)
        self.assertIn('独立转写', calls[0]['messages'][1]['content'][0]['text'])
        self.assertTrue(second[0]['cache_hit'])
        for row in (first[0], second[0]):
            self.assertEqual(row['proposed_ocr'], '天地玄黃')
            self.assertIsNone(row['after_ocr'])
            self.assertEqual(row['applied_ocr'], '')
            self.assertFalse(row['applied'])
            self.assertFalse(row['has_writable_block'])
            self.assertTrue(row['requires_manual_review'])
            self.assertEqual(row['prompt_mode'], 'blind_compare')

    def test_legacy_layout_stays_readonly_without_transport(self):
        image = np.full((160, 160), 255, dtype=np.uint8)
        image[20:130, 52:65] = 20
        calls = []
        with tempfile.TemporaryDirectory() as cache:
            _, rows = run_vlm_review(image, [], layout_cols=[{'bbox': [48, 20, 70, 130]}],
                                     cache_dir=cache, transport=lambda payload: calls.append(payload))
        self.assertEqual(len(rows), 1)
        self.assertEqual(calls, [])
        self.assertIsNone(rows[0]['proposed_ocr'])
        self.assertEqual(rows[0]['fallback_reason'], 'empty_read_layout_candidate')


if __name__ == '__main__':
    unittest.main()
