import json
import unittest

import numpy as np

from app.schemas import Block
from tools.eval_ocr_coverage import evaluate_regions


def block(line, box, text, segments=None):
    return Block(line_id=line, bbox=box, text=text, segments=segments or [])


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((100, 100, 3), 255, dtype=np.uint8)

    def test_matching_ink_noise_ruling_and_empty_denominators(self):
        self.image[5:95, 10] = 0  # ruling
        self.image[20:24, 15:19] = 0  # covered ink
        self.image[50:54, 25:29] = 0  # uncovered ink
        self.image[60, 28] = 0  # noise
        result = evaluate_regions(self.image, [block('a', [12, 10, 24, 40], '天地'),
                                               block('neighbor', [30, 10, 45, 90], '玄黃')],
                                  [{'bbox': [10, 5, 30, 95]}, {'bbox': [50, 5, 70, 95]}])
        first, second = result['regions']
        self.assertEqual(first['line_ids'], ['a'])
        self.assertEqual(first['metrics']['outside_ink_rate'], {'numerator': 16, 'denominator': 32, 'rate': .5})
        self.assertEqual(second['metrics']['column_miss_rate']['rate'], 1)
        self.assertIsNone(second['metrics']['outside_ink_rate']['rate'])
        self.assertEqual(result['metrics']['column_miss_rate']['rate'], .5)
        json.dumps(result, ensure_ascii=False, allow_nan=False)

    def test_anchors_and_dual_require_adjacent_ordered_segments(self):
        segments = [{'seg_type': 'dual_right', 'text': '黃氣', 'group_id': 'g'},
                    {'seg_type': 'dual_left', 'text': '天地', 'group_id': 'g'}]
        b = block('a', [10, 0, 30, 90], '黃氣天地終', segments)
        region = {'bbox': [10, 0, 30, 100], 'head': '黄气', 'tail': '天地終末', 'dual': ['黄气', '天地']}
        metrics = evaluate_regions(self.image, [b], [region])['metrics']
        self.assertEqual(metrics['head_miss_rate']['numerator'], 0)
        self.assertEqual(metrics['tail_miss_rate']['numerator'], 1)
        self.assertEqual(metrics['dual_completeness_rate']['rate'], 1)
        b.segments.insert(1, {'seg_type': 'large', 'text': '間'})
        self.assertEqual(evaluate_regions(self.image, [b], [region])['metrics']['dual_completeness_rate']['rate'], 0)
        b.segments.pop(1)
        b.segments[1]['group_id'] = 'other'
        self.assertEqual(evaluate_regions(self.image, [b], [region])['metrics']['dual_completeness_rate']['rate'], 0)

    def test_audits_only_count_applied_matching_lines_and_preexisting_anchors(self):
        b = block('a', [10, 0, 30, 90], '天地玄')
        audits = [{'line_id': 'a', 'applied': True, 'before_ocr': '天地玄黃', 'applied_ocr': '天玄黃'},
                  {'line_id': 'a', 'applied': False, 'before_ocr': '天地', 'applied_ocr': ''},
                  {'line_id': 'other', 'applied': True, 'before_ocr': '天地', 'applied_ocr': ''}]
        region = {'bbox': [10, 0, 30, 100], 'head': '天地', 'tail': '不存在'}
        metric = evaluate_regions(self.image, [b], [region], audits)['metrics']['review_deletion_rate']
        self.assertEqual(metric, {'numerator': 1, 'denominator': 2, 'rate': .5})
        self.assertIsNone(evaluate_regions(self.image, [b], [region])['metrics']['review_deletion_rate']['rate'])

    def test_empty_text_does_not_cover_ink_or_count_as_recognition(self):
        self.image[20:24, 15:19] = 0
        result = evaluate_regions(self.image, [block('a', [10, 0, 30, 90], '')],
                                  [{'bbox': [10, 0, 30, 100]}])['metrics']
        self.assertEqual(result['column_miss_rate']['rate'], 1)
        self.assertEqual(result['outside_ink_rate']['rate'], 1)


if __name__ == '__main__':
    unittest.main()
