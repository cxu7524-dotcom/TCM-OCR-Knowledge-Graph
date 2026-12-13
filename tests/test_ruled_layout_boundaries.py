from unittest.mock import patch

import cv2
import numpy as np

from app.schemas import Block
from ocr.layout import analyze_layout
from ocr.ruled_columns import Ruling


def _blocks():
    return [Block(page_id='p', line_id=name, block_ref=name, bbox=[x, y, x + 50, y + 70],
                  text=name, quote=name, kind='paragraph', conf=.9)
            for name, x, y in [('R1', 157, 150), ('R2', 157, 230),
                               ('L1', 137, 310), ('L2', 137, 390)]]


def _image(xs):
    image = np.full((640, 360), 255, np.uint8)
    for x in xs:
        cv2.line(image, (x, 50), (x + 6, 590), 0, 2)
    return image


def _analyze(image, **kwargs):
    with patch('ocr.frame.imread_unicode', return_value=image), \
         patch('ocr.frame.detect_body_frames', return_value=[]):
        return analyze_layout(_blocks(), page_id='p', image_path='scan', **kwargs)


def test_continuous_slanted_rules_split_and_keep_merges_within_columns():
    ordered, layout = _analyze(_image([120, 170, 220]), direction='vertical-rtl')
    assert [b.text for b in ordered] == ['R1R2', 'L1L2']
    assert [b.col_id for b in ordered] == [0, 1]
    assert [col['block_count'] for col in layout.cols] == [2, 2]
    assert layout.block_order == ['R1', 'L1']


def test_missing_or_irregular_rules_preserve_projection_and_merge():
    for xs in ([], [170], [120, 170, 250]):
        ordered, layout = _analyze(_image(xs), direction='vertical-rtl')
        assert [b.text for b in ordered] == ['R1R2L1L2']
        assert len(layout.cols) == 1


def test_horizontal_and_missing_image_keep_original_projection():
    ordered, layout = _analyze(_image([120, 170, 220]), direction='horizontal-ltr')
    assert [b.text for b in ordered] == ['R1', 'R2', 'L1', 'L2']
    assert len(layout.cols) == 1
    ordered, layout = analyze_layout(_blocks(), direction='vertical-rtl')
    assert [b.text for b in ordered] == ['R1R2L1L2']
    assert len(layout.cols) == 1


def test_ruling_side_is_evaluated_at_each_block_height():
    blocks = [Block(page_id='p', line_id=name, bbox=[x, y, x + 50, y + 70],
                    text=name, quote=name, kind='paragraph', conf=.9)
              for name, x, y in [('top', 151, 100), ('bottom', 151, 400)]]
    # The same x center lies on opposite sides of a slanted ruling.
    # Another member makes the projection group suspicious enough to inspect.
    blocks.append(Block(page_id='p', line_id='other', bbox=[168, 200, 218, 270],
                        text='other', quote='other', kind='paragraph', conf=.9))
    rules = [Ruling(x, 300, .04) for x in (125, 175, 225)]
    with patch('ocr.frame.imread_unicode', return_value=_image([])), \
         patch('ocr.frame.detect_body_frames', return_value=[]), \
         patch('ocr.ruled_columns.find_vertical_rulings', return_value=rules):
        ordered, layout = analyze_layout(blocks, direction='vertical-rtl', image_path='scan', merge=False)
    assert [b.line_id for b in ordered] == ['top', 'other', 'bottom']
    assert ordered[0].col_id == ordered[1].col_id != ordered[2].col_id
    assert len(layout.cols) == 2


def test_aligned_fragments_skip_ruling_detection():
    blocks = _blocks()[:2]
    with patch('ocr.frame.imread_unicode', return_value=_image([])), \
         patch('ocr.frame.detect_body_frames', return_value=[]), \
         patch('ocr.ruled_columns.find_vertical_rulings') as detector:
        analyze_layout(blocks, direction='vertical-rtl', image_path='scan')
    detector.assert_not_called()


def test_close_centers_still_split_when_a_verified_rule_separates_them():
    blocks = [Block(page_id='p', line_id=name, bbox=[x, y, x + 50, y + 70],
                    text=name, quote=name, kind='paragraph', conf=.9)
              for name, x, y in [('right', 151, 150), ('left', 147, 230)]]
    rules = [Ruling(x, 300, 0) for x in (125, 175, 225)]
    with patch('ocr.frame.imread_unicode', return_value=_image([])), \
         patch('ocr.frame.detect_body_frames', return_value=[]), \
         patch('ocr.ruled_columns.find_vertical_rulings', return_value=rules):
        ordered, layout = analyze_layout(blocks, direction='vertical-rtl', image_path='scan')
    assert [b.line_id for b in ordered] == ['right', 'left']
    assert [b.col_id for b in ordered] == [0, 1]
    assert len(layout.cols) == 2
