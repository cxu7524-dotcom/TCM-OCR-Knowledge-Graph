from unittest.mock import patch

import cv2
import numpy as np

from app.schemas import Block
from ocr.column_segments import ColumnSegment, ColumnSegmentAnalysis
from ocr.layout import analyze_layout
from ocr.ruled_columns import _read_spaced_bands, find_vertical_rulings, repair_ruled_columns


def _block(line_id, box, text):
    return Block(page_id='p', line_id=line_id, bbox=box, text=text, quote=text,
                 block_ref=f'p:{line_id}', kind='paragraph', conf=.83)


def test_overlapping_fragments_are_reread_once_between_their_rulings():
    image = np.full((640, 520), 255, np.uint8)
    for x in range(80, 441, 60):
        cv2.line(image, (x, 50), (x+7, 580), 0, 2)
    rules = find_vertical_rulings(image, 60)
    assert len(rules) == 7
    assert all(abs(rule.at(320) - (x+4)) < 3 for rule, x in zip(rules, range(80, 441, 60)))

    right = _block('right', [389, 140, 438, 440], '右列正文')
    top = _block('top', [327, 155, 380, 355], '正文甲乙丙')
    bottom = _block('bottom', [326, 278, 379, 469], '乙丙續文')
    left = _block('left', [265, 144, 316, 423], '左列正文')
    other_columns = [_block(str(x), [x, 140, x+49, 425], '正文') for x in (205, 145, 85)]
    analysis = ColumnSegmentAnalysis(54, 329, 0, 54, 50, [
        ColumnSegment('large', 0, 85, 0, 54),
        ColumnSegment('dual_track', 100, 230, 0, 54, right_box=(27, 100, 54, 225),
                      left_box=(0, 100, 27, 230)),
        ColumnSegment('large', 235, 315, 0, 54),
    ])
    parts = [('large', '正文', [0, 0, 54, 85]),
             ('dual_right', '甲乙', [27, 100, 54, 225]),
             ('dual_left', '丙丁', [0, 100, 27, 230]),
             ('large', '續文', [0, 235, 54, 315])]
    result = {'text': ''.join(part[1] for part in parts), 'conf': .95, 'segments': [
        dict(seg_type=kind, text=text, bbox=box, group_id='top:dual:1' if i in (1, 2) else None,
             order=i, conf=.95) for i, (kind, text, box) in enumerate(parts)
    ]}
    blocks = [bottom, right, top, left, *other_columns]
    with patch('ocr.ruled_columns.segment_column', return_value=analysis), \
         patch('ocr.ruled_columns.reassemble_column_block', return_value=(result, None)) as recognize:
        repaired, audit = repair_ruled_columns(image, blocks)
    assert recognize.call_count == 1
    assert audit[0]['line_ids'] == ['top', 'bottom'] and audit[0]['adopted']
    assert top.text == '正文甲乙丙'
    ordered, layout = analyze_layout(repaired, page_id='p', direction='vertical-rtl', is_demo=False)
    assert [b.line_id for b in ordered[:3]] == ['right', 'top', 'left']
    assert ordered[1].text == '正文甲乙丙丁續文'
    assert [s['seg_type'] for s in ordered[1].segments] == ['large', 'dual_right', 'dual_left', 'large']
    x, y = ordered[1].bbox[:2]
    assert ordered[1].segments[2]['bbox'] == [x, y+100, x+27, y+230]
    assert layout.block_order == [b.block_ref for b in ordered]


def test_compact_tail_retains_both_small_tracks_in_reading_order():
    crop = np.tile(np.repeat([220, 230], 50), (272, 1)).astype(np.uint8)
    ink = np.zeros_like(crop)
    ink[8:81, 12:88] = 255
    ink[88:160, 12:88] = 255
    ink[164:210, 15:40] = 255
    ink[164:210, 58:85] = 255
    ink[217:262, 58:85] = 255
    analysis = ColumnSegmentAnalysis(100, 272, 0, 100, 73, [], ink)

    def recognize(pixels):
        if pixels.shape[1] == 50:
            return ('各等' if pixels[0, 0] == 230 else '分'), .98
        if len(pixels) < 120:
            return '分等', .94
        if len(pixels) < 190:
            return '胡椒', .98
        return '胡椒分等', .94

    with patch('ocr.ruled_columns.prepare_track_crop', side_effect=lambda pixels, **kw: pixels):
        result = _read_spaced_bands(crop, analysis, recognize, 2., 'none', 'pepper')
    assert result['text'] == '胡椒各等分'
    assert [s['seg_type'] for s in result['segments']] == ['large', 'dual_right', 'dual_left']
    assert result['segments'][1]['group_id'] == result['segments'][2]['group_id']
