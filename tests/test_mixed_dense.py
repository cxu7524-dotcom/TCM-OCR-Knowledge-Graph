from copy import deepcopy

import numpy as np
import pytest

from app.schemas import Block
from ocr.mixed_dense import rebuild_dense_pair


class Reader:
    def __init__(self, empty=False):
        self.empty = empty
    def read(self, box, *, small, existing=None):
        return ('' if self.empty else (existing['text'] if small else '標題'), .9)


def fixture():
    image = np.full((200, 100), 255, np.uint8)
    for y in (50, 120):
        image[y:y+5, 35:40] = 0
        image[y:y+5, 55:60] = 0
    sources = [Block(page_id='p', line_id='r', bbox=[50, 20, 70, 170], text='錯右'),
               Block(page_id='p', line_id='l', bbox=[30, 20, 50, 170], text='錯左')]
    groups = [dict(group_id='g1', group_bbox=[30, 35, 70, 90],
                   right=dict(bbox=[50, 35, 70, 90], side_status='ok', text='甲'),
                   left=dict(bbox=[30, 35, 50, 90], side_status='ok', text='乙')),
              dict(group_id='g2', group_bbox=[30, 100, 70, 165],
                   right=dict(bbox=[50, 100, 70, 165], side_status='ok', text='丙'),
                   left=dict(bbox=[30, 100, 50, 165], side_status='ok', text='丁'))]
    return image, sources, groups


def test_rebuild_keeps_identity_originals_and_group_order():
    im, sources, groups = fixture()
    original = deepcopy((sources, groups))
    result = rebuild_dense_pair(im, sources, groups[::-1], Reader(), 40)
    assert result and result.line_id == 'r' and result.block_ref == sources[0].block_ref
    assert result.bbox == [30, 20, 70, 170]
    assert result.text_original == '錯右錯左'
    assert result.text == '標題甲乙標題丙丁'
    assert [(s['group_id'], s['seg_type']) for s in result.segments if s['group_id']] == [('g1', 'dual_right'), ('g1', 'dual_left'), ('g2', 'dual_right'), ('g2', 'dual_left')]
    assert (sources, groups) == original


@pytest.mark.parametrize('fault', ['empty', 'no_groups', 'long_gap', 'wrong_lane', 'rule', 'crossing', 'bad_page', 'no_identity'])
def test_abstains_for_unsafe_inputs(fault):
    im, sources, groups = fixture()
    reader = Reader(empty=fault == 'empty')
    if fault == 'no_groups': groups = []
    if fault == 'long_gap': groups = groups[:1]
    if fault == 'wrong_lane': groups[0]['left']['bbox'] = [0, 35, 20, 90]
    if fault == 'rule': im[20:170, 49:52] = 0
    if fault == 'crossing': im[30:40, 35:40] = 0
    if fault == 'bad_page': sources[1].page_id = 'other'
    if fault == 'no_identity': sources[0].line_id = ''
    assert rebuild_dense_pair(im, sources, groups, reader, 40) is None


def test_short_single_lane_gap_is_not_assumed_to_be_title():
    im, sources, groups = fixture()
    im[22:28, 32:38] = 0
    assert rebuild_dense_pair(im, sources, groups, Reader(), 40) is None


def test_no_ink_anchor_is_rejected():
    im, sources, groups = fixture()
    im[:] = 255
    assert rebuild_dense_pair(im, sources, groups, Reader(), 40) is None

def test_multichar_heading_with_whitespace_and_edge_rule():
    im, sources, groups = fixture()
    sources[0].bbox[3] = sources[1].bbox[3] = 195
    groups[1]['group_bbox'][1] = 145
    groups[1]['right']['bbox'][1] = groups[1]['left']['bbox'][1] = 145
    im[150:155, 35:40] = im[150:155, 55:60] = 0
    im[95:112, 39:61] = 0
    im[117:134, 39:61] = 0
    im[20:195, 68:71] = 0
    assert rebuild_dense_pair(im, sources, groups, Reader(), 40)


def test_long_two_lane_text_is_not_a_heading():
    im, sources, groups = fixture()
    sources[0].bbox[3] = sources[1].bbox[3] = 195
    groups[1]['group_bbox'][1] = 145
    groups[1]['right']['bbox'][1] = groups[1]['left']['bbox'][1] = 145
    im[150:155, 35:40] = im[150:155, 55:60] = 0
    for y in (95, 109, 123):
        im[y:y+10, 33:42] = 0
        im[y:y+10, 58:67] = 0
    assert rebuild_dense_pair(im, sources, groups, Reader(), 40) is None


def test_heading_ocr_missing_a_glyph_is_rejected():
    im, sources, groups = fixture()
    sources[0].bbox[3] = sources[1].bbox[3] = 195
    groups[1]['group_bbox'][1] = 145
    groups[1]['right']['bbox'][1] = groups[1]['left']['bbox'][1] = 145
    im[150:155, 35:40] = im[150:155, 55:60] = 0
    im[95:112, 39:61] = im[117:134, 39:61] = 0
    class ShortReader(Reader):
        seen_heading = False
        def read(self, box, *, small, existing=None):
            if not small and box[1:4:2] == [90, 145]:
                self.seen_heading = True
            return (existing['text'] if small else '標', .9)
    reader = ShortReader()
    assert rebuild_dense_pair(im, sources, groups, reader, 40) is None
    assert reader.seen_heading


def test_adjacent_dense_tracks_near_seam_are_not_headings():
    im, sources, groups = fixture()
    sources[0].bbox[3] = sources[1].bbox[3] = 195
    groups[1]['group_bbox'][1] = 145
    groups[1]['right']['bbox'][1] = groups[1]['left']['bbox'][1] = 145
    im[150:155, 35:40] = im[150:155, 55:60] = 0
    for y in (95, 117):
        im[y:y+17, 36:48] = 0
        im[y:y+17, 52:64] = 0
    assert rebuild_dense_pair(im, sources, groups, Reader(), 40) is None
