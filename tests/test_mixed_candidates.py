import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ocr.mixed_candidates import select_groups

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'output/混合列归因_1213/stage8'
IMAGES = ROOT / '古籍评测集/双轨小字页'


def pair(gid, left, right, status='ok'):
    box = [min(left[0], right[0]), min(left[1], right[1]),
           max(left[2], right[2]), max(left[3], right[3])]
    return [dict(group_id=gid, side=side, bbox=b, group_bbox=box,
                 side_status=status, text='字' if status == 'ok' else '',
                 basis={'scale_used': {'H': 25}})
            for side, b in [('right', right), ('left', left)]]


def page():
    im = np.full((180, 130), 255, np.uint8)
    for y in (30, 43, 56, 100, 113):
        im[y:y+7, 42:49] = 0
        im[y:y+7, 54:61] = 0
    return im


def test_valid_repaired_and_original_objects():
    im = page()
    rows = pair('one', [40, 28, 50, 66], [52, 28, 62, 66], 'repaired')
    out = select_groups(im, rows)
    assert len(out) == 1
    assert out[0]['right'] is rows[0] and out[0]['left'] is rows[1]
    assert out[0]['group_bbox'] == [40, 28, 62, 66]


def test_invalid_incomplete_pending_empty_and_wrong_side():
    im = page()
    rows = pair('a', [40, 28, 50, 66], [52, 28, 62, 66])
    assert not select_groups(im, rows[:1])
    rows[0]['side_status'] = 'pending_validation'
    assert not select_groups(im, rows)
    rows[0]['side_status'] = 'ok'
    rows[0]['text'] = ''
    assert not select_groups(im, rows)
    rows[0]['text'] = '字'
    rows[0]['bbox'], rows[1]['bbox'] = rows[1]['bbox'], rows[0]['bbox']
    assert not select_groups(im, rows)
    assert not select_groups(np.full_like(im, 255), pair('a', [40, 28, 50, 66], [52, 28, 62, 66]))


def test_rule_and_containment_keep_neighbor():
    im = page()
    big = pair('big', [40, 28, 50, 66], [52, 28, 62, 66])
    nested = pair('nested', [40, 41, 50, 66], [52, 41, 62, 66])
    neighbor = pair('neighbor', [40, 98, 50, 122], [52, 98, 62, 122])
    assert {g['group_id'] for g in select_groups(im, nested + neighbor + big)} == {'big', 'neighbor'}
    im[:, 51] = 0
    assert not select_groups(im, big)


def test_single_glyph_and_unequal_lengths():
    im = page()
    rows = pair('unequal', [40, 28, 50, 39], [52, 28, 62, 66])
    assert len(select_groups(im, rows)) == 1


@pytest.mark.parametrize('book,number', [('思濟堂方書', 34), ('思濟堂方書', 35),
                                         ('思濟堂方書', 39), ('思濟堂方書', 45),
                                         ('温疫方論', 12)])
def test_cached_evidence_against_original(book, number):
    cache = CACHE / f'{book}__page_{number}.json'
    img_path = IMAGES / book / f'page_{number}.png'
    if not cache.exists() or not img_path.exists():
        pytest.skip('independent Stage8 cache and original image are unavailable')
    evidence = json.loads(cache.read_text(encoding='utf-8'))
    image = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    groups = select_groups(image, evidence)
    if number == 35:
        assert any(g['right']['text'] == '五钱黄土' for g in groups)
    elif number == 39:
        assert any(g['right']['text'] == '各三錢' for g in groups)
    elif number == 34:
        matches = [g for g in groups if g['group_bbox'][0] == 435 and g['group_bbox'][1] in (630, 657)]
        assert len(matches) == 1 and matches[0]['group_bbox'][1] == 630
    elif number == 45:
        assert not any(g['group_bbox'][0] == 47 and g['group_bbox'][1] == 571 for g in groups)
        fragments = [dict(e, side_status='repaired') if e['group_bbox'][:2] == [47, 571] else e for e in evidence]
        assert not any(g['group_bbox'][:2] == [47, 571] for g in select_groups(image, fragments))
    else:
        assert not any(g['group_bbox'][0] == 36 and g['group_bbox'][1] == 730 for g in groups)


def test_height_is_not_lane_width_and_minor_rule_is_removed():
    im = page()
    rows = pair('wide', [38, 28, 50, 66], [52, 28, 64, 66])
    for row in rows:
        row['basis']['scale_used']['H'] = 10
    im[30:38, 51] = 0  # short ruling fragment is not a column separator
    assert len(select_groups(im, rows)) == 1


def test_bottom_frame_does_not_join_independent_lanes():
    im = page()
    im[63:66, 35:68] = 0
    rows = pair('framed', [40, 28, 50, 66], [52, 28, 62, 66])
    assert len(select_groups(im, rows)) == 1


def test_boundary_repair_stale_review_and_expanded_group():
    im = page()
    rows = pair('repaired', [40, 30, 50, 65], [52, 30, 62, 65])
    rows[0].update(bbox=[52, 28, 62, 66], side_status='repaired', text='',
                   bbox_source='mixed_boundary_repaired',
                   pending_reasons=['final_validation:cut_head;cut_tail'],
                   validation_status='pending',
                   repair_evidence={'unresolved': []},
                   boundary_review={'unresolved': ['cut_head', 'cut_tail']})
    out = select_groups(im, rows)
    assert len(out) == 1 and out[0]['group_bbox'] == [40, 28, 62, 66]
    rows[0]['pending_reasons'].append('other')
    assert not select_groups(im, rows)


def test_light_rule_at_lane_edge_is_not_a_separator():
    im = page()
    im[:, 49] = 0
    assert len(select_groups(im, pair('edge', [40, 28, 50, 66], [52, 28, 62, 66]))) == 1


def test_short_unequal_fragments_are_not_a_pair():
    im = np.full((100, 100), 255, np.uint8)
    im[30:48, 25:45] = 0
    im[34:47, 46:53] = 0
    assert not select_groups(im, pair('fragment', [24, 28, 46, 50], [46, 28, 56, 50]))


def test_cross_seam_glyph_still_rejected_above_bottom_frame():
    im = page()
    im[44:48, 43:59] = 0
    im[63:66, 35:68] = 0
    assert not select_groups(im, pair('glyph', [40, 28, 50, 66], [52, 28, 62, 66]))


@pytest.mark.parametrize('short_side', ['left', 'right'])
def test_disconnected_body_height_head_strokes_rejected(short_side):
    im = np.full((150, 100), 255, np.uint8)
    im[30:52, 47:49] = 0
    im[30:52, 55:57] = 0
    im[60:68, 54:61] = 0
    im[75:83, 54:61] = 0
    short = [40, 28, 51, 55]
    long = [53, 28, 64, 90]
    if short_side == 'right':
        short, long = [53, 28, 64, 55], [40, 28, 51, 90]
        im[60:68, 42:49] = 0
        im[75:83, 42:49] = 0
    rows = pair('split', short if short_side == 'left' else long,
                long if short_side == 'left' else short)
    assert not select_groups(im, rows)
    # A short mark near the seam is not body-height evidence.
    im[40:52, 47:49] = 255
    assert len(select_groups(im, rows)) == 1


def test_real_asymmetric_head_and_neighbors():
    def groups(number):
        cache = CACHE / f'思濟堂方書__page_{number}.json'
        img_path = IMAGES / '思濟堂方書' / f'page_{number}.png'
        if not cache.exists() or not img_path.exists():
            pytest.skip('independent Stage8 cache and original image are unavailable')
        evidence = json.loads(cache.read_text(encoding='utf-8'))
        image = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        return {tuple(g['group_bbox']) for g in select_groups(image, evidence)}
    p46 = groups(46)
    assert (853, 440, 883, 552) not in p46
    assert {(853, 303, 883, 331), (851, 631, 882, 713)} <= p46
    assert (946, 489, 981, 573) in groups(39)
    assert (335, 630, 372, 742) in groups(50)


@pytest.mark.parametrize('name,box', [
    ('SW20-negative', [1278, 895, 1329, 1033]),
    ('SW24-negative', [613, 370, 677, 458]),
])
def test_real_body_fragments_are_not_tracks(name, box):
    path = ROOT / 'output/混合列修复_1213/extra1/on/pages' / (name + '.json')
    if not path.exists():
        pytest.skip('saved Stage8 page is unavailable')
    data = json.loads(path.read_text(encoding='utf-8'))
    image_path = Path(data['image_path'])
    if not image_path.exists():
        pytest.skip('original page image is unavailable')
    image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    groups = select_groups(image, data['dual_track_evidence'])
    # Nearby duplicate proposals must not reappear after the larger one fails.
    def overlap(a, b):
        return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    assert not any(overlap(g['group_bbox'], box) >= 0.8 * (box[2]-box[0]) * (box[3]-box[1])
                   for g in groups)


def test_body_height_head_with_ink_at_seam_is_not_a_short_track():
    im = np.full((180, 130), 255, np.uint8)
    im[30:65, 40:47] = 0
    im[30:65, 49:53] = 0
    im[30:65, 56:65] = 0
    im[75:90, 55:65] = 0
    im[105:120, 55:65] = 0
    rows = pair('body', [40, 28, 50, 66], [51, 28, 68, 125])
    assert not select_groups(im, rows)
    # A clear, independently occupied seam preserves the same short track.
    im[30:65, 47:55] = 255
    assert len(select_groups(im, rows)) == 1


def test_multiline_body_width_and_seam_needed_to_reject_fragments():
    im = np.full((160, 130), 255, np.uint8)
    for y in (30, 65):
        im[y:y+20, 30:58] = 0
        im[y:y+20, 60:64] = 0
        im[y:y+20, 67:73] = 0
    rows = pair('body', [29, 28, 64, 90], [64, 28, 74, 90])
    assert not select_groups(im, rows)
    # Preserve a clear seam even when one track is wider than the other.
    im[28:90, 58:67] = 255
    assert len(select_groups(im, rows)) == 1
