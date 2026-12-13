from copy import deepcopy

import cv2
import numpy as np
import pytest

from ocr.mixed_boundary import repair_pending_lanes


def sample():
    image = np.full((120, 100, 3), 255, np.uint8)
    # The last glyph crosses the tentative lower edge by two pixels.
    cv2.rectangle(image, (62, 38), (70, 48), (0, 0, 0), -1)
    cv2.rectangle(image, (62, 70), (70, 81), (0, 0, 0), -1)
    cv2.rectangle(image, (32, 40), (40, 50), (0, 0, 0), -1)
    right = {'group_id': 'g', 'side': 'right', 'bbox': [58, 35, 75, 80],
             'side_status': 'pending_validation', 'pending_reasons': ['final_validation:cut_tail'],
             'basis': {'scale_used': {'H': 20}, 'boundary_review': {
                 'head_bound': 0, 'tail_bound': 110, 'unresolved': ['cut_tail']}},
             'review_evidence': {'unresolved': ['cut_tail']}}
    left = {'group_id': 'g', 'side': 'left', 'bbox': [28, 35, 45, 85], 'side_status': 'ok'}
    return image, [right, left]


def test_connected_cut_is_completed_without_mutation():
    image, evidence = sample()
    old, pixels = deepcopy(evidence), image.copy()
    repaired = repair_pending_lanes(image, evidence)
    assert repaired[0]['side_status'] == 'repaired'
    assert repaired[0]['bbox'] == [58, 35, 75, 82]
    assert repaired[0]['original_bbox'] == old[0]['bbox']
    assert repaired[1]['group_bbox'] == repaired[0]['group_bbox'] == [28, 35, 75, 85]
    assert evidence == old
    assert np.array_equal(image, pixels)


def test_outer_rule_is_removed_before_completing_glyph():
    image, evidence = sample()
    cv2.line(image, (73, 10), (73, 110), (0, 0, 0), 1)
    repaired = repair_pending_lanes(image, evidence)
    assert repaired[0]['bbox'] == [58, 35, 75, 82]
    assert repaired[0]['repair_evidence']['separated_rule_pixels'] > 0


def test_out_of_image_box_and_unknown_conflict_remain_pending():
    image, evidence = sample()
    evidence[0]['bbox'][2] = 101
    assert repair_pending_lanes(image, evidence) == evidence
    image, evidence = sample()
    evidence[0]['pending_reasons'].append('final_validation:rule_conflict')
    assert repair_pending_lanes(image, evidence) == evidence


def test_following_title_and_other_group_block_extension():
    image, evidence = sample()
    evidence[0]['basis']['boundary_review']['tail_bound'] = 80
    assert repair_pending_lanes(image, evidence) == evidence
    image, evidence = sample()
    evidence.append({'group_id': 'next', 'side': 'right', 'bbox': [58, 81, 75, 100], 'side_status': 'ok'})
    assert repair_pending_lanes(image, evidence) == evidence


def test_missing_peer_or_no_connected_ink_is_insufficient():
    image, evidence = sample()
    assert repair_pending_lanes(image, evidence[:1]) == evidence[:1]
    image[70:83, 60:72] = 255
    assert repair_pending_lanes(image, evidence) == evidence


def test_title_intrusion_into_added_pixels_is_rejected():
    image, evidence = sample()
    evidence[0]['basis']['joint'] = {'main_est': [55, 80, 78, 90]}
    assert repair_pending_lanes(image, evidence) == evidence


def test_real_page_boundary_connected_to_frame_remains_pending():
    from pathlib import Path
    import json
    page = Path('古籍评测集/医家类/丹方彚编/page_12.png')
    data = Path(r'D:\A中医药赛题\output\混合列归因_1213\stage8\丹方彚编__page_12.json')
    if not page.is_file() or not data.is_file():
        pytest.skip('page and Stage8 evidence are optional local evaluation data')
    image = cv2.imdecode(np.fromfile(str(page), np.uint8), cv2.IMREAD_COLOR)
    evidence = json.loads(data.read_text(encoding='utf8'))
    result = repair_pending_lanes(image, evidence)
    # A pending edge attached to the page frame must not be certified.
    for before, after in zip(evidence, result):
        if before.get('side_status') == 'pending_validation' and before.get('bbox', [0, 0, 0, 0])[3] >= 821:
            assert after == before


def test_separated_frame_accepts_original_and_clears_active_rejection():
    image, evidence = sample()
    image[68:85, 60:72] = 255
    cv2.rectangle(image, (62, 62), (70, 70), (0, 0, 0), -1)
    cv2.line(image, (0, 80), (99, 80), (0, 0, 0), 3)
    evidence[0].update(bbox=[59, 35, 74, 80], text='stale', conf=.8,
                       validation_status='pending_cut_review',
                       boundary_review={'unresolved': ['cut_tail']})
    evidence[1].update(bbox=[29, 35, 44, 85], text='peer')
    original = deepcopy(evidence)
    repaired = repair_pending_lanes(image, evidence)
    item = repaired[0]
    assert item['side_status'] == 'repaired' and item['bbox'] == original[0]['bbox']
    assert item['pending_reasons'] == [] and item['validation_status'] == 'accepted'
    assert item['boundary_review']['unresolved'] == item['review_evidence']['unresolved'] == []
    assert item['basis']['boundary_review']['unresolved'] == []
    assert item['text'] == '' and item['conf'] is None
    assert item['boundary_repair_audit']['text'] == 'stale'
    assert item['boundary_repair_audit']['basis']['boundary_review']['unresolved'] == ['cut_tail']
    assert repaired[0]['group_bbox'] == repaired[1]['group_bbox']
    assert evidence == original


def test_glyph_touching_frame_remains_pending():
    image, evidence = sample()
    cv2.rectangle(image, (62, 75), (70, 80), (0, 0, 0), -1)
    cv2.line(image, (0, 80), (99, 80), (0, 0, 0), 3)
    assert repair_pending_lanes(image, evidence) == evidence


def test_small_horizontal_overlap_does_not_block_lane():
    image, evidence = sample()
    evidence.append({'group_id': 'adjacent', 'side': 'left', 'bbox': [73, 36, 93, 90], 'side_status': 'ok'})
    assert repair_pending_lanes(image, evidence)[0]['bbox'] == [58, 35, 75, 82]


def test_repaired_lane_can_be_selected():
    from ocr.mixed_candidates import select_groups
    image, evidence = sample()
    cv2.rectangle(image, (47, 40), (54, 50), (0, 0, 0), -1)
    evidence[0]['bbox'] = [59, 35, 74, 80]
    evidence[1].update(bbox=[42, 35, 57, 85], text='peer')
    repaired = repair_pending_lanes(image, evidence)
    assert repaired[0]['side_status'] == 'repaired'
    assert len(select_groups(image, repaired)) == 1


def test_tail_retraction_requires_continuing_rule_and_core_gap():
    image, evidence = sample()
    image[68:85, 60:72] = 255
    cv2.rectangle(image, (62, 62), (70, 70), (0, 0, 0), -1)
    cv2.line(image, (73, 50), (73, 110), (0, 0, 0), 1)
    # This contact is well above the cut, not evidence of a cut glyph.
    image[64, 72] = 0
    item = repair_pending_lanes(image, evidence)[0]
    assert item['side_status'] == 'repaired'
    assert item['bbox'][3] < evidence[0]['bbox'][3]
    assert item['repair_evidence']['actions'][0]['kind'] == 'tail_retracted_beside_rule'

    # Ink in the core reaches the boundary: no blank separating band.
    cv2.rectangle(image, (63, 74), (69, 82), (0, 0, 0), -1)
    assert repair_pending_lanes(image, evidence) == evidence


def test_tail_retraction_rejects_rule_ending_at_sloping_frame():
    image, evidence = sample()
    image[68:85, 60:72] = 255
    cv2.rectangle(image, (62, 62), (70, 70), (0, 0, 0), -1)
    cv2.line(image, (73, 5), (73, 80), (0, 0, 0), 1)
    cv2.line(image, (0, 84), (99, 78), (0, 0, 0), 1)
    assert repair_pending_lanes(image, evidence) == evidence


def test_df12_target_lanes_remain_conservative():
    from pathlib import Path
    import json
    page = Path('古籍评测集/医家类/丹方彚编/page_12.png')
    data = Path(r'D:\A中医药赛题\output\混合列归因_1213\stage8\丹方彚编__page_12.json')
    if not page.is_file() or not data.is_file():
        pytest.skip('page and Stage8 evidence are optional local evaluation data')
    image = cv2.imdecode(np.fromfile(str(page), np.uint8), cv2.IMREAD_COLOR)
    evidence = json.loads(data.read_text(encoding='utf8'))
    result = repair_pending_lanes(image, evidence)
    pairs = {a['group_id'].split('#')[-2]: (a, b) for a, b in zip(evidence, result)
             if a.get('side_status') == 'pending_validation'
             and a['group_id'].endswith(('#slot00#01', '#slot04#00', '#slot05#00'))}
    assert pairs['slot04'][1]['side_status'] == 'repaired'
    assert pairs['slot04'][1]['bbox'] == [760, 270, 790, 536]
    assert pairs['slot00'][1] == pairs['slot00'][0]
    assert pairs['slot05'][1] == pairs['slot05'][0]
