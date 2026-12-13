from unittest.mock import patch

import numpy as np

from app.schemas import Block, source_hash_of
from ocr.detection_recovery import recover_segments


def _block(text='甲乙', conf=.8):
    return Block(page_id='page', line_id='line', bbox=[10, 10, 30, 130],
                 text=text, text_original='原始', conf=conf)


def _result(text, conf=.9, bbox=None):
    return {'text': text, 'conf': conf,
            'segments': [{'text': text, 'bbox': bbox or [10, 10, 30, 130]}]}


def test_nested_result_preserves_original_and_updates_hash():
    image = np.full((160, 100), 255, np.uint8)
    block = _block()
    with patch('ocr.detection_recovery._reader', return_value=_result('甲丙乙')) as reader:
        recovered = recover_segments(image, [block], [])
    assert reader.call_args.args[0] == 'nested_tracks'
    assert recovered[0].text == '甲丙乙'
    assert recovered[0].text_original == '原始'
    assert recovered[0].source_hash == source_hash_of('page', 'line', block.bbox, '甲丙乙')
    assert block.text == '甲乙' and not block.segments


def test_retry_compares_both_readers_without_dropping_nested_text():
    image = np.full((160, 100), 255, np.uint8)
    block = _block()
    detections = [{'bbox': block.bbox, 'line_id': 'line', 'retried': True}]
    with patch('ocr.detection_recovery._reader', side_effect=[_result('甲丙乙'), _result('甲乙丁')]) as reader:
        recovered = recover_segments(image, [block], detections)
    assert [call.args[0] for call in reader.call_args_list] == ['nested_tracks', 'spaced_read']
    assert recovered[0].text == '甲丙乙'


def test_rejects_lower_confidence_and_non_global_or_inconsistent_segments():
    image = np.full((160, 100), 255, np.uint8)
    block = _block('甲乙丙丁戊己')
    for candidate in (_result('甲乙丙丁戊己', .7),
                      _result('甲乙丙丁戊己', bbox=[0, 0, 20, 100]),
                      {'text': '甲乙丙丁戊己', 'conf': .9,
                       'segments': [{'text': '甲乙', 'bbox': block.bbox}]}):
        with patch('ocr.detection_recovery._reader', return_value=candidate):
            assert recover_segments(image, [block], [])[0] is block


def test_empty_detection_recovery_is_unique_and_failure_keeps_diagnostic():
    image = np.full((180, 100), 255, np.uint8)
    image[20:30, 45:55] = 0
    image[80:90, 45:55] = 0
    detection = {'bbox': [40, 10, 60, 150], 'score': .95, 'status': 'empty'}
    anchor = _block('甲乙丙丁戊己')
    candidate = _result('天地', bbox=detection['bbox'])
    with patch('ocr.detection_recovery._reader', side_effect=[None, candidate]):
        output = recover_segments(image, [anchor], [detection, dict(detection)])
    assert len(output) == 2 and output[1].text == '天地'
    assert output[1].page_id == 'page' and output[1].line_id != anchor.line_id
    assert detection == {'bbox': [40, 10, 60, 150], 'score': .95, 'status': 'empty'}
    with patch('ocr.detection_recovery._reader', return_value=None):
        assert recover_segments(image, [anchor], [detection]) == [anchor]
    assert detection['status'] == 'empty'


def test_independent_leading_child_and_large_gap_trigger_spaced():
    image = np.full((160, 100), 255, np.uint8)
    image[10:25, 12:28] = 0
    image[70:80, 12:28] = 0
    block = _block('甲乙丙丁戊己')
    detections = [{'status': 'suppressed', 'bbox': [12, 10, 28, 25],
                   'parent_bbox': block.bbox}]
    with patch('ocr.detection_recovery._reader', side_effect=[None, _result('甲乙丙丁戊己庚')]) as reader:
        result = recover_segments(image, [block], detections)
    assert reader.call_count == 2 and result[0].text.endswith('庚')


def test_short_read_uses_spaced_and_existing_segmented_blocks_are_skipped():
    image = np.full((160, 100), 255, np.uint8)
    short = _block('甲')
    segmented = _block('乙')
    segmented.segments = [{'text': '乙', 'bbox': segmented.bbox}]
    with patch('ocr.detection_recovery._reader', side_effect=[None, _result('甲乙')]) as reader:
        output = recover_segments(image, [short, segmented], [])
    assert output[0].text == '甲乙' and output[1] is segmented
    assert [call.args[0] for call in reader.call_args_list] == ['nested_tracks', 'spaced_read']


def test_empty_detection_with_body_coverage_is_not_recovered():
    image = np.full((160, 100), 255, np.uint8)
    image[20:30, 12:28] = 0
    image[80:90, 12:28] = 0
    block = _block('甲乙丙丁戊己')
    detection = {'bbox': block.bbox, 'score': .95, 'status': 'empty'}
    with patch('ocr.detection_recovery._reader', return_value=None) as reader:
        output = recover_segments(image, [block], [detection])
    assert output == [block]
    assert [call.args[0] for call in reader.call_args_list] == ['nested_tracks']


def _dual_result(parts, conf=.81):
    kinds = ['large', 'dual_right', 'dual_left']
    boxes = [[10, 10, 30, 35], [20, 35, 30, 130], [10, 35, 20, 130]]
    return {'text': ''.join(parts), 'conf': conf,
            'segments': [dict(text=text, bbox=box, seg_type=kind,
                              group_id='pair' if i else None)
                         for i, (text, box, kind) in enumerate(zip(parts, boxes, kinds))]}


def test_small_overflow_expands_bbox_and_hash_but_larger_overflow_fails():
    image = np.full((160, 100), 255, np.uint8)
    block = _block('甲乙丙丁戊己')
    candidate = _result('甲乙丙丁戊己庚', bbox=[8.8, 8.8, 31.2, 131.2])
    with patch('ocr.detection_recovery._reader', return_value=candidate):
        recovered = recover_segments(image, [block], [])[0]
    assert recovered.bbox == candidate['segments'][0]['bbox']
    assert recovered.source_hash == source_hash_of('page', 'line', recovered.bbox, recovered.text)
    assert block.bbox == [10, 10, 30, 130]
    candidate['segments'][0]['bbox'] = [8.79, 10, 30, 130]
    with patch('ocr.detection_recovery._reader', return_value=candidate):
        assert recover_segments(image, [block], [])[0] is block


def test_complete_dual_can_recover_more_text_with_one_interior_substitution():
    image = np.full((160, 100), 255, np.uint8)
    block = _block('甲乙丙丁戊己庚', .856)
    candidate = _dual_result(['甲辛乙壬', '丙癸丁子', '替丑己寅庚'])
    with patch('ocr.detection_recovery._reader', return_value=candidate):
        assert recover_segments(image, [block], [])[0].text == candidate['text']
    for rejected in (
        _dual_result(['辛乙壬', '丙癸丁子', '替丑己寅庚']),  # missing first
        _dual_result(['甲辛乙壬', '丙癸丁子', '替丑己寅']),  # missing last
        _dual_result(['甲辛乙壬', '替癸丁子', '替丑己寅庚']),  # two differences
        _dual_result(['甲辛乙壬', '丙癸丁子', '替丑己寅庚'], .719),
        _dual_result(['甲辛乙壬', '丙癸丁子', '替丑己寅庚'], .725),
    ):
        with patch('ocr.detection_recovery._reader', return_value=rejected):
            assert recover_segments(image, [block], [])[0] is block
    candidate['segments'][2]['group_id'] = 'other'
    with patch('ocr.detection_recovery._reader', return_value=candidate):
        assert recover_segments(image, [block], [])[0] is block


def test_fragmented_single_glyphs_need_dual_or_flip_evidence():
    image = np.full((160, 100), 255, np.uint8)
    block = _block('甲', .8)
    candidate = {'text': '甲乙', 'conf': .9,
                 'segments': [{'text': '甲', 'bbox': [10, 10, 30, 50]},
                              {'text': '乙', 'bbox': [10, 60, 30, 100]}]}
    with patch('ocr.detection_recovery._reader', return_value=candidate):
        assert recover_segments(image, [block], [])[0] is block
        result = recover_segments(image, [block], [{'line_id': 'line', 'flipped': True}])[0]
    assert result.text == '甲乙'
