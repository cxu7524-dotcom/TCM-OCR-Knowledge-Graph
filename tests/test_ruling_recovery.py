import sys
from types import ModuleType

import cv2
import numpy as np

from app.schemas import Block
from ocr import ruling_recovery
from ocr.ruled_columns import Ruling


def _block(name, bbox):
    return Block(page_id='p', line_id=name, bbox=bbox, text=name, conf=.8)


def _detection(role='long', status='suppressed'):
    return dict(bbox=[62, 30, 118, 270], score=.8, status=status,
                parent_bbox=[64, 30, 116, 105], role=role, half='right')


def _setup(monkeypatch, read):
    monkeypatch.setattr(ruling_recovery, 'find_vertical_rulings',
                        lambda image, pitch: [Ruling(x, 0, .02) for x in (0, 60, 120, 180)])
    module = ModuleType('ocr.spaced_read')
    module.read_spaced = read
    monkeypatch.setitem(sys.modules, 'ocr.spaced_read', module)


def _image():
    image = np.full((320, 190), 255, np.uint8)
    for y in range(40, 251, 30):
        cv2.rectangle(image, (76, y), (105, y+15), 0, -1)
    return image


def test_missing_ink_is_reread_once_and_neighbor_is_preserved(monkeypatch):
    calls = []

    def read(image, bbox, detections, line_id):
        calls.append((image, bbox, detections, line_id))
        return dict(text='完整正文', conf=.93, segments=[
            {'bbox': [75, 40, 105, 266], 'text': '完整正文', 'conf': .93}])

    _setup(monkeypatch, read)
    short = _block('short', [64, 30, 116, 105])
    neighbor = _block('neighbor', [125, 30, 178, 270])
    detections = [_detection(), _detection()]
    result = ruling_recovery.recover_rulings(_image(), [short, neighbor], detections)
    assert len(result) == 2 and result[1] is neighbor
    assert result[0].text == '完整正文' and result[0].line_id == 'short'
    assert result[0].bbox[3] == 270 and result[0].segments[0]['bbox'] == [75, 40, 105, 266]
    assert calls[0][2] is detections and calls[0][3] == 'short' and len(calls) == 1
    assert short.text == 'short'
    assert ruling_recovery.recover_rulings(_image(), result, detections) == result
    assert len(calls) == 1


def test_crossing_fragments_can_be_reassembled_through_bottom(monkeypatch):
    calls = []
    _setup(monkeypatch, lambda *args: calls.append(args) or
           dict(text='重组正文', conf=.9, segments=[
               {'bbox': [75, 40, 105, 266], 'text': '重组正文', 'conf': .9}]))
    top = _block('top', [64, 30, 130, 170])
    bottom = _block('bottom', [64, 145, 130, 290])
    neighbor = _block('neighbor', [130, 30, 177, 290])
    result = ruling_recovery.recover_rulings(_image(), [top, neighbor, bottom], [_detection()])
    assert len(result) == 2 and result[1] is neighbor
    assert result[0].bbox[3] == 290 and result[0].text_original == 'topbottom'
    assert calls[0][0][150, 125] == 255  # The sloping right boundary is masked.


def test_failed_reader_and_unsupported_candidates_leave_blocks_untouched(monkeypatch):
    calls = []
    _setup(monkeypatch, lambda *args: calls.append(args) or None)
    blocks = [_block('short', [64, 30, 116, 105])]
    assert ruling_recovery.recover_rulings(_image(), blocks, [_detection()]) == blocks
    assert len(calls) == 2
    calls.clear()
    assert ruling_recovery.recover_rulings(_image(), blocks, [_detection(role='duplicate')]) == blocks
    assert ruling_recovery.recover_rulings(np.full((320, 190), 255, np.uint8), blocks, [_detection()]) == blocks
    assert not calls


def test_retries_with_narrower_mask_when_result_is_incomplete(monkeypatch):
    calls = []

    def read(image, bbox, detections, line_id):
        calls.append((int(image[100, 67]), int(image[100, 69])))
        segment = {'bbox': [75, 40, 105, 55 if len(calls) == 1 else 266],
                   'text': '正文', 'conf': .9}
        return dict(text='正文', conf=.9, segments=[segment])

    _setup(monkeypatch, read)
    image = _image()
    image[100, 67:70] = 0
    result = ruling_recovery.recover_rulings(image, [_block('short', [64, 30, 116, 105])], [_detection()])
    assert calls == [(255, 0), (0, 0)]
    assert result[0].text == '正文' and image[100, 67] == 0


def test_wider_column_uses_six_percent_first(monkeypatch):
    calls = []
    monkeypatch.setattr(ruling_recovery, 'find_vertical_rulings',
                        lambda image, pitch: [Ruling(x, 0, 0) for x in (0, 60, 120, 190)])
    module = ModuleType('ocr.spaced_read')

    def read(image, bbox, detections, line_id):
        calls.append(int(image[100, 125]))
        return dict(text='正文', conf=.9, segments=[
            {'bbox': [130, 40, 175, 266], 'text': '正文', 'conf': .9}])

    module.read_spaced = read
    monkeypatch.setitem(sys.modules, 'ocr.spaced_read', module)
    image = np.full((320, 200), 255, np.uint8)
    for y in range(40, 251, 30):
        cv2.rectangle(image, (135, y), (165, y+15), 0, -1)
    image[100, 125] = 0
    detection = dict(bbox=[122, 30, 188, 270], parent_bbox=[123, 30, 185, 105],
                     role='long', status='suppressed')
    result = ruling_recovery.recover_rulings(image, [_block('short', [123, 30, 185, 105])], [detection])
    assert calls == [0] and result[0].text == '正文'


def test_boundary_parent_and_nearby_fragments_preserve_neighbor(monkeypatch):
    _setup(monkeypatch, lambda *args: dict(text='完整正文', conf=.9, segments=[
        {'bbox': [75, 40, 105, 266], 'text': '完整正文', 'conf': .9}]))
    detection = _detection()
    detection['parent_bbox'] = [115, 60, 125, 100]
    top = _block('top', [64, 35, 116, 90])
    bottom = _block('bottom', [64, 265, 116, 290])
    neighbor = _block('neighbor', [125, 30, 178, 270])
    result = ruling_recovery.recover_rulings(_image(), [top, neighbor, bottom], [detection])
    assert len(result) == 2 and result[1] is neighbor
    assert result[0].bbox[3] == 290 and result[0].text_original == 'topbottom'


def test_low_confidence_or_missing_coverage_is_not_adopted(monkeypatch):
    for response in (dict(text='正文', conf=.2, segments=[]),
                     dict(text='正文', conf=.9, segments=[]),
                     dict(text='正文', conf=.9, segments=[
                         {'bbox': [75, 40, 105, 55], 'text': '正文', 'conf': .9}])):
        _setup(monkeypatch, lambda *args: response)
        blocks = [_block('short', [64, 30, 116, 105])]
        assert ruling_recovery.recover_rulings(_image(), blocks, [_detection()]) == blocks


def _tail_case(monkeypatch, reads):
    image = np.zeros((150, 125), np.uint8)
    ink = np.zeros_like(image, dtype=bool)
    ink[10:40, 40:55] = True
    ink[50:145, 30:50] = True
    ink[50:145, 90:110] = True
    monkeypatch.setattr(ruling_recovery, '_bands',
                        lambda local, width: [(10, 40), (50, 95), (95, 145)])
    monkeypatch.setattr(ruling_recovery, 'prepare_track_crop',
                        lambda crop, **kwargs: crop)
    crops = []
    answers = iter(reads)

    def recognize(crop):
        crops.append(crop.shape)
        return next(answers)

    monkeypatch.setattr(ruling_recovery, 'recognize_crop', recognize)
    accepted = ('正文半', .9, [dict(seg_type='large', bbox=[10, 0, 125, 150],
                                   text='正文半', conf=.9)])
    result = ruling_recovery._review_tail(image, image, ink, [10, 0, 125, 150],
                                          Ruling(10, 0, .1), Ruling(110, 0, .1),
                                          accepted, 'line')
    return result, accepted, crops


def test_review_tail_merges_adjacent_bands_and_clips_sloping_left_edge(monkeypatch):
    result, _, crops = _tail_case(monkeypatch, [
        ('正文', .997), ('一钱', .602), ('一錢', .630), ('半', .835), ('半', .9)])
    assert result[0] == '正文一钱半'
    prefix, right, left = result[2]
    assert prefix['bbox'] == [10, 0, 125, 40]
    assert right['bbox'] == [70, 40, 125, 150]
    assert left['bbox'] == [25, 40, 70, 150]
    assert crops[-2:] == [(45, 110), (110, 45)]
    assert right['evidence_status'] == left['evidence_status'] == '待核'


def test_review_tail_rejects_disagreeing_recognitions(monkeypatch):
    result, accepted, crops = _tail_case(monkeypatch, [
        ('正文', .99), ('一钱', .8), ('二钱', .8), ('半', .8), ('半', .8)])
    assert len(crops) == 5
    assert result is accepted
