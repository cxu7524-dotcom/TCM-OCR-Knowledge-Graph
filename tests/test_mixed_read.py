import numpy as np
import pytest

from ocr.mixed_read import MixedReader


def page(height=90, width=30):
    image = np.full((height, width), 255, dtype=np.uint8)
    image[5:height-5, width//3:2*width//3] = 0
    return image


def sequence(*results):
    seen = []
    def recognize(crop):
        seen.append(crop.shape)
        return results[min(len(seen)-1, len(results)-1)]
    return recognize, seen


def test_trusted_existing_and_cache():
    fn, seen = sequence(('药', .95))
    reader = MixedReader(page(), rec_fn=fn)
    assert reader.read((0, 0, 30, 90), existing={'text': '药', 'conf': .9, 'side_status': 'ok'}) == ('药', .9)
    assert not seen
    assert reader.read((0, 0, 30, 90)) == ('药', .95)
    assert reader.read((0, 0, 30, 90)) == ('药', .95)
    assert reader.calls == len(seen) == 1


def test_call_and_time_budgets(monkeypatch):
    fn, seen = sequence(('', 0))
    reader = MixedReader(page(), max_calls=1, rec_fn=fn)
    assert reader.read((0, 0, 30, 90)) == ('', 0.0)
    assert reader.exhausted and reader.calls == 1
    assert reader.read((0, 0, 30, 90)) == ('', 0.0)
    assert len(seen) == 1
    clock = iter([10, 11])
    monkeypatch.setattr('ocr.mixed_read.time.monotonic', lambda: next(clock))
    reader = MixedReader(page(), max_seconds=1, rec_fn=fn)
    assert reader.read((0, 0, 30, 90)) == ('', 0.0)
    assert reader.calls == 0


def test_dose_conflict_keeps_existing_or_pending():
    fn, _ = sequence(('三钱', .75))
    reader = MixedReader(page(), rec_fn=fn)
    assert reader.read((0, 0, 30, 90), existing={'text': '二钱', 'conf': .6, 'side_status': 'ok'}) == ('二钱', .6)
    fn, _ = sequence(('二钱', .6), ('三钱', .9))
    assert MixedReader(page(), rec_fn=fn).read((0, 0, 30, 90)) == ('', 0.0)


@pytest.mark.parametrize('small,height', [(True, 30), (True, 90), (False, 30), (False, 90)])
def test_single_character_and_track_sizes(small, height):
    fn, seen = sequence(('药', .9))
    reader = MixedReader(page(height), rec_fn=fn)
    assert reader.read((0, 0, 30, height), small=small) == ('药', .9)
    assert len(seen) == 1
    assert seen[0][0] > 30 and seen[0][1] > 30


def test_repaired_low_confidence_and_variants():
    fn, seen = sequence(('药', .5), ('药', .6), ('药', .8))
    reader = MixedReader(page(), rec_fn=fn)
    assert reader.read((0, 0, 30, 90), existing={'text': '药', 'conf': .9, 'side_status': 'repaired'}) == ('药', .8)
    assert len(seen) == 3
    assert seen[0] != seen[1] and seen[2][1] > seen[0][1]


def test_reject_invalid_boxes_blank_and_bad_confidence():
    fn, seen = sequence(('坏', float('nan')), ('坏', 1.1), ('\ufffd', .9))
    reader = MixedReader(page(), rec_fn=fn)
    for bbox in ((-1, 0, 30, 90), (0, 0, 31, 90), (0, 0, 0, 10), (0, 0, float('nan'), 10), (0, 0, 1.5, 10)):
        assert reader.read(bbox) == ('', 0.0)
    assert MixedReader(np.full((20, 20), 255, np.uint8), rec_fn=fn).read((0, 0, 20, 20)) == ('', 0.0)
    assert not seen
    assert reader.read((0, 0, 30, 90)) == ('', 0.0)
    assert reader.calls == 3


def test_dose_truncation_uses_geometry_and_reading():
    fn, seen = sequence(('二钱', .7), ('二钱', .8), ('二钱', .9))
    reader = MixedReader(page(150, 30), rec_fn=fn)
    reader.read((0, 0, 30, 150), existing={'text': '二钱', 'conf': .95, 'side_status': 'ok'})
    assert len(seen) == 1


def test_long_complete_dose_and_short_truncated_dose():
    fn, seen = sequence(('不同', .99))
    reader = MixedReader(page(600, 30), rec_fn=fn)
    text = '人參白术茯苓甘草各三錢半'
    assert reader.read((0, 0, 30, 600), existing={'text': text, 'conf': .95, 'side_status': 'ok'}) == (text, .95)
    assert not seen
    fn, seen = sequence(('三錢', .99))
    reader = MixedReader(page(150, 30), rec_fn=fn)
    assert reader.read((0, 0, 30, 150), existing={'text': '二錢', 'conf': .95, 'side_status': 'ok'}) == ('二錢', .95)
    assert len(seen) == 1


@pytest.mark.parametrize('repair', [dict(side_status='repaired'), dict(side_status='ok', repaired=True),
                                    dict(side_status='ok', bbox_source='mixed_boundary_repaired')])
def test_repaired_box_never_uses_inherited_prior(repair):
    prior = dict(text='二錢', conf=.99, **repair)
    fn, _ = sequence(('三錢', .95))
    assert MixedReader(page(), rec_fn=fn).read((0, 0, 30, 90), existing=prior) == ('三錢', .95)
    assert MixedReader(page(), max_calls=0).read((0, 0, 30, 90), existing=prior) == ('', 0.0)


@pytest.mark.parametrize('small', [False, True])
def test_empty_read_is_conservative_and_valid_prior_survives_budget(small):
    fn, _ = sequence(('', 0))
    reader = MixedReader(page(), rec_fn=fn)
    assert reader.read((0, 0, 30, 90), small=small) == ('', 0.0)
    prior = {'text': '二錢', 'conf': .6, 'side_status': 'ok'}
    reader = MixedReader(page(), max_calls=0, rec_fn=fn)
    assert reader.read((0, 0, 30, 90), small=small, existing=prior) == ('二錢', .6)


def test_ok_prior_uses_at_most_one_call_and_preserves_conflict():
    fn, seen = sequence(('三錢', .99), ('四錢', .99))
    reader = MixedReader(page(), rec_fn=fn)
    prior = {'text': '二錢', 'conf': .6, 'side_status': 'ok'}
    assert reader.read((0, 0, 30, 90), existing=prior) == ('二錢', .6)
    assert reader.read((0, 0, 30, 90), existing=prior) == ('二錢', .6)
    assert len(seen) == 1


def test_page_budget_is_available_after_long_complete_priors():
    image = np.tile(page(600, 30), (1, 25))
    fn, seen = sequence(('新字', .95))
    reader = MixedReader(image, max_calls=24, max_seconds=60, rec_fn=fn)
    prior = {'text': '人參白术茯苓甘草各三錢半', 'conf': .95, 'side_status': 'ok'}
    for i in range(24):
        assert reader.read((i * 30, 0, (i + 1) * 30, 600), existing=prior) == (prior['text'], .95)
    assert not seen and not reader.exhausted
    assert reader.read((720, 0, 750, 600)) == ('新字', .95)
    assert reader.calls == 1


@pytest.mark.parametrize('page_no,bbox,text', [
    (49, (158, 300, 176, 410), '七枚去皮'),
    (50, (353, 630, 371, 740), '各一錢半'),
])
def test_reference_dose_tracks_keep_full_prior(page_no, bbox, text):
    import cv2
    from pathlib import Path
    path = Path('古籍评测集/双轨小字页/思濟堂方書') / f'page_{page_no}.png'
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    fn, seen = sequence((text[:-1], .99))
    reader = MixedReader(image, rec_fn=fn)
    prior = {'text': text, 'conf': .95, 'side_status': 'ok'}
    assert reader.read(bbox, existing=prior) == (text, .95)
    assert len(seen) <= 1
