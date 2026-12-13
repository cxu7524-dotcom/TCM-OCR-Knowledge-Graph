from copy import deepcopy

import numpy as np
import pytest

from app.schemas import Block, source_hash_of
from ocr.mixed_rebuild import rebuild_block
from ocr.normalize import normalize_text


class Reader:
    def __init__(self, large=None):
        self.large = large or {}
        self.calls = []

    def read(self, bbox, *, small, existing=None):
        self.calls.append((tuple(bbox), small, deepcopy(existing)))
        if small:
            return existing['text'], existing['conf']
        return self.large.get(tuple(bbox), ('', .9))


def group(gid, top, bottom, right='五錢', left='黃土', left_bottom=None):
    left_bottom = left_bottom or bottom
    return {'group_id': gid, 'group_bbox': [10, top, 50, bottom],
            'right': {'bbox': [30, top, 50, bottom], 'text': right, 'conf': .91, 'side_status': 'ok'},
            'left': {'bbox': [10, top, 30, left_bottom], 'text': left, 'conf': .9, 'side_status': 'repaired'}}


def block(text='茯苓黃土', segments=None):
    return Block(page_id='p', line_id='l', bbox=[10, 0, 50, 120], text=text,
                 text_original='原始', segments=segments or [])


def image():
    return np.full((130, 60, 3), 255, dtype=np.uint8)


def test_p35_five_qian_and_huangtu_with_prefix_suffix():
    b = block('茯苓黃土')
    g = group('p35', 30, 80)
    old_b, old_g = deepcopy(b), deepcopy(g)
    reader = Reader({(10, 0, 50, 30): ('茯苓', .9), (10, 80, 50, 120): ('黃土', .9)})
    # 黃土 belongs to the large suffix in this geometry, not to the left track.
    g['left']['text'] = '二錢'
    old_g = deepcopy(g)
    result = rebuild_block(image(), b, [g], reader)
    assert result.text == '茯苓五錢二錢黃土'
    assert result.quote == result.text and result.text_norm == normalize_text(result.text)
    assert result.source_hash == source_hash_of('p', 'l', b.bbox, result.text)
    assert result.text_original == '原始' and b == old_b and g == old_g
    assert [s['seg_type'] for s in result.segments] == ['large', 'dual_right', 'dual_left', 'large']
    assert result.segments[1]['group_id'] == 'p35'
    assert all('segment_id' in s and 'parent_segment_ids' in s for s in result.segments)
    assert all(10 <= c[0][0] < c[0][2] <= 50 for c in reader.calls)


def test_p39_tail_misplaced_in_old_large_is_not_duplicated():
    old = [{'segment_id': 'old-large', 'bbox': [10, 0, 50, 120], 'seg_type': 'large', 'text': '甘草錢白朮', 'conf': .9}]
    b = block('甘草錢白朮', old)
    g = group('p39', 30, 80, '各三錢', '末', 55)
    r = Reader({(10, 0, 50, 30): ('甘草', .9), (10, 80, 50, 120): ('白朮', .9)})
    out = rebuild_block(image(), b, [g], r)
    assert out.text == '甘草各三錢末白朮'
    assert out.text.count('錢') == 1
    assert all(s['parent_segment_ids'] == ['old-large'] for s in out.segments)
    assert out.segments[2]['bbox'] == [10, 30, 30, 55]


def test_multiple_groups_preserve_single_track_and_complete_replaces_short_group():
    old = [dict(segment_id='single', seg_type='single_track', bbox=[30, 0, 50, 10], text='先', conf=.9),
           dict(segment_id='short-r', seg_type='dual_right', group_id='old', bbox=[30, 25, 50, 40], text='五', conf=.9),
           dict(segment_id='short-l', seg_type='dual_left', group_id='old', bbox=[10, 25, 30, 40], text='二', conf=.9)]
    b = block('先五分', old)
    reader = Reader({(10, 50, 50, 70): ('間', .8)})
    out = rebuild_block(image(), b, [group('b', 70, 100, '一', '錢'), group('a', 20, 50, '五分', '二')], reader)
    assert out.text == '先五分二間一錢'
    assert out.segments[0]['segment_id'] == 'single'
    assert out.segments[1]['parent_segment_ids'] == ['short-r', 'short-l']
    assert [s['group_id'] for s in out.segments if s['seg_type'].startswith('dual_')] == ['a', 'a', 'b', 'b']
    assert b.segments == old


@pytest.mark.parametrize('change', ['neighbor', 'overlap', 'invalid_status', 'missing', 'omission', 'cut', 'partial_old'])
def test_unsafe_candidate_returns_none(change):
    b = block('甲')
    g = group('a', 30, 70, '一', '二')
    gs = [g]
    im = image()
    reader = Reader({(10, 0, 50, 30): ('甲', .9)})
    if change == 'neighbor':
        g['group_bbox'][0] = 9
    elif change == 'overlap':
        gs.append(group('b', 60, 90))
    elif change == 'invalid_status':
        g['left']['side_status'] = 'pending_validation'
    elif change == 'missing':
        g['left']['text'] = ''
    elif change == 'omission':
        reader.large.clear()
    elif change == 'cut':
        im[25:35, 20:25] = 0
    else:
        b.segments = [dict(seg_type='single_track', bbox=[30, 20, 50, 40], text='甲')]
    assert rebuild_block(im, b, gs, reader) is None


def test_short_group_must_be_covered_on_each_side():
    old = [dict(seg_type='dual_right', group_id='old', bbox=[30, 35, 50, 45], text='五'),
           dict(seg_type='dual_left', group_id='old', bbox=[10, 35, 30, 45], text='分')]
    assert rebuild_block(image(), block('五分', old), [group('new', 30, 70, '五錢', '二')], Reader()) is None


def test_reader_exception_returns_none():
    class BrokenReader:
        def read(self, *args, **kwargs):
            raise RuntimeError('offline')

    assert rebuild_block(image(), block(), [group('a', 30, 70)], BrokenReader()) is None


def test_partial_segments_preserve_untouched_and_allow_tail_reassignment():
    old = [dict(seg_type='large', bbox=[10, 0, 50, 32], text='甘草', conf=.9),
           dict(seg_type='dual_right', group_id='old', bbox=[30, 31, 50, 55], text='各三', conf=.9),
           dict(seg_type='dual_left', group_id='old', bbox=[10, 31, 30, 55], text='酒炒', conf=.9),
           dict(seg_type='large', bbox=[10, 56, 50, 80], text='錢', conf=.9)]
    out = rebuild_block(image(), block('甘草各三酒炒錢', old), [group('new', 30, 80, '各三錢', '酒炒', 55)], Reader())
    assert out and out.text == '甘草各三錢酒炒'
    assert out.segments[0]['text'] == '甘草'


def test_preserved_pair_uses_new_group_id_and_original_text():
    old = [dict(seg_type='dual_right', group_id='old', bbox=[30, 30, 50, 70], text='各一錢半', conf=.9),
           dict(seg_type='dual_left', group_id='old', bbox=[10, 30, 30, 70], text='酒炒', conf=.9)]
    out = rebuild_block(image(), block('各一錢半酒炒', old), [group('new', 30, 70, '各一錢', '酒炒')], Reader())
    assert out and out.text == '各一錢半酒炒'
    assert [s['group_id'] for s in out.segments] == ['new', 'new']


def test_unsegmented_mixed_ocr_does_not_require_wrong_old_characters():
    out = rebuild_block(image(), block('杏仁祛波'), [group('new', 30, 80, '七枚去皮', '尖研')],
                        Reader({(10, 0, 50, 30): ('杏仁', .9)}))
    assert out and out.text == '杏仁七枚去皮尖研'


def test_large_gap_empty_with_visible_ink_is_rejected():
    im = image(); im[5:20, 20:30] = 0
    assert rebuild_block(im, block('正文'), [group('g', 30, 80)], Reader()) is None


def test_true_glyph_cut_is_rejected():
    im = image(); im[25:35, 20:25] = 0
    assert rebuild_block(im, block('甲'), [group('g', 30, 80)], Reader({(10, 0, 50, 30): ('甲', .9)})) is None



def test_small_bbox_extension_is_reflected_in_output_and_hash():
    g = group('g', 30, 80)
    g['group_bbox'][3] = 123
    g['right']['bbox'][3] = 123
    g['left']['bbox'][3] = 123
    out = rebuild_block(image(), block('甲'), [g], Reader({(10, 0, 50, 30): ('甲', .9)}))
    assert out and out.bbox == [10, 0, 50, 123]
    assert out.source_hash == source_hash_of('p', 'l', out.bbox, out.text)


def test_dose_extension_with_second_quantity_is_rejected():
    old = [dict(seg_type='dual_right', group_id='old', bbox=[30, 30, 50, 70], text='五錢', conf=.9),
           dict(seg_type='dual_left', group_id='old', bbox=[10, 30, 30, 70], text='炒', conf=.9)]
    assert rebuild_block(image(), block('五錢炒', old), [group('g', 30, 70, '五錢二錢', '炒')], Reader()) is None


def test_short_edge_gap_does_not_add_spurious_ocr():
    old = [dict(seg_type='single_track', bbox=[30, 0, 50, 29], text='先', conf=.9)]
    out = rebuild_block(image(), block('先', old), [group('g', 30, 120)], Reader({(10, 29, 50, 30): ('一', .9)}))
    assert out and out.text == '先五錢黃土'


def test_old_segment_near_box_edge_is_clamped_and_preserved():
    old = [dict(seg_type='large', bbox=[9, 0, 51, 30], text='正文', conf=.9)]
    out = rebuild_block(image(), block('正文', old), [group('g', 30, 80)], Reader())
    assert out and out.text == '正文五錢黃土'
    assert out.segments[0]['bbox'] == [10, 0, 50, 30]



def test_old_internal_whitespace_and_tiny_margin_are_not_read():
    old = [dict(seg_type='large', bbox=[10, 0, 50, 20], text='甲'),
           dict(seg_type='large', bbox=[10, 40, 50, 60], text='乙'),
           dict(seg_type='single_track', bbox=[30, 90, 50, 119], text='丙')]
    r = Reader({(10, 20, 50, 40): ('烟', .9), (10, 119, 50, 120): ('EP', .9)})
    out = rebuild_block(image(), block('甲乙丙', old), [group('g', 60, 90, '一', '二')], r)
    assert out and out.text == '甲乙一二丙'
    assert not any(not small for _, small, _ in r.calls)


@pytest.mark.parametrize('noise', ['—', 'EP', '123'])
def test_non_classical_gap_read_is_discarded(noise):
    r = Reader({(10, 0, 50, 30): (noise, .9)})
    out = rebuild_block(image(), block('', []), [group('g', 30, 120)], r)
    assert out is not None and out.text == '五錢黃土'


def test_old_glyphs_survive_equal_and_completed_track():
    old = [dict(seg_type='dual_right', group_id='old', bbox=[30, 35, 50, 45], text='五錢'),
           dict(seg_type='dual_left', group_id='old', bbox=[10, 35, 30, 45], text='黃土')]
    out = rebuild_block(image(), block('五錢黃土', old), [group('g', 30, 70, '五钱黄土', '黄土')], Reader())
    assert out and out.text == '五錢黄土黃土'


def test_overlapping_large_tail_and_single_track_variant_keep_both_groups():
    old = [dict(seg_type='large', bbox=[945, 241, 980, 518], text='人参附子'),
           dict(seg_type='single_track', alignment='right', bbox=[959, 518, 980, 571], text='二銭'),
           dict(seg_type='large', bbox=[945, 571, 980, 627], text='白'),
           dict(seg_type='dual_right', group_id='old', bbox=[963, 628, 980, 731], text='四錢黄土'),
           dict(seg_type='dual_left', group_id='old', bbox=[945, 628, 963, 731], text='拌炒')]
    b = Block(page_id='p', line_id='l', bbox=[944, 241, 981, 732], text='人参附子二銭白四錢黄土拌炒', segments=old)
    def g(gid, box, right, left):
        return dict(group_id=gid, group_bbox=box, right=dict(bbox=right[0], text=right[1], conf=.9, side_status='ok'), left=dict(bbox=left[0], text=left[1], conf=.9, side_status='ok'))
    gs = [g('a', [946,489,981,573], ([965,489,981,573], '各二錢'), ([946,489,963,519], '製')),
          g('b', [946,626,980,735], ([962,626,980,735], '四錢黄土'), ([946,626,962,683], '拌炒'))]
    out = rebuild_block(np.full((800, 1000, 3), 255, dtype=np.uint8), b, gs, Reader())
    assert out and out.text == '人参附子各二錢製白四錢黄土拌炒'
    assert [s['text'] for s in out.segments] == ['人参附子', '各二錢', '製', '白', '四錢黄土', '拌炒']


def test_two_groups_leave_intervening_large_and_single_track_untouched():
    old = [dict(seg_type='large', bbox=[853,248,883,328], text='牛夏'),
           dict(seg_type='large', bbox=[852,413,883,465], text='厚朴'),
           dict(seg_type='single_track', alignment='right', bbox=[869,470,883,548], text='薑汁炒'),
           dict(seg_type='large', bbox=[852,578,883,656], text='蒼木'),
           dict(seg_type='single_track', alignment='right', bbox=[867,670,882,705], text='一錢')]
    b = Block(page_id='p', line_id='l', bbox=[851,248,884,705], text='牛夏厚朴薑汁炒蒼木一錢', segments=old)
    def g(gid, box, rb, rt, lb, lt):
        return dict(group_id=gid, group_bbox=box, right=dict(bbox=rb, text=rt, conf=.9, side_status='ok'), left=dict(bbox=lb, text=lt, conf=.9, side_status='ok'))
    gs = [g('a', [853,303,883,331], [869,303,883,331], '鲁', [853,303,866,330], '制'),
          g('b', [851,631,882,713], [867,631,882,713], '各一錢', [851,631,865,660], '炒')]
    out = rebuild_block(np.full((800,1000,3), 255, dtype=np.uint8), b, gs, Reader())
    assert out and out.text == '牛夏鲁制厚朴薑汁炒蒼木各一錢炒'
    assert next(s for s in out.segments if s['text'] == '薑汁炒')['seg_type'] == 'single_track'


def test_variant_matching_never_changes_quantity():
    old = [dict(seg_type='single_track', alignment='right', bbox=[30,35,50,60], text='二銭')]
    assert rebuild_block(image(), block('二銭', old), [group('g', 30, 70, '各三錢', '製')], Reader()) is None


def test_large_tail_matching_candidate_is_not_duplicated():
    old = [dict(seg_type='large', bbox=[10, 0, 50, 50], text='甲乙')]
    out = rebuild_block(image(), block('甲乙', old), [group('g', 30, 80, '乙', '製')],
                        Reader({(10, 0, 50, 30): ('甲', .9)}))
    assert out and out.text == '甲乙製'


def test_overlapping_large_word_cannot_disappear_when_unmatched():
    old = [dict(seg_type='large', bbox=[10, 0, 50, 60], text='甲乙丙')]
    assert rebuild_block(image(), block('甲乙丙', old), [group('g', 20, 80, '一錢', '製')], Reader()) is None


def test_variant_with_prefix_cannot_add_a_second_quantity():
    old = [dict(seg_type='single_track', alignment='right', bbox=[30, 35, 50, 60], text='二銭')]
    assert rebuild_block(image(), block('二銭', old), [group('g', 30, 70, '各二錢三錢', '製')], Reader()) is None


def _shortened_track(old_text='次用請業', old_conf=.75, new_text='次用'):
    old = [dict(seg_type='dual_right', group_id='old', bbox=[30, 30, 50, 100], text='水泡', conf=.9),
           dict(seg_type='dual_left', group_id='old', bbox=[10, 30, 30, 100], text=old_text, conf=old_conf)]
    return block('水泡' + old_text, old), group('g', 30, 100, '水泡', new_text, 55)


def test_short_track_discards_only_weak_unreliable_suffix():
    b, g = _shortened_track()
    out = rebuild_block(image(), b, [g], Reader())
    assert out and out.segments[1]['text'] == '次用'
    assert out.segments[1]['bbox'] == [10, 30, 30, 55]


@pytest.mark.parametrize('case', ['visible_ink', 'reliable_old', 'missing_conf', 'digit', 'dose', 'not_prefix', 'weak_new'])
def test_short_track_keeps_old_text_with_its_box_when_suffix_not_proven_noise(case):
    b, g = _shortened_track()
    im = image()
    if case == 'visible_ink':
        im[70:80, 15:25] = 0
    elif case == 'reliable_old':
        b.segments[1]['conf'] = .95
    elif case == 'missing_conf':
        del b.segments[1]['conf']
    elif case == 'digit':
        b.segments[1]['text'] = '次用二'
    elif case == 'dose':
        b.segments[1]['text'] = '次用錢'
    elif case == 'not_prefix':
        b.segments[1]['text'] = '請次用'
    else:
        g['left']['conf'] = .8
    out = rebuild_block(im, b, [g], Reader())
    assert out and out.segments[1]['text'] == b.segments[1]['text']
    assert out.segments[1]['bbox'] == b.segments[1]['bbox']


def test_short_track_fails_if_old_box_cannot_be_safely_preserved():
    b, g = _shortened_track(old_conf=.95)
    b.segments[1]['bbox'][2] = 35
    assert rebuild_block(image(), b, [g], Reader()) is None


def _real_p45(folder):
    import json
    from pathlib import Path
    import cv2
    root = Path(__file__).resolve().parents[2] / 'output'
    name = '思濟堂方書__page_45.json'
    page_path = root / '混合列修复_1213' / folder / 'pages' / name
    evidence_path = root / '混合列归因_1213' / 'stage8' / name
    if not page_path.exists() or not evidence_path.exists():
        pytest.skip('P45 evaluation artifacts are unavailable')
    page = json.loads(page_path.read_text(encoding='utf8'))
    b = Block.from_dict(next(x for x in page['blocks'] if x['line_id'] == 'R007'))
    evidence = json.loads(evidence_path.read_text(encoding='utf8'))
    entries = [e for e in evidence if e['group_id'].endswith('#slot04#00')]
    g = dict(group_id=entries[0]['group_id'], group_bbox=entries[0]['group_bbox'],
             **{e['side']: e for e in entries})
    im = cv2.imdecode(np.fromfile(page['image_path'], dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        pytest.skip('P45 image is unavailable')
    return im, b, g


class P45Reader(Reader):
    # Independent production OCR readings of the actual image crops.
    def __init__(self):
        super().__init__({(799, 575, 833, 682): ('以急救之', .9134),
                          (799, 575, 833, 601): ('以', .9927)})

    def read(self, bbox, *, small, existing=None):
        if small and existing is None:
            self.calls.append((tuple(bbox), small, None))
            return {(818, 464, 833, 575): ('滚水泡五', .9599),
                    (802, 464, 817, 518): ('次用', .9414)}.get(tuple(bbox), ('', 0))
        return super().read(bbox, small=small, existing=existing)


@pytest.mark.parametrize('folder', ['baseOff', 'onFinal'])
def test_real_p45_cross_seam_body_glyph_and_fusion_validation(folder):
    from ocr.mixed_column_fusion import _quantity_preserved, _result_valid
    im, b, g = _real_p45(folder)
    original, group_before = deepcopy(b), deepcopy(g)
    r = P45Reader()
    out = rebuild_block(im, b, [g], r)
    assert out and '滚水泡五次用以急救之' in out.text
    assert '请业' not in out.text
    assert [(s['seg_type'], s['text']) for s in out.segments][1:5] == [
        ('dual_right', '滚水泡五'), ('dual_left', '次用'), ('large', '以'), ('large', '急救之')]
    assert _result_valid(out, [b], [g], out.bbox) is None
    assert _quantity_preserved([b], out)
    assert b == original and g == group_before
    assert ((799, 575, 833, 682), False, None) in r.calls


@pytest.mark.parametrize('folder', ['baseOff', 'onFinal'])
def test_real_p45_fusion_commits_recovered_glyph(folder, monkeypatch):
    from ocr import mixed_read
    from ocr.mixed_column_fusion import fuse_mixed_columns
    im, b, g = _real_p45(folder)

    class ReplayReader:
        def __init__(self, *args, **kwargs):
            self.reader = P45Reader()

        @property
        def calls(self):
            return len(self.reader.calls)

        exhausted = False

        def read(self, *args, **kwargs):
            return self.reader.read(*args, **kwargs)

    monkeypatch.setattr(mixed_read, 'MixedReader', ReplayReader)
    result, audit = fuse_mixed_columns(im, [b], [g['right'], g['left']], max_calls=24, max_seconds=120)
    assert '滚水泡五次用以急救之' in result[0].text
    assert any(row.get('adopted') and row.get('reason') == 'committed' for row in audit)


@pytest.mark.parametrize('case', ['no_reread', 'missing_tail', 'low_conf', 'quantity', 'no_whitespace', 'no_crossing'])
def test_real_p45_retraction_requires_all_evidence(case):
    im, b, g = _real_p45('baseOff')
    r = P45Reader()
    if case == 'no_reread':
        r.large.clear()
    elif case == 'missing_tail':
        r.large[(799, 575, 833, 682)] = ('以急救', .99)
    elif case == 'low_conf':
        r.large[(799, 575, 833, 682)] = ('以急救之', .7)
    elif case == 'quantity':
        b.segments[2]['text'] = '次用二'
    elif case == 'no_whitespace':
        im[530:540, 805:815] = 0
    else:
        im[575:601, 815:820] = 255
    out = rebuild_block(im, b, [g], r)
    assert out is None or all(s['text'] != '以' for s in out.segments)
    if out is not None:
        assert next(s for s in out.segments if s['seg_type'] == 'dual_left')['text'] == b.segments[2]['text']
