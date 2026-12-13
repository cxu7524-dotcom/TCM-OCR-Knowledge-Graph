from copy import deepcopy
from pathlib import Path
from types import ModuleType
import sys

import numpy as np
import pytest
from app.schemas import Block
from ocr.mixed_column_fusion import fuse_mixed_columns


def _require_local_file(path, kind):
    path = Path(path)
    if not path.exists():
        pytest.skip(f"missing {kind}: {path}")
    return path


def _require_ocr_models():
    from rapidocr_onnxruntime.main import DEFAULT_CFG_PATH
    from rapidocr_onnxruntime.utils import read_yaml, update_model_path
    from ocr.recognize import resolve_rec_model, _resolve_rapid_det_model

    config = update_model_path(read_yaml(DEFAULT_CFG_PATH))
    paths = {
        'recognition model': resolve_rec_model()[0] or config['Rec']['model_path'],
        'detection model': _resolve_rapid_det_model()[0] or config['Det']['model_path'],
        'classification model': config['Cls']['model_path'],
    }
    for kind, path in paths.items():
        _require_local_file(path, kind)


def block(box, text='旧', ref='a', order=1, **kw):
    return Block(page_id='p', line_id=ref, block_ref=ref, bbox=box, text=text,
                 reading_order=order, **kw)


def group(gid='g', box=(40, 20, 60, 100)):
    return {'group_id': gid, 'group_bbox': list(box),
            'right': {'bbox': [50, 20, 60, 100]}, 'left': {'bbox': [40, 20, 50, 100]}}


@pytest.fixture
def env(monkeypatch):
    state = {'groups': [group()], 'calls': 0, 'width': 25, 'rebuild': None}
    modules = {}
    for name in ('mixed_boundary', 'mixed_candidates', 'mixed_geometry', 'mixed_read', 'mixed_rebuild', 'mixed_dense'):
        module = ModuleType('ocr.' + name)
        modules[name] = module
        monkeypatch.setitem(sys.modules, module.__name__, module)
        import ocr
        monkeypatch.setattr(ocr, name, module, raising=False)
    modules['mixed_boundary'].repair_pending_lanes = lambda image, evidence: deepcopy(evidence)
    modules['mixed_candidates'].select_groups = lambda image, evidence: deepcopy(state['groups'])
    modules['mixed_geometry'].estimate_physical_width = lambda image, blocks, frame: state['width']
    class Reader:
        def __init__(self, image, *, max_calls, max_seconds):
            self.calls = 0
            self.exhausted = max_calls <= 0 or max_seconds <= 0
    modules['mixed_read'].MixedReader = Reader
    def rebuild(image, parent, groups, reader):
        reader.calls += 1
        state['calls'] += 1
        if state['rebuild']:
            return state['rebuild'](parent, groups)
        parent.segments = [dict(seg_type='dual_' + side, group_id=g['group_id'], text=t)
                           for g in groups for side, t in [('right', '右'), ('left', '左')]]
        parent.text = ''.join(s['text'] for s in parent.segments)
        parent.quote = parent.text
        return parent
    modules['mixed_rebuild'].rebuild_block = rebuild
    return state


def test_replaces_short_box_and_preserves_inputs(env):
    image = np.full((200, 200), 255, np.uint8)
    blocks = [block([42, 30, 58, 60])]
    evidence = [{'value': [1]}]
    before = deepcopy(blocks), deepcopy(evidence), image.copy()
    out, audit = fuse_mixed_columns(image, blocks, evidence)
    assert out[0].text == '右左' and audit[0]['adopted']
    assert blocks == before[0] and evidence == before[1] and np.array_equal(image, before[2])
    assert audit[-1]['calls'] == 1


def test_two_narrow_sources_and_mapping(env):
    blocks = [block([50, 20, 60, 100], ref='right'), block([40, 20, 50, 100], ref='left', order=2)]
    out, audit = fuse_mixed_columns(np.full((200, 200), 255, np.uint8), blocks, [])
    assert len(out) == 1 and out[0].text == '右左'
    assert audit[0]['source_refs'] == ['right', 'left']


def test_rule_and_reference_protect_originals(env):
    image = np.full((200, 200), 255, np.uint8)
    image[:, 49] = 0
    blocks = [block([51, 20, 60, 100], ref='r'), block([40, 20, 49, 100], ref='l', order=2)]
    out, audit = fuse_mixed_columns(image, blocks, [])
    assert out == blocks and audit[0]['reason'] == 'vertical_rule' and env['calls'] == 0
    image[:, 49] = 255
    blocks[1].parent_block_ref = 'r'
    _, audit = fuse_mixed_columns(image, blocks, [])
    assert audit[0]['reason'] == 'protected_block'


def test_preserves_long_original_and_budget(env):
    blocks = [block([40, 0, 60, 150], text='大字正文')]
    image = np.full((200, 200), 255, np.uint8)
    out, audit = fuse_mixed_columns(image, blocks, [])
    assert out == blocks and audit[0]['reason'] == 'protected_original_text'
    out, audit = fuse_mixed_columns(image, blocks, [], max_calls=0)
    assert out == blocks and audit[0]['reason'] == 'budget_exhausted'


def test_rebuild_failure_and_bad_segments_are_atomic(env):
    blocks = [block([40, 20, 60, 100])]
    image = np.full((200, 200), 255, np.uint8)
    def fail(parent, groups):
        parent.text = '污染'
        raise ValueError()
    env['rebuild'] = fail
    out, audit = fuse_mixed_columns(image, blocks, [])
    assert out == blocks and blocks[0].text == '旧' and audit[0]['reason'] == 'processing_error'
    def mismatch(parent, groups):
        parent.text = '不一致'; parent.segments = [{'text': '别的'}]; return parent
    env['rebuild'] = mismatch
    out, audit = fuse_mixed_columns(image, blocks, [])
    assert out == blocks and audit[0]['reason'] == 'segment_text_mismatch'


def test_no_groups_still_reports_statistics(env):
    env['groups'] = []
    blocks = [block([40, 20, 60, 100])]
    out, audit = fuse_mixed_columns(np.full((200, 200), 255, np.uint8), blocks, [])
    assert out == blocks and audit == [{'type': 'stats', 'groups': 0, 'committed': 0, 'rejected': 0, 'calls': 0, 'exhausted': False}]


def test_long_text_inside_group_can_change_and_reversed_lanes_are_protected(env):
    image = np.full((200, 200), 255, np.uint8)
    blocks = [block([40, 20, 60, 100], text='已经正确的正文')]
    out, audit = fuse_mixed_columns(image, blocks, [])
    assert out[0].text == '右左' and audit[0]['adopted']
    blocks[0] = block([40, 20, 60, 100])
    def reverse(parent, groups):
        parent.segments = [dict(seg_type='dual_left', group_id='g', text='左'),
                           dict(seg_type='dual_right', group_id='g', text='右')]
        parent.text = '左右'
        return parent
    env['rebuild'] = reverse
    out, audit = fuse_mixed_columns(image, blocks, [])
    assert out == blocks and audit[0]['reason'] == 'invalid_segment_order'


def test_dependency_image_mutation_does_not_change_input(env, monkeypatch):
    import ocr.mixed_boundary as boundary
    def mutate(image, evidence):
        image[:] = 0
        return evidence
    monkeypatch.setattr(boundary, 'repair_pending_lanes', mutate)
    image = np.full((200, 200), 255, np.uint8)
    fuse_mixed_columns(image, [block([40, 20, 60, 100])], [])
    assert (image == 255).all()


@pytest.mark.parametrize('boxes,band', [
    ([[133, 244, 169, 514], [138, 465, 168, 708]], [136, 461, 169, 570]),  # P35 R019/R020
    ([[338, 574, 371, 737], [336, 632, 352, 681]], [338, 640, 368, 675]),  # P50 embedded
    ([[897, 238, 931, 571]], [898, 300, 930, 400]),  # P39 R007
    ([[50, 20, 61, 100], [40, 20, 52, 100]], [40, 20, 61, 100]),  # overlapping lanes
])
def test_real_column_shapes_reach_rebuild(env, boxes, band):
    mid = (band[0] + band[2]) // 2
    env['groups'] = [dict(group_id='g', group_bbox=band,
                          left={'bbox': [band[0], band[1], mid, band[3]]},
                          right={'bbox': [mid, band[1], band[2], band[3]]})]
    blocks = [block(b, text='', ref=str(i), order=i) for i, b in enumerate(boxes)]
    # Ordinary aligned columns must not depend on a ruled-page pitch estimate.
    env['width'] = 26 if len(boxes) == 2 and boxes[0][0] == 50 else None
    out, audit = fuse_mixed_columns(np.full((804, 2048), 255, np.uint8), blocks, [])
    assert env['calls'] == 1, audit
    assert audit[0]['adopted'] and audit[0]['source_indices'] == list(range(len(boxes)))
    assert audit[0]['source_refs'] == [str(i) for i in range(len(boxes))]
    assert audit[0]['target_ref'] == '0'
    assert all(type(x) is int for x in out[0].bbox)


def test_merge_passes_original_segments_and_baselines_in_source_order(env):
    segment = dict(seg_type='large', text='上', bbox=[40, 0, 60, 20], segment_id='s')
    blocks = [block([40, 0, 60, 100], '甲', ref='first', segments=[segment]),
              block([41, 20, 60, 100], '乙', ref='second', segments=[deepcopy(segment)])]
    def inspect(parent, groups):
        assert parent.text_original == '甲乙'
        assert parent.segments == [segment]
        parent.segments = [segment, dict(seg_type='dual_right', group_id='g', text='右'),
                           dict(seg_type='dual_left', group_id='g', text='左')]
        parent.text = '上右左'
        return parent
    env['rebuild'] = inspect
    out, audit = fuse_mixed_columns(np.full((200, 200), 255, np.uint8), blocks, [])
    assert audit[0]['adopted'], audit
    assert out[0].text_original == '甲乙'


def test_unrelated_segments_and_result_geometry_are_guarded(env):
    segment = dict(seg_type='large', text='不可吞字', bbox=[40, 0, 60, 20], segment_id='s')
    blocks = [block([40, 0, 60, 100], '不可吞字旧', segments=[segment])]
    image = np.full((200, 200), 255, np.uint8)
    out, audit = fuse_mixed_columns(image, blocks, [])
    assert out == blocks and audit[0]['reason'] == 'protected_large_text'
    def invalid_geometry(parent, groups):
        parent.segments = [segment, dict(seg_type='dual_right', group_id='g', text='右', bbox=[50, 20, 51, 21]),
                           dict(seg_type='dual_left', group_id='g', text='左')]
        parent.text = '不可吞字右左'
        return parent
    env['rebuild'] = invalid_geometry
    out, audit = fuse_mixed_columns(image, blocks, [])
    assert out == blocks and audit[0]['reason'] == 'invalid_segment_geometry'


def test_pitch_cached_per_half_and_pixel_contact_does_not_claim(env, monkeypatch):
    import ocr.mixed_geometry as geometry
    estimates = []
    monkeypatch.setattr(geometry, 'estimate_physical_width',
                        lambda image, blocks, frame: estimates.append(frame) or 25)
    def band(gid, x):
        return {'group_id': gid, 'group_bbox': [x, 20, x+20, 100],
                'left': {'bbox': [x, 20, x+10, 100]},
                'right': {'bbox': [x+10, 20, x+20, 100]}}
    env['groups'] = [band('a', 10), band('b', 60)]
    blocks = [block([20, 20, 30, 100], '', 'a1'), block([10, 20, 20, 100], '', 'a2'),
              block([70, 20, 80, 100], '', 'b1'), block([60, 20, 70, 100], '', 'b2'),
              block([79, 20, 95, 100], '', 'neighbor')]
    out, audit = fuse_mixed_columns(np.full((200, 200), 255, np.uint8), blocks, [])
    assert [r['source_indices'] for r in audit[:-1]] == [[0, 1], [2, 3]]
    assert len(estimates) == 1 and out[-1] == blocks[-1]


def test_unsegmented_gap_requires_positioned_boundary_anchor(env):
    image = np.full((200, 200), 255, np.uint8)
    blocks = [block([40, 0, 60, 100], '杏仁祛波')]
    env['groups'] = [group(box=(40, 30, 60, 100))]
    def rebuild(parent, groups):
        parent.segments = [dict(seg_type='large', bbox=[40, 0, 60, 30], text='杏仁'),
                           dict(seg_type='dual_right', group_id='g', text='七枚去皮'),
                           dict(seg_type='dual_left', group_id='g', text='尖研')]
        parent.text = ''.join(s['text'] for s in parent.segments)
        return parent
    env['rebuild'] = rebuild
    out, audit = fuse_mixed_columns(image, blocks, [])
    assert audit[0]['adopted'] and out[0].text == '杏仁七枚去皮尖研'
    blocks[0].text = '不可丢杏仁祛波'
    assert fuse_mixed_columns(image, blocks, [])[1][0]['reason'] == 'protected_original_text'
    blocks[0].text = '杏仁祛波'
    def unlocated(parent, groups):
        result = rebuild(parent, groups)
        del result.segments[0]['bbox']
        return result
    env['rebuild'] = unlocated
    assert fuse_mixed_columns(image, blocks, [])[1][0]['reason'] == 'protected_original_text'


def test_existing_neighbor_overlap_and_new_invasion(env):
    image = np.full((804, 2048), 255, np.uint8)
    env['groups'] = [dict(group_id='g', group_bbox=[335, 630, 372, 742],
                          left={'bbox': [335, 630, 353, 685]},
                          right={'bbox': [354, 631, 372, 742]})]
    blocks = [block([338, 574, 371, 737], '', 'owner'),
              block([339, 242, 370, 609], '', 'neighbor')]
    assert fuse_mixed_columns(image, blocks, [])[1][0]['adopted']
    blocks[1].bbox = [360, 242, 390, 609]
    # Expansion sideways newly covers the neighboring block above the band.
    env['groups'][0]['group_bbox'] = [337, 630, 381, 742]
    env['groups'][0]['left']['bbox'] = [337, 630, 353, 685]
    env['groups'][0]['right']['bbox'] = [354, 631, 381, 742]
    assert fuse_mixed_columns(image, blocks, [])[1][0]['reason'] == 'neighbor_block_conflict'



def test_neighbor_group_sliver_is_not_substantial():
    from ocr.mixed_column_fusion import _new_invasion
    assert not _new_invasion([40, 0, 62, 100], [60, 0, 80, 100], [[40, 0, 60, 100]])
    assert _new_invasion([40, 0, 70, 100], [60, 0, 80, 100], [[40, 0, 60, 100]])
    assert not _new_invasion([40, 0, 70, 100], [60, 0, 80, 100], [[40, 0, 70, 100]])


def test_unsegmented_anchor_accepts_equivalent_script(env):
    blocks = [block([40, 0, 60, 100], '黄芩旧错')]
    env['groups'] = [group(box=(40, 30, 60, 100))]
    def rebuild(parent, groups):
        parent.segments = [dict(seg_type='large', bbox=[40, 0, 60, 30], text='黃芩'),
                           dict(seg_type='dual_right', group_id='g', text='右'),
                           dict(seg_type='dual_left', group_id='g', text='左')]
        parent.text = '黃芩右左'
        return parent
    env['rebuild'] = rebuild
    assert fuse_mixed_columns(np.full((200, 200), 255, np.uint8), blocks, [])[1][0]['adopted']


def test_real_continuity_transaction_locks_stage8_and_validates(monkeypatch):
    import json
    from pathlib import Path
    import cv2
    import ocr.mixed_candidates as candidates
    import ocr.mixed_boundary as boundary
    import ocr.mixed_read as mixed_read
    from ocr.pipeline import _validate_mixed_blocks

    path = Path(__file__).resolve().parents[2] / 'output' / '混合列修复_1213' / 'baseOff' / 'pages' / 'recent__mixed.json'
    data = json.loads(_require_local_file(path, 'cache JSON').read_text(encoding='utf8'))
    image = cv2.imdecode(np.fromfile(_require_local_file(data['image_path'], 'image'), dtype=np.uint8), cv2.IMREAD_COLOR)
    by_id = {b['line_id']: Block.from_dict(b) for b in data['blocks']}
    blocks = [by_id[k] for k in ('R002', 'R008', 'R003')]
    before = deepcopy(blocks)
    partial = {'group_id': 'partial', 'group_bbox': [2533, 773, 2675, 1687],
               'right': {'bbox': [2603, 773, 2675, 1687]},
               'left': {'bbox': [2533, 773, 2603, 1687]}}
    monkeypatch.setattr(boundary, 'repair_pending_lanes', lambda image, evidence: evidence)
    monkeypatch.setattr(candidates, 'select_groups', lambda image, evidence: [partial])
    real_reader = mixed_read.MixedReader
    readers = []
    def reader(image, **kw):
        texts = iter([('完整右軌', .99), ('完整左軌', .99)])
        result = real_reader(image, rec_fn=lambda crop: next(texts), **kw)
        readers.append(result)
        return result
    monkeypatch.setattr(mixed_read, 'MixedReader', reader)
    out, audit = fuse_mixed_columns(image, blocks, [], max_calls=2, max_seconds=60)
    assert out[0].text == '辰砂完整右軌完整左軌'
    assert out[0].segments[0] == blocks[0].segments[0]
    assert out[1:] == blocks[1:] and blocks == before
    assert audit[0]['method'] == 'continuity' and audit[0]['source_indices'] == [0]
    assert audit[-1]['calls'] == 2 and len(readers) == 1
    assert any(row.get('reason') == 'owner_already_claimed' for row in audit)
    _validate_mixed_blocks(blocks, deepcopy(out), audit, image.shape[1], image.shape[0])


def test_real_continuity_respects_review_and_budget(monkeypatch):
    import json
    from pathlib import Path
    import cv2
    import ocr.mixed_boundary as boundary
    import ocr.mixed_candidates as candidates
    path = Path(__file__).resolve().parents[2] / 'output' / '混合列修复_1213' / 'baseOff' / 'pages' / 'recent__mixed.json'
    data = json.loads(_require_local_file(path, 'cache JSON').read_text(encoding='utf8'))
    image = cv2.imdecode(np.fromfile(_require_local_file(data['image_path'], 'image'), dtype=np.uint8), cv2.IMREAD_COLOR)
    b = next(Block.from_dict(b) for b in data['blocks'] if b['line_id'] == 'R002')
    partial = {'group_id': 'partial', 'group_bbox': [2533, 773, 2675, 1687],
               'right': {'bbox': [2603, 773, 2675, 1687]}, 'left': {'bbox': [2533, 773, 2603, 1687]}}
    monkeypatch.setattr(boundary, 'repair_pending_lanes', lambda image, evidence: evidence)
    monkeypatch.setattr(candidates, 'select_groups', lambda image, evidence: [partial])
    b.segments[1]['vlm_reviewed'] = True
    out, audit = fuse_mixed_columns(image, [b], [], max_calls=2, max_seconds=60)
    assert out == [b] and audit[0]['reason'] == 'protected_block' and audit[-1]['calls'] == 0
    del b.segments[1]['vlm_reviewed']
    out, audit = fuse_mixed_columns(image, [b], [], max_calls=0, max_seconds=60)
    assert out == [b] and audit[0]['reason'] == 'budget_exhausted' and audit[-1]['calls'] == 0


def test_continuity_rejects_changed_unrelated_segment(env, monkeypatch):
    import ocr.mixed_continuity as continuity
    segments = [dict(seg_type='large', text='題', bbox=[40, 0, 60, 20]),
                *[dict(seg_type=kind, text='舊', bbox=[40, 20, 60, 100], segment_id=str(i))
                  for i, kind in enumerate(('dual_right', 'dual_left', 'large', 'dual_right', 'dual_left'))]]
    b = block([40, 0, 60, 100], '題舊舊舊舊舊', segments=segments)
    env['groups'] = []
    def invalid(image, old, reader):
        result = deepcopy(old)
        result.segments = [deepcopy(old.segments[0]),
                           dict(seg_type='dual_right', group_id='new', text='右', bbox=[50, 20, 60, 100], parent_segment_ids=[str(i) for i in range(5)]),
                           dict(seg_type='dual_left', group_id='new', text='左', bbox=[40, 20, 50, 100], parent_segment_ids=[str(i) for i in range(5)])]
        result.segments[0]['text'] = '改'
        result.text = result.quote = '改右左'
        return result
    monkeypatch.setattr(continuity, 'repair_continuous_pairs', invalid)
    out, audit = fuse_mixed_columns(np.full((200, 200), 255, np.uint8), [b], [])
    assert out == [b] and audit[0]['reason'] == 'invalid_continuity_result'


def test_dense_overlapping_sources_and_rejection_are_atomic(env, monkeypatch):
    import ocr.mixed_dense as dense
    image = np.full((500, 400), 255, np.uint8)
    blocks = [block([146, 20, 187, 420], '原右', 'r'), block([136, 22, 161, 420], '原左', 'l', 2)]
    env['width'] = 48
    env['groups'] = [
        {'group_id': gid, 'group_bbox': [138, y, 190, y+100],
         'right': {'bbox': [160, y, 190, y+100]}, 'left': {'bbox': [138, y, 160, y+100]}}
        for gid, y in [('a', 60), ('b', 250)]]
    calls = []
    def rebuild(image, sources, groups, reader, pitch):
        calls.append((deepcopy(sources), pitch))
        result = deepcopy(sources[0]); result.bbox = [136, 20, 190, 420]
        result.segments = [dict(seg_type='dual_'+side, group_id=g['group_id'], text=text,
                                bbox=g[side]['bbox'], segment_id=g['group_id']+side,
                                parent_segment_ids=[])
                           for g in groups for side, text in [('right', '右'), ('left', '左')]]
        result.text = result.quote = ''.join(s['text'] for s in result.segments)
        return result
    monkeypatch.setattr(dense, 'rebuild_dense_pair', rebuild, raising=False)
    out, audit = fuse_mixed_columns(image, blocks, [])
    assert len(out) == 1 and out[0].text == '右左右左' and out[0].text_original == '原右原左'
    assert audit[0]['method'] == 'dense' and audit[0]['pitch'] == 48 and audit[0]['adopted']
    assert env['calls'] == 0 and calls[0][0] == blocks
    monkeypatch.setattr(dense, 'rebuild_dense_pair', lambda *args: None)
    out, audit = fuse_mixed_columns(image, blocks, [])
    assert out == blocks and audit[0]['reason'] == 'dense_rejected' and env['calls'] == 0
    env['width'] = None
    out, audit = fuse_mixed_columns(image, blocks, [])
    assert out == blocks and audit[0]['reason'] == 'unknown_physical_width' and env['calls'] == 0


def test_dense_real_danfang_candidate_uses_real_pitch(monkeypatch):
    import json
    from pathlib import Path
    import cv2
    import ocr.mixed_dense as dense
    root = Path(__file__).resolve().parents[2] / 'output'
    page = json.loads(_require_local_file(root / '混合列修复_1213/baseOff/pages/丹方彚编__page_12.json', 'cache JSON').read_text(encoding='utf8'))
    evidence = json.loads(_require_local_file(root / '混合列归因_1213/stage8/丹方彚编__page_12.json', 'cache JSON').read_text(encoding='utf8'))
    image = cv2.imdecode(np.fromfile(_require_local_file(page['image_path'], 'image'), dtype=np.uint8), cv2.IMREAD_COLOR)
    blocks = [Block.from_dict(b) for b in page['blocks']]
    seen = []
    monkeypatch.setattr(dense, 'rebuild_dense_pair', lambda image, sources, groups, reader, pitch:
                        seen.append(([s.line_id for s in sources], len(groups), pitch)) or None)
    out, audit = fuse_mixed_columns(image, blocks, evidence, max_calls=0, max_seconds=60)
    # Budget prevents any recognition, including the dense call.
    row = next(r for r in audit if r.get('method') == 'dense' and r.get('pitch') == 48.0)
    assert row['reason'] == 'budget_exhausted' and not seen
    out, audit = fuse_mixed_columns(image, blocks, evidence, max_calls=24, max_seconds=60)
    assert (['R020', 'R015'], 2, 48.0) in seen
    row = next(r for r in audit if r.get('method') == 'dense' and r.get('pitch') == 48.0)
    assert row['reason'] == 'dense_rejected'
    assert all(next(b for b in out if b.line_id == line) == next(b for b in blocks if b.line_id == line)
               for line in ('R020', 'R015'))


@pytest.mark.parametrize('case,reason', [
    ('wrong_lane', 'lane_conflict'), ('rule', 'vertical_rule'),
    ('protected', 'protected_block'), ('reverse', 'intervening_reading_order'),
    ('budget', 'budget_exhausted'), ('provenance', 'invalid_segment_provenance'),
    ('position', 'invalid_segment_geometry'),
])
def test_dense_guards_reject_without_ordinary_fallback(env, monkeypatch, case, reason):
    import ocr.mixed_dense as dense
    image = np.full((500, 400), 255, np.uint8)
    blocks = [block([146, 20, 187, 420], '原右', 'r'), block([136, 22, 161, 420], '原左', 'l', 2)]
    env['width'] = 48
    env['groups'] = [dict(group_id='a', group_bbox=[138, 60, 190, 160],
                          right={'bbox': [160, 60, 190, 160]}, left={'bbox': [138, 60, 160, 160]}),
                     dict(group_id='b', group_bbox=[138, 250, 190, 350],
                          right={'bbox': [160, 250, 190, 350]}, left={'bbox': [138, 250, 160, 350]})]
    if case == 'wrong_lane':
        env['groups'][1]['right']['bbox'] = [178, 250, 190, 350]
    elif case == 'rule':
        image[:, 158] = 0
    elif case == 'protected':
        blocks[1].parent_block_ref = 'r'
    elif case == 'reverse':
        blocks.reverse()
    def rebuild(image, sources, groups, reader, pitch):
        result = deepcopy(sources[0]); result.bbox = [136, 20, 190, 420]
        result.segments = [dict(seg_type='dual_'+side, group_id=g['group_id'], text=text,
                                bbox=g[side]['bbox'][:], segment_id=g['group_id']+side,
                                parent_segment_ids=[])
                           for g in groups for side, text in [('right', '右'), ('left', '左')]]
        if case == 'provenance':
            result.segments[0]['parent_segment_ids'] = ['unrelated']
        if case == 'position':
            result.segments[0]['bbox'] = [160, 250, 190, 350]
        result.text = result.quote = ''.join(s['text'] for s in result.segments)
        return result
    monkeypatch.setattr(dense, 'rebuild_dense_pair', rebuild, raising=False)
    out, audit = fuse_mixed_columns(image, blocks, [], max_calls=0 if case == 'budget' else 24)
    assert out == blocks and audit[0]['reason'] == reason
    assert env['calls'] == 0


def _plain_group(right, left):
    return {'group_id': 'g', 'group_bbox': [40, 30, 60, 100],
            'right': dict(bbox=[50, 30, 60, 100], side_status='ok', text=right[0], conf=right[1]),
            'left': dict(bbox=[40, 30, 50, 100], side_status='ok', text=left[0], conf=left[1])}


def _plain_rebuild(right, left):
    def rebuild(parent, groups):
        parent.segments = [dict(seg_type='large', bbox=[40, 0, 60, 30], text='杏仁'),
                           *[dict(seg_type='dual_'+side, group_id='g', text=value[0], conf=value[1])
                             for side, value in [('right', right), ('left', left)]]]
        parent.text = ''.join(s['text'] for s in parent.segments)
        return parent
    return rebuild


@pytest.mark.parametrize('right,left,reason', [
    (('四', .41), ('月', .99), 'unsegmented_insufficient_evidence'),
    (('正文', .4), ('誤讀', .6), 'unsegmented_low_confidence'),
    (('正文', .99), ('誤讀', .99), 'unsegmented_character_count_mismatch'),
    (('亻', .99), ('木', .99), 'unsegmented_insufficient_evidence'),
])
def test_plain_body_rejects_unsupported_groups_before_read(env, right, left, reason):
    env['groups'] = [_plain_group(right, left)]
    blocks = [block([40, 0, 60, 100], '杏仁原有正文')]
    out, audit = fuse_mixed_columns(np.full((200, 200), 255, np.uint8), blocks, [])
    assert out == blocks and audit[0]['reason'] == reason and env['calls'] == 0


def test_plain_anchored_low_confidence_lane_is_audited(env):
    right, left = ('原有正文', .96), ('附注詳細', .7)
    env['groups'] = [_plain_group(right, left)]
    env['rebuild'] = _plain_rebuild(right, left)
    out, audit = fuse_mixed_columns(np.full((200, 200), 255, np.uint8),
                                     [block([40, 0, 60, 100], '杏仁原有正文')], [])
    assert audit[0]['adopted'] and out[0].text == '杏仁原有正文附注詳細'
    assert audit[0]['needs_manual_review'] is True
    assert audit[0]['low_confidence_lanes'] == [{'group_id': 'g', 'side': 'left', 'conf': .7}]


def test_plain_body_never_changes_existing_quantity(env):
    right, left = ('七枚去皮', .98), ('尖研細', .97)
    env['groups'] = [_plain_group(right, left)]
    env['rebuild'] = _plain_rebuild(right, left)
    blocks = [block([40, 0, 60, 100], '杏仁三枚')]
    out, audit = fuse_mixed_columns(np.full((200, 200), 255, np.uint8), blocks, [])
    assert out == blocks and audit[0]['reason'] == 'unsegmented_quantity_changed'


def test_plain_high_confidence_multichar_pair_is_preserved(env):
    right, left = ('七枚去皮', .98), ('尖研細', .97)
    env['groups'] = [_plain_group(right, left)]
    env['rebuild'] = _plain_rebuild(right, left)
    out, audit = fuse_mixed_columns(np.full((200, 200), 255, np.uint8),
                                     [block([40, 0, 60, 100], '杏仁舊文')], [])
    assert audit[0]['adopted'] and out[0].text == '杏仁七枚去皮尖研細'


def test_quantity_matching_does_not_accept_a_digit_inside_another_number():
    from types import SimpleNamespace
    from ocr.mixed_column_fusion import _quantity_preserved
    assert not _quantity_preserved([SimpleNamespace(text='杏仁3枚')], SimpleNamespace(text='杏仁13枚'))
    assert _quantity_preserved([SimpleNamespace(text='各一錢半')], SimpleNamespace(text='各一钱半'))
    assert not _quantity_preserved([SimpleNamespace(text='各一錢半')], SimpleNamespace(text='各一錢'))


def test_high_confidence_pair_does_not_bypass_old_text_guard(env):
    right, left = ('七枚去皮', .98), ('尖研細', .97)
    env['groups'] = [_plain_group(right, left)]
    env['rebuild'] = _plain_rebuild(right, left)
    blocks = [block([40, 0, 60, 100], '不可丢杏仁舊文')]
    out, audit = fuse_mixed_columns(np.full((200, 200), 255, np.uint8), blocks, [])
    assert out == blocks and audit[0]['reason'] == 'protected_original_text'


def test_repaired_side_is_checked_after_read(env):
    right, left = ('四', .41), ('月', .99)
    env['groups'] = [_plain_group(right, left)]
    env['groups'][0]['right']['side_status'] = 'repaired'
    env['rebuild'] = _plain_rebuild(right, left)
    blocks = [block([40, 0, 60, 100], '杏仁原有正文')]
    out, audit = fuse_mixed_columns(np.full((200, 200), 255, np.uint8), blocks, [])
    assert out == blocks and audit[0]['reason'] == 'unsegmented_insufficient_evidence'

@pytest.mark.parametrize('right,left,boxes', [
    (('方見痰', .8437), ('門', .9051), ([771, 572, 786, 657], [756, 577, 768, 602])),
    (('方見', .9079), ('暑門', .6374), ([770, 407, 785, 464], [755, 407, 767, 463])),
    (('七枚去皮', .8316), ('尖研', .9903), ([158, 297, 174, 412], [141, 298, 156, 355])),
])
def test_plain_asymmetric_pair_with_seam_and_stable_reread(right, left, boxes):
    from types import SimpleNamespace
    from ocr.mixed_column_fusion import _plain_evidence
    g = _plain_group(right, left)
    g['right']['bbox'], g['left']['bbox'] = boxes
    g['group_bbox'] = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                       max(b[2] for b in boxes), max(b[3] for b in boxes)]
    old = [SimpleNamespace(bbox=[g['group_bbox'][0], 200, g['group_bbox'][2], 700], text='不相同的正文內容')]
    reread = [dict(seg_type='dual_'+side, group_id='g', text=value[0], conf=value[1])
              for side, value in [('right', right), ('left', left)]]
    assert _plain_evidence([g], old) is None
    assert _plain_evidence([g], old, reread) is None
    if min(right[1], left[1]) < .8:
        reread[1]['text'] = '不同'
        assert _plain_evidence([g], old, reread) == 'unsegmented_insufficient_evidence'


def test_plain_asymmetric_pair_needs_seam_and_plausible_pitch():
    from types import SimpleNamespace
    from ocr.mixed_column_fusion import _plain_evidence
    g = _plain_group(('方見', .91), ('暑門', .75))
    old = [SimpleNamespace(bbox=[40, 0, 60, 100], text='不相同的正文內容')]
    assert _plain_evidence([g], old) == 'unsegmented_character_count_mismatch'
    g['right']['bbox'], g['left']['bbox'] = [50, 30, 60, 60], [30, 30, 40, 60]
    assert _plain_evidence([g], old) == 'unsegmented_insufficient_evidence'


def test_segmented_anchor_requires_complete_suffix_geometry_and_quantity():
    from ocr.mixed_column_fusion import _segmented_anchor_evidence
    old = block([40, 0, 70, 150], '二錢', segments=[
        dict(seg_type='single_track', alignment='right', bbox=[55, 75, 70, 110], text='二錢')])
    g = {'group_id': 'g', 'group_bbox': [40, 30, 70, 112],
         'right': dict(bbox=[55, 30, 70, 112], side_status='ok', text='各二錢', conf=.89),
         'left': dict(bbox=[40, 30, 54, 59], side_status='ok', text='炒', conf=.96)}
    assert _segmented_anchor_evidence(g, old)
    for side, key, value in [('right', 'text', '二錢半'), ('left', 'conf', .89),
                             ('left', 'text', '炒製'), ('left', 'bbox', [25, 30, 39, 59])]:
        bad = deepcopy(g); bad[side][key] = value
        assert not _segmented_anchor_evidence(bad, old)
    bad = deepcopy(old); bad.segments[0]['alignment'] = 'left'
    assert not _segmented_anchor_evidence(g, bad)
    reread = [dict(seg_type='dual_right', group_id='g', text='各三錢', conf=.99),
              dict(seg_type='dual_left', group_id='g', text='炒', conf=.99)]
    assert not _segmented_anchor_evidence(g, old, reread)
    reread[0]['text'] = '三錢各二錢'
    assert not _segmented_anchor_evidence(g, old, reread)


def test_partial_fallback_rejects_shared_or_absent_old_segments(env):
    image = np.full((200, 200), 255, np.uint8)
    def candidate(gid, y, right, left):
        return {'group_id': gid, 'group_bbox': [40, y, 60, y+20],
                'right': dict(bbox=[50, y, 60, y+20], side_status='ok', text=right[0], conf=right[1]),
                'left': dict(bbox=[40, y, 50, y+20], side_status='ok', text=left[0], conf=left[1])}
    env['groups'] = [candidate('weak', 20, ('四', .4), ('月', .99)),
                     candidate('good', 60, ('甲乙', .99), ('丙丁', .99))]
    for segments in ([dict(seg_type='large', bbox=[40, 20, 60, 80], text='原文')],
                     [dict(seg_type='single_track', bbox=[50, 60, 60, 80], text='原文')]):
        original = block([40, 0, 60, 100], '原文', segments=segments)
        out, audit = fuse_mixed_columns(image, [original], [])
        assert out == [original] and audit[0]['reason'] == 'unsegmented_insufficient_evidence'
        assert env['calls'] == 0


@pytest.mark.parametrize('source', ['onFinal', 'baseOff'])
def test_real_page_local_fallback_preserves_unrelated_segments(source):
    import json
    from pathlib import Path
    import cv2
    root = Path(__file__).resolve().parents[2] / 'output'
    name = '思濟堂方書__page_46.json'
    page = json.loads(_require_local_file(root / '混合列修复_1213' / source / 'pages' / name, 'cache JSON').read_text(encoding='utf8'))
    evidence = json.loads(_require_local_file(root / '混合列归因_1213' / 'stage8' / name, 'cache JSON').read_text(encoding='utf8'))
    evidence = [{k: v for k, v in item.items() if k not in ('prepared', 'score')} for item in evidence]
    image = cv2.imdecode(np.fromfile(_require_local_file(page['image_path'], 'image'), dtype=np.uint8), cv2.IMREAD_COLOR)
    blocks = [Block.from_dict(b) for b in page['blocks']]
    _require_ocr_models()
    before = deepcopy(blocks)
    out, audit = fuse_mixed_columns(image, blocks, evidence, max_calls=24, max_seconds=60)
    old = next(b for b in blocks if b.line_id == 'R011')
    new = next(b for b in out if b.line_id == 'R011')
    row = next(r for r in audit if old.block_ref in r.get('source_refs', []))
    assert row['adopted'] and len(row['filtered_groups']) == 1
    assert row['filtered_groups'][0]['reason'] == 'unsegmented_insufficient_evidence'
    assert [s['text'] for s in new.segments] == ['牛夏', '厚朴', '薑汁炒', '蒼木', '各一錢', '炒']
    for original, preserved in zip(old.segments[:4], new.segments[:4]):
        assert {k: v for k, v in original.items() if k != 'order'} == {k: v for k, v in preserved.items() if k != 'order'}
    assert blocks == before
