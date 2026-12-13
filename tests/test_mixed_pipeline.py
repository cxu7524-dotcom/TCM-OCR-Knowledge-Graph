from copy import deepcopy
from types import ModuleType, SimpleNamespace
import sys

import pytest
from app import config
from app.schemas import Block, LayoutResult
from ocr import pipeline


def block():
    return Block(page_id="p", line_id="l", bbox=[10, 10, 30, 90], text="正文", conf=.9, source_hash="h")


@pytest.fixture
def setup(monkeypatch):
    cfg = SimpleNamespace(**vars(pipeline.CONFIG.ocr))
    monkeypatch.setattr(pipeline, "CONFIG", SimpleNamespace(**{**vars(pipeline.CONFIG), "ocr": cfg}))
    for key, value in dict(mixed_columns="off", mixed_columns_max_calls=24, mixed_columns_max_seconds=4.,
                           dual_track_enabled=True, dual_track_mode="auto", dual_track_detector="stage5",
                           col_seg_jiazhu=True, merge_jiazhu=False, cross_column_split=False,
                           deshowthrough=False, deim_jiazhu_pair=False, correct_enabled=False,
                           normalize_enabled=False, character_coverage_enabled=False,
                           character_regions_enabled=False, character_count_enabled=False,
                           character_alignment_enabled=False).items():
        monkeypatch.setattr(cfg, key, value)
    rec = SimpleNamespace(blocks=[block()], detections=[], notes=[], det_halves={}, width=100, height=100,
                          model_loaded=True, is_demo=False, engine="real")
    monkeypatch.setattr(pipeline, "_recognize_page", lambda *a: deepcopy(rec))
    monkeypatch.setattr(pipeline, "_postprocess", lambda blocks, *a, **kw: (blocks, LayoutResult(page_id="p", direction="vertical-rtl"), []))
    import ocr.vertical as vertical
    import ocr.ruled_columns as ruled
    import ocr.column_jiazhu as column
    monkeypatch.setattr(vertical, "imread_unicode", lambda path: object())
    monkeypatch.setattr(ruled, "repair_ruled_columns", lambda image, blocks, **kw: (blocks, []))
    monkeypatch.setattr(column, "apply_column_seg_jiazhu", lambda image, blocks, **kw: (blocks, []))
    calls, reviews, fusion = [], [], []
    def dual(*a, **kw):
        calls.append(kw['cfg']['detector'])
        return dict(status="completed", evidence=[{"stage": kw['cfg']['detector']}], audit=[{"kind": "old"}], attempted=True)
    monkeypatch.setattr(pipeline, "run_dual_track", dual)
    monkeypatch.setattr(pipeline, "_apply_vlm_review", lambda path, blocks, dual, *args: (reviews.append(deepcopy(dual)) or blocks, {"vlm_review_status": "not_run", "vlm_review_audit": None}))
    module = ModuleType('ocr.mixed_column_fusion')
    def fuse(image, blocks, evidence, **kwargs):
        fusion.append((deepcopy(evidence), kwargs))
        blocks[0].text = blocks[0].quote = blocks[0].text_norm = "新文"
        blocks[0].segments = [dict(text="新文", bbox=[10, 10, 30, 90])]
        return blocks, [{"adopted": True, "source_indices": [0], "source_refs": [blocks[0].block_ref], "target_ref": blocks[0].block_ref}]
    module.fuse_mixed_columns = fuse
    monkeypatch.setitem(sys.modules, 'ocr.mixed_column_fusion', module)
    return SimpleNamespace(cfg=cfg, rec=rec, calls=calls, reviews=reviews, fusion=fusion, module=module)


def test_config(monkeypatch):
    for value, expected in [('on','on'), (' SHADOW ', 'shadow'), ('invalid','off'), ('','off')]:
        monkeypatch.setenv('TCM_OCR_MIXED_COLUMNS', value)
        assert config._mixed_columns_mode() == expected
    assert config.CONFIG.summary()['ocr_mixed_columns_max_calls'] == 24
    assert config.CONFIG.summary()['ocr_mixed_columns_max_seconds'] == 4.


def test_off_and_shadow(setup):
    off = pipeline.run_ocr('page', 'p')
    setup.cfg.mixed_columns = 'shadow'
    shadow = pipeline.run_ocr('page', 'p')
    assert [b.to_dict() for b in off.blocks] == [b.to_dict() for b in shadow.blocks]
    assert off.layout.to_dict() == shadow.layout.to_dict()
    assert setup.calls == ['stage5', 'stage8']
    assert setup.fusion == [([{'stage': 'stage8'}], {'max_calls': 24, 'max_seconds': 4.})]
    assert setup.reviews[1]['dual_track_evidence'] is None
    assert shadow.dual_track_audit[0] == {'kind': 'old'}
    assert shadow.dual_track_audit[-1]['status'] == 'shadow'


def test_on_commits_and_syncs(setup):
    setup.cfg.mixed_columns = 'on'
    result = pipeline.run_ocr('page', 'p')
    assert not result.is_demo
    assert result.blocks[0].text == '新文'
    assert result.layout.block_order == [result.blocks[0].block_ref]
    assert result.dual_track_audit[-1]['status'] == 'committed'
    assert setup.calls == ['stage8']


@pytest.mark.parametrize('failure', ['exception', 'bad_blocks', 'bad_audit', 'layout'])
def test_fallback_is_atomic(setup, monkeypatch, failure):
    setup.cfg.mixed_columns = 'on'
    def bad(image, blocks, evidence, **kwargs):
        blocks[0].text = '坏'
        evidence.append({'mutated': True})
        if failure == 'exception':
            raise RuntimeError('failure')
        if failure == 'bad_blocks':
            return blocks, []
        if failure == 'bad_audit':
            return blocks, [None]
        blocks[0].segments = [dict(text='坏', bbox=[10,10,30,90])]
        return blocks, [{'adopted': True, 'source_indices': [0], 'source_refs': [blocks[0].block_ref], 'target_ref': blocks[0].block_ref}]
    setup.module.fuse_mixed_columns = bad
    if failure == 'layout':
        real_sync = pipeline.layout.sync_layout_cols
        def sync(blocks, lay):
            if blocks[0].text == '坏':
                raise ValueError('layout failed')
            return real_sync(blocks, lay)
        monkeypatch.setattr(pipeline.layout, 'sync_layout_cols', sync)
    result = pipeline.run_ocr('page', 'p')
    assert result.blocks[0].text == '正文'
    assert result.dual_track_evidence == [{'stage': 'stage8'}]
    assert result.dual_track_audit[-1]['status'] == 'fallback'
    assert any('异常已隔离' in note for note in result.notes)


@pytest.mark.parametrize('condition', ['table', 'cell', 'horizontal', 'demo', 'no_model', 'disabled', 'dual_mode_off', 'col_off', 'legacy_merge'])
def test_ineligible(setup, monkeypatch, condition):
    setup.cfg.mixed_columns = 'on'
    tables, direction = [], 'vertical-rtl'
    if condition == 'table': tables = [object()]
    if condition == 'cell': setup.rec.blocks[0].kind = 'table_cell'
    if condition == 'horizontal': direction = 'horizontal-ltr'
    if condition == 'demo': setup.rec.is_demo = True
    if condition == 'no_model': setup.rec.model_loaded = False
    if condition == 'disabled': setup.cfg.dual_track_enabled = False
    if condition == 'dual_mode_off': setup.cfg.dual_track_mode = 'off'
    if condition == 'col_off': setup.cfg.col_seg_jiazhu = False
    if condition == 'legacy_merge': setup.cfg.merge_jiazhu = True
    monkeypatch.setattr(pipeline, '_postprocess', lambda blocks, *a, **kw: (blocks, LayoutResult(page_id='p', direction=direction), tables))
    result = pipeline.run_ocr('page', 'p')
    assert result.blocks[0].text == '正文'
    assert not setup.fusion
    assert 'stage8' not in setup.calls


def test_vlm_legacy_detector_preserves_review(setup):
    setup.cfg.vlm_review_enabled = True
    baseline = pipeline.run_ocr('page', 'p')
    setup.cfg.mixed_columns = 'shadow'
    shadow = pipeline.run_ocr('page', 'p')
    assert setup.calls == ['stage5', 'stage5']
    assert setup.reviews[0] == setup.reviews[1]
    assert [b.to_dict() for b in baseline.blocks] == [b.to_dict() for b in shadow.blocks]
    assert shadow.dual_track_audit[-1]['reason'] == 'legacy_vlm_detector'
    assert not setup.fusion


def test_vlm_stage8_reuses_legacy_evidence(setup):
    setup.cfg.vlm_review_enabled = True
    setup.cfg.dual_track_detector = 'stage8'
    setup.cfg.mixed_columns = 'shadow'
    pipeline.run_ocr('page', 'p')
    assert setup.calls == ['stage8']
    assert setup.reviews[0]['dual_track_evidence'] == [{'stage': 'stage8'}]
    assert setup.reviews[0]['dual_track_audit'] == [{'kind': 'old'}]


def test_real_blocks_merge_preserves_sources_and_syncs(setup):
    setup.cfg.mixed_columns = 'on'
    first = block()
    first.text_original = '原始正文'
    second = Block(page_id='p', line_id='l2', bbox=[30, 10, 40, 90], text='旁文', conf=.8, source_hash='old')
    setup.rec.blocks = [first, second]
    def fuse(image, blocks, evidence, **kwargs):
        result = deepcopy(blocks[0])
        result.bbox = [9.5, 9, 40.2, 91]
        result.text_original = blocks[0].text_original + blocks[1].text_original
        result.text = result.quote = '正文旁文'
        result.segments = [dict(text='正文', bbox=[10, 10, 30, 90]),
                           dict(text='旁文', bbox=[30, 10, 40, 90])]
        return [result], [dict(adopted=True, source_indices=[0, 1],
                               source_refs=[b.block_ref for b in blocks], target_ref=blocks[0].block_ref)]
    setup.module.fuse_mixed_columns = fuse
    result = pipeline.run_ocr('page', 'p')
    b = result.blocks[0]
    assert len(result.blocks) == 1
    assert b.text_original == '原始正文旁文'
    assert b.bbox == [9, 9, 41, 91]
    assert b.text_norm == '正文旁文'
    assert [s['text_norm'] for s in b.segments] == ['正文', '旁文']
    assert b.source_hash == pipeline.source_hash_of('p', 'l', b.bbox, b.text)
    assert b.reading_order == 1 and result.layout.block_order == [b.block_ref]
    detail = result.dual_track_audit[-2]['detail']
    assert [s['text'] for s in detail['source_snapshots']] == ['正文', '旁文']
    assert detail['source_refs'] == [first.block_ref, second.block_ref]
    assert detail['target_ref'] == first.block_ref
    assert all(s['source_refs'] == detail['source_refs'] for s in b.segments)
    assert result.dual_track_audit[-1]['status'] == 'committed'


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'unsorted', 'wrong_refs', 'wrong_target', 'cross_page', 'dangling', 'reviewed', 'outside', 'segment', 'unmapped'])
def test_invalid_mapping_and_changes_fall_back(setup, fault):
    setup.cfg.mixed_columns = 'on'
    first = block()
    second = Block(page_id='p', line_id='l2', bbox=[30, 10, 40, 90], text='旁文', conf=.8, source_hash='old')
    if fault == 'cross_page': second.page_id = 'other'
    if fault == 'dangling':
        setup.rec.blocks = [first, second, Block(page_id='p', line_id='child', bbox=[45, 10, 50, 20], text='证', conf=.8, source_hash='h', parent_block_ref=second.block_ref)]
    else:
        setup.rec.blocks = [first, second]
    if fault == 'reviewed': first.segments = [dict(text='正文', bbox=first.bbox, vlm_reviewed=True)]
    def fuse(image, blocks, evidence, **kwargs):
        merged = deepcopy(blocks[0]); merged.bbox = [10, 10, 40, 90]
        merged.text_original = blocks[0].text_original + blocks[1].text_original
        merged.text = merged.quote = '正文旁文'
        merged.segments = [dict(text=merged.text, bbox=[10, 10, 40, 90])]
        row = dict(adopted=True, source_indices=[0, 1], source_refs=[b.block_ref for b in blocks[:2]], target_ref=blocks[0].block_ref)
        if fault == 'duplicate': row['source_indices'] = [0, 0]
        if fault == 'unsorted': row['source_indices'] = [1, 0]
        if fault == 'wrong_refs': row['source_refs'] = ['bad', blocks[1].block_ref]
        if fault == 'wrong_target': row['target_ref'] = blocks[1].block_ref
        if fault == 'outside': merged.bbox = [-1, 10, 40, 90]
        if fault == 'segment': merged.segments[0]['bbox'] = [0, 10, 40, 90]
        if fault == 'unmapped':
            blocks[1].text = '改动'
            return blocks, []
        return [merged] + blocks[2:], [] if fault == 'missing' else [row]
    setup.module.fuse_mixed_columns = fuse
    result = pipeline.run_ocr('page', 'p')
    assert [b.text for b in result.blocks] == [b.text for b in setup.rec.blocks]
    assert result.dual_track_audit[-1]['status'] == 'fallback'


def test_normalization_enabled_for_merged_segments(setup, monkeypatch):
    setup.cfg.mixed_columns = 'on'
    setup.cfg.normalize_enabled = True
    monkeypatch.setattr(pipeline.normalize, 'normalize_text', lambda text: 'N:' + text)
    result = pipeline.run_ocr('page', 'p')
    assert result.blocks[0].text_norm == 'N:新文'
    assert result.blocks[0].segments[0]['text_norm'] == 'N:新文'


def test_cached_pages_pass_unchanged():
    import json
    from dataclasses import fields
    from pathlib import Path
    pages = Path(__file__).resolve().parents[2] / 'output' / '混合列修复_1213' / 'baseOff' / 'pages'
    if not pages.is_dir():
        pytest.skip('real page cache is not available')
    paths = sorted(pages.glob('*.json'))
    assert len(paths) == 20
    names = {f.name for f in fields(Block)}
    for path in paths:
        data = json.loads(path.read_text(encoding='utf8'))
        blocks = [Block(**{k: v for k, v in b.items() if k in names}) for b in data['blocks']]
        pipeline._validate_mixed_blocks(blocks, deepcopy(blocks), [], data['width'], data['height'])


def test_legacy_isolation_blocks_must_remain_unchanged():
    for kind in ('spine', 'margin_note'):
        original = block()
        original.kind = kind
        candidate = deepcopy(original)
        pipeline._validate_mixed_blocks([original], [candidate], [], 100, 100)
        candidate.text = '修改'
        with pytest.raises(ValueError, match='unaudited change'):
            pipeline._validate_mixed_blocks([original], [candidate], [], 100, 100)


def test_neighbor_overlap_only_checks_new_area():
    first = block()
    neighbor = Block(page_id='p', line_id='neighbor', bbox=[28, 10, 50, 90], text='邻', conf=.9)
    row = dict(adopted=True, source_indices=[0], source_refs=[first.block_ref], target_ref=first.block_ref)
    def candidate(right):
        changed = deepcopy(first)
        changed.bbox = [10, 10, right, 90]
        changed.segments = [dict(text=changed.text, bbox=changed.bbox[:])]
        return [changed, deepcopy(neighbor)]
    for right in (30, 34):
        pipeline._validate_mixed_blocks([first, neighbor], candidate(right), [row], 100, 100)
    with pytest.raises(ValueError, match='neighbor block conflict'):
        pipeline._validate_mixed_blocks([first, neighbor], candidate(35), [row], 100, 100)


def test_adjacent_column_dual_lane_evidence():
    right = block()
    right.bbox = [30, 10, 40, 90]
    right.col_id = 2
    left = Block(page_id='p', line_id='left', bbox=[20, 10, 30, 90], text='旁文', conf=.8, col_id=3)
    merged = deepcopy(right)
    merged.bbox = [20, 10, 40, 90]
    merged.text_original = right.text_original + left.text_original
    merged.text = merged.quote = '正文旁文'
    merged.segments = [dict(text='正文', bbox=[30, 10, 40, 90], seg_type='dual_right', group_id='g'),
                       dict(text='旁文', bbox=[20, 10, 30, 90], seg_type='dual_left', group_id='g')]
    row = dict(adopted=True, source_indices=[0, 1], source_refs=[right.block_ref, left.block_ref],
               target_ref=right.block_ref, group_ids=['g'])
    def validate():
        pipeline._validate_mixed_blocks([right, left], [deepcopy(merged)], [row], 100, 100)
    validate()
    left.col_id = 4
    with pytest.raises(ValueError, match='cross-column source'): validate()
    left.col_id = 3
    merged.segments[1]['bbox'] = [30, 10, 40, 90]
    with pytest.raises(ValueError, match='invalid lane evidence'): validate()
    merged.segments[1]['bbox'] = [20, 10, 30, 90]
    row.pop('group_ids')
    with pytest.raises(ValueError, match='cross-column source'): validate()
    row['group_ids'] = ['g']
    left.bbox = [20, 10, 39, 90]
    with pytest.raises(ValueError, match='cross-column source'): validate()


def test_validation_reason_is_safe_and_readable(setup):
    setup.cfg.mixed_columns = 'on'
    def bad(image, blocks, evidence, **kwargs):
        blocks[0].text = 'unaudited'
        return blocks, []
    setup.module.fuse_mixed_columns = bad
    result = pipeline.run_ocr('page', 'p')
    assert result.dual_track_audit[-1]['reason'] == 'unaudited change'
    def secret(image, blocks, evidence, **kwargs):
        raise ValueError('private OCR content')
    setup.module.fuse_mixed_columns = secret
    result = pipeline.run_ocr('page', 'p')
    assert result.dual_track_audit[-1]['reason'] == 'ValueError'


def test_gap_between_sources_does_not_count_as_old_overlap():
    right = block()
    right.bbox = [35, 10, 45, 90]
    left = Block(page_id='p', line_id='left', bbox=[10, 10, 20, 90], text='左', conf=.9)
    neighbor = Block(page_id='p', line_id='neighbor', bbox=[23, 20, 32, 80], text='邻', conf=.9)
    merged = deepcopy(right)
    merged.bbox = [10, 10, 45, 90]
    merged.text = merged.quote = '正文左'
    merged.text_original = right.text_original + left.text_original
    merged.segments = [dict(text=merged.text, bbox=merged.bbox[:])]
    row = dict(adopted=True, source_indices=[0, 1],
               source_refs=[right.block_ref, left.block_ref], target_ref=right.block_ref)
    with pytest.raises(ValueError, match='neighbor block conflict'):
        pipeline._validate_mixed_blocks([right, left, neighbor], [merged, deepcopy(neighbor)], [row], 100, 100)


def test_mixed_source_snapshot_and_stable_segment_links(setup):
    import json
    setup.cfg.mixed_columns = 'on'
    setup.rec.blocks[0].segments = [dict(text='正文', bbox=[10, 10, 30, 90],
                                          image=object(), crop_path='secret')]
    def fuse(image, blocks, evidence, **kwargs):
        b = blocks[0]
        b.text = b.quote = '大右左'
        b.segments = [dict(seg_type='large', text='大', bbox=[10, 10, 30, 30]),
                      dict(seg_type='dual_right', group_id='g', text='右', bbox=[20, 32, 30, 60]),
                      dict(seg_type='dual_left', group_id='g', text='左', bbox=[10, 32, 20, 60])]
        return blocks, [dict(adopted=True, source_indices=[0], source_refs=[b.block_ref], target_ref=b.block_ref)]
    setup.module.fuse_mixed_columns = fuse
    first = pipeline.run_ocr('page', 'p')
    second = pipeline.run_ocr('page', 'p')
    b = first.blocks[0]
    segments = b.segments
    assert [s['segment_id'] for s in segments] == [s['segment_id'] for s in second.blocks[0].segments]
    assert len({s['segment_id'] for s in segments}) == 3
    assert all(s['parent_block_ref'] == b.block_ref and s['source_refs'] == [b.block_ref] for s in segments)
    assert [s['main_span_id'] for s in segments] == [None, segments[0]['segment_id'], segments[0]['segment_id']]
    detail = first.dual_track_audit[-2]['detail']
    snapshot = detail['source_snapshots'][0]
    assert set(snapshot) == {'block_ref', 'bbox', 'line_id', 'text', 'text_original', 'segments', 'reading_order', 'col_id'}
    assert snapshot['text'] == '正文' and snapshot['segments'][0]['text'] == '正文'
    assert 'image' not in snapshot['segments'][0] and 'crop_path' not in snapshot['segments'][0]
    json.dumps(detail, ensure_ascii=False, allow_nan=False)
    setup.cfg.mixed_columns = 'shadow'
    shadow = pipeline.run_ocr('page', 'p')
    assert shadow.blocks[0].text == '正文'
    assert 'segment_id' not in shadow.blocks[0].segments[0]
    assert shadow.dual_track_audit[-2]['detail']['source_snapshots'][0]['text'] == '正文'


@pytest.mark.parametrize('fault', ['unknown_source', 'duplicate', 'inverted'])
def test_mixed_segment_invalid_provenance_is_atomic(setup, fault):
    setup.cfg.mixed_columns = 'on'
    def fuse(image, blocks, evidence, **kwargs):
        b = blocks[0]
        b.text = b.quote = '右左'
        b.segments = [dict(seg_type='dual_right', group_id='g', text='右', bbox=[20, 20, 30, 60]),
                      dict(seg_type='dual_left', group_id='g', text='左', bbox=[10, 20, 20, 60])]
        if fault == 'unknown_source': b.segments[0]['source_refs'] = ['unknown']
        if fault == 'duplicate':
            b.segments[1] = deepcopy(b.segments[0])
            b.text = b.quote = '右右'
        if fault == 'inverted': b.segments.reverse(); b.text = b.quote = '左右'
        return blocks, [dict(adopted=True, source_indices=[0], source_refs=[b.block_ref], target_ref=b.block_ref)]
    setup.module.fuse_mixed_columns = fuse
    result = pipeline.run_ocr('page', 'p')
    assert result.blocks[0].text == '正文'
    assert result.dual_track_audit[-1]['status'] == 'fallback'


@pytest.mark.parametrize('case', ['intervening', 'gap', 'cross_column'])
def test_mixed_ambiguous_predecessor_stays_unlinked(setup, case):
    setup.cfg.mixed_columns = 'on'
    if case == 'cross_column':
        setup.rec.blocks[0].bbox = [20, 10, 30, 90]
        setup.rec.blocks[0].col_id = 1
        setup.rec.blocks.append(Block(page_id='p', line_id='l2', bbox=[10, 10, 20, 90], text='左', conf=.8, col_id=2))
    def fuse(image, blocks, evidence, **kwargs):
        b = blocks[0]
        b.bbox = [10, 10, 30, 90]
        y = 70 if case == 'gap' else 32
        segments = [dict(seg_type='large', text='大', bbox=[10, 10, 30, 30]),
                    dict(seg_type='dual_right', group_id='g', text='右', bbox=[20, y, 30, 90]),
                    dict(seg_type='dual_left', group_id='g', text='左', bbox=[10, y, 20, 90])]
        if case == 'intervening':
            segments.insert(1, dict(seg_type='single_track', text='插', bbox=[10, 30, 30, 31]))
        b.segments = segments
        b.text = b.quote = ''.join(s['text'] for s in segments)
        if case == 'cross_column': b.text_original = ''.join(x.text_original for x in blocks)
        return [b], [dict(adopted=True, source_indices=list(range(len(blocks))),
                          source_refs=[x.block_ref for x in blocks], target_ref=b.block_ref, group_ids=['g'])]
    setup.module.fuse_mixed_columns = fuse
    result = pipeline.run_ocr('page', 'p')
    assert result.dual_track_audit[-1]['status'] == 'committed'
    assert all(s['main_span_id'] is None for s in result.blocks[0].segments)
