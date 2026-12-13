from copy import deepcopy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.schemas import Block, source_hash_of
from ocr.mixed_continuity import repair_continuous_pairs
from ocr.mixed_read import MixedReader

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'output' / '混合列修复_1213' / 'baseOff' / 'pages' / 'recent__mixed.json'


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


def sample():
    data = json.loads(_require_local_file(BASE, 'cache JSON').read_text(encoding='utf8'))
    image = cv2.imdecode(np.fromfile(_require_local_file(data['image_path'], 'image'), dtype=np.uint8), cv2.IMREAD_COLOR)
    return image, {b['line_id']: Block.from_dict(b) for b in data['blocks']}


def test_real_image_geometry_and_preservation():
    image, blocks = sample()
    block = blocks['R002']
    before = deepcopy(block)
    calls = iter([('完整右軌', .99), ('完整左軌', .99)])
    reader = MixedReader(image, max_calls=2, max_seconds=60, rec_fn=lambda crop: next(calls))
    result = repair_continuous_pairs(image, block, reader)
    assert result is not None
    assert [s['seg_type'] for s in result.segments] == ['large', 'dual_right', 'dual_left']
    assert result.segments[0] == before.segments[0]
    assert result.text == before.segments[0]['text'] + '完整右軌完整左軌'
    assert result.segments[1]['group_id'] == result.segments[2]['group_id']
    assert len(result.segments[1]['parent_segment_ids']) == 5
    assert result.text_original == block.text_original and block == before
    assert result.source_hash == source_hash_of(block.page_id, block.line_id, block.bbox, result.text)
    assert reader.calls == 2


def test_true_large_and_budget_abstain():
    image, blocks = sample()
    reader = MixedReader(image, max_calls=4, max_seconds=60, rec_fn=lambda _: ('字', .99))
    for key in ('R008', 'R003'):
        old = deepcopy(blocks[key])
        assert repair_continuous_pairs(image, blocks[key], reader) is None
        assert blocks[key] == old
    assert reader.calls == 0
    assert repair_continuous_pairs(image, blocks['R002'], MixedReader(image, max_calls=0)) is None


def test_failure_and_ambiguous_geometry_abstain():
    image, blocks = sample()
    reader = MixedReader(image, max_calls=2, max_seconds=60, rec_fn=lambda _: ('', 0))
    assert repair_continuous_pairs(image, blocks['R002'], reader) is None
    b = deepcopy(blocks['R002'])
    b.segments[3]['bbox'][3] += 200
    assert repair_continuous_pairs(image, b, MixedReader(image)) is None


def test_suffix_and_existing_metadata_are_preserved():
    image, blocks = sample()
    b = blocks['R002']
    # A separate band after the affected pair remains untouched.
    b.bbox[3] = min(image.shape[0], b.bbox[3] + 50)
    suffix = dict(seg_type='large', alignment='center', bbox=[2533, 2230, 2675, 2270],
                  text='尾', conf=.8, order=6, group_id=None, custom='source')
    b.segments.append(suffix)
    calls = iter([('右', .99), ('左', .99)])
    out = repair_continuous_pairs(image, b, MixedReader(image, max_calls=2, max_seconds=60,
                                  rec_fn=lambda _: next(calls)))
    assert out is not None
    assert {k: v for k, v in out.segments[-1].items() if k != 'order'} == {k: v for k, v in suffix.items() if k != 'order'}


def test_real_reader_r002_against_reference_layout():
    image, blocks = sample()
    _require_ocr_models()
    reader = MixedReader(image, max_calls=6, max_seconds=120)
    out = repair_continuous_pairs(image, blocks['R002'], reader)
    assert out is not None
    assert [s['seg_type'] for s in out.segments] == ['large', 'dual_right', 'dual_left']
    assert out.segments[0]['text'] == '辰砂'
    assert out.segments[1]['text'].endswith('用升麻麻黃紫')
    assert out.segments[2]['text'].endswith('罐内入新汲水以')
    assert reader.calls <= 6


def test_short_centered_large_ink_and_partial_budget_rejected():
    image, blocks = sample()
    altered = image.copy()
    altered[1687:1798, 2585:2625] = 0
    reader = MixedReader(altered, max_calls=6, max_seconds=60, rec_fn=lambda _: ('字', .99))
    assert repair_continuous_pairs(altered, blocks['R002'], reader) is None
    assert reader.calls == 0
    reader = MixedReader(image, max_calls=1, max_seconds=60, rec_fn=lambda _: ('右', .99))
    assert repair_continuous_pairs(image, blocks['R002'], reader) is None
    assert reader.calls == 1
