import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ocr.mixed_geometry import estimate_physical_width


def page(rule_every=2, title=False):
    image = np.full((400, 500), 255, dtype=np.uint8)
    boxes = []
    for i in range(12):
        cx = 35 + 20*i
        boxes.append(SimpleNamespace(bbox=[cx-10, 45, cx+10, 355]))
        # Broken glyphs do not themselves form continuous vertical rulings.
        for y in range(50, 340, 19):
            cv2.rectangle(image, (cx-5, y), (cx+5, y+8), 0, -1)
    for i in range(1, 12):
        if i % rule_every == 0:
            x = 25 + 20*i
            cv2.line(image, (x, 30), (x, 370), 0, 1)
    if title:
        # A heading crosses a real boundary; it must not erase the rule.
        boxes.append(SimpleNamespace(bbox=[40, 15, 115, 38]))
        cv2.rectangle(image, (40, 20), (115, 28), 0, -1)
    return image, boxes


def test_two_tracks_with_crossing_heading():
    image, boxes = page(title=True)
    assert estimate_physical_width(image, boxes, [20, 10, 270, 385]) == pytest.approx(40)


def test_ordinary_ruled_single_track_is_not_doubled():
    image, boxes = page(rule_every=1)
    assert estimate_physical_width(image, boxes, [20, 10, 270, 385]) == pytest.approx(20)


def test_unruled_single_tracks_abstain():
    image, boxes = page(rule_every=100)
    assert estimate_physical_width(image, boxes, [20, 10, 270, 385]) is None


def test_each_half_is_independent():
    image, boxes = page()
    single, other_boxes = page(rule_every=1)
    image[:, 250:] = single[:, :250]
    shifted = [SimpleNamespace(bbox=[a+250, b, c+250, d])
               for a, b, c, d in (box.bbox for box in other_boxes)]
    assert estimate_physical_width(image, boxes + shifted, [20, 10, 250, 385]) == pytest.approx(40)
    assert estimate_physical_width(image, boxes + shifted, [270, 10, 500, 385]) == pytest.approx(20)


def test_insufficient_or_invalid_input_abstains():
    image, boxes = page()
    assert estimate_physical_width(image, boxes[:4], [20, 10, 270, 385]) is None
    assert estimate_physical_width(image, boxes, [0, 0, 0, 0]) is None
    assert estimate_physical_width(None, boxes, [20, 10, 270, 385]) is None


def test_real_half_page_if_fixture_available():
    path = Path('D:/codex项目外/2026-12-13/new-chat/work/default/丹方彚编__page_12.json')
    if not path.exists():
        pytest.skip('external evaluation fixture is unavailable')
    data = json.loads(path.read_text(encoding='utf8'))
    image_path = Path(data['image_path'])
    if not image_path.exists():
        pytest.skip('external page image is unavailable')
    image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    blocks = [SimpleNamespace(bbox=b['bbox']) for b in data['blocks']]
    assert 48 <= estimate_physical_width(image, blocks, [529, 184, 1014, 823]) <= 52


def test_real_ordinary_page_does_not_double_if_available():
    path = Path('D:/codex项目外/2026-12-13/new-chat/work/default/温疫方論__page_12.json')
    if not path.exists():
        pytest.skip('external evaluation fixture is unavailable')
    data = json.loads(path.read_text(encoding='utf8'))
    image_path = Path(data['image_path'])
    if not image_path.exists():
        pytest.skip('external page image is unavailable')
    image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    blocks = [SimpleNamespace(bbox=b['bbox']) for b in data['blocks']]
    h, w = image.shape[:2]
    for frame in ([0, 0, w//2, h], [w//2, 0, w, h]):
        result = estimate_physical_width(image, blocks, frame)
        assert result is None or result < 60
