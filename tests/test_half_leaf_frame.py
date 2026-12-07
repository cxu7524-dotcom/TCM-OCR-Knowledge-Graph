import unittest

from ocr.half_leaf_frame import filter_half_leaf_columns


def run(side, boxes):
    row = {'source': {'kind': 'real_ocr_cache', 'mapping_evidence': {'physical_side': side},
                      'coordinate_system': 'original_image_pixels_xyxy', 'image_size': [1000, 1000],
                      'split_x_approx': 500},
           'cols': [{'bbox': box, 'text': text} for text, box in boxes]}
    return filter_half_leaf_columns((1, side), 1, row)


def check_heading_marginalia_and_outer_edge(side, body, heading, margin):
    text, index = run(side, [('body', body), ('body2', [body[0]+50, 250, body[2]+50, 800]),
                             ('heading', heading), ('note', [heading[0], 100, heading[2], 180]),
                             ('margin', margin)])
    assert 'heading' in text and 'note' not in text and 'margin' not in text
    reasons = {e['column']['text']: e['reason'] for e in index['excluded_columns']}
    assert reasons['note'] == 'top_marginalia'
    assert reasons['margin'] == 'outside_outer_margin'


def check_inner_columns_and_small_seam_overlap(side, inner, touch):
    text, idx = run(side, [('inner', inner), ('touch', touch), ('cross', [480, 250, 520, 800])])
    assert 'inner' in text and 'touch' in text and 'cross' not in text
    assert idx['review_columns'][0]['reason'] == 'crosses_center_seam'


def check_physical_column_order():
    text, _ = run('L', [('left', [100, 200, 140, 800]), ('lower', [300, 500, 340, 800]),
                        ('right', [400, 200, 440, 800]), ('upper', [301, 200, 339, 400])])
    assert text.splitlines() == ['right', 'upper', 'lower', 'left']


def check_bottom_margin_and_small_sample_fallback():
    _, idx = run('L', [('body', [200, 200, 240, 800]), ('body2', [250, 200, 290, 800]), ('noise', [300, 900, 330, 920])])
    assert any(e['column']['text'] == 'noise' and e['reason'] == 'bottom_margin'
               for e in idx['excluded_columns'])


class HalfLeafFrameTests(unittest.TestCase):
    def test_left_heading_and_margin(self):
        check_heading_marginalia_and_outer_edge('L', [200, 250, 240, 800], [300, 190, 340, 380], [10, 300, 30, 600])

    def test_right_heading_and_margin(self):
        check_heading_marginalia_and_outer_edge('R', [700, 250, 740, 800], [600, 190, 640, 380], [970, 300, 990, 600])

    def test_left_inner_seam(self):
        check_inner_columns_and_small_seam_overlap('L', [450, 250, 495, 800], [438, 250, 505, 800])

    def test_right_inner_seam(self):
        check_inner_columns_and_small_seam_overlap('R', [505, 250, 560, 800], [495, 250, 562, 800])

    def test_order(self): check_physical_column_order()
    def test_bottom(self): check_bottom_margin_and_small_sample_fallback()
