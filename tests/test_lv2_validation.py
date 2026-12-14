import copy
import math
import unittest

from ocr.layout_v2.schema import HalfPage, LayoutResult, Region
from ocr.layout_v2.validation import project, validate_layout


class ValidationTests(unittest.TestCase):
    def sample(self, angle=0):
        a = math.radians(angle)
        c, s = math.cos(a), math.sin(a)
        # Rotate around the image center; keep the test geometry away from edges.
        f = [[c, -s, 200 - 200*c + 200*s],
             [s, c, 200 - 200*s - 200*c], [0, 0, 1]]
        inv = [[c, s, 200 - 200*c - 200*s],
               [-s, c, 200 + 200*s - 200*c], [0, 0, 1]]
        ident = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        half = HalfPage('h', 't', [0, 0, 400, 400], [400, 400], [400, 400], ident, f, f, inv, angle)
        def region(rid, typ, db, **kw):
            x1, y1, x2, y2 = db
            quad = project([[x1,y1], [x2,y1], [x2,y2], [x1,y2]], inv)
            bbox = [min(p[0] for p in quad), min(p[1] for p in quad), max(p[0] for p in quad), max(p[1] for p in quad)]
            return Region(rid, typ, bbox, quad=quad, deskew_bbox=db, half_page_id='h', transform_id='t', **kw)
        regions = [region('col', 'column', [70,70,330,330]),
                   region('main', 'main', [80,80,320,320], physical_column_id='col'),
                   region('g', 'double', [100,100,300,300], parent_region_id='main', group_id='g', right_id='r', left_id='l'),
                   region('r', 'right', [210,110,290,290], parent_region_id='g', group_id='g', reading_order=0),
                   region('l', 'left', [110,110,190,290], parent_region_id='g', group_id='g', reading_order=1)]
        candidate = Region('c', 'unknown', [10,10,20,20])
        return LayoutResult('page', 'hash', 400, 400, halves=[half], regions=regions,
                            candidates=[candidate], reading_order=['r','l'],
                            detections=[{'bbox': [0, 0, 0, 0], 'score': 0.01}])

    def test_rotations_json_roundtrip(self):
        for angle in (0, .5, -.5, 1, -1, 2, -2, 3, -3):
            with self.subTest(angle=angle):
                result = LayoutResult.from_json(self.sample(angle).to_json())
                self.assertIsNone(validate_layout(result))
                self.assertIsNone(validate_layout(result.to_dict()))

    def test_partial_and_pending(self):
        validate_layout(LayoutResult('p', 'h', 20, 20))
        result = self.sample().to_dict()
        result['regions'] = result['regions'][:3]
        result['regions'][2]['right_id'] = result['regions'][2]['left_id'] = None
        result['regions'][2]['status'] = 'pending'
        result['reading_order'] = []
        validate_layout(result)

    def test_invalid(self):
        mutations = [
            lambda r: r.update(image_width=0),
            lambda r: r['candidates'][0].update(bbox=[0, 0, 401, 1]),
            lambda r: r['candidates'][0].update(bbox=[1, 1, 1, 2]),
            lambda r: r['regions'][0].update(crop_bbox=[0, 0, 401, 2]),
            lambda r: r['regions'][0].update(ink_bbox=[0, 0, float('nan'), 2]),
            lambda r: r['regions'][0].update(physical_column_id='missing'),
            lambda r: r['regions'][1].update(parent_region_id='main'),
            lambda r: r['regions'][2].update(right_id='l', left_id='r'),
            lambda r: r['regions'][2].update(group_id='main'),
            lambda r: r['regions'][3].update(parent_region_id='main'),
            lambda r: r['candidates'][0].update(region_id='r'),
            lambda r: r.update(reading_order=['r', 'r']),
            lambda r: r.update(reading_order=['c']),
            lambda r: r.update(reading_order=['l', 'r']),
            lambda r: r['halves'][0]['inverse'][0].__setitem__(0, 2),
            lambda r: r['regions'][3]['quad'].reverse(),
            lambda r: r['regions'][3]['bbox'].__setitem__(0, 0),
            lambda r: r['regions'][3].update(transform_id='missing'),
            lambda r: r['candidates'][0].update(crop_bbox=[0,0,2,2], coordinate_space={'crop_bbox':'deskew'}),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                value = copy.deepcopy(self.sample().to_dict())
                mutate(value)
                with self.assertRaises(ValueError):
                    validate_layout(value)

    def test_project(self):
        self.assertEqual(project([[2, 4]], [[1,0,2],[0,1,-1],[0,0,1]]), [[4,3]])
        with self.assertRaises(ValueError):
            project([[1,2]], [[1,0,0],[0,1,0],[0,0,0]])


if __name__ == '__main__':
    unittest.main()
