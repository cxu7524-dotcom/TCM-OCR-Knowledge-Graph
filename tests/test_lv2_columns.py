import json
import unittest
import numpy as np
from ocr.layout_v2.columns import _audit_outer, recover_columns

class ColumnsTest(unittest.TestCase):
    def setUp(self):
        self.im = np.full((200, 200, 3), 255, np.uint8)
        self.frame = [10., 10., 190., 190.]

    def marks(self, xs, width=12):
        for x in xs:
            for y in range(25, 175, 20):
                self.im[y:y+12, x:x+width] = 0

    def rules(self, xs):
        return [dict(x=x, y0=10, y1=190, strength=1, slope=0) for x in xs]

    def run_case(self, mode, rules=(), detections=(), groups=()):
        r = recover_columns(self.im, self.frame, rules, detections, groups, mode)
        json.dumps(r, allow_nan=False)
        return r['columns']

    def test_large_columns(self):
        self.marks([30, 70, 110, 150], 20)
        cols = self.run_case('scale')
        self.assertEqual(len(cols), 4)
        self.assertGreater(cols[0]['center'], cols[-1]['center'])

    def test_double_tracks(self):
        self.marks([30, 40, 90, 100], 5)
        groups = [dict(group_bbox=[x-2, 20, x+17, 180], right_bbox=[x+10, 20, x+15, 180], left_bbox=[x, 20, x+5, 180], main_bbox=None, group_id=str(x)) for x in (30, 90)]
        self.assertEqual(len(self.run_case('half', groups=groups)), 4)
        self.assertEqual(len(self.run_case('scale', groups=groups)), 2)

    def test_missing_and_empty(self):
        self.marks([20, 60, 140])
        cols = self.run_case('scale', self.rules([10, 50, 90, 170]))
        self.assertEqual(len(cols), 4)
        self.assertTrue(any(c['evidence']['inferred_boundary'] for c in cols))
        self.assertTrue(any('empty' in c['uncertainty'] for c in cols))
        det = [dict(box=[20, 20, 30, 170], class_name='x', detection_id='1')]
        self.assertEqual(len(self.run_case('deim', self.rules([10, 50, 90, 130, 170]), det)), 4)

    def test_variable_and_double_edges(self):
        self.marks([20, 60, 110])
        cols = self.run_case('rules', self.rules([10, 12, 50, 90, 150, 152]))
        self.assertEqual([c['width'] for c in cols], [61., 40., 39.])

    def test_multiple_missing_and_outer_narrow_cell(self):
        self.im = np.full((200, 320, 3), 255, np.uint8)
        self.frame = [10., 10., 310., 190.]
        self.marks([25, 65, 105, 145, 185, 225, 265])
        result = recover_columns(self.im, self.frame,
            self.rules([10, 20, 60, 100, 220, 260, 300]), [], [], 'scale')
        self.assertEqual(len(result['columns']), 7)
        self.assertEqual(result['evidence']['inferred_rule_count'], 2)
        self.assertEqual(result['evidence']['period_model']['reason'], 'repeated_rules')
        self.assertTrue(result['evidence']['period_model']['candidates'])

    def test_detection_changes_period_decision_with_outer_rules(self):
        self.im = np.full((200, 200, 3), 255, np.uint8)
        self.marks([35, 48, 95, 108], 5)
        groups = [dict(group_bbox=[x-5, 20, x+55, 180],
                       left_bbox=[x, 30, x+5, 170], right_bbox=[x+13, 30, x+18, 170],
                       main_bbox=[x+20, 15, x+40, 28]) for x in (30, 90)]
        detections = [dict(box=[x-3, 30, x+3, 160], class_name='small')
                      for x in (40, 70, 100, 130)]
        scale = recover_columns(self.im, self.frame, self.rules([10, 190]), [], groups, 'scale')
        deim = recover_columns(self.im, self.frame, self.rules([10, 190]), detections, groups, 'deim')
        self.assertEqual(len(scale['columns']), 1)
        self.assertEqual(len(deim['columns']), 2)
        self.assertEqual(deim['evidence']['period_model']['reason'],
                         'groups_cross_main_detection_half_spacing')

    def test_adjacent_large_characters_not_merged_by_false_group(self):
        self.marks([30, 65], 20)
        groups = [dict(group_bbox=[25, 20, 90, 180],
                       left_bbox=[30, 20, 50, 180], right_bbox=[65, 20, 85, 180])]
        self.assertEqual(len(self.run_case('scale', groups=groups)), 2)

    def test_period_grid_rejects_dense_noise_and_short_strokes(self):
        self.im = np.full((620, 520, 3), 255, np.uint8)
        self.frame = [20., 10., 500., 610.]
        for x in range(55, 456, 50):
            for y in range(35, 590, 45):
                self.im[y:y+25, x:x+12] = 0
        xs = list(range(35, 486, 50)) + [22, 25, 28, 31, 480, 488, 492, 496]
        xs += [72, 104, 126, 173, 208, 247, 278, 311, 353, 397, 429, 468]
        rules = [dict(x=x, y0=10, y1=610, strength=1) for x in xs]
        rules += [dict(x=x, y0=100, y1=160, strength=1) for x in range(40, 490, 9)]
        result = recover_columns(self.im, self.frame, rules, [], [], 'scale')
        self.assertEqual(len(result['columns']), 9)
        self.assertAlmostEqual(result['evidence']['period_model']['selected_period'], 50, delta=2)
        self.assertIn('coverage', result['evidence']['period_model']['confidence'])

    def test_unruled_repeated_detection_rows(self):
        self.im = np.full((620, 520, 3), 255, np.uint8)
        self.frame = [20., 10., 500., 610.]
        ds = []
        for x in range(60, 461, 50):
            for y in (60, 180, 300, 420):
                self.im[y:y+25, x-6:x+6] = 0
                ds.append(dict(box=[x-6, y, x+6, y+25], class_name='text'))
        result = recover_columns(self.im, self.frame, [], ds, [], 'deim')
        self.assertEqual(len(result['columns']), 9)
        self.assertAlmostEqual(result['evidence']['period_model']['selected_period'], 50, delta=2)

    def test_main_center_false_rules_with_short_rows_and_scale(self):
        for scale in (0.8, 1., 1.3):
            with self.subTest(scale=scale):
                box = lambda values: [v*scale for v in values]
                image = np.full((round(556*scale), round(511*scale), 3), 255, np.uint8)
                centers = [59, 109, 158, 209, 256, 305, 356, 404, 453]
                mains = [dict(box=box([x-14, 30, x+14, 520 if i < 5 else 110]),
                              class_name='line_main') for i, x in enumerate(centers)]
                mains += [dict(box=box([x-14, 370, x+14, 450]), class_name='line_main')
                          for x in centers[5:]]
                for i, x in enumerate(centers):
                    for y in range(35, 510 if i < 5 else 105, 40):
                        image[round(y*scale):round((y+20)*scale),
                              round((x-5)*scale):round((x+5)*scale)] = 0
                    if i >= 5:
                        for y in (375, 415):
                            image[round(y*scale):round((y+20)*scale),
                                  round((x-5)*scale):round((x+5)*scale)] = 0
                rules = [dict(x=x*scale, y0=0, y1=556*scale, strength=s)
                         for x, s in ((34, 1), (152, .53), (207, .48), (260, .38), (481, 1))]
                result = recover_columns(image, box([0, 0, 511, 556]), rules, mains, [], 'deim', side='single')
                model = result['evidence']['period_model']
                self.assertAlmostEqual(model['selected_period'], 49.5*scale, delta=2*scale)
                self.assertEqual(len(model['excluded_text_center_rules']), 3)
                self.assertEqual(len(result['columns']), 9)
                self.assertTrue(all(any(abs(c['center']-x*scale) < 8*scale
                                        for c in result['columns']) for x in centers))
                self.assertEqual(result['evidence']['rule_count'], 5)
                scale_result = recover_columns(image, box([0, 0, 511, 556]), rules, mains, [], 'scale')
                self.assertNotIn('excluded_text_center_rules', scale_result['evidence']['period_model'])

    def test_regular_rules_and_sparse_mains_are_not_excluded(self):
        image = np.full((620, 520, 3), 255, np.uint8)
        frame = [20, 10, 500, 610]
        mains = [dict(box=[x-14, 40, x+14, 570], class_name='line_main')
                 for x in range(60, 461, 50)]
        rules = [dict(x=x, y0=10, y1=610, strength=1) for x in range(35, 486, 50)]
        result = recover_columns(image, frame, rules, mains, [], 'deim', side='single')
        self.assertAlmostEqual(result['evidence']['period_model']['selected_period'], 50, delta=2)
        self.assertNotIn('excluded_text_center_rules', result['evidence']['period_model'])
        centered_rules = [dict(x=x, y0=10, y1=610, strength=1) for x in range(60, 461, 50)]
        result = recover_columns(image, frame, centered_rules, mains, [], 'deim', side='single')
        self.assertNotIn('excluded_text_center_rules', result['evidence']['period_model'])
        sparse = recover_columns(image, frame, centered_rules[:3], mains[:3], [], 'deim', side='single')
        self.assertNotIn('excluded_text_center_rules', sparse['evidence']['period_model'])

    def test_grid_fills_missing_boundary_and_keeps_empty_cell(self):
        self.im = np.full((620, 520, 3), 255, np.uint8)
        self.frame = [20., 10., 500., 610.]
        for x in range(60, 461, 50):
            if x != 260:
                for y in range(40, 580, 50):
                    self.im[y:y+25, x-6:x+6] = 0
        rules = [dict(x=x, y0=10, y1=610, strength=1)
                 for x in range(35, 486, 50) if x != 235]
        result = recover_columns(self.im, self.frame, rules, [], [], 'scale')
        self.assertEqual(len(result['columns']), 9)
        self.assertTrue(any(c['evidence']['inferred_boundary'] for c in result['columns']))
        self.assertTrue(any('empty' in c['uncertainty'] for c in result['columns']))

    def test_unruled_repeated_paired_groups(self):
        self.im = np.full((620, 520, 3), 255, np.uint8)
        self.frame = [20., 10., 500., 610.]
        groups = []
        for x in range(60, 461, 50):
            for y in (50, 280):
                self.im[y:y+100, x-12:x-7] = 0
                self.im[y:y+100, x+7:x+12] = 0
                groups.append(dict(group_bbox=[x-25, y, x+25, y+100],
                                   left_bbox=[x-12, y, x-7, y+100],
                                   right_bbox=[x+7, y, x+12, y+100]))
        result = recover_columns(self.im, self.frame, [], [], groups, 'scale')
        self.assertEqual(len(result['columns']), 9)
        self.assertAlmostEqual(result['evidence']['period_model']['selected_period'], 50, delta=2)

    def test_main_centers_defeat_double_period_on_unequal_leaves(self):
        image = np.full((820, 1100, 3), 255, np.uint8)
        for left, right in ((10, 490), (550, 1080)):
            centers = [left+40+43*i for i in range(10)]
            detections = [dict(box=[x-10, 40, x+10, 760], class_name='line_main')
                          for x in centers]
            detections += [dict(box=[left+20, 30, left+23, 780], class_name='line_main'),
                           dict(box=[left+100, 30, left+210, 780], class_name='line_main')]
            detections += [dict(box=[left+30+43*i, 50, left+38+43*i, 700],
                                class_name='line_note') for i in range(5)]
            rules = [dict(x=left+18+86*i, y0=10, y1=810, strength=1)
                     for i in range(6)]
            rules += [dict(x=left+x, y0=10, y1=810, strength=1)
                      for x in (67, 122, 199, 274, 361, 449)]
            result = recover_columns(image, [left, 10, right, 810], rules,
                                     detections, [], 'deim')
            cols = result['columns']
            self.assertAlmostEqual(result['evidence']['period_model']['selected_period'], 43, delta=2)
            self.assertEqual(len(cols), 10)
            self.assertTrue(all(any(abs(c['center']-x) < 9 for c in cols) for x in centers))

    def test_paired_tracks_with_crossing_groups_and_rules(self):
        image = np.full((820, 520, 3), 255, np.uint8)
        centers = [75+80*i for i in range(5)]
        detections, groups = [], []
        for x in centers:
            for dx in (-20, 20):
                detections.append(dict(box=[x+dx-4, 35, x+dx+4, 770], class_name='line_main'))
            groups.append(dict(group_bbox=[x-40, 30, x+40, 780],
                               left_bbox=[x-24, 40, x-16, 760],
                               right_bbox=[x+16, 40, x+24, 760],
                               main_bbox=[x-8, 40, x+8, 70]))
        rules = [dict(x=x-40, y0=10, y1=810, strength=1) for x in centers]
        rules.append(dict(x=centers[-1]+40, y0=10, y1=810, strength=1))
        result = recover_columns(image, [15, 10, 465, 810], rules, detections, groups, 'deim')
        self.assertAlmostEqual(result['evidence']['period_model']['selected_period'], 80, delta=5)
        self.assertEqual(len(result['columns']), 5)

    def test_long_main_chain_overrides_double_period_groups(self):
        for scale in (0.8, 1., 1.4):
            with self.subTest(scale=scale):
                def box(values):
                    return [v*scale for v in values]
                image = np.full((round(620*scale), round(530*scale), 3), 255, np.uint8)
                centers = [90+43*i for i in range(7)]
                detections = [dict(box=box([x-(39+i%4*2)/2, 20,
                                            x+(39+i%4*2)/2, 580]),
                                   class_name='line_main') for i, x in enumerate(centers)]
                detections += [dict(box=box([x-12.5, 40, x+12.5, 540]),
                                    class_name='line_main') for x in (390, 412, 434, 456)]
                groups = [dict(group_bbox=box([x-40, 80, x+40, 220]),
                               left_bbox=box([x-25, 90, x-15, 210]),
                               right_bbox=box([x+15, 90, x+25, 210]),
                               main_bbox=box([x-5, 90, x+5, 120]))
                          for x in (135, 215, 295, 375)]
                rules = [dict(x=x*scale, y0=10*scale, y1=610*scale, strength=1)
                         for x in (20, 23, 27, 95, 180, 261, 350, 414, 458, 499, 503, 507)]
                result = recover_columns(image, box([10, 10, 520, 610]),
                                         rules, detections, groups, 'deim')
                self.assertAlmostEqual(result['evidence']['period_model']['selected_period'],
                                       43*scale, delta=2.5*scale)
                self.assertTrue(all(any(abs(c['center']-x*scale) < 10*scale
                                        for c in result['columns']) for x in centers))

    def test_paired_narrow_main_chain_keeps_crossing_group_period(self):
        for scale in (0.8, 1., 1.4):
            with self.subTest(scale=scale):
                def box(values):
                    return [v*scale for v in values]
                image = np.full((round(820*scale), round(520*scale), 3), 255, np.uint8)
                centers = [75+80*i for i in range(5)]
                detections = [dict(box=box([x+dx-12.5, 30, x+dx+12.5, 790]),
                                   class_name='line_main')
                              for x in centers for dx in (-20, 20)]
                groups = [dict(group_bbox=box([x-40, 30, x+40, 780]),
                               left_bbox=box([x-30, 40, x-10, 760]),
                               right_bbox=box([x+10, 40, x+30, 760]),
                               main_bbox=box([x-8, 40, x+8, 70])) for x in centers]
                rules = [dict(x=x*scale, y0=10*scale, y1=810*scale, strength=1)
                         for x in [x-40 for x in centers]+[centers[-1]+40]]
                result = recover_columns(image, box([15, 10, 465, 810]),
                                         rules, detections, groups, 'deim')
                self.assertAlmostEqual(result['evidence']['period_model']['selected_period'],
                                       80*scale, delta=5*scale)
                self.assertEqual(len(result['columns']), 5)

    def test_four_wide_small_tracks_do_not_split_ruled_pairs(self):
        image = np.full((620, 530, 3), 255, np.uint8)
        centers = [90+43*i for i in range(7)]
        detections = [dict(box=[x-12.5, 40, x+12.5, 540], class_name='line_main')
                      for x in (122, 144, 165, 187)]
        groups = [dict(group_bbox=[x-21.5, 40, x+21.5, 540],
                       left_bbox=[x-20, 50, x-8, 530],
                       right_bbox=[x+8, 50, x+20, 530],
                       main_bbox=[x-5, 50, x+5, 80]) for x in centers]
        rules = [dict(x=68.5+43*i, y0=10, y1=610, strength=1) for i in range(8)]
        result = recover_columns(image, [10, 10, 520, 610], rules, detections, groups, 'deim')
        self.assertAlmostEqual(result['evidence']['period_model']['selected_period'], 43, delta=2)
        self.assertEqual(len(result['columns']), 7)

    def test_strong_rules_support_empty_cells_without_main_lines(self):
        image = np.full((820, 520, 3), 255, np.uint8)
        rules = [dict(x=x, y0=10, y1=810, strength=1) for x in range(35, 486, 50)]
        result = recover_columns(image, [20, 10, 500, 810], rules, [], [], 'deim')
        self.assertEqual(len(result['columns']), 9)
        self.assertTrue(all('empty' in c['uncertainty'] for c in result['columns']))

    def test_outer_grid_review(self):
        frame = [20, 10, 500, 610]
        rules = [dict(x=x, y0=10, y1=610, strength=1) for x in range(35, 486, 50)]
        mains = [dict(box=[x-10, 40, x+10, 570], class_name='line_main')
                 for x in range(110, 461, 50)]
        def run(image, detections, lines=rules, groups=(), mode='deim'):
            result = recover_columns(image, frame, lines, detections, groups, mode)
            json.dumps(result, allow_nan=False)
            return result
        blank = np.full((620, 1040, 3), 255, np.uint8)
        narrow = mains + [dict(box=[57, 40, 63, 570], class_name='line_main')]
        result = run(blank, narrow)
        self.assertEqual(len(result['columns']), 8)
        self.assertEqual(result['evidence']['period_model']['excluded_outer_cells'][0]['reason'],
                         'narrow_or_short_text')
        self.assertLess(result['evidence']['period_model']['excluded_outer_cells'][0]['bbox'][0], 60)
        black = blank.copy()
        black[10:610, 59:62] = 0
        result = run(black, mains)
        self.assertEqual(len(result['columns']), 8)
        self.assertEqual(result['evidence']['period_model']['excluded_outer_cells'][0]['reason'], 'black_edge')
        self.assertEqual(len(run(blank, mains)['columns']), 9)  # bounded blank
        ruled = blank.copy()
        for rule in rules:
            ruled[10:610, rule['x']] = 0
        self.assertEqual(len(run(ruled, mains)['columns']), 9)
        self.assertEqual(len(run(blank, narrow, mode='scale')['columns']), 9)
        normal = mains + [dict(box=[50, 300, 70, 500], class_name='line_main')]
        self.assertEqual(len(run(blank, normal)['columns']), 9)  # shorter normal segment
        sparse = run(blank, narrow[:3] + narrow[-1:])
        self.assertEqual(sparse['evidence']['period_model']['excluded_outer_cells'], [])
        group = dict(group_bbox=[35, 20, 85, 580], left_bbox=[45, 30, 50, 570],
                     right_bbox=[70, 30, 75, 570])
        self.assertEqual(len(run(blank, narrow, groups=[group])['columns']), 9)

    def test_outer_review_respects_side(self):
        image = np.full((620, 1040, 3), 255, np.uint8)
        frame = [540, 10, 1020, 610]
        rules = [dict(x=x, y0=10, y1=610, strength=1) for x in range(555, 1006, 50)]
        mains = [dict(box=[x-10, 40, x+10, 570], class_name='line_main')
                 for x in range(580, 931, 50)]
        detections = mains + [dict(box=[977, 40, 983, 570], class_name='line_main'),
                              dict(box=[557, 40, 563, 570], class_name='line_note')]
        result = recover_columns(image, frame, rules, detections, [], 'deim')
        self.assertEqual(len(result['columns']), 8)
        self.assertLess(result['evidence']['period_model']['excluded_outer_cells'][0]['bbox'][0], 1000)
        self.assertGreater(result['evidence']['period_model']['excluded_outer_cells'][0]['bbox'][0], 930)

    def test_near_full_frame_outer_black_and_paper(self):
        frame = [20, 10, 500, 610]
        rules = [dict(x=x, y0=10, y1=610, strength=1) for x in range(35, 486, 50)]
        for side in ('left', 'right'):
            with self.subTest(side=side):
                image = np.full((620, 520, 3), 255, np.uint8)
                a, b = (45, 65) if side == 'left' else (455, 475)
                image[10:610, a:b] = 0
                result = recover_columns(image, frame, rules, [], [], 'deim', side=side)
                self.assertEqual(len(result['columns']), 8)
                excluded = result['evidence']['period_model']['excluded_outer_cells']
                self.assertEqual(excluded[0]['reason'], 'broad_black_edge')
                self.assertTrue(excluded[0]['bbox'][0] <= a < excluded[0]['bbox'][2])
                self.assertEqual(len(recover_columns(image, frame, rules, [], [], 'deim', side='single')['columns']), 9)
                self.assertEqual(len(recover_columns(image, frame, rules, [], [], 'scale', side=side)['columns']), 9)
                image[10:610, a:b] = 255
                self.assertEqual(len(recover_columns(image, frame, rules, [], [], 'deim', side=side)['columns']), 9)
                image[10:610, a:a+1] = 0
                self.assertEqual(len(recover_columns(image, frame, rules, [], [], 'deim', side=side)['columns']), 9)

    def test_yellow_paper_does_not_become_black_edge(self):
        image = np.full((620, 520, 3), (150, 190, 220), np.uint8)
        frame = [20, 10, 500, 610]
        rules = [dict(x=x, y0=10, y1=610, strength=1) for x in range(35, 486, 50)]
        mains = [dict(box=[x-10, 40, x+10, 570], class_name='line_main')
                 for x in range(60, 461, 50)]
        for x in range(60, 461, 50):
            for y in range(40, 570, 40):
                image[y:y+20, x-6:x+6] = 0
        for side in ('left', 'right'):
            result = recover_columns(image, frame, rules, mains, [], 'deim', side=side)
            self.assertEqual(len(result['columns']), 9)
            self.assertEqual(result['evidence']['period_model']['excluded_outer_cells'], [])
            sparse = recover_columns(image, frame, rules, [], [], 'deim', side=side)
            self.assertEqual(sparse['evidence']['period_model']['excluded_outer_cells'], [])

    def test_broad_black_with_residual_outer_margin(self):
        image = np.full((620, 520, 3), 255, np.uint8)
        frame = [10, 10, 510, 610]
        rules = [dict(x=x, y0=10, y1=610, strength=1) for x in range(35, 486, 50)]
        for side, a in (('left', 45), ('right', 455)):
            with self.subTest(side=side, integration=True):
                sample = image.copy()
                sample[10:610, a:a+20] = 0
                result = recover_columns(sample, frame, rules, [], [], 'deim', side=side)
                self.assertEqual(len(result['columns']), 8)
                self.assertEqual(result['evidence']['period_model']['excluded_outer_cells'][0]['reason'],
                                 'broad_black_edge')
        pitch = 50
        intervals = [(50+i*pitch, 100+i*pitch, 'period_grid') for i in range(6)]
        boundaries = list(range(50, 351, pitch))
        mains = [dict(box=[a+15, 20, b-15, 180], class_name='line_main')
                 for a, b, _ in intervals]
        for side in ('left', 'right'):
            for margin in (20, 35):
                with self.subTest(side=side, margin=margin):
                    frame = [50-margin, 0, 350+margin, 200]
                    outer = intervals[0] if side == 'left' else intervals[-1]
                    gray = np.full((200, int(frame[2]-frame[0])), 255, np.uint8)
                    start = int(outer[0]+15-frame[0])
                    gray[:, start:start+20] = 0
                    inner_mains = mains[1:] if side == 'left' else mains[:-1]
                    def audit(image, chosen_side=side, dets=inner_mains, group=()):
                        return _audit_outer(intervals, frame, int(frame[2]), image,
                                            boundaries, dets, group, pitch, chosen_side)
                    kept, excluded = audit(gray)
                    self.assertEqual(len(kept), 5)
                    self.assertEqual(excluded[0]['reason'], 'broad_black_edge')
                    self.assertEqual(audit(gray, 'single')[1], [])
                    self.assertEqual(audit(gray, None)[1], [])
                    self.assertEqual(audit(gray, dets=mains)[1], [])
                    a, b, _ = outer
                    group = [dict(group_bbox=[a, 10, b, 190],
                                  left_bbox=[a+5, 20, a+10, 180],
                                  right_bbox=[b-10, 20, b-5, 180])]
                    self.assertEqual(audit(gray, group=group)[1], [])
                    thin = np.full_like(gray, 255)
                    thin[:, start] = 0
                    self.assertEqual(audit(thin)[1], [])
                    narrow = inner_mains + [dict(box=[a+22, 20, a+28, 180],
                                                 class_name='line_note')]
                    self.assertEqual(audit(np.full_like(gray, 255), dets=narrow)[1], [])
            with self.subTest(side=side, margin='one_period'):
                frame = [0, 0, 400, 200]
                gray = np.full((200, 400), 255, np.uint8)
                a, b, _ = intervals[0] if side == 'left' else intervals[-1]
                gray[:, a+15:a+35] = 0
                self.assertEqual(_audit_outer(intervals, frame, 400, gray, boundaries,
                                              [], [], pitch, side)[1], [])

    def test_blank(self):
        for mode in ('half', 'deskew', 'rules', 'scale', 'deim'):
            self.assertEqual(self.run_case(mode), [])

    def test_ablation(self):
        self.marks([30, 80])
        class Poison:
            def __iter__(self):
                raise AssertionError('later evidence was read')
        for mode in ('half', 'deskew'):
            recover_columns(self.im, self.frame, Poison(), Poison(), Poison(), mode)
        recover_columns(self.im, self.frame, [], Poison(), Poison(), 'rules')
        recover_columns(self.im, self.frame, [], Poison(), [], 'scale')

if __name__ == '__main__':
    unittest.main()
