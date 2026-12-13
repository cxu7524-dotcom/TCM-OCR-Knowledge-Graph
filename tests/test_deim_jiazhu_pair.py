import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from app.schemas import Block, LayoutResult
from ocr import deim_jiazhu_pair as pair

ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / 'data/uploads/P20261210191949-04eba7.png'
WEIGHTS = [ROOT / '模型权重/PP-OCRv5_server_rec_official.onnx',
           ROOT / '模型权重/deim-s-1024x1024-261124.onnx']
FRAME = [{'half': 'test', 'bbox': [0, 0, 1000, 500]}]


def block(box, text='正文正文正文正文正文正文正文', order=1):
    return Block(bbox=box, text=text, quote=text, text_norm=text, kind='paragraph',
                 line_id=str(box[0]), page_id='p', reading_order=order, conf=0.8)


def analysis(*types):
    return SimpleNamespace(segments=[SimpleNamespace(seg_type=t) for t in types])


class ConfigTests(unittest.TestCase):
    def test_switch_in_fresh_process(self):
        code = ('import json; from app.config import CONFIG; '
                'print(json.dumps([CONFIG.ocr.deim_jiazhu_pair, '
                'CONFIG.summary()["ocr_deim_jiazhu_pair"]]))')
        for value, expected in [(None, True), ('0', False)]:
            with self.subTest(value=value):
                env = os.environ.copy()
                env.pop('TCM_OCR_DEIM_JIAZHU_PAIR', None)
                if value is not None:
                    env['TCM_OCR_DEIM_JIAZHU_PAIR'] = value
                output = subprocess.check_output([sys.executable, '-c', code], cwd=ROOT, env=env, text=True)
                self.assertEqual(json.loads(output), [expected, expected])


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((500, 1000, 3), 255, np.uint8)

    def test_full_width_columns_not_paired(self):
        blocks = [block([100, 10, 200, 400]), block([215, 10, 315, 400])]
        self.assertEqual(pair.find_deim_pair_candidates(self.image, blocks, frames=FRAME), [])

    def test_dashed_and_real_ruling(self):
        left, right = [100, 10, 150, 400], [152, 10, 202, 400]
        for y in range(10, 400, 30):
            self.image[y:y + 12, 151] = 0
        self.assertTrue(pair.has_seam_vertical_ruling(self.image, left, right))
        blocks = [block(left), block(right), block([300, 10, 400, 400]), block([420, 10, 520, 400])]
        self.assertEqual(pair.find_deim_pair_candidates(self.image, blocks, frames=FRAME), [])
        path = Path(r'D:\A中医药赛题\古籍评测集\医家类\温疫方論\page_21.png')
        if path.exists():
            from ocr.vertical import imread_unicode
            image = imread_unicode(str(path))
            self.assertIsNotNone(image)
            self.assertTrue(pair.has_seam_vertical_ruling(image, [908, 186, 945, 752], [951, 184, 988, 752]))

    def test_matching_is_one_to_one(self):
        blocks = [block(b) for b in ([100, 10, 165, 400], [150, 10, 215, 400],
                  [200, 10, 265, 400], [400, 10, 510, 400], [530, 10, 640, 400],
                  [660, 10, 770, 400])]
        candidates = pair.find_deim_pair_candidates(self.image, blocks, frames=FRAME)
        self.assertLessEqual(len(candidates), 1)
        indices = [c[k] for c in candidates for k in ('left_idx', 'right_idx')]
        self.assertEqual(len(indices), len(set(indices)))

    def _assert_fallback(self, seg, reassembly=None, error=None, reason=None):
        blocks = [block([100, 10, 160, 400], '甲' * 15, 1),
                  block([150, 10, 210, 400], '乙' * 15, 2)]
        before = copy.deepcopy(blocks)
        candidate = {'mode': 'pair', 'half': 'test', 'left_idx': 0, 'right_idx': 1,
                     'union_bbox': [100, 10, 210, 400], 'col_w': 100, 'pitch': 115, 'score': 1}
        with patch.object(pair, 'find_deim_pair_candidates', return_value=[candidate]), \
             patch.object(pair, 'reassemble_column_block', side_effect=error, return_value=(reassembly, {})):
            result, traces = pair.apply_deim_jiazhu_pair(self.image, blocks, frames=FRAME, seg_fn=lambda *a, **k: seg)
        self.assertEqual(blocks, before)
        self.assertEqual(result, before)
        self.assertEqual(len(traces), 1)
        self.assertFalse(traces[0]['adopted'])
        if reason:
            self.assertEqual(traces[0]['reason'], reason)

    def test_pure_dual_track_is_not_adopted(self):
        self._assert_fallback(analysis('dual_track'), reason='missing_large_or_dual')

    def test_lossless_fallback(self):
        large = {'seg_type': 'large', 'text': '辰砂', 'bbox': [100, 10, 210, 50]}
        dual = {'seg_type': 'dual_right', 'text': '甲', 'bbox': [100, 60, 150, 100]}
        cases = [(None, None), (None, RuntimeError('failure')),
                 ({'text': '辰砂', 'segments': [large, dual], 'conf': .99}, None),
                 ({'text': '辰砂' * 15, 'segments': [large], 'conf': .99}, None)]
        for result, error in cases:
            with self.subTest(result=result, error=error):
                self._assert_fallback(analysis('large', 'dual_track'), result, error)


    def test_incomplete_dual_tracks_and_single_track(self):
        candidate = {'mode': 'pair', 'half': 'test', 'left_idx': 0, 'right_idx': 1,
                     'union_bbox': [100, 10, 210, 400], 'col_w': 100, 'pitch': 115, 'score': 1}
        def seg(kind, text, y1, y2, group=None):
            item = {'seg_type': kind, 'text': text, 'bbox': [100, y1, 210, y2]}
            if group is not None:
                item['group_id'] = f'col:dual:{group}'
            return item
        dual = lambda: SimpleNamespace(seg_type='dual_track', right_box=[0, 0, 1, 1], left_box=[1, 0, 2, 1])
        large = SimpleNamespace(seg_type='large')
        single = SimpleNamespace(seg_type='single_track')
        cases = [
            (SimpleNamespace(segments=[large, dual()]),
             [seg('large', '甲' * 8, 10, 70), seg('dual_right', '乙' * 4, 80, 130, 1)], False),
            (SimpleNamespace(segments=[large, dual(), dual()]),
             [seg('large', '甲' * 4, 10, 50), seg('dual_right', '乙' * 3, 60, 100, 1),
              seg('dual_left', '丙' * 3, 60, 100, 1), seg('dual_right', '丁' * 4, 110, 150, 2)], False),
            (SimpleNamespace(segments=[large, dual(), single]),
             [seg('large', '甲' * 4, 10, 50), seg('dual_right', '乙' * 4, 60, 100, 1),
              seg('dual_left', '丙' * 4, 60, 100, 1), seg('single_track', '丁' * 4, 110, 150)], True),
        ]
        for analyzed, segments, adopted in cases:
            with self.subTest(adopted=adopted, segments=segments):
                blocks = [block([100, 10, 160, 400], '甲' * 8, 1),
                          block([150, 10, 210, 400], '乙' * 8, 2)]
                before = copy.deepcopy(blocks)
                result_data = {'text': ''.join(s['text'] for s in segments), 'segments': segments, 'conf': .99}
                with patch.object(pair, 'find_deim_pair_candidates', return_value=[candidate]), \
                     patch.object(pair, 'reassemble_column_block', return_value=(result_data, {})):
                    result, traces = pair.apply_deim_jiazhu_pair(
                        self.image, blocks, frames=FRAME, seg_fn=lambda *a, **k: analyzed)
                self.assertEqual(blocks, before)
                self.assertEqual(len(traces), 1)
                self.assertIs(traces[0]['adopted'], adopted)
                if adopted:
                    self.assertEqual(len(result), 1)
                    self.assertEqual(result[0].text, result_data['text'])
                else:
                    self.assertEqual(result, before)
                    self.assertEqual(traces[0]['reason'], 'incomplete_dual_track')

    def test_empty_second_dual_track_rejected_with_real_reassemble(self):
        from ocr.column_segments import ColumnSegment, ColumnSegmentAnalysis
        from ocr.recognize import CropCTCResult

        blocks = [block([100, 10, 160, 400], '甲' * 8, 1),
                  block([150, 10, 210, 400], '乙' * 8, 2)]
        before = copy.deepcopy(blocks)
        candidate = {'mode': 'pair', 'half': 'test', 'left_idx': 0, 'right_idx': 1,
                     'union_bbox': [100, 10, 210, 400], 'col_w': 100, 'pitch': 115, 'score': 1}
        analyzed = ColumnSegmentAnalysis(
            width=110, height=390, inner_x1=0, inner_x2=110, large_char_h=60,
            segments=[
                ColumnSegment('large', 20, 80, 0, 110),
                ColumnSegment('dual_track', 110, 180, 0, 110,
                              right_box=(55, 110, 110, 180), left_box=(0, 110, 55, 180), split_x=55),
                ColumnSegment('dual_track', 220, 290, 0, 110,
                              right_box=(55, 220, 110, 290), left_box=(0, 220, 55, 290), split_x=55),
            ], clean_bw=np.zeros((390, 110), dtype=np.uint8))
        self.image[40:80, 120:190] = 40
        self.image[130:180, 165:200] = 80
        self.image[130:180, 110:145] = 120
        self.image[240:290, 110:200] = 180

        def recognize(crop):
            marker = int(crop.min())
            if marker < 60:
                return '辰砂四味', .95
            if marker < 100:
                return '酒洗五分', .95
            if marker < 150:
                return '研细末用', .95
            return '', 0.0

        with patch.object(pair, 'find_deim_pair_candidates', return_value=[candidate]):
            result, traces = pair.apply_deim_jiazhu_pair(
                self.image, blocks, frames=FRAME, scale=1.0, seg_fn=lambda _c, **_kw: analyzed,
                rec_fn=recognize, ctc_rec_fn=lambda _c, **_kw: CropCTCResult())
        self.assertFalse(traces[0]['adopted'])
        self.assertEqual(traces[0]['reason'], 'incomplete_dual_track')
        self.assertEqual(traces[0].get('after'), '辰砂四味酒洗五分研细末用')
        self.assertEqual(result, before)

    def test_allowed_halves_only_processes_right(self):
        frames = [{'half': 'R', 'bbox': [500, 0, 1000, 500]},
                  {'half': 'L', 'bbox': [0, 0, 500, 500]}]
        boxes = [[600, 10, 660, 400], [650, 10, 710, 400],
                 [750, 10, 850, 400], [875, 10, 975, 400],
                 [100, 10, 160, 400], [150, 10, 210, 400],
                 [250, 10, 350, 400], [375, 10, 475, 400]]
        blocks = [block(b, '甲' * 8, i + 1) for i, b in enumerate(boxes)]
        before = copy.deepcopy(blocks)
        all_candidates = pair.find_deim_pair_candidates(self.image, blocks, frames=frames)
        self.assertEqual({c['half'] for c in all_candidates}, {'R', 'L'})
        candidates = pair.find_deim_pair_candidates(self.image, blocks, frames=frames, allowed_halves={'R'})
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]['half'], 'R')
        self.assertEqual({candidates[0]['left_idx'], candidates[0]['right_idx']}, {0, 1})
        analyzed = SimpleNamespace(segments=[SimpleNamespace(seg_type='large'),
            SimpleNamespace(seg_type='dual_track', right_box=[0, 0, 1, 1], left_box=[1, 0, 2, 1])])
        segments = [{'seg_type': 'large', 'text': '甲' * 8, 'bbox': [600, 10, 710, 70]},
                    {'seg_type': 'dual_right', 'text': '乙' * 4, 'bbox': [650, 80, 710, 130], 'group_id': 'col:dual:1'},
                    {'seg_type': 'dual_left', 'text': '丙' * 4, 'bbox': [600, 80, 660, 130], 'group_id': 'col:dual:1'}]
        with patch.object(pair, 'reassemble_column_block', return_value=(
                {'text': '甲' * 8 + '乙' * 4 + '丙' * 4, 'segments': segments, 'conf': .99}, {})) as reassemble:
            result, traces = pair.apply_deim_jiazhu_pair(
                self.image, blocks, frames=frames, allowed_halves={'R'}, seg_fn=lambda *a, **k: analyzed)
        self.assertEqual(len(traces), 1)
        self.assertEqual(traces[0]['half'], 'R')
        self.assertTrue(traces[0]['adopted'])
        reassemble.assert_called_once()
        self.assertEqual(blocks, before)
        left_result = [b for b in result if b.bbox[0] < 500]
        self.assertEqual(len(left_result), 4)
        for actual, original in zip(left_result, before[4:]):
            expected = copy.deepcopy(original)
            expected.reading_order = actual.reading_order
            self.assertEqual(actual, expected)

    def test_pipeline_uses_actual_half_backends(self):
        from ocr import pipeline
        from ocr.recognize import RecognizeResult
        from ocr import column_jiazhu, vertical
        cfg = replace(pipeline.CONFIG, ocr=replace(pipeline.CONFIG.ocr,
            det_backend='ndlocr_deimv2', deim_jiazhu_pair=True, col_seg_jiazhu=True,
            vlm_review_enabled=False, cross_column_split=False, merge_jiazhu=False, deshowthrough=False))
        for halves, expected in [({'R': 'rapidocr', 'L': 'rapidocr'}, None),
                                 ({'R': 'ndlocr_deimv2', 'L': 'rapidocr'}, {'R'})]:
            with self.subTest(halves=halves), tempfile.TemporaryDirectory() as tmp:
                rec = RecognizeResult(blocks=[block([100, 10, 160, 400])], width=1000, height=500,
                    is_demo=False, model_loaded=True, det_halves=halves,
                    notes=['检测模型：ndlocr-lite:fake.onnx'])
                with patch.object(pipeline, 'CONFIG', cfg), \
                     patch.object(pipeline, '_recognize_page', return_value=rec), \
                     patch.object(pipeline, '_write_review_queue', return_value=str(Path(tmp) / 'review.json')), \
                     patch.object(pipeline.correct, 'write_trace', return_value=str(Path(tmp) / 'trace.json')), \
                     patch.object(vertical, 'imread_unicode', return_value=self.image), \
                     patch.object(column_jiazhu, 'apply_column_seg_jiazhu', side_effect=lambda image, blocks, **kw: (blocks, [])), \
                     patch.object(pair, 'apply_deim_jiazhu_pair', side_effect=lambda image, blocks, **kw: (blocks, [])) as apply:
                    result = pipeline.run_ocr('synthetic.png', page_id='p')
                self.assertFalse(result.is_demo, result.notes)
                if expected is None:
                    apply.assert_not_called()
                else:
                    apply.assert_called_once()
                    self.assertEqual(apply.call_args.kwargs['allowed_halves'], expected)

    def test_sync_layout_cols_after_empty_column(self):
        from ocr.layout import sync_layout_cols
        boxes = [[300, 10, 320, 110], [302, 120, 322, 180], [200, 10, 240, 210],
                 [100, 10, 125, 110], [1, 1, 2, 2], [3, 1, 4, 2], [5, 1, 6, 2]]
        blocks = [block(box, order=99) for box in boxes]
        for b, col_id in zip(blocks, [0, 0, 2, 3, -1, -2, -3]):
            b.col_id = col_id
        blocks[0].block_ref = 'p:first'
        lay = LayoutResult(cols=[{'col_id': i, 'block_count': 0} for i in range(4)])
        sync_layout_cols(blocks, lay)
        self.assertEqual([b.col_id for b in blocks], [0, 0, 1, 2, -1, -2, -3])
        self.assertEqual(lay.cols, [
            {'col_id': 0, 'x_range': [300, 322], 'block_count': 2, 'aspect_median': 4.0},
            {'col_id': 1, 'x_range': [200, 240], 'block_count': 1, 'aspect_median': 5.0},
            {'col_id': 2, 'x_range': [100, 125], 'block_count': 1, 'aspect_median': 4.0}])
        self.assertEqual([b.reading_order for b in blocks], list(range(1, len(blocks) + 1)))
        self.assertEqual(lay.block_order, [b.block_ref or b.line_id for b in blocks])

    def test_horizontal_table_page_does_not_run_pairing(self):
        image = ROOT / 'data/samples/synthetic/pages/SYN-2026-001__p0009.png'
        if not image.is_file():
            self.skipTest('horizontal table page unavailable')
        from ocr import frame, pipeline, recognize
        cfg = replace(pipeline.CONFIG, ocr=replace(pipeline.CONFIG.ocr,
            det_backend='ndlocr_deimv2', deim_jiazhu_pair=True, col_seg_jiazhu=True,
            vlm_review_enabled=False))
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, 'CONFIG', cfg), \
             patch.object(recognize, 'CONFIG', cfg), patch.object(frame, 'CONFIG', cfg), \
             patch.object(pipeline, '_write_review_queue', return_value=str(Path(tmp) / 'review.json')), \
             patch.object(pipeline.correct, 'write_trace', return_value=str(Path(tmp) / 'trace.json')), \
             patch.object(pair, 'apply_deim_jiazhu_pair') as apply:
            result = pipeline.run_ocr(str(image))
        apply.assert_not_called()
        self.assertFalse(any('DEIMv2 同栏夹注合栏重组' in n or 'ndlocr-lite:' in n for n in result.notes), result.notes)
        self.assertGreaterEqual(len(result.tables), 1)


class RealPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        missing = [p for p in [IMAGE, *WEIGHTS] if not p.is_file()]
        if missing:
            raise unittest.SkipTest('Missing diagnostic image or model weights: ' + ', '.join(map(str, missing)))
        from ocr import frame, pipeline, recognize
        cfg = replace(pipeline.CONFIG, ocr=replace(
            pipeline.CONFIG.ocr, vlm_review_enabled=False, det_backend='ndlocr_deimv2',
            deim_jiazhu_pair=True, col_seg_jiazhu=True))
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, 'CONFIG', cfg), \
             patch.object(recognize, 'CONFIG', cfg), \
             patch.object(frame, 'CONFIG', cfg), \
             patch.object(pipeline, '_write_review_queue', return_value=str(Path(tmp) / 'review.json')), \
             patch.object(pipeline.correct, 'write_trace', return_value=str(Path(tmp) / 'trace.json')):
            cls.result = pipeline.run_ocr(str(IMAGE))

    def column(self, x1, x2):
        matches = [b for b in self.result.blocks if b.segments and abs(b.bbox[0] - x1) <= 35 and abs(b.bbox[2] - x2) <= 35]
        self.assertEqual(len(matches), 1, [(b.bbox, b.text) for b in matches])
        return matches[0]

    def test_pipeline_order_and_normalization(self):
        r = self.result
        self.assertFalse(r.is_demo)
        self.assertTrue(any('DEIMv2 同栏夹注合栏重组：候选 3 组，采纳 3 组' in n for n in r.notes))
        self.assertEqual([b.reading_order for b in r.blocks], list(range(1, len(r.blocks) + 1)))
        self.assertEqual(r.layout.block_order, [b.block_ref for b in r.blocks])
        for b in (self.column(2520, 2690), self.column(2265, 2425), self.column(2395, 2550)):
            for s in b.segments:
                self.assertTrue(s.get('text_norm'))


    def test_layout_cols_synced_after_pair_merge(self):
        blocks, lay = self.result.blocks, self.result.layout
        self.assertTrue(all(c['block_count'] > 0 for c in lay.cols))
        self.assertEqual([c['col_id'] for c in lay.cols], list(range(len(lay.cols))))
        for col in lay.cols:
            members = [b for b in blocks if b.col_id == col['col_id']]
            self.assertEqual(col['block_count'], len(members))
            self.assertEqual(col['x_range'], [min(b.bbox[0] for b in members), max(b.bbox[2] for b in members)])
        self.assertEqual({b.col_id for b in blocks if b.col_id >= 0}, set(range(len(lay.cols))))
        merged = self.column(2520, 2690)
        members = [b for b in blocks if b.col_id == merged.col_id]
        x1 = lay.cols[merged.col_id]['x_range'][0]
        self.assertEqual(x1, min(b.bbox[0] for b in members))
        self.assertLessEqual(x1, 2545)

    def test_head_large(self):
        b = self.column(2520, 2690)
        self.assertEqual(b.segments[0]['seg_type'], 'large')
        self.assertIn('辰砂', b.segments[0]['text'])
        self.assertNotIn('辰少', b.text)
        self.assertNotIn('底布', b.text)
        small = [s for s in b.segments if s['seg_type'] in ('dual_right', 'dual_left')]
        self.assertEqual({s['seg_type'] for s in small}, {'dual_right', 'dual_left'})
        self.assertTrue(all(s['text'] for s in small))
        self.assertTrue(any(t in ''.join(s['text'] for s in small) for t in ('镜面', '白', '连翘', '砂罐', '麻黃', '麻黄')))

    def test_interleaved_large(self):
        seg = self.column(2265, 2425).segments
        types = [s['seg_type'] for s in seg]
        self.assertEqual(types, ['dual_right', 'dual_left', 'large', 'dual_right', 'dual_left', 'large', 'dual_right', 'dual_left'])
        self.assertIn('蟬', seg[2]['text'])
        self.assertIn('紫草', seg[5]['text'])

    def test_tail_large(self):
        seg = self.column(2395, 2550).segments
        self.assertEqual([s['seg_type'] for s in seg], ['dual_right', 'dual_left', 'large'])
        self.assertIn('桑柴', seg[0]['text'])
        self.assertTrue(any(t in seg[1]['text'] for t in ('藥汁', '药汁')))
        self.assertTrue(any(t in seg[2]['text'] for t in ('麻黄', '麻黃')))

    def test_normal_columns_remain_separate(self):
        blocks = self.result.blocks
        anchors = ['當歸川芋芍藥地黄', '生姜', '葛根解毒湯', '共研细末', '二岁者', '調元湯', '痘疹心法']
        found = []
        for anchor in anchors:
            matches = [b for b in blocks if anchor in b.text]
            self.assertEqual(len(matches), 1, anchor)
            found.append(matches[0])
        self.assertEqual(len({id(b) for b in found}), len(found))
        left = [b for b in blocks if b.kind == 'paragraph' and b.bbox[2] < 2265 and not b.segments]
        self.assertGreaterEqual(len(left), 9)


if __name__ == '__main__':
    unittest.main()
