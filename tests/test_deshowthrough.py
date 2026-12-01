import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from app.config import CONFIG
from app.schemas import Block, source_hash_of
from ocr.deshowthrough import (CharInkStats, ShowthroughDetection, adaptive_feather_params,
    apply_deshowthrough, deshowthrough_column_block, detect_showthrough_chars,
    estimate_local_paper, might_have_showthrough, suppress_showthrough)
from ocr.recognize import CharCTC, CropCTCResult


def synthetic():
    image = np.full((160, 40), 235, np.uint8)
    for y in (20, 55, 125):
        cv2.line(image, (10, y), (29, y), 40, 3, cv2.LINE_AA)
        cv2.line(image, (20, y-7), (20, y+7), 40, 3, cv2.LINE_AA)
    cv2.line(image, (10, 90), (29, 90), 205, 3, cv2.LINE_AA)
    cv2.line(image, (20, 83), (20, 97), 205, 3, cv2.LINE_AA)
    return image


def ctc():
    positions = [20, 55, 90, 125]
    return CropCTCResult(chars=[CharCTC(c, .9, y, 160, 160, y/160, (positions[i+1] if i < 3 else 160)/160)
                                for i, (c, y) in enumerate(zip('天地玄黃', positions))])


def detection():
    stats = [CharInkStats(i, c, i*20, i*20+15, 20 if i == 2 else 150, 80 if i == 2 else 500, 0 if i == 2 else .2)
             for i, c in enumerate('天地玄黃宇宙')]
    return ShowthroughDetection(True, 4, 36, 150, 500, stats, [2], ['玄'], [20], ctc())


class TestPaper(unittest.TestCase):
    def test_deshowthrough_default_and_summary(self):
        self.assertIs(CONFIG.ocr.deshowthrough, True)
        self.assertIs(CONFIG.summary()["ocr_deshowthrough"], True)

    def test_feather(self):
        narrow, wide = adaptive_feather_params(18), adaptive_feather_params(52)
        self.assertLess(narrow[0], wide[0])
        self.assertLess(narrow[1], wide[1])
        self.assertLess(narrow[2], wide[2])
        self.assertTrue(all(adaptive_feather_params(w)[1] % 2 for w in range(1, 70)))

    def test_suppression_gray_and_bgr(self):
        gray = synthetic()
        for image in (gray, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)):
            with self.subTest(shape=image.shape):
                out = suppress_showthrough(image)
                self.assertEqual(out.dtype, np.uint8)
                self.assertTrue(out.flags.c_contiguous)
                original = image if image.ndim == 2 else image[:, :, 0]
                result = out if out.ndim == 2 else out[:, :, 0]
                self.assertEqual(result[20, 20], original[20, 20])
                self.assertTrue(np.any((result[12:28] > 40) & (result[12:28] < 230)))
                self.assertGreater(result[90, 20], 225)
                self.assertLess(abs(int(result[90, 20])-int(result[90, 5])), 5)
        empty = np.empty((0, 20), np.uint8)
        self.assertEqual(suppress_showthrough(empty).shape, empty.shape)
        pale = np.full((60, 20), 230, np.uint8)
        np.testing.assert_array_equal(suppress_showthrough(pale), pale)

    def test_connected_moderate_tip_is_preserved(self):
        img = np.full((100, 40), 235, np.uint8)
        img[25:45, 18:22] = 40
        img[45:51, 18:22] = 175
        img[70:76, 18:22] = 205
        out = suppress_showthrough(img)
        np.testing.assert_array_equal(out[45:51, 18:22], img[45:51, 18:22])
        self.assertGreater(out[73, 20], 225)

    def test_gradient(self):
        y, x = np.mgrid[:160, :40]
        paper = (190 + .45*x + .12*y).astype(np.uint8)
        img = paper.copy()
        cv2.line(img, (12, 45), (28, 45), 30, 3, cv2.LINE_AA)
        cv2.line(img, (12, 105), (28, 105), 175, 3, cv2.LINE_AA)
        for a in (img, cv2.merge([img, img, img])):
            field = estimate_local_paper(a)
            self.assertEqual(field.dtype, np.float32)
            plane = field if field.ndim == 2 else field[:, :, 0]
            self.assertGreater(plane[130, 30], plane[20, 5] + 15)
            self.assertLess(np.max(np.abs(np.diff(plane, axis=0))), 2)
            out = suppress_showthrough(a)
            plane = out if out.ndim == 2 else out[:, :, 0]
            self.assertGreater(plane[130, 30], plane[20, 5] + 15)
            self.assertLess(abs(int(plane[105, 20])-int(paper[105, 20])), 8)


class TestDetection(unittest.TestCase):
    def test_prescreen_clean_and_pale_without_ocr(self):
        rec, ctc_fn = Mock(), Mock()
        for color in (40, 205):
            img = np.full((160, 40), 235, np.uint8)
            for y in (20, 55, 90, 125):
                cv2.line(img, (10, y), (29, y), color, 3, cv2.LINE_AA)
                cv2.line(img, (20, y-7), (20, y+7), color, 3, cv2.LINE_AA)
            self.assertFalse(might_have_showthrough(img))
            self.assertEqual(deshowthrough_column_block(img, Block(kind='paragraph', bbox=[0, 0, 40, 160]), rec_fn=rec, ctc_rec_fn=ctc_fn), (None, None))
        rec.assert_not_called()
        ctc_fn.assert_not_called()
        self.assertTrue(might_have_showthrough(synthetic()))

    def test_spike_windows_and_border(self):
        img = synthetic()
        img[:, 1:3] = 20
        img[:, 37:39] = 20
        result = detect_showthrough_chars(img, ctc_res=ctc())
        self.assertTrue(result.trigger)
        self.assertEqual(result.weak_indices, [2])
        self.assertEqual(result.weak_chars, ['玄'])
        self.assertAlmostEqual(result.char_stats[0].prob, .9)
        self.assertGreater(result.inner_x1, 2)
        self.assertLess(result.inner_x2, 37)
        self.assertLess(result.char_stats[2].y_end, result.char_stats[3].y_start)
        fn = Mock(return_value=ctc())
        detect_showthrough_chars(img, ctc_rec_fn=fn)
        self.assertTrue(fn.call_args.args[0].flags.c_contiguous)
        self.assertEqual(fn.call_args.kwargs['min_conf'], 0.0)

    def test_prior_skips_page(self):
        blocks = [Block(kind='paragraph', bbox=[0, 0, 40, 160], text='天地', conf=.4) for _ in range(6)]
        with patch('ocr.deshowthrough.deshowthrough_column_block') as fn:
            result, traces = apply_deshowthrough(synthetic(), blocks)
        self.assertIs(result, blocks)
        self.assertEqual(traces, [])
        fn.assert_not_called()


class TestAcceptance(unittest.TestCase):
    def setUp(self):
        self.image = synthetic()
        self.block = Block(kind='paragraph', bbox=[0, 0, 40, 160], text='天地玄黃宇宙', quote='天地玄黃宇宙', conf=.8, page_id='p', line_id='l')
        self.det = detection()
        self.patcher = patch('ocr.deshowthrough.detect_showthrough_chars', return_value=self.det)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def run_case(self, text, conf):
        return deshowthrough_column_block(self.image, self.block, rec_fn=lambda _: (text, conf), skip_prescreen=True)[0]

    def test_recognition_uses_inner_crop(self):
        rec = Mock(return_value=('天地黃宇宙', .9))
        deshowthrough_column_block(self.image, self.block, rec_fn=rec, skip_prescreen=True)
        rotated = rec.call_args.args[0]
        self.assertEqual(rotated.shape[0], self.det.inner_x2 - self.det.inner_x1)
        self.assertTrue(rotated.flags.c_contiguous)

    def test_low_probability_non_weak_character_can_be_corrected(self):
        self.det.char_stats[4].prob = .30
        result = self.run_case('天地黃洪宙', .9)
        self.assertIsNotNone(result)
        self.assertEqual(result['text'], '天地黃洪宙')

    def test_spurious_whitespace_is_removed(self):
        result = self.run_case('天 地 黃　宇宙', .9)
        self.assertIsNotNone(result)
        self.assertEqual(result['text'], '天地黃宇宙')

    def test_rejections(self):
        for text, conf in [('天地黃', .9), ('天玄黃宇宙', .9), ('天地黃宇宙', .78),
                           ('天地甲黃宇宙', .82), ('天地玄黃宇甲', .9),
                           ('天地黃宇宙かな', .9), ('天地黃宇宙ABC', .9)]:
            with self.subTest(text=text, conf=conf):
                self.assertIsNone(self.run_case(text, conf))

    def test_replacement_requires_improved_confidence(self):
        self.assertIsNone(self.run_case('天地甲黃宇宙', .829))
        self.assertIsNotNone(self.run_case('天地甲黃宇宙', .83))

    def test_accept_and_update(self):
        with patch('ocr.deshowthrough.might_have_showthrough', return_value=True):
            blocks, traces = apply_deshowthrough(self.image, [self.block], rec_fn=lambda _: ('天地黃宇宙', .81))
        self.assertEqual(blocks[0].text, '天地黃宇宙')
        self.assertEqual(blocks[0].quote, blocks[0].text)
        self.assertEqual(blocks[0].conf, .81)
        self.assertEqual(blocks[0].source_hash, source_hash_of('p', 'l', self.block.bbox, self.block.text))
        self.assertEqual(set(traces[0]), {'line_id', 'before', 'after', 'old_conf', 'new_conf', 'weak_chars', 'ref_depth', 'weak_depths'})
        self.assertEqual(traces[0]['weak_chars'], ['玄'])


class TestIntegration(unittest.TestCase):
    def pipeline_case(self, enabled, suppress):
        from app.config import CONFIG
        from app.schemas import LayoutResult
        from ocr import pipeline
        from ocr.recognize import RecognizeResult
        cfg = replace(CONFIG, ocr=replace(CONFIG.ocr, deshowthrough=enabled,
                      col_seg_jiazhu=True, merge_jiazhu=False,
                      correct_enabled=True, normalize_enabled=True))
        blocks = [Block(line_id='a', text='原文'), Block(line_id='b', text='正文')]
        rec = RecognizeResult(blocks=blocks, width=40, height=160, is_demo=False)
        events = []
        def column(image, candidate, **kwargs):
            events.append(('column', candidate[0].text, kwargs))
            return candidate, []
        def correct(bs):
            events.append(('correct', [b.text for b in bs]))
            return bs, []
        def normalize(bs):
            events.append(('normalize', [b.text for b in bs]))
            return bs
        def run_suppress(image, candidate):
            events.append(('suppress',))
            return suppress(image, candidate)
        with patch.object(pipeline, 'CONFIG', cfg), patch.object(pipeline, '_recognize_page', return_value=rec), \
             patch.object(pipeline, '_postprocess', return_value=(blocks, LayoutResult(), [])), \
             patch.object(pipeline, '_attach_dual_track', return_value={}), \
             patch('ocr.vertical.imread_unicode', return_value=synthetic()), \
             patch('ocr.deshowthrough.apply_deshowthrough', side_effect=run_suppress) as apply, \
             patch('ocr.column_jiazhu.apply_column_seg_jiazhu', side_effect=column), \
             patch.object(pipeline.correct, 'correct_blocks', side_effect=correct), \
             patch.object(pipeline.normalize, 'normalize_blocks', side_effect=normalize):
            result = pipeline.run_ocr('image.png', 'p')
        return result, events, apply

    def test_pipeline_toggle_and_order(self):
        def update(image, blocks):
            blocks[0].text = '新文'
            return blocks, [{'line_id': 'a'}]
        result, events, apply = self.pipeline_case(False, update)
        apply.assert_not_called()
        self.assertEqual(events, [('column', '原文', {'scale': 2.0, 'thin_mode': 'none'})])
        result, events, apply = self.pipeline_case(True, update)
        apply.assert_called_once()
        self.assertEqual([e[0] for e in events], ['suppress', 'correct', 'normalize', 'column'])
        self.assertEqual(events[1:3], [('correct', ['新文']), ('normalize', ['新文'])])
        self.assertEqual(events[-1][1], '新文')
        self.assertTrue(events[-1][2]['deshowthrough'])
        self.assertEqual(events[-1][2]['deshowthrough_line_ids'], {'a'})
        self.assertIn('透墨软抑制：1 块', result.notes)

    def test_pipeline_exception_isolation(self):
        def fail(image, blocks):
            blocks[0].text = '损坏'
            raise RuntimeError('failure')
        result, events, _ = self.pipeline_case(True, fail)
        self.assertEqual(result.blocks[0].text, '原文')
        self.assertFalse(result.is_demo)
        self.assertIn('透墨软抑制：异常已隔离（RuntimeError）', result.notes)
        self.assertEqual(events[-1][0:2], ('column', '原文'))
        self.assertEqual(events[-1][2]['deshowthrough_line_ids'], set())

    def test_track_suppression_at_native_scale(self):
        from ocr.column_jiazhu import prepare_track_crop
        image = synthetic()
        for small in (False, True):
            with self.subTest(small=small):
                with patch('ocr.deshowthrough.suppress_showthrough', wraps=suppress_showthrough) as suppress:
                    actual = prepare_track_crop(image, is_small=small, thin_mode='none', deshowthrough=True)
                suppress.assert_called_once()
                self.assertEqual(suppress.call_args.args[0].shape, image.shape)
                self.assertEqual(suppress.call_args.kwargs['region_width'], image.shape[1])
                clean = suppress_showthrough(image, region_width=image.shape[1])
                self.assertEqual(clean[20, 20], image[20, 20])
                self.assertTrue(np.any((clean[12:28] > 40) & (clean[12:28] < 230)))
                self.assertGreater(clean[90, 20], 225)
                np.testing.assert_array_equal(actual, prepare_track_crop(clean, is_small=small, thin_mode='none'))
                with patch('ocr.deshowthrough.suppress_showthrough') as unused:
                    default = prepare_track_crop(image, is_small=small, thin_mode='none')
                    explicit = prepare_track_crop(image, is_small=small, thin_mode='none', deshowthrough=False)
                unused.assert_not_called()
                np.testing.assert_array_equal(default, explicit)

    def test_reassembly_confirmation_and_ctc_reuse(self):
        from ocr.column_jiazhu import reassemble_column_block
        from ocr.column_segments import ColumnSegment, ColumnSegmentAnalysis
        image = synthetic()
        block = Block(kind='paragraph', line_id='a', bbox=[0, 0, 40, 160], text='天地', conf=.6)
        segs = [ColumnSegment('large', 0, 35, 2, 38),
                ColumnSegment('single_track', 40, 75, 20, 36, alignment='right'),
                ColumnSegment('dual_track', 85, 140, 2, 38, (22, 85, 38, 140), (2, 85, 18, 140), 20)]
        analysis = ColumnSegmentAnalysis(40, 160, 2, 38, 40, segs)
        for confirmed, prescreen, trigger, cursive, expected in [
                (True, False, False, False, True), (False, True, True, False, True),
                (False, False, True, False, False), (False, True, False, False, False),
                (True, True, True, True, False)]:
            with self.subTest(confirmed=confirmed, prescreen=prescreen, trigger=trigger, cursive=cursive):
                ctc_result = ctc()
                ctc_fn = Mock(return_value=ctc_result)
                rec_fn = Mock(return_value=('二錢', .9))
                with patch('ocr.deshowthrough.might_have_showthrough', return_value=prescreen) as pre, \
                     patch('ocr.deshowthrough.detect_showthrough_chars', return_value=SimpleNamespace(trigger=trigger)) as detect, \
                     patch('ocr.deshowthrough.suppress_showthrough', wraps=suppress_showthrough) as suppress:
                    reassemble_column_block(image, block, rec_fn=rec_fn, ctc_rec_fn=ctc_fn,
                        seg_fn=Mock(return_value=analysis), deshowthrough=True,
                        deshowthrough_confirmed=confirmed, cursive_strict=cursive)
                self.assertEqual(ctc_fn.call_count, 1)
                self.assertEqual(bool(suppress.call_count), expected)
                if expected:
                    self.assertEqual(suppress.call_count, rec_fn.call_count)
                    self.assertGreaterEqual(suppress.call_count, 4)
                if not confirmed and not cursive and prescreen:
                    self.assertIs(detect.call_args.kwargs['ctc_res'], ctc_result)
                else:
                    detect.assert_not_called()
                if confirmed or cursive:
                    pre.assert_not_called()

    def test_page_prior_forwards_only_eligible_columns(self):
        from ocr.column_jiazhu import apply_column_seg_jiazhu
        image = synthetic()
        blocks = [Block(kind='paragraph', line_id=str(i), bbox=[0, 0, 40, 160], text='二錢', conf=.8) for i in range(2)]
        with patch('ocr.column_jiazhu.reassemble_column_block', return_value=(None, None)) as run:
            apply_column_seg_jiazhu(image, blocks, deshowthrough=True, deshowthrough_line_ids={'0'})
        self.assertEqual([c.kwargs['deshowthrough_confirmed'] for c in run.call_args_list], [True, False])
        self.assertTrue(all(c.kwargs['deshowthrough'] for c in run.call_args_list))
        blocks = [Block(kind='paragraph', line_id=str(i), bbox=[0, 0, 40, 160], text='天地', conf=.55) for i in range(6)]
        blocks[0].text = '二錢'
        with patch('ocr.column_jiazhu.reassemble_column_block', return_value=(None, None)) as run, \
             patch('ocr.deshowthrough.suppress_showthrough') as suppress:
            apply_column_seg_jiazhu(image, blocks, deshowthrough=True, deshowthrough_line_ids={'0'})
        self.assertEqual(run.call_count, 6)
        self.assertTrue(all(c.kwargs['cursive_strict'] and 'deshowthrough' not in c.kwargs for c in run.call_args_list))
        suppress.assert_not_called()


if __name__ == '__main__':
    unittest.main()
