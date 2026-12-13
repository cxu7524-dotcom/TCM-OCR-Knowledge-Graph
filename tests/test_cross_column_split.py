import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from app.schemas import Block
from ocr.cross_column_split import split_cross_column_blocks, _grid_cut


def block(name, box, text='人參', conf=.95):
    return Block(page_id='p', line_id=name, bbox=list(box), text=text, conf=conf)


class CrossColumnTests(unittest.TestCase):
    def setUp(self):
        self.im = np.full((400, 400, 3), 255, np.uint8)
        self.blocks = [block('ul',(100,30,140,110)), block('ur',(170,30,210,110)),
                       block('wide',(90,130,250,200),'錢各錢各',.9368),
                       block('weak',(176,198,194,220),'11',.6),
                       block('dl',(100,245,140,325)), block('dr',(170,245,210,325))]
        for x in (110, 180):
            cv2.rectangle(self.im,(x,140),(x+18,180),(0,0,0),-1)
            cv2.rectangle(self.im,(x,211),(x+18,218),(0,0,0),-1)
        cv2.line(self.im,(155,35),(154,119),(0,0,0),2)
        cv2.line(self.im,(153,207),(152,320),(0,0,0),2)

    def split(self, fn=lambda _: ('錢各',.9)):
        with patch('ocr.cross_column_split.frame.detect_body_frames',return_value=[]):
            return split_cross_column_blocks(self.im,self.blocks,rec_fn=fn)

    def test_supported_split_and_absorption(self):
        out,audit=self.split()
        ids=[b.line_id for b in out]
        self.assertLess(ids.index('wide_R'),ids.index('wide_L'))
        self.assertNotIn('weak',ids)
        self.assertGreater(next(b for b in out if b.line_id=='wide_L').bbox[3],200)
        self.assertTrue(audit[0]['adopted'])
        self.assertEqual(audit[0]['absorbed_line_ids'],['weak'])

    def test_no_line_no_split(self):
        self.im[:,149:160]=255
        out,audit=self.split()
        self.assertEqual(out,self.blocks)
        self.assertEqual(audit[0]['skip_reason'],'no_reliable_continuation_line')

    def test_no_dual_column_support(self):
        self.blocks=[self.blocks[0],self.blocks[2],self.blocks[4],block('extra',(100,330,140,395))]
        out,audit=self.split()
        self.assertEqual(out,self.blocks)
        self.assertEqual(audit[0]['skip_reason'],'no_dual_column_support')

    def test_noise_rolls_back(self):
        out,audit=self.split(lambda _: ('11',.99))
        self.assertEqual(out,self.blocks)
        self.assertFalse(audit[0]['adopted'])
        self.assertIn('reject_reason',audit[0])

    def test_grid_band_with_ruling_and_protection(self):
        image = np.full((500, 420, 3), 255, np.uint8)
        blocks = []
        for i, x in enumerate((80, 160, 240)):
            blocks.extend([block('up'+str(i), (x, 10, x+40, 80)),
                           block('down'+str(i), (x, 400, x+40, 480))])
            for y in (115, 195, 275):
                cv2.rectangle(image, (x+5, y), (x+34, y+45), (0, 0, 0), -1)
        for i, y in enumerate((100, 180, 260)):
            blocks.append(block('strip'+str(i), (60, y, 300, y+70), '人參', .7))
        for x in (140, 220):
            cv2.line(image, (x, 90), (x, 350), (0, 0, 0), 2)
        with patch('ocr.cross_column_split.frame.detect_body_frames', return_value=[]):
            out, audit = split_cross_column_blocks(image, blocks, rec_fn=lambda _: ('人參甘草', .9))
        self.assertTrue(any(a.get('skip_reason') == 'no_dual_column_support' for a in audit))
        adopted = [a for a in audit if a.get('mode') == 'grid_band_reconstruct' and a['adopted']]
        self.assertEqual(len(adopted), 1, audit)
        self.assertEqual(len(adopted[0]['child_boxes']), 3)
        self.assertEqual(set(adopted[0]['absorbed_line_ids']), {'strip1', 'strip2'})
        self.assertFalse(any(b.line_id.startswith('strip') and '_G' not in b.line_id for b in out))
        self.assertTrue(all(b in out for b in blocks[:6]))
        self.assertTrue(all(100 <= box[1] < box[3] <= 330 for box in adopted[0]['child_boxes']))

    def test_grid_valleys_require_height_consistency(self):
        binary = np.full((180, 100), 255, np.uint8)
        for y in range(3):
            binary[y*60:(y+1)*60, 49:52] = 0
        cut, reason = _grid_cut(np.zeros_like(binary), binary, 50, 0, 180, 60)
        self.assertEqual((cut, reason), (50, 'valley'))
        binary[:] = 255
        for y, x in enumerate((37, 50, 63)):
            binary[y*60:(y+1)*60, x:x+2] = 0
        cut, reason = _grid_cut(np.zeros_like(binary), binary, 50, 0, 180, 60)
        self.assertIsNone(cut)
        self.assertEqual(reason, 'inconsistent_valleys')

    def test_dense_page_pipeline(self):
        image = Path('data/uploads/P20261209194447-f31d43.png')
        model = Path('模型权重/PP-OCRv5_server_rec_official.onnx')
        if not image.exists() or not model.exists():
            self.skipTest('page image or model unavailable')
        from ocr import pipeline, recognize
        cfg = replace(pipeline.CONFIG, ocr=replace(pipeline.CONFIG.ocr, vlm_review_enabled=False, det_backend='rapidocr'))
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, 'CONFIG', cfg), \
             patch.object(recognize, 'CONFIG', cfg), \
             patch.object(pipeline, '_write_review_queue', return_value=str(Path(tmp)/'review.json')), \
             patch.object(pipeline.correct, 'write_trace', return_value=str(Path(tmp)/'trace.json')):
            result = pipeline.run_ocr(str(image), page_id='grid_page')
        self.assertFalse(result.is_demo, result.notes)
        with self.subTest('right dense columns'):
            right = [b for b in result.blocks if b.bbox[0] >= 2050]
            self.assertFalse(any('ybjieshou' in b.text.lower() or 'eastmoney' in b.text.lower() for b in right))
            self.assertLessEqual(sum(b.bbox[2]-b.bbox[0] >= 200 for b in right), 2)
            self.assertTrue(any('跨栏宽框切分' in n for n in result.notes), result.notes)
        with self.subTest('left edge column'):
            edge = ''.join(b.text for b in result.blocks if 1180 <= b.bbox[0] <= 1350)
            self.assertIn('生姜', edge)
            self.assertIn('去渣', edge)

    def test_dense_page_deimv2_no_cross_column_wide_boxes(self):
        image = Path('data/uploads/P20261209194447-f31d43.png')
        rec_model = Path('模型权重/PP-OCRv5_server_rec_official.onnx')
        det_model = Path('模型权重/deim-s-1024x1024-261124.onnx')
        if not all(path.exists() for path in (image, rec_model, det_model)):
            self.skipTest('page image or model unavailable')
        from ocr import pipeline, recognize
        cfg = replace(pipeline.CONFIG, ocr=replace(pipeline.CONFIG.ocr, vlm_review_enabled=False, det_backend='ndlocr_deimv2'))
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, 'CONFIG', cfg), \
             patch.object(recognize, 'CONFIG', cfg), \
             patch.object(pipeline, '_write_review_queue', return_value=str(Path(tmp)/'review.json')), \
             patch.object(pipeline.correct, 'write_trace', return_value=str(Path(tmp)/'trace.json')):
            result = pipeline.run_ocr(str(image), page_id='grid_page_deimv2')
        self.assertFalse(result.is_demo, result.notes)
        self.assertTrue(any('ndlocr-lite:' in n for n in result.notes), result.notes)
        right = [b for b in result.blocks if b.bbox[0] >= 2050 and b.kind != 'margin_note']
        self.assertFalse(any(b.bbox[2] - b.bbox[0] >= 150 for b in right))
        self.assertFalse(any('ybjieshou' in b.text.lower() or 'eastmoney' in b.text.lower() for b in result.blocks))
        edge = ''.join(b.text for b in result.blocks if 1180 <= b.bbox[0] <= 1350)
        self.assertIn('生姜', edge)
        self.assertIn('去渣', edge)

    def test_page18_pipeline(self):
        image=Path(r'D:\A中医药赛题\output\ocr_diag_v2\p0_table_guard\pages\page_018_painongneituosan.png')
        model=Path('模型权重/PP-OCRv5_server_rec_official.onnx')
        if not image.exists() or not model.exists():
            self.skipTest('frozen image or model unavailable')
        from ocr import pipeline, column_jiazhu, recognize
        captured = []
        original = column_jiazhu.apply_column_seg_jiazhu
        def capture(*args, **kwargs):
            blocks, traces = original(*args, **kwargs)
            captured.extend(traces)
            return blocks, traces
        cfg = replace(pipeline.CONFIG, ocr=replace(pipeline.CONFIG.ocr, vlm_review_enabled=False, det_backend='rapidocr'))
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline,'CONFIG',cfg), \
             patch.object(recognize, 'CONFIG', cfg), \
             patch.object(pipeline,'_write_review_queue',return_value=str(Path(tmp)/'review.json')), \
             patch.object(pipeline.correct,'write_trace',return_value=str(Path(tmp)/'trace.json')), \
             patch.object(column_jiazhu, 'apply_column_seg_jiazhu', side_effect=capture):
            result=pipeline.run_ocr(str(image),page_id='p18')
        self.assertFalse(result.is_demo, result.notes)
        self.assertTrue(any('跨栏宽框切分：1' in n for n in result.notes),result.notes)
        self.assertFalse(any(b.line_id=='R048' for b in result.blocks))
        texts='\n'.join(b.text for b in result.blocks)
        self.assertFalse(any(b.bbox[0] < 864 < b.bbox[2] and b.bbox[1] <= 1104 and b.bbox[3] >= 1022
                             for b in result.blocks))
        self.assertRegex(texts,r'人[參参][\s\S]*各二[錢钱][\s\S]*川芎')
        self.assertRegex(texts,r'茯苓[\s\S]*各一[錢钱][\s\S]*香附')
        for line_id, expected in [('R044', '人参各二錢川芎'), ('R043', '茯苓各一錢香附')]:
            self.assertEqual(next(b.text for b in result.blocks if b.line_id == line_id), expected)
            self.assertTrue(any(t.get('line_id') == line_id and t.get('after') == expected
                                and t.get('rule') == 'short_dual_embedded' for t in captured), captured)

if __name__ == '__main__':
    unittest.main()
