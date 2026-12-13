"""第三步离线排序及复核的隔离回归测试。"""
import io
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from app.schemas import Block, OCRResult
from ocr.local_suspect_ranker import _features, detect_empty_read_layout_candidates, LOCAL_SUSPECT_LABELS_ZH
from ocr.vlm_review import select_vlm_candidates
from tests.test_step2_vlm_review import Step2ReviewTests
from app import main, store
from ocr import pipeline


def block(line, text, box, conf=.95, order=0):
    return Block(page_id="P", line_id=line, block_ref="P:"+line, text=text,
                 bbox=box, conf=conf, reading_order=order, kind="paragraph")


def labels(blocks, image=None, **kwargs):
    rows = select_vlm_candidates(blocks, (300, 300), image=image, layout_cols=[], max_per_page=100, **kwargs)
    return {r['line_id']: set(r['trigger_reasons']) for r in rows}


class LocalRankingTests(unittest.TestCase):
    def test_dual_and_ordinary_characters(self):
        img = np.full((100, 80), 242, np.uint8)
        img[10:42, 12:23] = 45; img[10:42, 37:48] = 45
        dual = block('dual', '甘草一钱', [10, 10, 50, 50])
        self.assertIn('ultra_short_dual_column', labels([dual], img)['dual'])
        for char in '明林歸非':
            plain = block('plain', char, [10, 10, 50, 50])
            self.assertNotIn('ultra_short_dual_column', labels([plain], img).get('plain', set()))

    def test_gaps_and_show_through(self):
        img = np.full((200, 60), 242, np.uint8)
        img[10:30, 10:40] = 45; img[70:90, 10:40] = 45
        img[30:70, 10:40] = 195
        f = _features(img, [10, 10, 50, 90])
        self.assertEqual(f['height'], 40)
        self.assertFalse(f['dual'])
        larger = np.full((200,180),242,np.uint8)
        larger[10:130,10:30] = 45; larger[10:130,40:60] = 45
        larger[:,70:110] = img[:,10:50]
        refs = [block('a','天地玄黄宇宙',[10,10,30,130]), block('b','天地玄黄宇宙',[40,10,60,130])]
        target = block('gap','甘草黄芩',[70,10,110,90])
        self.assertNotIn('ink_height_ratio_high', labels(refs+[target],larger).get('gap',set()))
        self.assertNotIn('severe_ink_underread', labels([block('x', '甘草', [10,10,50,90])], img).get('x', set()))

    def test_ratio_rules_and_reference_shortage(self):
        img = np.full((300, 180), 255, np.uint8)
        img[10:130, 10:30] = 30; img[10:130, 40:60] = 30
        img[10:160, 70:90] = 30; img[10:70, 100:120] = 30; img[10:100, 130:150] = 30
        refs = [block('a','天地玄黄宇宙',[10,10,30,130]), block('b','天地玄黄宇宙',[40,10,60,130])]
        targets = [block('high','天地玄黄',[70,10,90,160]), block('low','天地玄黄宇宙',[100,10,120,70]), block('severe','天地',[130,10,150,100])]
        found = labels(refs+targets, img)
        self.assertIn('ink_height_ratio_high', found['high'])
        self.assertIn('ink_height_ratio_low', found['low'])
        self.assertIn('severe_ink_underread', found['severe'])
        self.assertNotIn('ink_height_ratio_high', labels([refs[0], targets[0]], img).get('high', set()))

    def test_top_and_circle(self):
        img = np.full((160, 100), 255, np.uint8)
        img[10:42, 10:42] = 20; img[18:34, 18:34] = 255
        img[10:13, 60:90] = 20
        a = block('yin','方',[10,10,50,50]); b = block('stroke','一',[60,10,100,50])
        found = labels([a,b], img)
        self.assertIn('top_inverted_or_circle', found['yin'])
        self.assertNotIn('top_inverted_or_circle', found.get('stroke', set()))
        c = block('circle','○方',[60,10,100,50])
        self.assertIn('top_inverted_or_circle', labels([c], img)['circle'])

    def test_fragment_border_and_empty_layout(self):
        img = np.full((300, 200), 255, np.uint8)
        img[:, 38:40] = 20; img[20:200, 100:120] = 20
        blocks = [block(str(i),'字',[40,20+i*40,60,40+i*40]) for i in range(3)]
        found = labels(blocks, img)
        self.assertIn('fragmented_column_slot', found['0'])
        self.assertIn('near_border_or_banxin', found['0'])
        empty = detect_empty_read_layout_candidates(img, blocks, [{'bbox':[95,20,125,200]}])
        self.assertEqual(len(empty), 1)
        self.assertFalse(empty[0]['has_writable_block'])
        rows = select_vlm_candidates(blocks, img.shape, image=img, layout_cols=[{'bbox':[95,20,125,200]}])
        self.assertTrue(any(not r.get('has_writable_block', True) for r in rows))

    def test_margin_columns_do_not_displace_formula_suspects(self):
        img = np.full((300, 300), 255, np.uint8)
        img[:, 30:32] = 20
        img[:, 268:270] = 20
        margins = [block('m1', '书耳', [3, 20, 13, 180], .5),
                   block('m2', '版心', [285, 20, 295, 180], .5)]
        formula = [block(f'f{i}', '甘草錢', [40 + i*27, 20, 60 + i*27, 150])
                   for i in range(8)]
        for b in margins + formula:
            x1, y1, x2, y2 = b.bbox
            img[y1:y2, x1:x2] = 20
        rows = select_vlm_candidates(margins + formula, img.shape, image=img,
                                     layout_cols=[], max_per_page=8)
        self.assertEqual({r['line_id'] for r in rows}, {b.line_id for b in formula})
        all_rows = select_vlm_candidates(margins + formula, img.shape, image=img,
                                         layout_cols=[], max_per_page=100)
        for row in all_rows:
            if row['line_id'].startswith('m'):
                self.assertLess(row['priority_score'], 50)
                self.assertTrue(set(row['trigger_reasons']).isdisjoint({
                    'formula_composition_zone', 'near_border_or_banxin',
                    'jiazhu_or_ocr_anomaly', 'top_inverted_or_circle',
                    'ultra_short_dual_column'}))
        recalled = select_vlm_candidates(margins + formula, img.shape, image=img,
                                         layout_cols=[], max_per_page=8,
                                         extra_line_ids={'m1'})
        self.assertIn('m1', {r['line_id'] for r in recalled})

    def test_inside_frame_near_border_remains_a_candidate(self):
        img = np.full((300, 300), 255, np.uint8)
        img[:, 30:32] = 20
        img[20:180, 32:52] = 20
        inner = block('inner', '普通正文', [32, 20, 52, 180])
        self.assertIn('near_border_or_banxin', labels([inner], img)['inner'])

    def test_text_anomalies(self):
        cases = [('甘草钱','dose_unit_missing_numeral'), ('甘草各','dose_shared_missing_value'),
                 ('甘草一雨','dose_similar_wrong_unit'), ('甘草入分','dose_rufen_corruption'),
                 ('甘草奇字黄芩','unknown_between_herbs'), ('甘草去','truncated_processing_term'),
                 ('?','isolated_radical_or_noise')]
        for text, reason in cases:
            with self.subTest(text=text):
                self.assertIn(reason, labels([block('x',text,[10,10,50,100],.6)])['x'])

    def test_track_compatibility_and_confirmed(self):
        for kind, conf, expected in [('dual_right',.91,True),('dual_right',.92,False),('single_track',.85,True),('single_track',.86,False)]:
            b = block('x','普通文字',[10,10,50,100],conf); b.segments = [{'seg_type':kind}]
            self.assertEqual('jiazhu_or_ocr_anomaly' in labels([b]).get('x',set()), expected)
        a=block('a','普通文字',[10,10,50,100],.4,2)
        b=block('b','普通文字',[60,10,100,100],.4,1)
        rows=select_vlm_candidates([a,b],(300,300))
        self.assertEqual([r['line_id'] for r in rows], ['b','a'])
        self.assertNotIn('a', labels([a,b], confirmed_block_refs={a.block_ref}))
        self.assertIn('a', labels([a], extra_suspects=[{'line_id':'a','kind':'omission'}]) )

    def test_zone_weight_and_prose_downweight(self):
        from extract import formula_segments
        a = block('a', '甘草各', [10,10,50,100])
        b = block('b', '甘草各', [60,10,100,100])
        stub = {'candidates': [{'composition': {'block_ref': a.block_ref}}], 'continuation_hints': []}
        name = 'extract_formula_segments' if hasattr(formula_segments, 'extract_formula_segments') else 'extract_formula_candidates'
        with patch.object(formula_segments, name, return_value=stub):
            rows = select_vlm_candidates([a,b], (300,300), max_per_page=10)
        scored = {r['line_id']: r for r in rows}
        self.assertIn('formula_composition_zone', scored['a']['trigger_reasons'])
        self.assertEqual(scored['a']['priority_score'], 1.5*scored['b']['priority_score'])
        prose = block('p', '序普通文字', [10,10,50,100], .4)
        regular = block('r', '普通普通文字', [60,10,100,100], .4)
        scored = {r['line_id']: r['priority_score'] for r in select_vlm_candidates([prose,regular],(300,300))}
        self.assertEqual(scored['p'], scored['r']*.5)

    def test_anomaly_sources_and_title(self):
        narrow = block('n','普通文字',[10,10,20,90],.8)
        wide = block('w','普通文字',[30,10,70,90],.99)
        self.assertIn('jiazhu_or_ocr_anomaly', labels([narrow,wide])['n'])
        evidence = [{'line_id':'w','status':'conflict'}]
        self.assertIn('jiazhu_or_ocr_anomaly', labels([wide],dual_track_evidence=evidence)['w'])
        title = block('t','补气汤',[10,10,50,100],.6)
        self.assertIn('truncated_formula_title', labels([title])['t'])
        typo = block('s','普通文字',[10,10,50,100])
        self.assertIn('llm_suspect_ocr', labels([typo],extra_suspects=[{'line_id':'s','kind':'typo'}])['s'])

    def test_frontend_labels_and_latency(self):
        source = (Path(__file__).resolve().parents[1]/'app/web/workbench.js').read_text(encoding='utf-8')
        for tag in LOCAL_SUSPECT_LABELS_ZH:
            self.assertIn(tag, source)
        img = np.full((600,40),255,np.uint8); img[30:500,8:30]=45
        started=time.perf_counter()
        for _ in range(30): _features(img,[0,0,40,600])
        elapsed=(time.perf_counter()-started)*1000/30
        print(f'单列局部投影平均 {elapsed:.3f} ms')
        self.assertLess(elapsed,15)


class EmptyReadApiTests(unittest.TestCase):
    setUp = Step2ReviewTests.setUp
    post = Step2ReviewTests.post
    api = Step2ReviewTests.api
    upload = Step2ReviewTests.upload
    decision = Step2ReviewTests.decision
    env = Step2ReviewTests.env

    def test_suspects_require_matching_content_version(self):
        pid = self.upload(['普通文字'])
        real_get = store.get_page
        seen = []
        current = {'matching': True}
        def snapshot(page_id):
            result = real_get(page_id)
            if page_id == pid and result:
                result['extraction'] = {'ocr_suspects': [{'line_id':'R0','kind':'omission'}, {'line_id':'R0','kind':'typo'}]}
                version = result['content_version']
                result['extracted_content_version'] = version if current['matching'] else version + 1
            return result
        def review(page, path, **kwargs):
            seen.append(kwargs.get('extra_suspects'))
            page.vlm_review_status = 'completed'
            page.vlm_review_audit = []
            return page
        with patch.object(store, 'get_page', side_effect=snapshot), patch.object(main, 'review_ocr_with_vlm', side_effect=review), patch.object(main, 'vlm_connection_status', return_value={'configured':True}):
            self.assertEqual(self.api('POST', f'/api/pages/{pid}/vlm-review')[0], 200)
            current['matching'] = False
            self.assertEqual(self.api('POST', f'/api/pages/{pid}/vlm-review')[0], 200)
        self.assertEqual({item['kind'] for item in seen[0]}, {'omission', 'typo'})
        self.assertIsNone(seen[1])

    def test_empty_read_api_flow(self):
        image = Image.new('RGB',(240,160),'white')
        pixels = np.asarray(image).copy(); pixels[20:145,110:125] = 30
        raw=io.BytesIO(); Image.fromarray(pixels).save(raw,format='PNG')
        def ocr(path,page_id):
            return OCRResult(page_id=page_id,image_path=path,blocks=[Block(page_id=page_id,line_id='R1',text='正文',bbox=[20,20,40,140],conf=.99,kind='paragraph')],model_loaded=True,is_demo=False)
        with patch.object(main,'run_ocr',side_effect=ocr):
            status, result = self.post(self.path, {}, raw.getvalue())
        self.assertEqual(status,200); pid=result['page_id']
        original=pipeline.review_ocr_with_vlm
        def fixed(page,path,**kwargs):
            return original(page,path,layout_cols=[{'bbox':[105,20,130,145]}],transport=lambda payload: {},**kwargs)
        before=main.get_ocr(pid)['page']['blocks']
        with patch.dict('os.environ',self.env), patch.object(main,'review_ocr_with_vlm',side_effect=fixed):
            status,result=self.api('POST',f'/api/pages/{pid}/vlm-review')
        self.assertEqual(status,200)
        status, listing=self.api('GET',f'/api/pages/{pid}/vlm-review/items')
        item=next(x for x in listing['items'] if not x['has_writable_block'])
        status,data=self.api('GET',f"/api/pages/{pid}/vlm-review/items/{item['review_id']}/crop",raw=True)
        self.assertEqual(status,200); self.assertEqual(Image.open(io.BytesIO(data)).format,'PNG')
        for action in ('accept','revert'):
            status,_=self.decision(pid,item,action)
            self.assertGreaterEqual(status,400)
        self.assertEqual(main.get_ocr(pid)['page']['blocks'],before)
