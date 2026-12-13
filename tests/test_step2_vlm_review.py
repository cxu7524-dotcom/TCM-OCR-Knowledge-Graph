"""第二步离线验收：复核状态与小字剂量保护。"""
import asyncio
import io
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
from PIL import Image
from app import main, store
from app.schemas import Block, OCRResult
from ocr import pipeline
from ocr.small_columns_attach import attach_small_columns
from extract.formula_card_adapter import derive_outputs_from_records
from extract.formula_card_extraction import compile_formula_cards
from tests.test_formula_card_extraction import block, card, ingredient, payload
from tests.test_book_upload_api import BookUploadTests
from tests.test_collation import asgi_request


def reply(text):
    return {'choices': [{'message': {'content': json.dumps(
        {'after_ocr': text, 'changed': True, 'needs_review': False, 'confidence': .9}, ensure_ascii=False)}}]}


class Step2ReviewTests(unittest.TestCase):
    setUp = BookUploadTests.setUp
    post = BookUploadTests.post
    env = {'TCM_VLM_BASE_URL': 'http://localhost:1234/v1', 'TCM_VLM_MODEL': 'fixed', 'TCM_VLM_API_KEY': 'fixed'}

    def api(self, method, path, data=None, raw=False):
        body = json.dumps(data, ensure_ascii=False).encode() if data is not None else b''
        route, _, query = path.partition('?')
        return asyncio.run(asgi_request(method, route, body, query=query.encode('utf-8'), raw=raw))

    def upload(self, texts):
        image = io.BytesIO()
        Image.new('RGB', (240, 160), 'white').save(image, 'PNG')
        def ocr(path, page_id):
            blocks = [Block(page_id=page_id, line_id=f'R{i}', text=t, bbox=[10 + i * 30, 10, 30 + i * 30, 140],
                            conf=.4, reading_order=i, kind='paragraph') for i, t in enumerate(texts)]
            return OCRResult(page_id=page_id, image_path=path, blocks=blocks, model_loaded=True, is_demo=False)
        with patch.object(main, 'run_ocr', side_effect=ocr):
            status, result = self.post(self.path, {}, image.getvalue())
        self.assertEqual(status, 200)
        return result['page_id']

    def review(self, pid, text):
        original = pipeline.review_ocr_with_vlm
        def fixed(page, path, *, protected_block_refs=None, **kwargs):
            return original(page, path, transport=lambda payload: reply(text),
                            protected_block_refs=protected_block_refs, **kwargs)
        cfg = replace(pipeline.CONFIG, ocr=replace(pipeline.CONFIG.ocr, vlm_review_cache_dir=str(Path(store.PATHS.store_dir) / 'cache')))
        with patch.dict('os.environ', self.env), patch.object(pipeline, 'CONFIG', cfg), patch.object(main, 'review_ocr_with_vlm', side_effect=fixed):
            return self.post(f'/api/pages/{pid}/vlm-review')

    def decision(self, pid, item, action):
        return self.api('POST', f"/api/pages/{pid}/vlm-review/items/{item['review_id']}/decision", {'action': action})

    def change(self, pid, ref, text):
        return self.api('POST', f'/api/pages/{pid}/collation/confirm',
                        {'base_version': store.get_page(pid)['content_version'], 'changes': [{'block_ref': ref, 'text': text}]})

    def test_r016_decisions_history_and_crop(self):
        # 该固定模型建议仅用于验证交互流程；实拍原图真值单独核对，原图实际为「細辛一錢 氷片三分」。
        pid = self.upload(['细辛錢水片粉'])
        initial = main.get_ocr(pid)
        with patch.object(main, 'extract_all_audited') as extract:
            status, result = self.review(pid, '細辛一錢 水片三分')
            self.assertEqual(status, 200)
            item = result['vlm_review_items'][0]
            self.assertEqual((item['gate_reason'], item['decision_status'], item['can_accept'], item['can_revert']),
                             ('dose_mutation_requires_review', 'pending_manual', True, False))
            self.assertEqual(main.get_ocr(pid)['page']['blocks'][0]['text'], '细辛錢水片粉')
            self.assertEqual(main.get_ocr(pid)['content_version'], initial['content_version'])
            version = initial['content_version']
            self.assertEqual(item['proposed_text'], '細辛一錢水片三分')
            for action, text, state, accept, revert in [('accept', '細辛一錢水片三分', 'accepted', False, True),
                    ('revert', '细辛錢水片粉', 'reverted', True, False), ('accept', '細辛一錢水片三分', 'accepted', False, True)]:
                status, result = self.decision(pid, item, action)
                self.assertEqual(status, 200)
                version += 1
                current = result['item']
                self.assertEqual((current['decision_status'], current['can_accept'], current['can_revert']), (state, accept, revert))
                page = main.get_ocr(pid)
                self.assertEqual((page['page']['blocks'][0]['text'], page['content_version']), (text, version))
                self.assertEqual(page['extracted_content_version'], initial['extracted_content_version'])
                status, repeated = self.decision(pid, item, action)
                self.assertEqual((status, repeated['idempotent'], repeated['changed'], repeated['content_version']), (200, True, False, version))
            extract.assert_not_called()
        status, png = self.api('GET', item['crop_url'], raw=True)
        self.assertEqual(status, 200)
        self.assertEqual(Image.open(io.BytesIO(png)).format, 'PNG')
        with patch.object(store, 'get_vlm_review_item', return_value={**item, 'crop_bbox': [-1, 0, 500, 500]}):
            self.assertIn(self.api('GET', item['crop_url'])[0], (404, 422))
        self.assertEqual(self.api('GET', f'/api/pages/{pid}/vlm-review/items')[1]['items'][0]['decision_status'], 'accepted')
        self.assertEqual(self.api('GET', f'/api/pages/{pid}/ocr')[1]['vlm_review_items'][0]['decision_status'], 'accepted')

    def test_same_column_stale_other_column_independent(self):
        pid = self.upload(['细辛錢水片粉', '细辛錢水片粉'])
        _, result = self.review(pid, '細辛一錢 水片三分')
        first, second = result['vlm_review_items']
        self.assertEqual(self.change(pid, first['block_ref'], '人工校勘')[0], 200)
        items = self.api('GET', f'/api/pages/{pid}/vlm-review/items')[1]['items']
        first = next(x for x in items if x['review_id'] == first['review_id'])
        self.assertEqual((first['superseded'], first['effective_status'], first['can_accept'], first['can_revert']), (True, 'superseded', False, False))
        status, error = self.decision(pid, first, 'accept')
        self.assertEqual(status, 409)
        self.assertIn('vlm_review_stale', json.dumps(error))
        self.assertEqual(self.decision(pid, second, 'accept')[0], 200)

    def test_confirmed_text_needs_review(self):
        pid = self.upload(['细辛錢水片粉'])
        _, result = self.review(pid, '細辛一錢 水片三分')
        item = result['vlm_review_items'][0]
        self.assertEqual(self.decision(pid, item, 'accept')[0], 200)
        _, result = self.review(pid, '細辛一錢水片三分温')
        self.assertEqual(result['vlm_review']['audit'], [])
        original = pipeline.review_ocr_with_vlm
        def fixed(page, path, **kwargs):
            return original(page, path, transport=lambda payload: reply('細辛一錢水片三分温'), **kwargs)
        cfg = replace(pipeline.CONFIG, ocr=replace(pipeline.CONFIG.ocr, vlm_review_cache_dir=str(Path(store.PATHS.store_dir) / 'cache')))
        with patch.dict('os.environ', self.env), patch.object(pipeline, 'CONFIG', cfg), patch.object(main, 'review_ocr_with_vlm', side_effect=fixed):
            _, result = self.api('POST', f'/api/pages/{pid}/vlm-review?include_confirmed=1')
        audit = result['vlm_review']['audit'][0]
        self.assertEqual((audit['applied'], audit['requires_manual_review'], audit['fallback_reason']),
                         (False, True, 'human_confirmed_requires_review'))
        self.assertEqual(main.get_ocr(pid)['page']['blocks'][0]['text'], '細辛一錢水片三分')

    def test_automatic_revert_keeps_earlier_correction(self):
        pid = self.upload(['细辛錢水片粉'])
        ref = main.get_ocr(pid)['page']['blocks'][0]['block_ref']
        self.assertEqual(self.change(pid, ref, '甘草味甘平')[0], 200)
        # 模拟受保护记录不再适用于当前块的情形，验证本轮撤销基线。
        with patch.object(store, 'get_human_confirmed_block_fingerprints', return_value={}):
            _, result = self.review(pid, '甘草味甘温')
        item = result['vlm_review_items'][0]
        self.assertEqual((item['decision_status'], item['can_accept'], item['can_revert']), ('auto_applied', False, True))
        self.assertEqual(self.decision(pid, item, 'revert')[0], 200)
        self.assertEqual(main.get_ocr(pid)['page']['blocks'][0]['text'], '甘草味甘平')

    def test_review_limit(self):
        from app.config import _env_int
        for count, configured, expected in [(12, None, 8), (12, '12', 8), (3, '12', 3)]:
            with patch.dict('os.environ', {'TCM_OCR_VLM_MAX_PER_PAGE': configured or ''}):
                maximum = _env_int('OCR_VLM_MAX_PER_PAGE', 8)
            page = OCRResult(page_id='limit', blocks=[Block(page_id='limit', line_id=str(i), text='疑字' + chr(0x4e00 + i),
                bbox=[i * 15, 5, i * 15 + 10, 90], conf=.2, reading_order=i) for i in range(count)], model_loaded=True)
            calls = []
            cfg = replace(pipeline.CONFIG, ocr=replace(pipeline.CONFIG.ocr, vlm_review_max_per_page=maximum,
                vlm_review_cache_dir=str(Path(store.PATHS.store_dir) / ('limit' + str(count) + str(maximum)))))
            with patch.object(pipeline, 'CONFIG', cfg), patch('ocr.vertical.imread_unicode', return_value=np.zeros((100, 240, 3), dtype=np.uint8)):
                result = pipeline.review_ocr_with_vlm(page, 'unused', transport=lambda data: (calls.append(data), reply('疑字。'))[1])
            self.assertEqual((len(calls), len(result.vlm_review_audit)), (expected, expected))


class SmallColumnProtectionTests(unittest.TestCase):
    setUp = BookUploadTests.setUp
    post = BookUploadTests.post
    api = Step2ReviewTests.api
    upload = Step2ReviewTests.upload
    change = Step2ReviewTests.change

    def test_extract_http_preserves_confirmed_dose_and_attaches_other(self):
        pid = self.upload(['白朮三錢茯苓'])
        parent = main.get_ocr(pid)['page']['blocks'][0]
        self.assertEqual(self.change(pid, parent['block_ref'], '白朮五錢茯苓')[0], 200)
        ref = parent['block_ref']
        self.assertIn(ref, store.get_human_confirmed_block_fingerprints(pid))
        source = lambda text: {'text': text, 'sources': [{'block_ref': ref}]}
        rows = [{'herb': {'value': '白朮', 'source': source('白朮')}, 'dose': {'value': '五錢', 'status': '已识别', 'source': source('五錢')}},
                {'herb': {'value': '茯苓', 'source': source('茯苓')}, 'dose': {'value': '待核', 'status': '待核'}}]
        bbox = parent['bbox']
        proposal = {'parent_bbox': bbox, 'main_bbox': [10, 10, 20, 50], 'columns': [{'side': 'right', 'bbox': [20, 10, 25, 50]}, {'side': 'left', 'bbox': [25, 10, 30, 50]}], 'evidence': {'page_typography': {'ink_contrast': 50}}}
        proposal2 = {'parent_bbox': bbox, 'main_bbox': [10, 60, 20, 100], 'columns': [{'side': 'right', 'bbox': [20, 60, 25, 100]}, {'side': 'left', 'bbox': [25, 60, 30, 100]}], 'evidence': {'page_typography': {'ink_contrast': 50}}}
        reads = iter([(x, .98) for x in ['白朮', '白朮', '三錢', '三錢', '', '', '茯苓', '茯苓', '二錢', '二錢', '', '']])
        cfg = replace(main.CONFIG, llm=replace(main.CONFIG.llm, extract_backend='rules'),
                      ocr=replace(main.CONFIG.ocr, small_columns_enabled=True, small_columns_server_enabled=False))
        with patch.dict('os.environ', {'TCM_EXTRACT_BACKEND': 'rules'}), patch.object(main, 'CONFIG', cfg), \
             patch.object(main, 'extract_formula_candidates', return_value={'candidates': [], 'continuation_hints': []}), \
             patch.object(main, 'extract_formula_rows', return_value={'formulas': [{'page_id': pid, 'name_field': {'value': '示例汤', 'status': '已识别'}, 'rows': rows}]}), \
             patch('ocr.small_columns_attach.imread_unicode', return_value=np.zeros((160, 240, 3), dtype=np.uint8)), \
             patch('ocr.small_columns_attach.page_layout', return_value={'cols': []}), \
             patch('ocr.small_columns_attach.propose_components_page', return_value={'predictions': [proposal, proposal2]}), \
             patch('ocr.small_columns_attach._read', side_effect=lambda *args: next(reads)), \
             patch('ocr.small_columns_attach._ink', return_value=True):
            status, _ = self.api('POST', f'/api/pages/{pid}/extract')
        self.assertEqual(status, 200)
        snap = store.get_page(pid)
        a, b = snap['formula_extraction']['formulas'][0]['rows']
        self.assertEqual((a['dose']['value'], b['dose']['value']), ('五錢', '二錢'))
        self.assertEqual(a['auxiliary_small_column_evidence'][0]['proposed_dose'], '三錢')
        self.assertTrue(any(b.evidence_status == '辅证' for b in store.get_blocks(pid) if b.kind == 'small_column_evidence'))

    def test_rules_same_column(self):
        parent = Block(page_id='p', line_id='R', text='白朮五錢茯苓', bbox=[0, 0, 50, 100], conf=.8)
        ocr = OCRResult(page_id='p', image_path='image', blocks=[parent], model_loaded=True, is_demo=False)
        source = lambda text: {'text': text, 'sources': [{'block_ref': parent.block_ref}]}
        rows = [{'herb': {'value': '白朮', 'source': source('白朮')}, 'dose': {'value': '五錢', 'status': '已识别', 'source': source('五錢')}},
                {'herb': {'value': '茯苓', 'source': source('茯苓')}, 'dose': {'value': '待核', 'status': '待核'}}]
        proposal = {'parent_bbox': [0, 0, 50, 100], 'main_bbox': [0, 0, 20, 30], 'columns': [{'side': 'right', 'bbox': [20, 0, 40, 30]}, {'side': 'left', 'bbox': [40, 0, 50, 30]}], 'evidence': {'page_typography': {'ink_contrast': 50}}}
        reads = iter([(x, .98) for x in ['白朮', '白朮', '三錢', '三錢', '', '', '茯苓', '茯苓', '二錢', '二錢', '', '']])
        with patch('ocr.small_columns_attach.imread_unicode', return_value=np.zeros((100, 50, 3), dtype=np.uint8)), patch('ocr.small_columns_attach.page_layout', return_value={'cols': []}), patch('ocr.small_columns_attach.propose_components_page', return_value={'predictions': [proposal, proposal]}), patch('ocr.small_columns_attach._read', side_effect=lambda *args: next(reads)), patch('ocr.small_columns_attach._ink', return_value=True):
            evidence, result, audit = attach_small_columns(ocr, {'formulas': [{'rows': rows}]}, protected_block_refs={parent.block_ref})
        a, b = result['formulas'][0]['rows']
        self.assertEqual((a['dose']['value'], b['dose']['value'], audit['accepted']), ('五錢', '二錢', 1))
        self.assertEqual(a['auxiliary_small_column_evidence'][0]['proposed_dose'], '三錢')
        self.assertTrue(any(x.evidence_status == '辅证' for x in evidence))

    def test_formula_card_merge_protects_one_herb(self):
        blocks = [block('p', 'a', '示例汤'), block('p', 'b', '白朮五錢茯苓')]
        compiled = compile_formula_cards(payload(card(ingredients=[ingredient('白朮', '五錢'), ingredient('茯苓')])), blocks)
        crops = [block('p', 'crop1', '三錢'), block('p', 'crop2', '二錢')]
        def attach(ocr, extraction, *, server_fallback=False, protected_block_refs=None):
            result = deepcopy(extraction)
            for row, crop in zip(result['formulas'][0]['rows'], crops):
                row['dose'] = {'value': crop.text, 'status': '已识别', 'source': {'sources': [{'block_ref': crop.block_ref, 'block_raw_range': [0, 2]}]}}
                row['small_column_evidence'] = {'right': crop.block_ref}
            return crops, result, {}
        result = derive_outputs_from_records('p', compiled.formula_records, compiled.herb_records, blocks,
            ocr=SimpleNamespace(page_id='p', blocks=blocks), enable_small_columns=True, attach_fn=attach,
            protected_block_refs={blocks[1].block_ref})
        a, b = result['herb_records']
        self.assertEqual((a.resolved_dose, b.resolved_dose), ('五錢', '二錢'))
        self.assertEqual(a.dose_candidates[-1]['dose'], '三錢')
        self.assertEqual(crops[0].evidence_status, '辅证')
