# -*- coding: utf-8 -*-
"""第一步接口回归：隔离数据库、离线 OCR 与本地抽取。"""
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException
from app import book_import, main, store
from app.schemas import OCRResult
from tests.test_book_upload_api import BookUploadTests
from tests.test_book_import import BookImportApiTests
from tests.test_collation import asgi_request
import asyncio


class Step1PageApiTests(unittest.TestCase):
    setUp = BookUploadTests.setUp
    post = BookUploadTests.post
    ocr = staticmethod(BookUploadTests.ocr)

    def api(self, method, path, payload=None, query=b''):
        import json
        body = b'' if payload is None else json.dumps(payload, ensure_ascii=False).encode()
        return asyncio.run(asgi_request(method, path, body, query=query))

    def upload(self, **fields):
        with patch.object(main, 'run_ocr', side_effect=self.ocr):
            status, result = self.post(self.path, fields, b'image')
        self.assertEqual(status, 200)
        return result['page_id']

    def change(self, pid, text):
        snap = store.get_page(pid)
        ref = snap['page']['blocks'][0]['block_ref']
        return self.api('POST', f'/api/pages/{pid}/collation/confirm', {
            'base_version': snap['content_version'], 'changes': [{'block_ref': ref, 'text': text}]})

    def test_three_workflows_and_default_switches(self):
        with patch.object(main, 'extract_all_audited', wraps=main.extract_all_audited) as extract:
            direct = self.upload(page_no='1')
            self.assertEqual(extract.call_count, 0)
            self.assertEqual(self.post(f'/api/pages/{direct}/extract')[0], 200)
            self.assertEqual(extract.call_count, 1)
            corrected = self.upload(page_no='2')
            self.assertEqual(self.change(corrected, '校勘后的正文')[0], 200)
            self.assertEqual(extract.call_count, 1)
            self.assertEqual(self.post(f'/api/pages/{corrected}/extract')[0], 200)
            old = store.get_page(direct)
            self.assertEqual(self.change(direct, '生成后的修改')[0], 200)
            stale = store.get_page(direct)
            self.assertGreater(stale['content_version'], old['content_version'])
            for key in ('entities', 'triples', 'formula_extraction', 'extracted_content_version'):
                self.assertEqual(stale[key], old[key])
            self.assertEqual(self.post(f'/api/pages/{direct}/extract')[0], 200)
            final = store.get_page(direct)
            self.assertEqual(final['extracted_content_version'], final['content_version'])
            auto = self.upload(page_no='3', auto_extract='1')
            self.assertEqual(store.get_page(auto)['content_version'], store.get_page(auto)['extracted_content_version'])

    def test_rerun_preview_and_empty_generation(self):
        pid = self.upload()
        snap = store.get_page(pid)
        ref = snap['page']['blocks'][0]['block_ref']
        with patch.object(main, 'run_ocr', side_effect=self.ocr), patch.object(main, 'extract_all_audited') as extract:
            self.assertEqual(self.post(f'/api/pages/{pid}/rerun')[0], 200)
            status, result = self.api('POST', f'/api/pages/{pid}/collation/preview', {'changes': [{'block_ref': ref, 'text': '修订'}]})
            self.assertEqual(status, 200)
            self.assertIsNone(result['diff'])
            extract.assert_not_called()
        with patch.object(main, 'run_ocr', side_effect=self.ocr), \
             patch.object(main, '_derive_page_structure', side_effect=HTTPException(503, '抽取失败')):
            self.assertEqual(self.api('POST', f'/api/pages/{pid}/rerun', query=b'auto_extract=true')[0], 503)
        with patch.object(main, 'extract_all_audited', return_value=([], [], [])):
            self.assertEqual(self.post(f'/api/pages/{pid}/extract')[0], 200)
        snap = store.get_page(pid)
        self.assertEqual(snap['content_version'], snap['extracted_content_version'])

    def test_concurrent_extract_shares_then_allows_retry(self):
        pid = self.upload()
        started, release, joined = threading.Event(), threading.Event(), threading.Event()
        class Flights(dict):
            def get(self, key, default=None):
                result = super().get(key, default)
                if result is not None:
                    joined.set()
                return result
        original = main._derive_page_structure
        def derive(*args, **kwargs):
            started.set()
            self.assertTrue(release.wait(10))
            return original(*args, **kwargs)
        with patch.object(main, '_EXTRACT_IN_FLIGHT', Flights()), \
             patch.object(main, '_derive_page_structure', side_effect=derive) as call:
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(self.post, f'/api/pages/{pid}/extract')
                self.assertTrue(started.wait(10))
                second = pool.submit(self.post, f'/api/pages/{pid}/extract')
                self.assertTrue(joined.wait(10))
                release.set()
                self.assertEqual(first.result(timeout=10)[0], 200)
                self.assertEqual(second.result(timeout=10)[0], 200)
            self.assertEqual(call.call_count, 1)
            self.assertEqual(self.post(f'/api/pages/{pid}/extract')[0], 200)
            self.assertEqual(call.call_count, 2)

    def test_inflight_content_change_rejects_publication(self):
        pid = self.upload(auto_extract='1')
        old = store.get_page(pid)
        original = main._derive_page_structure
        def derive(*args, **kwargs):
            self.assertEqual(self.change(pid, '并发修改正文')[0], 200)
            return original(*args, **kwargs)
        with patch.object(main, '_derive_page_structure', side_effect=derive):
            status, _ = self.post(f'/api/pages/{pid}/extract')
        self.assertEqual(status, 409)
        current = store.get_page(pid)
        for key in ('entities', 'triples', 'formula_extraction', 'extracted_content_version'):
            self.assertEqual(current[key], old[key])

    def test_dependency_change_and_recreated_page_reject_publication(self):
        prior = self.upload(page_no='1')
        pid = self.upload(page_no='2', auto_extract='1')
        original = main._derive_page_structure
        before = store.get_page(pid)
        cfg = replace(main.CONFIG, llm=replace(main.CONFIG.llm, extract_backend='formula_card'))
        def mutate_prior(ocr, selected, **kwargs):
            previous = OCRResult.from_dict(store.get_page(prior)['page'])
            previous.blocks[0].text += '修订'
            store.save_vlm_review_text(prior, previous)
            return original(ocr, 'rules')
        with patch.object(main, 'CONFIG', cfg), \
             patch.object(main, '_build_preceding_half_leaves', return_value=[SimpleNamespace(half_id=prior)]), \
             patch.object(main, '_derive_page_structure', side_effect=mutate_prior):
            self.assertEqual(self.post(f'/api/pages/{pid}/extract')[0], 409)
        for key in ('entities', 'triples', 'formula_extraction', 'extracted_content_version'):
            self.assertEqual(store.get_page(pid)[key], before[key])
        def recreate(ocr, selected, **kwargs):
            old = store.get_page(pid)
            entities, triples = store.get_entities(pid), store.get_triples(pid)
            unresolved = store.get_unresolved(pid)
            store.delete_page(pid)
            store.save_page(OCRResult.from_dict(old['page']), entities, triples, unresolved=unresolved,
                            formula_extraction=old['formula_extraction'], extraction_meta=old['extraction'],
                            book_id=self.book, page_no=2)
            return original(ocr, 'rules')
        with patch.object(main, '_derive_page_structure', side_effect=recreate):
            self.assertEqual(self.post(f'/api/pages/{pid}/extract')[0], 409)
        for key in ('entities', 'triples', 'formula_extraction', 'extracted_content_version'):
            self.assertEqual(store.get_page(pid)[key], before[key])

    def test_mixed_book_status_and_export(self):
        pending = self.upload(page_no='1')
        stale = self.upload(page_no='2', auto_extract='1')
        dependency = self.upload(page_no='3', auto_extract='1')
        fresh = self.upload(page_no='4', auto_extract='1')
        self.assertEqual(self.change(stale, '新正文')[0], 200)
        store.mark_pages_needs_recompute([dependency], '前页已修改')
        status, result = self.api('GET', f'/api/books/{self.book}/knowledge')
        self.assertEqual(status, 200)
        self.assertEqual((result['stats']['pending_generate_count'], result['stats']['pending_update_count']), (1, 2))
        self.assertEqual(self.api('GET', f'/api/pages/{pending}/ocr')[0], 200)
        self.assertTrue(main._build_preceding_half_leaves(stale, book_id=self.book, page_no=2))
        for fmt in ('json', 'csv'):
            response = main.export_book_knowledge(self.book, format=fmt)
            self.assertEqual(response.status_code, 200)
        self.assertEqual(store.get_page(fresh)['extracted_content_version'], store.get_page(fresh)['content_version'])

    def test_ocr_only_text_is_available_to_reference_and_qa(self):
        first = main.run_demo('原书__1')
        second = main.run_demo('原书__2')
        first.blocks[0].text = '桂枝汤原文'
        store.save_ocr_page(first, book_id=self.book, page_no=1)
        store.save_ocr_page(second, book_id=self.book, page_no=2)
        self.assertIsNone(store.get_page(first.page_id)['extracted_content_version'])
        status, page = self.api('GET', f'/api/pages/{first.page_id}/ocr')
        self.assertEqual(status, 200)
        self.assertEqual(page['blocks'][0]['text'], '桂枝汤原文')
        reference = main.collation_reference(second.page_id, q='桂枝汤')
        self.assertGreater(reference['total_matches'], 0)
        context = main._build_preceding_half_leaves(second.page_id, book_id=self.book, page_no=2)
        self.assertEqual(context[-1].blocks[0].text, '桂枝汤原文')
        status, answer = self.api('POST', '/api/qa', {'book_id': self.book, 'page_id': first.page_id,
                                                      'question': '桂枝汤', 'mode': 'fast'})
        self.assertEqual(status, 200)
        self.assertIsInstance(answer, dict)


class Step1ImportApiTests(BookImportApiTests):
    def test_pdf_and_zip_default_to_persisted_auto_extract(self):
        info = {'source_kind': 'pdf', 'total_source_pages': 1, 'skipped_count': 0,
                'skipped_samples': [], 'items': [{'source_page_no': 1, 'source_label': '第 1 页', 'member_name': ''}]}
        with patch.object(book_import, 'pdf_backend_status', return_value={'ready': True}), \
             patch.object(book_import, 'inspect_pdf', return_value=info):
            stage = self.stage(b'fixed pdf', 'book.pdf')
            result, path, _, _ = self.start(stage)
            self.assertTrue(result['job']['auto_extract'])
            self.assertTrue(self.request('GET', path)[1]['job']['auto_extract'])
        result, path, _, _ = self.start()
        self.assertTrue(result['job']['auto_extract'])
        self.assertTrue(self.request('GET', path)[1]['job']['auto_extract'])

    def test_import_option_and_extract_retry_reuses_saved_ocr(self):
        result, path, book, job = self.start()
        self.assertTrue(result['job']['auto_extract'])
        self.assertTrue(self.request('GET', path)[1]['job']['auto_extract'])
        with patch.object(main, '_extract_page_now', side_effect=HTTPException(503, '模拟抽取失败')):
            failed = self.next_page(path)
        self.assertEqual(failed['failure_stage'], 'extract')
        pid, number = failed['item']['page_id'], failed['item']['target_page_no']
        self.assertTrue(pid)
        calls = self.ocr_mock.call_count
        revised = OCRResult.from_dict(store.get_page(pid)['page'])
        revised.blocks[0].text = '重试时使用的最新正文'
        store.save_vlm_review_text(pid, revised)
        self.assertEqual(self.request('PATCH', path, {'action': 'retry_failed'})[0], 200)
        with patch.object(main, '_check_ocr_adapter', side_effect=AssertionError('不应再次检查 OCR')):
            retry = self.next_page(path)
        self.assertTrue(retry['ok'])
        self.assertEqual((retry['item']['page_id'], retry['item']['target_page_no']), (pid, number))
        self.assertEqual(self.ocr_mock.call_count, calls)
        page = store.get_page(pid)
        self.assertEqual(page['page']['blocks'][0]['text'], '重试时使用的最新正文')
        self.assertEqual(page['content_version'], page['extracted_content_version'])

    def test_import_disabled_persists_across_pause_resume_retry(self):
        result, path, book, job = self.start(auto_extract=False)
        self.assertFalse(result['job']['auto_extract'])
        for action in ('pause', 'resume'):
            status, body = self.request('PATCH', path, {'action': action})
            self.assertEqual(status, 200)
            self.assertFalse(body['job']['auto_extract'])
        with patch.object(main, '_run_ocr_without_review', side_effect=RuntimeError('模拟 OCR 失败')):
            self.assertFalse(self.next_page(path)['ok'])
        status, body = self.request('PATCH', path, {'action': 'retry_failed'})
        self.assertEqual(status, 200)
        self.assertFalse(body['job']['auto_extract'])
        with patch.object(main, '_extract_page_now') as extract:
            self.assertTrue(self.next_page(path)['ok'])
            extract.assert_not_called()

    def test_receipt_recovers_interrupted_progress(self):
        result, path, book, job = self.start(auto_extract=False)
        with patch.object(store, 'record_import_item_ocr_saved', side_effect=RuntimeError('模拟中断')):
            self.assertFalse(self.next_page(path)['ok'])
        pages = store.list_pages(book)
        self.assertEqual(len(pages), 1)
        calls = self.ocr_mock.call_count
        self.assertEqual(self.request('PATCH', path, {'action': 'retry_failed'})[0], 200)
        self.assertTrue(self.next_page(path)['ok'])
        self.assertEqual(self.ocr_mock.call_count, calls)
        self.assertEqual(len(store.list_pages(book)), 1)
