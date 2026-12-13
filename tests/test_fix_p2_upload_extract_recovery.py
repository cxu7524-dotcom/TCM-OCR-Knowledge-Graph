"""Regression checks for upload receipt extraction recovery."""
from pathlib import Path
from contextlib import closing
import unittest


class UploadRecoveryFrontendTests(unittest.TestCase):
    def test_saved_page_controls_and_error_payload(self):
        source = (Path(__file__).resolve().parents[1] / "app/web/workbench.js").read_text(encoding="utf-8")
        for text in ("error.data = data", "data-open-saved-page", "打开已保存页面",
                     "data-generate-saved-page", "手动生成方剂表与图谱"):
            self.assertIn(text, source)

import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
from unittest.mock import patch

from fastapi import HTTPException

from app import main, store
from tests.test_book_upload_api import BookUploadTests
from tests.test_collation import asgi_request


class UploadExtractRecoveryTests(unittest.TestCase):
    setUp = BookUploadTests.setUp
    post = BookUploadTests.post
    ocr = staticmethod(BookUploadTests.ocr)

    def upload(self, request_id, auto_extract='1'):
        return self.post(self.path, {
            'request_id': request_id, 'page_no': '1', 'auto_extract': auto_extract,
        }, b'image')

    def receipt_status(self, request_id):
        with closing(store.connect()) as conn:
            row = conn.execute(
                'SELECT extract_status FROM upload_requests WHERE request_id=?', (request_id,)
            ).fetchone()
        self.assertIsNotNone(row)
        return row['extract_status']

    def assert_extract_error(self, status, result, expected):
        self.assertEqual(status, expected)
        self.assertTrue(result['page_id'])
        self.assertEqual(result['page_no'], 1)
        self.assertEqual(result['failure_stage'], 'extract')
        self.assertIs(result['ocr_saved'], True)

    def test_auto_extract_503_then_retry_latest_text_and_replay(self):
        request_id = 'recover-503'
        original_extract = main._extract_page_now
        original_derive = main._derive_page_structure
        seen_text = []

        def derive(ocr, *args, **kwargs):
            seen_text.append(ocr.blocks[0].text)
            return original_derive(ocr, *args, **kwargs)

        with patch.object(main, 'run_ocr', side_effect=self.ocr) as ocr, \
             patch.object(main, '_extract_page_now', side_effect=HTTPException(503, '模拟抽取暂时不可用')) as extract:
            status, failed = self.upload(request_id)
            self.assert_extract_error(status, failed, 503)
            page_id = failed['page_id']
            saved = store.get_page(page_id)
            self.assertTrue(saved['page']['blocks'])
            self.assertTrue(saved['page']['blocks'][0]['text'])
            self.assertEqual(saved['content_version'], 1)
            import json
            revised = '桂枝汤：桂枝三两，芍药二两。'
            payload = {'base_version': saved['content_version'], 'changes': [{
                'block_ref': saved['page']['blocks'][0]['block_ref'], 'text': revised,
            }]}
            status, _ = asyncio.run(asgi_request(
                'POST', f'/api/pages/{page_id}/collation/confirm',
                json.dumps(payload, ensure_ascii=False).encode('utf-8')))
            self.assertEqual(status, 200)
            extract.side_effect = original_extract
            with patch.object(main, '_derive_page_structure', side_effect=derive):
                status, retry = self.upload(request_id)
                self.assertEqual(status, 200)
                self.assertEqual(retry['page_id'], page_id)
                self.assertEqual(seen_text, [revised])
                current = store.get_page(page_id)
                self.assertEqual(current['page']['blocks'][0]['text'], revised)
                self.assertEqual(current['extracted_content_version'], 2)
                status, replay = self.upload(request_id)
                self.assertEqual(status, 200)
                self.assertEqual(replay['page_id'], page_id)
            self.assertEqual(len(store.list_pages()), 1)
            self.assertEqual(ocr.call_count, 1)
            self.assertEqual(extract.call_count, 2)

    def test_pending_receipt_recovers_after_crash_between_ocr_and_extract(self):
        request_id = 'recover-pending'
        with patch.object(main, 'run_ocr', side_effect=self.ocr) as ocr, \
             patch.object(main, '_extract_page_now', side_effect=HTTPException(503, '模拟中断')):
            status, failed = self.upload(request_id)
        self.assert_extract_error(status, failed, 503)
        page_id, page_no = failed['page_id'], failed['page_no']
        self.assertIsNone(store.get_page(page_id)['extracted_content_version'])
        store.update_upload_receipt(request_id, extract_status='pending')
        self.assertEqual(self.receipt_status(request_id), 'pending')
        with patch.object(main, 'run_ocr', side_effect=self.ocr) as retry_ocr, \
             patch.object(main, '_extract_page_now', wraps=main._extract_page_now) as extract:
            status, result = self.upload(request_id)
        self.assertEqual(status, 200)
        self.assertEqual((result['page_id'], result['page_no']), (page_id, page_no))
        self.assertEqual(ocr.call_count, 1)
        retry_ocr.assert_not_called()
        self.assertEqual(extract.call_count, 1)
        page = store.get_page(page_id)
        self.assertEqual(page['extracted_content_version'], page['content_version'])
        self.assertEqual(self.receipt_status(request_id), 'succeeded')
        self.assertEqual(len(store.list_pages()), 1)

    def test_reverse_crash_recovery_skips_reextract_when_page_already_current(self):
        request_id = 'recover-receipt'
        original_update = store.update_upload_receipt

        def update(*args, **kwargs):
            if kwargs.get('extract_status') == 'succeeded':
                raise RuntimeError('模拟回执更新前进程退出')
            return original_update(*args, **kwargs)

        with patch.object(main, 'run_ocr', side_effect=self.ocr) as ocr, \
             patch.object(store, 'update_upload_receipt', side_effect=update):
            status, failed = self.upload(request_id)
        self.assert_extract_error(status, failed, 500)
        page_id = failed['page_id']
        page = store.get_page(page_id)
        self.assertEqual(page['extracted_content_version'], page['content_version'])
        self.assertEqual(self.receipt_status(request_id), 'pending')
        with patch.object(main, 'run_ocr', side_effect=self.ocr) as retry_ocr, \
             patch.object(main, '_extract_page_now', wraps=main._extract_page_now) as extract, \
             patch.object(main, '_derive_page_structure', wraps=main._derive_page_structure) as derive:
            status, result = self.upload(request_id)
        self.assertEqual(status, 200)
        self.assertEqual((result['page_id'], result['page_no']), (page_id, 1))
        self.assertEqual(ocr.call_count, 1)
        retry_ocr.assert_not_called()
        extract.assert_not_called()
        derive.assert_not_called()
        self.assertEqual(self.receipt_status(request_id), 'succeeded')

    def test_concurrent_retry_shares_inflight_extraction(self):
        request_id = 'recover-concurrent'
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
            if not release.wait(10):
                raise AssertionError('等待并发重试超时')
            return original(*args, **kwargs)

        with patch.object(main, 'run_ocr', side_effect=self.ocr) as ocr:
            with patch.object(main, '_extract_page_now', side_effect=HTTPException(503, '模拟抽取失败')):
                status, failed = self.upload(request_id)
            self.assert_extract_error(status, failed, 503)
            self.assertEqual(self.receipt_status(request_id), 'failed')
            with patch.object(main, '_EXTRACT_IN_FLIGHT', Flights()), \
                 patch.object(main, '_derive_page_structure', side_effect=derive) as extract:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    first = pool.submit(self.upload, request_id)
                    try:
                        self.assertTrue(started.wait(10))
                        second = pool.submit(self.upload, request_id)
                        self.assertTrue(joined.wait(10))
                    finally:
                        release.set()
                    results = [first.result(timeout=10), second.result(timeout=10)]
                self.assertEqual([result[0] for result in results], [200, 200])
                self.assertEqual([result[1]['page_id'] for result in results],
                                 [failed['page_id'], failed['page_id']])
                self.assertEqual(extract.call_count, 1)
            self.assertEqual(ocr.call_count, 1)
        self.assertEqual(self.receipt_status(request_id), 'succeeded')
        self.assertEqual(len(store.list_pages()), 1)

    def test_conflict_409_and_auto_extract_disabled_compatibility(self):
        with patch.object(main, 'run_ocr', side_effect=self.ocr) as ocr:
            with patch.object(main, '_extract_page_now', side_effect=HTTPException(409, '模拟抽取冲突')):
                status, failed = self.upload('recover-conflict')
            self.assert_extract_error(status, failed, 409)
            self.assertIsNotNone(store.get_page(failed['page_id']))
            ocr.reset_mock()
            # Use another page number for the independent upload.
            fields = {'request_id': 'recover-disabled', 'page_no': '2', 'auto_extract': '0'}
            with patch.object(main, '_extract_page_now') as extract:
                status, first = self.post(self.path, fields, b'image')
                replay_status, replay = self.post(self.path, fields, b'image')
                self.assertEqual((status, replay_status), (200, 200))
                self.assertEqual(first['page_id'], replay['page_id'])
                self.assertEqual(first['extract_status'], 'not_requested')
                self.assertEqual(replay['extract_status'], 'not_requested')
                extract.assert_not_called()
            self.assertEqual(ocr.call_count, 1)
        self.assertEqual(self.receipt_status('recover-disabled'), 'not_requested')
        self.assertIsNone(store.get_page(first['page_id'])['extracted_content_version'])
