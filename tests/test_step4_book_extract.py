# -*- coding: utf-8 -*-
import asyncio
import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from app import main, store
from tests.test_book_upload_api import BookUploadTests
from tests.test_collation import asgi_request


class BookExtractTests(unittest.TestCase):
    setUp = BookUploadTests.setUp
    post = BookUploadTests.post
    ocr = staticmethod(BookUploadTests.ocr)

    def api(self, payload=None):
        body = b'' if payload is None else json.dumps(payload).encode()
        return asyncio.run(asgi_request('POST', f'/api/books/{self.book}/extract', body))

    def upload(self, number):
        with patch.object(main, 'run_ocr', side_effect=self.ocr):
            status, result = self.post(self.path, {'page_no': str(number)}, b'image')
        self.assertEqual(status, 200)
        return result['page_id']

    def test_order_and_states(self):
        pages = [self.upload(n) for n in range(1, 5)]
        for pid in (pages[0], pages[2], pages[3]):
            self.assertEqual(self.post(f'/api/pages/{pid}/extract')[0], 200)
        snap = store.get_page(pages[2])
        ref = snap['page']['blocks'][0]['block_ref']
        body = json.dumps({'base_version': snap['content_version'], 'changes': [{'block_ref': ref, 'text': '修订正文'}]}, ensure_ascii=False).encode()
        status, _ = asyncio.run(asgi_request('POST', f'/api/pages/{pages[2]}/collation/confirm', body))
        self.assertEqual(status, 200)
        original_state = main._state_fields
        original_extract = main._extract_page_now
        seen = []
        def state(snap):
            pid = (snap.get('page') or {}).get('page_id') or snap.get('page_id')
            if pid == pages[3] and pid not in seen:
                return {**original_state(snap), 'extraction_state': 'dependency_stale'}
            return original_state(snap)
        def extract(pid):
            seen.append(pid)
            return original_extract(pid)
        with patch.object(main, '_state_fields', side_effect=state), patch.object(main, '_extract_page_now', side_effect=extract):
            status, result = self.api()
        self.assertEqual(status, 200)
        self.assertEqual(seen, pages[1:])
        self.assertEqual(result['skipped'][0]['reason'], 'up_to_date')
        self.assertEqual(result['scheduled_count'], 3)
        self.assertTrue(all(main._state_fields(store.get_page(pid))['extraction_state'] == 'up_to_date' for pid in pages))

    def test_failure_conflict_and_retry(self):
        pages = [self.upload(n) for n in range(1, 5)]
        self.post(f'/api/pages/{pages[0]}/extract')
        original = main._extract_page_now
        def extract(pid):
            if pid == pages[1]: raise RuntimeError('failure')
            if pid == pages[2]: raise HTTPException(409, 'conflict')
            return original(pid)
        with patch.object(main, '_extract_page_now', side_effect=extract):
            status, result = self.api()
        self.assertEqual(status, 200)
        self.assertEqual(result['summary'], {'succeeded': 1, 'failed': 1, 'conflicted': 1, 'skipped': 1})
        self.assertEqual(result['failed_page_ids'], [pages[1]])
        status, retry = self.api({'page_ids': result['failed_page_ids'] + [pages[0], 'missing']})
        self.assertEqual(status, 200)
        self.assertEqual([p['page_id'] for p in retry['succeeded']], [pages[1]])
        self.assertEqual({p['reason'] for p in retry['skipped']}, {'up_to_date', 'not_in_book'})

    def test_single_and_book_share_inflight(self):
        pid = self.upload(1)
        started, release, joined = threading.Event(), threading.Event(), threading.Event()
        class Flights(dict):
            def get(self, key, default=None):
                value = super().get(key, default)
                if value is not None: joined.set()
                return value
        original = main._derive_page_structure
        def derive(*args, **kwargs):
            started.set()
            self.assertTrue(release.wait(10))
            return original(*args, **kwargs)
        with patch.object(main, '_EXTRACT_IN_FLIGHT', Flights()), patch.object(main, '_derive_page_structure', side_effect=derive) as call:
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(self.post, f'/api/pages/{pid}/extract')
                self.assertTrue(started.wait(10))
                second = pool.submit(self.api)
                try:
                    self.assertTrue(joined.wait(10))
                finally:
                    release.set()
                self.assertEqual(first.result(timeout=10)[0], 200)
                self.assertEqual(second.result(timeout=10)[0], 200)
            self.assertEqual(call.call_count, 1)

    def test_frontend(self):
        html = Path('app/web/index.html').read_text(encoding='utf-8')
        js = Path('app/web/workbench-views.js').read_text(encoding='utf-8')
        for value in ('semGenerate', 'btnBookRetryFailed', 'bookExtractSummary', '生成全书知识库', '仅重试失败页'):
            self.assertIn(value, html)
        semantic = Path('app/web/semantic-workbench.js').read_text(encoding='utf-8')
        self.assertNotIn("btnBookExtractAll", html)
        self.assertNotIn("bookEngine", html)
        self.assertNotIn("规则抽取", html)
        self.assertNotIn("post(url + '/extract', {whole_book: true})", js)
        self.assertIn('url("/extract",', semantic)
        self.assertIn('engine:"deepseek_primary"', semantic)
        self.assertIn('needs_consent', semantic)
        self.assertIn('public_text:live', semantic)
        self.assertIn('allow_cloud:live', semantic)
        self.assertIn('semantic-tables.js', html)
        self.assertIn('page_ids: state.failedIds', js)
