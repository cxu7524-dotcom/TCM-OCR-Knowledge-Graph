import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import threading
from unittest.mock import patch
import unittest
from uuid import uuid4

from app import main, store
from tests.test_book_upload_api import BookUploadTests, request


class VlmEnhanceTests(unittest.TestCase):
    setUp = BookUploadTests.setUp
    post = BookUploadTests.post
    ocr = staticmethod(BookUploadTests.ocr)
    env = {"TCM_VLM_BASE_URL": "http://localhost:1234/v1", "TCM_VLM_MODEL": "test-model", "TCM_VLM_API_KEY": "secret-test-key"}

    def make_page(self):
        with patch.object(main, "run_ocr", side_effect=self.ocr):
            status, result = self.post(self.path, {"request_id": str(uuid4())}, b"image")
        self.assertEqual(status, 200)
        return result

    def review(self, pid):
        return asyncio.run(request(f"/api/pages/{pid}/vlm-review"))

    @staticmethod
    def enhanced(page, path):
        page.blocks[0].text = "桂枝三两"
        page.vlm_review_status = "completed"
        page.vlm_review_audit = [{"applied": True, "dose_mutation": True, "line_id": page.blocks[0].line_id}]
        return page

    def test_saved_suspects_are_forwarded(self):
        pid = self.make_page()['page_id']
        original_get = store.get_page
        suspects = [{'line_id': 'line-1', 'kind': 'omission'}]
        for current in (True, False):
            def get_page(page_id):
                snap = original_get(page_id)
                if snap is not None:
                    snap['extraction'] = {**(snap.get('extraction') or {}), 'ocr_suspects': suspects}
                    snap['extracted_content_version'] = snap['content_version'] if current else snap['content_version'] - 1
                return snap
            def enhance(page, path, **kwargs):
                page.vlm_review_status = 'completed'
                return page
            with patch.dict('os.environ', self.env), patch.object(store, 'get_page', side_effect=get_page), \
                 patch.object(main, 'review_ocr_with_vlm', side_effect=enhance) as review:
                self.assertEqual(self.review(pid)[0], 200)
            self.assertEqual(review.call_args.kwargs.get('extra_suspects'), suspects if current else None)

    def test_health_exposes_vlm_status_without_secret(self):
        with patch.dict('os.environ', {k: '' for k in self.env}):
            self.assertFalse(main.health()['modules']['vlm']['configured'])
        with patch.dict('os.environ', self.env):
            health = main.health()
            self.assertTrue(health['modules']['vlm']['configured'])
            self.assertNotIn(self.env['TCM_VLM_API_KEY'], json.dumps(health, ensure_ascii=False))

    def test_default_upload_and_rerun_stay_offline(self):
        result = self.make_page()
        pid = result['page_id']
        with patch.object(main, 'run_ocr', side_effect=self.ocr):
            status, rerun = self.post(f'/api/pages/{pid}/rerun')
        self.assertEqual(status, 200)
        for value in (result, rerun, main.get_ocr(pid)):
            self.assertEqual(value['vlm_review_status'], 'not_run')
            self.assertIsNone(value['vlm_review_audit'])

    def test_vlm_review_success_updates_blocks_and_reextracts(self):
        pid = self.make_page()['page_id']
        self.assertEqual(self.post(f'/api/pages/{pid}/extract')[0], 200)
        original = main.get_ocr(pid)
        before = original['page']['blocks'][0]['text']
        with patch.dict('os.environ', self.env), patch.object(main, 'review_ocr_with_vlm', side_effect=self.enhanced), \
             patch.object(main, 'extract_all_audited', wraps=main.extract_all_audited) as extract:
            status, result = self.review(pid)
        self.assertEqual(extract.call_count, 0)
        self.assertEqual(status, 200)
        self.assertEqual([result['vlm_review'][k] for k in ('status', 'reviewed', 'applied', 'dose_mutations')], ['completed', 1, 1, 1])
        saved = main.get_ocr(pid)
        self.assertEqual(saved['page']['blocks'][0]['text'], '桂枝三两')
        self.assertEqual(saved['page']['blocks'][0]['text_original'], before)
        self.assertEqual(saved['vlm_review_audit'], result['vlm_review']['audit'])
        self.assertEqual(saved['vlm_review_status'], 'completed')
        self.assertEqual(saved['content_version'], original['content_version'] + 1)
        self.assertEqual(saved['extracted_content_version'], original['extracted_content_version'])
        with patch.object(main, 'extract_all_audited', wraps=main.extract_all_audited) as extract:
            extract_status, _ = self.post(f'/api/pages/{pid}/extract')
        self.assertEqual(extract_status, 200)
        self.assertEqual(extract.call_args.args[0][0].text, '桂枝三两')
        extracted = main.get_ocr(pid)
        self.assertEqual(extracted['extracted_content_version'], extracted['content_version'])
        with patch.object(main, 'run_ocr', side_effect=self.ocr):
            self.assertEqual(self.post(f'/api/pages/{pid}/rerun')[0], 200)
        self.assertEqual(main.get_ocr(pid)['vlm_review_status'], 'not_run')

    def test_pending_review_does_not_write_block(self):
        from ocr.pipeline import _apply_vlm_audit
        from ocr.vlm_review import apply_vlm_guard
        pid = self.make_page()['page_id']
        before = main.get_ocr(pid)['page']['blocks'][0]['text']
        def pending(page, path):
            b = page.blocks[0]
            audit = apply_vlm_guard(b.text, {'after_ocr': b.text + '二錢', 'changed': True,
                                               'needs_review': False, 'confidence': .9})
            audit['block_ref'] = b.block_ref
            _apply_vlm_audit(page.blocks, [audit])
            page.vlm_review_status = 'completed'
            page.vlm_review_audit = [audit]
            return page
        with patch.dict('os.environ', self.env), patch.object(main, 'review_ocr_with_vlm', side_effect=pending):
            status, result = self.review(pid)
        self.assertEqual(status, 200)
        self.assertEqual(result['vlm_review']['pending_manual_review'], 1)
        self.assertEqual(main.get_ocr(pid)['page']['blocks'][0]['text'], before)

    def test_vlm_review_unconfigured_and_failure_preserve_page(self):
        pid = self.make_page()['page_id']
        before = store.get_page(pid)
        with patch.dict('os.environ', {k: '' for k in self.env}):
            self.assertEqual(self.review(pid)[0], 503)
        self.assertEqual(store.get_page(pid), before)
        def failed(page, path):
            page.vlm_review_status = 'failed'
            return page
        with patch.dict('os.environ', self.env):
            for effect, expected in ((failed, 502), (RuntimeError('secret'), 500)):
                with patch.object(main, 'review_ocr_with_vlm', side_effect=effect):
                    self.assertEqual(self.review(pid)[0], expected)
                self.assertEqual(store.get_page(pid), before)
            status, demo = self.post(self.path, {'demo': '1'})
            self.assertEqual(status, 200)
            snapshot = store.get_page(demo['page_id'])
            self.assertEqual(self.review(demo['page_id'])[0], 400)
            self.assertEqual(store.get_page(demo['page_id']), snapshot)
            self.assertEqual(self.review('missing-page')[0], 404)

    def test_vlm_review_concurrent_older_slow_returns_409(self):
        pid = self.make_page()['page_id']
        started, release = threading.Event(), threading.Event()
        def slow(page, path):
            started.set()
            self.assertTrue(release.wait(10))
            return self.enhanced(page, path)
        with patch.dict('os.environ', self.env), patch.object(main, 'review_ocr_with_vlm', side_effect=slow):
            with ThreadPoolExecutor(max_workers=2) as pool:
                old = pool.submit(self.review, pid)
                try:
                    self.assertTrue(started.wait(10))
                    with patch.object(main, 'run_ocr', side_effect=self.ocr):
                        self.assertEqual(self.post(f'/api/pages/{pid}/rerun')[0], 200)
                finally:
                    release.set()
                self.assertEqual(old.result(timeout=10)[0], 409)
        self.assertEqual(main.get_ocr(pid)['vlm_review_status'], 'not_run')
