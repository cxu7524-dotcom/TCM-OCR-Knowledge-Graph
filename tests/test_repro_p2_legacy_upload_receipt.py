"""Acceptance tests for version 9 upload receipts and current receipts."""
import asyncio
from contextlib import closing
import hashlib
import json
from unittest.mock import patch
import unittest

from fastapi import HTTPException
from app import main, store
from tests import test_book_upload_api as fixtures


class LegacyUploadReceiptTests(unittest.TestCase):
    setUp_base = fixtures.BookUploadTests.setUp
    post = fixtures.BookUploadTests.post
    ocr = staticmethod(fixtures.BookUploadTests.ocr)

    @staticmethod
    def legacy_signature(book_id, page_no, raw):
        payload = [book_id, page_no, 'image', hashlib.sha256(raw).hexdigest()]
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()

    def setUp(self):
        self.setUp_base()
        self.other_book = store.create_book('Other book').book_id
        self.cases = [
            ('legacy-book', self.path, {'request_id': 'legacy-book', 'page_no': '1'}, self.book, 1, b'legacy book'),
            ('legacy-plain', '/api/pages', {'request_id': 'legacy-plain'}, '', 0, b'legacy plain'),
        ]
        # Create realistic saved pages and response payloads, then install the exact
        # version 9 receipt table and its independently computed old signatures.
        with patch.object(main, 'run_ocr', side_effect=self.ocr):
            for _, path, fields, _, _, raw in self.cases:
                status, result = self.post(path, {**fields, 'auto_extract': '0'}, raw)
                self.assertEqual(status, 200)
                fields['expected_page_id'] = result['page_id']
        with closing(store.connect()) as conn:
            rows = {row['request_id']: dict(row) for row in conn.execute('SELECT * FROM upload_requests')}
            conn.execute('DROP TABLE upload_requests')
            conn.execute('CREATE TABLE upload_requests (request_id TEXT PRIMARY KEY, signature TEXT NOT NULL, page_id TEXT NOT NULL, response TEXT NOT NULL, deleted INTEGER NOT NULL DEFAULT 0)')
            for rid, _, fields, book, number, raw in self.cases:
                conn.execute('INSERT INTO upload_requests VALUES (?, ?, ?, ?, 0)',
                             (rid, self.legacy_signature(book, number, raw), fields['expected_page_id'], rows[rid]['response']))
            conn.execute("UPDATE schema_meta SET value='9' WHERE key='version'")
            conn.commit()
            self.assertEqual(conn.execute("SELECT value FROM schema_meta WHERE key='version'").fetchone()[0], '9')
            self.assertNotIn('extract_status', [r[1] for r in conn.execute('PRAGMA table_info(upload_requests)')])
        store.init_db()
        store.init_db()
        with closing(store.connect()) as conn:
            self.assertIn('extract_status', [r[1] for r in conn.execute('PRAGMA table_info(upload_requests)')])

    def replay(self, case, auto='0', path=None, raw=None, **overrides):
        _, original_path, fields, _, _, original_raw = case
        params = {k: v for k, v in fields.items() if k != 'expected_page_id'}
        params.update(auto_extract=auto, **overrides)
        return self.post(path or original_path, params, original_raw if raw is None else raw)

    def test_legacy_receipt_replay_book_and_plain_upload_no_new_ocr_or_extract(self):
        count = len(store.list_pages())
        with patch.object(main, 'run_ocr', side_effect=self.ocr) as ocr, \
             patch.object(main, '_extract_page_now', wraps=main._extract_page_now) as extract:
            for case in self.cases:
                for auto in ('0', '1'):
                    with self.subTest(request_id=case[0], auto_extract=auto):
                        status, result = self.replay(case, auto)
                        self.assertEqual(status, 200, result)
                        self.assertEqual(result['page_id'], case[2]['expected_page_id'])
                        self.assertEqual(len(store.list_pages()), count)
            ocr.assert_not_called()
            extract.assert_not_called()
            for case in self.cases:
                page_id = case[2]['expected_page_id']
                status, result = asyncio.run(fixtures.request(f'/api/pages/{page_id}/extract'))
                self.assertEqual(status, 200, result)
                self.assertIsNotNone(store.get_page(page_id)['extracted_content_version'])
            self.assertEqual(extract.call_count, 2)

    def test_legacy_receipt_mismatch_and_deleted_page_rejected(self):
        count = len(store.list_pages())
        for case in self.cases:
            with self.subTest(request_id=case[0], mismatch='file'):
                status, result = self.replay(case, raw=b'different')
                self.assertEqual((status, result['code']), (409, 'request_id_conflict'))
        book_case, plain_case = self.cases
        for case, path, overrides in (
            (book_case, None, {'page_no': '2'}),
            (book_case, f'/api/books/{self.other_book}/pages', {}),
            (plain_case, f'/api/books/{self.other_book}/pages', {'page_no': '1'}),
        ):
            status, result = self.replay(case, path=path, **overrides)
            self.assertEqual((status, result['code']), (409, 'request_id_conflict'))
        self.assertEqual(len(store.list_pages()), count)
        for case in self.cases:
            store.delete_page(case[2]['expected_page_id'])
            remaining = len(store.list_pages())
            status, result = self.replay(case)
            self.assertEqual((status, result['code']), (409, 'upload_deleted'))
            self.assertEqual(len(store.list_pages()), remaining)
            self.assertIsNone(store.get_page(case[2]['expected_page_id']))

    def test_new_receipt_coexists_with_legacy_and_checks_auto_extract_and_503_recovery(self):
        with patch.object(main, 'run_ocr', side_effect=self.ocr) as ocr:
            for path, fields in ((self.path, {'request_id': 'new-book', 'page_no': '2'}),
                                 ('/api/pages', {'request_id': 'new-plain'})):
                fields['auto_extract'] = '0'
                status, first = self.post(path, fields, b'new image')
                self.assertEqual(status, 200, first)
                status, replay = self.post(path, fields, b'new image')
                self.assertEqual(status, 200, replay)
                self.assertEqual(replay['page_id'], first['page_id'])
                status, conflict = self.post(path, {**fields, 'auto_extract': '1'}, b'new image')
                self.assertEqual((status, conflict['code']), (409, 'request_id_conflict'))
            self.assertEqual(ocr.call_count, 2)
            ocr.reset_mock()
            original = main._extract_page_now
            with patch.object(main, '_extract_page_now') as extract:
                # Invoke the real extractor on the second call.
                extract.side_effect = lambda *a, **kw: (_ for _ in ()).throw(HTTPException(503, 'temporary failure')) if extract.call_count == 1 else original(*a, **kw)
                fields = {'request_id': 'new-recover', 'page_no': '3', 'auto_extract': '1'}
                status, failed = self.post(self.path, fields, b'recovery image')
                self.assertEqual(status, 503, failed)
                status, recovered = self.post(self.path, fields, b'recovery image')
                self.assertEqual(status, 200, recovered)
                self.assertEqual(recovered['page_id'], failed['page_id'])
                self.assertEqual(ocr.call_count, 1)
                self.assertEqual(extract.call_count, 2)
                self.assertEqual(recovered['extract_status'], 'succeeded')
        with closing(store.connect()) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM upload_requests').fetchone()[0], 5)


if __name__ == '__main__':
    unittest.main()
