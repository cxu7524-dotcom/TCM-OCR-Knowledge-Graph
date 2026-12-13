# -*- coding: utf-8 -*-
from contextlib import closing
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from app import store
from app.config import CONFIG
from app.schemas import Block, Entity, OCRResult, Triple


class Step1StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        paths = replace(CONFIG.paths, root=root, data_dir=root / 'data', samples_dir=root / 'samples',
                        annotation_dir=root / 'annotation', demo_dir=root / 'demo', uploads_dir=root / 'uploads',
                        store_dir=root / 'store', reports_dir=root / 'reports', db_path=root / 'store' / 'test.sqlite3',
                        web_dir=root / 'web', eval_dir=root / 'eval', imports_dir=root / 'store' / 'imports')
        for name, value in [('PATHS', paths), ('CONFIG', replace(CONFIG, paths=paths))]:
            patcher = mock.patch.object(store, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        paths.ensure_dirs()
        store.init_db()

    def ocr(self, page='p1', text='原文'):
        return OCRResult(page_id=page, image_path='image.png', source_hash='hash-' + text,
                         blocks=[Block(page_id=page, line_id='l1', block_ref=page + ':l1', text=text)])

    def publish(self, page='p1', *, empty=False, **kwargs):
        snapshot = store.get_page_extraction_snapshot(page)
        return store.save_page_extraction(
            page, identity_token=snapshot['identity_token'], expected_content_version=snapshot['content_version'],
            entities=[] if empty else [Entity(page_id=page, name='当归', type='药物')],
            triples=[] if empty else [Triple(page_id=page, head='当归', relation='性味', tail='甘')],
            unresolved=[], formula_extraction={'formulas': [] if empty else [{'name': '方剂'}]},
            extraction_meta={'status': 'completed'}, **kwargs)

    def test_v7_migration_backfills_existing_results(self):
        for page in ('entity', 'formula', 'empty', 'ocr'):
            store.save_ocr_page(self.ocr(page))
        with closing(store.connect()) as conn, conn:
            conn.execute("UPDATE schema_meta SET value='7' WHERE key='version'")
            conn.execute("UPDATE pages SET content_version=3,extraction_meta=? WHERE page_id='empty'", (json.dumps({'status': 'completed'}),))
            conn.execute("INSERT INTO entities(page_id,name,fingerprint) VALUES('entity','当归','legacy')")
            conn.execute("INSERT INTO formula_extractions(page_id,payload) VALUES('formula','{}')")
            conn.execute('ALTER TABLE pages DROP COLUMN extracted_content_version')
            conn.execute('ALTER TABLE pages DROP COLUMN extraction_deps')
        store.init_db()
        with closing(store.connect()) as conn, conn:
            versions = {r['page_id']: r['extracted_content_version'] for r in conn.execute('SELECT page_id,extracted_content_version FROM pages')}
            self.assertEqual(conn.execute("SELECT value FROM schema_meta WHERE key='version'").fetchone()[0], store.SCHEMA_VERSION)
            self.assertEqual(conn.execute("SELECT name FROM entities WHERE page_id='entity'").fetchone()[0], '当归')
        self.assertEqual(versions, {'entity': 1, 'formula': 1, 'empty': 3, 'ocr': None})

    def test_ocr_preserves_extraction_and_protects_collation(self):
        result = store.save_ocr_page(self.ocr())
        self.assertEqual((result['content_version'], result['extracted_content_version']), (1, None))
        page = store.get_page('p1')
        self.assertIsNone(page['extraction'])
        self.assertEqual((page['entities'], page['triples'], page['unresolved'], page['formula_extraction']), ([], [], [], None))
        self.publish()
        old = store.get_page('p1')
        updated = store.save_ocr_page(self.ocr(text='改字'))
        self.assertEqual((updated['content_version'], updated['extracted_content_version']), (2, 1))
        current = store.get_page('p1')
        for key in ('entities', 'triples', 'formula_extraction'):
            self.assertEqual(current[key], old[key])
        self.assertEqual(current['page']['blocks'][0]['text'], '改字')
        store.save_collation_text('p1', self.ocr(text='校勘'), {'base_version': 2})
        with self.assertRaises(store.BookValidationError) as error:
            store.save_ocr_page(self.ocr())
        self.assertEqual(error.exception.code, 'collation_protected')

    def test_collation_and_vlm_preserve_extraction(self):
        store.save_ocr_page(self.ocr())
        self.publish()
        old = store.get_page('p1')
        result = store.save_collation_text('p1', self.ocr(text='校勘'), {'base_version': 1})
        self.assertEqual((result['content_version'], result['extracted_content_version']), (2, 1))
        unchanged = store.save_vlm_review_text('p1', self.ocr(text='校勘'), expected_content_version=2)
        self.assertFalse(unchanged['text_changed'])
        self.assertEqual(unchanged['content_version'], 2)
        changed = store.save_vlm_review_text('p1', self.ocr(text='复核'), expected_content_version=2)
        self.assertEqual((changed['text_changed'], changed['content_version'], changed['extracted_content_version']), (True, 3, 1))
        current = store.get_page('p1')
        for key in ('entities', 'triples', 'formula_extraction'):
            self.assertEqual(current[key], old[key])
        self.assertEqual(current['page']['blocks'][0]['text'], '复核')

    def test_atomic_publication_and_empty_success(self):
        store.save_ocr_page(self.ocr('previous'))
        store.save_ocr_page(self.ocr())
        self.publish()
        initial = store.get_page('p1')
        snap = store.get_page_extraction_snapshot('p1')
        dep = store.get_page_extraction_snapshot('previous')
        dependency = {k: dep[k] for k in ('page_id', 'identity_token', 'content_version', 'book_id', 'page_no')}
        arguments = dict(identity_token=snap['identity_token'], expected_content_version=1, entities=[], triples=[], unresolved=[], formula_extraction={'formulas': []}, extraction_meta={})
        store.save_vlm_review_text('p1', self.ocr(text='更新'))
        with self.assertRaises(store.BookValidationError) as error:
            store.save_page_extraction('p1', **arguments)
        self.assertEqual(error.exception.code, 'extraction_stale')
        arguments['expected_content_version'] = 2
        store.save_vlm_review_text('previous', self.ocr('previous', '更新'))
        with self.assertRaises(store.BookValidationError) as error:
            store.save_page_extraction('p1', dependency_versions=[dependency], **arguments)
        self.assertEqual(error.exception.code, 'extraction_dependency_stale')
        with closing(store.connect()) as conn, conn:
            conn.execute("UPDATE pages SET identity_token='new-identity' WHERE page_id='p1'")
        with self.assertRaises(store.BookValidationError) as error:
            store.save_page_extraction('p1', **arguments)
        self.assertEqual(error.exception.code, 'extraction_page_changed')
        current = store.get_page('p1')
        for key in ('entities', 'triples', 'formula_extraction', 'extracted_content_version'):
            self.assertEqual(current[key], initial[key])
        with closing(store.connect()) as conn, conn:
            conn.execute("UPDATE pages SET needs_recompute=1 WHERE page_id='p1'")
        self.publish(empty=True)
        current = store.get_page('p1')
        self.assertEqual(current['extracted_content_version'], current['content_version'])
        self.assertFalse(current['needs_recompute'])
        self.assertEqual(current['entities'], [])

    def test_deleted_and_recreated_page_rejects_old_identity(self):
        store.save_ocr_page(self.ocr())
        old = store.get_page_extraction_snapshot('p1')
        with closing(store.connect()) as conn, conn:
            conn.execute("DELETE FROM pages WHERE page_id='p1'")
        store.save_ocr_page(self.ocr())
        self.publish()
        before = store.get_page('p1')
        with self.assertRaises(store.BookValidationError) as error:
            store.save_page_extraction('p1', identity_token=old['identity_token'], expected_content_version=1,
                                       entities=[], triples=[], unresolved=[], formula_extraction={}, extraction_meta={})
        self.assertEqual(error.exception.code, 'extraction_page_changed')
        after = store.get_page('p1')
        for key in ('entities', 'triples', 'formula_extraction', 'extracted_content_version'):
            self.assertEqual(after[key], before[key])

    def test_import_saved_page_survives_retry(self):
        book = store.create_book('测试书')
        job = store.create_staged_import(source_kind='zip', filename='test.zip', storage_path='', total_source_pages=1)
        activated = store.activate_import_job(job.job_id, book_id=book.book_id, page_range='1', dpi=150, selected_items=[{'source_page_no': 1}], auto_extract=False)
        self.assertFalse(activated['job'].auto_extract)
        item = store.claim_next_import_item(job.job_id)['item']
        saved = store.record_import_item_ocr_saved(job.job_id, item.item_id, page_id='p1', target_page_no=7)['item']
        self.assertEqual((saved.page_id, saved.target_page_no), ('p1', 7))
        failed = store.finish_import_item(job.job_id, item.item_id, succeeded=False, failure_stage='extract')['item']
        self.assertEqual((failed.page_id, failed.target_page_no, failed.failure_stage), ('p1', 7, 'extract'))
        store.update_import_job_action(job.job_id, 'retry_failed')
        result = store.get_import_job(job.job_id)
        self.assertFalse(result['job'].auto_extract)
        self.assertEqual((result['items'][0].page_id, result['items'][0].target_page_no), ('p1', 7))
