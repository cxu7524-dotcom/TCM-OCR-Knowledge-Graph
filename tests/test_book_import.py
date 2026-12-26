# -*- coding: utf-8 -*-
import asyncio
import io
import json
import random
import sqlite3
import stat
import struct
import tempfile
import unittest
import zipfile
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image

from app import book_import, main, store
from app.config import CONFIG


class IsolatedPathsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        paths = replace(CONFIG.paths, root=self.root, data_dir=self.root / 'data',
                        samples_dir=self.root / 'samples', annotation_dir=self.root / 'annotation',
                        demo_dir=self.root / 'demo', uploads_dir=self.root / 'uploads',
                        store_dir=self.root / 'store', reports_dir=self.root / 'reports',
                        db_path=self.root / 'store' / 'test.sqlite3', web_dir=self.root / 'web',
                        eval_dir=self.root / 'eval', imports_dir=self.root / 'store' / 'imports')
        self.paths = paths
        for target, name, value in ((store, 'PATHS', paths),
                                    (store, 'CONFIG', replace(CONFIG, paths=paths)),
                                    (book_import, 'CONFIG', replace(CONFIG, paths=paths))):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        paths.ensure_dirs()


class BookImportEngineTests(IsolatedPathsTest):
    def zip_file(self, entries):
        path = self.root / 'source.zip'
        with zipfile.ZipFile(path, 'w') as archive:
            for name, data in entries:
                archive.writestr(name, data)
        return path

    def inspect(self, path):
        return book_import.inspect_zip(path, max_single_bytes=2_000_000, max_total_bytes=4_000_000)

    def pdf_file(self, pages=3, noise=False):
        path = self.root / 'source.pdf'
        if noise:
            rng = random.Random(42)
            image = Image.frombytes('RGB', (800, 800), rng.randbytes(800 * 800 * 3))
        else:
            image = Image.new('RGB', (80, 100), 'white')
        extra = [image.copy() for _ in range(pages - 1)]
        try:
            image.save(path, 'PDF', save_all=True, append_images=extra, resolution=72)
        finally:
            image.close()
            for page in extra:
                page.close()
        return path

    def require_pdf(self):
        if not book_import.pdf_backend_status()['ready']:
            self.skipTest('当前环境没有安装 PDF 渲染依赖')

    def test_page_ranges(self):
        parse = book_import.parse_page_range
        for spec in (None, '', '  '):
            self.assertEqual(parse(spec, 3, max_pages=3), [1, 2, 3])
        with self.assertRaisesRegex(ValueError, '分段'):
            parse(None, 21, max_pages=20)
        self.assertEqual(parse('50', 60, max_pages=30), [50])
        self.assertEqual(parse('1-20', 60, max_pages=30), list(range(1, 21)))
        self.assertEqual(parse('30-45，50', 60, max_pages=30), list(range(30, 46)) + [50])
        self.assertEqual(parse('3,1-3，2', 60, max_pages=4), [1, 2, 3])
        for spec in ('0', '61', '20-10', 'abc', '1--3', '1-3,5-7'):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                parse(spec, 60, max_pages=5)

    def test_natural_sort(self):
        names = ['页2_page10.png', '页10_page1.png', '页2_page2.png', 'page_10.png', 'page_2.png']
        ordered = sorted(names, key=book_import.natural_sort_key)
        self.assertLess(ordered.index('page_2.png'), ordered.index('page_10.png'))
        self.assertLess(ordered.index('页2_page2.png'), ordered.index('页2_page10.png'))
        self.assertLess(ordered.index('页2_page10.png'), ordered.index('页10_page1.png'))

    def test_zip_unsafe_paths_and_symlink(self):
        for name in ('../evil.png', '/abs.png', 'C:\\evil.png'):
            with self.subTest(name=name):
                path = self.zip_file([(name, '内容'.encode('utf-8'))])
                with self.assertRaisesRegex(ValueError, '不安全'):
                    self.inspect(path)
                with self.assertRaisesRegex(ValueError, '不安全'):
                    book_import.extract_zip_image(path, name, max_single_bytes=100)
        link = zipfile.ZipInfo('link.png')
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        path = self.zip_file([(link, b'target')])
        with self.assertRaisesRegex(ValueError, '符号链接'):
            self.inspect(path)
        with self.assertRaisesRegex(ValueError, '符号链接'):
            book_import.extract_zip_image(path, 'link.png', max_single_bytes=100)

    def test_zip_encryption(self):
        path = self.zip_file([('page.png', '内容'.encode('utf-8'))])
        raw = bytearray(path.read_bytes())
        local = raw.index(b'PK\x03\x04')
        central = raw.index(b'PK\x01\x02')
        for offset in (local + 6, central + 8):
            struct.pack_into('<H', raw, offset, struct.unpack_from('<H', raw, offset)[0] | 1)
        path.write_bytes(raw)
        for operation in (lambda: self.inspect(path),
                          lambda: book_import.extract_zip_image(path, 'page.png', max_single_bytes=100)):
            with self.assertRaisesRegex(ValueError, '不支持加密 ZIP 压缩包，请解密后重新上传'):
                operation()

    def test_zip_stream_limit_with_forged_size(self):
        path = self.zip_file([('page.png', b'x' * 150000)])
        raw = bytearray(path.read_bytes())
        struct.pack_into('<I', raw, raw.index(b'PK\x03\x04') + 22, 1)
        struct.pack_into('<I', raw, raw.index(b'PK\x01\x02') + 24, 1)
        path.write_bytes(raw)
        # 标准库会按伪造的大小截断读取；模拟底层返回超长流以验证消费端的独立限制。
        class 测试流(io.BytesIO):
            def __init__(self):
                super().__init__(b'x' * 150000)
                self.读取大小 = []

            def read(self, size=-1):
                self.读取大小.append(size)
                return super().read(size)

        stream = 测试流()
        with mock.patch.object(zipfile.ZipFile, 'open', return_value=stream) as opened:
            with self.assertRaisesRegex(ValueError, '解压后超过'):
                book_import.extract_zip_image(path, 'page.png', max_single_bytes=70000)
        self.assertEqual(opened.call_count, 1)
        self.assertEqual(stream.读取大小, [65536, 65536])

    def test_zip_skipped_and_gbk_names(self):
        path = self.zip_file([('page_10.png', b'x'), ('page_2.png', b'x'),
                              ('__MACOSX/._a.png', b'x'), ('.DS_Store', b'x'), ('readme.txt', b'x')])
        result = self.inspect(path)
        self.assertEqual([i['source_label'] for i in result['items']], ['page_2.png', 'page_10.png'])
        self.assertEqual(result['skipped_count'], 3)
        self.assertCountEqual(result['skipped_samples'], ['__MACOSX/._a.png', '.DS_Store', 'readme.txt'])
        path = self.zip_file([('aaaa2.png', b'x'), ('aaaa10.png', b'x')])
        raw = path.read_bytes().replace(b'aaaa2.png', '中药2.png'.encode('gbk')).replace(
            b'aaaa10.png', '中药10.png'.encode('gbk'))
        path.write_bytes(raw)
        result = self.inspect(path)
        self.assertEqual([i['source_label'] for i in result['items']], ['中药2.png', '中药10.png'])

    def test_pdf_inspection_and_render_release_handles(self):
        self.require_pdf()
        path = self.pdf_file()
        self.assertEqual(book_import.inspect_pdf(path)['total_source_pages'], 3)
        path.unlink()
        path = self.pdf_file()
        raw, suffix = book_import.render_pdf_page(path, 2)
        self.assertIn(suffix, ('.png', '.jpg'))
        with Image.open(io.BytesIO(raw)) as image:
            image.verify()
        path.unlink()

    def test_pdf_adaptive_encoding(self):
        self.require_pdf()
        path = self.pdf_file(pages=1, noise=True)
        raw, suffix = book_import.render_pdf_page(path, 1, dpi=300, max_side_px=1500, max_bytes=180000)
        self.assertEqual(suffix, '.jpg')
        self.assertLessEqual(len(raw), 180000)
        with Image.open(io.BytesIO(raw)) as image:
            image.verify()
        path.unlink()

    def test_pdf_backend_unavailable(self):
        with mock.patch.object(book_import, '_backend', return_value=(None, None)):
            self.assertFalse(book_import.pdf_backend_status()['ready'])
            for operation in (lambda: book_import.inspect_pdf(self.root / 'x.pdf'),
                              lambda: book_import.render_pdf_page(self.root / 'x.pdf', 1)):
                with self.assertRaises(book_import.PdfBackendUnavailableError):
                    operation()

    def test_cleanup_boundaries(self):
        root = self.paths.imports_dir
        child = root / 'job'
        child.mkdir()
        outside = self.root / 'outside'
        outside.mkdir()
        self.assertFalse(book_import.cleanup_dir(root, allowed_root=root))
        self.assertFalse(book_import.cleanup_dir(outside, allowed_root=root))
        self.assertTrue(book_import.cleanup_dir(child, allowed_root=root))
        self.assertTrue(outside.exists())
        self.assertFalse(child.exists())


class BookImportStoreTests(IsolatedPathsTest):
    def stage(self, name, count=2):
        directory = self.paths.imports_dir / name
        directory.mkdir()
        source = directory / 'source.zip'
        source.write_bytes('测试'.encode('utf-8'))
        items = [{'source_page_no': n, 'source_label': f'第{n}页', 'member_name': f'{n}.png'}
                 for n in range(1, count + 1)]
        job = store.create_staged_import(source_kind='zip', filename=source.name, storage_path=str(source),
                                         total_source_pages=count, stage_items=items, job_id=name)
        return job, items, directory

    def active(self, name='job', count=2):
        book = store.create_book('测试书')
        job, items, directory = self.stage(name, count)
        result = store.activate_import_job(job.job_id, book_id=book.book_id, page_range='', dpi=200,
                                           selected_items=items)
        return book, result, directory

    def age_item(self, item_id):
        old = (datetime.now() - timedelta(seconds=180)).strftime('%Y-%m-%d %H:%M:%S')
        with closing(store.connect()) as conn, conn:
            conn.execute('UPDATE book_import_items SET updated_at=? WHERE item_id=?', (old, item_id))

    def test_migration_from_version_6_preserves_data(self):
        with closing(sqlite3.connect(self.paths.db_path)) as conn, conn:
            conn.executescript("""
                CREATE TABLE schema_meta(key TEXT PRIMARY KEY, value TEXT);
                INSERT INTO schema_meta VALUES('version','6');
                CREATE TABLE books(book_id TEXT PRIMARY KEY, title TEXT NOT NULL DEFAULT '',
                    description TEXT NOT NULL DEFAULT '', author TEXT NOT NULL DEFAULT '',
                    dynasty TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL DEFAULT '', knowledge_revision INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE pages(page_id TEXT PRIMARY KEY, book_id TEXT DEFAULT '',
                    page_no INTEGER DEFAULT 0, image_path TEXT, created_at TEXT NOT NULL);
                INSERT INTO books(book_id,title,author) VALUES('old','旧书','作者');
                INSERT INTO pages(page_id,book_id,page_no,image_path,created_at)
                    VALUES('page','old',3,'old.png','旧时间');
            """)
        store.init_db()
        with closing(sqlite3.connect(self.paths.db_path)) as conn:
            self.assertEqual(conn.execute("SELECT value FROM schema_meta WHERE key='version'").fetchone()[0], store.SCHEMA_VERSION)
            objects = {row[0] for row in conn.execute('SELECT name FROM sqlite_master')}
            self.assertTrue({'book_generations', 'page_layouts', 'book_import_jobs', 'book_import_items', 'ix_import_jobs_book',
                             'ix_import_items_job'} <= objects)
            self.assertEqual(conn.execute('SELECT book_id,title,author FROM books').fetchone(), ('old', '旧书', '作者'))
            self.assertEqual(conn.execute('SELECT page_id,book_id,page_no,image_path,created_at FROM pages').fetchone(),
                             ('page', 'old', 3, 'old.png', '旧时间'))

    def test_stage_activate_and_cleanup_orphan(self):
        book, active, directory = self.active()
        self.assertTrue(directory.exists())
        self.assertEqual([item.target_page_no for item in active['items']], [0, 0])
        orphan, _, orphan_dir = self.stage('orphan')
        self.assertEqual(store.get_staged_import_manifest(orphan.job_id)['job'].status, 'staged')
        old = (datetime.now() - timedelta(hours=25)).strftime('%Y-%m-%d %H:%M:%S')
        with closing(store.connect()) as conn, conn:
            conn.execute('UPDATE book_import_jobs SET updated_at=? WHERE job_id=?', (old, orphan.job_id))
        self.stage('new')
        self.assertIsNone(store.get_staged_import_manifest(orphan.job_id))
        self.assertFalse(orphan_dir.exists())
        self.assertEqual(active['job'].book_id, book.book_id)

    def test_order_completion_and_idempotency(self):
        _, active, _ = self.active()
        job_id = active['job'].job_id
        for number in (1, 2):
            claim = store.claim_next_import_item(job_id)
            self.assertEqual(claim['item'].source_page_no, number)
            result = store.finish_import_item(job_id, claim['item'].item_id, succeeded=True,
                                              page_id=f'p{number}', target_page_no=number)
            self.assertEqual((result['item'].page_id, result['item'].target_page_no), (f'p{number}', number))
            self.assertTrue(store.claim_next_import_item(job_id, item_id=claim['item'].item_id)['already_succeeded'])
        self.assertEqual(result['job'].status, 'completed')
        self.assertTrue(store.claim_next_import_item(job_id)['done'])

    def test_pause_resume(self):
        _, active, _ = self.active()
        job_id = active['job'].job_id
        store.update_import_job_action(job_id, 'pause')
        with self.assertRaises(store.BookValidationError) as caught:
            store.claim_next_import_item(job_id)
        self.assertEqual(caught.exception.code, 'import_job_paused')
        store.update_import_job_action(job_id, 'resume')
        self.assertEqual(store.claim_next_import_item(job_id)['item'].status, 'processing')

    def test_stale_recovery_on_read(self):
        for mode in ('get', 'list'):
            with self.subTest(mode=mode):
                book, active, _ = self.active(mode)
                job_id = active['job'].job_id
                item = store.claim_next_import_item(job_id)['item']
                self.age_item(item.item_id)
                if mode == 'get':
                    result = store.get_import_job(job_id)
                    self.assertEqual(result['job'].status, 'paused')
                    self.assertEqual(result['items'][0].status, 'pending')
                else:
                    self.assertEqual(store.list_book_imports(book.book_id)[0].status, 'paused')
                    self.assertEqual(store.get_import_job(job_id)['items'][0].status, 'pending')

    def test_stale_recovery_direct_claim_and_paused(self):
        _, active, _ = self.active()
        job_id = active['job'].job_id
        item = store.claim_next_import_item(job_id)['item']
        self.age_item(item.item_id)
        result = store.claim_next_import_item(job_id)
        self.assertEqual(result['item'].item_id, item.item_id)
        self.assertEqual((result['item'].status, result['job'].status), ('processing', 'running'))
        store.update_import_job_action(job_id, 'pause')
        self.age_item(item.item_id)
        with self.assertRaises(store.BookValidationError) as caught:
            store.claim_next_import_item(job_id)
        self.assertEqual(caught.exception.code, 'import_job_paused')

    def test_failure_and_retry(self):
        _, active, _ = self.active()
        job_id = active['job'].job_id
        first = store.claim_next_import_item(job_id)['item']
        store.finish_import_item(job_id, first.item_id, succeeded=False, error='识别失败')
        second = store.claim_next_import_item(job_id)['item']
        result = store.finish_import_item(job_id, second.item_id, succeeded=True, page_id='p2', target_page_no=2)
        self.assertEqual(result['job'].status, 'completed_with_errors')
        retry = store.update_import_job_action(job_id, 'retry_failed')
        self.assertEqual(retry['items'][0].status, 'pending')
        item = store.claim_next_import_item(job_id)['item']
        self.assertEqual(item.item_id, first.item_id)
        result = store.finish_import_item(job_id, item.item_id, succeeded=True, page_id='p1', target_page_no=1)
        self.assertEqual(result['job'].status, 'completed')

    def test_cancel_delete_job_and_delete_book_cleanup(self):
        book, active, directory = self.active('cancel')
        job_id = active['job'].job_id
        result = store.update_import_job_action(job_id, 'cancel')
        self.assertEqual(result['job'].status, 'cancelled')
        self.assertTrue(all(item.status == 'skipped' for item in result['items']))
        self.assertFalse(directory.exists())
        store.delete_import_job(job_id)
        self.assertIsNone(store.get_import_job(job_id))
        _, active2, directory2 = self.active('delete')
        store.delete_import_job(active2['job'].job_id)
        self.assertFalse(directory2.exists())
        book3, active3, directory3 = self.active('book')
        store.delete_book(book3.book_id)
        self.assertFalse(directory3.exists())
        self.assertIsNone(store.get_import_job(active3['job'].job_id))
        with closing(store.connect()) as conn:
            for job in (job_id, active2['job'].job_id, active3['job'].job_id):
                self.assertEqual(conn.execute('SELECT COUNT(*) FROM book_import_items WHERE job_id=?', (job,)).fetchone()[0], 0)
        self.assertIsNotNone(book.book_id)


class BookImportApiTests(IsolatedPathsTest):
    def setUp(self):
        super().setUp()
        config = replace(main.CONFIG, paths=self.paths,
                         llm=replace(main.CONFIG.llm, extract_backend='rules'))
        self.enterContext(mock.patch.object(main, 'CONFIG', config))
        self.enterContext(mock.patch.object(main, '_STATE', dict(main._STATE)))
        main._STATE.update(page_id=None, ocr=None, graph=None, last_ingest=None)
        self.enterContext(mock.patch.object(main, 'export_graph_json'))
        self.enterContext(mock.patch.object(main, 'kick_rebuild'))
        self.adapter_patch = mock.patch.object(main, '_check_ocr_adapter')
        self.adapter_patch.start()
        self.addCleanup(self.adapter_patch.stop)
        self.ocr_mock = self.enterContext(mock.patch.object(main, 'run_ocr', side_effect=self.ocr))
        store.init_db()

    @staticmethod
    def ocr(path, page_id):
        result = main.run_demo(page_id)
        result.image_path, result.is_demo, result.model_loaded = path, False, True
        return result

    async def asgi_request(self, method, path, payload=None, upload=None):
        headers = []
        if upload is not None:
            filename, content = upload
            boundary = 'book-import-test-boundary'
            body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                    f'filename="{filename}"\r\nContent-Type: application/octet-stream\r\n\r\n').encode()
            body += content + f'\r\n--{boundary}--\r\n'.encode()
            headers.append((b'content-type', f'multipart/form-data; boundary={boundary}'.encode()))
        else:
            body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else b''
            headers.append((b'content-type', b'application/json'))
        sent, messages = False, []

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {'type': 'http.request', 'body': body, 'more_body': False}
            return {'type': 'http.disconnect'}

        async def send(message):
            messages.append(message)

        scope = {'type': 'http', 'asgi': {'version': '3.0', 'spec_version': '2.4'},
                 'http_version': '1.1', 'method': method, 'scheme': 'http', 'path': path,
                 'raw_path': path.encode(), 'query_string': b'', 'headers': headers,
                 'server': ('test', 80), 'client': ('test', 1), 'root_path': ''}
        await main.app(scope, receive, send)
        return messages[0]['status'], json.loads(b''.join(m.get('body', b'') for m in messages))

    def request(self, method, path, payload=None, upload=None):
        return asyncio.run(self.asgi_request(method, path, payload, upload))

    @staticmethod
    def image_bytes():
        output = io.BytesIO()
        with Image.new('RGB', (80, 100), 'white') as image:
            image.save(output, format='PNG')
        return output.getvalue()

    def archive(self, names=('page_1.png', 'page_2.png')):
        output = io.BytesIO()
        with zipfile.ZipFile(output, 'w') as archive:
            for name in names:
                archive.writestr(name, self.image_bytes() if name.endswith('.png') else b'ignored')
        return output.getvalue()

    def stage(self, content=None, filename='test.zip'):
        status, result = self.request('POST', '/api/books/import/stage',
                                      upload=(filename, self.archive() if content is None else content))
        self.assertEqual(status, 200, result)
        return result

    def start(self, stage=None, **kwargs):
        stage = stage or self.stage()
        status, result = self.request('POST', '/api/books/import/start',
                                      {'stage_id': stage['stage_id'], 'title': '测试古籍', **kwargs})
        self.assertEqual(status, 200, result)
        book_id, job_id = result['book']['book_id'], result['job']['job_id']
        return result, f'/api/books/{book_id}/imports/{job_id}', book_id, job_id

    def next_page(self, path):
        status, result = self.request('POST', path + '/next')
        self.assertEqual(status, 200, result)
        return result

    def assert_no_import_files(self):
        self.assertEqual(list(self.paths.imports_dir.iterdir()), [])

    def assert_chinese(self, value):
        self.assertRegex(value, r'[\u4e00-\u9fff]')

    def test_health_reports_import_capabilities(self):
        status, result = self.request('GET', '/api/health')
        self.assertEqual(status, 200)
        info = result['modules']['book_import']
        self.assertTrue({'ready', 'backend', 'zip_ready', 'max_archive_upload_mb',
                         'max_import_pages'} <= info.keys())
        self.assertTrue(info['zip_ready'])
        self.assertEqual(info['max_archive_upload_mb'], main.CONFIG.server.max_archive_upload_mb)
        self.assertEqual(info['max_import_pages'], main.CONFIG.server.max_import_pages)

    def test_stage_size_empty_and_suffix_validation(self):
        config = replace(main.CONFIG, server=replace(main.CONFIG.server, max_archive_upload_mb=1))
        with mock.patch.object(main, 'CONFIG', config):
            status, result = self.request('POST', '/api/books/import/stage',
                                          upload=('large.zip', b'x' * (1024 * 1024 + 1)))
        self.assertEqual(status, 413)
        self.assert_chinese(result['detail'])
        self.assert_no_import_files()
        for filename, data in (('empty.zip', b''), ('bad.txt', b'data')):
            with self.subTest(filename=filename):
                status, result = self.request('POST', '/api/books/import/stage', upload=(filename, data))
                self.assertEqual(status, 400)
                self.assert_chinese(result['detail'])
                self.assert_no_import_files()

    def test_zip_import_natural_order_and_knowledge(self):
        names = ('__MACOSX/._hidden.png', '.DS_Store', 'readme.txt',
                 'page_10.png', 'page_2.png', 'page_1.png')
        stage = self.stage(self.archive(names), 'ancient.zip')
        ordered = ['page_1.png', 'page_2.png', 'page_10.png']
        self.assertEqual([item['source_label'] for item in stage['preview_items']], ordered)
        self.assertEqual((stage['skipped_count'], stage['suggested_title']), (3, 'ancient'))
        _, path, book, job = self.start(stage)
        results = [self.next_page(path) for _ in ordered]
        self.assertEqual([r['item']['source_label'] for r in results], ordered)
        self.assertEqual([p['page_no'] for p in store.list_pages(book)], [1, 2, 3])
        self.assertEqual(results[-1]['job']['status'], 'completed')
        self.assertEqual(results[-1]['book_summary']['page_count'], 3)
        status, knowledge = self.request('GET', f'/api/books/{book}/knowledge')
        self.assertEqual(status, 200)
        self.assertEqual(knowledge['stats']['page_count'], 3)
        self.assertFalse((self.paths.imports_dir / job).exists())

    def test_append_archive_to_existing_book(self):
        book = store.create_book('原书').book_id
        store.save_ocr_page(self.ocr('', 'original'), book_id=book, page_no=8)
        _, path, target, _ = self.start(book_id=book, title='', whole_book=True, auto_extract=False)
        self.assertEqual(target, book)
        for number in (9, 10):
            result = self.next_page(path)
            self.assertTrue(result['ok'], result)
            self.assertEqual(result['item']['target_page_no'], number)
        self.assertEqual([(b.book_id, b.title) for b in store.list_books()], [(book, '原书')])
        pages = store.list_pages(book)
        self.assertEqual([p['page_no'] for p in pages], [8, 9, 10])
        self.assertEqual(pages[0]['page_id'], 'original')

    def test_stage_rejects_encrypted_and_unsafe_zip(self):
        encrypted = bytearray(self.archive(('page_1.png',)))
        for offset in (encrypted.index(b'PK\x03\x04') + 6, encrypted.index(b'PK\x01\x02') + 8):
            struct.pack_into('<H', encrypted, offset, struct.unpack_from('<H', encrypted, offset)[0] | 1)
        for data in (bytes(encrypted), self.archive(('../escape.png',))):
            with self.subTest(data=data[:20]):
                status, result = self.request('POST', '/api/books/import/stage', upload=('bad.zip', data))
                self.assertEqual(status, 400)
                self.assert_chinese(result['detail'])
                self.assert_no_import_files()

    def test_pdf_selected_pages_and_unlocked_cleanup(self):
        if not book_import.pdf_backend_status()['ready']:
            self.skipTest('未安装 PDF 渲染后端')
        output = io.BytesIO()
        pages = [Image.new('RGB', (80, 100), color) for color in ('white', 'gray', 'silver')]
        try:
            pages[0].save(output, 'PDF', save_all=True, append_images=pages[1:], resolution=72)
        finally:
            for page in pages:
                page.close()
        stage = self.stage(output.getvalue(), 'book.pdf')
        active, path, book, job = self.start(stage, page_range='2-3', dpi=200)
        self.assertEqual([item['target_page_no'] for item in active['items']], [0, 0])
        results = [self.next_page(path) for _ in range(2)]
        self.assertEqual([r['item']['source_page_no'] for r in results], [2, 3])
        self.assertEqual(len(store.list_pages(book)), 2)
        self.assertEqual(results[-1]['book_summary']['page_count'], 2)
        self.assertEqual(self.request('GET', f'/api/books/{book}/knowledge')[1]['stats']['page_count'], 2)
        self.assertEqual(results[-1]['job']['status'], 'completed')
        self.assertFalse((self.paths.imports_dir / job).exists())

    def test_pause_resume_and_idempotent_item(self):
        _, path, book, _ = self.start()
        self.assertEqual(self.request('PATCH', path, {'action': 'pause'})[0], 200)
        status, result = self.request('POST', path + '/next')
        self.assertEqual((status, result['code']), (409, 'import_job_paused'))
        self.assertEqual(self.request('PATCH', path, {'action': 'resume'})[0], 200)
        first = self.next_page(path)
        item_id = first['item']['item_id']
        status, replay = self.request('POST', f'{path}/items/{item_id}/process')
        self.assertEqual(status, 200)
        self.assertTrue(replay['already_succeeded'])
        self.assertEqual(len(store.list_pages(book)), 1)

    def test_stale_processing_recovers_on_get_and_direct_next(self):
        active, path, book, job = self.start()
        item = active['items'][0]['item_id']
        old = (datetime.now() - timedelta(seconds=180)).strftime('%Y-%m-%d %H:%M:%S')

        def make_stale():
            with closing(store.connect()) as conn, conn:
                conn.execute("UPDATE book_import_jobs SET status='running' WHERE job_id=?", (job,))
                conn.execute("UPDATE book_import_items SET status='processing',updated_at=? WHERE item_id=?",
                             (old, item))

        make_stale()
        status, result = self.request('GET', path)
        self.assertEqual(status, 200)
        self.assertEqual((result['job']['status'], result['items'][0]['status']), ('paused', 'pending'))
        make_stale()
        result = self.next_page(path)
        self.assertEqual((result['item']['item_id'], result['item']['status']), (item, 'succeeded'))
        self.assertEqual(len(store.list_pages(book)), 1)

    def test_page_numbers_are_allocated_when_processed(self):
        _, path, book, _ = self.start()
        self.assertEqual(self.next_page(path)['item']['target_page_no'], 1)
        manual = self.ocr('', 'manual-page')
        store.save_page(manual, book_id=book, page_no=store.next_page_no(book))
        self.assertEqual(store.get_page_metadata('manual-page')['page_no'], 2)
        second = self.next_page(path)
        self.assertEqual(second['item']['target_page_no'], 3)
        self.assertEqual([page['page_no'] for page in store.list_pages(book)], [1, 2, 3])

    def test_failed_page_retry_preserves_then_cleans_archive(self):
        _, path, book, job = self.start()
        calls = iter((True, False))
        def recognize(image_path, page_id):
            if next(calls):
                raise RuntimeError('模拟 OCR 失败')
            return self.ocr(image_path, page_id)
        self.ocr_mock.side_effect = recognize
        failed = self.next_page(path)
        self.assertFalse(failed['ok'])
        self.assertEqual(failed['item']['status'], 'failed')
        self.assert_chinese(failed['error'])
        self.assertEqual(list(self.paths.uploads_dir.iterdir()), [])
        success = self.next_page(path)
        self.assertTrue(success['ok'])
        self.assertEqual(success['job']['status'], 'completed_with_errors')
        self.assertTrue((self.paths.imports_dir / job).is_dir())
        self.ocr_mock.side_effect = self.ocr
        self.assertEqual(self.request('PATCH', path, {'action': 'retry_failed'})[0], 200)
        retry = self.next_page(path)
        self.assertTrue(retry['ok'])
        self.assertEqual(retry['job']['status'], 'completed')
        self.assertEqual(len(store.list_pages(book)), 2)
        self.assertFalse((self.paths.imports_dir / job).exists())

    def test_cancel_and_deletions_clean_staging(self):
        for action in ('cancel', 'delete_job', 'delete_book'):
            with self.subTest(action=action):
                _, path, book, job = self.start()
                directory = self.paths.imports_dir / job
                self.assertTrue(directory.is_dir())
                if action == 'cancel':
                    status, result = self.request('PATCH', path, {'action': 'cancel'})
                    self.assertEqual(result['job']['status'], 'cancelled')
                elif action == 'delete_job':
                    status, result = self.request('DELETE', path)
                else:
                    status, result = self.request('DELETE', f'/api/books/{book}')
                self.assertEqual(status, 200, result)
                self.assertFalse(directory.exists())

    def test_missing_pdf_backend_and_ocr_adapter(self):
        with mock.patch.object(book_import, '_backend', return_value=(None, None)):
            status, result = self.request('POST', '/api/books/import/stage', upload=('book.pdf', b'pdf'))
            self.assertEqual(status, 503)
            self.assert_chinese(result['detail'])
            self.assertIn('pypdfium2', result['detail'])
            self.assert_no_import_files()
            stage = self.stage()
        _, path, book, _ = self.start(stage)
        self.adapter_patch.stop()
        # 仅旧版识别路径通过 get_adapter 检查依赖，避免受机器默认 OCR 引擎影响。
        with mock.patch.object(main, 'configured_engine', return_value='legacy'), \
                mock.patch.object(main, 'get_adapter', return_value=(SimpleNamespace(name='stub'), [])):
            status, result = self.request('POST', path + '/next')
        self.assertEqual(status, 503)
        self.assert_chinese(result['detail'])
        self.assertEqual(len(store.list_pages(book)), 0)
        self.assertEqual(self.request('GET', path)[1]['items'][0]['status'], 'pending')


if __name__ == '__main__':
    unittest.main()
