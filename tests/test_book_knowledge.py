import json
from contextlib import closing
import sqlite3
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from app import store
from app.schemas import Book, Block, Entity, OCRResult, TableStruct, Triple


class BookMigrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.paths = SimpleNamespace(
            db_path=root / "test.sqlite3", store_dir=root, uploads_dir=root,
            ensure_dirs=lambda: (root / "pages").mkdir(exist_ok=True),
        )
        self.patch = mock.patch.object(store, "PATHS", self.paths)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    def test_book_contract_and_new_database(self):
        book = Book.from_dict({"book_id": "b", "title": "伤寒论", "page_count": 2, "ignored": 1})
        self.assertEqual(Book.from_dict(book.to_dict()), book)
        self.assertEqual(book.to_dict()["page_count"], 2)
        store.init_db()
        store.init_db()
        with closing(sqlite3.connect(self.paths.db_path)) as conn, conn:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(books)")}
            self.assertEqual(columns, {"book_id", "title", "description", "author", "dynasty",
                                       "created_at", "updated_at", "knowledge_revision"})
            conn.execute("INSERT INTO books(book_id,title) VALUES('b','书')")
            self.assertEqual(conn.execute("SELECT knowledge_revision FROM books").fetchone()[0], 0)
            for pid, bid, no in [("p1", "b", 1), ("p2", "c", 1), ("p3", "", 0),
                                 ("p4", "", 0), ("p5", "b", 0), ("p6", "b", 0)]:
                conn.execute("INSERT INTO pages(page_id,book_id,page_no,created_at) VALUES(?,?,?,?)",
                             (pid, bid, no, "now"))
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute("INSERT INTO pages(page_id,book_id,page_no,created_at) VALUES('p7','b',1,'now')")

    def test_current_database_reads_without_waiting_for_writer(self):
        store.init_db()
        real_connect = sqlite3.connect
        with closing(real_connect(self.paths.db_path)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            # 缩短新连接的忙等待，使误用写锁时测试迅速失败。
            def short_timeout_connect(*args, **kwargs):
                kwargs["timeout"] = 0.1
                return real_connect(*args, **kwargs)

            with mock.patch.object(store.sqlite3, "connect", side_effect=short_timeout_connect):
                self.assertEqual(store.init_db(), str(self.paths.db_path))
            writer.rollback()

    def test_legacy_rows_and_old_constraints_survive_twice(self):
        # 以旧版 DDL 建库，模拟早期按批次约束的文本块及重复历史。
        legacy = store.DDL.replace("    book_id       TEXT DEFAULT '',\n", "").replace(
            "    page_no       INTEGER DEFAULT 0,\n", "").replace(
            "UNIQUE(page_id, block_ref)", "UNIQUE(page_id, block_ref, run_id)")
        with closing(sqlite3.connect(self.paths.db_path)) as conn, conn:
            conn.executescript(legacy)
            conn.execute("INSERT INTO schema_meta VALUES('version','1')")
            conn.execute("INSERT INTO pages(page_id,created_at) VALUES('p','old')")
            for run in ("r1", "r2"):
                conn.execute("INSERT INTO blocks(page_id,block_ref,bbox,text,run_id) VALUES('p','p:l','[0,0,1,1]',?,?)", (run, run))
            conn.execute("INSERT INTO entities(page_id,name,etype,value,fingerprint) VALUES('p','桂枝','药物','桂枝','e')")
            conn.execute("INSERT INTO triples(page_id,head,relation,tail,evidence_refs,fingerprint) VALUES('p','桂枝汤','组成','桂枝','[]','t')")
            conn.execute("INSERT INTO unresolved(page_id,line_id,reason,created_at,fingerprint) VALUES('p','l','待核','old','u')")
            conn.execute("INSERT INTO formula_extractions VALUES('p',?)", (json.dumps({"candidates": [{"name": "桂枝汤"}]}, ensure_ascii=False),))
        for _ in range(2):
            store.init_db()
            self.assertEqual([b.text for b in store.get_blocks('p')], ['r1', 'r2'])
            self.assertEqual(store.get_page('p')['page']['page_id'], 'p')
            self.assertEqual(store.get_entities('p')[0].name, '桂枝')
            self.assertEqual(store.get_triples('p')[0].tail, '桂枝')
            self.assertEqual(store.get_unresolved('p')[0]['reason'], '待核')
            self.assertEqual(store.get_formula_extraction('p')['candidates'][0]['name'], '桂枝汤')
        with closing(sqlite3.connect(self.paths.db_path)) as conn, conn:
            self.assertEqual(conn.execute("SELECT book_id,page_no FROM pages WHERE page_id='p'").fetchone(), ('', 0))
            self.assertEqual(conn.execute("SELECT value FROM schema_meta WHERE key='version'").fetchone()[0], store.SCHEMA_VERSION)
        ocr = OCRResult(page_id='new', blocks=[Block(page_id='new', line_id='l', text='原文')])
        result = store.save_page(ocr, [Entity(name='药')], [Triple(head='方', relation='组成', tail='药')])
        self.assertEqual((result['blocks'], result['entities'], result['triples']), (1, 1, 1))

    def test_failure_rolls_back_schema_and_version(self):
        with closing(sqlite3.connect(self.paths.db_path)) as conn, conn:
            conn.executescript("""
                CREATE TABLE schema_meta(key TEXT PRIMARY KEY, value TEXT);
                INSERT INTO schema_meta VALUES('version','1');
                CREATE TABLE pages(page_id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                                   book_id TEXT DEFAULT '', page_no INTEGER DEFAULT 0);
                INSERT INTO pages VALUES('p1','old','b',1);
                INSERT INTO pages VALUES('p2','old','b',1);
            """)
        with self.assertRaises(sqlite3.IntegrityError):
            store.init_db()
        with closing(sqlite3.connect(self.paths.db_path)) as conn, conn:
            self.assertEqual(conn.execute("SELECT value FROM schema_meta WHERE key='version'").fetchone()[0], '1')
            self.assertIsNone(conn.execute("SELECT name FROM sqlite_master WHERE name='books'").fetchone())
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0], 2)


class BookDirectoryTests(unittest.TestCase):
    def setUp(self):
        BookMigrationTests.setUp(self)
        store.init_db()

    def tearDown(self):
        BookMigrationTests.tearDown(self)

    def insert_page(self, page_id, book_id, page_no, created_at='2020'):
        with closing(store.connect()) as conn, conn:
            conn.execute('INSERT INTO pages(page_id,book_id,page_no,created_at,image_path) VALUES(?,?,?,?,?)',
                         (page_id, book_id, page_no, created_at, '原图'))
            conn.execute('INSERT INTO blocks(page_id,block_ref,bbox,text) VALUES(?,?,?,?)',
                         (page_id, page_id, '[0,0,1,1]', '原文'))

    def revision(self, book_id):
        with closing(store.connect()) as conn:
            return conn.execute('SELECT knowledge_revision FROM books WHERE book_id=?', (book_id,)).fetchone()[0]

    def test_directory_lists_counts_and_preview(self):
        book = store.create_book('  伤寒论  ', author='张仲景')
        other = store.create_book('其他')
        self.assertRegex(book.book_id, r'^b-[0-9a-f]{16}$')
        self.assertNotEqual(book.book_id, other.book_id)
        self.assertEqual((book.title, book.page_count), ('伤寒论', 0))
        self.assertEqual(store.next_page_no(book.book_id), 1)
        self.assertIsNone(store.next_page_no('不存在'))
        self.assertIsNone(store.get_book('不存在'))
        self.insert_page('p2', book.book_id, 5, '2022')
        self.insert_page('p1', book.book_id, 2, '2021')
        self.insert_page('loose', '', 0, '2023')
        self.insert_page('null', None, 0, '2024')
        self.assertEqual([p['page_id'] for p in store.list_pages(book.book_id)], ['p1', 'p2'])
        self.assertEqual([p['page_id'] for p in store.list_pages('__unassigned__')], ['null', 'loose'])
        self.assertEqual([p['page_id'] for p in store.list_pages()], ['null', 'loose', 'p2', 'p1'])
        self.assertEqual((store.get_book(book.book_id).page_count, store.next_page_no(book.book_id)), (2, 6))
        self.assertEqual({b.book_id: b.page_count for b in store.list_books()}[book.book_id], 2)
        self.assertEqual(store.list_pages(book.book_id)[0]['page_no'], 2)
        self.assertEqual(store.list_pages(book.book_id)[0]['book_id'], book.book_id)

    def test_atomic_reorder_validation_and_revision(self):
        book = store.create_book('书')
        other = store.create_book('另一本')
        self.insert_page('a', book.book_id, 2)
        self.insert_page('b', book.book_id, 5)
        self.insert_page('other', other.book_id, 1)
        for order, code in [(['a', 'a'], 'duplicate_page'), (['a'], 'missing_page'),
                            (['a', 'other'], 'page_not_in_book'), ('a', 'invalid_page_order')]:
            with self.subTest(code=code), self.assertRaises(store.BookValidationError) as error:
                store.update_book(book.book_id, title='新标题', page_order=order)
            self.assertEqual(error.exception.code, code)
            self.assertEqual(store.get_book(book.book_id).title, '书')
            self.assertEqual(self.revision(book.book_id), 0)
            self.assertEqual([(p['page_id'], p['page_no']) for p in store.list_pages(book.book_id)], [('a', 2), ('b', 5)])
        store.update_book(book.book_id, title=' 新标题 ', page_order=['b', 'a'])
        self.assertEqual([(p['page_id'], p['page_no']) for p in store.list_pages(book.book_id)], [('b', 2), ('a', 5)])
        self.assertEqual(self.revision(book.book_id), 1)
        with closing(store.connect()) as conn:
            self.assertEqual(conn.execute('SELECT page_id,text FROM blocks ORDER BY page_id').fetchall()[0]['text'], '原文')
            self.assertEqual(conn.execute("SELECT image_path FROM pages WHERE page_id='a'").fetchone()[0], '原图')
        store.update_book(book.book_id, title='新标题', page_order=['b', 'a'])
        self.assertEqual(self.revision(book.book_id), 1)
        store.update_book(book.book_id, description='说明')
        self.assertEqual(self.revision(book.book_id), 2)
        self.assertIsNone(store.update_book('不存在', title='书'))
        with self.assertRaises(store.BookValidationError) as error:
            store.update_book(book.book_id, title='  ')
        self.assertEqual(error.exception.code, 'invalid_title')
        self.assertEqual(self.revision(book.book_id), 2)

    def test_invalid_titles_and_historical_page_number(self):
        with self.assertRaises(store.BookValidationError) as error:
            store.create_book('  ')
        self.assertEqual(error.exception.code, 'invalid_title')
        book = store.create_book('书')
        self.insert_page('legacy', book.book_id, 0)
        with self.assertRaises(store.BookValidationError) as error:
            store.update_book(book.book_id, page_order=['legacy'])
        self.assertEqual(error.exception.code, 'invalid_page_numbers')
        self.assertEqual(store.next_page_no(book.book_id), 1)
        self.assertEqual(self.revision(book.book_id), 0)


class PageOwnershipTests(BookDirectoryTests):
    def test_save_move_and_current_provenance(self):
        first = store.create_book('第一册').book_id
        second = store.create_book('第二册').book_id
        ocr = OCRResult(page_id='p', image_path='原图',
                        blocks=[Block(page_id='p', line_id='l', text='原文')])
        store.save_page(ocr, [Entity(name='桂枝')], book_id=first, page_no=3,
                        extraction_meta={'来源': '初次'})
        self.assertEqual(self.revision(first), 1)
        store.save_page(ocr, book_id=None, page_no=None)
        self.assertEqual((store.get_page('p')['page']['book_id'],
                          store.get_page('p')['page']['page_no']), (first, 3))
        self.assertEqual(self.revision(first), 2)
        before = self.revision(first)
        moved = store.move_page('p', second)
        self.assertEqual((moved['page_id'], moved['book_id'], moved['page_no']), ('p', second, 1))
        self.assertEqual((self.revision(first), self.revision(second)), (before + 1, 1))
        page = store.get_page('p')['page']
        self.assertEqual((page['book_id'], page['page_no'], page['image_path']), (second, 1, '原图'))
        self.assertEqual(store.get_entities('p')[0].name, '桂枝')
        store.move_page('p', '', page_no=0)
        self.assertEqual((store.get_page('p')['page']['book_id'], store.get_page('p')['page']['page_no']), ('', 0))
        self.assertEqual(self.revision(second), 2)
        self.assertIsNone(store.move_page('不存在', first))

    def test_snapshot_uses_current_database_ownership(self):
        book = store.create_book('书').book_id
        store.save_page(OCRResult(page_id='散页'))
        store.move_page('散页', book, page_no=5)
        page = store.get_page('散页')['page']
        self.assertEqual((page['book_id'], page['page_no']), (book, 5))

    def test_conflict_validation_rolls_back_everything(self):
        book = store.create_book('书').book_id
        store.save_page(OCRResult(page_id='一'), book_id=book, page_no=1)
        store.save_page(OCRResult(page_id='二'), book_id=book, page_no=2)
        for target, number, code in [(book, 1, 'page_no_conflict'),
                                     ('不存在', 3, 'book_not_found'),
                                     (book, True, 'invalid_page_no'),
                                     ('', 1, 'invalid_page_no')]:
            with self.subTest(code=code), self.assertRaises(store.BookValidationError) as error:
                store.save_page(OCRResult(page_id='二'), book_id=target, page_no=number,
                                extraction_meta={'不应写入': True})
            self.assertEqual(error.exception.code, code)
            self.assertEqual(self.revision(book), 2)
            self.assertEqual((store.get_page('二')['page']['book_id'],
                              store.get_page('二')['page']['page_no']), (book, 2))
        with self.assertRaises(store.BookValidationError) as error:
            store.move_page('二', book, page_no=1)
        self.assertEqual(error.exception.code, 'page_no_conflict')
        self.assertEqual(self.revision(book), 2)

    def test_concurrent_automatic_numbers_use_write_transaction(self):
        book = store.create_book('并发书').book_id
        count = 6
        barrier = threading.Barrier(count)
        def save(index):
            barrier.wait(timeout=10)
            # 绕过进程内锁，验证独立连接之间的 SQLite 写事务。
            store.save_page.__wrapped__(OCRResult(page_id=f'并发{index}'), book_id=book)
        with ThreadPoolExecutor(max_workers=count) as pool:
            list(pool.map(save, range(count)))
        self.assertEqual(sorted(p['page_no'] for p in store.list_pages(book)), list(range(1, count + 1)))
        self.assertEqual(self.revision(book), count)


class BookDeletionTests(BookDirectoryTests):
    def add_details(self, page_id):
        with closing(store.connect()) as conn, conn:
            conn.execute("INSERT INTO entities(page_id,fingerprint) VALUES(?,?)", (page_id, 'e-' + page_id))
            conn.execute("INSERT INTO triples(page_id,fingerprint) VALUES(?,?)", (page_id, 't-' + page_id))
            conn.execute("INSERT INTO unresolved(page_id,fingerprint,created_at) VALUES(?,?,?)", (page_id, 'u-' + page_id, 'now'))
            conn.execute("INSERT INTO formula_extractions VALUES(?,?)", (page_id, '{}'))

    def test_detach_preserves_pages_and_removes_only_cache(self):
        book = store.create_book('书').book_id
        self.insert_page('旧页', book, 0)
        self.add_details('旧页')
        cache = self.paths.store_dir / 'books' / book / 'knowledge.json'
        cache.parent.mkdir(parents=True)
        cache.write_text('{}', encoding='utf-8')
        other = cache.parent / '保留.txt'
        other.write_text('保留', encoding='utf-8')
        result = store.delete_book(book)
        self.assertEqual((result['deleted'], result['detached_pages'], result['cache']), (True, 1, True))
        self.assertTrue(other.exists())
        self.assertIsNone(store.get_book(book))
        page = store.get_page('旧页')['page']
        self.assertEqual((page['page_id'], page['book_id'], page['page_no'], page['image_path']), ('旧页', '', 0, '原图'))
        self.assertEqual(len(store.get_blocks('旧页')), 1)
        self.assertEqual(len(store.get_entities('旧页')), 1)
        self.assertFalse(store.delete_book(book)['deleted'])

    def test_delete_book_pages_and_all_details(self):
        book = store.create_book('书').book_id
        for page_id, number in [('一', 1), ('二', 3)]:
            self.insert_page(page_id, book, number)
            self.add_details(page_id)
        result = store.delete_book(book, delete_pages=True)
        self.assertEqual([p['page_id'] for p in result['pages']], ['一', '二'])
        with closing(store.connect()) as conn:
            for table in ('pages', 'blocks', 'entities', 'triples', 'unresolved', 'formula_extractions'):
                self.assertEqual(conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0], 0)
        self.assertIsNone(store.get_page('一'))

    def test_page_deletion_revision_and_missing(self):
        book = store.create_book('书').book_id
        self.insert_page('页', book, 1)
        self.add_details('页')
        result = store.delete_page('页')
        self.assertEqual((result['deleted'], result['book_id'], self.revision(book)), (True, book, 1))
        self.assertTrue(all(n == 1 for n in result['db'].values()))
        self.assertFalse(store.delete_page('页')['deleted'])
        self.assertEqual(self.revision(book), 1)
        self.insert_page('孤页', '已不存在的书', 1)
        self.assertEqual(store.delete_page('孤页')['book_id'], '已不存在的书')

    def test_trigger_failure_rolls_back_entire_book(self):
        book = store.create_book('书').book_id
        for page_id, number in [('一', 1), ('二', 2)]:
            self.insert_page(page_id, book, number)
            self.add_details(page_id)
        with closing(store.connect()) as conn, conn:
            conn.execute("CREATE TRIGGER reject_delete BEFORE DELETE ON pages WHEN OLD.page_id='二' BEGIN SELECT RAISE(ABORT, '拒绝'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            store.delete_book(book, delete_pages=True)
        self.assertIsNotNone(store.get_book(book))
        self.assertEqual(len(store.list_pages(book)), 2)
        with closing(store.connect()) as conn:
            for table in ('blocks', 'entities', 'triples', 'unresolved', 'formula_extractions'):
                self.assertEqual(conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0], 2)
        with self.assertRaises(sqlite3.IntegrityError):
            store.delete_page('二')
        self.assertEqual(self.revision(book), 0)

    def test_shared_unmanaged_and_failed_mirror_cleanup(self):
        self.paths.uploads_dir = self.paths.store_dir / 'uploads'
        self.paths.uploads_dir.mkdir()
        book = store.create_book('书').book_id
        image = self.paths.uploads_dir / 'P20250101000000-abcdef.png'
        image.write_bytes('图片'.encode('utf-8'))
        unmanaged = self.paths.store_dir / '外部' / image.name
        unmanaged.parent.mkdir()
        unmanaged.write_bytes('图片'.encode('utf-8'))
        self.insert_page('层级/页', book, 1)
        self.insert_page('共享', '', 0)
        self.insert_page('外部', '', 0)
        with closing(store.connect()) as conn, conn:
            conn.execute('UPDATE pages SET image_path=? WHERE page_id IN (?,?)', (str(image), '层级/页', '共享'))
            conn.execute('UPDATE pages SET image_path=? WHERE page_id=?', (str(unmanaged), '外部'))
        snap = self.paths.store_dir / 'pages' / '层级' / '页.json'
        snap.parent.mkdir(parents=True)
        snap.write_text(json.dumps({'page': {'page_id': '层级/页'}}), encoding='utf-8')
        unlink = Path.unlink
        def fail_snapshot(path, *args, **kwargs):
            if path == snap:
                raise OSError('镜像清理失败')
            return unlink(path, *args, **kwargs)
        with mock.patch.object(Path, 'unlink', fail_snapshot), self.assertLogs('app.store', level='WARNING'):
            result = store.delete_page('层级/页')
        self.assertEqual(result['cleanup_errors'][0]['kind'], 'snapshot')
        self.assertIn('镜像清理失败', result['cleanup_errors'][0]['error'])
        self.assertTrue(snap.exists())
        self.assertTrue(image.exists())
        self.assertIsNone(store.get_page('层级/页'))
        self.assertIsNotNone(store.get_page('共享'))
        store.delete_page('外部')
        self.assertTrue(unmanaged.exists())
        self.assertEqual(store.delete_page('共享')['image'], image.name)
        self.assertFalse(image.exists())

    def test_image_cleanup_error_is_reported(self):
        self.insert_page('页', '', 0)
        image = self.paths.uploads_dir / 'P20250101000000-abcdef.png'
        image.write_bytes('图片'.encode('utf-8'))
        with closing(store.connect()) as conn, conn:
            conn.execute('UPDATE pages SET image_path=? WHERE page_id=?', (str(image), '页'))
        unlink = Path.unlink
        def fail_image(path, *args, **kwargs):
            if path == image:
                raise OSError('图片清理失败')
            return unlink(path, *args, **kwargs)
        with mock.patch.object(Path, 'unlink', fail_image), self.assertLogs('app.store', level='WARNING'):
            result = store.delete_page('页')
        self.assertEqual(result['cleanup_errors'][0]['kind'], 'image')
        self.assertIsNone(store.get_page('页'))


class KnowledgeSnapshotTests(BookMigrationTests):
    def test_snapshot_reads_database_and_preserves_page_scope(self):
        a = store.create_book('甲')
        b = store.create_book('乙')
        table = TableStruct(table_id='表一', rows=[['药名']])
        ocr = OCRResult(page_id='甲页', image_path='原图', is_demo=False,
                        source_hash='真实来源', tables=[table],
                        blocks=[Block(page_id='甲页', line_id='二', reading_order=2, text='二'),
                                Block(page_id='甲页', line_id='一', reading_order=1, text='一')])
        store.save_page(ocr, [Entity(page_id='甲页', name='药', is_demo=False)],
                        [Triple(page_id='甲页', head='方', relation='含', tail='药', is_demo=False)],
                        unresolved=[{'reason': '待核', 'reading_order': 1}],
                        formula_extraction={'_printed_tables': [{'table_id': '备用'}]},
                        book_id=a.book_id, page_no=2)
        store.save_page(OCRResult(page_id='乙页', is_demo=True), book_id=b.book_id)
        store.save_page(OCRResult(page_id='散页'))
        with closing(store.connect()) as conn, conn:
            conn.execute("INSERT INTO pages(page_id,book_id,page_no,created_at) VALUES('旧页',?,0,'旧')", (a.book_id,))
            conn.execute("INSERT INTO formula_extractions VALUES('旧页',?)",
                         (json.dumps({'_printed_tables': [{'table_id': '旧表'}]}, ensure_ascii=False),))
        (self.paths.store_dir / 'pages' / '甲页.json').write_text('{"page":{"image_path":"篡改"}}', encoding='utf-8')
        cache = self.paths.store_dir / 'books' / a.book_id / 'knowledge.json'
        cache.parent.mkdir(parents=True)
        cache.write_text('{"pages":[]}', encoding='utf-8')

        self.assertIsNone(store.read_knowledge_snapshot('不存在'))
        snap = store.read_knowledge_snapshot(a.book_id)
        self.assertEqual((snap['book'].book_id, snap['knowledge_revision']), (a.book_id, 1))
        self.assertEqual([p['page']['page_id'] for p in snap['pages']], ['旧页', '甲页'])
        old, current = snap['pages']
        self.assertEqual(old['page']['tables'][0]['table_id'], '旧表')
        self.assertEqual(current['page']['tables'][0]['table_id'], '表一')
        self.assertEqual((current['page']['image_path'], current['page']['source_hash'], current['page']['is_demo']),
                         ('原图', '真实来源', False))
        self.assertEqual([block.text for block in current['blocks']], ['一', '二'])
        self.assertEqual((current['entities'][0].name, current['triples'][0].tail,
                          current['unresolved'][0]['reason']), ('药', '药', '待核'))
        self.assertFalse(current['entities'][0].is_demo)
        all_snap = store.read_knowledge_snapshot()
        self.assertEqual({entry['book'].book_id: entry['knowledge_revision'] for entry in all_snap['books']},
                         {a.book_id: 1, b.book_id: 1})
        self.assertEqual({p['page']['page_id'] for p in all_snap['pages']}, {'旧页', '甲页', '乙页', '散页'})
        self.assertTrue(next(p for p in all_snap['pages'] if p['page']['page_id'] == '乙页')['page']['is_demo'])
        self.assertEqual([p['page']['page_id'] for p in store.read_knowledge_snapshot('__unassigned__')['pages']], ['散页'])

    def test_writer_commit_does_not_mix_revisions_and_details(self):
        book = store.create_book('并发书')
        store.save_page(OCRResult(page_id='并发页'), [Entity(page_id='并发页', name='旧')], book_id=book.book_id)
        decode = store._decode_blocks
        def write_after_snapshot_starts(rows, page_id=None):
            with closing(store.connect()) as writer, writer:
                writer.execute("UPDATE books SET knowledge_revision=knowledge_revision+1 WHERE book_id=?", (book.book_id,))
                writer.execute("UPDATE entities SET name='新' WHERE page_id='并发页'")
            return decode(rows, page_id)
        with mock.patch.object(store, '_decode_blocks', side_effect=write_after_snapshot_starts):
            snapshot = store.read_knowledge_snapshot(book.book_id)
        self.assertEqual((snapshot['knowledge_revision'], snapshot['pages'][0]['entities'][0].name), (1, '旧'))
        later = store.read_knowledge_snapshot(book.book_id)
        self.assertEqual((later['knowledge_revision'], later['pages'][0]['entities'][0].name), (2, '新'))


if __name__ == '__main__':
    unittest.main()
