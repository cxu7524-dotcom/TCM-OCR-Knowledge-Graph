import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from app import book_knowledge, store
from app.schemas import Book
from graph.book_aggregate import build_book_knowledge


class PayloadTests(unittest.TestCase):
    def test_single_snapshot_counts_and_differences(self):
        snapshot = {'book': Book(book_id='b', title='书'), 'knowledge_revision': 3, 'pages': [{}]}
        groups = [{'name': '方', 'entries': [{}, {}], 'differences': [{'type': 'composition', 'rows': [1]}]}]
        graph = {'nodes': [1], 'links': [1, 2], 'stats': {'conflicts': [{'evidences': [3]}]}}
        with mock.patch('graph.book_aggregate.aggregate_formulas', return_value=groups), \
             mock.patch('graph.book_aggregate.aggregate_graph', return_value=graph), \
             mock.patch('graph.book_aggregate.aggregate_entities', return_value=[1]), \
             mock.patch('graph.book_aggregate.aggregate_unresolved', return_value=[{'evidence': [2]}]), \
             mock.patch('graph.book_aggregate.aggregate_continuations', return_value=[3]), \
             mock.patch('graph.book_aggregate.ProvenanceResolver'):
            result = build_book_knowledge(snapshot)
        self.assertEqual((result['stats']['formula_count'], result['stats']['formula_group_count']), (2, 1))
        self.assertEqual((result['stats']['page_count'], result['stats']['node_count'], result['stats']['edge_count']), (1, 1, 2))
        self.assertEqual(result['unresolved']['formula_differences'][0]['rows'], [1])
        self.assertEqual(result['unresolved']['graph_conflicts'][0]['evidences'], [3])
        self.assertEqual(result['unresolved']['audits'][0]['evidence'], [2])


class CacheIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        paths = SimpleNamespace(db_path=root / 'test.sqlite3', store_dir=root / 'store',
                                uploads_dir=root / 'uploads', ensure_dirs=lambda: root.mkdir(exist_ok=True))
        self.paths_patch = mock.patch.object(store, 'PATHS', paths)
        self.paths_patch.start()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.paths_patch.stop)
        store.init_db()
        self.book = store.create_book('原书')
        self.book_id = self.book.book_id
        self.path = paths.store_dir / 'books' / self.book_id / 'knowledge.json'

    def test_missing_valid_noop_corrupt_and_stale(self):
        self.assertIsNone(book_knowledge.get_book_knowledge('不存在'))
        first = book_knowledge.get_book_knowledge(self.book_id)
        self.assertEqual(first['book']['title'], '原书')
        self.assertEqual(json.loads(self.path.read_text(encoding='utf-8')), first)
        with mock.patch.object(book_knowledge, 'build_book_knowledge', side_effect=AssertionError('缓存应命中')):
            self.assertEqual(book_knowledge.get_book_knowledge(self.book_id), first)
        self.path.write_text('{坏', encoding='utf-8')
        self.assertEqual(book_knowledge.get_book_knowledge(self.book_id), first)
        self.path.write_text('{}', encoding='utf-8')
        self.assertEqual(book_knowledge.get_book_knowledge(self.book_id), first)
        store.update_book(self.book_id, title='新书')
        second = book_knowledge.get_book_knowledge(self.book_id)
        self.assertEqual((second['knowledge_revision'], second['book']['title']), (1, '新书'))
        self.assertEqual(json.loads(self.path.read_text(encoding='utf-8')), second)

    def test_version_changes_while_reading_cache(self):
        book_knowledge.get_book_knowledge(self.book_id)
        original = store.get_knowledge_revision
        calls = 0
        def revision(book_id):
            nonlocal calls
            calls += 1
            if calls == 2:
                store.update_book(book_id, title='读取中更新')
            return original(book_id)
        with mock.patch.object(store, 'get_knowledge_revision', side_effect=revision):
            result = book_knowledge.get_book_knowledge(self.book_id)
        self.assertEqual(result['book']['title'], '读取中更新')

    def test_write_failure_returns_committed_snapshot(self):
        with mock.patch.object(book_knowledge.os, 'replace', side_effect=OSError('模拟失败')), \
             self.assertLogs('app.book_knowledge', level='WARNING'):
            result = book_knowledge.refresh_book_knowledge(self.book_id)
        self.assertEqual(result['book']['title'], '原书')
        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.path.parent.glob('*.tmp')), [])

    def test_replace_permission_error_recovers_on_retry(self):
        original_replace = book_knowledge.os.replace
        # A global time.sleep patch also catches the chat-room saver thread.
        sleep = mock.Mock()
        with mock.patch.object(book_knowledge.os, 'replace') as replace, \
             mock.patch.object(book_knowledge, 'time', SimpleNamespace(sleep=sleep)):
            def replace_then_publish(source, destination):
                if replace.call_count == 1:
                    raise PermissionError('busy')
                return original_replace(source, destination)
            replace.side_effect = replace_then_publish
            result = book_knowledge.refresh_book_knowledge(self.book_id)
        self.assertEqual(replace.call_count, 2)
        sleep.assert_called_once_with(book_knowledge._REPLACE_RETRY_DELAYS[0])
        self.assertEqual(json.loads(self.path.read_text(encoding='utf-8')), result)
        self.assertEqual(result['book']['title'], self.book.title)
        self.assertEqual(list(self.path.parent.glob('.knowledge-*.tmp')), [])

    def test_replace_persistent_permission_error_falls_back_and_cleans_temp(self):
        sleep = mock.Mock()
        with mock.patch.object(book_knowledge.os, 'replace', side_effect=PermissionError('busy')) as replace, \
             mock.patch.object(book_knowledge, 'time', SimpleNamespace(sleep=sleep)), \
             self.assertLogs('app.book_knowledge', level='WARNING'):
            result = book_knowledge.refresh_book_knowledge(self.book_id)
        expected = build_book_knowledge(store.read_knowledge_snapshot(self.book_id))
        expected['cache_format_version'] = book_knowledge._FORMAT_VERSION
        self.assertEqual(result, expected)
        self.assertEqual(replace.call_count, len(book_knowledge._REPLACE_RETRY_DELAYS) + 1)
        self.assertEqual(sleep.call_count, len(book_knowledge._REPLACE_RETRY_DELAYS))
        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.path.parent.glob('.knowledge-*.tmp')), [])

    def test_replace_retry_discards_stale_candidate_when_revision_advances(self):
        original_replace = book_knowledge.os.replace
        candidates = []
        def replace(source, destination):
            candidates.append(Path(source))
            if len(candidates) == 1:
                raise PermissionError('busy')
            self.assertFalse(candidates[0].exists())
            return original_replace(source, destination)
        def advance_revision(delay):
            store.update_book(self.book_id, title='Updated title')
        sleep = mock.Mock(side_effect=advance_revision)
        with mock.patch.object(book_knowledge.os, 'replace', side_effect=replace) as replace_mock, \
             mock.patch.object(book_knowledge, 'time', SimpleNamespace(sleep=sleep)):
            result = book_knowledge.refresh_book_knowledge(self.book_id)
        sleep.assert_called_once_with(book_knowledge._REPLACE_RETRY_DELAYS[0])
        self.assertEqual(replace_mock.call_count, 2)
        self.assertNotEqual(candidates[0], candidates[1])
        self.assertEqual(result['knowledge_revision'], store.get_knowledge_revision(self.book_id))
        self.assertGreater(result['knowledge_revision'], 0)
        self.assertEqual(result['book']['title'], 'Updated title')
        self.assertEqual(json.loads(self.path.read_text(encoding='utf-8')), result)
        self.assertEqual(list(self.path.parent.glob('.knowledge-*.tmp')), [])

    def _paused_refresh(self, action):
        started, resume = threading.Event(), threading.Event()
        original = book_knowledge.build_book_knowledge
        def slow(snapshot):
            result = original(snapshot)
            if snapshot['knowledge_revision'] == 0:
                started.set()
                if not resume.wait(15):
                    raise AssertionError('等待并发操作超时')
            return result
        with mock.patch.object(book_knowledge, 'build_book_knowledge', side_effect=slow):
            with ThreadPoolExecutor(max_workers=2) as pool:
                future = pool.submit(book_knowledge.refresh_book_knowledge, self.book_id)
                try:
                    self.assertTrue(started.wait(15))
                    action()
                finally:
                    resume.set()
                return future.result(timeout=15)

    def test_deleted_book_cannot_publish(self):
        result = self._paused_refresh(lambda: store.delete_book(self.book_id))
        self.assertIsNone(result)
        self.assertFalse(self.path.exists())

    def test_slow_old_calculation_cannot_overwrite_newer_reader(self):
        def newer():
            store.update_book(self.book_id, title='新版')
            result = book_knowledge.get_book_knowledge(self.book_id)
            self.assertEqual((result['knowledge_revision'], result['book']['title']), (1, '新版'))
        result = self._paused_refresh(newer)
        self.assertEqual((result['knowledge_revision'], result['book']['title']), (1, '新版'))
        self.assertEqual(json.loads(self.path.read_text(encoding='utf-8'))['book']['title'], '新版')

    def test_cache_path_rechecks_both_roots_after_concurrent_change(self):
        other = self.path.with_name('different.json')
        with mock.patch.object(store, '_within_root', side_effect=[self.path, other, self.path, self.path]):
            self.assertEqual(book_knowledge._cache_path(self.book_id), self.path)
        for pair in ([self.path, other], [None, None], [self.path, None], [None, self.path]):
            with self.subTest(pair=pair), mock.patch.object(store, '_within_root', side_effect=pair * 2):
                with self.assertRaises(ValueError):
                    book_knowledge._cache_path(self.book_id)

    def test_unsafe_path_is_rejected(self):
        for book_id in ('../outside', '..', '', 'a\\b', '__unassigned__'):
            with self.subTest(book_id=book_id), self.assertRaises(ValueError):
                book_knowledge.get_book_knowledge(book_id)
