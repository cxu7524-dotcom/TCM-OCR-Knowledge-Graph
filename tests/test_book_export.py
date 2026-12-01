# -*- coding: utf-8 -*-
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.parse import unquote

from app import book_knowledge, main, store


class BookExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        paths = SimpleNamespace(db_path=root / 'test.sqlite', store_dir=root / 'store',
                                uploads_dir=root / 'uploads', ensure_dirs=lambda: None)
        patcher = mock.patch.object(store, 'PATHS', paths)
        patcher.start()
        self.addCleanup(patcher.stop)
        store.init_db()
        self.first = store.create_book('原书')
        self.second = store.create_book('另一本书')

    def test_current_revision_isolation_and_empty_book(self):
        before = main.export_book_knowledge(self.first.book_id, 'json')
        self.assertEqual(json.loads(before.body), book_knowledge.get_book_knowledge(self.first.book_id))
        store.update_book(self.first.book_id, title='新书名')
        after = main.export_book_knowledge(self.first.book_id, 'json')
        payload = json.loads(after.body)
        self.assertEqual(payload['book']['title'], '新书名')
        self.assertGreater(payload['knowledge_revision'], json.loads(before.body)['knowledge_revision'])
        self.assertEqual(payload, main.get_book_knowledge(self.first.book_id))
        self.assertIn('新书名-知识库.json', unquote(after.headers['content-disposition']))
        other = json.loads(main.export_book_knowledge(self.second.book_id, 'json').body)
        self.assertEqual(other['book']['title'], '另一本书')
        empty = main.export_book_knowledge(self.second.book_id, 'csv').body
        self.assertTrue(empty.startswith(b'\xef\xbb\xbf'))
        self.assertEqual(len(list(csv.reader(io.StringIO(empty.decode('utf-8-sig'), newline='')))), 1)
        with self.assertRaises(store.BookValidationError):
            main.export_book_knowledge('不存在', 'csv')

    def test_independent_entries_sources_evidence_and_csv_escaping(self):
        evidence = [{'page_id': '页1', 'block_ref': '页1:L1', 'line_id': 'L1', 'source_hash': '甲'},
                    {'page_id': '页1', 'block_ref': '页1:L2', 'line_id': 'L2', 'source_hash': '乙'}]
        field = lambda value: {'value': value, 'status': '已核', 'evidences': evidence}
        entries = []
        for index in (1, 2):
            entries.append({'entry_id': f'entry-{index}', 'page_id': f'页{index}', 'page_no': index,
                            'name': field('同名方'), 'status': '已核', 'evidences': evidence,
                            'raw_records': [{'source_type': '原表', '说明': f'出处{index}'}],
                            'composition': [{'herb': field('药,味"甲"\n续'), 'dose': field('一钱'),
                                             'processing': field('炒'), 'qualifier': '条件,\n"甲"',
                                             'qualifier_evidences': evidence}]})
        entries.append({'entry_id': 'entry-3', 'page_id': '页3', 'page_no': 3,
                        'name': field('同名方'), 'composition': [], 'raw_records': []})
        payload = {'book': {'title': '书'}, 'formulas': [{'name': '同名方', 'aliases': ['同名方', '别名'],
                   'entries': entries, 'has_conflict': True, 'differences': [
                       {'type': 'composition', 'entry_ids': ['entry-1', 'entry-2']},
                       {'type': 'dose_conflict', 'entry_ids': ['entry-1']}]}]}
        with mock.patch.object(main, '_knowledge', return_value=payload):
            response = main.export_book_knowledge(self.first.book_id, 'csv')
        self.assertTrue(response.body.startswith(b'\xef\xbb\xbf'))
        rows = list(csv.DictReader(io.StringIO(response.body.decode('utf-8-sig'), newline='')))
        self.assertEqual([r['entry_id'] for r in rows], ['entry-1', 'entry-2', 'entry-3'])
        self.assertEqual([r['page_id'] for r in rows], ['页1', '页2', '页3'])
        self.assertEqual(rows[0]['herb'], '药,味"甲"\n续')
        self.assertEqual(rows[0]['qualifier'], '条件,\n"甲"')
        self.assertEqual(json.loads(rows[0]['herb_evidences']), evidence)
        self.assertEqual(json.loads(rows[1]['sources'])[0]['说明'], '出处2')
        self.assertEqual(json.loads(rows[0]['aliases']), ['同名方', '别名'])
        self.assertEqual(rows[0]['entry_dose_conflict'], 'True')
        self.assertEqual(rows[1]['entry_dose_conflict'], 'False')
        self.assertEqual(rows[2]['herb'], '')
