# -*- coding: utf-8 -*-
"""第四步离线验收：整书生成的调度、失败恢复与版本状态。"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from app import main, store
from extract import formula_card_extraction
from tests.test_book_import import BookImportApiTests
from tests.test_book_upload_api import BookUploadTests
from tests.test_collation import asgi_request, make_ocr
from tests.test_formula_card_extraction import card, ingredient, payload


class Step4FullAcceptanceTests(unittest.TestCase):
    setUp = BookUploadTests.setUp
    post = BookUploadTests.post
    ocr = staticmethod(BookUploadTests.ocr)

    def request(self, method, path, payload=None):
        body = b'' if payload is None else json.dumps(payload, ensure_ascii=False).encode('utf-8')
        return asyncio.run(asgi_request(method, path, body))

    def upload(self, number):
        with patch.object(main, 'run_ocr', side_effect=self.ocr):
            status, result = self.post(self.path, {'page_no': str(number)}, b'image')
        self.assertEqual(status, 200)
        return result['page_id']

    def upload_text(self, number, texts):
        def recognize(path, page_id):
            page = make_ocr(page_id, texts)
            page.image_path = path
            page.model_loaded, page.is_demo = True, False
            return page
        with patch.object(main, 'run_ocr', side_effect=recognize):
            status, result = self.post(self.path, {'page_no': str(number)}, b'image')
        self.assertEqual(status, 200)
        return result['page_id']

    def confirm_text(self, page_id, changes):
        blocks = store.get_blocks(page_id)
        version = store.content_version(page_id)
        status, result = self.request('POST', f'/api/pages/{page_id}/collation/confirm', {
            'base_version': version,
            'changes': [{'block_ref': blocks[index].block_ref, 'text': text}
                        for index, text in changes.items()],
        })
        self.assertEqual(status, 200)
        self.assertEqual(result['content_version'], version + 1)

    def test_scenario1_text_concurrency_dedup_and_recreate(self):
        config = replace(main.CONFIG, llm=replace(main.CONFIG.llm, extract_backend='rules'))
        with patch.object(main, 'CONFIG', config):
            pid = self.upload_text(1, ['四物汤', '当归三钱', '川芎二钱'])
            self.confirm_text(pid, {1: '当归四钱'})
            self.confirm_text(pid, {1: '当归五钱'})
            self.assertEqual(store.content_version(pid), 3)
            original = main._derive_page_structure

            def paused(started, release):
                def derive(*args, **kwargs):
                    started.set()
                    if not release.wait(10):
                        raise TimeoutError('等待抽取放行超时')
                    return original(*args, **kwargs)
                return derive

            started, release = threading.Event(), threading.Event()
            before = store.get_page(pid)['extracted_content_version']
            with ThreadPoolExecutor(max_workers=2) as pool, patch.object(main, '_derive_page_structure', side_effect=paused(started, release)):
                future = pool.submit(self.request, 'POST', f'/api/pages/{pid}/extract')
                try:
                    self.assertTrue(started.wait(10))
                    self.confirm_text(pid, {1: '当归六钱'})
                    self.assertEqual(store.content_version(pid), 4)
                finally:
                    release.set()
                self.assertEqual(future.result(timeout=10)[0], 409)
            self.assertEqual(store.get_page(pid)['extracted_content_version'], before)

            started, release, waiting = threading.Event(), threading.Event(), threading.Event()
            with ThreadPoolExecutor(max_workers=2) as pool, patch.object(main, '_derive_page_structure', side_effect=paused(started, release)) as derive:
                first = pool.submit(self.request, 'POST', f'/api/pages/{pid}/extract')
                try:
                    self.assertTrue(started.wait(10))
                    with main._EXTRACT_FLIGHT_LOCK:
                        flights = [value for key, value in main._EXTRACT_IN_FLIGHT.items() if key[0] == pid]
                        self.assertEqual(len(flights), 1)
                        event = flights[0]['event']
                    original_wait = event.wait
                    def observe_wait(*args, **kwargs):
                        waiting.set()
                        return original_wait(*args, **kwargs)
                    with patch.object(event, 'wait', side_effect=observe_wait):
                        second = pool.submit(self.request, 'POST', f'/api/pages/{pid}/extract')
                        self.assertTrue(waiting.wait(10))
                        release.set()
                        results = [first.result(timeout=10), second.result(timeout=10)]
                finally:
                    release.set()
                self.assertEqual(derive.call_count, 1)
            for status, result in results:
                self.assertEqual(status, 200)
                self.assertEqual(result['extracted_content_version'], 4)

            pid_recreate = self.upload_text(2, ['四物汤', '当归三钱'])
            started, release = threading.Event(), threading.Event()
            with ThreadPoolExecutor(max_workers=1) as pool, patch.object(main, '_derive_page_structure', side_effect=paused(started, release)):
                future = pool.submit(self.request, 'POST', f'/api/pages/{pid_recreate}/extract')
                try:
                    self.assertTrue(started.wait(10))
                    store.delete_page(pid_recreate)
                    store.save_ocr_page(make_ocr(pid_recreate, ['新页面正文']), book_id=self.book, page_no=2)
                finally:
                    release.set()
                self.assertEqual(future.result(timeout=10)[0], 409)
            self.assertIsNone(store.get_page(pid_recreate)['extracted_content_version'])
            self.assertEqual(store.get_blocks(pid_recreate)[0].text, '新页面正文')

    def test_scenario2_failure_rollback_retry_and_empty_success(self):
        config = replace(main.CONFIG, llm=replace(main.CONFIG.llm, extract_backend='rules'))
        with patch.object(main, 'CONFIG', config):
            pid = self.upload_text(1, ['四物汤', '当归三钱', '川芎二钱'])
            self.assertEqual(self.request('POST', f'/api/pages/{pid}/extract')[0], 200)
            old = store.get_page(pid)
            keys = ('formula_extraction', 'entities', 'triples', 'extracted_content_version')
            self.assertEqual(old['extracted_content_version'], 1)
            self.assertTrue(old['formula_extraction']['formulas'])
            self.confirm_text(pid, {1: '当归五钱', 2: '白芍三钱'})
            for target, name in ((main, '_derive_page_structure'), (store, 'save_page_extraction')):
                with patch.object(target, name, side_effect=RuntimeError('模拟失败')):
                    with self.assertRaises(RuntimeError):
                        self.request('POST', f'/api/pages/{pid}/extract')
                current = store.get_page(pid)
                for key in keys:
                    self.assertEqual(current[key], old[key], key)
            status, result = self.request('POST', f'/api/pages/{pid}/extract')
            self.assertEqual(status, 200)
            self.assertEqual(result['extracted_content_version'], 2)
            current = store.get_page(pid)
            output = json.dumps({key: current[key] for key in keys}, ensure_ascii=False)
            for text in ('白芍', '五钱', '三钱'):
                self.assertIn(text, output)
            empty = self.upload_text(2, ['凡例一则，聊记岁月而已'])
            status, result = self.request('POST', f'/api/pages/{empty}/extract')
            self.assertEqual(status, 200)
            page = store.get_page(empty)
            self.assertFalse(page['formula_extraction']['formulas'])
            self.assertEqual(page['entities'], [])
            self.assertEqual(page['extracted_content_version'], page['content_version'])
            self.assertEqual(result['extraction_state'], 'up_to_date')

    def test_scenario3_legacy_migration_and_mixed_book_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = SimpleNamespace(store_dir=root, db_path=root / 'legacy.sqlite3',
                                    uploads_dir=root, ensure_dirs=lambda: None)
            with patch.object(store, 'PATHS', paths):
                store.init_db()
                for pid in ('product', 'empty', 'ocr'):
                    store.save_ocr_page(make_ocr(pid, ['旧库正文']))
                with closing(store.connect()) as conn, conn:
                    conn.execute("UPDATE schema_meta SET value='7' WHERE key='version'")
                    conn.execute("UPDATE pages SET content_version=3, extraction_meta=? WHERE page_id='empty'",
                                 (json.dumps({'status': 'completed'}),))
                    conn.execute("INSERT INTO formula_extractions(page_id,payload) VALUES('product','{}')")
                    conn.execute('ALTER TABLE pages DROP COLUMN extracted_content_version')
                    conn.execute('ALTER TABLE pages DROP COLUMN extraction_deps')
                store.init_db()
                for pid, expected in (('product', 1), ('empty', 3), ('ocr', None)):
                    self.assertEqual(store.get_page(pid)['extracted_content_version'], expected)
                    if expected is not None:
                        self.assertEqual(store.get_page(pid)['content_version'], expected)

        config = replace(main.CONFIG, llm=replace(main.CONFIG.llm, extract_backend='rules'))
        with patch.object(main, 'CONFIG', config):
            p1 = self.upload_text(1, ['独活寄生散原稿'])
            p2 = self.upload_text(2, ['四物汤', '当归三钱', '川芎二钱'])
            p3 = self.upload_text(3, ['桂枝汤', '桂枝三钱', '甘草二钱'])
            p4 = self.upload_text(4, ['四物汤', '当归三钱', '白芍二钱'])
            for pid in (p2, p3, p4):
                self.assertEqual(self.request('POST', f'/api/pages/{pid}/extract')[0], 200)
            old = store.get_page(p2)
            self.assertTrue(old['formula_extraction']['formulas'])
            self.assertTrue(old['entities'])
            self.assertTrue(old['triples'])
            self.confirm_text(p2, {1: '当归五钱'})
            for key in ('formula_extraction', 'entities', 'triples'):
                self.assertEqual(store.get_page(p2)[key], old[key])
            store.mark_pages_needs_recompute([p3], '前页方题已修改')
            for pid, state in zip((p1, p2, p3, p4), ('not_generated', 'content_stale', 'dependency_stale', 'up_to_date')):
                self.assertEqual(main._state_fields(store.get_page(pid))['extraction_state'], state)
            status, knowledge = self.request('GET', f'/api/books/{self.book}/knowledge')
            self.assertEqual(status, 200)
            for key, expected in (('pending_generate_count', 1), ('pending_update_count', 2), ('up_to_date_count', 1)):
                self.assertEqual(knowledge['stats'][key], expected)
            status, data = asyncio.run(asgi_request('GET', f'/api/books/{self.book}/export',
                                                    query=b'format=json', raw=True))
            self.assertEqual(status, 200)
            exported = json.loads(data.decode('utf-8-sig'))
            self.assertIn(p1, json.dumps(exported, ensure_ascii=False))
            status, data = asyncio.run(asgi_request('GET', f'/api/books/{self.book}/export',
                                                    query=b'format=csv', raw=True))
            self.assertEqual(status, 200)
            self.assertIn('当归', data.decode('utf-8-sig'))
            status, page = self.request('GET', f'/api/pages/{p1}/ocr')
            self.assertEqual(status, 200)
            self.assertIn('独活寄生散原稿', [block['text'] for block in page['blocks']])
            for pid, question in ((p1, '独活寄生散原稿'), (p4, '四物汤有哪些药物')):
                status, answer = self.request('POST', '/api/qa', {'book_id': self.book, 'page_id': pid,
                                                                  'question': question, 'mode': 'fast'})
                self.assertEqual(status, 200)
                self.assertTrue(answer)

        node = shutil.which('node')
        if node:
            script = r'''const fs = require('fs'), vm = require('vm'), assert = require('assert');
const source = fs.readFileSync(process.argv[1], 'utf8');
const fn = source.slice(source.indexOf('function resolveEvidenceLocation('), source.indexOf('window.resolveEvidenceLocation'));
vm.runInThisContext(fn);
const page = {blocks: [{block_ref: 'p:l1', line_id: 'l1', text: '新文当归三钱'}]};
let r = resolveEvidenceLocation(page, 'p:l1', '当归', [0, 2]);
assert(r.found && JSON.stringify(r.charRange) === '[2,4]');
r = resolveEvidenceLocation(page, 'p:l1', '川芎', [0, 2]);
assert(r.found && r.charRange === null && r.note);
r = resolveEvidenceLocation(page, 'p:missing', '当归', [0, 2]);
assert(!r.found && r.reason);
'''
            subprocess.run([node, '-e', script, str(Path(main.__file__).parent / 'web' / 'workbench.js')],
                           check=True, capture_output=True, text=True, timeout=10)

    def test_scenario4_batch_import_configs_and_restart_recovery(self):
        fixture = BookImportApiTests(methodName='runTest')
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()

        result, route, book, _ = fixture.start(auto_extract=False)
        self.assertFalse(result['job']['auto_extract'])
        with patch.object(main, '_extract_page_now') as extract:
            first = fixture.next_page(route)
            self.assertTrue(first['ok'])
            first_page = store.get_page(first['item']['page_id'])
            self.assertTrue(first_page['page']['blocks'])
            self.assertIsNone(first_page['extracted_content_version'])
            status, saved = fixture.request('GET', route)
            self.assertEqual(status, 200)
            self.assertIs(saved['job']['auto_extract'], False)
            with patch.object(main, 'run_ocr', side_effect=RuntimeError('模拟识别失败')):
                failed = fixture.next_page(route)
            self.assertFalse(failed['ok'])
            self.assertEqual(failed['item']['failure_stage'], 'ocr')
            item = failed['item']['item_id']
            status, retry = fixture.request('POST', f'{route}/items/{item}/process')
            self.assertEqual(status, 200)
            self.assertTrue(retry['ok'])
            second_page = store.get_page(retry['item']['page_id'])
            self.assertTrue(second_page['page']['blocks'])
            self.assertIsNone(second_page['extracted_content_version'])
            extract.assert_not_called()

        result, route, book, _ = fixture.start()
        self.assertTrue(result['job']['auto_extract'])
        with patch.object(main, '_extract_page_now', side_effect=RuntimeError('模拟抽取失败')):
            failed = fixture.next_page(route)
        self.assertFalse(failed['ok'])
        self.assertEqual(failed['item']['failure_stage'], 'extract')
        item = failed['item']['item_id']
        page_id, page_no = failed['item']['page_id'], failed['item']['target_page_no']
        self.assertTrue(page_id)
        self.assertIsNotNone(page_no)
        calls = fixture.ocr_mock.call_count
        revised = main.OCRResult.from_dict(store.get_page(page_id)['page'])
        revised.blocks[0].text = '重试保留当前正文'
        store.save_vlm_review_text(page_id, revised)
        with patch.object(main, '_STATE', {**main._STATE, 'page_id': None, 'ocr': None,
                                           'blocks': [], 'graph': None}):
            status, saved = fixture.request('GET', route)
            self.assertEqual(status, 200)
            persisted = next(row for row in saved['items'] if row['item_id'] == item)
            self.assertEqual((persisted['failure_stage'], persisted['page_id'], persisted['target_page_no']),
                             ('extract', page_id, page_no))
            status, retry = fixture.request('POST', f'{route}/items/{item}/process')
            self.assertEqual(status, 200)
            self.assertTrue(retry['ok'])
        self.assertEqual(fixture.ocr_mock.call_count, calls)
        self.assertEqual((retry['item']['page_id'], retry['item']['target_page_no']), (page_id, page_no))
        page = store.get_page(page_id)
        self.assertEqual(page['page']['blocks'][0]['text'], '重试保留当前正文')
        self.assertEqual(page['extracted_content_version'], page['content_version'])

        with patch.object(store, 'record_import_item_ocr_saved', side_effect=RuntimeError('模拟进度写入中断')):
            interrupted = fixture.next_page(route)
        self.assertFalse(interrupted['ok'])
        pages = store.list_pages(book)
        self.assertEqual(len(pages), 2)
        calls = fixture.ocr_mock.call_count
        item = interrupted['item']['item_id']
        status, retry = fixture.request('POST', f'{route}/items/{item}/process')
        self.assertEqual(status, 200)
        self.assertTrue(retry['ok'])
        self.assertEqual(fixture.ocr_mock.call_count, calls)
        self.assertEqual(len(store.list_pages(book)), len(pages))
        self.assertIn(retry['item']['page_id'], [page['page_id'] for page in pages])

    def test_scenario5_cross_page_dependency_and_shared_dose(self):
        config = replace(main.CONFIG, llm=replace(main.CONFIG.llm, extract_backend='formula_card', backend='ollama', base_url='http://127.0.0.1:11434'))

        def chat(messages, schema):
            request = json.loads(messages[-1]['content'])
            targets = [b for b in request['blocks'] if b['scope'] == 'target']
            context = [b for b in request['blocks'] if b['scope'] == 'context']
            texts = {b['text']: b['line_id'] for b in targets}
            if context:
                anchor = next(b for b in context if b['text'] == '四物汤')
                herbs = [ingredient('白芍', line=texts['白芍'])] if '白芍' in texts else []
                cards = [card('四物汤', anchor['line_id'], True, ingredients=herbs)]
            elif '四物汤' in texts:
                line = next(b for b in targets if '当归' in b['text'])
                herbs = [ingredient(name, line=line['line_id']) for name in ('川芎', '当归')
                         if name in line['text']]
                cards = [card('四物汤', texts['四物汤'], ingredients=herbs)]
            else:
                cards = []
            return SimpleNamespace(error='', status='success',
                                   content=json.dumps(payload(*cards), ensure_ascii=False))

        stub = SimpleNamespace(chat_result=chat)
        with patch.object(main, 'CONFIG', config), \
             patch.object(formula_card_extraction, 'LocalLLMExtractor', return_value=stub):
            p1 = self.upload_text(1, ['四物汤', '当归'])
            p2 = self.upload_text(2, ['各三钱', '白芍'])
            for pid in (p1, p2):
                self.assertEqual(self.request('POST', f'/api/pages/{pid}/extract')[0], 200)
            status, state = self.request('GET', f'/api/pages/{p1}/collation')
            self.assertEqual(status, 200)
            candidate = state['cross_page_shared_dose_candidates'][0]
            status, _ = self.request('POST', f'/api/pages/{p1}/cross-page-shared-dose/confirm', {
                'base_version': state['content_version'], 'candidate_id': candidate['candidate_id']})
            self.assertEqual(status, 200)

            def assert_shared_dose():
                extraction = store.get_page(p1)['extraction']
                self.assertTrue(extraction['applied_cross_page_shared_doses'])
                herb = next(h for h in extraction['herb_records'] if h['herb_name'] == '当归')
                self.assertEqual(herb['resolved_dose'], '三钱')
                self.assertEqual(herb['shared_dose_evidence']['page_id'], p2)
            assert_shared_dose()

            started, release = threading.Event(), threading.Event()
            original = main._derive_page_structure
            def paused(*args, **kwargs):
                started.set()
                if not release.wait(10):
                    raise TimeoutError('等待下游抽取超时')
                return original(*args, **kwargs)
            with ThreadPoolExecutor(max_workers=1) as pool, \
                 patch.object(main, '_derive_page_structure', side_effect=paused):
                future = pool.submit(self.request, 'POST', f'/api/pages/{p2}/extract')
                try:
                    self.assertTrue(started.wait(10))
                    self.confirm_text(p1, {1: '川芎、当归'})
                    self.assertTrue(store.get_page_metadata(p2)['needs_recompute'])
                finally:
                    release.set()
                status, conflict = future.result(timeout=10)
                self.assertEqual(status, 409)
                self.assertEqual(conflict['code'], 'extraction_dependency_stale')
            self.assertEqual(main._state_fields(store.get_page(p2))['extraction_state'], 'dependency_stale')
            for pid in (p1, p2):
                self.assertEqual(self.request('POST', f'/api/pages/{pid}/extract')[0], 200)
                self.assertEqual(main._state_fields(store.get_page(pid))['extraction_state'], 'up_to_date')
            assert_shared_dose()
            continuation = store.get_page(p2)['extraction']
            self.assertTrue(any(source['prior_page_id'] == p1 for source in continuation['continuation_sources']))
            self.assertTrue(any(herb['herb_name'] == '白芍' for herb in continuation['herb_records']))

    def test_book_extract_skips_fresh_continues_after_failure_and_retries(self):
        config = replace(main.CONFIG, llm=replace(main.CONFIG.llm, extract_backend='rules'))
        with patch.object(main, 'CONFIG', config):
            pages = [self.upload(n) for n in range(1, 5)]
            self.assertEqual(self.post(f'/api/pages/{pages[0]}/extract')[0], 200)
            self.assertEqual(self.post(f'/api/pages/{pages[2]}/extract')[0], 200)
            store.mark_pages_needs_recompute([pages[2]], '前页方题已修改')
            calls = []
            original = main._extract_page_now

            def extract(pid):
                calls.append(pid)
                if pid == pages[1]:
                    raise RuntimeError('模拟抽取失败')
                return original(pid)

            with patch.object(main, '_extract_page_now', side_effect=extract):
                status, result = self.request('POST', f'/api/books/{self.book}/extract')
            self.assertEqual(status, 200)
            self.assertEqual(calls, pages[1:])
            self.assertEqual(result['summary'], {'succeeded': 2, 'failed': 1, 'conflicted': 0, 'skipped': 1})
            self.assertEqual(result['failed_page_ids'], [pages[1]])
            self.assertEqual(result['skipped'][0]['page_id'], pages[0])
            status, retry = self.request('POST', f'/api/books/{self.book}/extract',
                                         {'page_ids': result['failed_page_ids']})
            self.assertEqual(status, 200)
            self.assertEqual([row['page_id'] for row in retry['succeeded']], [pages[1]])
            self.assertTrue(all(main._state_fields(store.get_page(pid))['extraction_state'] == 'up_to_date'
                                for pid in pages))
