"""P1-2: published cross-page results must become stale after topology changes.

These are offline acceptance tests.  The imported fixture uses an isolated SQLite
store and a deterministic formula-card client; it never contacts an LLM server.
"""
import asyncio
import json
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit

from app import main, store
from app.schemas import OCRResult
from tests import test_step4_e2e_formula_card as fixture
from tests.test_formula_card_extraction import block, card, ingredient, payload


class Client(fixture.ASGIClient):
    @staticmethod
    def _call(method, url, body=b''):
        parts = urlsplit(url)

        async def invoke():
            messages = []
            sent = False

            async def receive():
                nonlocal sent
                if not sent:
                    sent = True
                    return {'type': 'http.request', 'body': body, 'more_body': False}
                return {'type': 'http.disconnect'}

            async def send(message):
                messages.append(message)

            scope = {'type': 'http', 'asgi': {'version': '3.0', 'spec_version': '2.4'},
                     'http_version': '1.1', 'method': method, 'scheme': 'http',
                     'path': parts.path, 'raw_path': parts.path.encode(),
                     'query_string': parts.query.encode(),
                     'headers': [(b'content-type', b'application/json')] if body else [],
                     'server': ('test', 80), 'client': ('test', 1), 'root_path': ''}
            await main.app(scope, receive, send)
            return fixture.ASGIResponse(messages[0]['status'],
                b''.join(m.get('body', b'') for m in messages))

        return asyncio.run(invoke())


class TopologyStaleTests(unittest.TestCase):
    # Reuse only fixture setup/helpers, avoiding inheritance of its unrelated tests.
    setUp_fixture = fixture.Step4FormulaCardE2ETests.setUp
    stub_ocr = staticmethod(fixture.Step4FormulaCardE2ETests.stub_ocr)
    book = fixture.Step4FormulaCardE2ETests.book
    upload = fixture.Step4FormulaCardE2ETests.upload
    page = fixture.Step4FormulaCardE2ETests.page
    rows = staticmethod(fixture.Step4FormulaCardE2ETests.rows)

    def setUp(self):
        self.setUp_fixture()
        self.client = Client()

    def upload_only(self, book, marker, number):
        response = self.client.post(f'/api/books/{book}/pages',
            data={'page_no': str(number), 'auto_extract': '0'},
            files={'file': ('page.png', marker.encode('ascii'), 'image/png')})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()['page_id']

    def patch(self, path, value):
        response = self.client._call('PATCH', path, json.dumps(value).encode())
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def move(self, page, book, number):
        return self.patch(f'/api/pages/{page}', {'book_id': book, 'page_no': number})

    def knowledge(self, book):
        response = self.client.get(f'/api/books/{book}/knowledge')
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def state(self, page, expected):
        self.assertEqual(self.page(page)['extraction_state'], expected)

    def extract(self, page):
        response = self.client.post(f'/api/pages/{page}/extract')
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_move_prior_page_away_marks_downstream_stale_and_book_extract_recovers(self):
        a, b = self.book(), self.book()
        p1 = self.upload(a, 'p1', 1)
        p2 = self.upload(a, 'p2', 2)
        before = self.page(p2)
        self.assertEqual(before['extraction_state'], 'up_to_date')
        self.assertIn(p1, [s['prior_page_id'] for s in before['extraction']['continuation_sources']])
        self.assertTrue(self.rows(before))
        self.assertTrue(before['triples'])
        old_graph = self.client.get(f'/api/pages/{p2}/graph').json()
        self.knowledge(a)  # Populate cache before the mutation.
        self.move(p1, b, 1)
        for path in (f'/api/pages/{p2}/ocr', f'/api/pages/{p2}/graph', f'/api/graph?page_id={p2}'):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()['extraction_state'], 'dependency_stale')
        stale = self.page(p2)
        for key in ('tables', 'triples', 'extraction', 'extracted_content_version'):
            self.assertEqual(stale[key], before[key], key)
        graph = self.client.get(f'/api/pages/{p2}/graph').json()
        self.assertEqual(graph['nodes'], old_graph['nodes'])
        self.assertEqual(graph['links'], old_graph['links'])
        knowledge = self.knowledge(a)
        self.assertEqual(knowledge['stats']['pending_update_count'], 1)
        self.assertEqual(next(x for x in knowledge['page_statuses'] if x['page_id'] == p2)['extraction_state'], 'dependency_stale')
        with patch.object(main, '_derive_page_structure', wraps=main._derive_page_structure) as derive:
            response = self.client.post(f'/api/books/{a}/extract')
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertIn(p2, [x['page_id'] for x in result['succeeded']])
        self.assertNotIn(p2, [x['page_id'] for x in result['skipped']])
        self.assertTrue(derive.called)
        after = self.page(p2)
        self.assertEqual(after['extraction_state'], 'up_to_date')
        self.assertEqual(self.knowledge(a)['stats']['pending_update_count'], 0)
        self.assertNotIn(p1, json.dumps(after['extraction'], ensure_ascii=False))
        self.assertNotIn(p1, json.dumps(after['tables'], ensure_ascii=False))
        self.assertNotIn(p1, json.dumps(self.client.get(f'/api/pages/{p2}/graph').json(), ensure_ascii=False))

    def test_negative_dependency_insert_prior_page_and_gap_fill_and_reorder(self):
        with self.subTest('negative dependency and move'):
            a, b = self.book(), self.book()
            p2 = self.upload(a, 'p2', 2)
            self.state(p2, 'up_to_date')
            self.assertEqual(self.page(p2)['extraction']['continuation_sources'], [])
            p1 = self.upload_only(b, 'p1', 1)
            self.knowledge(a)
            self.knowledge(b)
            self.move(p1, a, 1)
            self.assertEqual(self.knowledge(a)['stats']['page_count'], 2)
            self.assertEqual(self.knowledge(b)['stats']['page_count'], 0)
            self.assertEqual(self.knowledge(a)['stats']['pending_update_count'], 1)
            self.state(p2, 'dependency_stale')
            with patch.object(main, '_derive_page_structure', wraps=main._derive_page_structure) as derive:
                self.extract(p2)
            self.assertIn(p1, [leaf.half_id for leaf in derive.call_args.kwargs['preceding_half_leaves']])
            self.state(p2, 'up_to_date')
            self.assertIn(p1, [s['prior_page_id'] for s in self.page(p2)['extraction']['continuation_sources']])
        with self.subTest('fill gap'):
            a = self.book()
            self.upload_only(a, 'p1', 1)
            p3 = self.upload(a, 'p2', 3)
            self.state(p3, 'up_to_date')
            self.upload_only(a, 'p1', 2)
            self.state(p3, 'dependency_stale')
        with self.subTest('reorder'):
            a = self.book()
            p1 = self.upload_only(a, 'p1', 1)
            p2 = self.upload_only(a, 'p1', 2)
            p3 = self.upload(a, 'p2', 3)
            self.state(p3, 'up_to_date')
            self.patch(f'/api/books/{a}', {'page_order': [p2, p1, p3]})
            self.state(p3, 'dependency_stale')

    def test_following_shared_dose_change_marks_stale(self):
        def ocr(path, page_id):
            texts = {'open1': ['示例汤', '当归、川芎'], 'open2': ['各二錢']}[Path(path).read_bytes().decode('ascii')]
            return OCRResult(page_id=page_id, blocks=[block(page_id, f'L{i:02d}', t, i)
                for i, t in enumerate(texts, 1)], image_path=str(path), is_demo=False,
                engine='stub', model_loaded=True, source_hash='offline-fixture')

        def chat(messages, schema):
            request = json.loads(messages[-1]['content'])
            targets = [x for x in request['blocks'] if x['scope'] == 'target']
            context = [x for x in request['blocks'] if x['scope'] == 'context']
            texts = {x['text']: x['line_id'] for x in targets}
            if context:
                anchor = next(x for x in context if x['text'] == '示例汤')
                cards = [card('示例汤', anchor['line_id'], True)]
            elif '示例汤' in texts:
                cards = [card('示例汤', texts['示例汤'], ingredients=[
                    ingredient('当归', line=texts['当归、川芎']), ingredient('川芎', line=texts['当归、川芎'])])]
            else:
                cards = []
            return SimpleNamespace(error='', status='success', content=json.dumps(payload(*cards), ensure_ascii=False))

        with patch.object(main, 'run_ocr', side_effect=ocr), patch.object(self.stub, 'chat_result', side_effect=chat):
            a, b = self.book(), self.book()
            p1, p2 = self.upload(a, 'open1', 1), self.upload(a, 'open2', 2)
            state = self.client.get(f'/api/pages/{p1}/collation').json()
            candidate = state['cross_page_shared_dose_candidates'][0]
            response = self.client.post(f'/api/pages/{p1}/cross-page-shared-dose/confirm',
                json={'candidate_id': candidate['candidate_id'], 'base_version': state['content_version']})
            self.assertEqual(response.status_code, 200, response.text)
            extraction = self.page(p1)['extraction']
            self.assertTrue(extraction['applied_cross_page_shared_doses'])
            self.assertIn(p2, json.dumps(extraction['applied_cross_page_shared_doses']))
            self.state(p1, 'up_to_date')
            self.move(p2, b, 1)
            self.state(p1, 'dependency_stale')

    def test_unrelated_and_out_of_window_and_non_cross_page_stay_up_to_date(self):
        with self.subTest('following page'):
            a, b = self.book(), self.book()
            self.upload_only(a, 'p1', 1)
            p2 = self.upload(a, 'p2', 2)
            p3 = self.upload_only(a, 'p4', 3)
            self.move(p3, b, 1)
            self.state(p2, 'up_to_date')
        with self.subTest('outside three-page window'):
            a, b = self.book(), self.book()
            pages = [self.upload_only(a, 'p1', i) for i in range(1, 5)]
            with patch.object(main, '_derive_page_structure', wraps=main._derive_page_structure) as derive:
                p5 = self.upload(a, 'p2', 5)
            self.assertEqual([x.half_id for x in derive.call_args.kwargs['preceding_half_leaves']], pages[1:])
            self.move(pages[0], b, 1)
            self.state(p5, 'up_to_date')
        with self.subTest('rules mode'):
            a, b = self.book(), self.book()
            p1 = self.upload_only(a, 'p1', 1)
            with patch.object(main, 'CONFIG', replace(main.CONFIG, llm=replace(main.CONFIG.llm, extract_backend='rules'))):
                p2 = self.upload(a, 'rules', 2)
            self.assertEqual(self.page(p2)['extraction']['mode'], 'rules')
            self.move(p1, b, 1)
            self.state(p2, 'up_to_date')

    def test_legacy_cross_page_without_snapshot_marked_stale_and_preserves_artifacts(self):
        a = self.book()
        p1 = self.upload(a, 'p1', 1)
        p2 = self.upload(a, 'p2', 2)
        before = self.page(p2)
        self.assertIn(p1, [s['prior_page_id'] for s in before['extraction']['continuation_sources']])
        self.assertTrue(self.rows(before))
        self.assertTrue(before['triples'])
        old_graph = self.client.get(f'/api/pages/{p2}/graph').json()
        meta = dict(before['extraction'])
        meta.pop('dependency_snapshot', None)
        conn = store.connect()
        try:
            conn.execute('UPDATE pages SET extraction_deps=?, extraction_meta=? WHERE page_id=?',
                         ('[]', json.dumps(meta, ensure_ascii=False), p2))
            conn.execute("UPDATE schema_meta SET value='9' WHERE key='version'")
            conn.commit()
        finally:
            conn.close()
        store.init_db()
        after = self.page(p2)
        for key in ('tables', 'triples', 'extracted_content_version'):
            self.assertEqual(after[key], before[key], key)
        self.assertEqual(after['extraction']['continuation_sources'], before['extraction']['continuation_sources'])
        for path in (f'/api/pages/{p2}/ocr', f'/api/pages/{p2}/graph', f'/api/graph?page_id={p2}'):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).json()['extraction_state'], 'dependency_stale')
        graph = self.client.get(f'/api/pages/{p2}/graph').json()
        self.assertEqual(graph['nodes'], old_graph['nodes'])
        self.assertEqual(graph['links'], old_graph['links'])
        knowledge = self.knowledge(a)
        self.assertEqual(next(x for x in knowledge['page_statuses'] if x['page_id'] == p2)['extraction_state'], 'dependency_stale')


if __name__ == '__main__':
    unittest.main()
