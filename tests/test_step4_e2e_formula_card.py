"""步骤四的前序上下文回查回归；不访问真实数据库或网络。"""
import asyncio
import json
import json as json_module
import inspect
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app import main, store
from app.config import LlmConfig
from app.schemas import OCRResult
from extract import formula_card_extraction
from tests.test_formula_card_extraction import block, card, ingredient, payload
from tests.test_book_upload_api import request as upload_request


class ASGIResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self.text = body.decode('utf-8')

    def json(self):
        return json.loads(self.text)


class ASGIClient:
    def get(self, path):
        return self._call('GET', path)

    def post(self, path, json=None, data=None, files=None):
        if files is not None:
            status, result = asyncio.run(upload_request(path, data, files['file'][1]))
            return ASGIResponse(status, json_module.dumps(result, ensure_ascii=False).encode('utf-8'))
        body = b'' if json is None else json_module.dumps(json).encode('utf-8')
        return self._call('POST', path, body)

    @staticmethod
    def _call(method, path, body=b''):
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
                     'path': path, 'raw_path': path.encode(), 'query_string': b'',
                     'headers': [(b'content-type', b'application/json')] if body else [],
                     'server': ('test', 80), 'client': ('test', 1), 'root_path': ''}
            await main.app(scope, receive, send)
            return ASGIResponse(messages[0]['status'],
                                b''.join(m.get('body', b'') for m in messages))

        return asyncio.run(invoke())


class PrecedingContextLookupTests(unittest.TestCase):
    def setUp(self):
        self.pages = [
            {'page_id': 'p1', 'book_id': '书', 'page_no': 1},
            {'page_id': 'p2', 'book_id': '书', 'page_no': 2},
            {'page_id': 'p4', 'book_id': '书', 'page_no': 4},
        ]
        self.enterContext(patch.object(main.store, 'list_pages', return_value=self.pages))
        self.enterContext(patch.object(main.store, 'get_blocks', side_effect=lambda p: [block(p, 'a', '示例汤')]))

    def test_省略参数时回查页元数据(self):
        with patch.object(main.store, 'get_page_metadata', return_value=self.pages[1]) as lookup:
            leaves = main._build_preceding_half_leaves('p2')
        lookup.assert_called_once_with('p2')
        self.assertEqual([leaf.half_id for leaf in leaves], ['p1'])

    def test_仅缺书号也回查(self):
        with patch.object(main.store, 'get_page_metadata', return_value=self.pages[1]):
            self.assertEqual([x.half_id for x in main._build_preceding_half_leaves('p2', page_no=2)], ['p1'])

    def test_指定书号不一致时拒绝(self):
        with patch.object(main.store, 'get_page_metadata', return_value=self.pages[1]):
            self.assertEqual(main._build_preceding_half_leaves('p2', book_id='另一书'), [])

    def test_缺页保留截断标记(self):
        with patch.object(main.store, 'get_page_metadata', return_value=self.pages[2]):
            leaves = main._build_preceding_half_leaves('p4')
        self.assertTrue(leaves[-1].has_gap_after)

    def test_缺失或非法元数据拒绝(self):
        for meta in ({}, {'book_id': '', 'page_no': 2}, {'book_id': '书', 'page_no': True},
                     {'book_id': '书', 'page_no': '2'}):
            with self.subTest(meta=meta), patch.object(main.store, 'get_page_metadata', return_value=meta):
                self.assertEqual(main._build_preceding_half_leaves('p2'), [])


class StubCardClient:
    """按目标块和上下文生成可复现的方卡协议，绝不访问网络。"""

    def __init__(self):
        self.fail_next = False

    def chat_result(self, messages, schema):
        if self.fail_next:
            self.fail_next = False
            return SimpleNamespace(error='timeout', status='failure', content='')
        request = json.loads(messages[-1]['content'])
        targets = [b for b in request['blocks'] if b['scope'] == 'target']
        context = [b for b in request['blocks'] if b['scope'] == 'context']
        texts = {b['text']: b['line_id'] for b in targets}
        cards = []
        if context:
            anchor = next(b for b in context if b['text'] in ('示例汤', '附子示例汤'))
            ingredients = [ingredient('川附子', '製一錢半', line=texts['川附子製一錢半'])]
            if '若痛甚加细辛一钱' in texts:
                addition = ingredient('细辛', '一钱', line=texts['若痛甚加细辛一钱'])
                addition['condition'] = '若痛甚'
                ingredients.append(addition)
            cards.append(card(anchor['text'], anchor['line_id'], True,
                              ingredients=ingredients))
        elif '示例汤' in texts or '附子示例汤' in texts:
            title = '附子示例汤' if '附子示例汤' in texts else '示例汤'
            cards.append(card(title, texts[title], ingredients=[ingredient('当归', '二钱', line=texts['当归二钱'])]))
        elif '新方散' in texts:
            herb = '黄芩' if '黄芩' in texts else '黄茶'
            typo = ingredient(herb, line=texts[herb])
            if herb == '黄茶':
                typo['canonical_herb_candidate'] = '黄芩'
            conflict = ingredient('甘遂', '二錢', line=texts['甘遂二錢二錢'])
            cards.append(card('新方散', texts['新方散'], ingredients=[typo, conflict]))
        return SimpleNamespace(error='', status='success',
                               content=json.dumps(payload(*cards), ensure_ascii=False))


class Step4FormulaCardE2ETests(unittest.TestCase):
    """通过真实路由和隔离数据库检查入库、续接与校勘。"""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        dirs = {name: root / name for name in ('uploads', 'reports', 'imports')}
        for directory in dirs.values():
            directory.mkdir()
        paths = replace(main.CONFIG.paths, store_dir=root, db_path=root / 'test.sqlite3',
                        uploads_dir=dirs['uploads'], reports_dir=dirs['reports'], imports_dir=dirs['imports'])
        llm = replace(main.CONFIG.llm, extract_backend='formula_card', backend='ollama',
                      base_url='http://127.0.0.1:11434/v1')
        store_paths = SimpleNamespace(store_dir=root, db_path=paths.db_path,
                                      uploads_dir=paths.uploads_dir, reports_dir=paths.reports_dir,
                                      imports_dir=paths.imports_dir, ensure_dirs=lambda: None)
        self.enterContext(patch.object(store, 'PATHS', store_paths))
        self.enterContext(patch.object(main, 'CONFIG', replace(main.CONFIG, paths=paths, llm=llm)))
        self.enterContext(patch.object(main, 'export_graph_json'))
        self.enterContext(patch.object(main, 'kick_rebuild'))
        self.enterContext(patch.object(main, '_check_image_bytes'))
        self.enterContext(patch.object(main, '_check_ocr_adapter'))
        self.enterContext(patch.dict(main._STATE, dict(main._STATE), clear=True))
        self.stub = StubCardClient()
        self.enterContext(patch.object(formula_card_extraction, 'LocalLLMExtractor', return_value=self.stub))
        self.enterContext(patch.object(main, 'run_ocr', side_effect=self.stub_ocr))
        store.init_db()
        self.client = ASGIClient()

    @staticmethod
    def stub_ocr(path, page_id):
        # 上传文件内容标识页面；重跑读取同一份原图，返回相同块和引用。
        marker = Path(path).read_bytes().decode('ascii')
        texts = {
            'p1': ['示例汤', '当归二钱'],
            'p2': ['川附子製一錢半', '若痛甚加细辛一钱', '新方散', '黄茶', '甘遂二錢二錢', '甘草味甘平入脾经'],
            'p4': ['白芍一钱'],
            'rules': ['甘草味甘平入脾经'],
            'card': ['示例汤', '当归二钱'],
        }[marker]
        blocks = [block(page_id, f'L{i:02d}', text, i) for i, text in enumerate(texts, 1)]
        return OCRResult(page_id=page_id, blocks=blocks, image_path=str(path), is_demo=False,
                         engine='stub', model_loaded=True, source_hash='offline-fixture')

    def upload(self, book_id, marker, page_no):
        response = self.client.post(f'/api/books/{book_id}/pages', data={'page_no': str(page_no), 'auto_extract': '1'},
                                    files={'file': ('page.png', marker.encode('ascii'), 'image/png')})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()['page_id']

    def book(self):
        response = self.client.post('/api/books', json={'title': '离线方卡测试'})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()['book']['book_id']

    def page(self, page_id):
        response = self.client.get(f'/api/pages/{page_id}/ocr')
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    @staticmethod
    def triples(page):
        return {(t['head'], t['relation'], t['tail']) for t in page['triples']}

    @staticmethod
    def rows(page):
        return [(row, table['row_processing'][i]) for table in page['tables']
                if table.get('source_type') == '正文抽取'
                for i, row in enumerate(table['rows']) if i]

    def fixture_pages(self):
        book = self.book()
        return tuple(self.upload(book, marker, number) for marker, number in
                     [('p1', 1), ('p2', 2), ('p4', 4)])

    def test_cross_page_shared_dose_confirm_updates_prior_table_and_graph(self):
        def ocr(path, page_id):
            marker = Path(path).read_bytes().decode('ascii')
            texts = {'open1': ['示例汤', '当归、川芎'], 'open2': ['各二錢']}[marker]
            return OCRResult(page_id=page_id, blocks=[block(page_id, f'L{i:02d}', text, i)
                for i, text in enumerate(texts, 1)], image_path=str(path), is_demo=False,
                engine='stub', model_loaded=True, source_hash='offline-fixture')

        def chat(messages, schema):
            request = json.loads(messages[-1]['content'])
            targets = [b for b in request['blocks'] if b['scope'] == 'target']
            context = [b for b in request['blocks'] if b['scope'] == 'context']
            texts = {b['text']: b['line_id'] for b in targets}
            if context:
                anchor = next(b for b in context if b['text'] == '示例汤')
                cards = [card('示例汤', anchor['line_id'], True)]
            elif '示例汤' in texts:
                cards = [card('示例汤', texts['示例汤'], ingredients=[
                    ingredient('当归', line=texts['当归、川芎']), ingredient('川芎', line=texts['当归、川芎'])])]
            else:
                cards = []
            return SimpleNamespace(error='', status='success', content=json.dumps(payload(*cards), ensure_ascii=False))

        with patch.object(main, 'run_ocr', side_effect=ocr), patch.object(self.stub, 'chat_result', side_effect=chat):
            book = self.book()
            p1 = self.upload(book, 'open1', 1)
            before = self.page(p1)
            self.assertEqual([row[2] for row, _ in self.rows(before)], ['待核', '待核'])
            self.assertFalse(any(r == '剂量' for _, r, _ in self.triples(before)))
            p2 = self.upload(book, 'open2', 2)
            self.assertTrue(self.page(p2)['extraction']['cross_page_shared_doses'])
            state = self.client.get(f'/api/pages/{p1}/collation').json()
            candidate = state['cross_page_shared_dose_candidates'][0]
            route = f'/api/pages/{p1}/cross-page-shared-dose/confirm'
            response = self.client.post(route, json={'candidate_id': candidate['candidate_id'], 'base_version': state['content_version'] + 1})
            self.assertEqual(response.status_code, 409, response.text)
            self.assertEqual(response.json()['code'], 'version_conflict')
            self.assertEqual(self.page(p1)['tables'], before['tables'])
            self.assertEqual(self.page(p1)['triples'], before['triples'])
            response = self.client.post(route, json={'candidate_id': candidate['candidate_id'], 'base_version': state['content_version']})
            self.assertEqual(response.status_code, 200, response.text)
            after = self.page(p1)
            self.assertEqual([row[2] for row, _ in self.rows(after)], ['二錢', '二錢'])
            for name in ('当归', '川芎'):
                self.assertIn((name, '剂量', '二钱'), self.triples(after))
            for herb in after['extraction']['herb_records']:
                self.assertEqual(herb['dose_status'], '已识别')
                self.assertEqual(herb['shared_dose_evidence']['page_id'], p2)
                self.assertEqual(herb['shared_dose_evidence']['quote'], '各二錢')
            self.assertEqual(self.client.get(f'/api/pages/{p1}/graph').status_code, 200)
            self.assertEqual(self.client.get(f'/api/pages/{p1}/collation').json()['cross_page_shared_dose_candidates'], [])

    def test_cross_page_shared_dose_preserves_draft_and_survives_text_collation(self):
        def ocr(path, page_id):
            marker = Path(path).read_bytes().decode('ascii')
            texts = {'open1': ['示例汤', '麻黄、甘草'], 'open2': ['各二錢']}[marker]
            return OCRResult(page_id=page_id, blocks=[block(page_id, f'L{i:02d}', text, i)
                for i, text in enumerate(texts, 1)], image_path=str(path), is_demo=False,
                engine='stub', model_loaded=True, source_hash='offline-fixture')

        def chat(messages, schema):
            request = json.loads(messages[-1]['content'])
            targets = [b for b in request['blocks'] if b['scope'] == 'target']
            context = [b for b in request['blocks'] if b['scope'] == 'context']
            title = next((b for b in targets if b['text'] == '示例汤'), None)
            if context:
                anchor = next(b for b in context if b['text'] == '示例汤')
                cards = [card('示例汤', anchor['line_id'], True)]
            elif title:
                line = next(b for b in targets if '麻黄' in b['text'])
                dose = '三錢' if '甘草三錢' in line['text'] else ''
                cards = [card('示例汤', title['line_id'], ingredients=[
                    ingredient('麻黄', line=line['line_id']), ingredient('甘草', dose=dose, line=line['line_id'])])]
            else:
                cards = []
            return SimpleNamespace(error='', status='success', content=json.dumps(payload(*cards), ensure_ascii=False))

        with patch.object(main, 'run_ocr', side_effect=ocr), patch.object(self.stub, 'chat_result', side_effect=chat):
            book = self.book()
            p1 = self.upload(book, 'open1', 1)
            p2 = self.upload(book, 'open2', 2)
            route = f'/api/pages/{p1}/collation'
            state = self.client.get(route).json()
            source = next(b for b in state['blocks'] if '麻黄' in b['text'])
            changes = [{'block_ref': source['block_ref'], 'text': '、麻黄、甘草'}]
            draft = self.client._call('PUT', route + '/draft', json.dumps({
                'base_version': state['content_version'], 'expected_draft_version': 0, 'changes': changes
            }, ensure_ascii=False).encode('utf-8'))
            self.assertEqual(draft.status_code, 200, draft.text)
            original = self.client.get(route).json()
            candidate = original['cross_page_shared_dose_candidates'][0]
            response = self.client.post(f'/api/pages/{p1}/cross-page-shared-dose/confirm', json={
                'base_version': original['content_version'], 'candidate_id': candidate['candidate_id']})
            self.assertEqual(response.status_code, 200, response.text)
            updated = self.client.get(route).json()
            self.assertEqual(updated['draft']['payload'], original['draft']['payload'])
            self.assertEqual(updated['draft']['base_version'], updated['content_version'])
            self.assertEqual(next(b for b in updated['blocks'] if b['block_ref'] == source['block_ref'])['text'], source['text'])
            page = self.page(p1)
            self.assertEqual([row[2] for row, _ in self.rows(page)], ['二錢', '二錢'])
            for name in ('麻黄', '甘草'):
                self.assertIn((name, '剂量', '二钱'), self.triples(page))
            response = self.client.post(route + '/confirm', json={'base_version': updated['content_version'],
                'expected_draft_version': updated['draft']['draft_version'], 'changes': changes})
            self.assertEqual(response.status_code, 200, response.text)
            page = self.page(p1)
            self.assertEqual([row[2] for row, _ in self.rows(page)], ['二錢', '二錢'])
            for herb in page['extraction']['herb_records']:
                self.assertEqual(herb['dose_evidence']['page_id'], p2)
                self.assertIn((herb['herb_name'], '剂量', '二钱'), self.triples(page))
            state = self.client.get(route).json()
            self.assertIsNone(state['draft'])
            self.assertEqual(next(b for b in state['blocks'] if b['block_ref'] == source['block_ref'])['text'], changes[0]['text'])
            response = self.client.post(route + '/confirm', json={'base_version': state['content_version'],
                'changes': [{'block_ref': source['block_ref'], 'text': '、麻黄、甘草三錢'}]})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(self.client.post(f'/api/pages/{p1}/extract').status_code, 200)
            page = self.page(p1)
            herb = next(h for h in page['extraction']['herb_records'] if h['herb_name'] == '甘草')
            self.assertEqual(herb['resolved_dose'], '三錢')
            self.assertIn(('甘草', '剂量', '三钱'), self.triples(page))

    def test_continuation_gap_and_graph_table_consistency(self):
        p1, p2, p4 = self.fixture_pages()
        page2, page4 = self.page(p2), self.page(p4)
        self.assertEqual(page2['extraction']['mode'], 'formula_card')
        self.assertIn(p1, [s['prior_page_id'] for s in page2['extraction']['continuation_sources']])
        self.assertTrue(main._build_preceding_half_leaves(p4)[-1].has_gap_after)
        self.assertEqual(page4['extraction']['continuation_sources'], [])
        triples = self.triples(page2)
        self.assertIn(('川附子', '剂量', '一钱半'), triples)
        self.assertIn(('新方散', '组成', '黄茶'), triples)
        self.assertFalse(any(h == '黄茶' and r == '剂量' for h, r, _ in triples))
        self.assertTrue({('甘草', '性味', '味甘平'), ('甘草', '归经', '脾经')} & triples)
        self.assertFalse(any(h in ('示例汤', '新方散') and r == '组成' and t == '甘草'
                             for h, r, t in triples))
        row, processing = next((row, proc) for row, proc in self.rows(page2) if row[1] == '川附子')
        self.assertEqual(row, ['示例汤', '川附子', '一錢半'])
        self.assertEqual(processing['value'], '製')
        self.assertEqual(sum(1 for t in page2['triples'] if t['head'] == '新方散'
                             and t['relation'] == '组成' and t['tail'] == '黄茶'), 1)
        graph = self.client.get(f'/api/pages/{p2}/graph')
        self.assertEqual(graph.status_code, 200, graph.text)

    def test_条件加味在页面方表中保留出处(self):
        _, p2, _ = self.fixture_pages()
        page = self.page(p2)
        table, index = next((table, i) for table in page['tables']
                            for i, row in enumerate(table['rows']) if i and row[1] == '细辛')
        condition = table['row_condition'][index]
        self.assertEqual(condition['value'], '若痛甚')
        source = condition['source']['sources'][0]
        block_ref = next(b['block_ref'] for b in page['blocks'] if b['text'] == '若痛甚加细辛一钱')
        self.assertEqual(source['block_ref'], block_ref)
        self.assertEqual(source['block_raw_range'], [0, 3])
        self.assertEqual(table['row_roles'][index], 'addition')

    def test_anchor_edit_marks_only_direct_page_and_rerun_clears_dirty(self):
        p1, p2, p4 = self.fixture_pages()
        first = self.page(p1)
        ref = next(b['block_ref'] for b in first['blocks'] if b['text'] == '示例汤')
        response = self.client.post(f'/api/pages/{p1}/collation/confirm', json={
            'base_version': first['content_version'], 'changes': [{'block_ref': ref, 'text': '附子示例汤'}]})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()['ok'])
        self.assertEqual(response.json()['marked_downstream_pages'], [p2])
        self.assertIs(store.get_page_metadata(p2)['needs_recompute'], True)
        self.assertIs(store.get_page_metadata(p4)['needs_recompute'], False)
        response = self.client.post(f'/api/pages/{p2}/extract')
        self.assertEqual(response.status_code, 200, response.text)
        page = self.page(p2)
        self.assertEqual(page['extraction']['continuation_sources'][0]['formula_name'], '附子示例汤')
        self.assertIn(('附子示例汤', '组成', '川附子'), self.triples(page))
        self.assertIs(store.get_page_metadata(p2)['needs_recompute'], False)

    def test_collation_preview_failure_rollback_confirm_and_conflict(self):
        _, p2, _ = self.fixture_pages()
        route = f'/api/pages/{p2}/collation'
        response = self.client.get(route)
        self.assertEqual(response.status_code, 200, response.text)
        state = response.json()
        self.assertTrue(state['extraction']['editable'])
        typo = next(s for s in state['suggestions'] if s['kind'] == 'herb_typo'
                    and s['quote'] == '黄茶' and s['suggested_text'] == '黄芩')
        self.assertTrue(any(s['kind'] == 'field_conflict' and s['proposed_block_text'] == ''
                            for s in state['suggestions']))
        version = state['content_version']
        changes = [{'block_ref': typo['block_ref'], 'text': typo['proposed_block_text']}]
        response = self.client.post(route + '/preview', json={'base_version': version, 'changes': changes})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn('diff', response.json())
        before = self.page(p2)
        self.stub.fail_next = True
        response = self.client.post(route + '/confirm', json={'base_version': version, 'changes': changes})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['content_version'], version + 1)
        after = self.page(p2)
        for key in ('entities', 'triples', 'tables'):
            self.assertEqual(after[key], before[key], key)
        self.assertEqual(after['extracted_content_version'], before['extracted_content_version'])
        graph_stale = self.client.get(f'/api/pages/{p2}/graph').json()
        self.assertEqual(graph_stale['extraction_state'], 'content_stale')
        self.assertEqual(graph_stale['content_version'], version + 1)
        self.assertEqual(graph_stale['extracted_content_version'], before['extracted_content_version'])
        response = self.client.post(f'/api/pages/{p2}/extract')
        self.assertEqual(response.status_code, 503, response.text)
        self.assertEqual(self.client.get(f'/api/pages/{p2}/graph').json(), graph_stale)
        self.assertEqual(self.page(p2)['triples'], before['triples'])
        response = self.client.post(f'/api/pages/{p2}/extract')
        self.assertEqual(response.status_code, 200, response.text)
        updated = self.page(p2)
        self.assertIn(('新方散', '组成', '黄芩'), self.triples(updated))
        self.assertNotIn(('新方散', '组成', '黄茶'), self.triples(updated))
        self.assertTrue(any(row[1] == '黄芩' for row, _ in self.rows(updated)))
        self.assertFalse(any(row[1] == '黄茶' for row, _ in self.rows(updated)))
        response = self.client.post(route + '/confirm', json={'base_version': version, 'changes': [
            {'block_ref': typo['block_ref'], 'text': '黄连'}]})
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(response.json()['code'], 'version_conflict')
        self.assertIn(('新方散', '组成', '黄芩'), self.triples(self.page(p2)))

    def test_default_and_modes_are_independent(self):
        # 检查源码中的回退值，避免运行环境变量影响断言。
        self.assertRegex(inspect.getsource(LlmConfig),
                         r'extract_backend\s*:\s*str\s*=\s*_env\(["\x27]EXTRACT_BACKEND["\x27],\s*["\x27]auto["\x27]\)')
        book = self.book()
        with patch.object(main, 'CONFIG', replace(main.CONFIG, llm=replace(main.CONFIG.llm, extract_backend='rules'))):
            rules = self.upload(book, 'rules', 1)
        card_page = self.upload(book, 'card', 2)
        self.assertEqual(self.page(rules)['extraction']['mode'], 'rules')
        self.assertEqual(self.page(card_page)['extraction']['mode'], 'formula_card')
        for page_id in (rules, card_page):
            self.assertIn('tables', self.page(page_id))
            response = self.client.get(f'/api/pages/{page_id}/graph')
            self.assertEqual(response.status_code, 200, response.text)


if __name__ == '__main__':
    unittest.main()
