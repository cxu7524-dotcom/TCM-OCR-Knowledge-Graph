from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace

from app.schemas import OCRResult
from tests.test_formula_card_extraction import block, card, ingredient, payload
from unittest.mock import patch
import json

from app import main, store
from tests.test_step4_e2e_formula_card import Step4FormulaCardE2ETests


class CrossPageSnapshotTests(Step4FormulaCardE2ETests):
    """离线方卡抽取与数据库写入交错时的发布回归。"""

    def setUp(self):
        super().setUp()
        llm = replace(main.CONFIG.llm, backend='ollama', base_url='http://127.0.0.1:11434')
        self.enterContext(patch.object(main, 'CONFIG', replace(main.CONFIG, llm=llm)))

    def upload_ocr_only(self, book_id, marker, page_no):
        response = self.client.post(f'/api/books/{book_id}/pages',
            data={'page_no': str(page_no), 'auto_extract': '0'},
            files={'file': ('page.png', marker.encode('ascii'), 'image/png')})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()['page_id']

    def paused_extraction(self, page_id, change, *, concurrent=False):
        entered, resume = Event(), Event()
        original = main._derive_page_structure
        contexts, guard = [], Lock()
        first = [True]

        def derive(*args, **kwargs):
            leaves = kwargs.get('preceding_half_leaves') or []
            contexts.append([leaf.half_id for leaf in leaves])
            with guard:
                pause = first[0]
                first[0] = False
            if pause:
                entered.set()
                if not resume.wait(45):
                    raise AssertionError('等待恢复抽取超时')
            return original(*args, **kwargs)

        with patch.object(main, '_derive_page_structure', side_effect=derive):
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix='extract-test') as pool:
                old = pool.submit(self.client.post, f'/api/pages/{page_id}/extract')
                try:
                    self.assertTrue(entered.wait(15))
                    change()
                    if concurrent:
                        result = pool.submit(self.client.post, f'/api/pages/{page_id}/extract').result(timeout=10)
                    else:
                        result = None
                finally:
                    resume.set()
                old_result = old.result(timeout=30)
        return old_result, result, contexts

    def test_cross_book_concurrent_requests_are_independent(self):
        a, b = self.book(), self.book()
        a1, b1 = self.upload(a, 'p1', 1), self.upload(b, 'p1', 1)
        target = self.upload(a, 'p2', 2)
        old, result, contexts = self.paused_extraction(
            target, lambda: store.move_page(target, b, page_no=2), concurrent=True)
        self.assertEqual(old.status_code, 409, old.text)
        self.assertEqual(old.json()['code'], 'extraction_dependency_stale')
        self.assertEqual(contexts[:2], [[a1], [b1]])
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()['page_id'], target)
        extraction = store.get_page(target)['extraction']
        sources = [item['prior_page_id'] for item in extraction['continuation_sources']]
        self.assertIn(b1, sources)
        self.assertNotIn(a1, sources)
        self.assertEqual(extraction, result.json()['extraction'])

    def test_move_preserves_previous_result_and_marks_stale(self):
        a, b = self.book(), self.book()
        self.upload(a, 'p1', 1)
        b1 = self.upload(b, 'p1', 1)
        target = self.upload(a, 'p2', 2)
        before = store.get_page(target)
        old, _, _ = self.paused_extraction(target, lambda: store.move_page(target, b, page_no=2))
        self.assertEqual(old.status_code, 409, old.text)
        self.assertEqual(old.json()['code'], 'extraction_dependency_stale')
        after = store.get_page(target)
        self.assertEqual(after['extraction'], before['extraction'])
        self.assertEqual(after['extracted_content_version'], before['extracted_content_version'])
        self.assertTrue(after['needs_recompute'])
        self.assertEqual(after['recompute_reason'], '页面归属或页序已变化')
        main._extract_page_now(target)
        self.assertIn(b1, [item['prior_page_id'] for item in store.get_page(target)['extraction']['continuation_sources']])

    def test_reorder_rejects_old_result(self):
        a = self.book()
        self.upload(a, 'p1', 1)
        target = self.upload(a, 'p2', 2)
        old, _, _ = self.paused_extraction(target, lambda: store.move_page(target, a, page_no=3))
        self.assertEqual(old.status_code, 409, old.text)
        self.assertEqual(old.json()['code'], 'extraction_dependency_stale')

    def test_preceding_negative_dependencies_and_unrelated_pages(self):
        for scenario in ('first', 'insert', 'move', 'modify', 'unrelated'):
            with self.subTest(scenario=scenario):
                a, b = self.book(), self.book()
                prior = None if scenario == 'first' else self.upload(a, 'p1', 1)
                target = self.upload(a, 'p2', 3 if scenario == 'insert' else 2)
                def change():
                    if scenario == 'first':
                        self.upload_ocr_only(a, 'p1', 1)
                    elif scenario == 'insert':
                        self.upload_ocr_only(a, 'p1', 2)
                    elif scenario == 'move':
                        store.move_page(prior, b, page_no=1)
                    elif scenario == 'modify':
                        self.change_text(prior)
                    else:
                        self.upload_ocr_only(a, 'p4', 5)
                old, _, _ = self.paused_extraction(target, change)
                if scenario == 'unrelated':
                    self.assertEqual(old.status_code, 200, old.text)
                else:
                    self.assertEqual(old.status_code, 409, old.text)
                    self.assertEqual(old.json()['code'], 'extraction_dependency_stale')

    def change_text(self, page_id):
        snap = store.get_page_extraction_snapshot(page_id)
        ocr = snap['ocr']
        ocr.blocks[0].text += '增'
        store.save_vlm_review_text(page_id, ocr, expected_content_version=snap['content_version'])

    def test_following_shared_dose_evidence_is_dependency(self):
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
            a = self.book()
            target, following = self.upload(a, 'open1', 1), self.upload(a, 'open2', 2)
            state = self.client.get(f'/api/pages/{target}/collation').json()
            candidate = state['cross_page_shared_dose_candidates'][0]
            response = self.client.post(f'/api/pages/{target}/cross-page-shared-dose/confirm',
                json={'candidate_id': candidate['candidate_id'], 'base_version': state['content_version']})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertTrue(store.get_page(target)['extraction']['applied_cross_page_shared_doses'])
            old, _, _ = self.paused_extraction(target, lambda: self.change_text(following))
            self.assertEqual(old.status_code, 409, old.text)
            self.assertEqual(old.json()['code'], 'extraction_dependency_stale')
