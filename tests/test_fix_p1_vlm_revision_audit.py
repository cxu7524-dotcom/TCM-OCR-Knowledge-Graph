# -*- coding: utf-8 -*-
import asyncio
import json
import unittest
from contextlib import closing
from unittest.mock import patch

from app import store
from app.schemas import Block, OCRResult
from tests.test_step1_store import Step1StoreTests
from tests.test_collation import asgi_request


class RevisionAuditTests(unittest.TestCase):
    setUp = Step1StoreTests.setUp

    def page(self, texts=('原文', '另一列')):
        return OCRResult(page_id='p1', image_path='image.png', blocks=[
            Block(page_id='p1', line_id=str(i), block_ref='b' + str(i), text=text)
            for i, text in enumerate(texts)])

    def card(self, proposed):
        page = self.page()
        page.vlm_review_audit = [dict(block_ref='b0', line_id='0', before_ocr='原文',
                                      proposed_ocr=proposed, requires_manual_review=True)]
        store.save_vlm_review_text('p1', page)
        return store.list_vlm_review_items('p1')[0]['review_id']

    def post(self, review, action, request_id=None):
        body = {'action': action}
        if request_id is not None:
            body['request_id'] = request_id
        return asyncio.run(asgi_request('POST', f'/api/pages/p1/vlm-review/items/{review}/decision',
                                        json.dumps(body).encode()))

    def items(self):
        return {x['review_id']: x for x in store.list_vlm_review_items('p1')}

    def test_competing_cards(self):
        store.save_ocr_page(self.page())
        a = self.card('建议甲'); b = self.card('建议乙')
        with patch('app.main.kick_rebuild'), patch('app.main._refresh_books'):
            self.assertEqual(self.post(b, 'accept', 'b1')[0], 200)
            self.assertEqual(self.post(b, 'revert', 'b2')[0], 200)
            item = self.items()[a]
            self.assertTrue(item['superseded'])
            self.assertFalse(item['can_accept'] or item['can_revert'])
            before = store.get_page('p1')
            for req in (None, 'a1'):
                self.assertEqual(self.post(a, 'accept', req)[0], 409)
            after = store.get_page('p1')
            self.assertEqual((before['page']['blocks'], before['content_version']), (after['page']['blocks'], after['content_version']))
            self.assertEqual(self.post(b, 'accept', 'b3')[0], 200)

    def test_revisions_survive_restoration_and_recreation(self):
        for remove in (False, True):
            with self.subTest(remove=remove):
                pid = 'p1'
                if store.get_page(pid):
                    with closing(store.connect()) as conn, conn:
                        conn.execute('DELETE FROM vlm_review_items WHERE page_id=?', (pid,))
                store.save_ocr_page(self.page())
                a = self.card('建议')
                if remove:
                    store.save_vlm_review_text(pid, self.page(()))
                else:
                    store.save_vlm_review_text(pid, self.page(('修改', '另一列')))
                store.save_vlm_review_text(pid, self.page())
                self.assertTrue(self.items()[a]['superseded'])
                self.assertEqual(self.post(a, 'accept')[0], 409)

    def test_other_column_and_events_and_rollback(self):
        store.save_ocr_page(self.page()); a = self.card('建议')
        store.save_vlm_review_text('p1', self.page(('原文', '别列修改')))
        self.assertFalse(self.items()[a]['superseded'])
        with patch('app.main.kick_rebuild'), patch('app.main._refresh_books'):
            for action, req in [('accept','1'), ('revert','2'), ('accept','3')]:
                self.assertEqual(self.post(a, action, req)[0], 200)
            version = store.get_page('p1')['content_version']
            status, result = self.post(a, 'accept', '3')
            self.assertEqual((status, result['idempotent']), (200, True))
            self.assertEqual(self.post(a, 'revert', '3')[0], 409)
            self.assertEqual(store.get_page('p1')['content_version'], version)
            events = store.list_vlm_review_events('p1')
            self.assertEqual([e['action'] for e in events], ['accept', 'revert', 'accept'])
            self.assertEqual(len(asyncio.run(asgi_request('GET', '/api/pages/p1/vlm-review/items', b''))[1]['events']), 3)
            self.assertEqual(len(asyncio.run(asgi_request('GET', '/api/pages/p1/collation', b''))[1]['vlm_review_events']), 3)
            with closing(store.connect()) as conn, conn:
                conn.execute("CREATE TRIGGER fail_event BEFORE INSERT ON vlm_review_events BEGIN SELECT RAISE(ABORT, 'failure'); END")
            before = store.get_page('p1'); item = self.items()[a]
            with self.assertRaises(Exception):
                store.decide_vlm_review_item('p1', a, 'revert', request_id='4')
            after = store.get_page('p1')
            self.assertEqual((before['page']['blocks'], before['content_version']), (after['page']['blocks'], after['content_version']))
            self.assertEqual(item['decision_status'], self.items()[a]['decision_status'])
            self.assertEqual(len(store.list_vlm_review_events('p1')), 3)
