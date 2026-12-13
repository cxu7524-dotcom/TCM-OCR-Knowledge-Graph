# -*- coding: utf-8 -*-
"""P1-1: version 9 review records must remain permanently read-only."""
import asyncio
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from app import main, store
from app.config import CONFIG
from app.schemas import Block, OCRResult
from tests.test_collation import asgi_request


class LegacyVlmReadonlyTests(unittest.TestCase):
    page_id = 'legacy-page'
    ref = 'legacy-page:L1'
    statuses = ('pending_manual', 'accepted', 'reverted')

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        paths = replace(CONFIG.paths, root=root, data_dir=root / 'data', samples_dir=root / 'samples',
                        annotation_dir=root / 'annotation', demo_dir=root / 'demo', uploads_dir=root / 'uploads',
                        store_dir=root / 'store', reports_dir=root / 'reports', db_path=root / 'store' / 'test.sqlite3',
                        web_dir=root / 'web', eval_dir=root / 'eval', imports_dir=root / 'store' / 'imports')
        paths.ensure_dirs()
        for obj, name, value in ((store, 'PATHS', paths), (store, 'CONFIG', replace(CONFIG, paths=paths)),
                                 (main, 'CONFIG', replace(main.CONFIG, paths=paths))):
            p = patch.object(obj, name, value)
            p.start()
            self.addCleanup(p.stop)
        for name in ('kick_rebuild', '_refresh_books'):
            p = patch.object(main, name)
            p.start()
            self.addCleanup(p.stop)

        page = OCRResult(page_id=self.page_id, image_path=str(root / 'page.png'), is_demo=False,
                         blocks=[Block(page_id=self.page_id, line_id='L1', block_ref=self.ref,
                                       text='原文', kind='paragraph', bbox=[0, 0, 10, 10])])
        # Create the old tables directly, before invoking any application migration.
        with closing(sqlite3.connect(str(paths.db_path))) as conn, conn:
            statement = ''
            for line in store.DDL.splitlines(keepends=True):
                statement += line
                if sqlite3.complete_statement(statement):
                    if any(statement.lstrip().startswith('CREATE TABLE IF NOT EXISTS ' + name + ' ')
                           for name in ('schema_meta', 'pages', 'blocks', 'vlm_review_items')):
                        conn.execute(statement)
                    statement = ''
            conn.execute("ALTER TABLE pages ADD COLUMN ocr_payload TEXT DEFAULT ''")
            conn.execute('ALTER TABLE pages ADD COLUMN content_version INTEGER DEFAULT 1')
            if 'expected_block_revision' in {r[1] for r in conn.execute('PRAGMA table_info(vlm_review_items)')}:
                conn.execute('ALTER TABLE vlm_review_items DROP COLUMN expected_block_revision')
            conn.execute("INSERT INTO schema_meta VALUES('version','9')")
            conn.execute('INSERT INTO pages(page_id,image_path,is_demo,created_at,ocr_payload) VALUES(?,?,?,?,?)',
                         (self.page_id, page.image_path, 0, '2024-01-01', json.dumps(page.to_dict(), ensure_ascii=False)))
            conn.execute('INSERT INTO blocks(page_id,block_ref,bbox,line_id,text,text_norm,kind,quote) VALUES(?,?,?,?,?,?,?,?)',
                         (self.page_id, self.ref, '[0,0,10,10]', 'L1', '原文', '原文', 'paragraph', '原文'))
            for status in self.statuses:
                conn.execute('''INSERT INTO vlm_review_items
                    (review_id,page_id,round_id,block_ref,line_id,before_text,before_hash,proposed_text,
                     applied_text,result_text_hash,decision_status,requires_manual_review,created_at,updated_at)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                    ('old-' + status, self.page_id, 'old-round', self.ref, 'L1', '原文',
                     store.block_text_fingerprint('原文'), '建议-' + status, '原文',
                     store.block_text_fingerprint('原文'), status, 1, '2024-01-01', '2024-01-01'))
            self.assertNotIn('expected_block_revision', {r[1] for r in conn.execute('PRAGMA table_info(vlm_review_items)')})
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertTrue({'block_revisions', 'vlm_review_events'}.isdisjoint(tables))
            self.assertEqual(conn.execute("SELECT value FROM schema_meta WHERE key='version'").fetchone()[0], '9')
        store.init_db()
        first = self.snapshot()
        store.init_db()
        self.assertEqual(self.snapshot(), first)
        with closing(store.connect()) as conn:
            self.assertEqual(conn.execute("SELECT value FROM schema_meta WHERE key='version'").fetchone()[0], store.SCHEMA_VERSION)

    def request(self, method, path, payload=None):
        body = b'' if payload is None else json.dumps(payload, ensure_ascii=False).encode('utf-8')
        return asyncio.run(asgi_request(method, path, body))

    def decision(self, review_id, action, request_id=None):
        body = {'action': action}
        if request_id is not None:
            body['request_id'] = request_id
        return self.request('POST', f'/api/pages/{self.page_id}/vlm-review/items/{review_id}/decision', body)

    def change(self, text):
        return self.request('POST', f'/api/pages/{self.page_id}/collation/confirm',
                            {'base_version': store.get_page(self.page_id)['content_version'],
                             'changes': [{'block_ref': self.ref, 'text': text}]})

    def snapshot(self):
        with closing(store.connect()) as conn:
            return (conn.execute('SELECT text FROM blocks WHERE page_id=? AND block_ref=?', (self.page_id, self.ref)).fetchone()[0],
                    conn.execute('SELECT content_version FROM pages WHERE page_id=?', (self.page_id,)).fetchone()[0],
                    conn.execute('SELECT revision FROM block_revisions WHERE page_id=? AND block_ref=?', (self.page_id, self.ref)).fetchone()[0],
                    conn.execute('SELECT COUNT(*) FROM vlm_review_events WHERE page_id=?', (self.page_id,)).fetchone()[0])

    def test_migrated_cards_remain_readable_and_readonly(self):
        status, result = self.request('GET', f'/api/pages/{self.page_id}/vlm-review/items')
        self.assertEqual(status, 200)
        items = {item['review_id']: item for item in result['items']}
        self.assertEqual(set(items), {'old-' + s for s in self.statuses})
        for old_status in self.statuses:
            with self.subTest(status=old_status):
                item = items['old-' + old_status]
                self.assertEqual(item['crop_url'], f'/api/pages/{self.page_id}/vlm-review/items/old-{old_status}/crop')
                self.assertEqual(item['proposed_text'], '建议-' + old_status)
                self.assertEqual(item['decision_status'], old_status)
                self.assertIs(item['legacy_readonly'], True)
                self.assertIs(item['can_accept'], False)
                self.assertIs(item['can_revert'], False)
                self.assertEqual(item['effective_status'], 'legacy_readonly')

    def test_restored_text_cannot_make_old_decisions_writable(self):
        for text in ('修改', '原文'):
            status, result = self.change(text)
            self.assertEqual(status, 200, result)
        before = self.snapshot()
        self.assertEqual(before[0], '原文')
        self.assertGreater(before[2], 1)
        for old_status in self.statuses:
            for action in ('accept', 'revert'):
                for request_id in (None, f'{old_status}-{action}'):
                    with self.subTest(status=old_status, action=action, request_id=request_id):
                        status, result = self.decision('old-' + old_status, action, request_id)
                        self.assertEqual(self.snapshot(), before)
                        self.assertEqual(status, 409, result)
                        self.assertEqual(result.get('code'), 'vlm_review_legacy_readonly')

    def test_new_review_events_and_migration_idempotence(self):
        for text in ('修改', '原文'):
            status, result = self.change(text)
            self.assertEqual(status, 200, result)

        def local_vlm(page, image_path, **kwargs):
            enhanced = deepcopy(page)
            enhanced.vlm_review_status = 'completed'
            enhanced.vlm_review_audit = [{'block_ref': self.ref, 'line_id': 'L1', 'before_ocr': '原文',
                                          'proposed_ocr': '新建议', 'requires_manual_review': True}]
            return enhanced

        with patch.object(main, 'vlm_connection_status', return_value={'configured': True}), \
             patch.object(main, '_page_image_path', return_value=Path('page.png')), \
             patch.object(main, 'review_ocr_with_vlm', side_effect=local_vlm):
            status, result = self.request('POST', f'/api/pages/{self.page_id}/vlm-review')
        self.assertEqual(status, 200, result)
        item = next(i for i in result['vlm_review_items'] if i['review_id'].startswith('vr-'))
        self.assertIsNotNone(item['expected_block_revision'])
        review = item['review_id']
        for action, req, expected_text in (('accept', 'new-1', '新建议'), ('revert', 'new-2', '原文'),
                                           ('accept', 'new-3', '新建议')):
            status, result = self.decision(review, action, req)
            self.assertEqual(status, 200, result)
            self.assertEqual(self.snapshot()[0], expected_text)
        events = store.list_vlm_review_events(self.page_id, review_id=review)
        self.assertEqual([e['action'] for e in events], ['accept', 'revert', 'accept'])
        self.assertEqual([e['request_id'] for e in events], ['new-1', 'new-2', 'new-3'])
        before = self.snapshot()
        status, result = self.decision(review, 'accept', 'new-3')
        self.assertEqual(status, 200, result)
        self.assertTrue(result['idempotent'])
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(len(store.list_vlm_review_events(self.page_id)), 3)
        with closing(store.connect()) as conn:
            expected = conn.execute('SELECT expected_block_revision FROM vlm_review_items WHERE review_id=?', (review,)).fetchone()[0]
        self.assertIsNotNone(expected)
        store.init_db()
        with closing(store.connect()) as conn:
            revisions = dict(conn.execute('SELECT review_id,expected_block_revision FROM vlm_review_items'))
        self.assertEqual({revisions['old-' + s] for s in self.statuses}, {None})
        self.assertEqual(revisions[review], expected)

    def test_frontend_legacy_button_state_contract(self):
        import subprocess
        source = (Path(__file__).resolve().parents[1] / 'app' / 'web' / 'workbench.js').read_text(encoding='utf-8')
        start = source.index('function vlmItemButtonState(item) {')
        end = source.index('\nasync function api(', start)
        function = source[start:end]
        script = (function + '\n'
                  + 'for (const s of ["pending_manual", "accepted", "reverted"]) {\n'
                  + '  const out = vlmItemButtonState({ decision_status: s, effective_status: "legacy_readonly", legacy_readonly: true, before_text: "原文", proposed_text: "建议", has_writable_block: true, can_accept: false, can_revert: false, readonly_reason: "历史复核记录，请重新发起复核" });\n'
                  + '  if (!out.acceptDisabled || !out.revertDisabled || out.note !== "历史复核记录，请重新发起复核") {\n'
                  + '    console.error("BAD", s, out); process.exit(1);\n'
                  + '  }\n'
                  + '}\n')
        proc = subprocess.run(['node', '-e', script], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


if __name__ == '__main__':
    unittest.main()
