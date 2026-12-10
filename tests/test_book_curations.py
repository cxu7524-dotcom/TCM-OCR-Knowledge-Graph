import copy
import csv
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from app import store
from app.book_export import knowledge_csv
from app.schemas import Block, Entity, OCRResult, Triple
from graph.book_aggregate import build_book_knowledge


def field(value, ref):
    return {'value': value, 'status': '已识别', 'source': {'sources': [{'block_ref': ref}]}}


class BookCurationsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.paths = SimpleNamespace(db_path=root / 'test.sqlite3', store_dir=root,
                                     uploads_dir=root, ensure_dirs=lambda: (root / 'pages').mkdir(exist_ok=True))
        self.patch = mock.patch.object(store, 'PATHS', self.paths)
        self.patch.start()
        store.init_db()
        self.book = store.create_book('测试书').book_id

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    def save(self, pid, no, texts, formulas=None, hints=None, audits=None, source_hash=None):
        blocks = [Block(page_id=pid, line_id=f'l{i}', block_ref=f'{pid}-r{i}', text=text,
                        bbox=[i * 10, 1, i * 10 + 8, 9], reading_order=i,
                        source_hash=f'{pid}-block') for i, text in enumerate(texts)]
        extraction = {'formulas': formulas or [], 'continuation_hints': hints or []}
        store.save_page(OCRResult(page_id=pid, image_path='原图', source_hash=source_hash or pid + '-hash', blocks=blocks),
                        entities=[Entity(page_id=pid, type='方剂', name='桂枝汤', block_ref=f'{pid}-r0')],
                        triples=[Triple(page_id=pid, head='桂枝汤', relation='主治', tail='发热',
                                        relation_evidence=[{'block_ref': f'{pid}-r0'}])],
                        unresolved=audits or [], formula_extraction=extraction, extraction_meta={'source': '测试'},
                        book_id=self.book, page_no=no)

    def knowledge(self):
        return build_book_knowledge(store.read_knowledge_snapshot(self.book))

    def curate(self, kind, key, pages, payload, note=''):
        return store.upsert_book_curation(self.book, kind, key, page_ids=pages, payload=payload, note=note)

    def formula(self, pid, name='桂枝汤', herb='桂枝', dose='三两'):
        return {'name_field': field(name, f'{pid}-r0'), 'rows': [
            {'herb': field(herb, f'{pid}-r1'), 'dose': field(dose, f'{pid}-r2') if dose else {'value': '', 'status': '未载'}}]}

    def test_upgrade_v5_preserves_facts_and_indexes(self):
        self.save('p', 1, ['桂枝汤', '桂枝', '三两'], [self.formula('p')], audits=[{'reason': '待核'}])
        before = store.get_page('p')
        with closing(store.connect()) as conn, conn:
            indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name != 'book_curations'")}
            conn.execute('DROP TABLE book_curations')
            conn.execute("UPDATE schema_meta SET value='5' WHERE key='version'")
        store.init_db()
        self.assertEqual(store.get_page('p'), before)
        self.assertEqual(store.get_book(self.book).title, '测试书')
        with closing(store.connect()) as conn:
            self.assertEqual(conn.execute("SELECT value FROM schema_meta WHERE key='version'").fetchone()[0], store.SCHEMA_VERSION)
            after = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
            self.assertTrue(indexes <= after)
            self.assertTrue({'ix_curations_book', 'ix_curations_target', 'ux_curations_active'} <= after)

    def test_version_six_missing_table_is_repaired(self):
        with closing(store.connect()) as conn, conn:
            conn.execute('DROP TABLE book_curations')
        store.init_db()
        store.init_db()
        with closing(store.connect()) as conn:
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE tbl_name='book_curations'")}
        self.assertTrue({'book_curations', 'ix_curations_book', 'ix_curations_target', 'ux_curations_active'} <= names)
        self.assertEqual(store.get_book(self.book).title, '测试书')

    def test_confirm_continuation_and_revoke_restores_baseline(self):
        h1 = [{'reason': '页尾有方名但尚未看到组方', 'passage': {'sources': [{'block_ref': 'a-r0', 'text': '桂枝汤'}]}}]
        h2 = [{'reason': '页首有配伍文字但没有本页起方', 'passage': {'sources': [{'block_ref': 'b-r0', 'text': '甘草'}]}}]
        self.save('a', 1, ['桂枝汤', '桂枝', '三两'], [self.formula('a')], h1)
        source = {'name_field': {'value': '无名方', 'status': '无名方'}, 'rows': [
            {'herb': field('甘草', 'b-r0'), 'dose': {'value': '', 'status': '未载'}}]}
        self.save('b', 2, ['甘草'], [source], h2)
        baseline = self.knowledge()
        hint = baseline['cross_page_hints'][0]
        record = self.curate('continuation_link', hint['target_key'], ['a', 'b'],
            {'action': 'confirm', 'previous_page_id': 'a', 'next_page_id': 'b',
             'target_entry_id': hint['target_entries'][0]['entry_id'],
             'source_entry_id': hint['source_candidates'][0]['entry_id']})
        result = self.knowledge()
        entry = next(e for g in result['formulas'] for e in g['entries'] if e['page_id'] == 'a')
        self.assertEqual([r['herb']['value'] for r in entry['composition']], ['桂枝', '甘草'])
        self.assertEqual([(r['herb']['evidences'][0]['page_id'], r['herb']['evidences'][0]['quote'],
                           r['herb']['evidences'][0]['bbox']) for r in entry['composition']],
                         [('a', '桂枝', [10, 1, 18, 9]), ('b', '甘草', [0, 1, 8, 9])])
        self.assertEqual(result['cross_page_hints'][0]['status'], '已核准')
        store.revoke_book_curation(self.book, record.curation_id)
        restored = self.knowledge()
        for key in ('formulas', 'graph', 'cross_page_hints'):
            self.assertEqual(restored[key], baseline[key])

    def test_spelling_edits_group_graph_and_csv(self):
        self.save('a', 1, ['桂枝汤', '桂枝', '三两'], [self.formula('a')])
        self.save('b', 2, ['桂枝烫', '桂技', '三两'], [self.formula('b', '桂枝烫', '桂技')])
        entry = next(e for g in self.knowledge()['formulas'] for e in g['entries'] if e['page_id'] == 'b')
        for path, old, new in [('name', '桂枝烫', '桂枝汤'), ('composition[0].herb', '桂技', '桂枝')]:
            self.curate('formula_field_edit', path, ['b'], {'entry_id': entry['entry_id'], 'field': path,
                        'original_value': old, 'curated_value': new}, '人工校对')
        result = self.knowledge()
        self.assertEqual(len(result['formulas']), 1)
        group = result['formulas'][0]
        self.assertEqual(len(group['entries']), 2)
        self.assertFalse(group['has_conflict'])
        self.assertEqual(group['differences'], [])
        edited = next(e for e in group['entries'] if e['page_id'] == 'b')
        self.assertEqual((edited['name']['raw_ocr_value'], edited['composition'][0]['herb']['raw_ocr_value']), ('桂枝烫', '桂技'))
        marked = [x for x in result['graph']['nodes'] + result['graph']['links'] if x.get('curated')]
        self.assertTrue(any('桂枝烫' in x.get('raw_ocr_values', []) for x in marked))
        self.assertTrue(any('桂技' in x.get('raw_ocr_values', []) for x in marked))
        data = knowledge_csv(result)
        self.assertTrue(data.startswith(b'\xef\xbb\xbf'))
        row = next(r for r in csv.DictReader(io.StringIO(data.decode('utf-8-sig'))) if r['page_id'] == 'b')
        self.assertEqual(json.loads(row['raw_ocr_value']), {'formula_name': '桂枝烫', 'herb': '桂技'})
        self.assertEqual(json.loads(row['curation_note']), {'formula_name': '人工校对', 'herb': '人工校对'})

    def test_audit_assign_dismiss_and_revoke(self):
        audits = [{'reason': '待归属', 'line_id': 'l1', 'relation': '组成', 'tail': '桂枝',
                   'evidence': [{'block_ref': 'a-r1', 'quote': '桂枝'}]},
                  {'reason': '待忽略', 'line_id': 'l2'}]
        self.save('a', 1, ['桂枝汤', '桂枝', '三两'], [self.formula('a')], audits=audits)
        baseline = self.knowledge()
        rows = baseline['unresolved']['audits']
        assigned = next(x for x in rows if x['reason'] == '待归属')
        ignored = next(x for x in rows if x['reason'] == '待忽略')
        a = self.curate('unresolved_resolve', assigned['target_key'], ['a'],
                        {'action': 'assign', 'subject_name': '桂枝汤', 'subject_type': '方剂', 'relation': '组成', 'tail': '桂枝'})
        d = self.curate('unresolved_resolve', ignored['target_key'], ['a'], {'action': 'dismiss'})
        result = self.knowledge()
        self.assertEqual(result['stats']['pending_review_count'], baseline['stats']['pending_review_count'] - 2)
        links = [x for x in result['graph']['links'] if a.curation_id in x.get('curation_ids', [])]
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]['relation'], '组成')
        self.assertTrue(any(e['quote'] == '桂枝' and e['bbox'] == [10, 1, 18, 9] for e in links[0]['evidences']))
        for rec in (a, d):
            store.revoke_book_curation(self.book, rec.curation_id)
        restored = self.knowledge()
        self.assertEqual(restored['graph'], baseline['graph'])
        self.assertEqual(restored['unresolved'], baseline['unresolved'])
        self.assertEqual(restored['stats']['pending_review_count'], baseline['stats']['pending_review_count'])

    def test_conflict_note_attaches_to_target_and_revokes(self):
        f = self.formula('a')
        f['rows'].append({'herb': field('桂枝', 'a-r1'), 'dose': field('二两', 'a-r3')})
        self.save('a', 1, ['桂枝汤', '桂枝', '三两', '二两'], [f])
        baseline = self.knowledge()
        difference = baseline['unresolved']['formula_differences'][0]
        rec = self.curate('conflict_note', difference['conflict_key'], difference['page_ids'], {'verdict': 'coexist'}, '异文并存')
        result = self.knowledge()
        annotated = result['unresolved']['formula_differences'][0]
        self.assertEqual((annotated['curation_id'], annotated['curation_verdict'], annotated['curation_note']), (rec.curation_id, 'coexist', '异文并存'))
        store.revoke_book_curation(self.book, rec.curation_id)
        self.assertEqual(self.knowledge()['unresolved'], baseline['unresolved'])

    def test_page_payload_is_unchanged_by_curation_and_revoke(self):
        self.save('a', 1, ['桂枝烫', '桂技', '三两'], [self.formula('a', '桂枝烫', '桂技')], audits=[{'reason': '待核'}])
        before = copy.deepcopy(store.get_page('a'))
        encoded = json.dumps(before, ensure_ascii=False, sort_keys=True, default=lambda x: x.to_dict()).encode('utf-8')
        entry = self.knowledge()['formulas'][0]['entries'][0]
        rec = self.curate('formula_field_edit', 'name', ['a'], {'entry_id': entry['entry_id'], 'field': 'name', 'original_value': '桂枝烫', 'curated_value': '桂枝汤'})
        self.assertEqual(store.get_page('a'), before)
        self.assertEqual(json.dumps(store.get_page('a'), ensure_ascii=False, sort_keys=True, default=lambda x: x.to_dict()).encode('utf-8'), encoded)
        store.revoke_book_curation(self.book, rec.curation_id)
        self.assertEqual(store.get_page('a'), before)

    def test_stale_page_changes_leave_unrelated_curation_active(self):
        for action in ('delete', 'move', 'rerun', 'reorder'):
            with self.subTest(action=action):
                book = store.create_book(action).book_id
                self.book = book
                self.save('a-' + action, 1, ['桂枝烫', '桂技', '三两'], [self.formula('a-' + action, '桂枝烫', '桂技')],
                          [{'reason': '页尾有方名但尚未看到组方', 'passage': {'sources': [{'block_ref': 'a-' + action + '-r0'}]}}])
                self.save('b-' + action, 2, ['桂枝汤', '桂技', '三两'], [self.formula('b-' + action, herb='桂技')],
                          [{'reason': '页首有配伍文字但没有本页起方', 'passage': {'sources': [{'block_ref': 'b-' + action + '-r1'}]}}])
                a, b = 'a-' + action, 'b-' + action
                entry = next(e for g in self.knowledge()['formulas'] for e in g['entries'] if e['page_id'] == a)
                dependent = self.curate('formula_field_edit', 'edit', [a], {'entry_id': entry['entry_id'], 'field': 'name', 'original_value': '桂枝烫', 'curated_value': '桂枝汤'})
                b_entry = next(e for g in self.knowledge()['formulas'] for e in g['entries'] if e['page_id'] == b)
                keep = self.curate('formula_field_edit', 'unrelated', [b], {'entry_id': b_entry['entry_id'],
                    'field': 'composition[0].herb', 'original_value': '桂技', 'curated_value': '桂枝'})
                self.assertEqual(next(e for g in self.knowledge()['formulas'] for e in g['entries']
                                      if e['page_id'] == b)['composition'][0]['herb']['curation_id'], keep.curation_id)
                if action == 'delete':
                    store.delete_page(a)
                elif action == 'move':
                    store.move_page(a, store.create_book('其他').book_id)
                elif action == 'rerun':
                    self.save(a, 1, ['桂枝烫', '桂技', '三两'], [self.formula(a, '桂枝烫', '桂技')], source_hash='新哈希')
                else:
                    # 页序影响续页核定；普通字段编辑不依赖顺序。
                    store.revoke_book_curation(book, dependent.curation_id)
                    hint = self.knowledge()['cross_page_hints'][0]
                    dependent = self.curate('continuation_link', hint['target_key'], [a, b], {'action': 'dismiss', 'previous_page_id': a, 'next_page_id': b})
                    self.assertEqual(self.knowledge()['cross_page_hints'][0]['curation_id'], dependent.curation_id)
                    store.update_book(book, page_order=[b, a])
                result = self.knowledge()
                snapshot = store.read_knowledge_snapshot(book)
                snapshot['curations'] = [r for r in snapshot['curations'] if r.curation_id != dependent.curation_id]
                without_stale = build_book_knowledge(snapshot)
                for key in ('formulas', 'graph', 'unresolved', 'cross_page_hints'):
                    self.assertEqual(result[key], without_stale[key])
                statuses = {r['curation_id']: r['status'] for r in result['curations']}
                self.assertEqual(statuses[dependent.curation_id], 'stale')
                self.assertEqual(statuses[keep.curation_id], 'active')
                preserved = next(e for g in result['formulas'] for e in g['entries'] if e['page_id'] == b)
                self.assertEqual((preserved['composition'][0]['herb']['value'], preserved['composition'][0]['herb']['curation_id']), ('桂枝', keep.curation_id))
                self.assertFalse(any(e['name'].get('curation_id') == dependent.curation_id for g in result['formulas'] for e in g['entries']))
                self.assertFalse(any(h.get('curation_id') == dependent.curation_id for h in result['cross_page_hints']))


if __name__ == '__main__':
    unittest.main()
