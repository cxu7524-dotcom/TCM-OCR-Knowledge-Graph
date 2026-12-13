"""Regression tests for SQLite OCR-segment round trips (no production storage)."""
import io
import json
import os
from contextlib import closing
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image
from app import main, store
from app.schemas import Block, OCRResult
from tests import test_step2_vlm_review as baseline


class OcrSegmentPersistenceTests(unittest.TestCase):
    setUp = baseline.Step2ReviewTests.setUp
    post = baseline.Step2ReviewTests.post
    api = baseline.Step2ReviewTests.api
    review = baseline.Step2ReviewTests.review
    change = baseline.Step2ReviewTests.change
    env = baseline.Step2ReviewTests.env

    def block(self, pid, line='R001', x=6, text='羌活', order=1, col=2):
        box = [x, 5, x+12, 55]
        return Block(page_id=pid, line_id=line, text=text, bbox=box, reading_order=order,
                     col_id=col, conf=.4, source_hash=f'source-{line}-{x}',
                     segments=[{'bbox':box[:], 'text':text, 'seg_type':'dual_right',
                         'group_id':f'{line}:g', 'conf':.9894, 'order':0,
                         'character_coverage':{'expected_count_min':3,
                             'candidates':[{'text':'一'+text,'reads':[{'variant':'gray'}]}],
                             'bands':[box[:]]}}])

    def stored(self, blocks=None):
        pid = 'segments-fixture'
        blocks = blocks or [self.block(pid)]
        store.save_ocr_page(OCRResult(page_id=pid, blocks=blocks, model_loaded=True, is_demo=False))
        return pid, blocks

    def upload_fixture(self, data=None):
        if data is None:
            image = io.BytesIO()
            Image.new('RGB',(128,128),'white').save(image,'PNG')
            raw = image.getvalue()
        else:
            raw = Path(data['image_path']).read_bytes()
        sent = {}
        def run(path, pid):
            if data is None:
                output = OCRResult(page_id=pid,image_path=path,width=128,height=128,
                                   model_loaded=True,is_demo=False,blocks=[self.block(pid)])
            else:
                fresh = deepcopy(data)
                fresh.update(page_id=pid, image_path=path)
                for b in fresh['blocks']:
                    b['page_id'] = pid
                output = OCRResult.from_dict(fresh)
            sent.update({b.block_ref:b.segments for b in output.blocks})
            return output
        with patch.object(main,'run_ocr',side_effect=run):
            status,result=self.post(self.path,{},raw)
        self.assertEqual(status,200,result)
        return result['page_id'],sent

    def snapshot(self,pid):
        with closing(store.connect()) as conn, conn:
            return json.loads(conn.execute('SELECT ocr_payload FROM pages WHERE page_id=?',(pid,)).fetchone()[0])

    def update_snapshot(self,pid, edit):
        payload = self.snapshot(pid)
        edit(payload)
        with closing(store.connect()) as conn, conn:
            conn.execute('UPDATE pages SET ocr_payload=? WHERE page_id=?',
                         (json.dumps(payload,ensure_ascii=False),pid))

    def sql(self,query,values):
        with closing(store.connect()) as conn, conn:
            conn.execute(query,values)

    @staticmethod
    def by_ref(blocks):
        return {b['block_ref']:b.get('segments',[]) for b in blocks}

    def test_get_page_and_get_blocks_keep_full_evidence(self):
        pid, blocks = self.stored()
        self.assertEqual(store.get_page(pid)['page']['blocks'][0]['segments'],blocks[0].segments)
        self.assertEqual(store.get_blocks(pid)[0].segments,blocks[0].segments)

    def test_both_workbench_api_lists_keep_identical_nested_evidence(self):
        pid, expected = self.upload_fixture()
        code, response = self.api('GET',f'/api/pages/{pid}/ocr')
        self.assertEqual(code,200)
        self.assertEqual(self.by_ref(response['blocks']),expected)
        self.assertEqual(self.by_ref(response['page']['blocks']),expected)

    def test_two_unchanged_review_rounds_preserve_segments(self):
        pid, expected = self.upload_fixture()
        for _ in range(2):
            code, reviewed = self.review(pid,'羌活')
            self.assertEqual(code,200,reviewed)
            self.assertGreater(reviewed['vlm_review']['reviewed'],0)
            self.assertEqual(reviewed['vlm_review']['applied'],0)
            self.assertEqual(self.by_ref(reviewed['blocks']),expected)
            self.assertEqual(self.by_ref(self.snapshot(pid)['blocks']),expected)
            self.assertEqual(self.by_ref(main.get_ocr(pid)['blocks']),expected)

    def test_save_with_stripped_unchanged_blocks_retains_snapshot_evidence(self):
        pid, blocks = self.stored()
        stale = OCRResult.from_dict(self.snapshot(pid))
        for b in stale.blocks:
            b.segments=[]
        store.save_vlm_review_text(pid,stale)
        self.assertEqual(self.snapshot(pid)['blocks'][0]['segments'],blocks[0].segments)

    def test_collation_and_bbox_changes_cannot_reintroduce_old_evidence(self):
        pid, expected = self.upload_fixture()
        old = self.snapshot(pid)
        code, response = self.change(pid,next(iter(expected)),'羌活校記')
        self.assertEqual(code,200,response)
        self.update_snapshot(pid,lambda d:d.update(blocks=old['blocks']))
        read = main.get_ocr(pid)['blocks'][0]
        self.assertEqual(read['text'],'羌活校記')
        self.assertEqual(read['quote'],'羌活校記')
        self.assertEqual(read['segments'],[])
        pid, blocks = self.stored()
        self.sql('UPDATE blocks SET bbox=? WHERE page_id=?',('[7,5,18,55]',pid))
        row = main.get_ocr(pid)['blocks'][0]
        self.assertEqual(row['bbox'],[7,5,18,55])
        self.assertEqual(row['segments'],[])

    def test_evidence_follows_stable_reference_not_reading_order_or_identical_text(self):
        pid='segments-fixture'
        a,b = self.block(pid,x=6),self.block(pid,'R002',x=40,order=2,col=3)
        self.stored([a,b])
        self.sql('UPDATE blocks SET reading_order=3-reading_order WHERE page_id=?',(pid,))
        read = main.get_ocr(pid)['blocks']
        self.assertEqual([v['block_ref'] for v in read],[b.block_ref,a.block_ref])
        self.assertEqual(self.by_ref(read),{a.block_ref:a.segments,b.block_ref:b.segments})

    def test_missing_ref_can_match_unique_line_and_geometry_but_not_ambiguity(self):
        pid, blocks = self.stored()
        self.update_snapshot(pid,lambda d:d['blocks'][0].pop('block_ref'))
        self.assertEqual(store.get_blocks(pid)[0].segments,blocks[0].segments)
        self.update_snapshot(pid,lambda d:d['blocks'].append(deepcopy(d['blocks'][0])))
        self.assertEqual(store.get_blocks(pid)[0].segments,[])

    def test_duplicate_block_ref_abstains(self):
        pid, _ = self.stored()
        self.update_snapshot(pid,lambda d:d['blocks'].append(deepcopy(d['blocks'][0])))
        self.assertEqual(store.get_blocks(pid)[0].segments,[])

    def test_repeat_line_id_without_ref_does_not_cross_columns(self):
        pid='segments-fixture'
        a,b=self.block(pid,'R001',x=6),self.block(pid,'R001',x=40,order=2,col=3)
        b.block_ref=pid+':other'
        self.stored([a,b])
        self.update_snapshot(pid,lambda d:[x.pop('block_ref') for x in d['blocks']])
        self.assertEqual(self.by_ref(main.get_ocr(pid)['blocks']),
                         {a.block_ref:a.segments,b.block_ref:b.segments})

    def test_deleted_rows_not_resurrected_and_new_block_not_matched_to_old_ref(self):
        pid, blocks = self.stored()
        self.sql('DELETE FROM blocks WHERE page_id=?',(pid,))
        response = main.get_ocr(pid)
        self.assertEqual(response['blocks'],[])
        self.assertEqual(response['page']['blocks'],[])
        self.sql('INSERT INTO blocks(page_id,block_ref,line_id,bbox,kind,text,col_id) VALUES(?,?,?,?,?,?,?)',
                 (pid,'different',blocks[0].line_id,json.dumps(blocks[0].bbox),
                  blocks[0].kind,blocks[0].text,blocks[0].col_id))
        self.assertEqual(self.by_ref(main.get_ocr(pid)['blocks']),{'different':[]})

    def test_legacy_absent_corrupt_or_partial_payload_does_not_break_loading(self):
        pid, blocks = self.stored()
        self.update_snapshot(pid,lambda d:d['blocks'][0]['segments'][0].pop('character_coverage'))
        self.assertEqual(len(store.get_blocks(pid)[0].segments),1)
        # This older case explicitly has no usable disk OCR evidence either.
        self.disk_snapshot(pid).write_text('invalid JSON',encoding='utf-8')
        for payload in (None,'invalid JSON','[]','{"blocks":[{"line_id":"R001"}]}'):
            self.sql('UPDATE pages SET ocr_payload=? WHERE page_id=?',(payload,pid))
            value = store.get_page(pid)['page']['blocks']
            self.assertEqual((len(value),value[0]['text'],value[0]['segments']),(1,blocks[0].text,[]))
            self.assertEqual(len(store.get_page_extraction_snapshot(pid)['ocr'].blocks),1)

    def test_extraction_snapshot_keeps_current_body_and_reading_order(self):
        pid='segments-fixture'
        a,b=self.block(pid,x=6),self.block(pid,'R002',x=40,order=2)
        self.stored([a,b])
        self.sql('UPDATE blocks SET reading_order=3-reading_order WHERE page_id=?',(pid,))
        self.sql('UPDATE blocks SET text=? WHERE block_ref=?',('最新',a.block_ref))
        ocr=store.get_page_extraction_snapshot(pid)['ocr']
        self.assertEqual([(block.block_ref,block.text) for block in ocr.blocks],
                         [(b.block_ref,b.text),(a.block_ref,'最新')])
        self.assertEqual(ocr.blocks[0].segments,b.segments)
        self.assertEqual(ocr.blocks[1].segments,[])

    @unittest.skipUnless(os.environ.get('TCM_OCR_PERSISTENCE_ACCEPTANCE_DIR'),
                         'Set TCM_OCR_PERSISTENCE_ACCEPTANCE_DIR to the frozen local acceptance fixtures')
    def test_frozen_real_pages_through_upload_db_and_get(self):
        fixture = Path(os.environ['TCM_OCR_PERSISTENCE_ACCEPTANCE_DIR'])
        for number, expected_counts in ((8,(23,23,4)),(9,(22,23,3))):
            with self.subTest(page=number):
                data=json.loads((fixture/f'page{number}.json').read_text(encoding='utf-8-sig'))
                pid,expected = self.upload_fixture(data)
                status, response=self.api('GET',f'/api/pages/{pid}/ocr')
                self.assertEqual(status,200)
                for blocks in (self.snapshot(pid)['blocks'],response['blocks'],response['page']['blocks']):
                    self.assertEqual((len(blocks),sum(len(b.get('segments',[])) for b in blocks),
                         sum(bool(s.get('character_coverage')) for b in blocks for s in b.get('segments',[]))),expected_counts)
                    self.assertEqual(self.by_ref(blocks),expected)

    def disk_snapshot(self, pid):
        return Path(store.PATHS.store_dir) / 'pages' / f'{pid}.json'

    def disk_only(self, pid):
        self.sql("UPDATE pages SET ocr_payload='', extraction_meta='' WHERE page_id=?",(pid,))
        return self.disk_snapshot(pid)

    def assert_read_evidence(self, pid, expected):
        status, result = self.api('GET',f'/api/pages/{pid}/ocr')
        self.assertEqual(status,200)
        lists = (store.get_page(pid)['page']['blocks'], result['blocks'],
                 result['page']['blocks'], [b.to_dict() for b in store.get_blocks(pid)],
                 [b.to_dict() for b in store.get_page_extraction_snapshot(pid)['ocr'].blocks])
        for blocks in lists:
            self.assertEqual(self.by_ref(blocks),expected)

    def test_legacy_disk_only_evidence_in_every_read_entry(self):
        pid, blocks = self.stored()
        self.disk_only(pid)
        self.assert_read_evidence(pid,{b.block_ref:b.segments for b in blocks})
        self.sql("UPDATE pages SET ocr_payload=NULL WHERE page_id=?",(pid,))
        self.assert_read_evidence(pid,{b.block_ref:b.segments for b in blocks})

    def test_legacy_two_review_rounds_preserve_db_and_disk_evidence(self):
        pid, expected = self.upload_fixture()
        f = self.disk_only(pid)
        for _ in range(2):
            status, result = self.review(pid,'羌活')
            self.assertEqual(status,200,result)
            self.assertGreater(result['vlm_review']['reviewed'],0)
            self.assertEqual(result['vlm_review']['applied'],0)
            self.assertEqual(self.by_ref(self.snapshot(pid)['blocks']),expected)
            self.assertEqual(self.by_ref(json.loads(f.read_text(encoding='utf-8'))['page']['blocks']),expected)
            self.assert_read_evidence(pid,expected)

    def test_legacy_disk_cannot_restore_pre_collation_text_or_bounds(self):
        pid, expected = self.upload_fixture()
        path = self.disk_snapshot(pid)
        old = path.read_bytes()
        code,res = self.change(pid,next(iter(expected)),'人工新校')
        self.assertEqual(code,200,res)
        self.disk_only(pid).write_bytes(old)
        self.assert_read_evidence(pid,{r:[] for r in expected})
        self.assertEqual(store.get_blocks(pid)[0].text,'人工新校')
        pid, blocks = self.stored()
        self.disk_only(pid)
        self.sql("UPDATE blocks SET bbox=? WHERE page_id=?",('[7,5,18,55]',pid))
        self.assert_read_evidence(pid,{blocks[0].block_ref:[]})
        self.assertEqual(store.get_blocks(pid)[0].bbox,[7,5,18,55])

    def test_legacy_disk_rejects_other_page_version_or_provenance(self):
        pid, blocks = self.stored()
        f=self.disk_only(pid)
        original=json.loads(f.read_text(encoding='utf-8'))
        for edits in ({'page_id':'other-page'}, {'source_hash':'other-source'},
                      {'image_path':'other-image.png'}, {'identity_token':'other-identity'},
                      {'content_version':int(original['page']['content_version'])+1}):
            with self.subTest(edits=edits):
                changed=deepcopy(original)
                changed['page'].update(edits)
                f.write_text(json.dumps(changed),encoding='utf-8')
                self.assert_read_evidence(pid,{blocks[0].block_ref:[]})

    def test_legacy_disk_does_not_override_empty_sqlite_evidence(self):
        pid, blocks=self.stored()
        self.update_snapshot(pid,lambda d:d['blocks'][0].update(segments=[]))
        self.assert_read_evidence(pid,{blocks[0].block_ref:[]})
        self.sql("UPDATE pages SET ocr_payload=? WHERE page_id=?",('broken-not-legacy',pid))
        self.assert_read_evidence(pid,{blocks[0].block_ref:[]})

    def test_legacy_disk_damage_or_missing_file_keeps_current_sqlite_text(self):
        pid, blocks=self.stored()
        f=self.disk_only(pid)
        for raw in (b'{"page":',b'\xff\xfe','{}'):
            f.write_bytes(raw if isinstance(raw,bytes) else raw.encode())
            self.assert_read_evidence(pid,{blocks[0].block_ref:[]})
            self.assertEqual(store.get_blocks(pid)[0].text,blocks[0].text)
        f.rename(f.with_suffix('.isolated-unused'))
        self.assert_read_evidence(pid,{blocks[0].block_ref:[]})

    def test_legacy_disk_does_not_resurrect_deleted_rows(self):
        pid, blocks = self.stored()
        self.disk_only(pid)
        self.sql("DELETE FROM blocks WHERE page_id=?",(pid,))
        self.assert_read_evidence(pid,{})
        self.assertEqual(store.get_page(pid)['page']['blocks'],[])
