"""方剂卡片校勘与续接标记测试。"""
import json
import unittest
from unittest.mock import patch

from app import main
from app.schemas import OCRResult
from extract.formula_card_extraction import EvidenceSpan, SharedHerbRecord
from extract.canonical_candidates import RecoveredHerbCandidate
from tests.test_formula_card_extraction import block, card, ingredient, payload
from tests.test_formula_card_backend import 客户端


def span(b, start, end):
    return EvidenceSpan(b.page_id, b.block_ref, b.line_id, start, end,
                        b.text[start:end], list(b.bbox), b.source_hash)


class FormulaCardCollationTests(unittest.TestCase):
    def test_extraction_json_serializable(self):
        blocks = [block('p', 'a', '示例汤'), block('p', 'b', '当归 官佳二錢 甘草', 1)]
        data = payload(card(ingredients=[ingredient('当归', line='b'), ingredient('甘草', line='b')]))
        result = main._derive_card_structure(OCRResult(page_id='p', blocks=blocks), [], 客户端([data]))
        self.assertTrue(result['extraction']['recovered_candidates'])
        json.dumps(result['extraction'], ensure_ascii=False)

    def test_suspects_and_suggestions(self):
        b = block('p', 'b', '黄茶五务 官佳')
        herb = SharedHerbRecord('h', 'e', '示例汤', '黄茶', '黄茶', span(b, 0, 2),
                                canonical_herb_candidate='黄芩', herb_candidate_status='待核',
                                canonical_dose_candidate='五分', dose_candidate_status='待核',
                                dose_candidates=[{'dose': '五务', 'evidence': span(b, 2, 4).to_dict()}],
                                dose_conflict_reason='dose_conflict')
        recovered = RecoveredHerbCandidate('e', '示例汤', '官佳', '官桂', span(b, 5, 7), 'before_dose')
        suspects = main._formula_card_ocr_suspects([b], [herb, herb], [recovered])
        suggestions = main._collation_suggestions({'extraction': {'ocr_suspects': suspects}}, [b], 3)
        self.assertEqual(len(suggestions), 4)
        self.assertEqual({x['kind'] for x in suggestions}, {'herb_typo', 'dose_typo', 'field_conflict'})
        conflict = next(x for x in suggestions if x['kind'] == 'field_conflict')
        self.assertEqual((conflict['suggested_text'], conflict['proposed_block_text']), ('', ''))
        self.assertIn('冲突', conflict['reason'])
        self.assertEqual(next(x for x in suggestions if x['kind'] == 'dose_typo')['proposed_block_text'], '黄茶五分 官佳')
        self.assertTrue(all(x['content_version'] == 3 for x in suggestions))

    def test_collation_uses_preceding_context(self):
        ocr = OCRResult(page_id='p')
        leaves = [object()]
        self.assertIn('formula_card', main._COLLATION_MODES)
        with patch.object(main.store, 'get_page_metadata', return_value={'book_id': 'b', 'page_no': 4}), \
             patch.object(main, '_build_preceding_half_leaves', return_value=leaves) as build, \
             patch.object(main, '_derive_page_structure', return_value={'extraction': {'mode': 'formula_card'}}) as derive:
            result = main._derive_collation(ocr, 'formula_card')
        build.assert_called_once_with('p', book_id='b', page_no=4)
        derive.assert_called_once_with(ocr, 'formula_card', preceding_half_leaves=leaves, protected_block_refs=set())
        self.assertEqual(result['extraction']['source'], 'collation_confirm')

    def test_confirmation_rejects_stale_version_and_failed_recompute(self):
        b = block('p', 'a', '黄茶')
        snap = {'page': OCRResult(page_id='p', blocks=[b]).to_dict(),
                'extraction': {'mode': 'formula_card'}}
        payload = {'base_version': 1, 'changes': [{'block_ref': b.block_ref, 'text': '黄芩'}]}
        with patch.object(main.store, 'get_page', return_value=snap), \
             patch.object(main.store, 'content_version', return_value=2), \
             patch.object(main.store, 'save_page') as save:
            response = main.confirm_collation('p', payload)
            self.assertEqual(response.status_code, 409)
            self.assertEqual(json.loads(response.body)['code'], 'version_conflict')
            save.assert_not_called()
        with patch.object(main.store, 'get_page', return_value=snap), \
             patch.object(main.store, 'content_version', return_value=1), \
             patch.object(main, '_collation_blocks_for', return_value=[b]), \
             patch.object(main, '_derive_collation', side_effect=main.HTTPException(status_code=503, detail='抽取失败')) as derive, \
             patch.object(main.store, 'save_collation_text', return_value={'content_version': 2}) as save, \
             patch.object(main, '_mark_direct_continuation_downstream', return_value=[]), \
             patch.object(main, '_refresh_books'), patch.object(main, 'kick_rebuild'):
            result = main.confirm_collation('p', payload)
            self.assertTrue(result['ok'])
            derive.assert_not_called()
            save.assert_called_once()
        extraction_snapshot = {'identity_token': 'identity', 'content_version': 1,
                               'book_id': '', 'page_no': 0, 'book_pages': [],
                               'ocr': OCRResult.from_dict(snap['page'])}
        with patch.object(main.store, 'get_page_extraction_snapshot', return_value=extraction_snapshot), \
             patch.object(main, '_derive_page_structure', side_effect=main.HTTPException(status_code=503, detail='抽取失败')), \
             patch.object(main.store, 'save_page_extraction') as publish:
            with self.assertRaises(main.HTTPException) as error:
                main.extract_page('p')
            self.assertEqual(error.exception.status_code, 503)
            publish.assert_not_called()

    def test_direct_downstream_only(self):
        blocks = [block('p', 'a', '示例汤', 0), block('p', 'b', '黄茶一钱', 1),
                  block('p', 'c', '另一汤', 2), block('p', 'd', '甘草一钱', 3)]
        snap = {'page': {'blocks': [b.to_dict() for b in blocks]}, 'extraction': {'formula_records': [
            {'evidence': span(blocks[0], 0, 3).to_dict()}, {'evidence': span(blocks[2], 0, 3).to_dict()}]}}
        pages = [{'page_id': 'q', 'book_id': 'book', 'page_no': 2},
                 {'page_id': 'r', 'book_id': 'book', 'page_no': 3}]
        downstream = {'q': {'extraction': {'continuation_sources': [{'prior_page_id': 'p', 'prior_block_ref': blocks[0].block_ref}]}},
                      'r': {'extraction': {'continuation_sources': [{'prior_page_id': 'p', 'prior_block_ref': blocks[2].block_ref}]}}}
        with patch.object(main.store, 'get_page_metadata', return_value={'book_id': 'book', 'page_no': 1}), \
             patch.object(main.store, 'list_pages', return_value=pages), \
             patch.object(main.store, 'get_page', side_effect=lambda p: downstream[p]), \
             patch.object(main.store, 'mark_pages_needs_recompute', side_effect=lambda ids, reason: ids) as mark:
            changes = [{'block_ref': blocks[0].block_ref, 'before': '示例汤', 'after': '示例方'}]
            self.assertEqual(main._mark_direct_continuation_downstream('p', snap, changes), ['q'])
            mark.assert_called_once_with(['q'], reason='前序锚点页 p 已修订')
            mark.reset_mock()
            changes = [{'block_ref': blocks[1].block_ref, 'before': '黄茶一钱', 'after': '黄芩一钱'}]
            self.assertEqual(main._mark_direct_continuation_downstream('p', snap, changes), [])
            mark.assert_not_called()


if __name__ == '__main__':
    unittest.main()
