import unittest
import inspect

from app.schemas import Block
from extract.llm_validate import validate_candidates, is_administration_dose_context, is_corrupted_dose_text
from ocr.normalize import normalize_text


def block(page, n, text, kind='paragraph'):
    return Block(page_id=page, line_id=str(n), block_ref=f'{page}:{n}', reading_order=n,
                 text=text, text_norm=normalize_text(text), kind=kind, bbox=[0, 0, 1, 1], source_hash=f'{page}-{n}')


def entity(ident, name, typ, b):
    return {'id': ident, 'name': name, 'type': typ, 'evidence': [{'block_ref': b.block_ref, 'quote': name}]}


class HerbDoseTests(unittest.TestCase):
    def test_dose_context_boundaries_and_ocr_patterns(self):
        text = '甘草二錢，每服三錢。川附子一錢半'
        for dose, expected in [('二錢', False), ('三錢', True), ('一錢半', False)]:
            start = text.index(dose)
            self.assertEqual(is_administration_dose_context(text, start, start + len(dose)), expected)
        for dose in ('入分', '五务', '五務', '二雨', '二丙', '雨二', '二錢-'):
            self.assertTrue(is_corrupted_dose_text(dose))

    def evaluate(self, text='即前方加川附子製一錢半', *, title_text='附子理中湯', extras=(), second_block=None, enabled=True):
        title = block('p1', 1, title_text, 'title')
        body = block('p2', 1, text)
        dose_block = second_block or body
        es = [entity('f', title_text, '方剂', title), entity('h', '川附子', '药材', body),
              entity('d', '一錢半', '剂量', dose_block)] + list(extras(body, title) if callable(extras) else extras)
        common = {'entry_anchor_id': 'f', 'relation_evidence': [{'block_ref': body.block_ref, 'quote': body.text}], 'qualifier': ''}
        relations = [dict(common, subject_id='f', object_id='h', type='组成', subject_evidence=[{'block_ref':title.block_ref,'quote':title_text}]),
                     dict(common, subject_id='h', object_id='d', type='剂量', subject_evidence=[{'block_ref':body.block_ref,'quote':'川附子'}])]
        blocks = [body] + ([second_block] if second_block else [])
        return validate_candidates(blocks, [b.block_ref for b in blocks], {'output': {'entities':es,'relations':relations,'unresolved':[]}}, context_blocks=[title], allow_fixed_derivation=enabled)

    def test_positive_and_default_gate(self):
        self.assertIs(inspect.signature(validate_candidates).parameters['allow_fixed_derivation'].default, False)
        good=self.evaluate()
        self.assertEqual({x.relation for x in good.triples}, {'组成','剂量'})
        dose=next(x for x in good.triples if x.relation=='剂量')
        self.assertEqual((dose.head,dose.tail),('川附子','一钱半'))
        default=self.evaluate(enabled=False)
        self.assertEqual(len(default.triples),0)
        self.assertEqual(sum(x['reason']=='addition_role_uncertain' for x in default.unresolved),2)

    def test_counterexamples(self):
        for text in ['新方湯即前方加川附子製一錢半', '若寒甚加川附子一錢半',
                     '即前方加川附子若寒一錢半',
                     '即前方加川附子。製一錢半', '即前方加川附子白术一錢半']:
            with self.subTest(text=text):
                extra=(lambda b,t: [entity('other','白术','药材',b)]) if '白术' in text else ()
                self.assertFalse(any(x.relation=='剂量' for x in self.evaluate(text,extras=extra).triples))
        text='加水二鍾煎服川附子一錢半'
        self.assertEqual(self.evaluate(text).triples,self.evaluate(text,enabled=False).triples)
        next_block=block('p2',2,'一錢半')
        self.assertFalse(any(x.relation=='剂量' for x in self.evaluate('即前方加川附子製',second_block=next_block).triples))
        duplicate=lambda b,t: [entity('f2','附子理中湯','方剂',t)]
        self.assertFalse(any(x.relation=='剂量' for x in self.evaluate(extras=duplicate).triples))
        # A second, newly titled formula on the same page cannot make a
        # non-leading addition eligible for the previous formula gate.
        self.assertFalse(any(x.relation=='剂量' for x in
                             self.evaluate('新方湯即前方加川附子製一錢半').triples))
        conflict=lambda b,t: [entity('d2','錢半','剂量',b)]
        self.assertFalse(any(x.relation=='剂量' for x in self.evaluate(extras=conflict).triples))


if __name__=='__main__': unittest.main()
