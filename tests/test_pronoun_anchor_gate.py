import unittest
from unittest.mock import patch
from tests.test_two_stage_continuation import block, ent, rel, call
from extract.llm_validate import validate_candidates, is_pronoun_formula_name
from extract.two_stage_continuation import HalfLeafContext, resolve_active_prior_anchor

class PronounGateTests(unittest.TestCase):
    def test_pronoun_relations_rejected_and_other_relation_kept(self):
        b = block('p', 1, '此方極效露蜂房以毒驅毒')
        es = [ent('f','此方','方剂',b), ent('h','露蜂房','药材',b), ent('e','以毒驅毒','功效',b)]
        rs = [rel('f','h',b,b,'此方'), dict(rel('f','h',b,b,'此方'), entry_anchor_id='h'),
              dict(rel('h','f',b,b,'露蜂房'), entry_anchor_id='h'),
              dict(rel('h','e',b,b,'露蜂房'), type='功效', entry_anchor_id='h')]
        result = validate_candidates([b],[b.block_ref],call(es,rs),reject_pronoun_anchors=True)
        self.assertEqual(len(result.triples), 1)
        self.assertEqual(result.triples[0].relation, '功效')
        rejected = [x for x in result.unresolved if x['reason']=='pronoun_formula_anchor']
        self.assertEqual(len(rejected),3)
        self.assertTrue(all(x['page_id'] and x['block_ref'] and x['bbox'] and x['quote'] and x['relation'] and x['evidence'] for x in rejected))
        self.assertNotIn('此方',[e.name for e in result.entities])
    def test_real_anchor_with_pronoun_prose(self):
        title=block('p1',1,'附子理中湯','title'); b=block('p2',1,'卽前方加川附子製一錢半')
        from ocr.normalize import normalize_text
        title.text_norm = normalize_text(title.text)
        data=call([ent('f','附子理中湯','方剂',title),ent('h','川附子','药材',b)], [rel('f','h',title,b,'附子理中湯')])
        result=validate_candidates([b],[b.block_ref],data,context_blocks=[title],allow_fixed_derivation=True,reject_pronoun_anchors=True)
        self.assertEqual(len(result.triples),1)
    def test_default_compatible(self):
        b=block('p',1,'此方露蜂房')
        data=call([ent('f','此方','方剂',b),ent('h','露蜂房','药材',b)],[rel('f','h',b,b,'此方')])
        self.assertEqual(len(validate_candidates([b],[b.block_ref],data).triples),1)
        self.assertEqual(validate_candidates([b],[b.block_ref],data),validate_candidates([b],[b.block_ref],data,reject_pronoun_anchors=False))
    def test_isolated_pronoun_has_audit(self):
        b=block('p',1,'此方')
        result=validate_candidates([b],[b.block_ref],call([ent('f','此方','方剂',b)],[]),reject_pronoun_anchors=True)
        self.assertFalse(result.entities); self.assertEqual(result.unresolved[0]['reason'],'pronoun_formula_anchor')
    def test_prior_anchor(self):
        real=block('p1',1,'八珍湯','title'); pronoun=block('p2',1,'此方','title')
        scopes=lambda bs: {'entries':[{'text':bs[0].text,'sources':[{'block_ref':bs[0].block_ref,'block_raw_range':[0,len(bs[0].text)]}]}]}
        with patch('extract.two_stage_continuation.extract_entry_scopes',side_effect=scopes):
            self.assertFalse(resolve_active_prior_anchor([HalfLeafContext('p2',[pronoun])]).active)
            self.assertEqual(resolve_active_prior_anchor([HalfLeafContext('p1',[real]),HalfLeafContext('p2',[pronoun])]).title_text,'八珍湯')
    def test_exact_names(self):
        for n in ['此方','前方','本方','原方','上方','其方','该方','該方','是方','右方','一方','又方','此药','此藥','前药','前藥']:
            self.assertTrue(is_pronoun_formula_name(n),n)
        for n in ['八珍湯','大建中湯','前胡散','前方加味散','此方加甘草']:
            self.assertFalse(is_pronoun_formula_name(n),n)

if __name__ == '__main__': unittest.main()
