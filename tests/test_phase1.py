"""Stage 1. Run the production rules on original, ordered columns."""
import unittest

from app.main import _derive_page_structure
from extract.book_text import extract_book_text
from extract.formula_segments import _Stream, _starts
from extract.schema import is_valid_formula
from tests.test_rule_continuation import page


def book(*pages):
    return extract_book_text([
        dict(page=dict(page_id=bs[0].page_id, book_id="test", page_no=n, volume=v,
                       content_version=1, is_demo=False), blocks=bs)
        for n, v, bs in pages], _derive_page_structure)


def run(*lines):
    return book((1, 1, page("p", *lines)))


def titles(*lines):
    stream = _Stream(page("p", *lines))
    return [stream.source(s["start"], s["end"])["text"] for s in _starts(stream) if s["name_norm"]]


class Titles(unittest.TestCase):
    def test_action_not_derivation_and_preparation_not_ingredient(self):
        r = run("仲景䗪蟲丸", "此方去瘀血生新血", "桃仁一錢甘草二錢", "右先將甘草熬之")
        self.assertEqual([t["tail"] for t in r["triples"] if t["relation"] == "组成"], ["桃仁", "甘草"])

    def test_unicode_digits_and_independent_titles(self):
        for title in ("仲景䗪蟲丸", "𠮷祥丹", "内托千金散", "黄芪六乙汤", "如聖膏",
                      "如意散", "益氣養血安神湯"):
            with self.subTest(title=title):
                self.assertEqual(titles(title, "治頭痛", "人參白朮各一錢"), [title])
                self.assertEqual(titles(title, "人參白朮各一錢", "水煎服"), [title])

    def test_discussion_indications_alias(self):
        self.assertEqual(titles("黄芪六乙汤", "常服此藥", "黄芪六兩甘草一兩"), ["黄芪六乙汤"])
        for body in ("此方益氣", "治風寒", "一名回生丹", "又名回生丹"):
            self.assertEqual(titles("益氣散" + body, "甘草白芍各二錢"), ["益氣散"])

    def test_multiple_and_repeated(self):
        self.assertEqual(titles("四物湯當歸一錢水煎服四物湯川芎一錢"), ["四物湯"] * 2)
        self.assertEqual(titles("三化", "湯治風寒", "甘草白芍各二錢", "四物湯"), ["三化湯", "四物湯"])

    def test_dose_and_reference(self):
        for t in ("三钟煎", "化三汤", "一两半", "二钱水煎", "共搗碎水煎"):
            self.assertFalse(is_valid_formula(t))
        for t in ("如腹痛加甘草", "如有發熱", "宜用理中湯", "前方加川芎", "即回生散去甘草",
                  "服回生丸", "方見某卷", "三钟煎", "二钱水煎", "又名回生散"):
            with self.subTest(text=t):
                self.assertEqual(titles(t, "人參白朮各二錢"), [])


def layout(*columns):
    bs = page("p", *["".join(v for _, v in c) if isinstance(c, list) else c for c in columns])
    for b, c in zip(bs, columns):
        if isinstance(c, list):
            b.segments = [dict(seg_type=t, text=v, group_id=i, conf=1.0) for i, (t, v) in enumerate(c)]
    return book((1, 1, bs))


def verse(title, *lines):
    return [('large', title)] + [('dual_left' if i % 2 else 'dual_right', v) for i, v in enumerate(lines)]


class Verse(unittest.TestCase):
    def test_poem_repeating_or_not_and_real_body(self):
        for first in ('神功内托散芎耆', '桂枝川芎人參歸'):
            for body in (['治風寒'], []):
                poem = verse('神功内托散', first, '附子木香甘草炙', '歸朮陳皮白芍宜', '參苓山甲起垂危')
                r = layout(poem, *body, '當歸二錢甘草一錢', '水煎服')
                self.assertEqual(len(r['formulas']), 1)
                f = r['formulas'][0]
                self.assertEqual([x['herb']['value'] for x in f['rows']], ['當歸', '甘草'])
                self.assertEqual(f['semantic_regions'][1]['kind'], '方歌')
                self.assertEqual(f['semantic_regions'][1]['source']['text'], ''.join(x[1] for x in poem[1:]))
                self.assertEqual([t['tail'] for t in r['triples'] if t['relation']=='组成'], ['当归', '甘草'])
                self.assertTrue(all(t['relation_evidence'][0]['line_id'] != 'L0' for t in r['triples']))

    def test_interlinear_doses_and_processing(self):
        r = layout('四物湯', verse('當歸', '二', '錢') + verse('白朮黄耆人參', '各一錢', '五分'),
                   [('large','川附子'),('single_track','製一錢半')], '水煎服')
        f = r['formulas'][0]
        self.assertNotIn('方歌', [x['kind'] for x in f['semantic_regions']])
        self.assertEqual([x['dose']['value'] for x in f['rows']], ['二錢']+['一錢五分']*3+['一錢半'])
        for row in f['rows'][1:4]:
            self.assertTrue(row['dose']['shared'])
            self.assertEqual(row['dose']['source']['text'], '各一錢五分')
        self.assertEqual(f['rows'][-1]['processing']['value'], '製')


class Boundaries(unittest.TestCase):
    def test_processing_before_decoction(self):
        f = run('四物湯','人參揀白芍各三錢酒炒','水四鍾煎一鍾温服')['formulas'][0]
        self.assertEqual(f['rows'][-1]['processing']['value'], '酒炒')
        self.assertEqual(f['composition']['text'], '人參揀白芍各三錢酒炒')

    def test_aliases_separate_or_attached(self):
        for lead in [('烏龍膏一名烏金散',), ('榮衛返魂湯', '又名通順散又名何首烏散')]:
            result = run(*lead, '何首烏一錢當歸二錢', '水煎服')
            self.assertEqual(len(result['formulas']), 1)
            f = result['formulas'][0]
            self.assertEqual([x['herb']['value'] for x in f['rows']], ['何首烏','當歸'])
            self.assertEqual(sum(x['kind']=='别名' for x in f['semantic_regions']), len(lead))

    def test_comment_then_new_title(self):
        for cue in ('徐曰','又曰','張氏曰','某先生曰','按','謹按','論曰','余謂','愚按'):
            with self.subTest(cue=cue):
                r = run('四物湯', '白芍甘草各二錢', cue+'此方治頭痛加人參一錢宜用理中湯', '三化湯', '川芎二錢')
                self.assertEqual([f['name']['text'] for f in r['formulas']], ['四物湯','三化湯'])
                self.assertEqual([t['tail'] for t in r['triples'] if t['relation']=='组成'], ['白芍','甘草','川芎'])
                self.assertFalse(any(t['relation']=='主治' for t in r['triples']))
        r = layout('四物湯', '白芍甘草各二錢', '徐曰換人參',
                   verse('如意散','如意散中有甘草','薄荷人參當歸好'), '治風寒', '川芎二錢')
        self.assertEqual([f['name']['text'] for f in r['formulas']], ['四物湯','如意散'])

    def test_closures_do_not_become_ingredients(self):
        for cue in ('右爲細末','右研細','右先將','共爲細末','每服二錢','水煎服','水二茶鍾',
                    '量瘡搽之','食前服','食遠服','調服','敷患處','熬膏','去滓'):
            with self.subTest(cue=cue):
                r = run('四物湯', '白芍酒洗甘草蜜炒各一錢', cue+'人參二錢')
                self.assertEqual([t['tail'] for t in r['triples'] if t['relation']=='组成'], ['白芍','甘草'])
        r = run('四物湯','白芍甘草','每服三錢')
        self.assertFalse(any(t['relation']=='剂量' for t in r['triples']))

    def test_additions_and_references(self):
        r = run('四物湯','白芍甘草各二錢','水煎服','若腹痛加川芎一錢','徐曰若腹痛加人參一錢')
        self.assertEqual([(t['head'], t['tail']) for t in r['triples'] if t['relation']=='组成' and t['qualifier']],
                         [('四物汤', '川芎')])
        for cue in ('宜用理中湯','服理中丸','即前方去半夏'):
            r = run('四物湯', cue, '人參甘草各一錢')
            self.assertFalse(any(t['relation']=='组成' and not t['qualifier'] for t in r['triples']))


class Preservation(unittest.TestCase):
    def test_no_known_herbs(self):
        # 冻结本用例的前提。新版配伍词库已收录其中两词，真实识别另在 phase2 验证。
        from unittest.mock import patch
        from extract import herb_match
        catalog = patch.object(herb_match, 'INGREDIENTS', herb_match.GENERAL)
        catalog.start()
        self.addCleanup(catalog.stop)
        for start, comp in (('青金散','銅綠砒各等分製'), ('益氣散','甲乙丙丁各等分')):
            r = run(start,'治風寒',comp,'右研細每服一錢')
            f, = r['formulas']
            self.assertEqual(f['parse_status'], '配伍原文待解析')
            self.assertEqual(f['composition']['text'], comp)
            self.assertEqual(f['rows'], [])
            self.assertTrue(any(e['entry_id'] == f['entry_id'] and e['type']=='方剂' for e in r['entities']))
            self.assertFalse(any(t['relation'] in ('组成','剂量') for t in r['triples']))

    def test_title_only_and_next_leaf(self):
        a = page('a','理中湯','治胃寒')
        f, = book((1,1,a))['formulas']
        self.assertEqual(f['rows'], [])
        self.assertEqual(f['parse_status'], '疑似续页')
        f, = book((1,1,a),(2,1,page('b','甘草一錢人參二錢')))['formulas']
        self.assertEqual([r['source_page_id'] for r in f['rows']], ['b','b'])
        self.assertEqual(f['entry_source']['sources'][-1]['page_id'],'b')

    def test_same_named_entries_with_and_without_rows(self):
        r = run('理中湯','治風寒','理中湯','甘草一錢','水煎服','理中湯')
        self.assertEqual([len(f['rows']) for f in r['formulas']], [0,1,0])
        self.assertEqual(len({f['entry_id'] for f in r['formulas']}), 3)


class Scope(unittest.TestCase):
    def test_suspect_is_a_barrier_not_an_entry(self):
        from extract.two_stage_continuation import HalfLeafContext, resolve_active_prior_anchor
        lines = ('理中湯','甘草一錢','益□散','治頭痛','白芍當歸各二錢')
        for text in ('益□散','益散'):
            r = run(*lines[:2],text,*lines[3:],'四物湯','川芎一錢')
            self.assertEqual([f['name']['text'] for f in r['formulas']], ['理中湯','四物湯'])
            self.assertEqual([(t['head'],t['tail']) for t in r['triples'] if t['relation']=='组成'],
                             [('理中汤','甘草'),('四物汤','川芎')])
            self.assertFalse(any(t['head']=='白芍' or t['relation']=='主治' for t in r['triples']))
            self.assertTrue(any(e['name']=='白芍' and not e['entry_id'] and e['evidence'] for e in r['entities']))
            issue, = [u for u in r['unresolved'] if u.get('kind')=='疑似新方题']
            self.assertEqual(issue['source']['text'], text)
            self.assertEqual([h['text'] for h in issue['pending_herbs']], ['白芍', '當歸'])
            self.assertEqual(issue['passage']['text'],text+''.join(lines[3:]))
            self.assertEqual(issue['page_id'],'p')
        self.assertFalse(resolve_active_prior_anchor([HalfLeafContext('a',page('a',*lines))]).active)

    def test_short_herb_and_dose_are_not_barriers(self):
        r = run('理中湯','甘草一錢','附子','二錢','人參二錢')
        self.assertEqual([t['tail'] for t in r['triples'] if t['relation']=='组成'], ['甘草','附子','人参'])
        self.assertFalse(any(u.get('kind')=='疑似新方题' for u in r['unresolved']))

    def test_anon_and_no_accidental_carry(self):
        r = run('理中湯','甘草一錢','又方','白芍當歸各二錢','又一方','川芎一錢')
        self.assertEqual(len({f['entry_id'] for f in r['formulas']}),3)
        self.assertEqual([f['name_field']['value'] for f in r['formulas']],['理中湯','无名方','无名方'])
        self.assertEqual([t['tail'] for t in r['triples'] if t['relation']=='组成'],['甘草'])

    def test_repeated_herb_and_formula(self):
        r = run('四物湯','甘草一錢白芍二錢甘草三錢','四物湯','甘草四錢')
        self.assertEqual(len({row['occurrence_id'] for f in r['formulas'] for row in f['rows']}),4)
        self.assertEqual(len({t['entry_id'] for t in r['triples'] if t['head']=='甘草'}),2)
        self.assertEqual([t['tail'] for t in r['triples'] if t['head']=='甘草'],['一钱','三钱','四钱'])

    def test_split_name_herb_and_discontinuities(self):
        for n,v in [(2,1),(3,1),(2,2)]:
            r = book((1,1,page('a','三化','湯','白芍二錢')), (n,v,page('b','甘','草一錢')))
            herbs = [t for t in r['triples'] if t['relation']=='组成' and t['tail']=='甘草']
            self.assertEqual(len(herbs), int((n,v)==(2,1)))
            for t in herbs:
                for key,expected,pid in [('subject_evidence','三化湯','a'),('relation_evidence','甘草','b')]:
                    self.assertEqual(''.join(s['quote'] for s in t[key]), expected)
                    self.assertEqual(len(t[key]),2)
                    self.assertEqual({s['page_id'] for s in t[key]}, {pid})

    def test_definition_not_changed_by_quotation(self):
        from extract.formula_segments import explain_titles
        decisions = explain_titles(page('p','四物湯一名回生丹','白芍甘草各一錢','宜用理中湯'))
        self.assertTrue({'已确认新方题','方剂别名','正文引用方名'} <= {x['kind'] for x in decisions})
        r = run('四物湯','白芍甘草各一錢','徐曰宜用','理中湯','人參二錢')
        self.assertEqual([f['name']['text'] for f in r['formulas']], ['四物湯'])
