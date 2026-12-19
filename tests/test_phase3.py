"""按原文位置检查整书属性抽取，不依赖评测资料。"""
import unittest
from extract.entry_regions import boundary
from extract.formula_segments import _Stream
from tests.test_phase1 import book, layout, page, run, verse


def facts(result, kind='主治'):
    return [''.join(s['quote'] for s in t['relation_evidence']) for t in result['triples']
            if t['relation'] == kind and t.get('entry_id')]


class Commentary(unittest.TestCase):
    def test_speaker_and_new_entry(self):
        for cue in ['孟曰','陶曰','某先生曰','鄭氏曰','師曰','或曰','又曰','論曰','謹按','愚按','余謂']:
            result = run('四物湯','白芍甘草各二錢','水煎服'+cue+'此方治頭痛加人參一錢','三化湯','川芎二錢')
            self.assertEqual([f['name']['text'] for f in result['formulas']], ['四物湯','三化湯'])
            self.assertFalse(facts(result))
            self.assertNotIn('人參', facts(result,'组成'))
            self.assertIn('医家评注', [x['kind'] for x in result['formulas'][0]['semantic_regions']])

    def test_naming_and_verbs(self):
        for item in ['名曰','號曰','方曰','按摩','按之','按其','按住','花曰春華','其人曰此方']:
            stream = _Stream(page('p',item+'可見'))
            self.assertFalse(list(boundary(stream,0,len(stream.norm))), item)

    def test_classic_is_a_quote(self):
        for cue in ['經曰','古人曰','本草曰','書曰']:
            r = run('四物湯','甘草白芍各二錢','水煎服',cue+'此方治風寒')
            self.assertFalse(facts(r))
            self.assertEqual(r['formulas'][0]['semantic_regions'][-1]['kind'],'正文引用')


class Attributes(unittest.TestCase):
    def test_same_block(self):
        self.assertEqual(facts(run('四物湯治頭痛','甘草白芍各二錢')), ['頭痛'])

    def test_separate_column(self):
        self.assertEqual(facts(run('四物湯','治頭痛','甘草白芍各二錢')), ['頭痛'])

    def test_several_columns(self):
        r = run('四物湯','治四','肢骨節','疼痛','白芍甘草各一錢')
        self.assertEqual(facts(r), ['四肢骨節疼痛'])
        self.assertEqual(len(next(t for t in r['triples'] if t['relation']=='主治')['relation_evidence']),3)

    def test_across_leaves(self):
        r = book((1,1,page("p","四物湯","治四肢骨")),(2,1,page("q","節疼痛","白芍甘草各一錢")))
        self.assertEqual(facts(r), ['四肢骨節疼痛'])
        ev = next(t for t in r['triples'] if t['relation']=='主治')['relation_evidence']
        self.assertEqual([s['page_id'] for s in ev], ['p','q'])

    def test_return_after_preparation(self):
        r = run('四物湯','治頭痛','甘草白芍各二錢','水煎服','此方不但治咳嗽亦治腹痛')
        self.assertEqual(facts(r), ['頭痛','咳嗽','腹痛'])
        self.assertEqual(len(r['formulas'][0]['rows']),2)
        self.assertEqual(len(r['formulas'][0]['attribute_regions']),3)

    def test_post_needs_explicit_return(self):
        for cue in ['治','若此方治','另用四君子湯治','不可用此方治','古人曰此方治']:
            self.assertFalse(facts(run('四物湯','甘草白芍各二錢','水煎服',cue+'頭痛')),cue)

    def test_after_verse(self):
        r = layout(verse('四物湯','四物湯中治咳嗽','薄荷人參當歸好'),'治頭痛','甘草白芍各二錢')
        self.assertEqual(facts(r), ['頭痛'])

    def test_repeat_in_one_entry(self):
        r = run('四物湯','治頭痛亦治頭痛','白芍甘草各一錢')
        self.assertEqual(facts(r), ['頭痛','頭痛'])
        ev = [t['relation_evidence'][0]['start'] for t in r['triples'] if t['relation']=='主治']
        self.assertEqual(len(set(ev)),2)

    def test_same_name_separate_owners(self):
        r = run('四物湯','治頭痛','白芍甘草各一錢','水煎服','四物湯','治咳嗽','川芎二錢')
        self.assertEqual(facts(r), ['頭痛','咳嗽'])
        keys = [t['entry_id'] for t in r['triples'] if t['relation']=='主治']
        self.assertEqual(keys, [f['entry_id'] for f in r['formulas']])

    def test_addition_condition(self):
        r = run('理中湯','治咳嗽','甘草一錢人參二錢','若腹痛加甘草三錢','水煎服')
        self.assertEqual(facts(r), ['咳嗽'])
        self.assertEqual(r['formulas'][0]['rows'][-1]['role'], 'addition')


class Ranges(unittest.TestCase):
    def parse(self, *t):
        return facts(run('四物湯', *t,'白芍甘草各一錢','水煎服'))

    def test_pulse(self):
        self.assertEqual(self.parse('治腰痛其脈來','沉細身冷者'), ['腰痛','其脈來沉細','身冷'])

    def test_after_etc(self):
        self.assertEqual(self.parse('治腹痛等證','脉必沉弱者服之'), ['腹痛','脉必沉弱'])
        self.assertEqual(self.parse('治腹痛等症其餘另議'), ['腹痛'])

    def test_course(self):
        self.assertEqual(self.parse('治瘡腫至七日','後當流膿時不作膿且有身熱'),
                         ['瘡腫','至七日後當流膿時不作膿','身熱'])

    def test_instruction(self):
        for cue in ['當服','当用','當以']:
            self.assertEqual(self.parse('治腹痛'+cue+'此藥'), ['腹痛'])

    def test_development(self):
        self.assertEqual(self.parse('治腹痛當作嘔更兼頭痛'), ['腹痛當作嘔','頭痛'])

    def test_long_description(self):
        r = self.parse('治咳嗽更兼頭痛且有腹痛又見胸痛更兼腰痛且有腿痛',
                       '更兼面赤且有身熱又見口渴其脈來浮數者')
        self.assertEqual((r[0],r[-1]), ('咳嗽','其脈來浮數'))
        self.assertEqual(len(r),10)


class Effects(unittest.TestCase):
    def parse(self, *text):
        return run('四物湯',*text,'白芍甘草各一錢','水煎服')

    def test_effect_first(self):
        r = self.parse('此方能清熱解毒又治頭痛')
        self.assertEqual(facts(r), ['頭痛'])
        self.assertEqual(facts(r,'功效'), ['清熱解毒'])

    def test_effect_second(self):
        r = self.parse('治發熱功在清','熱解毒')
        self.assertEqual(facts(r), ['發熱'])
        self.assertEqual(facts(r,'功效'), ['清熱解毒'])

    def test_parallel_verbs(self):
        r = self.parse('本方去惡血排膿毒兼治瘡腫')
        self.assertEqual(facts(r,'功效'), ['去惡血','排膿毒'])
        self.assertEqual(facts(r), ['瘡腫'])

    def test_condition_is_kept(self):
        r = self.parse('治瘡腫未成者','自消已潰者速斂')
        self.assertEqual(facts(r), ['瘡腫'])
        self.assertEqual(facts(r,'功效'), ['未成者自消','已潰者速斂'])
        self.assertEqual([a['subtype'] for a in r['formulas'][0]['attribute_regions']][1:],
                         ['条件性功效']*2)

    def test_result(self):
        r = self.parse('治腹痛者用之即止')
        self.assertEqual(facts(r), ['腹痛'])
        self.assertEqual(facts(r,'功效'), ['用之即止'])

    def test_negation(self):
        for t in ['不治頭痛','未治風寒','不可用此方治咳嗽','此方不能清熱解毒','服之不效','諸藥不效',
                  '若此方能清熱','楊氏曰此方能清熱','李氏曰此方不能清熱','經曰本方治咳嗽']:
            r = self.parse(t)
            self.assertFalse(facts(r,'功效')+facts(r), t)
            self.assertFalse([e for e in r['entities'] if e['type'] in ('主治','功效')],t)
        self.assertEqual(facts(self.parse('治頭痛不治咳嗽')), ['頭痛'])
        self.assertEqual(facts(self.parse('無不治咳嗽')), ['咳嗽'])

    def test_appraisal(self):
        for t in ['其効如神','無有不效','甚效','神效','有驗','並宜治之','百發百中']:
            r = self.parse('治咳嗽'+t)
            self.assertEqual(facts(r), ['咳嗽'])
            self.assertFalse(facts(r,'功效'))
            self.assertEqual(r['formulas'][0]['attribute_regions'][-1]['subtype'],'疗效评价')

    def test_processing_not_effect(self):
        r = run('四物湯','人參去皮三錢甘草二錢','右研細每服一錢')
        self.assertFalse(facts(r,'功效'))

    def test_fresh_herbs(self):
        r = run('四物湯','生薑三錢生地二錢','水煎服')
        self.assertFalse(facts(r,'功效'))

    def test_other_subject(self):
        for t in ['人參性溫能補氣','甘草味甘性平能清熱解毒','另用他方亦治風寒']:
            r = self.parse(t)
            self.assertFalse(facts(r,'功效')+facts(r))

    def test_return_after_administration(self):
        r = run('四物湯','治頭痛','人參二錢白芍三錢','水煎服','此方能清熱解毒亦治腹痛')
        self.assertEqual(facts(r,'功效'), ['清熱解毒'])
        self.assertEqual(facts(r), ['頭痛','腹痛'])


class Segmentation(unittest.TestCase):
    def parse(self, text):
        return run('四物湯','治'+text,'白芍甘草各二錢','水煎服')

    def test_joined(self):
        self.assertEqual(facts(self.parse('頭痛或嘔吐兼咳嗽')), ['頭痛','嘔吐','咳嗽'])
        self.assertEqual(facts(self.parse('目赤及頭痛')), ['目赤','頭痛'])

    def test_modifiers(self):
        for t in ['頭痛或重或輕','或痛或癢','腹痛不止','頭痛欲裂','頭痛時作時止','腹痛不可忍']:
            self.assertEqual(facts(self.parse(t)), [t], t)

    def test_body(self):
        self.assertEqual(facts(self.parse('舌乾口渴')), ['舌乾','口渴'])
        self.assertEqual(facts(self.parse('風寒頭痛脈沉細')), ['風寒','頭痛','脈沉細'])

    def test_low_evidence(self):
        t = '心中悶亂坐臥俱不得安'
        r = self.parse(t)
        self.assertEqual(facts(r), [t])
        u, = [u for u in r['unresolved'] if u.get('kind') == '属性待核']
        self.assertEqual(u['source']['text'],t)
        self.assertEqual(r['formulas'][0]['parse_status'],'药味解析完成')

    def test_unsupported_length(self):
        t = '心中悶亂坐臥俱不得安'*4
        r = self.parse(t+'兼治腹痛')
        self.assertEqual(facts(r), ['腹痛'])
        self.assertTrue(any(u.get('kind')=='属性待核' and u['quote']==t for u in r['unresolved']))


class StructuralControls(unittest.TestCase):
    def test_paired_modifiers(self):
        for phrase in ['腹痛或輕或痛經月不止','頭痛或重或輕','咳嗽或乾或濕']:
            r = run('四物湯','治'+phrase,'白芍甘草各一錢')
            self.assertEqual(facts(r),[phrase])

    def test_quantifier_attached(self):
        r = run('四物湯','治咳嗽一切喘證','白芍甘草各一錢')
        self.assertEqual(facts(r), ['咳嗽','一切喘證'])

    def test_comma_does_not_cancel_hypothesis(self):
        r = run('四物湯','治咳嗽，若身熱，此方能清熱','白芍甘草各一錢')
        self.assertEqual(facts(r), ['咳嗽'])
        self.assertFalse(facts(r,'功效'))

    def test_book_graph_repeat(self):
        from graph.book_aggregate import aggregate_formulas, aggregate_graph
        from tests.test_book_aggregate import page as snapshot_page
        from tests.test_stage1_book_entries import entry, field, span
        p = snapshot_page('a',1,texts=['甲乙湯治頭痛亦治頭痛'])
        f = entry(p,'same',0)
        f['entry_source'] = field(p,0,10)['source']
        p.update(book_scope=True,formula_extraction=dict(formulas=[f]))
        p['triples'] = [dict(head='甲乙湯', relation='主治', tail='頭痛', entry_id='same',
                             subject_evidence=[span(p,0,3)], relation_evidence=[span(p,i,i+2)]) for i in (4,8)]
        snapshot = dict(pages=[p])
        groups = aggregate_formulas(snapshot)
        self.assertEqual(len(groups[0]['entries'][0]['facts']),2)
        edge, = aggregate_graph(snapshot,groups)['links']
        self.assertEqual(edge['weight'],2)
        self.assertEqual([r['relation_evidence'][0]['start'] for r in edge['records']],[4,8])
