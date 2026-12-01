import unittest
from app.schemas import Block
from ocr.normalize import normalize_text
from extract.formula_segments import extract_formula_candidates, _Stream
from extract.formula_rows import extract_formula_rows


def blocks(*texts):
    return [Block(page_id='dev',line_id=f'R{n:03}',block_ref=f'dev:R{n:03}',reading_order=n,col_id=n,
                  bbox=[1000-40*n,200,1030-40*n,700],text=t,text_norm=normalize_text(t),conf=0.95)
            for n,t in enumerate(texts,1)]

def values(g):
    return [(r['herb']['value'],r['dose']['value']) for r in g['rows']]

class TestFormulaRows(unittest.TestCase):
    def test_complex_doses_and_ranges(self):
        for dose in ('一錢五分', '一錢七分半', '一錢八分', '一錢二分', '二錢二分', '一兩五錢',
                     '自六錢可以加至一二三兩', '自三錢可以加至五七九錢', '自二錢半可以加至五七九錢',
                     '自一錢八分可以加至五七錢', '自二錢可以加至四錢'):
            with self.subTest(dose=dose):
                bs = blocks('又一方', '甘草' + dose + '桂枝一錢', '水煎服')
                row = extract_formula_rows(bs)['formulas'][0]['rows'][0]
                self.assertEqual(row['dose']['value'], dose)
                self.assertEqual(row['dose']['source']['text'], dose)

    def test_processing_after_separators_has_precise_source(self):
        for composition, herb, processing in (
            ('甘草 二錢 酒炒', '甘草', '酒炒'),
            ('白朮，土炒，二錢', '白朮', '土炒'),
        ):
            with self.subTest(composition=composition):
                bs = blocks('又一方', composition + '桂枝一錢', '水煎服')
                row = extract_formula_rows(bs)['formulas'][0]['rows'][0]
                self.assertEqual(row['herb']['value'], herb)
                self.assertEqual(row['dose']['value'], '二錢')
                self.assertEqual(row['processing']['value'], processing)
                self.assertEqual(row['processing']['source']['text'], processing)
                for source in row['processing']['source']['sources']:
                    block = next(b for b in bs if b.block_ref == source['block_ref'])
                    a, b = source['block_raw_range']
                    self.assertEqual(block.text[a:b], source['text'])

    def test_processing_aliases_and_raw_sources(self):
        bs = blocks('又一方', '炙草去皮另研一錢揀芍二錢黃土拌炒山萸肉三錢', '水煎服')
        rows = extract_formula_rows(bs)['formulas'][0]['rows']
        self.assertEqual(values({'rows': rows}), [('炙草', '一錢'), ('揀芍', '二錢'), ('山萸肉', '三錢')])
        self.assertEqual([r['processing']['value'] if r['processing'] else None for r in rows],
                         ['去皮另研', '黃土拌炒', None])
        for row in rows:
            for field in ('herb', 'dose', 'processing'):
                if row[field] and row[field]['source']:
                    for source in row[field]['source']['sources']:
                        block = next(b for b in bs if b.block_ref == source['block_ref'])
                        a, b = source['block_raw_range']
                        self.assertEqual(block.text[a:b], source['text'])
                        self.assertEqual(source['bbox'], list(block.bbox))

    def test_shared_dose_across_blocks_with_processing(self):
        bs = blocks('又一方', '白芷川芎各一錢蒼术炒', '生地各一錢半', '水煎服')
        rows = extract_formula_rows(bs)['formulas'][0]['rows']
        self.assertEqual(values({'rows': rows}), [('白芷', '一錢'), ('川芎', '一錢'), ('蒼术', '一錢半'), ('生地', '一錢半')])
        self.assertEqual(rows[2]['processing']['value'], '炒')

    def test_modifier_after_processing(self):
        from extract.formula_segments import _herb_hits
        text = normalize_text('酒炒大熟地')
        self.assertEqual(_herb_hits(text), [(2, normalize_text('大熟地'))])

    def test_preparation_boundary_does_not_contaminate_last_dose(self):
        bs = blocks('又一方', '甘草二錢', '不加引水煎溫服')
        group = extract_formula_rows(bs)['formulas'][0]
        self.assertEqual(values(group), [('甘草', '二錢')])
        self.assertEqual(group['composition']['text'], '甘草二錢')

    def test_dose_delimited_regional_prefix_retains_source_spelling(self):
        bs = blocks('又一方', '桂枝一錢淮白朮三錢', '水煎服')
        rows = extract_formula_rows(bs)['formulas'][0]['rows']
        self.assertEqual(values({'rows': rows}), [('桂枝', '一錢'), ('淮白朮', '三錢')])
        self.assertEqual(rows[1]['herb']['source']['text'], '淮白朮')

    def test_distinct_doses_remain_distinct(self):
        bs = blocks('又一方', '甘草一錢桂枝一錢半', '水煎服')
        self.assertEqual(values(extract_formula_rows(bs)['formulas'][0]),
                         [('甘草', '一錢'), ('桂枝', '一錢半')])

    def test_range_dose_remains_complete_and_shared_scope_is_local(self):
        bs = blocks('又一方', '人參自一錢可以加至五錢白朮二錢', '水煎服')
        self.assertEqual(values(extract_formula_rows(bs)['formulas'][0]),
                         [('人參', '自一錢可以加至五錢'), ('白朮', '二錢')])
        bs = blocks('又一方', '人參白朮各二錢茯苓炒三錢', '水煎服')
        self.assertEqual(values(extract_formula_rows(bs)['formulas'][0]),
                         [('人參', '二錢'), ('白朮', '二錢'), ('茯苓', '三錢')])

    def test_source_spelling_and_size_modifier_are_preserved(self):
        bs = blocks('又一方', '大茯苓三錢蒼朮二錢', '水煎服')
        rows = extract_formula_rows(bs)['formulas'][0]['rows']
        self.assertEqual(values({'rows': rows}), [('大茯苓', '三錢'), ('蒼朮', '二錢')])
        self.assertEqual(rows[0]['herb']['source']['text'], '大茯苓')
        self.assertEqual(rows[1]['herb']['source']['text'], '蒼朮')

    def test_page35_two_formulas_and_shared_across_blocks(self):
        # 同页多方；第一方的共享剂量字符在两个相邻 OCR 块中。
        bs=blocks('三化湯','治中風不省人事者服之','羌活枳實厚朴','川大黃各三','錢芒硝一錢半','水煎服',
                  '六君子湯','人參二錢白朮五錢正白苓二錢','甘草廣皮製半夏各一錢','引加生薑水煎服')
        g=extract_formula_rows(bs)['formulas']
        self.assertEqual([x['name']['text'] for x in g],['三化湯','六君子湯'])
        self.assertEqual(values(g[0]),[('羌活','三錢'),('枳實','三錢'),('厚朴','三錢'),('川大黃','三錢'),('芒硝','一錢半')])
        self.assertEqual(values(g[1]),[('人參','二錢'),('白朮','五錢'),('正白苓','二錢'),('甘草','一錢'),('廣皮','一錢'),('製半夏','一錢')])
        for row in g[0]['rows'][:4]:
            self.assertEqual(row['dose']['source']['text'],'各三錢')
            self.assertEqual([s['block_ref'] for s in row['dose']['source']['sources']],['dev:R004','dev:R005'])
        self.assertEqual(g[0]['rows'][0]['herb']['source']['text'],'羌活')
        self.assertNotIn('生薑',str(values(g[1])))

    def test_actual_cross_column_shared_dose_page35(self):
        # 真实版面：药名在一列，末味和“各三錢”在下一列。
        bs=blocks('三化湯','羌活枳實厚朴','川大黃各三錢芒硝一錢半','水煎服')
        rows=extract_formula_rows(bs)['formulas'][0]['rows']
        self.assertEqual([r['dose']['value'] for r in rows[:4]],['三錢']*4)
        self.assertEqual([r['dose']['source']['sources'][0]['block_ref'] for r in rows[:4]],['dev:R003']*4)
        self.assertEqual(rows[0]['herb']['source']['sources'][0]['block_ref'],'dev:R002')

    def test_clear_absence_default_and_manual_verified(self):
        bs=blocks('稀涎散','白礬生用牙皂角','共為細末每服二錢')
        auto=extract_formula_rows(bs)['formulas'][0]
        self.assertEqual(values(auto),[('白礬','原文未载'),('牙皂角','原文未载')])
        self.assertEqual(auto['rows'][0]['dose']['absence_basis'],'自动结构判定')
        self.assertEqual(auto['rows'][0]['dose']['absence_evidence']['terminator']['text'],'共為細末')
        group=extract_formula_rows(bs,verified_complete=True)['formulas'][0]
        self.assertEqual(values(group),[('白礬','原文未载'),('牙皂角','原文未载')])
        self.assertEqual(group['rows'][0]['dose']['evidence_context']['text'],'白礬生用牙皂角')
        self.assertEqual(group['rows'][0]['dose']['absence_basis'],'人工核实')

    def test_absence_cross_block_and_uncertain_conditions(self):
        clean=blocks('稀涎散','白礬生用','牙皂角','共為細末')
        self.assertEqual([r['dose']['value'] for r in extract_formula_rows(clean)['formulas'][0]['rows']],['原文未载','原文未载'])
        low=blocks('稀涎散','白礬生用','牙皂角','共為細末');low[2].conf=.89
        self.assertEqual([r['dose']['value'] for r in extract_formula_rows(low)['formulas'][0]['rows']],['待核','待核'])
        missing=blocks('稀涎散','白礬生用','牙皂角','共為細末');missing[2].reading_order=4;missing[3].reading_order=5
        self.assertEqual([r['dose']['value'] for r in extract_formula_rows(missing)['formulas'][0]['rows']],['待核','待核'])
        damaged=blocks('稀涎散','白礬生用牙皂角','共為細求')
        self.assertEqual([r['dose']['value'] for r in extract_formula_rows(damaged)['formulas'][0]['rows']],['待核','待核'])
        tail=blocks('稀涎散','白礬生用牙皂角')
        self.assertEqual([r['dose']['value'] for r in extract_formula_rows(tail)['formulas'][0]['rows']],['待核','待核'])
        bad=blocks('稀涎散','白礬〔?〕牙皂角','共為細末')
        self.assertEqual([r['dose']['value'] for r in extract_formula_rows(bad)['formulas'][0]['rows']],['待核','待核'])
        altered=blocks('稀涎散','白礬生用牙皂角','共為細末');altered[1].text_norm+=' '
        self.assertEqual([r['dose']['value'] for r in extract_formula_rows(altered)['formulas'][0]['rows']],['待核','待核'])
        low_end=blocks('稀涎散','白礬生用牙皂角','共為細末');low_end[-1].conf=.5
        self.assertEqual([r['dose']['value'] for r in extract_formula_rows(low_end)['formulas'][0]['rows']],['待核','待核'])

    def test_manual_verified_still_allows_per_row_absence(self):
        bs=blocks('稀涎散','白礬〔?〕牙皂角','共為細末')
        rows=extract_formula_rows(bs,verified_complete=True)['formulas'][0]['rows']
        self.assertEqual([r['dose']['value'] for r in rows],['待核','原文未载'])

    def test_shared_equal_and_dose_variants(self):
        bs=blocks('又一方','陳皮香附吳茱萸良薑石菖蒲各等分','水煎服')
        rows=extract_formula_rows(bs)['formulas'][0]['rows']
        self.assertEqual([r['dose']['value'] for r in rows],['等分']*5)
        self.assertTrue(all(r['dose']['source']['text']=='各等分' for r in rows))
        bs=blocks('又一方','甘草二兩半桂枝少許','水煎服')
        self.assertEqual(values(extract_formula_rows(bs)['formulas'][0]),[('甘草','二兩半'),('桂枝','少許')])

    def test_low_conf_and_explicit_ambiguity(self):
        bs=blocks('桂枝湯','甘草二錢桂枝三錢','水煎服');bs[1].conf=.3
        rows=extract_formula_rows(bs)['formulas'][0]['rows']
        self.assertTrue(all(x['herb']['value']=='待核' and x['dose']['value']=='待核' for x in rows))
        self.assertEqual(rows[0]['dose']['source']['text'],'二錢')
        bs=blocks('桂枝湯','甘草二錢桂枝三錢','水煎服')
        candidate=extract_formula_candidates(bs)['candidates'][0]
        a=candidate['composition']['normalized_range'][0]
        rows=extract_formula_rows(bs,[candidate],uncertain_ranges=[(a+2,a+4)])['formulas'][0]['rows']
        self.assertEqual(rows[0]['dose']['value'],'待核')
        self.assertEqual(rows[0]['dose']['source']['text'],'二錢')
        self.assertEqual(rows[1]['dose']['value'],'三錢')

    def test_dose_gap_uncertain_and_orphan_not_shared_later(self):
        bs=blocks('桂枝湯','桂枝芍藥二錢甘草大棗各三錢','水煎服')
        rows=extract_formula_rows(bs)['formulas'][0]['rows']
        self.assertEqual([r['dose']['value'] for r in rows],['待核','二錢','三錢','三錢'])
        bs=blocks('桂枝湯','桂枝洛三錢甘草二錢','水煎服')
        rows=extract_formula_rows(bs)['formulas'][0]['rows']
        self.assertEqual(rows[0]['dose']['value'],'待核')
        self.assertEqual(rows[0]['dose']['source']['text'],'三錢')

    def test_ocr_ambiguous_tail_and_unreadable_gap(self):
        bs=blocks('三化湯','羌活枳實厚朴','川大黃各三錢芒硝一錢牛','水煎服')
        rows=extract_formula_rows(bs)['formulas'][0]['rows']
        self.assertEqual(rows[-1]['dose']['value'],'待核')
        self.assertEqual(rows[-1]['dose']['source']['text'],'一錢')
        bs=blocks('稀涎散','白礬〔?〕牙皂角','共為細末')
        rows=extract_formula_rows(bs,verified_complete=True)['formulas'][0]['rows']
        self.assertEqual(rows[0]['dose']['value'],'待核')
        self.assertEqual(rows[1]['dose']['value'],'原文未载')

    def test_low_confidence_name_is_not_presented_as_confirmed(self):
        bs=blocks('桂枝湯','桂枝三錢甘草二錢','水煎服');bs[0].conf=.3
        g=extract_formula_rows(bs)['formulas'][0]
        self.assertEqual(g['name_field']['value'],'待核')
        self.assertEqual(g['name_field']['source']['text'],'桂枝湯')

    def test_development_page23_reviewed_range_with_ambiguous_doses(self):
        # 步骤 1 D23-1 人工记录；第 2 步未识别此题名，故以已核对范围构造候选。
        bs=blocks('萬靈九轉還丹秘方','真鴉片冬三兩夏〔?〕石草霜九錢西牛黃〔?〕麝香〔?〕','右為細末')
        st=_Stream(bs);a=st.parts[1]['start'];b=st.parts[1]['end']
        c={'page_id':'dev','name_status':'有名方','name':st.source(0,a),'start_cue':st.source(0,a),
           'composition':st.source(a,b),'passage':st.source(0,b),'end_reason':'制法服法','continuation':'未见续页迹象'}
        g=extract_formula_rows(bs,[c],verified_complete=True)['formulas'][0]
        self.assertEqual(values(g),[('真鴉片','待核'),('石草霜','九錢'),('西牛黃','待核'),('麝香','待核')])
        self.assertIn('夏〔?〕',g['context']['text'])
        self.assertEqual(g['rows'][0]['dose']['source']['text'],'三兩')

    def test_missing_dose_in_unfinished_page_remains_uncertain(self):
        bs=blocks('桂枝湯','桂枝甘草')
        self.assertEqual([r['dose']['value'] for r in extract_formula_rows(bs,verified_complete=True)['formulas'][0]['rows']],['待核','待核'])

def segmented_case(items, conf=.95):
    bs = blocks('桂枝湯', ''.join(item[1] for item in items), '水煎服')
    block = bs[1]
    block.conf = conf
    block.segments = [dict(seg_type=kind, text=text, conf=score,
                           bbox=[10 * i, 20, 10 * i + 8, 40], group_id=group)
                      for i, (kind, text, score, group) in enumerate(items)]
    stream = _Stream(bs)
    a, b = stream.parts[1]['start'], stream.parts[1]['end']
    candidate = {'page_id': 'dev', 'name_status': '有名方', 'name': stream.source(0, a),
                 'start_cue': stream.source(0, a), 'composition': stream.source(a, b),
                 'passage': stream.source(0, b), 'end_reason': '制法终止', 'continuation': '未发现跨页续接'}
    return bs, extract_formula_rows(bs, [candidate])


class TestSegmentedRows(unittest.TestCase):
    def assert_provenance(self, bs, source):
        for item in source['sources']:
            block = next(b for b in bs if b.block_ref == item['block_ref'])
            a, b = item['block_raw_range']
            self.assertEqual(block.text[a:b], item['text'])
            self.assertEqual(item['bbox'], list(block.bbox))
            self.assertIn('segment_bbox', item)

    def test_segment_confidence_and_weighting(self):
        items = [('large', '甘草', .92, None), ('single_track', '二錢', .98, None)]
        bs, result = segmented_case(items, .65)
        row = result['formulas'][0]['rows'][0]
        self.assertEqual((row['herb']['value'], row['dose']['value']), ('甘草', '二錢'))
        for i, field in enumerate(('herb', 'dose')):
            source = row[field]['source']
            self.assert_provenance(bs, source)
            self.assertEqual(source['sources'][0]['segment_bbox'], bs[1].segments[i]['bbox'])
        self.assertEqual(extract_formula_rows(bs, low_confidence=.95)['formulas'][0]['rows'][0]['herb']['value'], '待核')
        bs[1].conf = .9
        bs[1].segments[1]['conf'] = .28
        self.assertEqual(extract_formula_rows(bs)['formulas'][0]['rows'][0]['dose']['value'], '待核')
        from extract.formula_rows import _attach_segment_meta
        combined = _Stream(bs).source(_Stream(bs).parts[1]['start'], _Stream(bs).parts[1]['end'])
        _attach_segment_meta(combined, {bs[1].block_ref: bs[1]})
        self.assertEqual(combined['sources'][0]['segment_type'], 'large+single_track')
        self.assertEqual(combined['sources'][0]['segment_conf'], .6)

    def test_unaligned_segments_and_mixed_confidence_fallback(self):
        items = [('large', '甘草', .92, None), ('single_track', '二錢', .98, None)]
        bs, _ = segmented_case(items, .65)
        bs[1].segments[0]['text'] = '甘'
        row = extract_formula_rows(bs)['formulas'][0]['rows'][0]
        self.assertEqual(row['herb']['value'], '待核')
        self.assertNotIn('segment_bbox', row['herb']['source']['sources'][0])
        bs, _ = segmented_case(items, .755)
        bs[1].segments[1]['conf'] = .57
        self.assertEqual(extract_formula_rows(bs)['formulas'][0]['rows'][0]['dose']['value'], '二錢')

    def test_four_herbs_dual_tracks_and_unknown_slot(self):
        items = [('large', '茯苓', .9, None), ('single_track', '二錢', .98, None),
                 ('large', '澤瀉', .92, None), ('dual_right', '一錢', .98, 1),
                 ('dual_left', '五分', .97, 1), ('large', '猪苓', .9, None),
                 ('dual_right', '一錢', .96, 2), ('dual_left', '五分', .95, 2),
                 ('large', '陳皮', .92, None), ('single_track', '一錢', .98, None)]
        bs, result = segmented_case(items)
        rows = result['formulas'][0]['rows']
        self.assertEqual(values({'rows': rows}), [('茯苓', '二錢'), ('澤瀉', '一錢五分'),
                                                   ('猪苓', '一錢五分'), ('陳皮', '一錢')])
        for row in rows:
            for field in ('herb', 'dose'):
                self.assert_provenance(bs, row[field]['source'])
        self.assertEqual(rows[1]['dose']['source']['sources'][0]['segment_type'], 'dual_right+dual_left')
        items[2] = ('large', '澤鸿', .92, None)
        _, result = segmented_case(items)
        rows = result['formulas'][0]['rows']
        self.assertEqual(rows[0]['dose']['value'], '二錢')
        self.assertEqual(rows[1]['herb_method'], '药量上下文待核')
        self.assertEqual(rows[1]['herb']['source']['text'], '澤鸿')
        self.assertEqual(rows[1]['dose']['value'], '一錢五分')

    def test_dual_processing_and_split_doses(self):
        examples = [
            ([('large','甘草',.9,None), ('dual_right','二錢半',.9,1), ('dual_left','酒洗',.9,1)], '二錢半', '酒洗', 1),
            ([('large','麥冬',.9,None), ('dual_right','各一',.9,1), ('dual_left','去心',.9,1), ('large','錢半',.9,None)], '一錢半', '去心', 2),
            ([('large','羚羊角',.9,None), ('dual_right','一錢三',.9,1), ('dual_left','用尖鎊',.9,1), ('single_track','分',.9,None)], '一錢三分', '用尖鎊', 2),
            ([('large','甘草',.9,None), ('dual_right','各三',.9,1), ('dual_left','酒炒',.9,1), ('large','錢_',.9,None)], '三錢', '酒炒', 2),
            ([('large','甘草',.9,None), ('dual_right','十枚煮',.9,1), ('dual_left','去皮核',.9,1)], '十枚', '煮去皮核', 1),
            ([('large','甘草',.9,None), ('dual_right','炒一錢',.9,1), ('dual_left','七分半',.9,1)], '一錢七分半', '炒', 1),
        ]
        for items, dose, processing, count in examples:
            with self.subTest(items=items):
                bs, result = segmented_case(items)
                row = result['formulas'][0]['rows'][0]
                self.assertEqual(row['dose']['value'], dose)
                self.assertEqual(row['processing']['value'], processing)
                self.assertEqual(len(row['dose']['source']['sources']), count)
                for field in ('herb', 'dose', 'processing'):
                    self.assert_provenance(bs, row[field]['source'])
                if count == 2:
                    self.assertEqual(row['dose']['source']['text'], ''.join(x['text'] for x in row['dose']['source']['sources']))

if __name__=='__main__':unittest.main()
