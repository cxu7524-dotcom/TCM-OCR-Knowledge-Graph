"""方条原文区间。只读已有 _Stream，不另造文本或改变下标。"""
from __future__ import annotations

import re

from .schema import DOSE_RE, HAN

# 共用字符级边界，单味的炒、研、去皮等不独立终止一方。
ADMIN = re.compile(r"每服|每用|空心服|食(?:前[後后]|[前後后遠远])服|量[瘡疮]搽之|[調调]服|[敷傅]患[處处]|[温溫熱热冷凉涼]服")
_LIQUID = r'(?:(?:取|用|以)?(?:長流|长流|甘瀾|甘澜|東流|东流|井|河|雪)?水|(?:取|用|以)?酒)'
PREP = re.compile(
    r'右先[將将]|右研[細细]|熬膏|去滓|不加引|引加|'
    r'[煨生]?[薑姜][一二三四五六七八九十]+片[大紅红]?[棗枣][一二三四五六七八九十]+枚(?=水.{0,6}[鍾钟煎])|'
    r'[右上](?:[一二三四五六七八九十\d]+味|件|味|[为為爲])|共[为為爲捣搗搞]|共.?[細细]末|'
    r'[搗捣]碎|[研磨](?:[为為爲])?末|研[为為爲]|[为為爲]末|煎服|煎[温溫热熱]|'
    + ADMIN.pattern + '|' + _LIQUID + r'[一二三四五六七八九十\d]+茶?[钟鍾盏盞升合碗杯]|'
    + _LIQUID + r'[一二三四五六七八九十\d]*[钟鍾盏盞升合碗杯]*[煎煮]|'
    r'(?:米湯|米汤|薑湯|姜汤|童便|井水|甘瀾水|甘澜水|東流水|东流水|長流水|长流水|水|酒(?!炒|洗|[製制]|浸|[蒸拌]))'
    r'(?:[一二三四五六七八九十\d]+[钟鍾盏盞升合碗杯]?)?[^钱錢。，]{0,4}[搗捣研磨煎煮熬調调]')
_COMMENT = re.compile(
    r'(?=(?:' + HAN + r'{1,4}(?:氏|先生)曰|[師师或又論论]曰|[謹谨愚]按|余[謂谓]|按(?!摩|之|揉|其|住|压|壓)))')
_SPEAKER = re.compile(r'(' + HAN + r')曰')
_VIEW = re.compile(r'^(?:此|本方|方中|其|夫|凡|蓋|盖|宜|不|當|当|換|换|治|用|若|余|予)|[也矣]|之[方藥药劑剂]|[宜當当][加用去]')
_REFERENCE = re.compile(r'(?:[宜或另改]用|方[見见]|[引見见]用|服(?=' + HAN + r'{2,6}[汤丸散丹膏]))')
_QUOTATION = re.compile(r'(?:[經经書书傳传]|古人|(?:內|内)[經经]|本草|古方)曰')
_CLOSURE = re.compile(r'(?:[。；;矣耳也]|[凉涼温溫热熱冷煎远遠前後后]服|服之|' + DOSE_RE + r')\s*$')


def aliases(stream, start):
    from .formula_segments import _STANDALONE_TITLE, is_valid_formula
    spans = []
    while stream.norm.startswith(('一名', '又名'), start):
        name = _STANDALONE_TITLE.match(stream.norm, start + 2)
        if not name or not is_valid_formula(name[0]):
            break
        spans.append((start, name.end()))
        start = name.end()
    return spans


def boundary(stream, begin, end):
    """评论或引方落在列首、句界、剂量或服法之后时，停止继承正文关系。"""
    def at_boundary(i):
        return i == begin or i in stream.leads or _CLOSURE.search(stream.norm[max(begin, i-24):i])

    for pattern, kind in ((_COMMENT, '医家评注'), (_REFERENCE, '正文引用'), (_QUOTATION, '正文引用')):
        for m in pattern.finditer(stream.norm, begin, end):
            if pattern is _QUOTATION or at_boundary(m.start()):
                yield m.start(), kind
                break
    # 单字署名缺少称谓，必须有边界和后文论断双重支持。命名及经典引述另判。
    for m in _SPEAKER.finditer(stream.norm, begin, end):
        if m[1] in '名號号方經经書书傳传人之謂谓所' or not at_boundary(m.start()):
            continue
        if _VIEW.search(stream.norm[m.end():min(end,m.end()+28)].lstrip('：:「“')):
            yield m.start(), '医家评注'
            break


def content_end(stream, begin, end):
    end = min(end, stream.body_limits.get(begin, end))
    return min((i for i, _ in boundary(stream, begin, end)), default=end)


def verse_end(stream, start, end):
    """方题后紧连的成对小字。重复题名或多联等长韵句须有后续正文佐证。"""
    spans, index = stream.segment_index
    i = index.get(start)
    if i is None or spans[i][1] != end or spans[i][2].get('seg_type') != 'large':
        return None
    cursor = end
    lengths = []
    for a, b, seg in spans[i+1:]:
        expected = 'dual_right' if len(lengths) % 2 == 0 else 'dual_left'
        if a != cursor or seg.get('seg_type') != expected:
            break
        lengths.append(b-a)
        cursor = b
    if len(lengths) < 2 or len(lengths) % 2 or min(lengths) < 4:
        return None
    poem = stream.norm[end:cursor]
    repeated = poem.startswith(stream.norm[start:end])
    metrical = len(lengths) >= 4 and len(set(lengths)) == 1 and lengths[0] in (4, 5, 6, 7)
    if not (repeated or metrical) or re.search(DOSE_RE, poem):
        return None
    from .formula_segments import _TITLE_BODY, _disease_heading_evidence
    following = stream.norm[cursor:cursor+120]
    if _TITLE_BODY.match(following) or _disease_heading_evidence(following):
        return cursor
    return None


def body_start(stream, title_end):
    return stream.body_starts.get(title_end, title_end)


def unparsed_start(stream, begin, stop):
    """列首存在独立药量结构，但词库从后面的药名才开始命中。仅提示，绝不补药。"""
    for part in stream.parts:
        a, b = max(begin, part['start']), min(stop, part['end'])
        if a >= b:
            continue
        text = stream.norm[a:b]
        if (not re.match(r'^(?:[专專主]?治|此方|每[用服]|若|宜|服|[即卽]前方)', text)
                and re.match(HAN + r'{1,8}?(?:各|俱)?(?:等分|' + DOSE_RE + r')', text)):
            return a
    return stop


def annotate(stream, formulas):
    """为规则表附原始条目范围与完整分区。各区域用相同的字段来源协议。"""
    from .formula_segments import _starts, _composition, addition_start, _DERIVATIVE
    starts = _starts(stream)
    by_start = {f['start_cue']['normalized_range'][0]: f for f in formulas if f.get('entry_id')}
    for i, s in enumerate(starts):
        a, b = s['start'], s['end']
        f = by_start.get(a)
        if f is None:
            continue
        z = starts[i+1]['start'] if i+1 < len(starts) else len(stream.norm)
        begin = body_start(stream, b)
        regions = []

        def add(x, y, kind, reason):
            if y > x:
                regions.append(dict(kind=kind, reason=reason, entry_id=f['entry_id'],
                                    allow_base=kind == '基础配伍', source=stream.source(x, y)))

        add(a, b, '方题', s.get('reason', '起方线索'))
        add(b, s.get('verse_end') or b, '方歌', '大字题后连续成对小字，复题或等长韵句，后接正文')
        for x, y in s.get('aliases', []):
            add(x, y, '别名', '一名或又名引出另一名称')
        stop, kind = min(boundary(stream, begin, z), default=(z, '未确定区域'))
        extra = addition_start(stream, begin, stop)
        limit = stop if extra is None else extra
        prep = PREP.search(stream.norm, begin, limit)
        base_end = prep.start() if prep else limit
        if _DERIVATIVE.match(stream.norm[begin:stop]):
            add(begin, stop, '条件加减', '引用原方化裁')
            add(stop, z, kind, '结构边界与评注或引用标志')
            f.update(entry_source=stream.source(a, z), semantic_regions=regions)
            continue
        comp = _composition(stream, begin, stop, allow_single=True)
        c, d = comp[:2] if comp else (base_end, base_end)
        prefix = unparsed_start(stream, begin, c)
        add(begin, prefix, '主治及功效' if re.search('治|功效', stream.norm[begin:prefix]) else '未确定区域',
            '方题后、配伍前正文')
        add(prefix, c, '配伍原文待解析', '药量结构先于可靠药名命中')
        if prefix < c:
            f['unparsed_composition'] = stream.source(prefix, c)
        from .attribute_regions import regions as attribute_regions
        f['attribute_regions'] = [area.source(stream, f['entry_id']) for area in
                                  attribute_regions(stream, begin, stop, c if comp else None)]
        cursor = c
        for row in f['rows']:
            source = (row.get('processing') or {}).get('source')
            if not source:
                continue
            x, y = source['normalized_range']
            if cursor <= x < y <= d:
                add(cursor, x, '基础配伍', '药味串与配伍边界')
                add(x, y, '炮制说明', '单味炮制字段')
                cursor = y
        add(cursor, d, '基础配伍', '药味串与配伍边界')
        administration = ADMIN.search(stream.norm, d, limit)
        split = administration.start() if administration else limit
        add(d, split, '制法' if prep else '未确定区域', '配伍后正文')
        add(split, limit, '服法', '每服、食前服或施用方法')
        add(limit, stop, '条件加减', '条件或加味标志')
        add(stop, z, kind, '结构边界与评注或引用标志')
        f.update(entry_source=stream.source(a, z), semantic_regions=regions)
