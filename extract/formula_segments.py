"""正文方剂候选切段；不改变现有实体、关系或规整表管线。

所有区间为半开区间。匹配用 text_norm，展示及定位用 Block.text。
归一化与原文长度不同时，变更区间保守映射到原文对应片段；插入字符
无法独立回指时映射整块并标记 block 精度。调用方须保持单页输入。
"""
from __future__ import annotations

from difflib import SequenceMatcher
from functools import cached_property
import re
import statistics
from typing import Any, Iterable

from app.schemas import Block
from ocr.normalize import normalize_text
from .rules import _formula_hits, _pair_herb_dose
from .entry_regions import PREP as _STOP, body_start, verse_end, aliases, content_end, unparsed_start
from .schema import (DISEASES, DOSE_RE, FORMULAS, FORMULA_SUFFIX, HAN, HERBS,
                     PROCESSING_TERMS, is_valid_formula)

from .herb_match import (ALIASES as _ALIASES, EXTRA_HERBS as _EXTRA_HERBS, EQUIV, FOLD as _FOLD,
                         LOOKAHEAD as _HERB_LOOKAHEAD, matches, directional_prefix, excluded, key, WORDS)

_ANON = re.compile(r'又一方|又方')
_DISEASE_HEADINGS = tuple(sorted(DISEASES | {normalize_text('心痛'), normalize_text('寒痛')}, key=lambda x: (-len(x), x)))
_DOSE_AFTER_HERB = re.compile(r'(?:各)?' + DOSE_RE)
_MENTION_PREFIX = re.compile(r'(?:即|用|服|如|名|宜|加|与|以|依|方见|方見)$')
_CONDITIONAL = re.compile(r'^(?:即|卽|用|服|如|名|宜|加|与|以|依|方见|方見)')
_PREPARATION = re.compile(r'^(?:不加引|共|水|酒|每服|煎服|研末)')
_DERIVATIVE = re.compile(
    r'^\s*(?:(?:即|卽).{0,20}(?:加|去|减|減)|(?:即|卽|照|依)?(?:前方|本方|原方|上方|此方|'
    + HAN + r'{2,7}' + FORMULA_SUFFIX + r').{0,10}?(?:加|去(?!瘀|風|风|濕|湿|痰|毒)|减|減|易|倍))')
_PROCESSING_END = re.compile(r'(?:' + '|'.join(map(re.escape, PROCESSING_TERMS)) + r')$')


def _alignment(raw: str, norm: str) -> list[tuple[int, int, str]]:
    """归一化每字符对应块内原文区间；不确定时保守返回整个原文块。"""
    result: list[tuple[int, int, str] | None] = [None] * len(norm)
    for tag, a, b, c, d in SequenceMatcher(None, raw, norm, autojunk=False).get_opcodes():
        if tag == 'equal':
            for off in range(d - c):
                result[c + off] = (a + off, a + off + 1, 'exact')
        elif tag == 'replace' and b - a == d - c:
            for off in range(d - c):
                result[c + off] = (a + off, a + off + 1, 'aligned')
        elif tag == 'replace' and b > a:
            for off in range(c, d):
                result[off] = (a, b, 'segment')
        elif tag == 'insert':
            for off in range(c, d):
                result[off] = (0, len(raw), 'block')
    return [v if v is not None else (0, len(raw), 'block') for v in result]


def _herb_hits(text: str, *, composition=False, stream=None, offset=0) -> list[tuple[int, str]]:
    # 原书小字结束、下一段大字开始的接缝不能形成复合药名。
    # 同为大字的跨列拼接不受影响。两侧已通过 _normalized_segments 对齐。
    breaks = set()
    if stream:
        spans, _ = stream.segment_index
        for (_, b, prev), (a, _, curr) in zip(spans, spans[1:]):
            if (offset < a < offset+len(text) and a == b and curr.get('seg_type') == 'large'
                    and prev.get('seg_type') in ('single_track', 'dual_right', 'dual_left')):
                breaks.add(a-offset)
    hits = matches(text, composition=composition)
    if breaks or composition:
        # 对跨轨整词重扫两侧，单独的前置炮制仍可完整保留在当前大字。
        revised = []
        for p, word in hits:
            end = p+len(word)
            cut = next((i for i in range(p+1, end) if i in breaks), None)
            # “黄土拌炒”一类完整炮制优先于由其尾字拼成的“炒某药”。
            if (not cut and p and p not in breaks and word[0] in '炒制炙'
                    and any(len(t) > 1 and text[:p+1].endswith(t) for t in PROCESSING_TERMS)
                    and matches(word[1:]) == [(0, word[1:])]):
                cut = p+1
            if cut is None:
                revised.append((p, word))
            else:
                revised.extend((cut+i, h) for i, h in matches(text[cut:], composition=composition)
                               if cut+i < end)
        hits = revised
    # 大、小及常见产地字可修饰药名；仅在段首或明确剂量之后延伸。
    extended = []
    for pos, matched in hits:
        item = WORDS.get(key(matched), {})
        if composition and stream and excluded(stream, offset+pos, fallback=item.get('tier') == 'composition'):
            continue
        term = text[pos:pos + len(matched)]
        if composition and directional_prefix(text, pos, term, stream, offset):
            pos, term = pos-1, text[pos-1] + term
        start = pos
        while start and start not in breaks and text[start - 1] in '大小川淮杭广生熟制炙炒拣揀正真西':
            start -= 1
        for candidate in range(start, pos):
            prefix = text[:candidate]
            if (pos == candidate+1 and text[candidate] in '制炒炙'
                    and re.search(DOSE_RE + '$', prefix) and key(text[candidate:pos]+term) not in WORDS
                    and (not stream or offset+candidate not in stream.segment_index[1])):
                continue
            if ((not extended or candidate >= extended[-1][0] + len(extended[-1][1]))
                    and (not prefix or re.search(r'[\s，、。；：,;:两钱分厘枚片升合斤勺盏钟盅铢半]$', prefix)
                         or _PROCESSING_END.search(prefix))):
                pos, term = candidate, text[candidate:pos] + term
                break
        if not extended or pos >= extended[-1][0] + len(extended[-1][1]):
            extended.append((pos, term))
    return sorted(extended, key=lambda v: (v[0], -len(v[1])))


def _explicit_single_dose(text: str, hits: list[tuple[int, str]], *, ingredient=False) -> bool:
    """单味成方须药名后紧接剂量；不从煎服或条件加减反推。"""
    if len(hits) != 1 or hits[0][0] != 0:
        return False
    rest = text[len(hits[0][1]):]
    if ingredient:
        # 仅用于已立方题内的单味配伍，方题判断保持原来的紧邻约束。
        while rest:
            proc = next((t for t in PROCESSING_TERMS if rest.startswith(t)), None)
            if not proc:
                break
            rest = rest[len(proc):]
    dose = _DOSE_AFTER_HERB.match(rest)
    if not dose:
        return False
    tail = rest[dose.end():]
    return not re.match(r'^(?:性|味|有|乃|主治|药性|药理|用于|用於|不可)', tail)


def _disease_heading_evidence(text: str) -> bool:
    """病证标题之后紧接药量串；只接受明确剂量或等分等正证据。"""
    text = text.lstrip(' \t\n，、：:')
    if not text or _CONDITIONAL.match(text) or re.match(r'^(?:者|之|论|論|加|减|減)', text):
        return False
    end = _STOP.search(text)
    chunk = text[:end.start()] if end else text
    if not chunk or len(chunk) > 120:
        return False
    hits = _herb_hits(chunk)
    if not hits:
        pairs = _pair_herb_dose(chunk)
        if pairs and chunk.startswith(pairs[0][0]):
            hits = [(0, pairs[0][0])]
    if not hits or hits[0][0] != 0:
        return False
    return (_explicit_single_dose(chunk, hits) or
            (len(hits) >= 2 and (re.search(DOSE_RE, chunk) is not None or '等分' in chunk)))


class _Stream:
    def __init__(self, blocks: Iterable[Block]):
        items = [b for b in blocks if isinstance(b, Block) and b.text
                 and b.kind not in ('table_cell', 'small_column_evidence')]
        pages = {b.page_id for b in items}
        if len(pages) > 1:
            raise ValueError('正文候选只接受单页 blocks')
        self.page_id = next(iter(pages), '')
        self.parts: list[dict[str, Any]] = []
        self.norm = ''
        self.raw = ''
        for b in sorted(items, key=lambda b: (b.reading_order, b.line_id, b.block_ref)):
            # Block 在没有 text_norm 的情况下会复制原字。纯文本输入仍需繁简对齐。
            norm = normalize_text(b.text) if not b.text_norm or b.text_norm == b.text else b.text_norm
            start, raw_start = len(self.norm), len(self.raw)
            self.norm += norm
            self.raw += b.text
            self.parts.append({'block': b, 'start': start, 'end': len(self.norm),
                               'raw_start': raw_start, 'alignment': _alignment(b.text, norm)})

    @cached_property
    def leads(self):
        return {p['start'] for p in self.parts}

    @cached_property
    def segment_index(self):
        from .formula_rows import _normalized_segments
        spans = _normalized_segments(self)
        return spans, {a: i for i, (a, _, _) in enumerate(spans)}

    @cached_property
    def body_starts(self):
        return {s['end']: s.get('body_start', s['end']) for s in _starts(self)}

    @cached_property
    def body_limits(self):
        starts = _starts(self)
        return {s.get('body_start', s['end']): starts[i+1]['start'] if i+1 < len(starts) else len(self.norm)
                for i, s in enumerate(starts)}

    def raw_pos(self, position):
        if position == len(self.norm):
            return len(self.raw)
        part = next(p for p in self.parts if p['start'] <= position < p['end'])
        return part['raw_start'] + part['alignment'][position - part['start']][0]

    def source(self, start: int, end: int) -> dict[str, Any]:
        sources = []
        for part in self.parts:
            a, b = max(start, part['start']), min(end, part['end'])
            if a >= b:
                continue
            block = part['block']
            maps = part['alignment'][a - part['start']:b - part['start']]
            raw_a, raw_b = min(x[0] for x in maps), max(x[1] for x in maps)
            levels = {x[2] for x in maps}
            precision = next((x for x in ('block', 'segment', 'aligned', 'exact') if x in levels), 'block')
            sources.append({'block_ref': block.block_ref or block.line_id,
                            'line_id': block.line_id, 'bbox': list(block.bbox),
                            'normalized_range': [a, b], 'block_raw_range': [raw_a, raw_b],
                            'raw_range': [part['raw_start'] + raw_a, part['raw_start'] + raw_b],
                            'text': block.text[raw_a:raw_b], 'mapping_precision': precision})
        return {'normalized_range': [start, end], 'text_norm': self.norm[start:end],
                'text': ''.join(x['text'] for x in sources), 'sources': sources}


# 只在有来源的块首、句末、剂量末尾或制服法收束后尝试起方。方名紧跟
# 主治或药量串时仍可成段，后面的“水煎”等只截配伍，不抹去前面的题名。
_TEXT_BREAK = re.compile(r'(?:[。！？!?；;\r\n矣耳也]|[凉涼温溫热熱冷煎]服|服之|' + DOSE_RE + r')\s*')
_INDICATION = re.compile(r'^(?:[專专主方]治|治|主|方用)')
_MENTION_START = re.compile(r'^(?:[论論]曰|方[论論]|或用|宜用|[见見]于|有方|一名|又名|古方|本方|此方|故用)')
_STANDALONE_TITLE = re.compile(HAN + r'{2,7}?(?:饮子|圓|圆|酒|' + FORMULA_SUFFIX + r')')
_TITLE_BODY = re.compile(r'^(?:[專专主方]?治|[疗療]|一名|又名|常服|此方|本方|方[论論])')


def _starts(stream: _Stream) -> list[dict[str, Any]]:
    if hasattr(stream, '_title_starts'):
        return stream._title_starts
    starts: list[dict[str, Any]] = []
    body_tops = [part['block'].bbox[1] for part in stream.parts
                 if len(part['block'].bbox) == 4 and len(part['block'].text) >= 8]
    baseline = statistics.median(body_tops) if body_tops else None
    text = stream.norm
    positions = {m.end() for m in _TEXT_BREAK.finditer(text)}
    block_leads = set()
    for part in stream.parts:
        s = text[part['start']:part['end']]
        block_leads.add(part['start'] + len(s) - len(s.lstrip(' \t\n，。:：')))
    ends = iter(stream.parts)
    part = next(ends, None)
    for pos in sorted(positions | block_leads):
        if pos >= len(text) or starts and pos < starts[-1]['body_start']:
            continue
        while part and pos >= part['end']:
            part = next(ends, None)
        # _formula_hits 优先词典，短窗口允许题名在相邻 OCR 块间被切开。
        prefix = text[pos:pos + 10]
        if (_PREPARATION.match(prefix) or _MENTION_START.match(prefix) or _STOP.match(prefix)
                or prefix.startswith(('前方', '本方', '即', '卽', '若', '或用', '改用', '另用', '如有'))):
            continue
        name = next((v for i, v in _formula_hits(prefix) if i == 0), '')
        line = text[pos:part['end']].strip(' \t\n，。:：')
        following = text[part['end']:part['end'] + 120]
        # 只在独立列、题名残缺且后有主治或实配伍时暂停归属。
        # 普通短列、药名、药量、别名及紧邻前列引述不拦截。
        if pos in block_leads and re.search(r'(?:[宜或另改]用|方[見见]|一名|又名|名曰)$', text[max(pos-3, 0):pos]):
            continue
        if (pos in block_leads and 2 <= len(line) <= 8 and not _CONDITIONAL.match(line)
                and line not in HERBS and not re.search(r'治|服|曰|加|各|[錢钱兩两]|^又一?方', line)
                and not _herb_hits(line) and not re.search(DOSE_RE, line)
                and (re.fullmatch(r'(?=.*[□〓])(?:' + HAN + r'|[□〓]){1,7}' + FORMULA_SUFFIX, line)
                     or re.fullmatch(HAN + FORMULA_SUFFIX, line)
                     or (part['block'].kind == 'title' and not name and re.fullmatch(HAN + r'{2,7}', line)))
                and (_INDICATION.match(following) or _disease_heading_evidence(following))):
            starts.append(dict(start=pos, end=pos+len(line), body_start=pos+len(line),
                               name_status='方题待核', name_norm='', reason='独立疑题后接主治或药量串，方名不完整'))
            continue
        independent = (pos in block_leads and _STANDALONE_TITLE.fullmatch(line)
                       and (not name or line == name)
                       and is_valid_formula(line) and line not in HERBS
                       and not re.search(r'每|治|服|入口|加|各|[为爲]|曰|方见', line)
                       and (_TITLE_BODY.match(following) or _disease_heading_evidence(following)))
        if _CONDITIONAL.match(prefix) and not (
                prefix.startswith('如') and (independent or name and verse_end(stream, pos, pos+len(name)))):
            continue
        if independent:
            name = line
        elif not name and pos in block_leads:
            # 长题与小字同块时不能以整列长度否决，仍要求可核对的题后结构。
            long_title = _STANDALONE_TITLE.match(prefix)
            if (long_title and len(long_title[0]) > 5 and is_valid_formula(long_title[0])
                    and (_TITLE_BODY.match(text[pos+long_title.end():pos+long_title.end()+5])
                         or verse_end(stream, pos, pos+long_title.end()))):
                name = long_title[0]
        if (not name or name in HERBS or _STOP.search(name)
                or re.search(r'曰|[又一]名|[宜須须]用|方[见見]', name)):
            continue
        stop = pos + len(name)
        b = part['block']
        title_part = part if stop <= part['end'] else next(p for p in stream.parts if p['end'] >= stop)
        # 两个相邻短列可能是上句的尾字和完整方题，勿把二者拼成虚构方名。
        if stop > part['end'] and name not in FORMULAS:
            next_text = text[part['end']:title_part['end']]
            if (title_part['start'] != part['end'] or _STANDALONE_TITLE.fullmatch(next_text)
                    or next_text.startswith(('白饮', '米饮', '白汤'))):
                continue
        tail = text[stop:title_part['end']].lstrip(' \t\n，。:：')
        verse = verse_end(stream, pos, stop) if pos in block_leads else None
        if verse:
            tail = ''
        if _STOP.match(tail) or _DERIVATIVE.match(tail):
            continue
        # 块内标题须有独立语义线索。不能仅凭名称后缀从叙述或加减中建方。
        at_lead = pos in block_leads
        below = text[title_part['end']:title_part['end'] + 120]
        short_noise = (at_lead and 0 < len(tail) <= 4
                       and (not _CONDITIONAL.match(tail) or name in FORMULAS and tail.startswith('宜'))
                       and not re.search(r'[者乃所以之论見见加去减用服治]', tail)
                       and '宜' not in tail[1:]
                       and _disease_heading_evidence(below))
        at_top = (at_lead and baseline is not None and len(b.bbox) == 4
                  and b.bbox[1] <= baseline - 10 and len(tail) <= 120)
        has_title_layout = at_lead and (b.kind == 'title' or len(tail) <= 2 or short_noise)
        if not (has_title_layout or _TITLE_BODY.match(tail) or
                (not tail and (not below or _INDICATION.match(below))) or
                _disease_heading_evidence(text[stop:stop + 120])):
            hits = _herb_hits(tail) if at_top else []
            if not hits or hits[0][0] or len(hits) < 2 and not _explicit_single_dose(tail, hits):
                continue
        reason = ('独立方题与后续正文' if independent else '方题后接主治或别名' if _TITLE_BODY.match(tail)
                  else '列首短题' if has_title_layout else '结构边界与药量串')
        alias_spans = aliases(stream, verse or stop)
        starts.append({'start': pos, 'end': stop, 'name_norm': name, 'name_status': '有名方',
                       'body_start': alias_spans[-1][1] if alias_spans else verse or stop,
                       'aliases': alias_spans, 'verse_end': verse,
                       'reason': '大字方题后接双行方歌' if verse else reason, 'dictionary': name in FORMULAS})
    # 病证标题仅在块首且紧跟明确药量串时可作为无名方起点；
    # 标题本身不是方名。允许正文分在后续相邻块中。
    for part in stream.parts:
        t = stream.norm[part['start']:part['end']]
        if _CONDITIONAL.match(t):
            continue
        for heading in _DISEASE_HEADINGS:
            if not t.startswith(heading):
                continue
            a, b = part['start'], part['start'] + len(heading)
            evidence = stream.norm[b:min(len(stream.norm), b + 120)]
            if _disease_heading_evidence(evidence):
                starts.append({'start': a, 'end': b, 'name_norm': '',
                               'name_status': '无名方', 'start_kind': '病证标题与药量串'})
            break
    for m in _ANON.finditer(stream.norm):
        if _MENTION_PREFIX.search(stream.norm[max(0, m.start() - 2):m.start()]):
            continue
        starts.append({'start': m.start(), 'end': m.end(), 'name_norm': '', 'name_status': '无名方'})
    starts.sort(key=lambda v: (v['start'], v['end']))
    filtered = []
    for v in starts:
        if not filtered or v['start'] >= filtered[-1].get('body_start', filtered[-1]['end']):
            filtered.append(v)
    stream._title_starts = filtered
    return filtered


_CONDITION_START = re.compile(r'(?:若|如|遇|兼)[^加。；;，,]{1,14}?[，, ]*加(?!至|倍|减|減)')
_ADD = re.compile(
    r'(?:(?P<fixed>(?:即|卽)?(?:前|上|本|原)方)|'
    r'(?P<condition>(?:若|如|遇|兼)[^加。；;，,\n]{1,14}|'
    r'[^加。；;，,\n钱两分寸枚]{1,12}?(?:痛|癢|痒|咳|嗽|热|寒|肿|喘|攣|挛|渴|泄|汗|气|吐|泻|痰|血|虚|燥|闷|悶))'
    r')[，, ]*加(?!至|倍|減|减)')


def addition_start(stream: _Stream, begin: int, end: int) -> int | None:
    """只在段首、剂量或句界之后切出条件加味，避免把它算入基础组成。"""
    if '加' not in stream.norm[begin:end]:
        return None
    # 基础配伍结束后仍可能有数列加减。此处不依赖页码或原列数。
    tail = stream.norm[begin:end]
    closure = re.search(r'(?:[煎温热冷]服|服之)[。；，, ]*', tail)
    if closure:
        pos = begin + closure.end()
        cue = _ADD.match(stream.norm, pos, end)
        if cue and cue.group('condition') and not _CONDITION_START.search(stream.norm, begin, pos):
            return pos
    for m in _CONDITION_START.finditer(stream.norm, begin, end):
        pos = m.start()
        if (pos == begin or any(p['start'] == pos for p in stream.parts) or
                re.search(r'(?:[。；;，,]|[煎温热冷]服|' + DOSE_RE + r')\s*$', stream.norm[begin:pos])):
            return pos
    return None


def _composition(stream: _Stream, begin: int, end: int, *, allow_single: bool = False) -> tuple[int, int, bool] | None:
    addition = addition_start(stream, begin, end)
    if addition is not None:
        end = addition
    # 在块边界上寻找药味密集的组方区域，允许药味和剂量分散在相邻竖列。
    for part in stream.parts:
        a, b = max(begin, part['start']), min(end, part['end'])
        if a >= b:
            continue
        # 在说明性文字或条件加减里出现的药名不能触发配伍。
        text = stream.norm[a:b]
        if _CONDITIONAL.match(text.lstrip()):
            continue
        # 保留跨列首味的前半段。例如“正嫩 | 烏藥”不能在下一列才开始查药名。
        # 在已有方题的正文内先找列首药量结构，再用专用词库解析。
        # 不借用后生成的 semantic_regions，也不在无主的页首启用专词。
        structured = allow_single and unparsed_start(stream, a, b) == a
        sample = stream.norm[a:end] if structured else stream.norm[a:min(end, b + _HERB_LOOKAHEAD)]
        first = [(p, h) for p, h in _herb_hits(sample, composition=structured, stream=stream, offset=a)
                 if p < b - a]
        if not first and allow_single:
            trimmed = text.lstrip(' \t\n，、：:')
            pairs = _pair_herb_dose(trimmed)
            if pairs and trimmed.startswith(pairs[0][0]):
                first = [(len(text) - len(trimmed), pairs[0][0])]
        if not first:
            continue
        start = a + first[0][0]
        if excluded(stream, start):
            continue
        # 若配伍起点之前已进入制服法，后面的药量不能倒退解释为配伍。
        if _STOP.search(stream.norm, begin, start):
            return None
        stop_match = _STOP.search(stream.norm, start, end)
        stop = stop_match.start() if stop_match else end
        chunk = stream.norm[start:stop]
        hits = _herb_hits(chunk, composition=allow_single, stream=stream, offset=start)
        if not hits and allow_single:
            pairs = _pair_herb_dose(chunk)
            if pairs and chunk.startswith(pairs[0][0]):
                hits = [(0, pairs[0][0])]
        if len(hits) < 2 and not (allow_single and not stream.norm[a:start].strip(' \t\n，、：:') and _explicit_single_dose(chunk, hits, ingredient=True)):
            continue
        # 紧随剂量、炮制或其他药名，避免论述段偶然出现的两个药名触发。
        if len(chunk) > 200 or re.search(r'所以|之为|之為|药理|此方乃', chunk):
            continue
        return start, stop, bool(stop_match or addition is not None)
    return None


def extract_formula_candidates(blocks: Iterable[Block]) -> dict[str, Any]:
    """返回候选与页首续方提示；输入应为同一页且已有 reading_order 的 OCR 块。

    为保守起见只接受显式起方、后接可辨组方的候选；没有题名的页首
    连续药味作为提示，不推断方名。输出不修改或写入 OCR / 图谱数据。
    """
    stream = _Stream(blocks)
    starts = _starts(stream)
    candidates = []
    hints = []
    for n, item in enumerate(starts):
        end = starts[n+1]['start'] if n+1 < len(starts) else len(stream.norm)
        if item['name_status'] == '方题待核':
            continue
        begin = body_start(stream, item['end'])
        end = content_end(stream, begin, end)
        remainder = stream.norm[begin:end]
        if _DERIVATIVE.match(remainder):
            continue
        comp = _composition(stream, begin, end, allow_single=True)
        if not comp:
            if (item['name_status'] == '有名方' and end == len(stream.norm)
                    and not _STOP.search(remainder)):
                hints.append({'status': '可能续页', 'reason': '页尾有方名但尚未看到组方',
                              'passage': stream.source(item['start'], end)})
            continue
        a, b, ended = comp
        # 引用「即某方加……」不是独立配伍，即使其后列出多个药味也不成候选。
        if _DERIVATIVE.match(stream.norm[begin:a]):
            continue
        name = stream.source(item['start'], item['end'])
        candidates.append({'page_id': stream.page_id, 'name_status': item['name_status'],
                           'name': name if item['name_status'] == '有名方' else None,
                           'start_cue': name, 'start_kind': item.get('start_kind', '方名' if item['name_status'] == '有名方' else '又一方'), 'composition': stream.source(a, b),
                           'passage': stream.source(item['start'], b),
                           'continuation': '可能续页' if not ended and end == len(stream.norm) else '未见续页迹象',
                           'end_reason': '制法服法' if ended else ('下一方' if end < len(stream.norm) else '页尾')})
    limit = starts[0]['start'] if starts else len(stream.norm)
    if limit:
        head = _composition(stream, 0, limit)
        if head and (head[0] <= (stream.parts[0]['end'] if stream.parts else 0)
                     or (stream.parts and len(stream.norm[:stream.parts[0]['end']]) <= 12
                         and head[0] <= (stream.parts[1]['end'] if len(stream.parts) > 1 else 0))):
            a, b, _ = head
            hints.append({'status': '可能续页', 'reason': '页首有配伍文字但没有本页起方',
                          'passage': stream.source(a, b)})
    return {'page_id': stream.page_id, 'candidates': candidates, 'continuation_hints': hints}


def extract_entry_scopes(blocks: Iterable[Block]) -> dict[str, Any]:
    """返回可定位的页首续文与明确起方线索，供入图校验复用。"""
    items = list(blocks)
    result = extract_formula_candidates(items)
    continuation = [h['passage'] for h in result['continuation_hints']
                    if h.get('reason') == '页首有配伍文字但没有本页起方']
    entries = [c['name'] for c in result['candidates'] if c.get('name')]
    # 同一 OCR 块中的句末后明确标题，保留块内字符范围。
    stream = _Stream(items)
    starts = _starts(stream)
    barriers = []
    for i, start in enumerate(starts):
        entry = stream.source(start['start'], start['end'])
        if start['name_status'] == '有名方':
            if entry not in entries:
                entries.append(entry)
        else:
            limit = starts[i+1]['start'] if i+1 < len(starts) else len(stream.norm)
            barriers.append(dict(kind='疑似新方题' if start['name_status'] == '方题待核' else '无名方',
                                 reason=start.get('reason', '明确的无名方起点'), source=entry,
                                 passage=stream.source(start['start'], limit)))
    # 同一块既有页首续文又有新方时，保留方题及切段候选，正文范围留给二审核定。
    partial = {s['block_ref'] for prior in continuation for s in prior['sources']}
    entry_passages = [{'title': candidate['name'], 'passage': candidate['passage']}
                      for candidate in result['candidates'] if candidate.get('name')
                      and candidate['name']['sources'][0]['block_ref'] not in partial]
    entries.sort(key=lambda e: e['normalized_range'][0])
    return {'continuation': continuation, 'entries': entries, 'barriers': barriers,
            'entry_passages': entry_passages, 'segmentation_hints': result}


def explain_titles(blocks: Iterable[Block]) -> list[dict[str, Any]]:
    """按原字位置解释分段器的决定。可供诊断复核，不参与打分或回填。"""
    stream = _Stream(blocks)
    decisions = {}
    poems = []

    def record(a, z, kind, reason):
        decisions.setdefault((a, z), dict(kind=kind, reason=reason, source=stream.source(a, z),
                                          dictionary=stream.norm[a:z] in FORMULAS))

    for s in _starts(stream):
        a, b = s['start'], s['end']
        if s['name_norm']:
            record(a, b, '已确认新方题', s['reason'])
        elif s['name_status'] == '方题待核':
            record(a, b, '疑似新方题', s['reason'])
        else:
            record(a, b, '无名方', s.get('start_kind', '独立又方标志'))
        if s.get('verse_end'):
            poems.append((b, s['verse_end']))
        for x, y in s.get('aliases', []):
            record(x+2, y, '方剂别名', stream.norm[x:x+2] + '引出别名')
    for part in stream.parts:
        start = part['start']
        text = stream.norm[start:part['end']]
        for offset, name in _formula_hits(text):
            a = start + offset
            b = a + len(name)
            if any(x <= a < y for x, y in poems):
                record(a, b, '非方题', '位于题后双行方歌')
            elif _MENTION_PREFIX.search(stream.norm[max(0, a-3):a]) or _MENTION_START.match(text):
                record(a, b, '正文引用方名', '引方或条件上下文')
            else:
                record(a, b, '非方题', '缺独立起方结构或剂量、制法冲突')
    return [decisions[k] for k in sorted(decisions)]
