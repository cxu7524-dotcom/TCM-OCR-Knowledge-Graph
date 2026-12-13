"""正文方剂候选切段；不改变现有实体、关系或规整表管线。

所有区间为半开区间。匹配用 text_norm，展示及定位用 Block.text。
归一化与原文长度不同时，变更区间保守映射到原文对应片段；插入字符
无法独立回指时映射整块并标记 block 精度。调用方须保持单页输入。
"""
from __future__ import annotations

from difflib import SequenceMatcher
import re
import statistics
from typing import Any, Iterable

from app.schemas import Block
from ocr.normalize import normalize_text, search_mapping
from .rules import _formula_hits, _index, _pair_herb_dose, _scan
from .schema import DISEASES, DOSE_RE, FORMULAS, HERBS, PROCESSING_TERMS

# 现有药材的常见原书写法；保持候选检测局部，不更改通用实体词表。
_EXTRA_HERBS = tuple(normalize_text(x) for x in ('白礬', '牙皂角', '朴硝', '連翹', '山梔子', '揀芍', '揀白芍'))
_ALIASES = tuple(normalize_text(t) for t in (
    '芍藥', '正白苓', '吳茱萸', '良薑', '殭蠶', '正嫩烏藥', '真鴉片', '石草霜', '西牛黃', '麝香',
))
# 配伍起点、药行和组成边共用相同的长词优先索引。仅折叠等长字形，不改动证据坐标。
EQUIV = {"殼": "壳", "羗": "羌"}
_FOLD = str.maketrans({k: v for k, v in {**search_mapping(), **EQUIV}.items()
                      if len(k) == len(v) == 1})
_INGREDIENT_IDX = _index({h.translate(_FOLD) for h in HERBS.union(_EXTRA_HERBS, _ALIASES)})
_HERB_LOOKAHEAD = max(map(len, HERBS.union(_EXTRA_HERBS, _ALIASES))) - 1
_STOP = re.compile(r'不加引|引加|共[捣搗搞]碎|共[为為]|(?:(?:取|用|以)?(?:長流|长流|甘瀾|甘澜|東流|东流|井|河|雪)?水|(?:取|用|以)?酒)[一二三四五六七八九十\d]+[钟鍾盏盞升合碗杯]|[右上]([一二三四五六七八九十\d]+味)|(?:(?:取|用|以)?(?:長流|长流|甘瀾|甘澜|東流|东流|井|河|雪)?水|(?:取|用|以)?酒)[一二三四五六七八九十\d]*[钟鍾盏盞升合碗杯]*[煎煮]|煎服|煎[温溫热熱]|每服|研[为為]|[为為]末')
_ANON = re.compile(r'又一方|又方')
_DISEASE_HEADINGS = tuple(sorted(DISEASES | {normalize_text('心痛'), normalize_text('寒痛')}, key=lambda x: (-len(x), x)))
_DOSE_AFTER_HERB = re.compile(r'(?:各)?' + DOSE_RE)
_MENTION_PREFIX = re.compile(r'(?:即|用|服|如|名|宜|加|与|以|依|方见|方見)$')
_CONDITIONAL = re.compile(r'^(?:即|卽|用|服|如|名|宜|加|与|以|依|方见|方見)')
_PREPARATION = re.compile(r'^(?:不加引|共|水|酒|每服|煎服|研末)')
_DERIVATIVE = re.compile(r'^\s*(?:(?:即|卽).{0,20}(?:加|去|减|減)|(?:即|卽|照|依)?(?:前方|本方|原方|上方|此方|[\u4e00-\u9fa5]{2,5}(?:汤|丸|散|丹|饮|膏)).{0,10}(?:加|去|减|減|易|倍))')
_TITLE_STOP = re.compile(r'不加引|引加|水煎|酒煎|煎服|温服|热服|每服|研末|共为')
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


def _herb_hits(text: str) -> list[tuple[int, str]]:
    hits = _scan(text.translate(_FOLD), _INGREDIENT_IDX)
    # 大、小及常见产地字可修饰药名；仅在段首或明确剂量之后延伸。
    extended = []
    for pos, matched in hits:
        term = text[pos:pos + len(matched)]
        start = pos
        while start and text[start - 1] in '大小川淮杭广生熟制炙炒拣揀正真西':
            start -= 1
        for candidate in range(start, pos):
            prefix = text[:candidate]
            if ((not extended or candidate >= extended[-1][0] + len(extended[-1][1]))
                    and (not prefix or re.search(r'[\s，、。；：,;:两钱分厘枚片升合斤勺盏钟盅铢半]$', prefix)
                         or _PROCESSING_END.search(prefix))):
                pos, term = candidate, text[candidate:pos] + term
                break
        if not extended or pos >= extended[-1][0] + len(extended[-1][1]):
            extended.append((pos, term))
    return sorted(extended, key=lambda v: (v[0], -len(v[1])))


def _explicit_single_dose(text: str, hits: list[tuple[int, str]]) -> bool:
    """单味成方须药名后紧接剂量；不从煎服或条件加减反推。"""
    if len(hits) != 1 or hits[0][0] != 0:
        return False
    dose = _DOSE_AFTER_HERB.match(text[len(hits[0][1]):])
    if not dose:
        return False
    tail = text[len(hits[0][1]) + dose.end():]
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
_STANDALONE_TITLE = re.compile(r'[\u4e00-\u9fff]{2,7}?(?:饮子|圓|圆|酒|汤|散|膏|丹|丸|饮)')


def _starts(stream: _Stream) -> list[dict[str, Any]]:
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
        if pos >= len(text) or starts and pos < starts[-1]['end']:
            continue
        while part and pos >= part['end']:
            part = next(ends, None)
        # _formula_hits 优先词典，短窗口允许题名在相邻 OCR 块间被切开。
        prefix = text[pos:pos + 10]
        if (_CONDITIONAL.match(prefix) or _PREPARATION.match(prefix)
                or _MENTION_START.match(prefix) or _TITLE_STOP.match(prefix)):
            continue
        name = next((v for i, v in _formula_hits(prefix) if i == 0), '')
        # 独立短列有明确的下一列主治时兼容罕见剂型及长方题。
        line = text[pos:part['end']].strip(' \t\n，。:：')
        if (pos in block_leads and _STANDALONE_TITLE.fullmatch(line)
                and line not in HERBS and not re.search(r'每|治|服|入口|加|各|钱|两|[为爲]', line)
                and re.match(r'^(?:[專专主方]?治|[疗療]|一名|又名)', text[part['end']:])):
            name = line
        if not name or _TITLE_STOP.search(name) or _STOP.search(name):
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
        if _TITLE_STOP.match(tail) or _STOP.match(tail) or _DERIVATIVE.match(tail):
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
        if not (has_title_layout or _INDICATION.match(tail) or
                (not tail and (not below or _INDICATION.match(below))) or
                _disease_heading_evidence(text[stop:stop + 120])):
            hits = _herb_hits(tail) if at_top else []
            if not hits or hits[0][0] or len(hits) < 2 and not _explicit_single_dose(tail, hits):
                continue
        starts.append({'start': pos, 'end': stop, 'name_norm': name, 'name_status': '有名方'})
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
    return [v for i, v in enumerate(starts) if not i or v['start'] != starts[i-1]['start']]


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
        first = [(p, h) for p, h in _herb_hits(stream.norm[a:min(end, b + _HERB_LOOKAHEAD)])
                 if p < b - a]
        if not first and allow_single:
            trimmed = text.lstrip(' \t\n，、：:')
            pairs = _pair_herb_dose(trimmed)
            if pairs and trimmed.startswith(pairs[0][0]):
                first = [(len(text) - len(trimmed), pairs[0][0])]
        if not first:
            continue
        start = a + first[0][0]
        # 若配伍起点之前已进入制服法，后面的药量不能倒退解释为配伍。
        if _STOP.search(stream.norm, begin, start):
            return None
        stop_match = _STOP.search(stream.norm, start, end)
        stop = stop_match.start() if stop_match else end
        chunk = stream.norm[start:stop]
        hits = _herb_hits(chunk)
        if not hits and allow_single:
            pairs = _pair_herb_dose(chunk)
            if pairs and chunk.startswith(pairs[0][0]):
                hits = [(0, pairs[0][0])]
        if len(hits) < 2 and not (allow_single and not stream.norm[a:start].strip(' \t\n，、：:') and _explicit_single_dose(chunk, hits)):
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
        remainder = stream.norm[item['end']:end]
        if _DERIVATIVE.match(remainder):
            continue
        comp = _composition(stream, item['end'], end, allow_single=True)
        if not comp:
            if (item['name_status'] == '有名方' and end == len(stream.norm)
                    and not _STOP.search(remainder)):
                hints.append({'status': '可能续页', 'reason': '页尾有方名但尚未看到组方',
                              'passage': stream.source(item['start'], end)})
            continue
        a, b, ended = comp
        # 引用「即某方加……」不是独立配伍，即使其后列出多个药味也不成候选。
        if _DERIVATIVE.match(stream.norm[item['end']:a]):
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
    start_positions = [start['start'] for start in starts]
    for start in starts:
        if start.get('name_status') == '有名方':
            entry = stream.source(start['start'], start['end'])
            if entry not in entries:
                entries.append(entry)
    for part in stream.parts:
        text = stream.norm[part['start']:part['end']]
        for pos, name in _formula_hits(text):
            if not pos or not re.search(r'[。；;]\s*$', text[:pos]):
                continue
            begin = part['start'] + pos
            if not _composition(stream, begin + len(name), len(stream.norm), allow_single=True):
                continue
            entry = stream.source(begin, begin + len(name))
            if entry not in entries:
                entries.append(entry)
            # 在先的明确起方已经确立正文范围，不能把该方的配伍当成页首续文。
            has_prior_start = any(position < begin for position in start_positions)
            start_positions.append(begin)
            if has_prior_start:
                continue
            head = _composition(stream, 0, begin)
            if not head or not stream.parts or head[0] > stream.parts[min(1, len(stream.parts) - 1)]['end']:
                continue
            continuation = [hint for hint in continuation if not any(
                left['block_ref'] == right['block_ref']
                and left['block_raw_range'][0] < right['block_raw_range'][1]
                and right['block_raw_range'][0] < left['block_raw_range'][1]
                for left in hint['sources'] for right in entry['sources'])]
            continuation.append(stream.source(head[0], head[1]))
    # 同一块既有页首续文又有新方时，保留方题及切段候选，正文范围留给二审核定。
    partial = {s['block_ref'] for prior in continuation for s in prior['sources']}
    entry_passages = [{'title': candidate['name'], 'passage': candidate['passage']}
                      for candidate in result['candidates'] if candidate.get('name')
                      and candidate['name']['sources'][0]['block_ref'] not in partial]
    entries.sort(key=lambda e: e['normalized_range'][0])
    return {'continuation': continuation, 'entries': entries,
            'entry_passages': entry_passages, 'segmentation_hints': result}
