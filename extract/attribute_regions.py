"""方条的属性子区间。使用原文字流的半开区间，不改变主分区或配伍范围。"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .entry_regions import PREP, content_end, unparsed_start
from .schema import HAN, FORMULA_SUFFIX, EFFECT_WORDS
from .herb_match import FOLD, WORDS, key

_LEAD = re.compile(r'(?:[此本該该]方)?(?:不但|不独|不獨|又能)?(?:[主專专兼又亦更并並]?治[療疗]?|[療疗]|主(?![方劑剂藥药]))[：:\s]*')
_POST = re.compile(r'(?:[此本]方(?:不但|亦|兼|又|能|可)?治|[亦又兼更]治|[此本]方(?:能|可)|功在|功效|功能|效用)')
_PULSE = r'(?:其)?[脉脈](?:來|来|必|見|见|象|多|當|当)?[虛虚浮沉遲迟數数洪細细微弱滑涩澀弦緊紧大緩缓小有力無无濡軟软實实而芤結结促代散革牢伏動动急短長长]+'
_MORE = r'更兼|且有|又見|又见'
_CONDITIONAL = r'[已未初將将][成化破潰溃發发]者(?:立|速|自|即|卽|可|能)'
_END = re.compile(
    r'若|如有|假使|倘|等[症證证](?![，、,]?(?:'+_PULSE+'|'+_MORE+r'))'
    r'|(?:者)?(?:相宜|宜|[当當](?=服|用|以|取|加|去|煎)|先服|服之)|(?:水|酒)煎|每服|(?:右|上)(?:為|为)'
    r'|[。；;]|論曰|论曰|'+_CONDITIONAL)
_DETAIL = re.compile(
    r'(?P<pulse>'+_PULSE+r')|(?P<join>'+_MORE+r')|(?P<course>至[一二三四五六七八九十百數数]+[年月日天][後后](?=.{2,}))')
_REF = re.compile(r'(?:名曰|號曰|号曰|方曰|曰|[另或改宜]用|方[見见]|(?:名|用|服|如|见|見)' + HAN + r'{1,7}' + FORMULA_SUFFIX + r')')
_DENY = re.compile(r'不|未|難|难|禁|不可用|不宜用|所|莫|勿|不可|不能|不宜|無法|无法')
_HYPOTHESIS = re.compile(r'若|假使|如有|倘|設若|设若')
_BAD = re.compile(r'^(?:之|法|病者|劑|剂|療|疗|验|驗|愈|则|則|不效|無效|无效)')


@dataclass(frozen=True)
class Region:
    start: int
    end: int
    kind: str
    subtype: str
    reason: str

    def source(self, stream, eid):
        return dict(entry_id=eid, kind=self.kind, subtype=self.subtype, reason=self.reason,
                    source=stream.source(self.start, self.end))


def _allowed(text, left, m):
    prefix = re.split(r'[。；;]', text[left:m.start()])[-1].rstrip('，,')
    if re.search(r'(?:[藥药]性|性[味甘苦辛寒溫温]|味[甘苦辛]|[一單单]味|方中)', prefix):
        return False
    if any(key(prefix[-n:]) in WORDS for n in range(2, min(6, len(prefix))+1)):
        return False
    if _REF.search(prefix) or _HYPOTHESIS.search(prefix):
        return False
    if prefix.endswith(('無不', '无不')):
        return True
    return not re.search('(?:'+_DENY.pattern+r')$', prefix)


def regions(stream, begin, end, first):
    from .formula_segments import addition_start
    text = stream.norm
    end = content_end(stream, begin, end)
    extra = addition_start(stream, begin, end)
    stop = extra if extra is not None else end
    prep = PREP.search(text, begin, stop)
    before = min(first if first is not None else stop, prep.start() if prep else stop, stop)
    pre = unparsed_start(stream, begin, before)
    yield from _clauses(text, begin, pre, False)
    # 后置说明需有制法服法界和新的本方作用信号，仅恢复属性，不重开基础组成。
    if prep:
        leader = _POST.search(text, prep.end(), stop)
        if leader and _allowed(text, prep.end(), leader):
            yield from _clauses(text, leader.start(), stop, True)


# 通用动宾结构只在明确的本方语境启用。字形折叠只作等长比较。
_ACTION = re.compile(
    r'(?:[通开清解去生祛补止养消散活化破排败除利益和宣健温行降安定平收凉泻]|[败消排化][腐毒瘀])'
    r'(?:[新瘀恶脓败积风湿虚寒邪热气痰毒经][血气脓毒热道络痰滞湿寒]|'
    r'[血气痰瘀毒肿脓水火湿热寒风痛痒泻咳逆肌窍关心神胃脾肝肺肾阴阳络惊喘])')
_EFFECT = re.compile('|'.join(map(re.escape, sorted({v.translate(FOLD) for v in EFFECT_WORDS},
                                                  key=lambda v: (-len(v), v)))))
_INTRO = re.compile(
    r'(?:[此本該该]方(?:能|可|用以|可以|有)?|(?:功(?:在|能|效)?|效用)(?:在於|在于|為|为)?[：:\s]*|'
    r'(?:服|用)(?:此|本)[藥药方]以|用以|可以|能|可|以)')
_CONCRETE = r'(?:[消散破潰溃斂敛止退平安]|[痛熱热腫肿血咳喘][止消退平])'
_RESULT = re.compile(r'(?P<condition>'+_CONDITIONAL+r')'+_CONCRETE+
                     r'|(?:服|用)之(?:立|速|自|即|卽|便)'+_CONCRETE)
_MARKER = re.compile(_RESULT.pattern+'|'+_INTRO.pattern)
_PRAISE = re.compile(r'其[效効]如神|[無无]有不[效効]|[甚神]效|有[驗验]|[並并]宜治之|百[發发]百中')
_NEGATIVE = re.compile(r'[不未](?:可用|能|宜|治|[效効])|[諸诸][藥药]不效|[服用]之不效')


def _actions(folded, pos, end):
    """并列短动宾保留为一组。带独立修饰语的动宾可逐个定位。"""
    while pos < end:
        matches = [p.match(folded, pos, end) for p in (_EFFECT, _ACTION)]
        stop = max((m.end() for m in matches if m), default=pos)
        if stop == pos:
            break
        if stop-pos == 2:
            pair = _ACTION.match(folded, stop, end)
            if pair and len(pair[0]) == 2:
                stop = pair.end()
        yield pos, stop
        pos = stop


def _effects(text, begin, end):
    # 对触发词本身做范围限制。裸“能”“以”等须接确切作用，与药性或制法分开。
    folded = text[begin:end].translate(FOLD)
    seen = begin
    for marker in _MARKER.finditer(text, begin, end):
        a, b = marker.span()
        if a < seen:
            continue
        m = marker
        if not _allowed(text, begin, m):
            continue
        if _RESULT.fullmatch(m[0]):
            subtype = '条件性功效' if m['condition'] else '治疗结果'
            yield a, Region(a, b, '功效', subtype, '状态与作用同引' if m['condition'] else '施用后明确结果')
            seen = b
        elif m[0] in ('能','可','可以','以') and a != begin and not _LEAD.search(text, begin, a):
            continue
        for x, y in _actions(folded, b-begin, len(folded)):
            if text[begin+y:begin+y+1] in ('湯','汤','丸','散','膏','丹'):
                break
            yield (a if x == b-begin else begin+x), Region(
                begin+x, begin+y, '功效', '明确作用', m[0]+'后接作用动宾')
            seen = begin+y


def _clauses(text, begin, end, post):
    effects = list(_effects(text, begin, end))
    labels = [(m.start(), Region(m.start(), m.end(), '说明', '疗效评价', '无具体作用'))
              for m in _PRAISE.finditer(text, begin, end)]
    limits = [a for a,_ in effects+labels]
    cues = list(_LEAD.finditer(text, begin, end))
    parts = [r for _,r in effects+labels]
    for i, m in enumerate(cues):
        if not _allowed(text, begin, m):
            continue
        if post and not _POST.match(text, m.start(), end):
            continue
        if any(r.start <= m.start() < r.end for r in parts):
            continue
        left = m.end()
        right = cues[i+1].start() if i+1 < len(cues) else end
        right = min((x for x in limits if left <= x < right), default=right)
        for pattern in (_END, _NEGATIVE):
            stop = pattern.search(text, left, end)
            if stop and stop.start() < right:
                right = stop.start()
        if right-left >= 2 and not _BAD.match(text[left:right]):
            reason = ('后置' if post else '方题后')+m[0]
            parts.extend(_sections(text, left, right, reason))
    yield from sorted(parts, key=lambda r: r.start)


def _sections(text, left, right, reason):
    """先按带语义的锚点分段。保留病程条件与状态，脉象不吃入下一体征。"""
    def part(a, b, subtype):
        end = re.search(r'(?:等[症證证])?[，、,。者]*$', text[a:b]).start()+a
        if end-a >= 2:
            yield Region(a, end, '主治', subtype, reason)

    last, subtype = left, '病证'
    for m in _DETAIL.finditer(text, left, right):
        yield from part(last, m.start(), subtype)
        if m.lastgroup == 'pulse':
            yield Region(m.start(), m.end(), '主治', '脉象', reason)
        subtype = '病程与状态' if m.lastgroup == 'course' else '症状体征'
        last = m.start() if m.lastgroup == 'course' else m.end()
    yield from part(last, right, subtype)
