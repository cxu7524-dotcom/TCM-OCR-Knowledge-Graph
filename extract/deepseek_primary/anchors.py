"""Local, literal evidence. Offsets are half-open, in the original Unicode text."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import re

from .decode import arr, obj, string, scan
from ..semantic_card.protocol import fingerprint

VERSION = 'primary-evidence-1.0'


def intersects(a, b):
    return bool(a and b and a[0] < b[1] and b[0] < a[1])


def inside(a, interval):
    return bool(a and interval and interval[0] <= a[0] < a[1] <= interval[1])


def pos(row, key):
    return row['fields'].get(key, {}).get('pos')


def literal(layout, point):
    return layout.raw[slice(*point)] if point else ''


def proof(layout, pt):
    return [fragment.to_dict() for fragment in layout.evidence(pt)] if pt else []


def issue(row, field, reason):
    pair = (field, reason)
    if pair not in row['holds']:
        row['holds'].append(pair)


def warn(row, reason):
    if reason not in row['warnings']:
        row['warnings'].append(reason)


def change(layout, card, row, field, before, after, old, new, rule, *,
           meaning=False, basis=None):
    """Record even normalization and position-only decisions, with no loss of originals."""
    entry = dict(version=VERSION, request_id=card['request'], formula=card['idx'],
                 row=row['idx'] if row else None, window=card['win'], field=field,
                 before=before, after=after, old_position=old, new_position=new,
                 reason=rule, rule=rule, affects_semantics=meaning, evidence=proof(layout,new),
                 original_evidence=proof(layout,old), basis=basis or [])
    (row or card)['changes'].append(entry)


def resolve(layout, card, row, field, interval):
    """A qualifier may select among equal exact hits, never create a new hit."""
    ev = row['fields'].get(field, {})
    if ev.get('error') != 'ambiguous':
        return
    scoped = [p for p in ev['hits'] if inside(p, interval)]
    if len(scoped) == 1:
        p = scoped[0]
        change(layout, card, row, field, ev['q'], layout.cite(p), None, p,
               'unique_hit_in_member_interval', basis=dict(range=interval,hits=ev['hits']))
        ev.update(pos=p,error='')


def chinese(n):
    if n < 1 or n > 99:
        raise ValueError('out of range')
    digit = '〇一二三四五六七八九'
    if n < 10:
        return digit[n]
    a,b = divmod(n,10)
    return (digit[a] if a > 1 else '')+'十'+(digit[b] if b else '')


NUMBERS = {chinese(n):n for n in range(1,100)}
NUMBERS.update({'兩':2,'两':2,'壹':1,'貳':2,'叁':3,'肆':4,'伍':5,'陸':6,'柒':7,'捌':8,'玖':9,'拾':10})
COUNT = re.compile(r'([一二三四五六七八九十兩两壹貳叁肆伍陸柒捌玖拾\d]{1,4})味(?:藥|药)?(?:各|俱|均|同|等)')
_AMOUNT_NUMBER = r'[一二三四五六七八九十百半兩两壹貳叁肆伍陸柒捌玖拾\d]{1,5}'
_AMOUNT_UNITS = '兩两錢钱分釐厘枚粒箇个個條条斤升合寸勺丸盞杯服貼帖片尺升碗錠'
_LEGACY_AMOUNT = re.compile(_AMOUNT_NUMBER + f'[{_AMOUNT_UNITS}]|等[份分]')
AMOUNT = re.compile(_AMOUNT_NUMBER + rf'[ \t\r\n\u3000]*[{_AMOUNT_UNITS}銭]|等[份分]')


def amounts(layout):
    return AMOUNT if layout.compiler_version == "2.0" else _LEGACY_AMOUNT

SHARE = re.compile(r'各|俱|均|等[分份]|味同')
GAP = re.compile(r'[□■�〇○]|缺字|闕文|残损|殘缺|〔缺〕')
SUSPECT = re.compile(r'疑|不[知详詳明清定足全確确]|模糊|矛盾|不一[致樣样]|未[定明詳详辨能確确]|缺|残|残损|殘|誤|误|难|難|可能|待[核考定]|無法|无法|是否|[?？]')
NEGATIVE_END = re.compile(r'每[服用次]|[右上][件藥药為为爲銼研剉末]|共?[為为爲]細末|[白清]?水煎|煎服|服之|水[一二三四五六七八九十半]+[盞鐘鍾碗升]')


def quantity_count(text):
    hit = COUNT.search(text)
    if not hit:
        return None
    word = hit[1]
    return int(word) if word.isdecimal() else NUMBERS.get(word)


def initialize(cards):
    """Create audit slots before heading repair without committing to a title or scope."""
    fid = Counter((tuple(c['win']),string(obj(c['raw']).get('id'))) for c in cards)
    for c in cards:
        c.update(changes=[],holds=[],warnings=[],
                 duplicate_id=fid[tuple(c['win']),string(obj(c['raw']).get('id'))]>1)
        for row in c['rows']:
            row.update(holds=[],warnings=[],changes=[],uncertainty=[],absence=None,
                       original_fields=deepcopy(row['fields']), original_group=row['group'])


def neighbors(card, *, scoped=False):
    title = card['title']['pos']
    start = title[1] if title else card['visible'][0]
    end = card['limit']
    anchors = sorted(p for r in card['rows'] if (p:=pos(r,'h'))
                     and (not scoped or inside(p,(start,end))))
    for r in card['rows']:
        h = pos(r,'h')
        r['next'] = next((a for a,b in anchors if h and a >= h[1]), end)
        r['prior'] = max((b for a,b in anchors if h and b <= h[0]),default=start)


def prepare(layout, cards):
    """Original order for unversioned receipts and research controls."""
    initialize(cards)
    titles = sorted({c['title']['pos'] for c in cards if c['title']['pos']
                     and obj(c['raw']).get('kind') != 'mention'})
    for c in cards:
        t = c['title']['pos']
        window = c['win']
        visible = layout.bounds((window[0],window[3]))
        end = min((a for a,b in titles if t and t[0] < a < visible[1]),default=visible[1])
        c.update(visible=visible,limit=end)
        neighbors(c)
    return cards


def unique_literals(layout, card):
    for r in card['rows']:
        for field,ev in list(r['fields'].items()):
            if field=='h' or (r['group'] and field=='d'):
                continue
            if ev.get('error')!='citation_format':
                continue
            # Some replies use B2.S1|B2.S2:文字 for a whole two-segment
            # quotation. Only accept an ordered list of complete, contiguous
            # ranges whose combined characters match verbatim.
            m = re.fullmatch(r'((?:B[1-9]\d{0,4}\.S[1-9]\d{0,4}\|)+B[1-9]\d{0,4}\.S[1-9]\d{0,4})[:：]([^|]+)',ev['q'])
            if not m:
                continue
            points = [layout.spans.get(tuple(key.split('.'))) for key in m[1].split('|')]
            if not all(inside(p,card['visible']) for p in points) or any(
                    a[1]!=b[0] for a,b in zip(points,points[1:])):
                continue
            ab = points[0][0],points[-1][1]
            if literal(layout,ab)!=m[2]:
                continue
            if field=='h' and not inside(ab, layout.bounds(card['win'][1:3])):
                continue
            new = layout.cite(ab)
            change(layout,card,r,field,ev['q'],new,None,ab,'full_segments_shorthand',basis=points)
            r['fields'][field] = scan(layout,card['win'],new)
        h = pos(r,'h')
        if not h:
            continue
        if r['group'] is None:
            resolve(layout,card,r,'d',(h[1],min(r['next'],card['limit'])))
        resolve(layout,card,r,'p',(h[1],min(r['next'],card['limit'])))


def uncertainty(layout, card, row):
    """Use only issue text that names this occurrence. Free text never proves a fact."""
    h = pos(row,'h')
    if not h:
        return
    raw = obj(row['raw'])
    word = literal(layout,h)
    nodes = [note_text(v) for v in arr(obj(card['raw']).get('unresolved'))]
    nodes += [note_text(v) for v in arr(card.get('unresolved'))]
    local = string(raw.get('why'))
    if local:
        row['uncertainty'].append(local)
    rid = string(row['id'])
    fid = string(obj(card['raw']).get('id'))
    for note in nodes:
        if not note:
            continue
        refs = {int(v) for v in re.findall(r'(?<![A-Za-z\d])B([1-9]\d{0,5})(?=[.:#：\-]|$)',note)}
        block = layout.by_ref[layout.evidence(h)[0].block_ref]+1
        group = row['group'] or {}
        gid = string(group.get('i'))
        fids = re.findall(r'(?<![A-Za-z\d])F\d+(?!\d)',note)
        if fids and fid not in fids:
            continue
        named = word in note and (not refs or block in refs or fid in fids)
        by_id = rid and fid and re.search(re.escape(fid)+r'(?:[.：:/#]|第|药味|藥味)'+re.escape(rid)+r'(?!\d)',note)
        by_group = gid and re.search(r'(?<!\w)@?'+re.escape(gid)+r'(?![A-Za-z\d])',note)
        if named or by_id or (by_group and (fid in fids or len(nodes)==1)):
            row['uncertainty'].append(note)
    for note in row['uncertainty']:
        if not note:
            continue
        if re.search(r'炮[制製]|修治|炒法|加工',note) and not re.search(r'量|劑|剂|各',note):
            issue(row,'p','model_processing_uncertain')
        elif re.search(r'方名|屬方|属方|方題|方题|歸方|归方',note):
            issue(row,'owner','model_owner_uncertain')
        elif re.search(r'條件|条件|加减|加減|去藥|去药',note):
            issue(row,'c','model_condition_uncertain')
        elif re.search(r'疑[爲為为]|字形|异体|異體|俗字|正名|规范名|規範名',note) and not re.search(r'量|各|錢|兩|钱|两',note):
            warn(row,'model_reading_uncertain')
        elif note==local or SUSPECT.search(note) or any(k in note for k in ('歧義','歧义','存疑')):
            issue(row,'dose','model_uncertain')
        else:
            warn(row,'model_note')


def note_text(value):
    if isinstance(value,str):
        return value
    if isinstance(value,dict):
        return ' '.join(string(x) for x in value.values())+' 存疑'
    return '格式异常，存疑'


def related_doubt(layout, card, note):
    if not SUSPECT.search(note):
        return False
    formula_ids = re.findall(r'(?<![A-Za-z\d])F\d+(?!\d)',note)
    if formula_ids:
        return obj(card['raw']).get('id') in formula_ids
    t = card['title']['pos']
    if not t:
        return True
    refs = re.findall(r'(?<![A-Za-z\d])B([1-9]\d{0,5})(?:\.(S[1-9]\d{0,5}))?',note)
    if refs:
        points = [layout.spans.get(('B'+blk,seg or None)) for blk,seg in refs]
        return any(not pt or intersects(pt,(t[0],card['limit'])) for pt in points)
    return True


def absence(layout, card, row):
    """A negative assertion needs a closed, clean interval and no contrary evidence."""
    if layout.ocr:
        return 'ocr_not_observed'
    h = pos(row,'h')
    if not h:
        return 'missing_herb_anchor'
    if row['listed'] or row['direct'] or row['issues']:
        return 'dose_membership_conflict'
    # A malformed container must not erase uncertainty. Unnamed, item-level
    # negative assertions are subject to the same burden of proof.
    if any(v is not None and not isinstance(v,list) for v in
           (card.get('notes'),card.get('unresolved'),obj(card['raw']).get('unresolved'))):
        return 'negative_uncertainty_schema'
    if any(not isinstance(n,str) for n in arr(card.get('unresolved'))+
           arr(obj(card['raw']).get('unresolved'))):
        return 'negative_uncertainty_schema'
    notes = [note_text(n) for n in arr(card.get('unresolved'))+arr(obj(card['raw']).get('unresolved'))]
    for other in card['rows']:
        detail = string(obj(other['raw']).get('why'))
        if literal(layout,h) in detail:
            notes.append(detail)
    # A note containing a question about the relevant text is also negative evidence.
    for n in arr(card.get('notes')):
        text = note_text(n) if not isinstance(n,dict) else ' '.join(string(v) for v in n.values())
        if SUSPECT.search(text) and re.search('劑|剂|量|未載|未载|分量|各|缺',text):
            notes.append(text)
    if (any(SUSPECT.search(n) for n in row['uncertainty']) or obj(row['raw']).get('why')
            or any(related_doubt(layout,card,n) for n in notes)):
        return 'negative_uncertain'
    if any(z['fields']['h'].get('error') for z in card['rows']):
        return 'negative_unplaced_neighbor'
    end = card['limit']
    stop = NEGATIVE_END.search(layout.raw,h[1],end)
    if stop:
        end = stop.start()
    if end == card['visible'][1] and (end < len(layout.raw) or layout.open_end):
        return 'negative_open_range'
    if end < h[1] or GAP.search(layout.raw,max(card['visible'][0],h[0]-1),end):
        return 'negative_gap'
    def after_member(member):
        name = pos(member,'h')
        proc = pos(member,'p')
        if (proc and proc[0]==name[1] and proc[1]<=member['next']
                and not amounts(layout).search(literal(layout,proc)) and not SHARE.search(literal(layout,proc))
                and not any(k in ('p','processing') for k,_ in member['holds'])):
            return proc[1]
        return name[1]
    start = after_member(row)
    if start>end:
        return 'negative_unexplained_text'
    for other in sorted((r for r in card['rows'] if pos(r,'h') and h[1] <= pos(r,'h')[0] < end),
                        key=lambda x:pos(x,'h')):
        next_h = pos(other,'h')
        if layout.raw[start:next_h[0]].strip():
            return 'negative_unexplained_text'
        if (layout.raw.startswith(('作引','為引','为引'),next_h[1]) and
                literal(layout,pos(other,'c')) in ('作引','為引','为引')):
            end = next_h[0]
            break
        if other['group'] or other['issues'] or other['state']=='review':
            return 'negative_possible_shared'
        if other['state']=='positive':
            d = pos(other,'d')
            if not d or d[0] < next_h[1] or SHARE.search(layout.raw,next_h[1],d[1]):
                return 'negative_possible_shared'
            end = next_h[0]
            break
        start = after_member(other)
        if start>end:
            return 'negative_unexplained_text'
    if layout.raw[start:end].strip():
        return 'negative_unexplained_text'
    row['absence'] = dict(range=[h[0],end],sources=proof(layout,(h[0],end)),
                          closes_at=end,closure='passage' if stop and stop.start()==end else
                          'excerpt' if end==len(layout.raw) else 'anchored_boundary',
                          text_hash=layout.text_hash,source='explicit_model_negative')
    return ''
