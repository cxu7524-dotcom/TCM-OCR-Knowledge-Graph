"""Opt-in local aids. They can request review but cannot invent a row or an edge."""
from __future__ import annotations

from collections import defaultdict
import re

from .anchors import (amounts, GAP, SHARE, NUMBERS, change, inside, intersects, issue,
                      literal, obj, pos, proof, scan, string, warn)
from .decode import arr

HEAD = re.compile(r'^(第?)([一二三四五六七八九十]{2,3})(.{2,})$')
FORM_SUFFIX = re.compile(r'.+[散丸圓圆湯汤丹膏飲饮煎酒粉方膠锭錠餅饼霜]$')
ROLE = re.compile(r'(?:若|如|或|倘|有)[^若如或加減去換]{1,12}(加|去|減|减|換|换|增)[^若如或加減去換]{0,8}$')
PASSAGE = re.compile(r'(?:歌曰|歌云|方歌|歌訣|論曰|論云|按曰|引曰|一云|云曰|評曰|注曰|又云|方論|謂之|每服|每用|為末用|為丸用|水煎入|右剉細加|右末入)')
SERVICE = re.compile(r'(每[次服用]|每一[服次]|日服|作[大小]?丸|分作|作|為丸|用水|水煎|煎至|以水|取水|調服|為末每服)$')
END = re.compile(r'每服|右(?:件|藥|药|為|爲|为|剉|銼|末)|上(?:件|藥|药|為|为|銼)|為細末|水煎|煎服|服之|水[一二三四五六七八九]+[鐘鍾盞碗升]')
TITLE_GAP = re.compile(r'(?:^|服(?:之)?|食後|調下|不拘時候)[^一二三四五六七八九十]{1,9}[散丸湯汤圓丹膏飲方]治')
NON_COMPOSITION = {'方歌','引用','评注','主治','功效','别名','禁忌','制法','服法'}
RISK = {'每服','服用','煎至','作丸','為丸','作引','為引','加水'}


def heading_aid(layout,cards):
    """Use adjacent series only. Numerals inside isolated names are preserved."""
    by_title = defaultdict(list)
    for c in cards:
        if (p:=c['title']['pos']) and obj(c['raw']).get('kind')!='mention':
            by_title[p].append(c)
    titles = sorted(by_title)
    numbered = []
    before_numbers = []
    for p in titles:
        text = literal(layout,p)
        match = HEAD.fullmatch(text)
        number = NUMBERS.get(match[2]) if match else None
        numbered.append((number,match.start(3)) if number else (None,0))
        # A neighbor may already have omitted its number. Use the literal prefix
        # before that neighbor as corroboration, never strip it twice.
        prefix = layout.raw[max(0,p[0]-4):p[0]]
        before_numbers.append({n for word,n in NUMBERS.items() if len(word)>=2 and prefix.endswith(word)})
    for i,p in enumerate(titles):
        n,width = numbered[i]
        text = literal(layout,p)
        rule = ''
        if n and any(0 <= i+j < len(titles) and (numbered[i+j][0]==n+j or
                      n+j in before_numbers[i+j]) for j in (-1,1)):
            rule = 'adjacent_numbered_headings'
        elif text.startswith('附方') and len(text)>3 and i:
            width,rule = 2,'separate_appendix_marker'
        if not rule:
            continue
        q = p[0]+width,p[1]
        for c in by_title[p]:
            before = c['title']['q']
            after = layout.cite(q)
            change(layout,c,None,'t',before,after,p,q,rule,meaning=True,
                   basis=[proof(layout,x) for x in titles[max(i-1,0):i+2]])
            c['title'] = scan(layout,c['win'],after)
    # A quoted indication is independent evidence of where a long heading
    # changes into body text. Do not search an unrestricted title for 治.
    # Preserve qualifying words such as 加減 unless an actual boundary is given.
    predicate_titles = {c['title']['pos'] for c in cards if c['title']['pos']
                        and literal(layout,c['title']['pos']).endswith('主之')}
    for c in cards:
        p = c['title']['pos']
        if not p:
            continue
        raw = literal(layout,p)
        if raw.endswith(('加減','加减')):
            c['warnings'].append('check_title_qualifier')
        cuts = {}
        for a in c['attrs']:
            anchor = a['text']['pos']
            if a['kind']!='主治' or not anchor:
                continue
            trigger = literal(layout,anchor)
            if not trigger.startswith(('治','主治')):
                continue
            offset = anchor[0]
            if p[0]<offset<p[1] and FORM_SUFFIX.fullmatch(layout.raw[p[0]:offset]):
                cuts[offset] = ('indication_overlaps_heading',anchor)
            elif (offset==p[1] and raw.endswith('主之') and len(predicate_titles)>1
                  and FORM_SUFFIX.fullmatch(raw[:-2])):
                cuts[offset-2] = ('repeated_predicate_before_indication',anchor)
        if len(cuts)!=1:
            continue
        end,(rule,anchor) = next(iter(cuts.items()))
        q = (p[0],end)
        after = layout.cite(q)
        basis = dict(indication=proof(layout,anchor))
        if rule=='repeated_predicate_before_indication':
            basis['titles'] = [proof(layout,e) for e in sorted(predicate_titles)]
        change(layout,c,None,'t',c['title']['q'],after,p,q,rule,meaning=True,basis=basis)
        c['title'] = scan(layout,c['win'],after)


def zones(layout,card):
    result = []
    for a in card['attrs']:
        if a['kind'] in NON_COMPOSITION and a['text']['pos']:
            result.append((a['kind'],a['text']['pos']))
    for v in arr(card.get('notes')):
        a = obj(v)
        if string(a.get('k')) in NON_COMPOSITION:
            e = scan(layout,card['win'],a.get('q'))
            if e['pos']:
                result.append((a['k'],e['pos']))
    return result


_CLAUSE_END = re.compile(r'[。；;！？!?]|每服|右作|上作|煎服|服之')
_PREP_REMOVAL = re.compile(r'去\s*(?:心|皮|蘆|芦|根|葉|叶|節|节|核|梗|土|[醋#＃□])')


def role_contexts(layout, card, passages):
    """Compute weak cues in reading order, carrying a condition across its list of drugs."""
    title = card['title']['pos']
    if not title:
        return
    left, limit = title[1], card['limit']
    rows = sorted((r for r in card['rows'] if inside(pos(r,'h'),(left,limit))),
                  key=lambda r: pos(r,'h'))
    active = False
    for row in rows:
        h = pos(row,'h')
        # A known non-composition passage is a hard boundary for the weak regex.
        zones_end = [b for _,(a,b) in passages if left < b <= h[0]]
        if zones_end:
            left = max(zones_end)
            active = False
        for pattern in (_CLAUSE_END, amounts(layout)):
            for boundary in pattern.finditer(layout.raw, left, h[0]):
                left, active = boundary.end(), False
        before = layout.raw[max(left,h[0]-22):h[0]]
        match = ROLE.search(before)
        if match and match[0].startswith('有') and match[1]=='去':
            # A preparation such as 去皮, a broken preparation or an unbounded
            # trailing phrase cannot support an operation on the following name.
            tail = before[match.start(1):]
            if _PREP_REMOVAL.match(tail) or tail.strip() != '去':
                match = None
        raw = obj(row['raw'])
        active = bool(active or match or raw.get('op') or raw.get('c'))
        row['role_context'] = (before, active)
        left = h[1]
        prep = pos(row,'p')
        if inside(prep,(left, row['next'])):
            left = prep[1]


def relationship_aid(layout, card, row, passages):
    t = card['title']['pos']
    h,d,p,cond = (pos(row,k) for k in ('h','d','p','c'))
    if not t or not h:
        return
    text = layout.raw
    before = text[max(t[1],h[0]-22):h[0]]
    if layout.compiler_version == '2.0':
        before, conditional = row.get('role_context', ('', False))
    else:
        conditional = ROLE.search(before)
    after = text[h[1]:min(h[1]+12,card['limit'])]
    gap = text[max(row['prior'],t[1]):h[0]]
    if TITLE_GAP.search(gap):
        issue(row,'owner','possible_unreported_heading')
    if conditional and not cond:
        issue(row,'role','possible_conditional_member')
    if re.search(r'(?:若|如|倘|或).{1,9}(?:去|減|减|換|换)$',before):
        issue(row,'op','possible_removal')
    if after.startswith(('為引','为引','作引')) or literal(layout,cond) in ('引加','作引','為引','为引'):
        issue(row,'composition','possible_carrier')
    if (PASSAGE.search(gap) and not cond) or any(k in gap for k in ('製時加','煎時加','煎时加')):
        issue(row,'composition','passage_cue')
    if GAP.search(gap[-5:]+text[slice(*h)]+after[:2]):
        warn(row,'source_gap')
    for k,region in passages:
        if intersects(h,region) and not (cond and k=='服法' and inside(cond,region) and '加' in text[cond[0]:h[0]]):
            issue(row,'composition','model_zone_'+k)
        if d and intersects(d,region):
            if cond and k=='服法' and inside(cond,region) and '加' in text[cond[0]:h[0]]:
                warn(row,'addition_inside_administration')
            elif row['group'] and k=='制法' and SHARE.search(text[slice(*d)]) and not SERVICE.search(text[max(0,d[0]-8):d[0]]):
                warn(row,'shared_at_preparation_start')
            elif row['group'] and k=='制法' and text[max(0,d[0]-1):d[0]]=='各':
                warn(row,'shared_at_preparation_start')
            else:
                issue(row,'dose','model_zone_'+k)
    if d:
        prefix = text[max(t[1],d[0]-10):d[0]]
        value = text[slice(*d)]
        if re.search(r'(?:炒|炙|去皮|去心|炮|焙|洗|研|煨|用)$',value) and amounts(layout).match(value):
            issue(row,'dose','processing_inside_amount')
            if p and p[0]==d[1]:
                issue(row,'p','incomplete_processing_boundary')
        if SERVICE.search(prefix) or any(v in value for v in RISK):
            issue(row,'dose','possible_serving_or_yield')
        if END.search(text[h[1]:d[0]]) and not row['group']:
            issue(row,'dose','dose_after_administration')
        if not row['group'] and SHARE.search(prefix[-1:]+value) and len(card['rows'])>1:
            warn(row,'possible_unlisted_scope')
        if not amounts(layout).search(value):
            warn(row,'unfamiliar_dose_form')
        if GAP.search(value):
            issue(row,'dose','incomplete_dose_text')
        if d[0]>h[1]:
            prior_amounts = [v.span() for v in amounts(layout).finditer(text,h[1],d[0])
                             if not inside(v.span(),p) and not any(inside(v.span(),pos(r,'p')) for r in card['rows'])]
            if prior_amounts:
                issue(row,'dose','intervening_amount')
    if p and amounts(layout).search(text[slice(*p)]):
        warn(row,'amount_within_processing')
    if p and h[0] < p[0] and row['next'] < p[1]:
        issue(row,'processing','processing_after_another_mention')
    if cond:
        warn(row,'conditional_operation')
        if literal(layout,cond) in ('加','去','減','减','增','換','换'):
            issue(row,'c','operation_without_literal_condition')
    if layout.ocr:
        if d:
            warn(row,'check_image_amount')
        if any(layout.requires_review(z) for z in (h,d,p) if z):
            warn(row,'source_marked_uncertain')


_SERVING_PREFIX = re.compile(
    r"(?:[右上]作|分[作爲為为]|分|作|日|每(?:次|日)|[一二三四五]更(?:初|[一二三四五六七八九十]+[點点㸃])?|再)$")
_LIQUID_PREFIX = re.compile(
    r"(?:煎(?:取|至|成)|煮(?:取|至)|[取加入用以]水|[右上]用(?:童子小便|酒|水))$")


def administration_quantity(raw, lo, hi, *, start=0):
    """Only explicit serving counts and liquid instructions, never a unit alone."""
    prefix = re.sub(r"[ \r\n\t　]", "", raw[max(start, lo-22):lo])
    amount = raw[lo:hi]
    if amount.endswith("服"):
        return bool(_SERVING_PREFIX.search(prefix))
    return amount.endswith(("升", "盞", "盏", "杯", "碗")) and bool(_LIQUID_PREFIX.search(prefix))


def suggest_gaps(layout, card):
    """Unassigned exact quantities are review questions, never predicted medicines."""
    t = card['title']['pos']
    if not t:
        return []
    first = min((pos(r,'h')[0] for r in card['rows'] if pos(r,'h')),default=t[1])
    end = card['limit']
    close = END.search(layout.raw,first,end)
    if close:
        end = close.start()
    if first >= end:
        return []
    claimed = [e['pos'] for r in card['rows'] for e in r['fields'].values() if e['pos']]
    # Recovered preparation paragraphs may contain real, previously unclaimed
    # ingredients as well as instructions. Keep those amounts for review.
    claimed += [x['text']['pos'] for x in card['attrs'] if x['text']['pos'] and not (
        layout.join_columns and x['kind']=='制法' and x['text'].get('match_method')=='layout_whitespace')]
    out = []
    for m in amounts(layout).finditer(layout.raw,first,end):
        if layout.join_columns and administration_quantity(layout.raw, *m.span(), start=first):
            continue
        if not any(intersects(m.span(),p) for p in claimed):
            out.append(dict(reason='unassigned_amount',position=m.span(),evidence=proof(layout,m.span()),
                            request_id=card['request'],title=t,status='review'))
    return out
